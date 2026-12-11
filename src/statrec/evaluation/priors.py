"""검증 스크립트들이 함께 쓰는 사전값 계산: LLM 예측 보정, leave-one-out 사전값, 평가 대상 선정, 난이도 눈금 변환."""
from collections.abc import Callable
from os import PathLike
from typing import Any

import numpy as np
import pandas as pd

from statrec.data_io import canon, load_difficulty_map
from statrec.level import load_level_table, map_level_to_difficulty

CALIBRATION_MIN_ATTEMPTS = 5  # 보정식은 퀴즈를 5회 이상 본 학생으로만 맞춥니다 (실제 평균이 비교적 안정적인 학생)


def fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """y ≈ a + b·x 직선을 맞춰 (a, b)를 돌려줍니다. 기울기가 음수면 우연일 가능성이 커서 0으로 둡니다 (= 평균으로 예측)."""
    b, a = np.polyfit(x, y, 1)
    if b < 0:
        return float(np.mean(y)), 0.0
    return float(a), float(b)


def fit_calibration(df: pd.DataFrame) -> dict[str, Any]:
    """LLM 예측 점수를 실제 퀴즈 평균에 맞추는 보정 직선  실제 ≈ a + b × 예측  을 구합니다.

    LLM은 점수를 너무 극단적으로 매기는 경향이 있어서(예: 하위 대학 학생을 40점대로),
    보통 b < 1인 직선이 나오고, 이 직선이 예측을 평균 쪽으로 당겨 줍니다.

    성능은 한 명씩 빼고 보정식을 맞춘 뒤 그 학생을 예측하는 방식(leave-one-out)으로 잽니다.
    본인 점수가 보정식에 들어가면 정답을 보고 맞히는 셈이 되기 때문입니다.

    Returns:
        {"a", "b", "n_fit", "min_attempts", "mae_raw", "mae_calibrated_loo", "mae_mean_only_loo"}.
        보정에 쓸 학생이 3명 미만이면 a, b는 None이고 오차 항목은 없습니다.
    """
    attempts = pd.to_numeric(df["quiz_attempt_count"], errors="coerce")
    fit_df = df[(attempts >= CALIBRATION_MIN_ATTEMPTS) & df["actual_avg_score"].notna() & df["predicted_score"].notna()]
    x = fit_df["predicted_score"].to_numpy(dtype=float)
    y = fit_df["actual_avg_score"].to_numpy(dtype=float)
    if len(x) < 3:
        return {"a": None, "b": None, "n_fit": int(len(x)), "min_attempts": CALIBRATION_MIN_ATTEMPTS}

    a, b = fit_line(x, y)
    raw_err, cal_err, mean_err = [], [], []
    for i in range(len(x)):
        rest = np.arange(len(x)) != i
        ai, bi = fit_line(x[rest], y[rest])
        raw_err.append(abs(x[i] - y[i]))
        cal_err.append(abs(ai + bi * x[i] - y[i]))
        mean_err.append(abs(y[rest].mean() - y[i]))

    return {
        "a": a,
        "b": b,
        "n_fit": int(len(x)),
        "min_attempts": CALIBRATION_MIN_ATTEMPTS,
        "mae_raw": float(np.mean(raw_err)),
        "mae_calibrated_loo": float(np.mean(cal_err)),
        "mae_mean_only_loo": float(np.mean(mean_err)),
    }


def apply_calibration(df: pd.DataFrame, calibration: dict[str, Any]) -> pd.DataFrame:
    """보정식을 적용한 calibrated_score 열(0~100으로 자름)을 추가한 복사본을 돌려줍니다.

    보정식이 없으면 predicted_score를 그대로 씁니다.
    """
    out = df.copy()
    if calibration.get("a") is None:
        out["calibrated_score"] = out["predicted_score"]
    else:
        out["calibrated_score"] = np.clip(calibration["a"] + calibration["b"] * out["predicted_score"], 0, 100)
    return out


def print_calibration(calibration: dict[str, Any]) -> None:
    """보정식과 leave-one-out 평균 오차를 출력합니다."""
    if calibration.get("a") is None:
        print(f"보정 생략: 보정에 쓸 학생이 {calibration['n_fit']}명뿐입니다.")
        return
    print(f"보정식: 실제 ≈ {calibration['a']:.1f} + {calibration['b']:.3f} × 예측"
          f"  (퀴즈 {calibration['min_attempts']}회 이상 본 {calibration['n_fit']}명으로 맞춤)")
    print(f"  평균 오차: LLM 예측 그대로 {calibration['mae_raw']:.2f}점"
          f" | 보정 후 {calibration['mae_calibrated_loo']:.2f}점"
          f" | 전체 평균만 {calibration['mae_mean_only_loo']:.2f}점")


def load_prediction_table(path: str | PathLike) -> pd.DataFrame:
    """LLM 예측 점수와, 보정식을 맞출 때 쓰는 실제 평균·응시 횟수를 함께 읽습니다 (학생 이름이 인덱스)."""
    df = pd.read_csv(path)
    out = pd.DataFrame({
        "name": df["student_name"].map(canon),
        "predicted": pd.to_numeric(df["predicted_score"], errors="coerce"),
        "actual": pd.to_numeric(df["actual_avg_score"], errors="coerce"),
        "n": pd.to_numeric(df["quiz_attempt_count"], errors="coerce").fillna(0),
    })
    return out.dropna(subset=["predicted"]).drop_duplicates("name").set_index("name")


def loo_calibrated_priors(table: pd.DataFrame, names: list[str]) -> dict[str, float]:
    """학생마다 '본인을 뺀' 다른 학생들로 보정식(실제 ≈ a + b × 예측)을 맞춘 뒤, 그 식으로 본인의 사전값을 만듭니다.

    본인 점수가 보정식에 들어가면 답을 미리 보는 셈이 되므로 꼭 빼야 합니다.
    """
    fit_pool = table[(table.n >= CALIBRATION_MIN_ATTEMPTS) & table.actual.notna()]
    priors = {}
    for name in names:
        rest = fit_pool.drop(index=name, errors="ignore")
        a, b = fit_line(rest.predicted.to_numpy(dtype=float), rest.actual.to_numpy(dtype=float))
        priors[name] = a + b * float(table.loc[name, "predicted"])
    return priors


def eligible_targets(table: pd.DataFrame, seqs: dict[str, list[Any]], min_attempts: int) -> list[str]:
    """사전 예측이 있고 퀴즈를 min_attempts회 이상 본 학생 이름 목록 (예측 표 순서)."""
    return [name for name in table.index if name in seqs and len(seqs[name]) >= min_attempts]


def difficulty_mapper(pred_csv: str | PathLike, multilabel_csv: str | PathLike) -> Callable[[float], float]:
    """학생 수준(0~10)을 문제 난이도 눈금으로 옮기는 함수를 만듭니다.

    추천 엔진(``level.resolve_level``)과 똑같이 '전체 학생 중 백분위 → 같은 백분위의 문제 난이도'로 옮깁니다.
    """
    population = load_level_table(pred_csv)["level"]
    difficulties = list(load_difficulty_map(multilabel_csv).values())

    def to_difficulty(level: float) -> float:
        """학생 수준 하나를 난이도 눈금 값으로 바꿉니다."""
        return map_level_to_difficulty(level, population, difficulties)[1]

    return to_difficulty
