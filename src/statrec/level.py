"""학생 수준(타겟 난이도) 추정. API를 호출하지 않습니다.

흐름
    1. 사전값: 프로필 기반 LLM 예측을 보정한 점수(calibrated_score)와 퀴즈 평균을 섞어 0~10 수준 s를 만듭니다.
    2. 눈금 맞춤: s가 전체 학생 중 몇 백분위인지 구해, 문제 난이도 분포의 같은 백분위로 옮깁니다.
    3. 베이지안 갱신: 퀴즈 회차별 점수와 문제별 O/X로 타겟 난이도의 사후분포를 구합니다.
"""
import math
import re
from collections.abc import Iterable
from os import PathLike
from typing import Any

import numpy as np
import pandas as pd

from statrec import paths
from statrec.data_io import load_quiz_scores
from statrec.scoring import compute_sigma
from statrec.settings import DELTA, LEVEL_LAMBDA, OX_INTERCEPT, OX_SLOPE, SIGMA_PRIOR


def blend_student_level(prior_score: float, actual_avg_score: float, n: int) -> float | None:
    """사전값(prior)과 실제 퀴즈 평균을 응시 횟수 n으로 가중 평균합니다. 콜드 스타트 대응 구조입니다.

    s = (λ × prior + n × actual) / (λ + n)   →  0~100을 0~10 스케일로 변환

    - n = 0  : 사전값만 사용 (퀴즈 기록이 없는 신규 학생)
    - n = λ  : 사전값과 실측을 반반
    - n이 클수록: 실제 퀴즈 평균에 가까워짐

    사전값은 프로필 기반 LLM 예측을 실제 점수 분포에 맞게 보정한 calibrated_score입니다.
    둘 다 없으면 None을 돌려줍니다.
    """
    has_prior = not pd.isna(prior_score)
    has_actual = n > 0 and not pd.isna(actual_avg_score)

    if has_prior and has_actual:
        score = (LEVEL_LAMBDA * prior_score + n * actual_avg_score) / (LEVEL_LAMBDA + n)
    elif has_actual:
        score = actual_avg_score
    elif has_prior:
        score = prior_score
    else:
        return None
    return float(score) / 10.0


def load_level_table(predictions_csv: str | PathLike = paths.PREDICTIONS_CSV) -> pd.DataFrame | None:
    """student_level_predictions.csv의 모든 학생에 대해 수준 s(level 열)를 계산한 표를 돌려줍니다.

    백분위 계산에 전체 학생 분포가 필요하므로 한 번에 계산합니다. 파일이 없으면 None.
    사전값은 보정된 예측(calibrated_score)을 쓰고, 그 열이 없는 예전 파일이면 predicted_score를 씁니다.
    """
    try:
        df = pd.read_csv(predictions_csv)
    except FileNotFoundError:
        print(f"[경고] {predictions_csv} 파일을 찾을 수 없어 Difficulty-Aware Scoring을 건너뜁니다.")
        return None

    if "quiz_attempt_count" not in df.columns:
        df["quiz_attempt_count"] = 0
    prior_col = "calibrated_score" if "calibrated_score" in df.columns else "predicted_score"
    df["prior_score"] = pd.to_numeric(df[prior_col], errors="coerce")
    df["actual_avg_score"] = pd.to_numeric(df["actual_avg_score"], errors="coerce")
    df["quiz_attempt_count"] = pd.to_numeric(df["quiz_attempt_count"], errors="coerce").fillna(0).astype(int)

    levels = [blend_student_level(p, a, n) for p, a, n in
              zip(df["prior_score"], df["actual_avg_score"], df["quiz_attempt_count"])]
    df["level"] = [np.nan if v is None else v for v in levels]
    return df


def load_student_level(student_name: str, level_table: pd.DataFrame | None) -> dict[str, Any] | None:
    """수준 표에서 특정 학생의 정보를 꺼냅니다. 학생이 없거나 수준을 계산할 수 없으면 None.

    Returns:
        {"student_name", "level", "n", "prior_score", "actual_avg_score"}
        level은 ``blend_student_level``로 구한 s(0~10), n은 퀴즈 응시 횟수,
        prior_score는 사전값(보정된 LLM 예측, 0~100)입니다.
    """
    if level_table is None:
        return None

    row = level_table[level_table["student_name"] == student_name]
    if row.empty:
        print(f"[경고] '{student_name}' 학생 정보가 없어 Difficulty-Aware Scoring을 건너뜁니다.")
        return None

    row = row.iloc[0]
    if pd.isna(row["level"]):
        return None

    return {
        "student_name": student_name,
        "level": float(row["level"]),
        "n": int(row["quiz_attempt_count"]),
        "prior_score": float(row["prior_score"]),
        "actual_avg_score": float(row["actual_avg_score"]),
    }


def map_level_to_difficulty(level: float, all_levels: Iterable[float],
                            difficulties: Iterable[float]) -> tuple[float, float]:
    """학생 수준(퀴즈 점수 기반)을 문제 난이도(LLM 추정) 눈금으로 옮깁니다. 두 눈금이 다르므로 백분위로 맞춥니다.

    1) s가 전체 학생 중 어느 백분위인지 구합니다 (동점은 절반만 아래로 셉니다).
    2) 문제 난이도 분포에서 같은 백분위에 있는 난이도를 돌려줍니다.

    Returns:
        (percentile, level_on_difficulty). percentile은 0~1(학생 중 아래에 있는 비율),
        level_on_difficulty는 난이도 눈금의 학생 수준입니다 (분포가 비어 있으면 s 그대로).
    """
    levels = np.array([v for v in all_levels if not pd.isna(v)], dtype=float)
    diffs = np.array([v for v in difficulties if not pd.isna(v)], dtype=float)
    if len(levels) == 0 or len(diffs) == 0:
        return float("nan"), level

    percentile = ((levels < level).sum() + 0.5 * (levels == level).sum()) / len(levels)
    return float(percentile), float(np.quantile(diffs, percentile))


def correct_probability(theta: float | np.ndarray, difficulty: float, slope: float = OX_SLOPE,
                        intercept: float = OX_INTERCEPT) -> float | np.ndarray:
    """수준 theta인 학생이 difficulty 문제를 맞힐 확률: logistic(intercept + slope × (theta - difficulty))."""
    return 1.0 / (1.0 + np.exp(-(intercept + slope * (theta - difficulty))))


def update_target_with_results(prior_mean: float, prior_sd: float, results: list[tuple[float, float, float]],
                               slope: float = OX_SLOPE, intercept: float = OX_INTERCEPT) -> tuple[float, float]:
    """문제별 정오답으로 타겟 난이도(학생 수준을 난이도 눈금으로 옮긴 값)를 베이지안으로 갱신합니다.

    사전분포 N(prior_mean, prior_sd²)에 관측의 가능도를 곱해 격자 위에서 사후 평균과 표준편차를 구합니다.
    어려운 문제를 맞히면 크게 오르고, 쉬운 문제를 틀리면 크게 내려갑니다.

    Args:
        results: [(문제 난이도, 맞힌 비율 0~1, 문제 수), ...]

    Returns:
        (사후 평균, 사후 표준편차)
    """
    grid = np.linspace(-5.0, 15.0, 2001)
    log_post = -0.5 * ((grid - prior_mean) / prior_sd) ** 2
    for difficulty, correct, weight in results:
        prob = correct_probability(grid, difficulty, slope, intercept)
        log_post += weight * (correct * np.log(prob) + (1.0 - correct) * np.log(1.0 - prob))
    post = np.exp(log_post - log_post.max())
    post /= post.sum()
    mean = float((grid * post).sum())
    return mean, float(np.sqrt((((grid - mean) ** 2) * post).sum()))


def quiz_results(student_name: str, difficulty_map: dict[str, float],
                 score_xlsx: str | PathLike = paths.SCORE_XLSX) -> list[tuple[float, float, float]]:
    """학생의 퀴즈 회차별 점수를 (회차 평균 난이도, 맞힌 비율, 회차의 문제 수)로 돌려줍니다.

    문제 파일명 '21-1.png'가 21회차 퀴즈의 문제라고 보고, 문제 DB에 없는 회차는 건너뜁니다.
    """
    by_quiz: dict[int, list[float]] = {}
    for filename, d in difficulty_map.items():
        match = re.match(r"(\d+)-", str(filename))
        if match and not pd.isna(d):
            by_quiz.setdefault(int(match.group(1)), []).append(d)

    scores = load_quiz_scores(score_xlsx).get(student_name, {})
    return [(float(np.mean(by_quiz[q])), score / 100.0, float(len(by_quiz[q])))
            for q, score in scores.items() if q in by_quiz]


def ox_results(logs: pd.DataFrame, difficulty_map: dict[str, float]) -> list[tuple[float, float, float]]:
    """로그에서 파일명과 난이도를 알고 결과가 O/X인 기록만 골라 (난이도, 맞힘 여부, 1)로 돌려줍니다."""
    results = []
    for filename, mark in zip(logs["filename"], logs["result"].astype(str).str.strip().str.upper()):
        d = difficulty_map.get(str(filename).strip())
        if d is not None and not math.isnan(d) and mark in ("O", "X"):
            results.append((d, 1.0 if mark == "O" else 0.0, 1.0))
    return results


def resolve_level(student_name: str, difficulty_map: dict[str, float], assume_new_student: bool = False,
                  logs: pd.DataFrame | None = None, predictions_csv: str | PathLike = paths.PREDICTIONS_CSV,
                  score_xlsx: str | PathLike = paths.SCORE_XLSX) -> dict[str, Any] | None:
    """추천에 쓰는 타겟 난이도와 σ를 베이지안으로 계산합니다. 학생이 없거나 수준을 계산할 수 없으면 None.

    사전값(보정된 LLM 예측)을 백분위로 난이도 눈금에 옮겨 출발하고, 퀴즈 회차별 점수와
    문제별 O/X(logs)로 갱신합니다. 난이도를 함께 보기 때문에 쉬운 회차의 높은 점수에 속지 않습니다.
    기록이 쌓일수록 타겟 불확실성이 줄어 σ가 좁아집니다.

    Args:
        assume_new_student: True면 퀴즈 기록이 없는 새 학생이라고 가정합니다 (퀴즈 점수를 쓰지 않음).
            데이터를 고치지 않고 콜드 스타트 상황을 시연하기 위한 옵션입니다.
        logs: 이 학생의 오답 로그. 파일명이 있는 O/X 기록을 갱신에 씁니다.

    Returns:
        ``load_student_level``의 항목에 percentile, prior_target, level_on_difficulty, target, target_sd,
        sigma, n_quizzes, n_results를 더한 딕셔너리.
    """
    level_table = load_level_table(predictions_csv)
    level = load_student_level(student_name, level_table)
    if level is None:
        return None

    start = level["level"] if pd.isna(level["prior_score"]) else level["prior_score"] / 10.0
    percentile, prior_target = map_level_to_difficulty(start, level_table["level"], difficulty_map.values())
    quizzes = [] if assume_new_student else quiz_results(student_name, difficulty_map, score_xlsx)
    answers = ox_results(logs, difficulty_map) if logs is not None else []

    target, target_sd = prior_target, SIGMA_PRIOR
    if quizzes or answers:
        target, target_sd = update_target_with_results(prior_target, SIGMA_PRIOR, quizzes + answers)

    level.update(percentile=percentile, prior_target=prior_target + DELTA, level_on_difficulty=target,
                 target=target + DELTA, target_sd=target_sd, sigma=compute_sigma(target_sd),
                 n_quizzes=len(quizzes), n_results=len(answers))
    if assume_new_student:
        level.update(n=0, assumed_new=True)
    return level
