"""0단계: 학생 프로필(xlsx)로 LLM이 퀴즈 평균을 예측하고, 실제 점수(stat_score.xlsx)와 비교·보정합니다.

    uv run python -m statrec.evaluation.student_level --dry-run          # LLM 없이 병합·집계만
    uv run python -m statrec.evaluation.student_level --calibrate-only   # LLM 없이 보정 점수만 다시 계산
    uv run python -m statrec.evaluation.student_level --workers 6        # LLM 예측 (API 호출)

출력 ``student_level_predictions.csv``의 calibrated_score가 추천 엔진의 학생 수준 사전값이 됩니다.
"""
import argparse
import itertools
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from statrec import llm, paths
from statrec.data_io import canon, score_matrix
from statrec.evaluation.priors import apply_calibration, fit_calibration, print_calibration
from statrec.settings import LLM_MODEL

LEVEL_TO_ORDINAL = {"하": 1, "중하": 2, "중": 3, "중상": 4, "상": 5}
PROFILE_COURSE_Q_BASE = "다음 중 수강하신 과목이 있다면 모두 선택해주세요. 만약 수강하신 과목이 없다면 다음 질문으로 넘어가 주세요."


OUTPUT_DEFAULTS = {
    "output_pred_csv": paths.PREDICTIONS_CSV,
    "output_summary_json": paths.STUDENT_LEVEL_SUMMARY_JSON,
    "output_input_json": paths.INPUT_PAYLOADS_JSON,
    "output_group_csv": paths.SCHOOL_LABEL_GROUP_CSV,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """명령줄 인자를 읽습니다. 기본 경로는 모두 student_level_eval/ 폴더입니다.

    ``--dry-run``이나 ``--max-students``로 돌리는 시험 실행은, 출력 경로를 직접 주지 않으면 ``*_trial`` 파일에 씁니다.
    추천이 읽는 ``student_level_predictions.csv``를 시험 결과로 덮어쓰지 않기 위해서입니다.
    """
    parser = argparse.ArgumentParser(
        description="학생 프로필(xlsx) 기반 LLM 점수 예측 + stat_score.xlsx 실제 점수 비교"
    )
    parser.add_argument("--student-info-xlsx", default=str(paths.STUDENT_INFO_XLSX))
    parser.add_argument("--sheet-name", default="프로필raw")
    parser.add_argument("--score-xlsx", default=str(paths.SCORE_XLSX))
    parser.add_argument("--model", default=LLM_MODEL)
    parser.add_argument("--max-students", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="LLM 호출 없이 병합/집계만 검증")
    parser.add_argument("--workers", type=int, default=6, help="동시에 보낼 LLM 요청 수")
    parser.add_argument("--calibrate-only", action="store_true",
                        help="LLM 호출 없이, 기존 예측 CSV에 보정 점수(calibrated_score)만 다시 계산")
    for name, default in OUTPUT_DEFAULTS.items():
        parser.add_argument("--" + name.replace("_", "-"), default=None,
                            help=f"기본 {default.name} (--dry-run·--max-students면 *_trial)")
    args = parser.parse_args(argv)
    trial = (args.dry_run or args.max_students is not None) and not args.calibrate_only
    for name, default in OUTPUT_DEFAULTS.items():
        if getattr(args, name) is None:
            setattr(args, name, str(paths.trial_path(default) if trial else default))
    return args


def birth_to_yymmdd(value: Any) -> str:
    """여러 형식의 생년월일(960507, 19960507, 1996-05-07, 날짜 값)을 'YYMMDD' 문자열로 통일합니다. 알 수 없으면 ''."""
    if pd.isna(value):
        return ""
    if isinstance(value, pd.Timestamp):
        return value.strftime("%y%m%d")

    s = str(value).strip()
    if not s:
        return ""

    if re.fullmatch(r"\d+(\.0+)?", s):
        n = s.split(".")[0]
        if len(n) <= 6:
            return n.zfill(6)
        if len(n) == 8:
            return n[2:8]

    dt = pd.to_datetime(s, errors="coerce")
    if not pd.isna(dt):
        return dt.strftime("%y%m%d")

    digits = re.sub(r"[^0-9]", "", s)
    if len(digits) <= 6:
        return digits.zfill(6)
    if len(digits) == 8:
        return digits[2:8]
    return digits[-6:] if len(digits) >= 6 else ""


def score_to_level(score: float | None) -> str | None:
    """0~100 점수를 5단계 수준(하·중하·중·중상·상, 20점 간격)으로 바꿉니다. 점수가 없으면 None."""
    if score is None or pd.isna(score):
        return None
    if score < 20:
        return "하"
    if score < 40:
        return "중하"
    if score < 60:
        return "중"
    if score < 80:
        return "중상"
    return "상"


def normalize_course_value(value: Any) -> str:
    """수강 과목 응답 칸을 문자열로 정리합니다. 비어 있거나 'nan'/'none'이면 ''."""
    if pd.isna(value):
        return ""
    s = str(value).strip()
    if not s or s.lower() in {"nan", "none"}:
        return ""
    return s


def combine_course_answers(values: list[Any]) -> str:
    """여러 칸의 수강 과목 응답을 쉼표·슬래시 등으로 나눠 중복 없이 ', '로 합칩니다 (처음 나온 순서 유지)."""
    parts: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = normalize_course_value(value)
        if not text:
            continue
        for token in re.split(r"[,/;\n]+", text):
            token = token.strip()
            if not token:
                continue
            key = canon(token)
            if key in seen:
                continue
            seen.add(key)
            parts.append(token)
    return ", ".join(parts)


def load_profile_course_map(xlsx_path: str) -> dict[str, str]:
    """'프로필' 시트에서 {학생 ID: 수강 과목}을 읽습니다. 시트나 필요한 열이 없으면 빈 딕셔너리."""
    try:
        prof_df = pd.read_excel(xlsx_path, sheet_name="프로필")
    except Exception:
        return {}

    name_col = " 이름"
    birth_col = "생년월일을 적어주세요. (ex.960507)"
    course_cols = [PROFILE_COURSE_Q_BASE, f"{PROFILE_COURSE_Q_BASE}.1"]
    if not all(c in prof_df.columns for c in [name_col, birth_col, *course_cols]):
        return {}

    student_id = (prof_df[name_col].map(canon) + prof_df[birth_col].map(birth_to_yymmdd)).map(canon)
    course_df = pd.DataFrame(
        {
            "student_name": student_id,
            "courses_from_profile": prof_df[course_cols].apply(
                lambda r: combine_course_answers(r.tolist()), axis=1
            ),
        }
    )
    course_df = course_df[course_df["student_name"] != ""]
    course_df = course_df.drop_duplicates(subset=["student_name"], keep="first")
    return dict(zip(course_df["student_name"], course_df["courses_from_profile"]))


def load_student_profiles(xlsx_path: str, sheet_name: str) -> pd.DataFrame:
    """학생 정보 시트에서 학생 ID(이름+생년월일), 대학, 학과, 학점, 수강 과목을 읽습니다.

    수강 과목은 '프로필' 시트를 먼저 보고, 비어 있으면 '경수 수강 내역', '통계 수강 내역' 열로 채웁니다.

    Raises:
        ValueError: 이름·생년월일·현재 대학·현재 학과 열이 없는 경우.
    """
    df = pd.read_excel(xlsx_path, sheet_name=sheet_name)
    profile_course_map = load_profile_course_map(xlsx_path)

    required = ["이름", "생년월일", "현재 대학", "현재 학과"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"학생정보 시트 필수 컬럼 누락: {missing}")

    student_id = (df["이름"].map(canon) + df["생년월일"].map(birth_to_yymmdd)).map(canon)

    out = pd.DataFrame(
        {
            "student_name": student_id,
            "university": df["현재 대학"].astype(str).str.strip(),
            "major": df["현재 학과"].astype(str).str.strip(),
            "gpa": pd.to_numeric(df.get("학점 (4.5 환산)"), errors="coerce"),
            "courses": student_id.map(profile_course_map).fillna(""),
        }
    )

    if "경수 수강 내역" in df.columns:
        out["courses"] = np.where(
            out["courses"].eq(""),
            df["경수 수강 내역"].map(normalize_course_value),
            out["courses"],
        )
    if "통계 수강 내역" in df.columns:
        out["courses"] = np.where(
            out["courses"].eq(""),
            df["통계 수강 내역"].map(normalize_course_value),
            out["courses"],
        )

    out = out[out["student_name"] != ""]
    out = out.drop_duplicates(subset=["student_name"], keep="first")
    return out


def load_actual_scores(score_xlsx_path: str) -> pd.DataFrame:
    """stat_score.xlsx에서 학생별 실제 퀴즈 평균(0점 제외), 응시 횟수, school_label을 읽습니다.

    같은 이름이 여러 행이면 첫 행을 남깁니다.
    """
    df = pd.read_excel(score_xlsx_path)
    if "고유이름" not in df.columns:
        raise ValueError("stat_score.xlsx에 '고유이름' 컬럼이 필요합니다.")

    # 요구사항: 평균 계산 시 0점은 제외
    score_mat = score_matrix(df)

    out = pd.DataFrame(
        {
            "student_name": df["고유이름"].map(canon),
            "actual_avg_score": score_mat.mean(axis=1, skipna=True),
            "quiz_attempt_count": score_mat.notna().sum(axis=1),
            "school_label": pd.to_numeric(df["school_label"], errors="coerce")
            if "school_label" in df.columns
            else np.nan,
        }
    )
    out = out[out["student_name"] != ""]
    out = out.drop_duplicates(subset=["student_name"], keep="first")
    return out


def call_llm_predict(model: str, profile: dict[str, Any]) -> dict[str, Any]:
    """학생 프로필 하나로 LLM에 퀴즈 평균점수·수준·대학 수준을 묻고, 범위를 벗어난 값을 정리해 돌려줍니다."""
    # 이전 버전은 대학을 1순위로 보게 했으나, 실제 데이터에서 대학 등급과 퀴즈 점수의 상관은 거의 없었고(-0.1)
    # 학점·통계 계열 전공이 오히려 약한 신호를 보였습니다. 또 LLM이 점수 눈금을 몰라 하위 대학을 40점대로
    # 과하게 깎았으므로, 수강생 점수 분포를 기준으로 알려줍니다.
    system_prompt = (
        "너는 통계학 학습자 프로파일을 보고 퀴즈 평균점수를 추정하는 평가자다. "
        "반드시 JSON 객체만 출력하고 predicted_level은 ['하','중하','중','중상','상'] 중 하나로만 선택해라."
    )
    user_prompt = (
        "학생 사전정보로 통계학 퀴즈 평균점수(0~100)와 수준을 추정해줘.\n"
        "참고로 이 학원 수강생들의 퀴즈 평균은 약 70점이고, 대부분 50~85점 사이에 있어. "
        "근거가 약하면 이 범위의 가운데 쪽으로 추정해.\n"
        "다음 정보를 비슷한 비중으로 함께 고려하고, 어느 하나만으로 극단적인 점수를 주지 마.\n"
        "- 현재 대학교 수준\n"
        "- 학점 (4.5 만점 환산)\n"
        "- 전공이 통계·수학·데이터 계열인지\n"
        "- 통계·수학 관련 과목(통계학입문, 수리통계학, 회귀분석, 미적분학, 선형대수학 등) 수강 여부\n"
        "수준 구간: 하(0~19), 중하(20~39), 중(40~59), 중상(60~79), 상(80~100).\n"
        "대학교 수준 평가는 반드시 1~5 정수로 출력해. 1=최상, 2=중상, 3=중, 4=중하, 5=하.\n"
        "출력 JSON 스키마:\n"
        "{\n"
        "  \"predicted_level\": \"하|중하|중|중상|상\",\n"
        "  \"predicted_score\": 숫자,\n"
        "  \"confidence\": 0~1 숫자,\n"
        "  \"university_level_assessment\": 1~5 정수,\n"
        "  \"university_level_reason\": \"대학교 수준 판단 근거(30자 이내)\",\n"
        "  \"rationale\": \"예측 핵심 근거(30자 이내)\"\n"
        "}\n\n"
        f"학생 정보: {json.dumps(profile, ensure_ascii=False)}"
    )

    parsed = llm.chat_json(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        model=model,
    )

    pred_score = pd.to_numeric(parsed.get("predicted_score"), errors="coerce")
    pred_score = float(np.clip(pred_score, 0, 100)) if not pd.isna(pred_score) else np.nan

    conf = pd.to_numeric(parsed.get("confidence"), errors="coerce")
    conf = float(np.clip(conf, 0, 1)) if not pd.isna(conf) else np.nan

    pred_level = parsed.get("predicted_level")
    if pred_level not in LEVEL_TO_ORDINAL:
        pred_level = score_to_level(pred_score) or "중"

    university_level_assessment_raw = pd.to_numeric(parsed.get("university_level_assessment"), errors="coerce")
    university_level_assessment = np.nan
    if not pd.isna(university_level_assessment_raw):
        university_level_assessment = int(round(float(university_level_assessment_raw)))
        if university_level_assessment < 1 or university_level_assessment > 5:
            university_level_assessment = np.nan

    return {
        "predicted_level": pred_level,
        "predicted_score": pred_score,
        "confidence": conf,
        "university_level_assessment": university_level_assessment,
        "university_level_reason": str(parsed.get("university_level_reason", "")).strip()[:30],
        "rationale": str(parsed.get("rationale", "")).strip()[:30],
    }


def evaluate(df: pd.DataFrame) -> dict[str, Any]:
    """예측 점수와 실제 평균의 MAE·RMSE·상관, 수준 일치율과 순위 상관을 계산합니다."""
    valid_score = df.dropna(subset=["actual_avg_score", "predicted_score"])

    mae = rmse = pearson = spearman = None
    if len(valid_score) > 0:
        diff = valid_score["predicted_score"] - valid_score["actual_avg_score"]
        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(np.square(diff))))
        if len(valid_score) >= 2:
            pearson = float(valid_score[["predicted_score", "actual_avg_score"]].corr(method="pearson").iloc[0, 1])
            spearman = float(valid_score[["predicted_score", "actual_avg_score"]].corr(method="spearman").iloc[0, 1])

    valid_level = df.dropna(subset=["actual_level", "predicted_level"])
    level_acc = float((valid_level["actual_level"] == valid_level["predicted_level"]).mean()) if len(valid_level) else None

    ord_df = df.copy()
    ord_df["pred_ord"] = ord_df["predicted_level"].map(LEVEL_TO_ORDINAL)
    ord_df["act_ord"] = ord_df["actual_level"].map(LEVEL_TO_ORDINAL)
    ord_valid = ord_df.dropna(subset=["pred_ord", "act_ord"])
    level_ord_spearman = (
        float(ord_valid[["pred_ord", "act_ord"]].corr(method="spearman").iloc[0, 1])
        if len(ord_valid) >= 2
        else None
    )

    return {
        "n_total": int(len(df)),
        "n_valid_score_eval": int(len(valid_score)),
        "n_valid_level_eval": int(len(valid_level)),
        "mae": mae,
        "rmse": rmse,
        "pearson_corr": pearson,
        "spearman_corr": spearman,
        "level_accuracy": level_acc,
        "level_ordinal_spearman": level_ord_spearman,
    }


def _make_label_group_stats(df: pd.DataFrame, label_col: str, group_type: str) -> pd.DataFrame:
    """퀴즈 5회 이상 본 학생을 라벨 열(label_col)로 묶어 실제·예측 점수의 평균·중앙값·표준편차를 구합니다."""
    cols = [label_col, "actual_avg_score", "predicted_score", "quiz_attempt_count"]
    base = df[cols].copy()
    base = base[base["quiz_attempt_count"] >= 5]
    valid = base.dropna(subset=[label_col])

    if valid.empty:
        return pd.DataFrame(
            columns=[
                "group_type",
                "school_label_group",
                "n_students",
                "mean_actual_score",
                "median_actual_score",
                "std_actual_score",
                "mean_predicted_score",
                "median_predicted_score",
                "std_predicted_score",
                "mean_attempts",
            ]
        )

    grouped = (
        valid.groupby(label_col, as_index=False)
        .agg(
            n_students=("actual_avg_score", "size"),
            mean_actual_score=("actual_avg_score", "mean"),
            median_actual_score=("actual_avg_score", "median"),
            std_actual_score=("actual_avg_score", "std"),
            mean_predicted_score=("predicted_score", "mean"),
            median_predicted_score=("predicted_score", "median"),
            std_predicted_score=("predicted_score", "std"),
            mean_attempts=("quiz_attempt_count", "mean"),
        )
        .rename(columns={label_col: "school_label_group"})
        .sort_values("school_label_group")
    )
    grouped.insert(0, "group_type", group_type)
    return grouped


def build_school_label_group_stats(df: pd.DataFrame) -> pd.DataFrame:
    """실제 school_label과 LLM이 매긴 대학 수준 라벨 각각으로 묶은 그룹 통계를 이어 붙입니다."""
    actual_group = _make_label_group_stats(df, "school_label", "actual_school_label")
    pred_group = _make_label_group_stats(df, "school_label_prediction", "predicted_school_label")
    return pd.concat([actual_group, pred_group], ignore_index=True)


def build_profile(row: Any) -> dict[str, Any]:
    """병합된 학생 한 행(Series 또는 dict)에서 LLM에 보낼 프로필을 만듭니다."""
    return {
        "student_name": row["student_name"],
        "university": row.get("university", ""),
        "major": row.get("major", ""),
        "gpa": row.get("gpa", np.nan),
        "courses": row.get("courses", ""),
    }


def recalibrate_existing(args: argparse.Namespace) -> None:
    """LLM을 다시 부르지 않고, 이미 저장된 예측 CSV에 보정 점수만 다시 계산해 덮어씁니다."""
    if not Path(args.output_pred_csv).exists():
        raise FileNotFoundError(f"예측 파일 없음: {args.output_pred_csv}")

    pred_df = pd.read_csv(args.output_pred_csv)
    calibration = fit_calibration(pred_df)
    pred_df = apply_calibration(pred_df, calibration)
    pred_df.to_csv(args.output_pred_csv, index=False, encoding="utf-8-sig")

    summary = {}
    if Path(args.output_summary_json).exists():
        with open(args.output_summary_json, encoding="utf-8") as f:
            summary = json.load(f)
    summary["calibration"] = calibration
    with open(args.output_summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print_calibration(calibration)
    print(f"- 보정 점수 추가: {args.output_pred_csv} (calibrated_score 컬럼)")


def main() -> None:
    """CLI 진입점: 프로필과 실제 점수를 병합해 LLM 예측·보정·평가를 하고 결과 파일을 씁니다 (--dry-run, --calibrate-only 지원)."""
    args = parse_args()

    if args.calibrate_only:
        recalibrate_existing(args)
        return

    if not Path(args.student_info_xlsx).exists():
        raise FileNotFoundError(f"학생정보 파일 없음: {args.student_info_xlsx}")
    if not Path(args.score_xlsx).exists():
        raise FileNotFoundError(f"점수 파일 없음: {args.score_xlsx}")

    student_df = load_student_profiles(args.student_info_xlsx, args.sheet_name)
    score_df = load_actual_scores(args.score_xlsx)
    merged = pd.merge(student_df, score_df, on="student_name", how="inner")

    print(f"학생 프로필 수: {len(student_df)}")
    print(f"점수 데이터 수: {len(score_df)}")
    print(f"병합 수: {len(merged)}")
    print(f"실제 평균점수 존재 수: {int(merged['actual_avg_score'].notna().sum())}")

    if args.max_students is not None:
        merged = merged.head(args.max_students)
    print(f"분석 대상 학생 수: {len(merged)}")

    if args.dry_run:
        merged[["student_name", "actual_avg_score", "quiz_attempt_count", "school_label"]].to_csv(
            args.output_pred_csv, index=False, encoding="utf-8-sig"
        )
        with open(args.output_summary_json, "w", encoding="utf-8") as f:
            json.dump({"dry_run": True, "n_merged": int(len(merged))}, f, ensure_ascii=False, indent=2)
        input_payloads = [{"student_name": row["student_name"], "profile": build_profile(row)}
                          for _, row in merged.iterrows()]
        with open(args.output_input_json, "w", encoding="utf-8") as f:
            json.dump(input_payloads, f, ensure_ascii=False, indent=2)
        print("dry-run 완료")
        return

    records = merged.to_dict("records")
    profiles = [build_profile(row) for row in records]
    input_payloads = [{"student_name": p["student_name"], "profile": p} for p in profiles]

    done = itertools.count(1)

    def predict(profile: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """학생 한 명을 예측합니다. 실패하면 빈 예측과 오류 메시지를 돌려줍니다."""
        try:
            result = call_llm_predict(args.model, profile), ""
        except Exception as exc:
            result = {
                "predicted_level": None,
                "predicted_score": np.nan,
                "confidence": np.nan,
                "university_level_assessment": np.nan,
                "university_level_reason": "",
                "rationale": "",
            }, str(exc)
        n = next(done)
        if n % 10 == 0 or n == len(profiles):
            print(f"진행: {n}/{len(profiles)}")
        return result

    print(f"LLM 예측 시작 (모델 {args.model}, 동시 요청 {args.workers}개)")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        predictions = list(pool.map(predict, profiles))

    rows = []
    for row, (pred, err) in zip(records, predictions):
        actual = row.get("actual_avg_score", np.nan)
        actual_level = score_to_level(actual)

        rows.append(
            {
                "student_name": row["student_name"],
                "university": row.get("university", ""),
                "major": row.get("major", ""),
                "gpa": row.get("gpa", np.nan),
                "courses": row.get("courses", ""),
                "quiz_attempt_count": row.get("quiz_attempt_count", np.nan),
                "school_label": row.get("school_label", np.nan),
                "university_level_assessment": pred["university_level_assessment"],
                "school_label_prediction": pred["university_level_assessment"],
                "actual_avg_score": actual,
                "predicted_score": pred["predicted_score"],
                "actual_level": actual_level,
                "predicted_level": pred["predicted_level"],
                "abs_error": abs(pred["predicted_score"] - actual),
                "rationale": pred["rationale"],
                "university_level_reason": pred["university_level_reason"],
                "level_match": int(pred["predicted_level"] == actual_level)
                if pred["predicted_level"] is not None and actual_level is not None
                else np.nan,
                "university_level_match": int(pred["university_level_assessment"] == row.get("school_label"))
                if (not pd.isna(pred["university_level_assessment"]) and not pd.isna(row.get("school_label", np.nan)))
                else np.nan,
                "university_level_abs_diff": abs(pred["university_level_assessment"] - row.get("school_label"))
                if (not pd.isna(pred["university_level_assessment"]) and not pd.isna(row.get("school_label", np.nan)))
                else np.nan,
                "error": err,
            }
        )

    pred_df = pd.DataFrame(rows)
    calibration = fit_calibration(pred_df)
    pred_df = apply_calibration(pred_df, calibration)
    summary = evaluate(pred_df)
    summary["calibration"] = calibration
    group_stats = build_school_label_group_stats(pred_df)

    pred_df.to_csv(args.output_pred_csv, index=False, encoding="utf-8-sig")
    group_stats.to_csv(args.output_group_csv, index=False, encoding="utf-8-sig")
    with open(args.output_summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(args.output_input_json, "w", encoding="utf-8") as f:
        json.dump(input_payloads, f, ensure_ascii=False, indent=2)

    print("완료")
    print_calibration(calibration)
    print(f"- 학생별 결과: {args.output_pred_csv}")
    print(f"- 라벨별 그룹 통계: {args.output_group_csv}")
    print(f"- 요약 지표: {args.output_summary_json}")
    print(f"- LLM 인풋 JSON: {args.output_input_json}")


if __name__ == "__main__":
    main()
