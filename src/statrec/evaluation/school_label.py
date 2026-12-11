"""school_label(학교 등급 라벨)과 실제 퀴즈 평균의 상관을 분석합니다 (LLM 호출 없음).

    uv run python -m statrec.evaluation.school_label
"""
import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from statrec import paths
from statrec.data_io import score_matrix


def parse_args() -> argparse.Namespace:
    """명령줄 인자를 읽습니다."""
    parser = argparse.ArgumentParser(description="school_label과 실제 점수 상관 분석 (LLM 호출 없음)")
    parser.add_argument("--score-xlsx", default=str(paths.SCORE_XLSX))
    parser.add_argument("--output-summary-csv", default=str(paths.SCHOOL_LABEL_SUMMARY_CSV))
    parser.add_argument("--output-group-csv", default=str(paths.SCHOOL_LABEL_CORR_GROUP_CSV))
    return parser.parse_args()


def load_score_df(path: str) -> pd.DataFrame:
    """학생별 school_label, 실제 퀴즈 평균(0점 제외), 응시 횟수를 읽습니다."""
    df = pd.read_excel(path)
    if "school_label" not in df.columns:
        raise ValueError("stat_score.xlsx에 'school_label' 컬럼이 필요합니다.")

    score_mat = score_matrix(df)

    out = pd.DataFrame(
        {
            "school_label": pd.to_numeric(df["school_label"], errors="coerce"),
            "actual_avg_score": score_mat.mean(axis=1, skipna=True),
            "quiz_attempt_count": score_mat.notna().sum(axis=1),
        }
    )
    return out


def analyze(df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """퀴즈 5회 이상 본 학생으로 라벨-점수 상관(피어슨·스피어먼)과 라벨별 통계를 구합니다."""
    filtered = df[df["quiz_attempt_count"] >= 5].copy()
    valid = filtered.dropna(subset=["school_label", "actual_avg_score"]).copy()

    pearson = spearman = None
    if len(valid) >= 2:
        pearson = float(valid[["school_label", "actual_avg_score"]].corr(method="pearson").iloc[0, 1])
        spearman = float(valid[["school_label", "actual_avg_score"]].corr(method="spearman").iloc[0, 1])

    valid["school_rank_high_is_better"] = 6 - valid["school_label"]
    rank_pearson = rank_spearman = None
    if len(valid) >= 2:
        rank_pearson = float(valid[["school_rank_high_is_better", "actual_avg_score"]].corr(method="pearson").iloc[0, 1])
        rank_spearman = float(
            valid[["school_rank_high_is_better", "actual_avg_score"]].corr(method="spearman").iloc[0, 1]
        )

    group = (
        valid.groupby("school_label", as_index=False)
        .agg(
            n_students=("actual_avg_score", "size"),
            mean_score=("actual_avg_score", "mean"),
            median_score=("actual_avg_score", "median"),
            std_score=("actual_avg_score", "std"),
            mean_attempts=("quiz_attempt_count", "mean"),
        )
        .sort_values("school_label")
    )

    summary = {
        "n_total": int(len(df)),
        "n_quiz_attempt_ge_5": int(len(filtered)),
        "n_valid": int(len(valid)),
        "pearson_school_label_vs_score": pearson,
        "spearman_school_label_vs_score": spearman,
        "pearson_school_rank_vs_score": rank_pearson,
        "spearman_school_rank_vs_score": rank_spearman,
        "note": "quiz_attempt_count >= 5만 분석. school_label은 숫자가 작을수록 상위(1=최상). rank는 6-label로 변환.",
    }
    return summary, group


def main() -> None:
    """CLI 진입점: 상관 요약과 라벨별 통계를 CSV로 저장합니다."""
    args = parse_args()
    if not Path(args.score_xlsx).exists():
        raise FileNotFoundError(f"점수 파일 없음: {args.score_xlsx}")

    df = load_score_df(args.score_xlsx)
    summary, group = analyze(df)

    pd.DataFrame([summary]).to_csv(args.output_summary_csv, index=False, encoding="utf-8-sig")
    group.to_csv(args.output_group_csv, index=False, encoding="utf-8-sig")

    print("완료")
    print(f"- 요약: {args.output_summary_csv}")
    print(f"- 라벨별 통계: {args.output_group_csv}")


if __name__ == "__main__":
    main()
