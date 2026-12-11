"""σ 근거: 퀴즈를 k회 봤을 때 타겟 난이도 추정이 실제로 얼마나 틀리는지 측정합니다 (LLM 호출 없음).

    uv run python -m statrec.evaluation.sigma

결과의 σ0가 settings.SIGMA_PRIOR(타겟 사전분포의 폭)입니다.
"""
import argparse

import numpy as np

from statrec import paths
from statrec.data_io import attempt_scores, load_quiz_attempts
from statrec.evaluation.priors import difficulty_mapper, eligible_targets, load_prediction_table, loo_calibrated_priors
from statrec.level import blend_student_level
from statrec.settings import LEVEL_LAMBDA

KS = [0, 1, 3, 5, 10]  # 미리 알고 있다고 가정하는 퀴즈 횟수
REF_START = 10         # 11회차 이후 평균을 '실제 수준'의 기준으로 씁니다 (k 최대값과 겹치지 않게)


def parse_args() -> argparse.Namespace:
    """명령줄 인자를 읽습니다."""
    parser = argparse.ArgumentParser(
        description="σ 근거: 퀴즈를 k회 봤을 때 타겟 난이도 추정이 실제로 얼마나 틀리는지 측정 (LLM 호출 없음)"
    )
    parser.add_argument("--score-xlsx", default=str(paths.SCORE_XLSX))
    parser.add_argument("--pred-csv", default=str(paths.PREDICTIONS_CSV))
    parser.add_argument("--multilabel-csv", default=str(paths.MULTILABEL_CSV))
    parser.add_argument("--min-attempts", type=int, default=15,
                        help="평가 대상 최소 응시 횟수 (k 최대값 10 + 기준용 남은 회차 5)")
    return parser.parse_args()


def main() -> None:
    """CLI 진입점: k별 타겟 난이도 오차를 측정하고 σ0를 맞춰 출력합니다."""
    args = parse_args()
    seqs = attempt_scores(load_quiz_attempts(args.score_xlsx))
    table = load_prediction_table(args.pred_csv)
    targets = eligible_targets(table, seqs, args.min_attempts)
    priors = loo_calibrated_priors(table, targets)

    # 추천 엔진과 똑같이 '전체 학생 중 백분위 → 같은 백분위의 문제 난이도'로 타겟을 정합니다.
    to_difficulty = difficulty_mapper(args.pred_csv, args.multilabel_csv)

    errors = {k: [] for k in KS}
    split_half = []
    for name in targets:
        seq = seqs[name]
        rest = seq[REF_START:]
        reference = to_difficulty(np.mean(rest) / 10.0)
        for k in KS:
            observed = float(np.mean(seq[:k])) if k else np.nan
            estimate = to_difficulty(blend_student_level(priors[name], observed, k))
            errors[k].append(estimate - reference)
        # 기준 자체의 흔들림: 기준 회차를 번갈아 두 묶음으로 나눠 각각 타겟을 구하고 차이를 봅니다.
        split_half.append(to_difficulty(np.mean(rest[0::2]) / 10.0) - to_difficulty(np.mean(rest[1::2]) / 10.0))

    # 두 묶음 차이의 분산 = 2 × (절반 묶음의 분산), 전체 기준의 분산 ≈ 절반 묶음의 분산 / 2
    reference_var = float(np.var(split_half)) / 4

    measured = {k: float(np.sqrt(np.mean(np.square(errors[k])))) for k in KS}
    corrected = {k: float(np.sqrt(max(measured[k] ** 2 - reference_var, 0.0))) for k in KS}

    # 베이지안 정규 모형에서 추정 오차의 분산은 λ / (λ + k)에 비례해 줄어듭니다 (λ = 학생 수준 가중 평균의 λ).
    # 같은 λ로 σ0²(k=0일 때 오차 분산)를 최소제곱으로 맞춥니다.
    shrink = np.array([LEVEL_LAMBDA / (LEVEL_LAMBDA + k) for k in KS])
    observed_var = np.array([corrected[k] ** 2 for k in KS])
    sigma0 = float(np.sqrt((shrink @ observed_var) / (shrink @ shrink)))

    print(f"평가 대상: 사전 예측이 있고 {args.min_attempts}회 이상 응시한 학생 {len(targets)}명")
    print(f"기준: 11회차 이후 평균으로 정한 타겟 난이도. 기준 자체의 흔들림(표준편차) ≈ {np.sqrt(reference_var):.2f}\n")
    print(f"{'처음 k회':>8} | {'측정 오차':>8} | {'흔들림 제외':>10} | {'모형 예측':>8} | {'치우침':>6}")
    print("-" * 56)
    for k, s in zip(KS, shrink):
        print(f"{k:>8} | {measured[k]:>8.2f} | {corrected[k]:>10.2f} | {sigma0 * np.sqrt(s):>8.2f} | {np.mean(errors[k]):>+6.2f}")
    print("(오차 단위: 난이도 점수. 치우침 = 추정 타겟 - 실제 타겟의 평균, +면 실제보다 어렵게 잡음)")

    print(f"\n맞춘 결과: σ0(기록 없을 때 타겟 오차) ≈ {sigma0:.2f},  λ = {LEVEL_LAMBDA} (학생 수준 가중 평균과 같은 값)")
    print("src/statrec/settings.py의 SIGMA_PRIOR(타겟 사전분포의 폭)는 위의 σ0입니다.")


if __name__ == "__main__":
    main()
