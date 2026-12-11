"""콜드 스타트 검증: 사전정보 + 처음 k회 퀴즈로 남은 회차 평균을 얼마나 맞히는지 잽니다 (LLM 호출 없음).

    uv run python -m statrec.evaluation.cold_start

결과로 학생 수준 가중 평균의 λ(settings.LEVEL_LAMBDA)를 정했습니다.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from statrec import paths
from statrec.data_io import attempt_scores, load_quiz_attempts
from statrec.evaluation.priors import eligible_targets, load_prediction_table, loo_calibrated_priors

KS = [0, 1, 3, 5, 10]                          # 미리 알고 있다고 가정하는 퀴즈 횟수
LAMBDAS = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50]  # 가중 평균 s = (λ·사전 + k·실측) / (λ + k)
PRIOR_TYPES = ["전체 평균", "LLM 예측", "LLM 보정"]


def parse_args() -> argparse.Namespace:
    """명령줄 인자를 읽습니다."""
    parser = argparse.ArgumentParser(
        description="콜드 스타트 검증: 사전정보 + 처음 k회 퀴즈로 남은 회차 평균을 얼마나 맞히는지 (LLM 호출 없음)"
    )
    parser.add_argument("--score-xlsx", default=str(paths.SCORE_XLSX))
    parser.add_argument("--pred-csv", default=str(paths.PREDICTIONS_CSV))
    parser.add_argument("--min-attempts", type=int, default=15,
                        help="평가 대상 최소 응시 횟수 (k 최대값 10 + 채점용 남은 회차 5)")
    parser.add_argument("--output-csv", default=str(paths.COLD_START_CSV))
    return parser.parse_args()


def blend(prior: float, observed_mean: float, k: int, lam: float) -> float:
    """사전값과 처음 k회 평균의 가중 평균 (λ·사전 + k·실측) / (λ + k). k=0이면 사전값."""
    if k == 0:
        return prior
    return (lam * prior + k * observed_mean) / (lam + k)


def evaluate(seqs: dict[str, list[float]], table: pd.DataFrame, min_attempts: int) -> tuple[pd.DataFrame, list[str]]:
    """
    각 학생에 대해 처음 k회만 안다고 가정하고, 남은 회차 평균을 예측해 MAE를 구합니다.

    사전값(prior) 세 가지를 비교합니다.
    - 전체 평균 : 다른 학생들의 퀴즈 평균 (본인 제외) — "아무 정보도 없을 때"의 기준선
    - LLM 예측 : 프로필(대학·전공·학점·과목)로 LLM이 예측한 점수 그대로
    - LLM 보정 : LLM 예측을 보정식으로 평균 쪽으로 당긴 점수 (보정식은 본인 제외 학생으로 맞춤)
    """
    student_means = {name: float(np.mean(s)) for name, s in seqs.items()}
    total, count = sum(student_means.values()), len(student_means)
    targets = eligible_targets(table, seqs, min_attempts)
    calibrated = loo_calibrated_priors(table, targets)

    records = []
    for k in KS:
        errors: dict[tuple[str, float], list[float]] = {}
        for name in targets:
            seq = seqs[name]
            first, rest = seq[:k], seq[k:]
            actual = float(np.mean(rest))
            observed = float(np.mean(first)) if k else np.nan
            prior_by_type = {
                "전체 평균": (total - student_means[name]) / (count - 1),
                "LLM 예측": float(table.loc[name, "predicted"]),
                "LLM 보정": calibrated[name],
            }
            for prior_type, prior in prior_by_type.items():
                # λ = inf: 사전값만, λ = 0: 실측만 (k=0이면 사전값으로 대체)
                errors.setdefault((prior_type, np.inf), []).append(abs(prior - actual))
                errors.setdefault((prior_type, 0.0), []).append(abs((observed if k else prior) - actual))
                for lam in LAMBDAS:
                    errors.setdefault((prior_type, float(lam)), []).append(abs(blend(prior, observed, k, lam) - actual))

        for (prior_type, lam), errs in errors.items():
            records.append({"k": k, "prior": prior_type, "lambda": lam, "mae": float(np.mean(errs)), "n_students": len(errs)})
    return pd.DataFrame(records), targets


def estimate_bayes_lambda(seqs: dict[str, list[float]], table: pd.DataFrame, targets: list[str]) -> dict[str, float]:
    """
    정규분포 가정에서 최적 λ = (퀴즈 1회 점수의 학생 내 분산) / (사전값이 틀리는 정도의 분산) 입니다.
    사전값이 정확할수록(분모가 작을수록) λ가 커져 사전값을 오래 믿습니다.
    """
    within = float(np.mean([np.var(seqs[name], ddof=1) for name in targets]))
    noise_of_mean = float(np.mean([within / len(seqs[name]) for name in targets]))
    means = np.array([np.mean(seqs[name]) for name in targets])
    calibrated = loo_calibrated_priors(table, targets)

    out = {"within_student_var": within}
    for prior_type, prior in [
        ("전체 평균", np.full_like(means, means.mean())),
        ("LLM 예측", np.array([table.loc[name, "predicted"] for name in targets], dtype=float)),
        ("LLM 보정", np.array([calibrated[name] for name in targets], dtype=float)),
    ]:
        tau2 = max(float(np.mean((means - prior) ** 2)) - noise_of_mean, 1e-9)
        out[prior_type] = within / tau2
    return out


def main() -> None:
    """CLI 진입점: k·사전값·λ 조합별 MAE 표와 이론적 최적 λ를 출력하고 CSV로 저장합니다."""
    args = parse_args()
    for path in (args.score_xlsx, args.pred_csv):
        if not Path(path).exists():
            raise FileNotFoundError(f"파일 없음: {path}")

    seqs = attempt_scores(load_quiz_attempts(args.score_xlsx))
    table = load_prediction_table(args.pred_csv)
    result, targets = evaluate(seqs, table, args.min_attempts)
    result.to_csv(args.output_csv, index=False, encoding="utf-8-sig")

    print(f"평가 대상: 사전 예측이 있고 {args.min_attempts}회 이상 응시한 학생 {len(targets)}명")
    print("지표: 처음 k회를 안다고 했을 때, 남은 회차 평균 점수 예측의 평균 절대오차(점, 낮을수록 좋음)\n")

    def mae(k: int, prior: str, lam: float) -> float:
        """결과 표에서 (k, 사전값 종류, λ) 칸의 MAE를 꺼냅니다."""
        row = result[(result.k == k) & (result.prior == prior) & (result["lambda"] == lam)]
        return float(row.mae.iloc[0])

    # 사전값마다 k=1~10 평균 오차가 가장 작은 λ
    best = {}
    for prior in PRIOR_TYPES:
        sub = result[(result.prior == prior) & (result.k > 0) & result["lambda"].isin([float(l) for l in LAMBDAS])]
        best[prior] = float(sub.groupby("lambda").mae.mean().idxmin())

    blend_cols = [f"{p}+실측(λ={best[p]:g})" for p in PRIOR_TYPES]
    header = f"{'k':>3} | " + " | ".join(f"{p}만" for p in PRIOR_TYPES) + " | 실측만 | " + " | ".join(blend_cols)
    print(header)
    print("-" * (len(header) + 10))
    for k in KS:
        cells = [f"{mae(k, p, np.inf):.2f}" for p in PRIOR_TYPES]
        cells.append(f"{mae(k, 'LLM 예측', 0.0):.2f}" if k else "  -  ")
        cells += [f"{mae(k, p, best[p]):.2f}" for p in PRIOR_TYPES]
        print(f"{k:>3} | " + " | ".join(cells))

    bayes = estimate_bayes_lambda(seqs, table, targets)
    print(f"\n데이터로 추정한 이론적 최적 λ (= 학생 내 퀴즈 분산 {bayes['within_student_var']:.0f} / 사전값 오차 분산):")
    for prior in PRIOR_TYPES:
        print(f"  {prior}: λ ≈ {bayes[prior]:.1f}")
    print(f"\n- 상세 결과: {args.output_csv}")


if __name__ == "__main__":
    main()
