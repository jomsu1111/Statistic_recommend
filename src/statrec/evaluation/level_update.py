"""정오답 기반 수준 갱신 검증: 처음 k회 퀴즈로 이후 회차별 점수를 얼마나 맞히는지 잽니다 (LLM 호출 없음).

    uv run python -m statrec.evaluation.level_update

결과의 정답 확률 모형 계수가 settings.OX_SLOPE, OX_INTERCEPT입니다.
"""
import argparse
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from statrec import paths
from statrec.data_io import load_difficulty_map, load_quiz_attempts
from statrec.evaluation.priors import difficulty_mapper, eligible_targets, load_prediction_table, loo_calibrated_priors
from statrec.level import blend_student_level, correct_probability, update_target_with_results
from statrec.settings import SIGMA_PRIOR

KS = [0, 1, 3, 5, 10]
TEST_START = 10  # 11회차 이후를 맞힐 대상으로 씁니다.


def parse_args() -> argparse.Namespace:
    """명령줄 인자를 읽습니다."""
    parser = argparse.ArgumentParser(
        description="정오답 기반 수준 갱신 검증: 처음 k회 퀴즈로 이후 회차별 점수를 얼마나 맞히는지 (LLM 호출 없음)"
    )
    parser.add_argument("--score-xlsx", default=str(paths.SCORE_XLSX))
    parser.add_argument("--pred-csv", default=str(paths.PREDICTIONS_CSV))
    parser.add_argument("--multilabel-csv", default=str(paths.MULTILABEL_CSV))
    parser.add_argument("--min-attempts", type=int, default=15)
    return parser.parse_args()


def fit_model(seqs: dict[str, list[tuple[int, float]]], quiz_d: dict[int, float],
              to_difficulty: Callable[[float], float], exclude: set[str]) -> tuple[float, float, int]:
    """평가 대상이 아닌 학생들로 logit(점수) = 절편 + 기울기 × (수준 - 회차 난이도)를 맞춥니다.

    Returns:
        (기울기, 절편, 맞춤에 쓴 학생×회차 관측 수)
    """
    rows = []
    for name, seq in seqs.items():
        if name in exclude or len(seq) < 5:
            continue
        theta = to_difficulty(np.mean([s for _, s in seq]) / 10.0)
        rows += [(theta - quiz_d[q], s / 100.0) for q, s in seq if q in quiz_d]
    gap, score = np.array(rows).T
    score = np.clip(score, 0.01, 0.99)

    def loss(w: np.ndarray) -> float:
        """점수 비율을 목표로 한 로지스틱 교차 엔트로피 평균."""
        z = w[0] + w[1] * gap
        return np.mean(score * np.logaddexp(0, -z) + (1 - score) * np.logaddexp(0, z))

    intercept, slope = minimize(loss, [1.0, 0.3]).x
    return float(slope), float(intercept), len(rows)


def main() -> None:
    """CLI 진입점: 세 가지 예측 방식의 오차, 불확실성 보정 상태, 부트스트랩 구간을 출력합니다."""
    args = parse_args()
    seqs = load_quiz_attempts(args.score_xlsx)
    table = load_prediction_table(args.pred_csv)
    targets = eligible_targets(table, seqs, args.min_attempts)
    priors = loo_calibrated_priors(table, targets)
    to_difficulty = difficulty_mapper(args.pred_csv, args.multilabel_csv)
    difficulty_map = load_difficulty_map(args.multilabel_csv)
    diffs = list(difficulty_map.values())

    problems = pd.DataFrame({"f": list(difficulty_map), "d": diffs})
    problems["q"] = problems["f"].str.extract(r"^(\d+)-")[0].astype(int)
    quiz_d = problems.groupby("q")["d"].mean().to_dict()
    quiz_m = problems.groupby("q")["d"].size().to_dict()

    slope, intercept, n_obs = fit_model(seqs, quiz_d, to_difficulty, set(targets))
    print(f"맞춘 모형 (평가 대상 제외, 학생×회차 {n_obs}건): 정답 확률 = logistic({intercept:.2f} + {slope:.2f} × (수준 - 난이도))")

    methods = ["평평한 예측", "실측 평균 → 난이도 반영", "베이지안 갱신"]
    errors = {m: {k: [] for k in KS} for m in methods}
    signed = {m: {k: [] for k in KS} for m in methods}
    for name in targets:
        seq = seqs[name]
        test = [(q, s) for q, s in seq[TEST_START:] if q in quiz_d]
        if not test:
            continue
        prior_mean = to_difficulty(priors[name] / 10.0)
        for k in KS:
            first = seq[:k]
            observed = float(np.mean([s for _, s in first])) if k else np.nan
            blended = blend_student_level(priors[name], observed, k)
            results = [(quiz_d[q], s / 100.0, quiz_m[q]) for q, s in first if q in quiz_d]
            theta, _ = update_target_with_results(prior_mean, SIGMA_PRIOR, results, slope, intercept) if results else (prior_mean, 0)
            preds = {
                "평평한 예측": lambda d: blended * 10.0,
                "실측 평균 → 난이도 반영": lambda d: 100.0 * correct_probability(to_difficulty(blended), d, slope, intercept),
                "베이지안 갱신": lambda d: 100.0 * correct_probability(theta, d, slope, intercept),
            }
            for m, f in preds.items():
                diff = [f(quiz_d[q]) - s for q, s in test]
                errors[m][k].append(np.mean(np.abs(diff)))
                signed[m][k].append(np.mean(diff))

    print(f"\n평가: {len(targets)}명, 11회차 이후 회차별 점수 예측의 평균 절대오차 (괄호는 치우침, +면 높게 예측)\n")
    print(f"{'처음 k회':>6} | " + " | ".join(f"{m:^22}" for m in methods))
    for k in KS:
        print(f"{k:>6} | " + " | ".join(f"{np.mean(errors[m][k]):>12.2f} ({np.mean(signed[m][k]):+.2f})      " for m in methods))

    # 계산한 불확실성이 실제 오차와 맞는지: (처음 k회 추정 - 11회차 이후 추정) / 두 폭의 합성. 표준편차가 1이면 정확합니다.
    print("\n계산한 불확실성과 실제 오차 비교 (표준편차가 1에 가까우면 맞음):")
    for k in KS:
        z, widths = [], []
        for name in targets:
            seq = seqs[name]
            later = [(quiz_d[q], s / 100.0, quiz_m[q]) for q, s in seq[TEST_START:] if q in quiz_d]
            if not later:
                continue
            first = [(quiz_d[q], s / 100.0, quiz_m[q]) for q, s in seq[:k] if q in quiz_d]
            prior_mean = to_difficulty(priors[name] / 10.0)
            mean, sd = update_target_with_results(prior_mean, SIGMA_PRIOR, first, slope, intercept)
            later_mean, later_sd = update_target_with_results(5.5, 10.0, later, slope, intercept)
            z.append((mean - later_mean) / np.hypot(sd, later_sd))
            widths.append(sd)
        print(f"  k={k:>2}: 평균 불확실성 ±{np.mean(widths):.2f}, 표준편차 {np.std(z):.2f}, 평균 {np.mean(z):+.2f}")

    rng = np.random.default_rng(0)
    print("\n베이지안 갱신이 '실측 평균 → 난이도 반영'보다 줄인 오차 (95% 구간):")
    for k in KS[1:]:
        d = np.array(errors[methods[1]][k]) - np.array(errors[methods[2]][k])
        boot = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        print(f"  k={k:>2}: {d.mean():+.2f}점 [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}]")


if __name__ == "__main__":
    main()
