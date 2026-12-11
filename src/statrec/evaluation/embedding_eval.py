"""임베딩 품질 비교: 문제 하나를 쿼리로 삼아 같은 강의 문제가 위로 올라오는지 잽니다 (retrieval@k, API 호출).

    uv run python -m statrec.evaluation.embedding_eval

30-31강은 같은 강의로 셉니다 (``lectures.normalize_lecture``).
"""
import argparse
import json

import numpy as np
import pandas as pd

from statrec import llm, paths
from statrec.lectures import normalize_lecture

KS = [1, 3, 5]


def parse_args() -> argparse.Namespace:
    """명령줄 인자를 읽습니다."""
    parser = argparse.ArgumentParser(
        description="임베딩 품질 비교: 문제 하나를 쿼리로 삼아 같은 강의 문제가 위로 올라오는지 측정 (retrieval@k)"
    )
    parser.add_argument("--input-json", default=str(paths.SAMPLE_EMBEDDINGS_JSON))
    parser.add_argument("--output-csv", default=str(paths.EMBEDDING_EVAL_CSV))
    parser.add_argument("--bootstrap", type=int, default=5000)
    return parser.parse_args()


def embed_all(texts: list[str], model: str) -> np.ndarray:
    """텍스트 목록을 한 번의 요청으로 임베딩해 (문제 수 × 차원) 배열로 돌려줍니다."""
    return np.array(llm.embed_texts(texts, model), dtype=float)


def retrieval_scores(vectors: np.ndarray, labels: list[str]) -> dict[str, np.ndarray]:
    """
    문제마다 자기 자신을 뺀 나머지를 유사도 순으로 줄 세운 뒤 문제별 점수를 돌려줍니다.

    - hit@k : 상위 k개 안에 같은 강의 문제가 하나라도 있으면 1
    - precision@5 : 상위 5개 중 같은 강의 문제의 비율
    - top10_lists : 상위 10개 목록 (특정 문제가 어디에나 끼는지 보는 데 사용)
    """
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    sims = unit @ unit.T
    np.fill_diagonal(sims, -np.inf)
    order = np.argsort(-sims, axis=1)
    same = np.array(labels)[order] == np.array(labels)[:, None]

    out = {f"hit@{k}": same[:, :k].any(axis=1).astype(float) for k in KS}
    out["precision@5"] = same[:, :5].mean(axis=1)
    out["top10_lists"] = order[:, :10]
    return out


def main() -> None:
    """CLI 진입점: 임베딩 방식별 hit@k, precision@5와 방식 간 차이의 부트스트랩 구간을 출력합니다."""
    args = parse_args()
    with open(args.input_json, encoding="utf-8") as f:
        items = json.load(f)

    labels = [normalize_lecture(item["label"]) for item in items]
    filenames = [item["filename"] for item in items]
    elements = [" ".join(item.get("detected_elements", [])) for item in items]
    with_reason = [f"{e} {item.get('difficulty_reason', '')}" for e, item in zip(elements, items)]

    variants = {
        "현재 파일 (3-small, 이유+요소+난이도사유)": np.array([item["embedding"] for item in items], dtype=float),
        "3-small, 요소+난이도사유": embed_all(with_reason, "text-embedding-3-small"),
        "3-large, 요소+난이도사유": embed_all(with_reason, "text-embedding-3-large"),
        "3-small, 요소만": embed_all(elements, "text-embedding-3-small"),
        "3-large, 요소만": embed_all(elements, "text-embedding-3-large"),
    }

    scores = {name: retrieval_scores(vec, labels) for name, vec in variants.items()}

    rows = []
    for name, sc in scores.items():
        hub_counts = np.bincount(sc["top10_lists"].ravel(), minlength=len(items))
        rows.append({
            "variant": name,
            **{f"hit@{k}": float(sc[f"hit@{k}"].mean()) for k in KS},
            "precision@5": float(sc["precision@5"].mean()),
            "busiest_problem": filenames[int(hub_counts.argmax())],
            "busiest_count": int(hub_counts.max()),
        })
    table = pd.DataFrame(rows)
    table.to_csv(args.output_csv, index=False, encoding="utf-8-sig")

    print(f"문제 {len(items)}개, 강의 {len(set(labels))}개 (자기 자신 제외, 30-31강은 같은 강의로 계산)\n")
    print(f"{'방식':<34} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'prec@5':>7}  가장 자주 끼는 문제 (상위 10 목록 {len(items)}개 중)")
    for r in rows:
        print(f"{r['variant']:<34} {r['hit@1']:>6.1%} {r['hit@3']:>6.1%} {r['hit@5']:>6.1%} {r['precision@5']:>7.1%}"
              f"  {r['busiest_problem']} {r['busiest_count']}회")

    # 모델 차이가 우연인지: 문제를 복원 추출해 precision@5 차이의 95% 구간을 구합니다.
    rng = np.random.default_rng(0)
    pairs = [("3-large, 요소+난이도사유", "3-small, 요소+난이도사유"), ("3-large, 요소만", "3-small, 요소만"),
             ("3-small, 요소만", "3-small, 요소+난이도사유")]
    print("\nprecision@5 차이 (앞 - 뒤), 95% 구간:")
    for a, b in pairs:
        diff = scores[a]["precision@5"] - scores[b]["precision@5"]
        boot = [rng.choice(diff, len(diff)).mean() for _ in range(args.bootstrap)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  {a}  vs  {b}: {diff.mean():+.1%} [{lo:+.1%}, {hi:+.1%}]")

    print(f"\n- 요약 저장: {args.output_csv}")


if __name__ == "__main__":
    main()
