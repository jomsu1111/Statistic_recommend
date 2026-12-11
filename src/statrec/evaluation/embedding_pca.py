"""문제 임베딩을 PCA 2차원으로 그려, 같은 강의 문제끼리 모이는지 눈으로 확인합니다 (API 호출 없음).

    uv run python -m statrec.evaluation.embedding_pca
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from statrec import paths


def parse_args() -> argparse.Namespace:
    """명령줄 인자를 읽습니다."""
    parser = argparse.ArgumentParser(description="sample_embeddings.json 기반 PCA 시각화")
    parser.add_argument("--input-json", default=str(paths.SAMPLE_EMBEDDINGS_JSON))
    parser.add_argument("--output-png", default=str(paths.PCA_PNG))
    return parser.parse_args()


def main() -> None:
    """CLI 진입점: 분류가 맞은 문제만 골라 PCA 산점도를 PNG로 저장하고 화면에 띄웁니다."""
    args = parse_args()

    input_path = Path(args.input_json)
    if not input_path.exists():
        raise FileNotFoundError(f"입력 파일이 없습니다: {input_path}")

    with input_path.open("r", encoding="utf-8") as f:
        sample_data = json.load(f)

    # 정답 샘플(top1_pred == label)만 추출
    correct_samples = [s for s in sample_data if str(s.get("label")) == str(s.get("top1_pred"))]
    if len(correct_samples) < 2:
        raise ValueError(f"PCA를 위해 최소 2개 샘플이 필요합니다. 현재 정답 샘플 수: {len(correct_samples)}")

    correct_embeddings = np.array([s["embedding"] for s in correct_samples], dtype=float)

    pca = PCA(n_components=2, random_state=0)  # 고정하지 않으면 실행할 때마다 그림이 조금씩 달라집니다
    sample_coords = pca.fit_transform(correct_embeddings)

    plt.figure(figsize=(18, 12))

    unique_labels = sorted({str(s["label"]) for s in correct_samples})
    cmap = plt.get_cmap("tab20", len(unique_labels))
    label_to_color = {label: cmap(i) for i, label in enumerate(unique_labels)}

    for i, sample in enumerate(correct_samples):
        label = str(sample["label"])
        plt.scatter(sample_coords[i, 0], sample_coords[i, 1], color=label_to_color[label], s=100, alpha=0.6)
        plt.annotate(
            f"{sample['filename']}(Ch.{label})",
            (sample_coords[i, 0], sample_coords[i, 1]),
            fontsize=8,
            alpha=0.7,
            xytext=(3, 3),
            textcoords="offset points",
        )

    plt.title("Sample-Only Clusters: Internal Consistency Check", fontsize=20)
    plt.grid(True, linestyle="--", alpha=0.3)

    output_path = Path(args.output_png)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    print(f"문제 전용 클러스터 지도가 저장되었습니다: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
