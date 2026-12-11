"""문제 DB 구축: 문제 이미지를 GPT로 강의 분류(Top-3) + 난이도 추정하고, 추천 검색용 임베딩을 만듭니다.

    uv run python -m statrec.problem_db --limit 5   # 앞의 5개만 (테스트용)

출력: ``data/multilabel_results.csv`` (분류·난이도·채점), ``data/embeddings/sample_embeddings.json`` (임베딩).
정답 강의(ground_truth.csv)는 모델에 알려주지 않고, 응답을 받은 뒤 채점에만 씁니다.
"""
import argparse
import base64
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd

from statrec import llm, paths
from statrec.lectures import guide_text, normalize_lecture

_PROMPT_HEAD = """
당신은 통계학 전문가입니다. 이미지를 보고 가장 가능성 높은 상위 3개 강의(Top-3)를 분류하고 문제의 난이도를 산정하세요.

### [강의 목록 및 상세 판별 가이드]
"""

_PROMPT_TAIL = """

### [난이도 산정 가이드라인 (Regression)]
제시된 문제들 사이의 '상대적 난이도'를 극대화하여 1.0~10.0 사이의 실수를 부여하십시오.
현재 데이터셋 내에서 가장 까다로운 문제를 9.0점 이상의 기준으로 삼아 점수를 넓게 분포시키십시오.

1. 1.0 ~ 4.0 (하 - 기초):
   - 단순 용어 확인 및 공식에 수치 1개를 대입하여 1단계 내에 즉시 풀리는 수준.
2. 4.0 ~ 7.0 (중 - 응용):
   - 개념의 정의를 명확히 이해해야 하며, 2단계 이상의 수식 전개가 필요한 수준.
   - 여러 수식을 조합하거나 주어진 조건에서 새로운 중간 수치를 유도해야 하면 6~7점대에 배치하십시오.
3. 7.0 ~ 10.0 (상 - 심화):
   - 3단계 이상의 복잡한 계산이 필요하거나, 서로 다른 2개 이상의 통계적 개념이 결합된 경우.
   - 우리 데이터셋 상위 10%에 해당하는 난이도는 반드시 9.0점 부근으로 평가하십시오.

### [분류 핵심 지침]
1. 주차별 관계성 인지: 강의 번호가 인접할수록 주제가 밀접함을 고려하시오.
2. 시각적 특징 분석: 그래프, 도식, 표가 포함된 경우 이를 수식과 결합하여 분석하십시오.
3. 추론 과정: 이미지에서 발견된 수학적 기호(LaTeX), 키워드를 나열한 뒤 최종 강의 번호를 도출하십시오.

### [출력 형식]
반드시 아래 JSON format으로 한국어로 응답하십시오:
{
  "top_predictions": [
    {"lecture_num": 정수, "probability": 실수, "reason": "문구"},
    {"lecture_num": 정수, "probability": 실수, "reason": "문구"},
    {"lecture_num": 정수, "probability": 실수, "reason": "문구"}
  ],
  "difficulty_score": 실수,
  "difficulty_reason": "난이도 결정 사유",
  "detected_elements": ["키워드1", "수식1"]
}
"""

CLASSIFY_PROMPT = _PROMPT_HEAD + guide_text() + _PROMPT_TAIL

CSV_HEADER = [
    '파일명', '실제정답',
    'Top1_번호', 'Top1_확률',
    'Top2_번호', 'Top2_확률',
    'Top3_번호', 'Top3_확률',
    '난이도점수', '난이도사유', 'Top1일치여부', 'Top3포함여부',
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """명령줄 인자를 읽습니다.

    ``--limit``으로 일부만 돌리는 시험 실행은, 출력 경로를 직접 주지 않으면 ``*_trial`` 파일에 씁니다.
    전체 문제 DB(``multilabel_results.csv``, ``sample_embeddings.json``)를 일부 결과로 덮어쓰지 않기 위해서입니다.
    """
    parser = argparse.ArgumentParser(description="문제 이미지 강의 분류 + 난이도 추정 + 임베딩 추출")
    parser.add_argument("--image-dir", default=str(paths.TEST_PROBLEMS_DIR))
    parser.add_argument("--gt-file", default=str(paths.GROUND_TRUTH_CSV))
    parser.add_argument("--output-csv", default=None,
                        help=f"기본 {paths.MULTILABEL_CSV.name} (--limit이면 *_trial)")
    parser.add_argument("--output-json", default=None,
                        help=f"기본 {paths.SAMPLE_EMBEDDINGS_JSON.name} (--limit이면 *_trial)")
    parser.add_argument("--limit", type=int, default=None, help="앞에서부터 N개만 처리 (시험용, 결과는 *_trial 파일)")
    parser.add_argument("--workers", type=int, default=6, help="동시에 보낼 API 요청 수")
    args = parser.parse_args(argv)
    trial = args.limit is not None
    for name, default in [("output_csv", paths.MULTILABEL_CSV), ("output_json", paths.SAMPLE_EMBEDDINGS_JSON)]:
        if getattr(args, name) is None:
            setattr(args, name, str(paths.trial_path(default) if trial else default))
    return args


def classify_image(image_path: str, prompt: str = CLASSIFY_PROMPT) -> dict[str, Any]:
    """문제 이미지 한 장을 GPT에 보내 강의 Top-3, 난이도, 탐지 요소를 JSON으로 받습니다.

    정답 강의는 모델에 알려주지 않습니다. 맞았는지는 응답을 받은 뒤 코드에서 채점합니다.
    """
    with open(image_path, "rb") as f:
        base64_image = base64.b64encode(f.read()).decode('utf-8')

    return llm.chat_json([
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
            ],
        }
    ])


def process_one(filename: str, image_dir: str,
                ground_truth: dict[str, Any]) -> tuple[list[Any], dict[str, Any]] | None:
    """이미지 1장을 분류·채점하고 임베딩까지 만듭니다.

    Returns:
        (CSV 한 행, 임베딩 JSON 항목). 분류나 임베딩이 실패하면 None.
    """
    correct_ans = ground_truth.get(filename, "Unknown")
    try:
        result = llm.with_retry(lambda: classify_image(os.path.join(image_dir, filename)))
    except Exception as e:
        print(f"[실패] {filename} 분류 오류: {e}")
        return None
    if "top_predictions" not in result:
        print(f"[실패] {filename} 응답에 top_predictions 없음")
        return None

    preds = result['top_predictions']
    # 데이터가 3개 미만일 경우를 대비한 패딩 처리
    while len(preds) < 3:
        preds.append({"lecture_num": None, "probability": 0, "reason": ""})

    if correct_ans == "Unknown":
        top1_hit = top3_hit = "-"
    else:
        answer = normalize_lecture(correct_ans)
        pred_labels = [normalize_lecture(p['lecture_num']) for p in preds[:3]]
        top1_hit = "Y" if pred_labels[0] == answer else "N"
        top3_hit = "Y" if answer in pred_labels else "N"

    row = [
        filename, correct_ans,
        preds[0]['lecture_num'], preds[0]['probability'],
        preds[1]['lecture_num'], preds[1]['probability'],
        preds[2]['lecture_num'], preds[2]['probability'],
        result.get('difficulty_score'), result.get('difficulty_reason'),
        top1_hit, top3_hit,
    ]

    # 임베딩 텍스트: 1순위 분류 근거 + 탐지 요소 + 난이도 사유 (정답 강의 번호는 넣지 않음)
    embedding_text = f"{preds[0]['reason']} {' '.join(result.get('detected_elements', []))} {result.get('difficulty_reason')}"
    try:
        sample_embedding = llm.with_retry(lambda: llm.get_embedding(embedding_text))
    except Exception as e:
        print(f"[실패] {filename} 임베딩 오류: {e}")
        return None

    sample = {
        "filename": filename,
        "label": correct_ans,
        "top1_pred": preds[0]['lecture_num'],
        "difficulty_score": result.get('difficulty_score'),
        "difficulty_reason": result.get('difficulty_reason'),
        "detected_elements": result.get('detected_elements', []),
        "embedding": sample_embedding,
    }
    print(f"[완료] {filename}  정답={correct_ans}  Top1={preds[0]['lecture_num']}")
    return row, sample


def main() -> None:
    """CLI 진입점: 이미지 폴더 전체를 병렬로 처리해 CSV와 임베딩 JSON을 쓰고 정확도를 출력합니다."""
    args = parse_args()

    # 정답지 로드 (채점에만 사용)
    try:
        df_gt = pd.read_csv(args.gt_file)
        ground_truth = dict(zip(df_gt['filename'], df_gt['label']))
    except Exception:
        ground_truth = {}

    image_files = sorted([f for f in os.listdir(args.image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    if args.limit is not None:
        image_files = image_files[:args.limit]

    print(f"전수 조사 및 임베딩 추출 시작! (총 {len(image_files)}개, 동시 요청 {args.workers}개)")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda f: process_one(f, args.image_dir, ground_truth), image_files))

    done = [r for r in results if r is not None]
    failed = [f for f, r in zip(image_files, results) if r is None]

    with open(args.output_csv, mode='w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        writer.writerows(row for row, _ in done)

    with open(args.output_json, "w", encoding="utf-8") as jf:
        json.dump([sample for _, sample in done], jf, ensure_ascii=False, indent=2)

    graded = [row for row, _ in done if row[-1] != "-"]
    if graded:
        top1 = sum(row[-2] == "Y" for row in graded) / len(graded)
        top3 = sum(row[-1] == "Y" for row in graded) / len(graded)
        print(f"\n채점 대상 {len(graded)}개  |  Top-1 정확도 {top1:.1%}  |  Top-3 포함률 {top3:.1%}")
    if failed:
        print(f"실패 {len(failed)}개: {', '.join(failed)}")

    print(f"\n완료! '{args.output_csv}', '{args.output_json}' 파일이 생성되었습니다.")


if __name__ == "__main__":
    main()
