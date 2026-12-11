"""오답 로그 기반 취약 주제 분석과 두 단계 문제 추천 (메인 엔진).

    uv run python -m statrec.recommender --student 학생A --top-k 3

흐름: 오답 로그 → LLM이 취약 주제별로 묶고 검색 쿼리 작성 → 주제별 쿼리 임베딩 →
1단계 후보 선택(틀린 단원 + 유사도 범위) → 2단계 유사도 × 난이도 적합도 → 주제별 Top-K.
"""
import argparse
from os import PathLike
from typing import Any

from statrec import llm, paths
from statrec.data_io import load_difficulty_map, load_embeddings, load_student_logs, solved_filenames
from statrec.lectures import normalize_lecture
from statrec.level import resolve_level
from statrec.scoring import allocate_slots, score_problems, select_candidates
from statrec.settings import DEFAULT_STUDENT, SIMILARITY_MARGIN

FALLBACK_TOPIC = {
    "topic": "전반적인 통계학 개념 복습",
    "error_pattern": "취약점 없음",
    "search_query": "통계학 전반의 핵심 개념을 다루는 연습 문제",
    "count": 1,
    "chapters": [],
}


def _to_log_id(value: Any, n_logs: int) -> int | None:
    """LLM이 돌려준 로그 번호를 1~n_logs 범위의 정수로 바꿉니다. 바꿀 수 없거나 범위 밖이면 None."""
    try:
        i = int(value)
    except (TypeError, ValueError):
        return None
    return i if 1 <= i <= n_logs else None


def analyze_student_logs(csv_path: str | PathLike, student_id: str | None = None) -> list[dict[str, Any]]:
    """CSV의 오답 기록을 LLM이 취약 주제별로 묶고, 주제마다 검색 쿼리를 만듭니다.

    여러 주제를 쿼리 하나에 섞으면 어느 주제와도 유사도가 낮아지므로 주제별로 나눕니다.
    오답이 없거나 쓸 수 있는 주제가 없으면 FALLBACK_TOPIC 하나를 돌려줍니다.

    Returns:
        [{"topic", "error_pattern", "search_query", "count", "chapters"}, ...] (오답 건수가 많은 순).
        count는 그 주제로 묶인 오답 로그 수(LLM이 돌려준 로그 번호로 셉니다),
        chapters는 그 로그들에 적힌 단원입니다 (1단계 후보를 이 단원 문제로 좁힙니다).
    """
    df = load_student_logs(csv_path, student_id)
    # 'X'와 'x'를 모두 오답으로 봅니다. 사유가 비어 있는 행도 버리지 않습니다.
    is_wrong = df['result'].astype(str).str.strip().str.upper() == 'X'
    failed_logs = df[is_wrong].fillna({'reason': '사유 없음'}).to_dict('records')

    if not failed_logs:
        return [dict(FALLBACK_TOPIC)]

    context = "\n".join([f"{i}. {log['chapter']}: {log['reason']}" for i, log in enumerate(failed_logs, 1)])

    analysis = llm.chat_json([
        {"role": "system", "content": "너는 학생의 오답 로그를 분석하여 수학적 취약점을 도출하고 맞춤형 문제 검색용 쿼리를 만드는 전문가야."},
        {"role": "user", "content": (
            f"다음 학생의 오답 로그를 분석해줘. 앞의 숫자는 로그 번호야:\n{context}\n\n"
            "같은 개념이나 풀이 기술에서 나온 오답끼리 묶어서 취약 주제를 1~4개로 정리해줘.\n"
            "대학 수준이나 등급에 대한 언급은 배제하고 오직 문제의 개념과 풀이 기술에만 집중해.\n"
            "search_query는 그 주제의 연습 문제를 찾기 위한 한 문장이야. "
            "'야코비안을 이용해 변환된 확률변수의 PDF를 구하는 문제'처럼 문제를 설명하는 문장으로 쓰고, 다른 주제 내용은 섞지 마.\n"
            "log_ids에는 그 주제로 묶은 로그 번호를 모두 적어.\n"
            "반드시 아래 JSON 형식으로만 답해:\n"
            '{"topics": [{"topic": "주제 이름", "error_pattern": "취약 패턴", "search_query": "검색 쿼리", "log_ids": [1, 2]}]}'
        )},
    ])

    topics = []
    for t in analysis.get("topics", []):
        query = str(t.get("search_query", "")).strip()
        if not query:
            continue
        log_ids = {i for i in (_to_log_id(v, len(failed_logs)) for v in t.get("log_ids", [])) if i is not None}
        topics.append({
            "topic": str(t.get("topic", "")).strip(),
            "error_pattern": str(t.get("error_pattern", "")).strip(),
            "search_query": query,
            "count": max(len(log_ids), 1),
            "chapters": sorted({normalize_lecture(failed_logs[i - 1]['chapter']) for i in log_ids} - {""}),
        })

    topics.sort(key=lambda t: t["count"], reverse=True)
    return topics or [dict(FALLBACK_TOPIC)]


def recommend(csv_path: str | PathLike,
              data_path: str | PathLike = paths.SAMPLE_EMBEDDINGS_JSON,
              student_name: str | None = None,
              top_k: int = 3,
              assume_new_student: bool = False) -> dict[str, Any]:
    """취약 주제 분석 → 주제별 검색 → (학생 정보가 있으면) Difficulty-Aware Scoring까지 수행합니다.

    추천은 두 단계로 합니다.
      1단계 (관련도)         : 취약 주제의 틀린 단원 문제 중 유사도 1위와 SIMILARITY_MARGIN 이내인 문제를 후보로 고릅니다
                               (최대 CANDIDATE_POOL개).
      2단계 (베이지안 난이도): 후보 안에서 final_score = cosine × fit 으로 순위를 매깁니다.
    1단계가 없으면 난이도만 맞고 주제와 무관한 문제가 올라옵니다. 유사도는 문제들 사이에서
    0.4~0.6 정도로 차이가 작은데, 난이도 적합도는 0~1로 크게 움직이기 때문입니다.

    student_name을 주면 그 학생의 오답만 분석하고, 로그에 파일명이 적힌 문제는 추천에서 뺍니다.
    출력은 ``run_explainable_recommendation``이 담당합니다.

    Returns:
        {"topics": [{..., "slots", "n_candidates", "recommendations": [...]}, ...], "level": dict | None,
         "n_excluded": 이미 풀어 봐서 추천에서 뺀 문제 수}
    """
    # 1. 대학 정보 없이 순수 실력 기반으로 취약 주제를 나눕니다.
    topics = analyze_student_logs(csv_path, student_name)
    logs = load_student_logs(csv_path, student_name)
    solved = solved_filenames(logs)

    # 2. 문제 DB 로드
    embeddings_data = load_embeddings(data_path)
    difficulty_map = load_difficulty_map()

    # 3. 학생 수준 (학생 정보가 있을 때만)
    level = None
    if student_name is not None:
        level = resolve_level(student_name, difficulty_map, assume_new_student, logs)

    # 4. 주제별 검색 + 점수 계산 (이미 푼 문제와 앞 주제에서 추천한 문제는 다시 추천하지 않음)
    slots = allocate_slots([t["count"] for t in topics], top_k)
    used = set(solved)
    for topic, k in zip(topics, slots):
        topic["slots"] = k
        topic["recommendations"] = []
        if k == 0:
            continue
        scored = score_problems(
            llm.get_embedding(topic["search_query"]), embeddings_data, difficulty_map,
            level_on_difficulty=level["level_on_difficulty"] if level else None,
            sigma=level["sigma"] if level else None,
        )
        # 1단계: 아직 추천하지 않은 문제 중, 틀린 단원의 유사도 상위 후보만 남깁니다.
        by_cosine = sorted((p for p in scored if p["filename"] not in used), key=lambda p: p["cosine"], reverse=True)
        candidates = select_candidates(by_cosine, topic["chapters"], k)
        for rank, p in enumerate(candidates, 1):
            p["candidate_rank"] = rank
        topic["n_candidates"] = len(candidates)
        # 2단계: 후보 안에서 유사도 × 난이도 적합도로 순위를 매깁니다.
        picks = sorted(candidates, key=lambda p: p["final_score"], reverse=True)[:k]
        used.update(p["filename"] for p in picks)
        topic["recommendations"] = picks

    return {"topics": topics, "level": level, "n_excluded": len(solved)}


def print_report(result: dict[str, Any], top_k: int) -> None:
    """``recommend`` 결과를 사람이 읽을 수 있는 리포트로 출력합니다."""
    topics, level = result["topics"], result["level"]

    print("\n" + "=" * 60)
    print(f"[AI 학생 실력 분석 리포트]  취약 주제 {len(topics)}개")
    for i, t in enumerate(topics, 1):
        chapters = ", ".join(f"{c}강" for c in t["chapters"]) or "단원 정보 없음"
        print(f" {i}) {t['topic']}  (오답 {t['count']}건, {chapters})")
        print(f"    - 취약 패턴: {t['error_pattern']}")
        print(f"    - 검색 쿼리: {t['search_query']}")
    print("=" * 60 + "\n")

    if level is not None:
        print("[Difficulty-Aware Scoring 활성화]")
        print(f" >> 학생: {level['student_name']}")
        if level.get("assumed_new"):
            print(" >> [데모] 퀴즈 기록이 없는 새 학생이라고 가정 (n=0, 사전값만 사용)")
        print(f" >> 사전값: {level['prior_score']:.1f}점 (프로필 기반 LLM 예측을 보정한 값), 학생 중 하위 {level['percentile']:.0%}"
              f"  →  출발 타겟 {level['prior_target']:.2f}")
        print(f" >> 반영한 기록: 퀴즈 {level['n_quizzes']}회, 문제별 O/X {level['n_results']}개  →  타겟 {level['target']:.2f}")
        print(f" >> 타겟 불확실성: ±{level['target_sd']:.2f}  →  σ={level['sigma']:.3f}")
        print("=" * 60 + "\n")
        print(f"=== Difficulty-Aware 취약 주제별 추천 결과 (Top {top_k}) ===")
        print(f"(1단계: 틀린 단원의 문제 중 유사도 1위와 {SIMILARITY_MARGIN} 이내인 후보 → 2단계: 후보 안에서 유사도 × 난이도 적합도로 선택)")
    else:
        print(f"=== 취약 주제별 추천 결과 (Top {top_k}) [코사인 유사도 기반] ===")

    rank = 0
    for t in topics:
        if not t["recommendations"]:
            continue
        print(f"\n[{t['topic']}]")
        for p in t["recommendations"]:
            rank += 1
            d_str = f"{p['difficulty']:.1f}" if p["difficulty"] is not None else "N/A"
            print(f"{rank}. [{p['label']}강] {p['filename']}")
            if level is not None:
                print(f"   - final_score={p['final_score']:.4f}  (cosine={p['cosine']:.4f} × fit={p['fit']:.4f})")
                print(f"   - 문제 난이도: {d_str}  |  타겟 난이도: {level['target']:.2f}"
                      f"  |  관련도: 후보 {t['n_candidates']}개 중 유사도 {p['candidate_rank']}위")
            else:
                print(f"   - 유사도: {p['cosine']:.4f}  |  문제 난이도: {d_str}")
            if t["chapters"] and normalize_lecture(p["label"]) not in t["chapters"]:
                print("   - 참고: 같은 단원에 남은 문제가 부족해 다른 단원에서 채웠습니다.")
            print(f"   - 추천 근거: {p['difficulty_reason']}")
            elements = p["detected_elements"]
            print(f"   - 주요 요소: {', '.join(elements) if elements else '탐지된 요소 없음'}")
            print("-" * 50)

    skipped = [t["topic"] for t in topics if t["slots"] == 0]
    if skipped:
        print(f"\n(추천 개수가 부족해 제외된 주제: {', '.join(skipped)} — top_k를 늘리면 포함됩니다)")


def run_explainable_recommendation(csv_path: str | PathLike,
                                   data_path: str | PathLike = paths.SAMPLE_EMBEDDINGS_JSON,
                                   student_name: str | None = None,
                                   top_k: int = 3,
                                   assume_new_student: bool = False) -> dict[str, Any]:
    """추천을 실행하고 리포트를 출력합니다. ``recommend``의 결과를 그대로 돌려줍니다."""
    result = recommend(csv_path, data_path, student_name, top_k, assume_new_student)
    print_report(result, top_k)
    return result


def parse_args() -> argparse.Namespace:
    """명령줄 인자를 읽습니다."""
    parser = argparse.ArgumentParser(description="오답 로그 기반 취약 주제별 문제 추천")
    parser.add_argument("--log-csv", default=str(paths.SAMPLE_LOG_CSV))
    parser.add_argument("--student", default=DEFAULT_STUDENT,
                        help="student_level_predictions.csv의 student_name. 'none'이면 난이도 조정 없이 유사도만 사용")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--new-student", action="store_true",
                        help="데모: 퀴즈 기록이 없는 새 학생이라고 가정 (콜드 스타트)")
    return parser.parse_args()


def main() -> None:
    """CLI 진입점: 인자를 읽어 추천 리포트를 출력합니다."""
    args = parse_args()
    run_explainable_recommendation(
        args.log_csv,
        student_name=None if args.student.lower() == "none" else args.student,
        top_k=args.top_k,
        assume_new_student=args.new_student,
    )


if __name__ == "__main__":
    main()
