"""추천 점수 계산 (순수 함수, API 호출 없음).

두 단계 추천
    1단계 (관련도)  : ``select_candidates`` — 틀린 단원의 문제 중 유사도 1위와 SIMILARITY_MARGIN 이내인 후보
    2단계 (난이도)  : ``score_problems``의 final_score = 코사인 유사도 × 가우시안 난이도 적합도
"""
import math
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from statrec.lectures import normalize_lecture
from statrec.settings import CANDIDATE_POOL, DELTA, SIGMA_BASE, SIMILARITY_MARGIN


def compute_sigma(target_sd: float) -> float:
    """타겟 난이도의 불확실성(사후 표준편차)으로 가우시안의 σ(난이도 허용 폭)를 정합니다.

    σ = √( σ_base² + 타겟 불확실성² )

    수준을 잘 모르는 처음에는 넓게 받고, 기록이 쌓여 수준을 확신할수록 σ_base 쪽으로 좁힙니다.
    """
    return math.sqrt(SIGMA_BASE ** 2 + target_sd ** 2)


def gaussian_fit(s: float, d: float, sigma: float) -> float:
    """학생 수준 s와 문제 난이도 d 사이의 적합도를 가우시안으로 계산합니다.

    target = s + DELTA,  fit(s, d) = exp( -((d - target)²) / (2σ²) )

    Args:
        s: 난이도 눈금으로 옮긴 학생 수준 (``level.map_level_to_difficulty``의 결과).
        d: 문제 난이도 (1.0~10.0).
        sigma: ``compute_sigma``로 구한 σ.
    """
    target = s + DELTA
    return math.exp(-((d - target) ** 2) / (2 * sigma ** 2))


def allocate_slots(counts: list[int], top_k: int) -> list[int]:
    """추천 개수 top_k를 주제별로 나눕니다.

    오답 건수가 많은 주제부터 1개씩 먼저 주고, 남는 자리는 오답 건수에 비례해 배분합니다.
    """
    slots = [0] * len(counts)
    order = sorted(range(len(counts)), key=lambda i: -counts[i])
    for i in order[:top_k]:
        slots[i] = 1
    for _ in range(top_k - sum(slots)):
        # 지금까지 받은 개수 대비 오답 건수가 가장 많은 주제에 1개 추가
        i = max(order, key=lambda j: counts[j] / (slots[j] + 1))
        slots[i] += 1
    return slots


def score_problems(query_vector: list[float], embeddings_data: list[dict[str, Any]], difficulty_map: dict[str, float],
                   level_on_difficulty: float | None = None, sigma: float | None = None) -> list[dict[str, Any]]:
    """쿼리와 모든 문제의 코사인 유사도를 구하고, 학생 수준이 있으면 가우시안 적합도를 곱해 정렬합니다.

    Args:
        query_vector: 검색 쿼리 임베딩.
        embeddings_data: 문제 DB (``data_io.load_embeddings``).
        difficulty_map: {파일명: 난이도}. 없으면 임베딩 항목의 difficulty_score를 씁니다.
        level_on_difficulty: 난이도 눈금의 학생 수준. None이면 난이도를 보지 않습니다 (fit=1).
        sigma: 난이도 허용 폭.

    Returns:
        final_score 높은 순으로 정렬한 문제 목록. 항목마다 cosine, fit, final_score, difficulty 등이 있습니다.
    """
    matrix = np.array([item["embedding"] for item in embeddings_data])
    sims = cosine_similarity([query_vector], matrix)[0]

    scored = []
    for sim, item in zip(sims, embeddings_data):
        filename = item.get("filename", "")
        d = difficulty_map.get(filename, item.get("difficulty_score"))
        if level_on_difficulty is not None and d is not None and not math.isnan(d):
            fit = gaussian_fit(level_on_difficulty, d, sigma)
        else:
            # 학생 정보나 난이도 정보가 없으면 fit=1.0 (중립 — 코사인 유사도만 반영)
            fit = 1.0
        scored.append({
            "filename": filename,
            "label": item.get("label"),
            "cosine": float(sim),
            "fit": fit,
            "final_score": float(sim) * fit,
            "difficulty": d,
            "difficulty_reason": item.get("difficulty_reason", "분석 데이터 없음"),
            "detected_elements": item.get("detected_elements", []),
        })

    scored.sort(key=lambda x: x["final_score"], reverse=True)
    return scored


def _within_margin(ranked: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """유사도 높은 순 목록에서 1위와 SIMILARITY_MARGIN 이내인 문제만 남기되, 최소 k개는 유지합니다."""
    if not ranked:
        return []
    floor = ranked[0]["cosine"] - SIMILARITY_MARGIN
    n_close = sum(p["cosine"] >= floor for p in ranked)
    return ranked[:max(n_close, k)]


def select_candidates(by_cosine: list[dict[str, Any]], chapters: list[str], k: int) -> list[dict[str, Any]]:
    """두 단계 추천의 1단계: 2단계(난이도 적합도)로 넘길 후보를 고릅니다. by_cosine은 유사도 높은 순입니다.

    학생이 틀린 단원의 문제만 후보로 삼습니다. 그 단원에 쉬운 문제가 없어도 다른 단원의 쉬운 문제로
    넘어가지 않습니다. 틀린 개념을 연습하는 것이 추천의 목적이기 때문입니다.
    같은 단원 문제가 추천 개수 k보다 적을 때만, 유사도 순으로 다른 단원 문제를 채웁니다.
    오답 로그에서 단원을 알 수 없으면 전체 문제에서 후보를 고릅니다.

    같은 단원 안에서도 유사도 1위와 SIMILARITY_MARGIN 이내인 문제만 남깁니다. 그래야 주제가 다른데
    난이도만 맞는 문제가 뽑히지 않습니다. 그 범위의 문제가 k개보다 적으면 유사도 순으로 k개까지 채웁니다.
    """
    pool_size = max(CANDIDATE_POOL, k)
    if not chapters:
        return _within_margin(by_cosine, k)[:pool_size]

    same = [p for p in by_cosine if normalize_lecture(p["label"]) in chapters]
    if len(same) >= k:
        return _within_margin(same, k)[:pool_size]
    others = [p for p in by_cosine if normalize_lecture(p["label"]) not in chapters]
    return same + others[:k - len(same)]
