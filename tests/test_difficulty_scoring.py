"""
Difficulty-Aware Scoring 검증 스크립트

검증 목표:
  동일한 취약 개념을 가진 학생이라도 predicted_score와 quiz_attempt_count에 따라
  서로 다른 난이도의 문제가 추천되는지 확인한다.

실제 LLM/API 호출 없이 순수하게 스코어링 로직만 테스트한다.
"""

import math
import tempfile
from pathlib import Path

import pandas as pd

from statrec.data_io import load_student_logs, solved_filenames
from statrec.lectures import normalize_lecture
from statrec.level import ox_results, update_target_with_results
from statrec.scoring import compute_sigma, gaussian_fit, score_problems, select_candidates
from statrec.settings import DELTA, SIGMA_BASE, SIGMA_PRIOR, SIMILARITY_MARGIN


# ── 헬퍼 ───────────────────────────────────────────────────────────────────

def sigma_after(n: int) -> float:
    """난이도 5인 문제를 절반쯤 맞힌 회차 n개를 본 학생의 σ"""
    return compute_sigma(update_target_with_results(5.0, SIGMA_PRIOR, [(5.0, 0.5, 4.5)] * n)[1])


def final_score(cosine_sim: float, student_level: float, difficulty: float, n: int) -> float:
    sigma = sigma_after(n)
    fit = gaussian_fit(student_level, difficulty, sigma)
    return cosine_sim * fit


def print_section(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print("=" * 60)


# ── 테스트 1: σ가 n에 따라 올바르게 줄어드는지 ────────────────────────────

def test_sigma_decreases_with_n():
    print_section("테스트 1: σ(n) 단조 감소 확인 (기록이 쌓일수록 난이도 필터가 좁아짐)")
    ns = [0, 1, 5, 10, 20, 50, 100, 500]
    sigma_start = math.sqrt(SIGMA_BASE ** 2 + SIGMA_PRIOR ** 2)
    prev = math.inf
    for n in ns:
        s = sigma_after(n)
        assert s < prev, f"σ가 늘었습니다: n={n}, σ={s:.4f}"
        assert SIGMA_BASE < s <= sigma_start, f"σ가 범위를 벗어났습니다: {s:.4f}"
        prev = s
        print(f"  n={n:4d}  →  σ={s:.4f}")
    assert abs(compute_sigma(SIGMA_PRIOR) - sigma_start) < 1e-9
    print(f"  [통과] σ는 {sigma_start:.2f}(기록 없음)에서 시작해 {SIGMA_BASE}(수준을 정확히 앎) 쪽으로 줄어듭니다.")


# ── 테스트 2: Gaussian fit 피크가 (s + δ)에서 발생하는지 ──────────────────

def test_gaussian_peak_at_target():
    print_section("테스트 2: Gaussian fit 피크 위치 확인")
    sigma = 1.5
    for s in [2.0, 5.0, 8.0]:
        target = s + DELTA
        # target 주변 촘촘히 샘플링
        candidates = [target + offset for offset in [-0.5, -0.2, 0.0, 0.2, 0.5]]
        fits = [(d, gaussian_fit(s, d, sigma)) for d in candidates]
        peak_d, peak_fit = max(fits, key=lambda x: x[1])
        print(f"  s={s:.1f}  target={target:.1f}  피크 d={peak_d:.1f}  fit={peak_fit:.4f}")
        assert abs(peak_d - target) < 1e-9, f"피크가 target과 다릅니다: {peak_d} vs {target}"
    print("  [통과] Gaussian fit은 항상 (s + δ)에서 최대값을 가집니다.")


# ── 테스트 3: 동일 취약점, 다른 수준 → 다른 난이도 추천 ────────────────────

def test_different_level_different_difficulty():
    print_section("테스트 3: 동일 취약점 · 다른 학생 수준 → 추천 난이도 차이 확인")

    # 같은 오답 취약점을 가진 세 학생 (cosine_sim은 모두 동일하다고 가정)
    students = [
        {"name": "하위권 학생", "predicted_score": 25.0, "quiz_attempt_count": 8},
        {"name": "중위권 학생", "predicted_score": 55.0, "quiz_attempt_count": 8},
        {"name": "상위권 학생", "predicted_score": 80.0, "quiz_attempt_count": 8},
    ]

    # 문제 난이도 후보군 (코사인 유사도는 모두 동일: 0.85)
    problems = [
        {"filename": "easy_prob.png",   "difficulty": 2.5},
        {"filename": "medium_prob.png", "difficulty": 5.0},
        {"filename": "hard_prob.png",   "difficulty": 7.5},
        {"filename": "expert_prob.png", "difficulty": 9.5},
    ]
    cosine_sim = 0.85

    best_per_student = []
    for stu in students:
        s = stu["predicted_score"] / 10.0
        n = stu["quiz_attempt_count"]
        sigma = sigma_after(n)
        scores = []
        for prob in problems:
            fs = final_score(cosine_sim, s, prob["difficulty"], n)
            scores.append((fs, prob["filename"], prob["difficulty"]))
        scores.sort(reverse=True)
        best = scores[0]
        best_per_student.append((stu["name"], s, sigma, best))
        print(f"  {stu['name']}  s={s:.1f}  σ={sigma:.3f}  →  최적 난이도={best[2]:.1f}  ({best[1]})")

    # 검증: 상위권이 하위권보다 높은 난이도를 추천받아야 함
    difficulties = [b[3][2] for b in best_per_student]
    assert difficulties[0] <= difficulties[2], \
        f"하위권 추천 난이도({difficulties[0]})가 상위권({difficulties[2]})보다 높습니다."
    print("  [통과] 수준이 높을수록 더 어려운 문제가 추천됩니다.")


# ── 테스트 4: 동일 수준, n에 따라 난이도 분산 변화 ────────────────────────

def test_sigma_narrows_with_attempts():
    print_section("테스트 4: 동일 수준 · 다른 응시 횟수 → 기록이 쌓일수록 난이도 필터가 엄격해지는지 확인")

    s = 5.0  # 중위권 학생
    cosine_sim = 0.85
    problems = [
        {"filename": "easy.png",   "difficulty": 2.0},
        {"filename": "medium.png", "difficulty": 6.0},  # target에 가까움
        {"filename": "hard.png",   "difficulty": 9.5},
    ]

    print(f"  학생 수준 s={s}  타겟 난이도={s + DELTA:.1f}")
    print(f"  {'n':>5}  {'σ':>6}  {'easy(2.0)':>12}  {'medium(6.0)':>14}  {'hard(9.5)':>12}")
    for n in [0, 5, 20, 100]:
        sigma = sigma_after(n)
        row = [f"  {n:5d}  {sigma:6.3f}"]
        for prob in problems:
            fs = final_score(cosine_sim, s, prob["difficulty"], n)
            row.append(f"{fs:12.4f}")
        print("".join(row))

    # 순위는 점수의 비율로 정해지므로(모든 문제에 같은 유사도가 곱해짐), '먼 문제 점수 ÷ 가까운 문제 점수'로 엄격함을 잽니다.
    # 수준을 확신해 σ가 작아지면 이 비율이 작아져야 합니다. (차이로 재면 가까운 문제도 함께 깎여 비교가 안 됩니다)
    ratio_small_n = final_score(cosine_sim, s, 9.5, 0) / final_score(cosine_sim, s, 6.0, 0)
    ratio_large_n = final_score(cosine_sim, s, 9.5, 100) / final_score(cosine_sim, s, 6.0, 100)
    print(f"  먼 문제(9.5) 점수 ÷ 가까운 문제(6.0) 점수: n=0 → {ratio_small_n:.4f},  n=100 → {ratio_large_n:.6f}")
    assert ratio_large_n < ratio_small_n, "n이 클 때 난이도 필터가 더 엄격해야 합니다."
    print("  [통과] 기록이 없을 때는 난이도를 너그럽게 보고, 기록이 쌓일수록 수준에 맞는 문제를 더 강하게 고릅니다.")


# ── 테스트 5: fit=1.0 경계 확인 (난이도 정보 없는 경우 neutral) ─────────────

def test_neutral_fit_when_no_difficulty() -> None:
    """난이도나 학생 수준을 모르면 적합도를 1로 두고 코사인 유사도만으로 점수를 매기는지 확인합니다."""
    print_section("테스트 5: 난이도 정보 없을 때 final_score = cosine_sim 확인")
    problems = [
        {"filename": "known.png", "label": 1, "embedding": [1.0, 0.0], "difficulty_score": 9.5},
        {"filename": "unknown.png", "label": 2, "embedding": [0.6, 0.8]},
    ]
    query = [0.6, 0.8]
    with_level = {p["filename"]: p for p in score_problems(query, problems, {}, level_on_difficulty=2.0, sigma=1.0)}
    assert with_level["unknown.png"]["fit"] == 1.0
    assert abs(with_level["unknown.png"]["final_score"] - with_level["unknown.png"]["cosine"]) < 1e-12
    assert with_level["known.png"]["fit"] < 1.0, "난이도를 아는 문제는 적합도가 반영되어야 합니다."

    without_level = score_problems(query, problems, {})
    assert all(p["fit"] == 1.0 and p["final_score"] == p["cosine"] for p in without_level)
    print(f"  난이도 없는 문제 cosine={with_level['unknown.png']['cosine']:.4f}  fit=1.0  →  "
          f"final_score={with_level['unknown.png']['final_score']:.4f}")
    print("  [통과] 난이도나 학생 수준을 모르면 final_score는 cosine_sim과 같습니다.")


# ── 테스트 6: 강의 번호 표기 통일 ───────────────────────────────────────────

def test_normalize_lecture():
    print_section("테스트 6: 강의 번호 표기 통일 확인")
    for value, expected in [("21강", "21"), (21, "21"), (21.0, "21"), ("30강", "30-31"), (31, "30-31"), ("30-31강", "30-31"), ("30-31", "30-31"), (None, ""), ("", "")]:
        assert normalize_lecture(value) == expected, f"{value!r} → {normalize_lecture(value)!r}"
    print("  [통과] '21강', 21, 21.0은 같은 강의로, 30강과 31강은 30-31강으로 묶입니다.")


# ── 테스트 7: 틀린 단원 안에서만 후보 선택 ─────────────────────────────────

def test_candidates_stay_in_chapter():
    print_section("테스트 7: 쉬운 문제가 다른 단원에 있어도 틀린 단원 문제를 추천하는지 확인")

    # 유사도 높은 순. 틀린 단원(21강)의 문제는 어렵고, 다른 단원에 쉬운 문제가 있는 상황
    by_cosine = [
        {"filename": "21-3.png", "label": 21, "difficulty": 7.8, "cosine": 0.59},
        {"filename": "21-4.png", "label": "21", "difficulty": 6.2, "cosine": 0.52},
        {"filename": "27-1.png", "label": 27, "difficulty": 4.5, "cosine": 0.47},
        {"filename": "1-4.png",  "label": 1,  "difficulty": 2.5, "cosine": 0.45},
    ]
    target, sigma = 3.5, 1.28
    for p in by_cosine:
        p["final_score"] = p["cosine"] * gaussian_fit(target, p["difficulty"], sigma)

    candidates = select_candidates(by_cosine, ["21"], 1)
    pick = max(candidates, key=lambda p: p["final_score"])
    print(f"  후보: {[p['filename'] for p in candidates]}  →  선택: {pick['filename']} (난이도 {pick['difficulty']})")
    assert {p["filename"] for p in candidates} == {"21-3.png", "21-4.png"}
    assert pick["filename"] == "21-4.png", "틀린 단원 안에서 더 쉬운 문제가 선택되어야 합니다."

    # 같은 단원 문제가 추천 개수보다 적으면 유사도 순으로 다른 단원에서 채움
    filled = select_candidates(by_cosine, ["21"], 3)
    assert [p["filename"] for p in filled] == ["21-3.png", "21-4.png", "27-1.png"]

    # 오답 로그에서 단원을 알 수 없으면 전체에서 유사도 상위 후보
    assert [p["filename"] for p in select_candidates(by_cosine, [], 1)] == ["21-3.png", "21-4.png"]
    print("  [통과] 틀린 단원 안에서 고르고, 문제가 부족할 때만 다른 단원에서 채웁니다.")


# ── 테스트 8: 같은 단원 안에서도 주제가 다른 문제는 후보에서 제외 ───────────

def test_candidates_stay_on_topic():
    print_section("테스트 8: 같은 단원의 쉽지만 주제가 다른 문제가 뽑히지 않는지 확인")

    # 실제로 있었던 경우: 야코비안 주제에서 같은 21강의 원 면적비 문제(21-1)가 난이도 때문에 뽑힘
    by_cosine = [
        {"filename": "26-2.png", "label": 26, "difficulty": 6.5, "cosine": 0.59},
        {"filename": "21-3.png", "label": 21, "difficulty": 7.8, "cosine": 0.53},
        {"filename": "21-4.png", "label": 21, "difficulty": 6.2, "cosine": 0.52},
        {"filename": "21-1.png", "label": 21, "difficulty": 3.0, "cosine": 0.38},
    ]
    target, sigma = 3.5, 1.28
    for p in by_cosine:
        p["final_score"] = p["cosine"] * gaussian_fit(target, p["difficulty"], sigma)

    candidates = select_candidates(by_cosine, ["21", "26"], 1)
    pick = max(candidates, key=lambda p: p["final_score"])
    print(f"  유사도 1위와 {SIMILARITY_MARGIN} 이내 후보: {[p['filename'] for p in candidates]}  →  선택: {pick['filename']}")
    assert "21-1.png" not in [p["filename"] for p in candidates]
    assert pick["filename"] == "21-4.png", "주제가 맞는 후보 중 가장 쉬운 문제가 선택되어야 합니다."

    # 범위 안의 문제가 추천 개수보다 적으면 같은 단원에서 유사도 순으로 채움
    filled = select_candidates(by_cosine, ["21", "26"], 4)
    assert [p["filename"] for p in filled] == [p["filename"] for p in by_cosine]
    print("  [통과] 주제가 맞는 후보 안에서 난이도를 맞추고, 개수가 모자랄 때만 범위를 넓힙니다.")


# ── 테스트 9: 학생별 오답 분리와 이미 푼 문제 ──────────────────────────────

def test_logs_are_per_student():
    print_section("테스트 9: 학생별 오답 분리와 이미 푼 문제 확인")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "logs.csv"
        path.write_text(
            "student_id,filename,chapter,result,reason\n"
            "A,21-1.png,21강,X,실수\n"
            "A,11-1.png,11강,O,\n"
            "A,,14강,x,파일명 없는 기록\n"
            "B,26-2.png,26강,X,다른 학생\n",
            encoding="utf-8-sig",
        )
        logs = load_student_logs(path, "A")
        assert len(logs) == 3 and set(logs["student_id"]) == {"A"}
        assert solved_filenames(logs) == {"21-1.png", "11-1.png"}
        assert len(load_student_logs(path)) == 4
    print("  [통과] 다른 학생의 기록이 섞이지 않고, 파일명이 있는 문제만 푼 문제로 셉니다.")


# ── 테스트 10: 문제별 O/X로 타겟 난이도 갱신 ───────────────────────────────

def test_target_update_from_results():
    print_section("테스트 10: 문제별 O/X로 타겟 난이도가 올바른 방향으로 움직이는지 확인")
    mean = 5.0
    wide = SIGMA_PRIOR  # 기록 없는 학생의 사전분포 폭
    narrow = 0.8        # 기록이 많은 학생의 사전분포 폭

    def moved(d, correct, sd=wide):
        return update_target_with_results(mean, sd, [(d, correct, 1.0)])[0] - mean

    print(f"  어려운 문제(8) 맞힘 {moved(8, 1.0):+.3f}, 쉬운 문제(2) 맞힘 {moved(2, 1.0):+.3f}")
    print(f"  쉬운 문제(2) 틀림 {moved(2, 0.0):+.3f}, 어려운 문제(8) 틀림 {moved(8, 0.0):+.3f}")
    assert moved(8, 1.0) > moved(2, 1.0) > 0, "어려운 문제를 맞힐수록 더 많이 올라야 합니다."
    assert moved(2, 0.0) < moved(8, 0.0) < 0, "쉬운 문제를 틀릴수록 더 많이 내려가야 합니다."
    assert abs(moved(2, 0.0, narrow)) < abs(moved(2, 0.0, wide)), "기록이 많은 학생은 적게 움직여야 합니다."

    many = [(5.0, 1.0, 1.0)] * 20
    assert update_target_with_results(mean, wide, many)[1] < update_target_with_results(mean, wide, many[:2])[1]

    logs = pd.DataFrame({"filename": ["a.png", "b.png", None, "c.png", "a.png"], "result": ["X", "o", "X", "X", "?"]})
    results = ox_results(logs, {"a.png": 3.0, "b.png": 7.0})
    assert results == [(3.0, 0.0, 1.0), (7.0, 1.0, 1.0)], results
    print("  [통과] 난이도와 정오답에 맞게 움직이고, 관측이 쌓일수록 불확실성이 줄어듭니다.")


# ── 실행 ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_sigma_decreases_with_n()
    test_gaussian_peak_at_target()
    test_different_level_different_difficulty()
    test_sigma_narrows_with_attempts()
    test_neutral_fit_when_no_difficulty()
    test_normalize_lecture()
    test_candidates_stay_in_chapter()
    test_candidates_stay_on_topic()
    test_logs_are_per_student()
    test_target_update_from_results()

    print("\n" + "=" * 60)
    print("  전체 테스트 통과")
    print("=" * 60)
