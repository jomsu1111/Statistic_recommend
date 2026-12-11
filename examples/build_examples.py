"""공개용 가짜 예시 데이터(examples/)를 만듭니다.

실제 학생·학원 문제 데이터 없이도 테스트와 웹 데모가 돌아가도록, 같은 형식의 작은 데이터를 만듭니다.
문제는 직접 지은 예시 문제이고, 학생은 모두 가상 인물(학생A~학생L)입니다. 시드를 고정해 매번 같은 결과가 나옵니다.

    uv run python examples/build_examples.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent
RNG = np.random.default_rng(0)
EMBEDDING_DIM = 1536  # text-embedding-3-small과 같은 차원

# (파일명, 강의, 난이도 1~10, 문제 문장, 난이도 이유, 문제 요소)
PROBLEMS: list[tuple[str, int, float, str, str, list[str]]] = [
    ("1-1.png", 1, 2.5, "Two fair dice are rolled. Find P(sum = 7).", "표본공간 36개 중 경우를 세는 기초 문제입니다.", ["두 주사위", "표본공간", "경우의 수"]),
    ("1-2.png", 1, 3.5, "P(A)=0.5, P(B)=0.4, P(A and B)=0.2. Find P(A or B).", "덧셈 법칙을 바로 쓰는 문제입니다.", ["합사건", "확률의 덧셈 법칙"]),
    ("1-3.png", 1, 5.0, "Show that P(A or B or C) <= P(A) + P(B) + P(C).", "확률의 공리로 부등식을 보이는 증명 문제입니다.", ["확률의 공리", "부울 부등식"]),
    ("2-1.png", 2, 4.0, "A test is 95% sensitive, 90% specific, prevalence 2%. Find P(D | +).", "베이즈 정리로 사후 확률을 구하는 전형 문제입니다.", ["베이즈 정리", "민감도", "사후 확률"]),
    ("2-2.png", 2, 5.5, "Urn: 3 red, 2 blue. Draw 2 without replacement. Find P(1st red | 2nd red).", "조건의 방향이 뒤바뀐 조건부 확률 문제입니다.", ["비복원 추출", "조건부 확률"]),
    ("2-3.png", 2, 3.0, "X has pmf p(x)=c x for x=1,2,3. Find c.", "확률질량함수의 합이 1이라는 성질만 씁니다.", ["확률질량함수", "정규화 상수"]),
    ("3-1.png", 3, 3.0, "X ~ Bin(10, 0.3). Find E[X] and Var(X).", "이항분포의 평균·분산 공식을 대입합니다.", ["이항분포", "기댓값", "분산"]),
    ("3-2.png", 3, 5.0, "X ~ Bin(5, 0.5). Find P(X >= 4).", "두 항을 직접 더하는 이항확률 계산입니다.", ["이항확률", "누적확률"]),
    ("3-3.png", 3, 6.5, "Find E[X(X-1)] for X ~ Bin(n, p) and derive Var(X).", "계승 모멘트로 분산을 유도하는 문제입니다.", ["계승 모멘트", "분산 유도"]),
    ("11-1.png", 11, 4.5, "Two independent samples (n=20 each). Build a 95% CI for mu1 - mu2.", "독립 두 표본의 평균 차 신뢰구간 기본형입니다.", ["두 모평균 차", "신뢰구간", "독립 표본"]),
    ("11-2.png", 11, 6.0, "Paired data, 10 subjects. Test whether the mean difference is 0.", "대응 표본임을 알아보고 차이로 바꿔야 합니다.", ["대응 표본", "t 검정"]),
    ("11-3.png", 11, 7.0, "Unequal variances: derive the Welch degrees of freedom.", "웰치 자유도 식을 정확히 써야 하는 문제입니다.", ["웰치 검정", "자유도"]),
    ("14-1.png", 14, 4.0, "Given Sxx=40, SSE=18, n=12. Find the standard error of b1.", "기울기 표준오차 공식을 대입합니다.", ["기울기", "표준오차", "SSE"]),
    ("14-2.png", 14, 5.5, "Test H0: beta1 = 0 at 5% using b1=1.2, se=0.4, n=15.", "기울기 t 검정의 자유도를 n-2로 써야 합니다.", ["회귀계수 검정", "t 분포"]),
    ("14-3.png", 14, 7.5, "Show that b1 is unbiased for beta1 under the simple linear model.", "최소제곱 추정량의 성질을 증명합니다.", ["최소제곱", "불편성"]),
    ("21-1.png", 21, 5.0, "X ~ U(0,1). Find the pdf of Y = -ln X.", "단조 변환의 야코비안을 쓰는 기본 문제입니다.", ["변수 변환", "야코비안", "지수분포"]),
    ("21-2.png", 21, 6.0, "X, Y iid Exp(1). Find the pdf of U = X / (X + Y).", "두 변수 변환 후 주변화가 필요합니다.", ["이변량 변환", "야코비안", "베타분포"]),
    ("21-3.png", 21, 7.0, "A point is uniform on the unit disk. Find the pdf of its distance R.", "면적 비로 분포함수를 먼저 구해야 합니다.", ["원판 균등분포", "면적비", "분포함수"]),
    ("21-4.png", 21, 8.0, "(X, Y) iid N(0,1). Find the joint pdf of (R, Theta) in polar form.", "극좌표 변환의 야코비안 r을 빠뜨리기 쉽습니다.", ["극좌표 변환", "야코비안", "정규분포"]),
    ("26-1.png", 26, 6.5, "X, Y iid U(0,1). Find P(max(X, Y) < 0.5 | X + Y > 0.5).", "결합분포에서 영역을 나눠 적분합니다.", ["결합분포", "조건부 확률", "영역 적분"]),
    ("26-2.png", 26, 7.5, "X ~ Exp(1), Y | X=x ~ Poisson(x). Find P(Y = 0).", "조건부 분포를 적분으로 합칩니다.", ["계층 모형", "전확률 공식"]),
    ("26-3.png", 26, 8.5, "Find the distribution of T = 1/X when X ~ Gamma(2, 1).", "역수 변환에서 야코비안 절댓값을 써야 합니다.", ["역수 변환", "감마분포", "야코비안"]),
]

STUDENTS = [f"학생{c}" for c in "ABCDEFGHIJKL"]
QUIZZES = sorted({label for _, label, *_ in PROBLEMS if label <= 12})  # 문제 파일 앞 번호 = 퀴즈 회차


def draw_problem(path: Path, filename: str, text: str) -> None:
    """문제 문장을 흰 바탕 이미지로 그립니다 (실제 문제 이미지 대신 쓰는 자리표시자)."""
    fig = plt.figure(figsize=(8.4, 0.9), dpi=100)
    fig.text(0.01, 0.62, f"[Example {filename.removesuffix('.png')}]", fontsize=11, weight="bold")
    fig.text(0.01, 0.22, text, fontsize=11)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def embeddings() -> list[list[float]]:
    """강의마다 중심을 두고 잡음을 더한 단위 벡터를 만듭니다 (같은 강의 문제끼리 비슷하게)."""
    centers = {label: RNG.normal(size=EMBEDDING_DIM) for label in sorted({p[1] for p in PROBLEMS})}
    vectors = []
    for _, label, *_ in PROBLEMS:
        v = centers[label] + 0.8 * RNG.normal(size=EMBEDDING_DIM)
        vectors.append([round(float(x), 5) for x in v / np.linalg.norm(v)])
    return vectors


def build_problem_db() -> None:
    """문제 이미지, 정답 라벨, 분류 결과, 임베딩을 만듭니다."""
    data = OUT / "data"
    (data / "test_problems").mkdir(parents=True, exist_ok=True)
    (data / "embeddings").mkdir(parents=True, exist_ok=True)

    for filename, _, _, text, _, _ in PROBLEMS:
        draw_problem(data / "test_problems" / filename, filename, text)

    pd.DataFrame([(f, l) for f, l, *_ in PROBLEMS], columns=["filename", "label"]).to_csv(
        data / "ground_truth.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame([{
        "파일명": f, "실제정답": l, "Top1_번호": l, "Top1_확률": 0.8, "Top2_번호": 26 if l == 21 else 21,
        "Top2_확률": 0.15, "Top3_번호": 1, "Top3_확률": 0.05, "난이도점수": d, "난이도사유": reason,
        "Top1일치여부": "Y", "Top3포함여부": "Y",
    } for f, l, d, _, reason, _ in PROBLEMS]).to_csv(data / "multilabel_results.csv", index=False, encoding="utf-8-sig")

    items = [{"filename": f, "label": l, "top1_pred": l, "difficulty_score": d, "difficulty_reason": reason,
              "detected_elements": elements, "embedding": vec}
             for (f, l, d, _, reason, elements), vec in zip(PROBLEMS, embeddings())]
    (data / "embeddings" / "sample_embeddings.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")

    pd.DataFrame([
        ("학생A", "", "21강", "X", "야코비안을 구했지만 대입 과정에서 지수 계산 실수"),
        ("학생A", "", "26강", "X", "역수 변환에서 야코비안 절댓값을 빠뜨림"),
        ("학생A", "", "21강", "X", "원의 면적비와 거리 분포의 관계를 이해하지 못함"),
        ("학생A", "", "14강", "X", "SSE 공식을 모름"),
        ("학생A", "", "11강", "X", "신뢰구간 계산 실수"),
        ("학생A", "", "14강", "X", ""),
    ], columns=["student_id", "filename", "chapter", "result", "reason"]).to_csv(
        data / "student_data.csv", index=False, encoding="utf-8-sig")


def build_students() -> None:
    """가상 학생 12명의 퀴즈 점수(xlsx)와 수준 사전값 예측(csv)을 만듭니다."""
    out = OUT / "student_level_eval"
    out.mkdir(parents=True, exist_ok=True)
    score_rows, pred_rows = [], []
    for i, name in enumerate(STUDENTS):
        ability = RNG.normal(70, 10)
        n_quiz = 0 if name == "학생L" else int(RNG.integers(1, len(QUIZZES) + 1))  # 학생L은 퀴즈 기록 없음
        row: dict[str, object] = {"고유이름": name}
        taken = []
        for k, q in enumerate(QUIZZES):
            score = float(np.clip(round(ability + RNG.normal(0, 8)), 20, 100)) if k < n_quiz else 0.0
            row[f"quiz{q}_date"] = pd.Timestamp("2026-01-05") + pd.Timedelta(days=7 * k) if score else None
            row[f"quiz{q}_score"] = score
            if score:
                taken.append(score)
        score_rows.append(row)
        predicted = round(float(np.clip(ability + RNG.normal(0, 7), 40, 95)), 1)
        pred_rows.append({
            "student_name": name, "university": f"가상대학{i % 4 + 1}", "major": "경제학", "gpa": round(float(RNG.uniform(3.0, 4.3)), 2),
            "quiz_attempt_count": len(taken), "actual_avg_score": round(float(np.mean(taken)), 1) if taken else None,
            "predicted_score": predicted, "calibrated_score": round(0.6 * predicted + 28, 1),
        })
    pd.DataFrame(score_rows).to_excel(out / "stat_score.xlsx", index=False)
    pd.DataFrame(pred_rows).to_csv(out / "student_level_predictions.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    """예시 데이터를 모두 다시 만듭니다."""
    build_problem_db()
    build_students()
    print(f"예시 데이터를 만들었습니다: {OUT}")


if __name__ == "__main__":
    main()
