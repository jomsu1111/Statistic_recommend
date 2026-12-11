"""강의 목록(1~36강)과 강의 번호 표기 통일.

강의 목록은 문제 분류 프롬프트에 그대로 들어가므로, 문구를 바꾸면 분류 결과도 달라질 수 있습니다.
"""
import re

# 30-31강은 하나의 강의로 묶여 있습니다 (분류 프롬프트와 채점 모두 같은 강의로 취급).
LECTURE_GUIDE: list[tuple[str, str]] = [
    ("1", "수학적 사고력, 확률의 정의 - 집합 연산, 확률의 공리 위주 (Mathematical Thinking, Events)"),
    ("2", "베이즈 정리, 확률질량함수 - 조건부 확률 P(A|B), 사후 확률 계산 (Bayes' Theorem, PMF)"),
    ("3", "이산기댓값, 이항분포 - E[X], Var(X) 계산 및 독립 시행 n, p 기반 문제 (Binomial Dist.)"),
    ("4", "이항/포아송 성질 - n이 크고 p가 작을 때의 근사, 발생 횟수 기반 문제 (Poisson Dist.)"),
    ("5", "연속확률변수, PDF - 확률밀도함수의 정의 및 특정 구간 적분 문제 (Continuous RV, PDF)"),
    ("6", "정규/지수분포 성질 - 종 모양 곡선(Normal) 또는 무기억성(Exponential) 관련 기초"),
    ("7", "연속확률분포 복습 - PDF, CDF 간의 관계 및 기초 분포 종합 (Review)"),
    ("8", "확률표본, 표집분포 - 중심극한정리(CLT), 표본평균의 분포 (Sampling Distributions)"),
    ("9", "모평균 추정 - 신뢰구간(Confidence Interval), 오차 한계 계산 (Estimation)"),
    ("10", "모평균 가설검정 - 귀무가설(H0), 유의수준, P-value 검정 (Hypothesis Testing)"),
    ("11", "두 모평균 차 추정 - 서로 다른 두 집단(Independent/Paired)의 평균 비교"),
    ("12", "모분산 추론 - 카이제곱(Chi-square) 분포를 이용한 분산 검정 및 추정"),
    ("13", "단순선형회귀분석 - 변수 X, Y가 하나씩인 선형 관계 (Simple Linear Regression)"),
    ("14", "회귀계수의 분포 - 기울기(Beta)의 표준오차 및 T-검정 (Inference on Coefficients)"),
    ("15", "총변동 분해, 예측 - SSR, SSE, SST 관계 및 결정계수(R-squared) 분석"),
    ("16", "가우스마코프 정리 - OLS의 BLUE 성질 증명 및 회귀 기초 기출 (Gauss-Markov)"),
    ("17", "레버리지와 이상치 - 산점도에서 멀리 떨어진 데이터 점 분석 (Leverage, Outliers)"),
    ("18", "다중회귀, 가변수 - 독립변수가 여러 개(X1, X2...)거나 범주형 데이터(Dummy) 포함"),
    ("19", "일원분산분석 - 세 집단 이상의 평균 비교, F-통계량 활용 (One-way ANOVA)"),
    ("20", "카이제곱검정 - 적합도 검정 또는 독립성 검정 (Goodness of Fit, Independence)"),
    ("21", "확률변수의 변환 - 야코비안(Jacobian) 등을 이용한 변수 치환"),
    ("22", "결합확률분포 정의 - 두 변수 X, Y의 결합 PMF/PDF (Joint Distributions)"),
    ("23", "연속형 결합분포"),
    ("24", "다변량 기댓값, 공분산 - E[XY], Cov(X,Y), 상관계수 Rho 계산 (Covariance)"),
    ("25", "조건부 기댓값, 분산 - E[X|Y], Var(X|Y) 및 반복 기댓값의 법칙 (Conditional)"),
    ("26", "결합분포 기출 - 여러 변수가 섞인 고난도 연습 문제 풀이 (Practice)"),
    ("27", "적률생성함수(MGF) - M_X(t) 혹은 E[e^{tX}] 형태, 변수 t의 존재 유무로 판별 (MGF)"),
    ("28", "특수 이산분포 I (Special Discrete Distributions I)"),
    ("29", "특수 이산분포 II (Special Discrete Distributions II)"),
    ("30-31", "이산분포 기출 - 1-4, 28-29강 내용을 복합적으로 다루는 문제 풀이"),
    ("32", "연속확률변수 심화 - CDF를 미분하여 PDF 유도하는 과정 중심 (CDF/PDF)"),
    ("33", "감마/지수분포 - 지수분포의 일반화 및 감마 함수 활용 (Gamma, Exp)"),
    ("34", "다변량 정규분포 - 행렬(Matrix), 벡터(Vector) 기호가 포함된 PDF (Multivariate Normal)"),
    ("35", "베타, 카이제곱, T분포 - 분포 간의 수리적 관계 및 특수 형태 분석"),
    ("36", "다양한 부등식 - 마르코프, 체비쇼프, 옌센 부등식 등 (Statistical Inequalities)"),
]


def guide_text() -> str:
    """분류 프롬프트에 넣을 강의 목록을 '번호: 설명' 줄로 이어 붙여 돌려줍니다."""
    return "\n".join(f"{num}: {desc}" for num, desc in LECTURE_GUIDE)


def normalize_lecture(value: object) -> str:
    """'21강', 21, 21.0을 같은 강의 번호 '21'로 맞춥니다.

    프롬프트에서 하나로 묶인 30강과 31강은 '30-31'로 셉니다. 숫자가 없으면 빈 문자열을 돌려줍니다.
    """
    match = re.search(r"\d+", str(value))
    if match is None:
        return ""
    return "30-31" if match.group() in ("30", "31") else match.group()
