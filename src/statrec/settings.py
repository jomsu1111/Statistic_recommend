"""모델 이름과 추천 하이퍼파라미터를 한 곳에서 관리합니다. 값을 바꿀 때는 여기만 고치면 됩니다."""
import os

# --- OpenAI 모델 ---
# 문제 이미지 분류, 오답 로그 분석, 학생 수준 예측에 쓰는 모델
LLM_MODEL = "gpt-6.1-terra"

# 문제·검색 쿼리 임베딩 모델
# 바꾸면 기존 문제 임베딩(sample_embeddings.json)과 비교할 수 없으므로 `python -m statrec.problem_db`를 다시 돌려야 합니다.
EMBEDDING_MODEL = "text-embedding-3-small"

# --- Difficulty-Aware Scoring ---
DELTA = 0.0         # 타겟 난이도 오프셋 (난이도 눈금 단위, 양수면 학생 수준보다 살짝 어렵게)
SIGMA_BASE = 1.0    # 학생 수준을 정확히 알더라도 허용하는 난이도 폭
SIGMA_PRIOR = 1.87  # 퀴즈 기록이 없을 때 타겟 난이도 추정 오차 (statrec.evaluation.sigma로 측정)

# 학생 점수 분포(백분위 계산의 기준)를 만들 때 사전값을 '퀴즈 몇 회분'만큼 믿을지 정합니다.
# statrec.evaluation.cold_start 검증에서 5~10이 비슷하게 좋았고 7일 때 오차가 가장 작았습니다.
LEVEL_LAMBDA = 7

# 정답 확률 모형 logistic(절편 + 기울기 × (수준 - 난이도))의 값 (statrec.evaluation.level_update로 측정)
OX_SLOPE = 0.32
OX_INTERCEPT = 0.79

# 두 단계 추천의 1단계에서 남길 후보 수: 틀린 단원의 문제 중 코사인 유사도 상위 N개만 2단계(난이도 적합도)로 넘깁니다.
CANDIDATE_POOL = 10

# 1단계에서 후보로 남길 유사도 범위: 그 주제의 유사도 1위보다 이 값 이상 낮은 문제는 후보에서 뺍니다.
# 한 단원 안에도 여러 주제가 섞여 있어서(예: 21강의 야코비안과 원 면적비), 단원만으로는 주제를 지킬 수 없습니다.
SIMILARITY_MARGIN = 0.10

# --- 데모 기본값 ---
# 웹 데모와 추천 CLI에서 처음 고를 학생. 실제 데이터를 쓸 때는 환경변수 STATREC_STUDENT로 지정합니다.
DEFAULT_STUDENT = os.environ.get("STATREC_STUDENT", "학생A")
