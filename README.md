# 통계학 문제 추천 (`statrec`)

**학생이 틀린 문제를 보고 같은 개념을 다시 연습할 문제를 골라 주는 추천 시스템입니다. 난이도는 그 학생 수준에 맞춥니다.** 통계학 강의용으로 만든 개인 프로젝트입니다.

- 문제 이미지 143장을 VLM으로 분류하고 임베딩해 문제 DB를 만듭니다.
- LLM이 오답 기록을 취약 주제로 묶고 주제마다 검색 쿼리를 만듭니다.
- 검색한 후보마다 유사도와 학생 수준에 따른 난이도 적합도를 곱해 순위를 매깁니다. 학생 수준은 베이지안으로 갱신합니다.
- Streamlit 웹 데모는 실행한 컴퓨터에서만 접속할 수 있습니다. 공개 서버에는 올려 두지 않았습니다.

## 해결하려는 문제

강사가 학생마다 오답을 보고 복습 문제를 직접 골라 왔습니다. 학생이 많아지면 시간이 많이 들고 고르는 기준도 강사마다 다릅니다. 이 시스템은 그 일을 자동으로 합니다.

## 방법

1. **문제 DB 구축:** 문제 이미지를 VLM으로 분석해 강의·난이도·판단 근거를 뽑고 임베딩해 둡니다. 한 문제에 여러 개념이 들어 있기도 해서 단원을 하나로 정하지 않고 확률을 붙인 Top-3 후보를 출력합니다.
2. **취약 주제 분석:** LLM이 학생의 오답 기록을 1~4개 주제로 묶고 주제마다 검색 쿼리를 만듭니다.
3. **두 단계 추천:** 먼저 틀린 단원 안에서 유사도가 1위에 가까운 문제를 후보로 남깁니다. 그다음 `유사도 × 난이도 적합도` 점수로 후보 순위를 매깁니다.
4. **학생 수준 추정 (콜드 스타트):** 퀴즈 기록이 없는 새 학생은 프로필(대학·학점·전공)로 예측한 수준에서 시작합니다. 퀴즈 점수와 문제별 O/X가 쌓이면 베이지안으로 갱신해 실제 결과로 수준을 정합니다. 난이도 적합도의 폭 σ는 수준의 불확실성을 반영하므로 기록이 쌓일수록 σ가 좁아집니다.

## 결과

실제 데이터(학생 174명, 문제 143개)로 확인한 값입니다. 계산 과정은 [docs/CODE_EXPLANATION.md](docs/CODE_EXPLANATION.md)에 있습니다.

- 문제 분류 Top-1 61.5%, Top-3 76.9%
- LLM이 매긴 난이도와 실제 회차 평균 점수의 상관 −0.51 (p=0.003)

한계: 난이도는 정답 라벨 없이 LLM 프롬프트로 만든 값이라 신뢰도가 제한적이고 데이터가 적으면 소수 샘플에 민감합니다.

> 이 저장소에는 실제 학생·문제 데이터가 없습니다. 같은 형식의 가짜 예시 데이터(`examples/`, 가상 학생 12명·직접 지은 예시 문제 22개)로 테스트와 웹 데모가 돌아갑니다. 예시 데이터의 문제 임베딩은 무작위 벡터라서 추천 순위는 흐름 확인용입니다.

## 실행 방법

Python 3.13 이상과 [uv](https://docs.astral.sh/uv/)가 필요합니다.

```bash
git clone https://github.com/jomsu1111/Statistic_recommend.git
cd Statistic_recommend && uv sync
uv run streamlit run streamlit_app.py      # 웹 데모 (API 키 없이 가능, 저장소 루트에서 실행)
uv run pytest                              # 테스트 (API 키 불필요)
```

웹 데모는 브라우저에서 http://localhost:8501 로 엽니다. 결과 입력, 학생 수준 표시, 기록 관리는 API 키 없이 쓸 수 있습니다. 데모를 실행한 컴퓨터에서만 접속할 수 있게 하는 설정은 `.streamlit/config.toml`에 있습니다. Streamlit은 명령을 실행한 폴더에서 이 파일을 찾으므로 반드시 저장소 루트에서 실행하세요.

맞춤 추천과 문제 분류는 OpenAI API를 씁니다. 사용하는 모델은 `src/statrec/settings.py`에서 정합니다.

```bash
export OPENAI_API_KEY="sk-..."
uv run python -m statrec.recommender --student 학생A --top-k 3
```

웹 데모의 **맞춤 추천** 탭도 키가 있으면 동작합니다.

## 구조

```
src/statrec/      패키지 (scoring, level, recommender, problem_db, llm, app 등)
  evaluation/     설정값의 근거를 만든 검증 스크립트
examples/         가짜 예시 데이터와 생성 스크립트
tests/            pytest (API 호출 없음)
docs/             알고리즘 설명 (difficulty_aware_scoring.md, CODE_EXPLANATION.md)
private/          실제 데이터 자리 (git 제외)
```

데이터 폴더는 `STATREC_DATA` 환경변수 → `private/` → `examples/` 순서로 고릅니다. 설정값은 `src/statrec/settings.py`에 모여 있습니다.

## 데이터와 개인정보

- 실제 학생 데이터(이름·생년월일·학점 등)와 문제 이미지는 공개하지 않습니다. 이 저장소에는 가짜 예시 데이터만 있습니다.
- 실제 데이터로 돌릴 때는 같은 구조로 `private/`에 넣어 두면 자동으로 그 폴더를 읽습니다. `private/`는 `.gitignore`에 들어 있습니다.
- 웹 데모는 실행한 컴퓨터에서만 접속할 수 있게 설정되어 있습니다 (`.streamlit/config.toml`).

---

## 더 자세히

### 명령 정리

| 하는 일 | 명령 | API |
|---|---|---|
| 웹 데모 | `uv run streamlit run streamlit_app.py` | 추천 버튼마다 |
| 추천 (CLI) | `uv run python -m statrec.recommender --student 학생A` | 주제 분석 1회 + 주제별 임베딩 |
| 새 학생 가정 (콜드 스타트) | `uv run python -m statrec.recommender --student 학생A --new-student` | 위와 같음 |
| 문제 분류 시험 (3문제) | `uv run python -m statrec.problem_db --limit 3` | 문제당 2회 |
| 예시 데이터 다시 만들기 | `uv run python examples/build_examples.py` | 없음 |

모든 명령은 `--help`로 옵션을 볼 수 있습니다.

일부만 돌리는 시험 실행(`problem_db --limit`, `evaluation.student_level --dry-run`·`--max-students`)은 결과를 `*_trial` 파일(예: `multilabel_results_trial.csv`)에 쓰므로 추천이 읽는 기존 결과 파일을 덮어쓰지 않습니다. 옵션 없이 전체를 돌리면 기존 결과 파일을 새로 씁니다.

학생 수준 사전값(`statrec.evaluation.student_level`)과 검증 스크립트(`cold_start`, `sigma`, `level_update`, `school_label`)는 실제 학생 프로필·점수 데이터가 없으면 돌아가지 않거나 의미 있는 값이 나오지 않습니다. 예시 데이터에는 학생 프로필 파일이 없습니다.

### 핵심 알고리즘

수식과 근거는 [docs/difficulty_aware_scoring.md](docs/difficulty_aware_scoring.md), 단계별 결과 해석은 [docs/CODE_EXPLANATION.md](docs/CODE_EXPLANATION.md)에 있습니다.

```
타겟 난이도 : 사전값의 학생 백분위 → 같은 백분위의 문제 난이도, 이후 퀴즈·O/X로 베이지안 갱신
정답 확률   = logistic(0.79 + 0.32 × (타겟 − 문제 난이도))
1단계 후보  : 틀린 단원의 문제 중 코사인 유사도가 1위와 0.10 이내
2단계 점수  : cosine × exp(−(난이도 − 타겟)² / 2σ²),   σ = √(1.0² + 타겟 불확실성²)
```

기록이 없으면 σ가 넓어(2.12) 순위가 주로 관련도로 정해집니다. 기록이 쌓이면 σ가 좁아져(실제 데이터의 한 학생이 퀴즈 30회를 푼 뒤 약 1.13) 수준에 맞는 문제를 고릅니다. 주제에 맞는 쉬운 문제가 없으면 어렵더라도 같은 주제의 문제를 추천합니다.

설정값은 [src/statrec/settings.py](src/statrec/settings.py)에 모여 있고 각 값의 근거가 된 검증 스크립트가 주석에 적혀 있습니다.

### 데이터 흐름

```mermaid
flowchart LR
    subgraph S0["0단계: 학생 수준 사전값"]
        PROF["학생 프로필 xlsx"] --> SL["evaluation.student_level<br/>LLM 점수 예측 → 보정"]
        SCORE["stat_score.xlsx<br/>퀴즈 회차별 점수"] --> SL
        SL --> PRED["student_level_predictions.csv"]
    end

    subgraph S1["1단계: 문제 DB 구축"]
        IMG["문제 이미지"] --> PDB["problem_db<br/>VLM 분류 + 난이도"]
        PDB --> ML["multilabel_results.csv<br/>Top-3 강의 · 난이도"]
        PDB --> EMB[("sample_embeddings.json")]
    end

    subgraph S2["2단계: 취약 주제 분석"]
        LOG["오답 로그 csv"] --> AN["recommender.analyze_student_logs<br/>LLM이 주제별로 묶기"]
        AN --> TOP["주제마다<br/>검색 쿼리 · 틀린 단원 · 오답 수"]
    end

    subgraph S3["3단계: 두 단계 추천"]
        PRED --> LV["level.resolve_level<br/>사전값 → 백분위 → 베이지안 갱신"]
        SCORE --> LV
        LOG --> LV
        ML --> LV
        TOP --> C1["scoring.select_candidates<br/>틀린 단원 + 유사도 1위와 0.10 이내"]
        EMB --> C1
        C1 --> C2["scoring.score_problems<br/>유사도 × 난이도 적합도"]
        LV --> C2
        C2 --> OUT["주제별 Top-K 추천"]
    end

    OUT --> APP["웹 데모 (Streamlit)"]
    APP -- 푼 결과 O/X 기록 --> LOG
```

### 모듈 의존성

화살표 A → B는 A가 B를 import한다는 뜻입니다. `paths`(파일 경로)와 `settings`(모델·하이퍼파라미터)는 거의 모든 모듈이 쓰므로 그림에서 뺐습니다. OpenAI는 `llm`에서만 호출하고 클라이언트는 첫 호출 때 만들므로 다른 모듈은 API 키 없이 import할 수 있습니다.

```mermaid
flowchart TD
    streamlit_app["streamlit_app.py"] --> app

    subgraph core["statrec (코어)"]
        app --> recommender
        app --> level
        app --> data_io
        app --> lectures
        recommender --> level
        recommender --> scoring
        recommender --> llm
        recommender --> data_io
        recommender --> lectures
        level --> scoring
        level --> data_io
        scoring --> lectures
        problem_db --> llm
        problem_db --> lectures
    end

    subgraph ev["statrec.evaluation (검증 스크립트)"]
        student_level --> priors
        cold_start --> priors
        sigma --> priors
        level_update --> priors
        school_label
        embedding_eval
        embedding_pca
    end

    priors --> level
    priors --> data_io
    student_level --> llm
    student_level --> data_io
    cold_start --> data_io
    sigma --> level
    sigma --> data_io
    level_update --> level
    level_update --> data_io
    school_label --> data_io
    embedding_eval --> llm
    embedding_eval --> lectures
```

### 테스트

```bash
uv run pytest
uv run pytest --cov=statrec --cov-report=term
```

테스트는 API 키 없이 돌고 `private/`가 있어도 항상 `examples/` 데이터를 씁니다.

| 파일 | 검사 내용 |
|---|---|
| `tests/test_difficulty_scoring.py` | σ, 난이도 적합도, 단원·주제 후보 선택, 학생별 기록 분리, O/X 갱신 |
| `tests/test_app.py` | 웹 화면 흐름: 결과 입력 → 수준 반영 → 추천 표시 → 기록 삭제 → 학생 전환 (추천 함수는 가짜) |
| `tests/test_foundation.py` | API 키 지연 로딩, 강의 번호·이름 통일, 퀴즈 점수 읽기 규칙, 경로, 데이터 폴더 선택, 시험 실행이 결과 파일을 덮어쓰지 않음 |
| `tests/test_code_quality.py` | 모든 함수의 docstring·타입 힌트, `sys.path`·`os.chdir` 금지 |

2026-12-18에 다시 돌린 결과는 **22개 모두 통과, 전체 커버리지 39%**입니다.

| 모듈 | 커버리지 | 비고 |
|---|---|---|
| `app.py` | 93% | |
| `paths.py` | 94% | |
| `lectures.py` | 100% | |
| `level.py` | 87% | |
| `data_io.py` | 83% | |
| `scoring.py` | 81% | |
| `llm.py` | 60% | 실제 API 호출 부분 제외 |
| `recommender.py` | 15% | API를 부르는 `recommend()`·CLI는 테스트하지 않음 |
| `problem_db.py` | 35% | 명령줄 인자 처리만. 이미지 분류는 API가 필요 |
| `evaluation/student_level.py` | 18% | 명령줄 인자 처리만 |
| `evaluation/` 나머지 | 0~26% | 실제 학생 데이터가 필요한 일회성 분석 스크립트 |

점수 계산과 학생 수준 계산(추천의 핵심 로직)은 테스트로 검사합니다. API를 부르는 부분은 리팩터링 때 가짜 클라이언트로 전후 출력을 비교해 확인했습니다. 다만 그 비교는 아직 테스트로 남기지 않았습니다.
