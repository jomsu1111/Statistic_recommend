"""프로젝트 파일 경로를 한 곳에서 관리합니다.

모든 경로는 절대 경로이므로 어느 폴더에서 실행해도 같은 파일을 가리킵니다.

데이터 폴더(``DATA_ROOT``)는 다음 순서로 정합니다.

1. 환경변수 ``STATREC_DATA``
2. 프로젝트 루트의 ``private/`` (실제 학생·문제 데이터, git 제외)
3. 프로젝트 루트의 ``examples/`` (공개용 가짜 예시 데이터)

패키지를 다른 곳에 설치해 쓸 때는 환경변수 ``STATREC_ROOT``로 루트를 지정합니다.
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("STATREC_ROOT", Path(__file__).resolve().parents[2]))

# --- API 키 (git 제외 파일, 선택) ---
LEGACY_CONFIG = ROOT / "src" / "config.py"


def _data_root() -> Path:
    """데이터 폴더를 고릅니다: ``STATREC_DATA`` → ``private/`` → ``examples/``."""
    if env := os.environ.get("STATREC_DATA"):
        return Path(env).resolve()
    private = ROOT / "private"
    return private if private.is_dir() else ROOT / "examples"


DATA_ROOT = _data_root()
EXAMPLES_ROOT = ROOT / "examples"

# --- 문제 DB ---
DATA_DIR = DATA_ROOT / "data"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
TEST_PROBLEMS_DIR = DATA_DIR / "test_problems"
GROUND_TRUTH_CSV = DATA_DIR / "ground_truth.csv"
MULTILABEL_CSV = DATA_DIR / "multilabel_results.csv"
SAMPLE_EMBEDDINGS_JSON = EMBEDDINGS_DIR / "sample_embeddings.json"

# --- 학생 오답 기록 ---
SAMPLE_LOG_CSV = DATA_DIR / "student_data.csv"
WEB_LOG_CSV = DATA_DIR / "web_student_logs.csv"

# --- 학생 수준 데이터와 검증 결과 ---
STUDENT_LEVEL_DIR = DATA_ROOT / "student_level_eval"
SCORE_XLSX = STUDENT_LEVEL_DIR / "stat_score.xlsx"
STUDENT_INFO_XLSX = STUDENT_LEVEL_DIR / "상경계 학생 정보 .xlsx"
PREDICTIONS_CSV = STUDENT_LEVEL_DIR / "student_level_predictions.csv"
STUDENT_LEVEL_SUMMARY_JSON = STUDENT_LEVEL_DIR / "student_level_eval_summary.json"
INPUT_PAYLOADS_JSON = STUDENT_LEVEL_DIR / "student_level_input_payloads.json"
SCHOOL_LABEL_GROUP_CSV = STUDENT_LEVEL_DIR / "school_label_group_stats.csv"
COLD_START_CSV = STUDENT_LEVEL_DIR / "cold_start_eval_summary.csv"
SCHOOL_LABEL_SUMMARY_CSV = STUDENT_LEVEL_DIR / "school_label_analysis_summary.csv"
SCHOOL_LABEL_CORR_GROUP_CSV = STUDENT_LEVEL_DIR / "school_label_corr_group_stats.csv"

# --- 탐색적 분석 결과 ---
EDA_DIR = DATA_ROOT / "eda"
EMBEDDING_EVAL_CSV = EDA_DIR / "embedding_eval_summary.csv"
PCA_PNG = EDA_DIR / "sample_internal_clusters.png"

def trial_path(path: str | os.PathLike) -> Path:
    """시험 실행 결과를 쓸 경로: 같은 폴더에 이름 끝에 ``_trial``을 붙입니다 (예: ``a.csv`` → ``a_trial.csv``)."""
    path = Path(path)
    return path.with_name(f"{path.stem}_trial{path.suffix}")


# --- 웹 데모 ---
APP_STYLE_CSS = Path(__file__).resolve().parent / "app_style.css"
