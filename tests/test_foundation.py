"""기반 모듈 검증: API 키 지연 로딩, 강의 번호 통일, 이름 통일, 퀴즈 점수 읽기 규칙, 경로 (API 호출 없음)."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from statrec import data_io, lectures, llm, paths


def test_import_needs_no_api_key() -> None:
    """키가 없어도 추천 엔진과 앱 모듈을 import할 수 있어야 합니다 (키는 실제 호출 때만 읽음)."""
    code = "import statrec.recommender, statrec.problem_db, statrec.evaluation.student_level"
    env = {"PATH": "", "STATREC_ROOT": tempfile.gettempdir()}  # 키 파일도 환경변수도 없는 상태
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_missing_key_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """키를 어디서도 찾지 못하면 설정 방법을 알려 주는 RuntimeError가 나야 합니다."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(paths, "LEGACY_CONFIG", Path(tempfile.gettempdir()) / "no_such_config.py")
    llm.get_client.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
            llm.get_client()
    finally:
        llm.get_client.cache_clear()


def test_env_key_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    """환경변수 키가 있으면 config.py보다 먼저 씁니다."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-env")
    assert llm._resolve_api_key() == "sk-test-env"


def test_normalize_lecture() -> None:
    """강의 번호의 여러 표기가 하나로 모이고, 30·31강은 30-31로 묶여야 합니다."""
    cases = [(21, "21"), (21.0, "21"), ("21", "21"), ("21강", "21"), ("30", "30-31"), (31, "30-31"),
             ("30-31", "30-31"), ("30-31강", "30-31"), (None, ""), ("", ""), ("abc", "")]
    for value, expected in cases:
        assert lectures.normalize_lecture(value) == expected, value
    assert len(lectures.LECTURE_GUIDE) == 35  # 1~36강, 30-31강은 하나


def test_canon() -> None:
    """이름의 공백, 폭 없는 공백, 유니코드 분해형 차이를 없애야 합니다."""
    assert data_io.canon(" 홍 길동​ ") == "홍길동"
    assert data_io.canon("가") == "가"  # NFD → NFC


def test_quiz_loading_rules() -> None:
    """0점은 결시, 응시 순서는 날짜 순(날짜 없으면 뒤로), 중복 이름은 마지막 행이 남는 규칙을 확인합니다."""
    df = pd.DataFrame({
        "고유이름": ["가 010101", "나020202", "가010101"],
        "quiz1_score": [80, 0, 50],
        "quiz1_date": ["2026-03-10", None, None],
        "quiz2_score": [90, 70, None],
        "quiz2_date": ["2026-03-01", None, None],
        "school_label": [1, 2, 1],
    })
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "scores.xlsx"
        df.to_excel(path, index=False)

        attempts = data_io.load_quiz_attempts(path)
        assert attempts == {"가010101": [(1, 50.0)], "나020202": [(2, 70.0)]}

        df.iloc[[0]].to_excel(path, index=False)
        assert data_io.load_quiz_attempts(path) == {"가010101": [(2, 90.0), (1, 80.0)]}  # 3/1 응시가 먼저

        matrix = data_io.score_matrix(df)
        assert matrix.loc[1, "quiz1_score"] != matrix.loc[1, "quiz1_score"]  # 0점 → NaN
        assert data_io.quiz_score_columns(df) == {1: "quiz1_score", 2: "quiz2_score"}


def test_paths_are_absolute() -> None:
    """모든 기본 경로는 절대 경로여야 어느 폴더에서 실행해도 같은 파일을 가리킵니다."""
    path_values = [v for v in vars(paths).values() if isinstance(v, Path)]
    assert path_values and all(p.is_absolute() for p in path_values)
    assert paths.SAMPLE_EMBEDDINGS_JSON.exists() and paths.PREDICTIONS_CSV.exists()


def test_data_root_prefers_private(tmp_path: Path) -> None:
    """데이터 폴더는 STATREC_DATA → private/ → examples/ 순서로 고릅니다."""
    code = "from statrec import paths; print(paths.DATA_ROOT.name)"

    def data_root(**env: str) -> str:
        """주어진 환경변수로 새 파이썬을 띄워 DATA_ROOT 폴더 이름을 읽습니다."""
        full_env = {"PATH": os.environ["PATH"], "STATREC_ROOT": str(tmp_path), **env}
        return subprocess.run([sys.executable, "-c", code], env=full_env, capture_output=True, text=True, check=True).stdout.strip()

    assert data_root() == "examples"
    (tmp_path / "private").mkdir()
    assert data_root() == "private"
    assert data_root(STATREC_DATA=str(tmp_path / "custom")) == "custom"


def test_trial_runs_do_not_overwrite_results() -> None:
    """일부만 돌리는 시험 실행은 기본 결과 파일이 아닌 *_trial 파일에 씁니다. 경로를 직접 주면 그 경로를 씁니다."""
    from statrec import problem_db
    from statrec.evaluation import student_level

    full = problem_db.parse_args([])
    assert (full.output_csv, full.output_json) == (str(paths.MULTILABEL_CSV), str(paths.SAMPLE_EMBEDDINGS_JSON))
    trial = problem_db.parse_args(["--limit", "3"])
    assert trial.output_csv == str(paths.trial_path(paths.MULTILABEL_CSV))
    assert trial.output_json.endswith("sample_embeddings_trial.json")
    assert problem_db.parse_args(["--limit", "3", "--output-csv", "x.csv"]).output_csv == "x.csv"

    assert student_level.parse_args([]).output_pred_csv == str(paths.PREDICTIONS_CSV)
    assert student_level.parse_args(["--calibrate-only"]).output_pred_csv == str(paths.PREDICTIONS_CSV)
    for argv in (["--dry-run"], ["--max-students", "5"]):
        args = student_level.parse_args(argv)
        outputs = [args.output_pred_csv, args.output_summary_json, args.output_input_json, args.output_group_csv]
        assert all(Path(o).stem.endswith("_trial") for o in outputs), argv
    assert student_level.parse_args(["--dry-run", "--output-pred-csv", "p.csv"]).output_pred_csv == "p.csv"
