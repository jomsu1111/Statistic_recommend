"""
웹 데모 화면 검증 스크립트

브라우저와 OpenAI API 없이, 화면을 실행해 결과 입력과 추천 표시 흐름을 확인한다.
추천 함수는 가짜 결과를 돌려주도록 바꿔서 테스트한다.
"""

import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("STATREC_DATA", str(Path(__file__).resolve().parents[1] / "examples"))  # 파일을 직접 실행할 때도 예시 데이터

import pandas as pd  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from statrec import data_io, level, paths, recommender  # noqa: E402

APP = str(paths.ROOT / "streamlit_app.py")
STUDENT = "학생A"


def fake_recommend(csv_path: Any, data_path: Any, student_name: str, top_k: int, assume_new: bool) -> dict[str, Any]:
    """API 없이 고정된 추천 결과를 돌려주는 가짜 recommend입니다 (학생 수준만 실제로 계산)."""
    problem = {"filename": "21-4.png", "label": 21, "difficulty": 6.2, "final_score": 0.05, "cosine": 0.5, "fit": 0.1,
               "candidate_rank": 3, "difficulty_reason": "풀이 근거", "detected_elements": ["변수 변환"]}
    topic = {"topic": "야코비안", "error_pattern": "절댓값 누락", "search_query": "q", "count": 2,
             "chapters": ["21"], "slots": 1, "n_candidates": 4, "recommendations": [problem]}
    return {"topics": [topic], "level": level.resolve_level(student_name, data_io.load_difficulty_map(), assume_new), "n_excluded": 0}


def run_app() -> AppTest:
    """앱을 한 번 실행하고, 예외가 없었는지 확인한 AppTest를 돌려줍니다."""
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def test_entry_and_recommend_flow() -> None:
    """결과 입력 → 수준 반영 → 추천 표시 → 추천 문제 기록 → 기록 삭제 → 학생 전환 흐름을 확인합니다."""
    with tempfile.TemporaryDirectory() as d:
        log_path = Path(d) / "logs.csv"
        os.environ["WEB_LOG_CSV"] = str(log_path)
        original = recommender.recommend
        recommender.recommend = fake_recommend
        try:
            at = run_app()
            assert log_path.exists(), "처음 실행하면 샘플로 기록 파일을 만들어야 합니다."
            n_before = len(pd.read_csv(log_path))

            # 결과 입력: 틀린 이유와 함께 저장
            at.selectbox(key="entry_lecture").set_value(21)
            at.run()
            at.selectbox(key="entry_problem").set_value("21-1.png")
            at.text_input(key="entry_reason").set_value("면적비 이해 부족")
            at.button(key="entry_save").click().run()
            assert not at.exception, at.exception
            logs = pd.read_csv(log_path)
            row = logs.iloc[-1]
            assert len(logs) == n_before + 1
            assert (row["student_id"], row["filename"], row["chapter"], row["result"], row["reason"]) == (
                STUDENT, "21-1.png", "21강", "X", "면적비 이해 부족")
            print("  [통과] 입력한 결과가 student_data.csv와 같은 형식으로 저장됩니다.")
            assert any("O/X 1개" in m.value for m in at.sidebar.markdown), "입력한 O/X가 타겟에 반영되어야 합니다."
            print("  [통과] 입력한 O/X가 왼쪽의 타겟 난이도에 바로 반영됩니다.")

            # 추천 표시 후, 추천된 문제의 결과를 바로 기록
            at.button(key="run_recommend").click().run()
            assert not at.exception, at.exception
            assert any("야코비안" in m.value for m in at.markdown)
            at.button(key="rec_21-4.png_save").click().run()
            assert not at.exception, at.exception
            row = pd.read_csv(log_path).iloc[-1]
            assert row["filename"] == "21-4.png" and row["result"] == "X"
            assert any("기록했어요" in s.value for s in at.success)
            print("  [통과] 추천 결과가 표시되고, 추천된 문제의 결과를 바로 기록할 수 있습니다.")

            # 마지막 기록 지우기
            n = len(pd.read_csv(log_path))
            at.button(key="delete_last").click().run()
            assert not at.exception, at.exception
            assert len(pd.read_csv(log_path)) == n - 1
            print("  [통과] 마지막 기록을 지울 수 있습니다.")

            # 다른 학생 기록과 섞이지 않음
            other = [s for s in at.selectbox(key="student").options if s != STUDENT][0]
            at.selectbox(key="student").set_value(other)
            at.run()
            assert not at.exception, at.exception
            assert not any('class="log-row"' in m.value for m in at.markdown), "기록이 없는 학생에게 다른 학생의 기록이 보이면 안 됩니다."
            print("  [통과] 학생을 바꾸면 그 학생의 기록만 보입니다.")
        finally:
            recommender.recommend = original
            os.environ.pop("WEB_LOG_CSV", None)


if __name__ == "__main__":
    test_entry_and_recommend_flow()
    print("\n  전체 테스트 통과")
