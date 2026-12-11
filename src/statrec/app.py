"""오답 입력과 문제 추천 웹 데모 (Streamlit). 프로젝트 루트에서 실행합니다.

    uv run streamlit run streamlit_app.py

화면에 학생 정보와 학원 문제가 나오므로 이 컴퓨터에서만 접속되게 설정되어 있습니다 (.streamlit/config.toml).
이 설정은 실행한 폴더 기준으로 읽히므로 반드시 프로젝트 루트에서 실행하세요.
"""
import html
import os
import re
import shutil
from pathlib import Path

import pandas as pd
import streamlit as st

from statrec import data_io, lectures, level, paths, recommender
from statrec.settings import DEFAULT_STUDENT

LOG_COLUMNS = ["student_id", "filename", "chapter", "result", "reason"]
DIFFICULTY_MIN, DIFFICULTY_MAX = 1.0, 10.0


def log_csv() -> Path:
    """웹 데모가 기록을 쌓는 CSV 경로입니다. 환경변수 WEB_LOG_CSV로 바꿀 수 있습니다 (테스트용)."""
    return Path(os.environ.get("WEB_LOG_CSV", paths.WEB_LOG_CSV))


def ensure_log_file() -> None:
    """처음 실행할 때 샘플 로그로 기록 파일을 만듭니다. 이후 입력은 이 파일에만 쌓입니다."""
    if not log_csv().exists():
        log_csv().parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(paths.SAMPLE_LOG_CSV, log_csv())


def append_log(student: str, filename: str, lecture: int | str, result: str, reason: str) -> None:
    """학생의 문제 결과 한 줄을 기록 CSV 끝에 추가합니다 (student_data.csv와 같은 열 형식)."""
    logs = pd.read_csv(log_csv())
    row = {"student_id": student, "filename": filename, "chapter": f"{lecture}강",
           "result": result, "reason": reason.strip()}
    logs = pd.concat([logs, pd.DataFrame([row])], ignore_index=True)
    logs[LOG_COLUMNS].to_csv(log_csv(), index=False, encoding="utf-8-sig")


def delete_last_log(student: str) -> None:
    """이 학생의 가장 마지막 기록 한 줄을 지웁니다."""
    logs = pd.read_csv(log_csv())
    mine = logs.index[logs["student_id"] == student]
    if len(mine):
        logs.drop(index=mine[-1]).to_csv(log_csv(), index=False, encoding="utf-8-sig")


def natural_key(filename: str) -> list[int | str]:
    """'2-1.png'이 '10-1.png'보다 앞에 오도록 숫자를 숫자로 비교하는 정렬 키를 만듭니다."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", filename)]


def display_name(student: str) -> str:
    """학생 ID는 '이름+생년월일'이므로 화면 제목에는 이름만 씁니다."""
    return re.sub(r"\d+$", "", student) or student


def markup(content: str) -> None:
    """HTML을 그대로 화면에 그립니다. 사용자 입력은 넣기 전에 html.escape로 처리해야 합니다."""
    st.markdown(content, unsafe_allow_html=True)


@st.cache_data
def load_problems() -> pd.DataFrame:
    """문제 목록(파일명, 강의, 난이도)을 파일명 자연 순서로 읽습니다."""
    df = pd.read_csv(paths.MULTILABEL_CSV)[["파일명", "실제정답", "난이도점수"]]
    df.columns = ["filename", "lecture", "difficulty"]
    return df.iloc[sorted(range(len(df)), key=lambda i: natural_key(df["filename"].iloc[i]))].reset_index(drop=True)


@st.cache_data
def load_student_names() -> list[str]:
    """수준 예측 표에 있는 학생 이름 목록을 정렬해 돌려줍니다."""
    return sorted(pd.read_csv(paths.PREDICTIONS_CSV)["student_name"].dropna().astype(str).unique())


def show_problem_image(filename: str) -> None:
    """문제 이미지를 보여 주고, 파일이 없으면 경고를 띄웁니다."""
    path = paths.TEST_PROBLEMS_DIR / filename
    if path.exists():
        st.image(str(path), width="stretch")
    else:
        st.warning(f"문제 이미지를 찾을 수 없습니다: {filename}")


def result_form(student: str, filename: str, lecture: int | str, form_key: str) -> None:
    """문제 하나의 결과(O/X)와 틀린 이유를 받아 기록합니다."""
    with st.form(form_key, clear_on_submit=True):
        result = st.radio("풀어 본 결과", ["X (틀림)", "O (맞음)"], horizontal=True, key=f"{form_key}_result")
        reason = st.text_input("틀린 이유", placeholder="구체적일수록 분석이 정확해져요", key=f"{form_key}_reason")
        if st.form_submit_button("기록 저장", key=f"{form_key}_save", width="stretch"):
            mark = result[0]
            append_log(student, filename, lecture, mark, reason if mark == "X" else "")
            st.toast(f"{filename} 결과를 저장했습니다.")
            st.rerun()


def gauge_position(value: float) -> float:
    """1~10 난이도 값을 게이지 위의 위치(0~100%)로 바꿉니다. 범위 밖은 양끝에 붙입니다."""
    return min(max((value - DIFFICULTY_MIN) / (DIFFICULTY_MAX - DIFFICULTY_MIN), 0.0), 1.0) * 100


def difficulty_gauge(difficulty: float, level: dict) -> str:
    """내 수준, 난이도 허용 폭 σ, 이 문제의 난이도를 1~10 눈금 위에 나타냅니다."""
    target, sigma = level["target"], level["sigma"]
    left, right = gauge_position(target - sigma), gauge_position(target + sigma)
    return f"""
<div class="gauge" role="img" aria-label="내 수준 {target:.1f}, 문제 난이도 {difficulty:.1f}">
  <div class="gauge-label gauge-label-top" style="left:{gauge_position(target):.1f}%">내 수준 {target:.1f}</div>
  <div class="gauge-track">
    <div class="gauge-band" style="left:{left:.1f}%;width:{right - left:.1f}%"></div>
    <div class="gauge-target" style="left:{gauge_position(target):.1f}%"></div>
    <div class="gauge-problem" style="left:{gauge_position(difficulty):.1f}%"></div>
  </div>
  <div class="gauge-label gauge-label-bottom" style="left:{gauge_position(difficulty):.1f}%">이 문제 {difficulty:.1f}</div>
</div>"""


def difficulty_message(difficulty: float, target: float) -> str:
    """문제 난이도와 내 수준의 차이를 한 문장으로 설명합니다."""
    gap = difficulty - target
    if abs(gap) < 0.5:
        return "지금 수준에 잘 맞는 문제예요."
    if gap > 0:
        return f"지금 수준보다 {gap:.1f} 어려워요. 이 주제 후보 중에서 가장 잘 맞는 문제예요."
    return f"지금 수준보다 {-gap:.1f} 쉬워요. 개념을 다시 잡기 좋은 문제예요."


def show_level(level: dict | None) -> None:
    """사이드바에 현재 수준 카드(타겟 난이도, 출발점, 반영한 기록, σ)를 그립니다."""
    if level is None:
        st.info("이 학생의 수준 정보가 없어 난이도 조정 없이 유사도만으로 추천합니다.")
        return
    badge = '<span class="level-badge">새 학생 가정</span>' if level.get("assumed_new") else ""
    markup(f"""
<div class="level-card">
  <div class="level-title">지금 내 수준 {badge}</div>
  <div class="level-value">{level['target']:.1f}<small>±{level['target_sd']:.1f}</small></div>
  <div class="level-note">문제 난이도 1~10 눈금 기준</div>
  <dl class="level-rows">
    <div><dt>출발점</dt><dd>{level['prior_target']:.1f} (사전값 {level['prior_score']:.0f}점)</dd></div>
    <div><dt>반영한 기록</dt><dd>퀴즈 {level['n_quizzes']}회, 문제별 O/X {level['n_results']}개</dd></div>
    <div><dt>난이도 허용 폭 σ</dt><dd>{level['sigma']:.2f}</dd></div>
  </dl>
</div>""")


def show_recommendation(student: str, topic: dict, problem: dict, level: dict | None, solved: set[str]) -> None:
    """추천 문제 하나를 이미지, 난이도 게이지, 결과 입력 폼, 추천 근거와 함께 카드로 그립니다."""
    filename = problem["filename"]
    difficulty = problem["difficulty"]
    with st.container(border=True, key=f"card_{filename}"):
        image_col, info_col = st.columns([3, 2], gap="large")
        with image_col:
            markup(f'<div class="problem-title">{html.escape(str(problem["label"]))}강 · {html.escape(filename)}</div>')
            show_problem_image(filename)
        with info_col:
            if level is not None and difficulty is not None:
                markup(difficulty_gauge(difficulty, level))
                markup(f'<p class="problem-message">{difficulty_message(difficulty, level["target"])}</p>')
            if topic["chapters"] and lectures.normalize_lecture(problem["label"]) not in topic["chapters"]:
                st.caption("같은 단원에 남은 문제가 부족해 다른 단원에서 채웠어요.")

            if filename in solved:
                st.success("결과를 기록했어요.")
            else:
                result_form(student, filename, problem["label"], f"rec_{filename}")

            # 추천 근거 문장에는 풀이와 답이 들어 있을 수 있어서 기본으로 접어 둡니다.
            with st.expander("왜 이 문제인가요? (풀이가 들어 있을 수 있어요)"):
                if level is not None:
                    st.caption(f"점수 {problem['final_score']:.2f} = 유사도 {problem['cosine']:.2f} × "
                               f"난이도 적합도 {problem['fit']:.2f} · 후보 {topic['n_candidates']}개 중 "
                               f"유사도 {problem['candidate_rank']}위")
                st.write(problem["difficulty_reason"])
                if problem["detected_elements"]:
                    st.caption(" · ".join(problem["detected_elements"]))


def show_logs(student: str) -> None:
    """이 학생의 기록을 최신순으로 보여 주고, 마지막 기록 지우기 버튼을 둡니다."""
    logs = data_io.load_student_logs(log_csv(), student)
    if logs.empty:
        st.info("아직 기록이 없어요. 위에서 푼 문제의 결과를 입력해 주세요.")
        return

    rows = []
    for _, row in logs.iloc[::-1].iterrows():
        mark = str(row["result"]).strip().upper()
        chip = "chip-wrong" if mark == "X" else "chip-right"
        filename = "" if pd.isna(row["filename"]) else str(row["filename"])
        reason = "" if pd.isna(row["reason"]) else str(row["reason"])
        rows.append(f"""
<div class="log-row">
  <span class="chip {chip}">{html.escape(mark)}</span>
  <span class="log-where">{html.escape(str(row['chapter']))}<small>{html.escape(filename) or '문제 미지정'}</small></span>
  <span class="log-reason">{html.escape(reason) or '<em>이유 없음</em>'}</span>
</div>""")
    markup(f'<div class="log-list">{"".join(rows)}</div>')
    if st.button("마지막 기록 지우기", key="delete_last"):
        delete_last_log(student)
        st.session_state.pop("result", None)
        st.rerun()


def page_entry(student: str, problems: pd.DataFrame, solved: set[str]) -> None:
    """'결과 입력' 탭: 단원과 문제를 골라 결과를 기록하고, 내 기록을 보여 줍니다."""
    markup('<h2 class="section-title">푼 문제 결과 입력</h2>')
    lecture_col, problem_col = st.columns(2)
    lectures = list(dict.fromkeys(problems["lecture"]))
    with lecture_col:
        lecture = st.selectbox("단원", lectures, format_func=lambda v: f"{v}강", key="entry_lecture")
    names = problems.loc[problems["lecture"] == lecture, "filename"].tolist()
    with problem_col:
        filename = st.selectbox("문제", names, key="entry_problem",
                                format_func=lambda f: f"{f}  (기록 있음)" if f in solved else f)

    with st.container(border=True, key="card_entry"):
        image_col, form_col = st.columns([3, 2], gap="large")
        with image_col:
            show_problem_image(filename)
        with form_col:
            result_form(student, filename, lecture, "entry")

    markup('<h2 class="section-title">내 기록</h2>')
    show_logs(student)


def page_recommend(student: str, assume_new: bool, top_k: int, solved: set[str]) -> None:
    """'맞춤 추천' 탭: 버튼을 누르면 추천을 만들고(API 호출), 주제별 추천 카드를 그립니다."""
    request = (student, assume_new, top_k)
    if st.button("맞춤 문제 추천받기", key="run_recommend"):
        try:
            with st.spinner("오답을 분석하고 문제를 고르는 중이에요"):
                st.session_state["result"] = recommender.recommend(log_csv(), paths.SAMPLE_EMBEDDINGS_JSON, student, top_k, assume_new)
            st.session_state["result_request"] = request
        except Exception as exc:
            st.error(f"추천을 만들지 못했습니다 ({exc.__class__.__name__}). OpenAI 크레딧과 API 키를 확인해 주세요.")
            return
    st.caption("누를 때마다 OpenAI API를 호출합니다 (오답 분석 1번, 주제별 검색 임베딩).")

    if st.session_state.get("result_request") != request or "result" not in st.session_state:
        markup('<div class="empty-card">버튼을 누르면 내 오답을 분석해서 지금 풀면 좋은 문제를 골라 드려요.</div>')
        return

    result = st.session_state["result"]
    if result["n_excluded"]:
        st.caption(f"이미 기록이 있는 {result['n_excluded']}문제는 추천에서 뺐어요.")

    for topic in result["topics"]:
        if not topic.get("recommendations"):
            continue
        chapters = ", ".join(f"{c}강" for c in topic["chapters"]) or "단원 정보 없음"
        markup(f"""
<div class="topic-head">
  <span class="topic-pill">오답 {topic['count']}건 · {html.escape(chapters)}</span>
  <h3>{html.escape(topic['topic'])}</h3>
  <p>{html.escape(topic['error_pattern'])}</p>
</div>""")
        for problem in topic["recommendations"]:
            show_recommendation(student, topic, problem, result["level"], solved)

    skipped = [t["topic"] for t in result["topics"] if t.get("slots") == 0]
    if skipped:
        st.info(f"추천 개수가 부족해 빠진 주제: {', '.join(skipped)}. 왼쪽에서 추천 개수를 늘리면 포함됩니다.")


def main() -> None:
    """웹 데모 화면 전체를 그립니다. Streamlit이 상호작용마다 다시 호출합니다."""
    st.set_page_config(page_title="통계학 문제 추천", layout="wide")
    markup(f"<style>{paths.APP_STYLE_CSS.read_text(encoding='utf-8')}</style>")
    ensure_log_file()
    problems = load_problems()
    students = load_student_names()

    with st.sidebar:
        markup('<div class="brand">통계학<br>문제 추천</div>')
        default = students.index(DEFAULT_STUDENT) if DEFAULT_STUDENT in students else 0
        student = st.selectbox("학생", students, index=default, key="student")
        assume_new = st.checkbox("퀴즈 기록이 없는 새 학생으로 가정", key="assume_new")
        top_k = st.slider("추천 개수", 1, 8, 4, key="top_k")
        logs = data_io.load_student_logs(log_csv(), student)
        show_level(level.resolve_level(student, data_io.load_difficulty_map(), assume_new, logs))
        st.caption("어려운 문제를 맞히면 많이 오르고, 쉬운 문제를 틀리면 많이 내려가요. "
                   "기록이 쌓일수록 수준을 더 확신하게 되어 허용 폭이 좁아져요.")

    solved = data_io.solved_filenames(logs)
    markup(f"""
<section class="hero">
  <span class="hero-pill">오답 분석 맞춤 추천</span>
  <h1>{html.escape(display_name(student))} 학생,<br>틀린 개념을 수준에 맞게 다시 잡아요</h1>
  <p>틀린 단원에서 주제가 맞는 문제를 먼저 고르고, 지금 수준에 가장 잘 맞는 문제를 추천합니다.</p>
</section>""")

    recommend_tab, entry_tab = st.tabs(["맞춤 추천", "결과 입력"])
    with recommend_tab:
        page_recommend(student, assume_new, top_k, solved)
    with entry_tab:
        page_entry(student, problems, solved)


if __name__ == "__main__":
    main()
