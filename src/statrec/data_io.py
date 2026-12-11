"""데이터 파일 읽기: 학생 이름 표기 통일, 퀴즈 점수(xlsx), 오답 로그(csv), 문제 난이도·임베딩.

퀴즈 점수 파일(``stat_score.xlsx``)의 규칙
    - 학생은 ``고유이름`` 열(이름+생년월일)로 구분합니다.
    - 점수 열은 ``quiz{회차}_score``, 응시일 열은 ``quiz{회차}_date``입니다.
    - 0점은 결시로 보고 평균과 응시 횟수에서 뺍니다.
"""
import functools
import json
import re
import unicodedata
from os import PathLike
from typing import Any

import pandas as pd

from statrec import paths

QUIZ_SCORE_COLUMN = re.compile(r"quiz(\d+)_score")


def canon(text: Any) -> str:
    """학생 이름을 비교할 수 있게 통일합니다: NFC 정규화, 폭 없는 공백(\\u200b)과 모든 공백 제거."""
    s = unicodedata.normalize("NFC", str(text))
    s = s.replace("​", "")
    return re.sub(r"\s+", "", s.strip())


def quiz_score_columns(df: pd.DataFrame) -> dict[int, str]:
    """``quiz{n}_score`` 열을 찾아 {회차: 열 이름}으로 돌려줍니다 (열 순서 유지)."""
    return {int(m.group(1)): c for c in df.columns if (m := QUIZ_SCORE_COLUMN.fullmatch(str(c).strip()))}


def score_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """퀴즈 점수 열만 숫자로 바꿔 돌려줍니다. 0점(결시)은 NaN으로 바꿉니다.

    Raises:
        ValueError: ``quiz*_score`` 열이 하나도 없는 경우.
    """
    columns = list(quiz_score_columns(df).values())
    if not columns:
        raise ValueError("stat_score.xlsx에서 quiz*_score 컬럼을 찾지 못했습니다.")
    scores = df[columns].apply(pd.to_numeric, errors="coerce")
    return scores.mask(scores == 0)


@functools.lru_cache(maxsize=1)
def load_quiz_scores(score_xlsx: str | PathLike = paths.SCORE_XLSX) -> dict[str, dict[int, float]]:
    """{학생: {회차: 점수}}를 읽습니다. 0점은 결시로 봅니다. 파일이 없으면 빈 딕셔너리.

    같은 이름이 여러 행이면 마지막 행이 남습니다.
    """
    try:
        df = pd.read_excel(score_xlsx)
    except FileNotFoundError:
        print(f"[경고] {score_xlsx} 파일이 없어 퀴즈 기록 없이 사전값만 사용합니다.")
        return {}

    columns = quiz_score_columns(df)
    scores = {}
    for _, row in df.iterrows():
        values = {q: pd.to_numeric(row[c], errors="coerce") for q, c in columns.items()}
        scores[canon(row.get("고유이름", ""))] = {q: float(v) for q, v in values.items() if not pd.isna(v) and v != 0}
    return scores


def load_quiz_attempts(score_xlsx: str | PathLike) -> dict[str, list[tuple[int, float]]]:
    """학생별 (회차, 점수)를 실제 응시 날짜 순으로 돌려줍니다. 0점은 미응시로 봅니다.

    날짜가 없는 회차는 맨 뒤로 보내고, 같은 날짜끼리는 회차 번호 순입니다.
    응시 기록이 없는 학생은 빠지고, 같은 이름이 여러 행이면 마지막 행이 남습니다.
    """
    df = pd.read_excel(score_xlsx)
    columns = sorted(quiz_score_columns(df).items())

    seqs = {}
    for _, row in df.iterrows():
        attempts = []
        for q, column in columns:
            score = pd.to_numeric(row.get(column), errors="coerce")
            if pd.isna(score) or score == 0:
                continue
            date = pd.to_datetime(row.get(f"quiz{q}_date"), errors="coerce")
            attempts.append((pd.isna(date), date if not pd.isna(date) else pd.Timestamp.max, q, float(score)))
        attempts.sort()
        name = canon(row.get("고유이름", ""))
        if name and attempts:
            seqs[name] = [(a[2], a[3]) for a in attempts]
    return seqs


def attempt_scores(attempts: dict[str, list[tuple[int, float]]]) -> dict[str, list[float]]:
    """``load_quiz_attempts`` 결과에서 회차 번호를 빼고 점수만 남깁니다 (순서 유지)."""
    return {name: [score for _, score in seq] for name, seq in attempts.items()}


def load_student_logs(csv_path: str | PathLike, student_id: str | None = None) -> pd.DataFrame:
    """오답 로그를 읽습니다. student_id를 주면 그 학생의 기록만 돌려줍니다 (없으면 파일의 모든 행)."""
    df = pd.read_csv(csv_path)
    return df if student_id is None else df[df["student_id"] == student_id]


def solved_filenames(logs: pd.DataFrame) -> set[str]:
    """로그에 파일명이 적힌, 이미 풀어 본 문제들입니다. 맞힌 문제와 틀린 문제를 모두 포함합니다."""
    return set(logs["filename"].dropna().astype(str).str.strip()) - {""}


def load_difficulty_map(multilabel_csv: str | PathLike = paths.MULTILABEL_CSV) -> dict[str, float]:
    """multilabel_results.csv에서 {파일명: 난이도점수}를 읽습니다.

    파일이 없거나 '파일명'·'난이도점수' 열이 없으면 경고를 출력하고 빈 딕셔너리를 돌려줍니다.
    """
    try:
        df = pd.read_csv(multilabel_csv)
    except FileNotFoundError:
        print(f"[경고] {multilabel_csv} 파일을 찾을 수 없어 난이도 정보를 사용하지 않습니다.")
        return {}

    if "파일명" not in df.columns or "난이도점수" not in df.columns:
        print("[경고] multilabel_results.csv에 '파일명' 또는 '난이도점수' 컬럼이 없습니다.")
        return {}

    df["난이도점수"] = pd.to_numeric(df["난이도점수"], errors="coerce")
    return dict(zip(df["파일명"], df["난이도점수"]))


def load_embeddings(json_path: str | PathLike = paths.SAMPLE_EMBEDDINGS_JSON) -> list[dict[str, Any]]:
    """문제 임베딩 JSON(sample_embeddings.json)을 읽습니다. 항목마다 filename, label, embedding 등이 있습니다."""
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)
