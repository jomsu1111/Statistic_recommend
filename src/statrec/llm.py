"""OpenAI API 호출을 한 곳에 모읍니다.

클라이언트는 처음 API를 부를 때 만들어지므로, 이 모듈을 import하는 것만으로는 API 키가 필요 없습니다.
키는 환경변수 ``OPENAI_API_KEY``를 먼저 보고, 없으면 git에서 제외된 ``src/config.py``의 ``API_KEY``를 읽습니다.
"""
import functools
import json
import os
import runpy
import time
from collections.abc import Callable
from typing import Any, TypeVar

import openai

from statrec import paths
from statrec.settings import EMBEDDING_MODEL, LLM_MODEL

T = TypeVar("T")


def _resolve_api_key() -> str:
    """OpenAI API 키를 찾습니다. 환경변수가 우선이고, 없으면 ``src/config.py``의 ``API_KEY``를 씁니다.

    Raises:
        RuntimeError: 어느 쪽에서도 키를 찾지 못한 경우.
    """
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    if paths.LEGACY_CONFIG.exists():
        key = runpy.run_path(str(paths.LEGACY_CONFIG)).get("API_KEY")
        if key:
            return key
    raise RuntimeError(
        "OpenAI API 키가 없습니다. 환경변수 OPENAI_API_KEY를 설정하거나 "
        f"{paths.LEGACY_CONFIG}에 API_KEY = \"...\"를 적어 주세요."
    )


@functools.cache
def get_client() -> openai.OpenAI:
    """프로세스에서 함께 쓰는 OpenAI 클라이언트를 돌려줍니다 (처음 호출할 때 한 번만 만듭니다)."""
    return openai.OpenAI(api_key=_resolve_api_key())


def with_retry(fn: Callable[[], T], retries: int = 2) -> T:
    """API 호출이 일시적으로 실패하면 1초, 2초, ... 쉬었다가 다시 시도합니다.

    Args:
        fn: 인자 없이 호출할 함수.
        retries: 첫 시도 뒤에 더 시도할 횟수. 마지막 시도도 실패하면 예외를 그대로 올립니다.
    """
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception:
            if attempt == retries:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def embed_texts(texts: list[str], model: str = EMBEDDING_MODEL) -> list[list[float]]:
    """여러 텍스트를 한 번의 요청으로 임베딩합니다. 줄바꿈은 공백으로 바꿉니다."""
    cleaned = [t.replace("\n", " ") for t in texts]
    return [d.embedding for d in get_client().embeddings.create(input=cleaned, model=model).data]


def get_embedding(text: str, model: str = EMBEDDING_MODEL) -> list[float]:
    """텍스트 하나를 벡터로 바꿉니다 (text-embedding-3-small 기준 1,536차원)."""
    return embed_texts([text], model)[0]


def chat_json(messages: list[dict[str, Any]], model: str = LLM_MODEL) -> dict[str, Any]:
    """JSON 모드로 채팅 API를 호출하고 응답을 딕셔너리로 돌려줍니다."""
    response = get_client().chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_object"},
    )
    return json.loads(response.choices[0].message.content)
