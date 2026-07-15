"""LLMClient 单元测试(mock OpenAI 客户端)。

覆盖:rewrite 正常解析、异常降级、意图兜底;generate_stream 增量产出。
不访问真实 DeepSeek,全部用 mock。
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from app.models.schemas import Source
from app.services.llm_client import LLMClient


def _resp(content: str) -> SimpleNamespace:
    """构造 chat.completions.create 的非流式返回。"""
    msg = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def test_rewrite_parses_json() -> None:
    """正常返回 JSON 时应解析出 intent 与改写查询。"""
    client = MagicMock()
    client.chat.completions.create.return_value = _resp(
        '{"intent":"qa","rewritten_query":"Qdrant 支持 Windows 吗"}'
    )
    llm = LLMClient(client, "deepseek-chat")
    out = llm.rewrite("它支持 Windows 吗", [("Qdrant 是什么", "向量库")])
    assert out == {"intent": "qa", "rewritten_query": "Qdrant 支持 Windows 吗"}


def test_rewrite_fallback_on_bad_json() -> None:
    """返回非 JSON 时降级为 qa + 原始 query。"""
    client = MagicMock()
    client.chat.completions.create.return_value = _resp("这不是JSON")
    llm = LLMClient(client, "deepseek-chat")
    out = llm.rewrite("原始问题", [])
    assert out == {"intent": "qa", "rewritten_query": "原始问题"}


def test_rewrite_invalid_intent_defaults_qa() -> None:
    """intent 取值异常时兜底为 qa。"""
    client = MagicMock()
    client.chat.completions.create.return_value = _resp(
        '{"intent":"weird","rewritten_query":"q"}'
    )
    llm = LLMClient(client, "deepseek-chat")
    assert llm.rewrite("q", [])["intent"] == "qa"


def test_generate_stream_yields_deltas() -> None:
    """流式返回应逐段产出非空文本增量。"""
    chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="答"))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="案"))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
    ]
    client = MagicMock()
    client.chat.completions.create.return_value = iter(chunks)
    llm = LLMClient(client, "deepseek-chat")
    src = [Source(doc_id="d", doc_name="f", chunk_index=0, text="内容", score=1.0)]
    assert list(llm.generate_stream("问题", src)) == ["答", "案"]
