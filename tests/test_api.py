"""API 端点测试(FastAPI TestClient + mock 图/依赖)。

覆盖:上传成功/超限/解析失败、列表、删除、query SSE 事件序列(qa/chat/无召回)、health。
不依赖真实 infinity/qdrant/DeepSeek。
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import documents, health, query
from app.config import Settings
from app.models.schemas import DocumentInfo, Source


def _make_app(
    *, query_state: dict, ingest_result: dict | None = None, deps: MagicMock | None = None
) -> FastAPI:
    """组装一个注入了 mock 图与依赖的应用。"""
    app = FastAPI()
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(query.router)
    app.state.settings = Settings(max_upload_mb=1, deepseek_api_key="k")
    app.state.deps = deps or MagicMock()
    app.state.ingest_graph = MagicMock()
    app.state.ingest_graph.invoke.return_value = ingest_result or {
        "doc_id": "sha256:abc",
        "written": 3,
    }
    app.state.query_graph = MagicMock()
    app.state.query_graph.invoke.return_value = query_state
    return app


def test_upload_success() -> None:
    """上传成功返回 doc_id 与 chunk 数。"""
    app = _make_app(query_state={})
    client = TestClient(app)
    r = client.post("/documents", files={"file": ("a.md", b"# T\nhello", "text/markdown")})
    assert r.status_code == 200
    assert r.json() == {
        "doc_id": "sha256:abc",
        "doc_name": "a.md",
        "chunks": 3,
        "status": "ok",
    }


def test_upload_too_large() -> None:
    """超过大小上限返回 413。"""
    app = _make_app(query_state={})
    client = TestClient(app)
    big = b"x" * (2 * 1024 * 1024)  # 2MB > 1MB 上限
    r = client.post("/documents", files={"file": ("big.txt", big, "text/plain")})
    assert r.status_code == 413


def test_upload_parse_error() -> None:
    """摄取抛 ValueError 返回 422。"""
    app = _make_app(query_state={})
    app.state.ingest_graph.invoke.side_effect = ValueError("解析结果为空")
    client = TestClient(app)
    r = client.post("/documents", files={"file": ("x.txt", b"data", "text/plain")})
    assert r.status_code == 422


def test_list_documents() -> None:
    """列表返回聚合文档。"""
    deps = MagicMock()
    deps.vector_store.list_documents.return_value = [
        DocumentInfo(doc_id="d1", doc_name="a.md", chunks=2)
    ]
    app = _make_app(query_state={}, deps=deps)
    r = TestClient(app).get("/documents")
    assert r.status_code == 200
    assert r.json()[0]["doc_id"] == "d1"


def test_delete_document() -> None:
    """删除调用 vector_store 并回执。"""
    deps = MagicMock()
    app = _make_app(query_state={}, deps=deps)
    r = TestClient(app).delete("/documents/sha256:abc")
    assert r.status_code == 200
    deps.vector_store.delete_by_doc.assert_called_once_with("sha256:abc")


def _parse_sse(text: str) -> list[tuple[str, str]]:
    """把 SSE 原始文本解析为 [(event, data), ...]。"""
    events = []
    cur_event = None
    for line in text.splitlines():
        if line.startswith("event:"):
            cur_event = line[len("event:"):].strip()
        elif line.startswith("data:") and cur_event is not None:
            events.append((cur_event, line[len("data:"):].strip()))
    return events


def test_query_qa_stream() -> None:
    """qa 问答:SSE 应含 meta→sources→token→done,token 来自 LLM 流。"""
    deps = MagicMock()
    deps.sessions.ensure_session.return_value = "sess1"
    deps.llm.generate_stream.return_value = iter(["答", "案"])
    src = Source(doc_id="d", doc_name="f", chunk_index=0, text="c", score=0.9)
    app = _make_app(
        query_state={"intent": "qa", "rewritten_query": "q", "sources": [src]},
        deps=deps,
    )
    with TestClient(app) as client:
        r = client.post("/query", json={"query": "问题"})
    assert r.status_code == 200
    assert r.headers["X-Session-Id"] == "sess1"
    events = _parse_sse(r.text)
    kinds = [e for e, _ in events]
    assert kinds[0] == "meta"
    assert "sources" in kinds
    assert kinds.count("token") == 2  # 两个 delta
    assert kinds[-1] == "done"
    # 会话写回被调用
    deps.sessions.append.assert_called_once()


def test_query_chat_stream_skips_llm() -> None:
    """chat 意图:返回固定问候,不调用 LLM 生成。"""
    deps = MagicMock()
    deps.sessions.ensure_session.return_value = "s"
    app = _make_app(
        query_state={"intent": "chat", "rewritten_query": "你好", "sources": []},
        deps=deps,
    )
    with TestClient(app) as client:
        r = client.post("/query", json={"query": "你好"})
    events = _parse_sse(r.text)
    assert any(e == "token" for e, _ in events)
    deps.llm.generate_stream.assert_not_called()


def test_query_no_recall_stream() -> None:
    """qa 但无召回:返回兜底提示,不调用 LLM 生成。"""
    deps = MagicMock()
    deps.sessions.ensure_session.return_value = "s"
    app = _make_app(
        query_state={"intent": "qa", "rewritten_query": "q", "sources": []},
        deps=deps,
    )
    with TestClient(app) as client:
        r = client.post("/query", json={"query": "冷门问题"})
    data_joined = "".join(d for e, d in _parse_sse(r.text) if e == "token")
    assert "没有检索到" in data_joined
    deps.llm.generate_stream.assert_not_called()


def test_health_degraded_when_deps_down() -> None:
    """依赖不可用时 health 报 degraded。"""
    app = _make_app(query_state={})
    # 指向必定不通的地址(保留端口 1),使探测确定性失败,不受本机真实服务影响
    app.state.settings = Settings(
        infinity_url="http://127.0.0.1:1",
        qdrant_url="http://127.0.0.1:1",
        deepseek_api_key="k",
    )
    with TestClient(app) as client:
        r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "degraded"
    assert "qdrant" in body["checks"]
