"""摄取图与问答图单元测试(mock Deps)。

覆盖:摄取全链路状态流转、切分空结果报错;
问答 qa 分支检索+rerank、chat 分支短路、无召回兜底。
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.graphs.deps import Deps
from app.graphs.ingest_graph import build_ingest_graph
from app.graphs.query_graph import build_query_graph
from app.models.schemas import EmbeddingResult, Source, SparseVector


def _emb(dim: int = 4) -> EmbeddingResult:
    return EmbeddingResult(dense=[0.1] * dim, sparse=SparseVector(indices=[1], values=[0.5]))


def _deps(**over) -> Deps:
    """构造全 mock 依赖容器。"""
    d = Deps(
        embedder=MagicMock(),
        infinity=MagicMock(),
        llm=MagicMock(),
        vector_store=MagicMock(),
        sessions=MagicMock(),
    )
    for k, v in over.items():
        setattr(d, k, v)
    return d


def test_ingest_graph_happy_path() -> None:
    """摄取图应完成 parse→chunk→embed→upsert 并返回写入数。"""
    deps = _deps()
    deps.embedder.embed.return_value = [_emb(), _emb()]
    deps.vector_store.upsert_chunks.return_value = 2
    app = build_ingest_graph(deps)
    out = app.invoke({
        "content": b"# A\n" + ("x " * 5).encode() + b"\n## B\nyy",
        "filename": "doc.md",
        "created_at": "2026-07-14T00:00:00Z",
    })
    assert out["written"] == 2
    assert out["doc_id"].startswith("sha256:")
    deps.vector_store.delete_by_doc.assert_called_once()  # 先删旧(幂等)


def test_ingest_graph_empty_content_raises() -> None:
    """空/纯空白内容应报错(parse 节点先拦截,不写脏数据)。"""
    deps = _deps()
    app = build_ingest_graph(deps)
    with pytest.raises(ValueError, match="解析结果为空"):
        app.invoke({"content": b"   ", "filename": "e.md", "created_at": "t"})
    deps.vector_store.upsert_chunks.assert_not_called()


def test_query_graph_qa_branch() -> None:
    """qa 意图应检索 + rerank,产出精排 sources。"""
    deps = _deps()
    deps.llm.rewrite.return_value = {"intent": "qa", "rewritten_query": "改写后"}
    deps.embedder.embed.return_value = [_emb()]
    cand = [
        Source(doc_id="d", doc_name="f", chunk_index=0, text="c0", score=0.1),
        Source(doc_id="d", doc_name="f", chunk_index=1, text="c1", score=0.1),
    ]
    deps.vector_store.hybrid_search.return_value = cand
    deps.infinity.rerank.return_value = [(1, 0.9), (0, 0.3)]
    deps.sessions.get_history.return_value = []
    app = build_query_graph(deps)
    out = app.invoke({"query": "q", "session_id": "s", "now": 0.0})
    assert out["intent"] == "qa"
    # rerank 后第一条应是原 index=1、分数 0.9
    assert out["sources"][0].chunk_index == 1
    assert out["sources"][0].score == 0.9


def test_query_graph_chat_branch_skips_retrieval() -> None:
    """chat 意图应短路,不调用检索。"""
    deps = _deps()
    deps.llm.rewrite.return_value = {"intent": "chat", "rewritten_query": "你好"}
    deps.sessions.get_history.return_value = []
    app = build_query_graph(deps)
    out = app.invoke({"query": "你好", "session_id": "s", "now": 0.0})
    assert out["intent"] == "chat"
    assert out["sources"] == []
    deps.vector_store.hybrid_search.assert_not_called()


def test_query_graph_no_recall_fallback() -> None:
    """检索无命中时 sources 为空(兜底分支)。"""
    deps = _deps()
    deps.llm.rewrite.return_value = {"intent": "qa", "rewritten_query": "q"}
    deps.embedder.embed.return_value = [_emb()]
    deps.vector_store.hybrid_search.return_value = []
    deps.sessions.get_history.return_value = []
    app = build_query_graph(deps)
    out = app.invoke({"query": "q", "session_id": "s", "now": 0.0})
    assert out["sources"] == []
    deps.infinity.rerank.assert_not_called()  # 无候选不 rerank
