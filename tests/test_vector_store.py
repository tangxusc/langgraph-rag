"""VectorStore 单元测试(mock QdrantClient)。

覆盖纯逻辑:point_id 幂等、集合初始化调用、upsert payload 构造与数量校验、
混合召回 prefetch 构造、命中转 Source。真实 Qdrant 集成见 e2e 测试。
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from app.models.schemas import Chunk, EmbeddingResult, SparseVector
from app.services.vector_store import VectorStore, point_id


def test_point_id_is_deterministic() -> None:
    """相同 (doc_id, chunk_index) 始终得到相同 point id(幂等基础)。"""
    a = point_id("sha256:abc", 3)
    b = point_id("sha256:abc", 3)
    c = point_id("sha256:abc", 4)
    assert a == b
    assert a != c


def _emb(dim: int = 4) -> EmbeddingResult:
    """构造一个测试用向量结果。"""
    return EmbeddingResult(
        dense=[0.1] * dim, sparse=SparseVector(indices=[1, 5], values=[0.8, 0.2])
    )


def test_upsert_count_and_payload() -> None:
    """upsert 返回写入数量,并向 client 传入正确的 points。"""
    client = MagicMock()
    store = VectorStore(client, "docs", dense_dim=4)
    chunks = [
        Chunk(text="一", chunk_index=0, section="A", char_start=0, char_end=1),
        Chunk(text="二", chunk_index=1, section="A", char_start=1, char_end=2),
    ]
    n = store.upsert_chunks("sha256:x", "f.md", chunks, [_emb(), _emb()], "2026-07-14T00:00:00Z")
    assert n == 2
    client.upsert.assert_called_once()
    points = client.upsert.call_args.kwargs["points"]
    assert points[0].payload["doc_id"] == "sha256:x"
    assert points[0].payload["section"] == "A"


def test_upsert_length_mismatch_raises() -> None:
    """chunks 与 embeddings 数量不一致应抛错。"""
    store = VectorStore(MagicMock(), "docs")
    chunks = [Chunk(text="一", chunk_index=0)]
    with pytest.raises(ValueError, match="数量不一致"):
        store.upsert_chunks("d", "f", chunks, [], "t")


def test_ensure_collection_skips_when_exists() -> None:
    """集合已存在时不重复创建。"""
    client = MagicMock()
    client.collection_exists.return_value = True
    VectorStore(client, "docs").ensure_collection()
    client.create_collection.assert_not_called()


def test_ensure_collection_creates_when_absent() -> None:
    """集合不存在时创建并建 doc_id 索引。"""
    client = MagicMock()
    client.collection_exists.return_value = False
    VectorStore(client, "docs").ensure_collection()
    client.create_collection.assert_called_once()
    client.create_payload_index.assert_called_once()


def test_hybrid_search_builds_dual_prefetch() -> None:
    """提供稀疏向量时应构造 dense+sparse 双路 prefetch。"""
    client = MagicMock()
    client.query_points.return_value = MagicMock(points=[])
    store = VectorStore(client, "docs")
    store.hybrid_search([0.1, 0.2], sparse_indices=[1], sparse_values=[0.9], top_k=10)
    prefetch = client.query_points.call_args.kwargs["prefetch"]
    assert len(prefetch) == 2  # dense + sparse


def test_hybrid_search_dense_only_when_no_sparse() -> None:
    """无稀疏向量时仅 dense 单路。"""
    client = MagicMock()
    client.query_points.return_value = MagicMock(points=[])
    store = VectorStore(client, "docs")
    store.hybrid_search([0.1], top_k=5)
    assert len(client.query_points.call_args.kwargs["prefetch"]) == 1
