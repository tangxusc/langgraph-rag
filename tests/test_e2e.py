"""端到端测试(需真实 qdrant + infinity 运行)。

默认跳过;设置环境变量 RUN_E2E=1 且服务就绪时运行。
覆盖:真实向量化(dense+sparse)→ 混合召回 → rerank 全链路。
DeepSeek 生成需密钥,单独判断跳过。
"""

from __future__ import annotations

import os

import httpx
import pytest

from app.config import Settings
from app.services.embedder import Embedder
from app.services.infinity_client import InfinityClient
from app.services.vector_store import VectorStore
from qdrant_client import QdrantClient

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_E2E") != "1", reason="需 RUN_E2E=1 且真实服务就绪"
)


@pytest.fixture(scope="module")
def embedder(settings) -> Embedder:
    """进程内 bge-m3 嵌入器(全模块共享一次加载)。"""
    return Embedder(settings.embed_model_path, use_fp16=settings.embed_use_fp16)


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings()


def _service_up(url: str, path: str = "/") -> bool:
    try:
        httpx.get(f"{url}{path}", timeout=3.0)
        return True
    except Exception:  # noqa: BLE001
        return False


def test_embedder_returns_dense_and_sparse(embedder: Embedder) -> None:
    """进程内 bge-m3 应返回稠密(1024)与非空稀疏向量。"""
    out = embedder.embed(["向量数据库检索", "今天天气"])
    assert len(out) == 2
    assert len(out[0].dense) == 1024
    assert len(out[0].sparse.indices) > 0  # 稀疏权重非空


def test_full_ingest_and_hybrid_search(settings: Settings, embedder: Embedder) -> None:
    """真实全链路:向量化 → 写入 → 混合召回命中相关文档。"""
    if not (_service_up(settings.infinity_url, "/health") and _service_up(settings.qdrant_url)):
        pytest.skip("infinity/qdrant 未就绪")
    from app.services.chunker import chunk_document

    infinity = InfinityClient(
        settings.infinity_url, settings.embed_model, settings.rerank_model
    )
    store = VectorStore(
        QdrantClient(url=settings.qdrant_url), "e2e_test_collection"
    )
    store.ensure_collection()
    doc_id = "sha256:e2e-doc"
    store.delete_by_doc(doc_id)

    md = "# 安装指南\nQdrant 可用 docker 启动。\n## 客户端\n用 pip install qdrant-client 安装。"
    chunks = chunk_document(md, settings.chunk_size, settings.chunk_overlap)
    embs = embedder.embed([c.text for c in chunks])
    n = store.upsert_chunks(doc_id, "guide.md", chunks, embs, "2026-07-14T00:00:00Z")
    assert n == len(chunks)

    q = embedder.embed(["怎么安装 qdrant 客户端"])[0]
    hits = store.hybrid_search(
        dense_vec=q.dense,
        sparse_indices=q.sparse.indices,
        sparse_values=q.sparse.values,
        top_k=5,
    )
    assert len(hits) > 0
    # rerank 精排
    pairs = infinity.rerank("怎么安装 qdrant 客户端", [h.text for h in hits])
    assert pairs[0][1] >= pairs[-1][1]  # 降序
    store.delete_by_doc(doc_id)
