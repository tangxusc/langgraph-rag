"""InfinityClient 单元测试(respx mock HTTP)。

设计修订后 InfinityClient 仅负责 rerank(嵌入改为进程内 FlagEmbedding)。
覆盖:rerank 降序、空输入。真实服务契约由 M0 脚本单独验证。
"""

from __future__ import annotations

import httpx
import respx

from app.services.infinity_client import InfinityClient

BASE = "http://infinity:7997"


def _client() -> InfinityClient:
    return InfinityClient(BASE, "bge-m3", "bge-reranker", timeout=5.0)


@respx.mock
def test_rerank_sorts_desc() -> None:
    """rerank 返回按分数降序。"""
    respx.post(f"{BASE}/rerank").mock(
        return_value=httpx.Response(
            200,
            json={"results": [
                {"index": 0, "relevance_score": 0.2},
                {"index": 1, "relevance_score": 0.95},
                {"index": 2, "relevance_score": 0.5},
            ]},
        )
    )
    pairs = _client().rerank("q", ["d0", "d1", "d2"])
    assert [i for i, _ in pairs] == [1, 2, 0]


def test_rerank_empty_returns_empty() -> None:
    """无候选直接返回空。"""
    assert _client().rerank("q", []) == []
