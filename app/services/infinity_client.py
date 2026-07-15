"""Infinity 推理服务客户端(设计修订后:仅 rerank)。

M0 契约验证确认 infinity 0.0.75 不暴露 bge-m3 稀疏向量,嵌入已改为进程内
FlagEmbedding(见 app/services/embedder.py)。本客户端只保留精排:
  - rerank(query, passages) -> list[(index, score)]  (按分数降序)
"""

from __future__ import annotations

import httpx


class InfinityClient:
    """Infinity rerank 客户端。

    Args:
        base_url: Infinity 服务地址。
        embed_model: 保留参数(健康检查/兼容用),rerank 不使用。
        rerank_model: rerank 模型 id。
        timeout: 请求超时(秒)。
    """

    def __init__(
        self,
        base_url: str,
        embed_model: str,
        rerank_model: str,
        timeout: float = 60.0,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._embed_model = embed_model
        self._rerank_model = rerank_model
        self._client = httpx.Client(timeout=timeout)

    def rerank(self, query: str, passages: list[str]) -> list[tuple[int, float]]:
        """精排,返回 (原始下标, 分数) 列表,按分数降序。

        Args:
            query: 查询文本。
            passages: 候选文档。

        Returns:
            [(index, score), ...],已按 score 降序。
        """
        if not passages:
            return []
        resp = self._client.post(
            f"{self._base}/rerank",
            json={
                "model": self._rerank_model,
                "query": query,
                "documents": passages,
            },
        )
        resp.raise_for_status()
        results = resp.json()["results"]
        pairs = [
            (int(r["index"]), float(r["relevance_score"])) for r in results
        ]
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs

    def close(self) -> None:
        """关闭底层 HTTP 连接。"""
        self._client.close()
