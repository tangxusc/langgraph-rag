"""进程内嵌入器(bge-m3,dense + sparse)。

设计修订(原 D3):M0 验证确认 infinity 0.0.75 不暴露 bge-m3 稀疏向量,
故改为在 API 进程内用 FlagEmbedding.BGEM3FlagModel 一次前向同时产出
稠密(1024)与稀疏(lexical_weights)。infinity 仅保留 rerank。

注:BGEM3FlagModel.encode 为 CPU/GPU 阻塞计算;在异步端点中应经线程池调用
(见 API 层),避免阻塞事件循环。
"""

from __future__ import annotations

from app.models.schemas import EmbeddingResult, SparseVector


class Embedder:
    """bge-m3 嵌入器封装。

    Args:
        model_path: 本地模型目录(如 models/BAAI/bge-m3)。
        use_fp16: 是否半精度(GPU 上更快;CPU 建议 False)。
        model: 可选注入已构造模型(测试用)。
    """

    def __init__(
        self, model_path: str, use_fp16: bool = False, model=None
    ) -> None:
        if model is not None:
            self._model = model
        else:
            # 延迟导入:避免测试与非嵌入路径加载重依赖
            from FlagEmbedding import BGEM3FlagModel

            self._model = BGEM3FlagModel(model_path, use_fp16=use_fp16)

    def embed(self, texts: list[str]) -> list[EmbeddingResult]:
        """批量向量化,返回 dense + sparse。

        Args:
            texts: 待向量化文本。

        Returns:
            与 texts 等长的 EmbeddingResult 列表。
        """
        if not texts:
            return []
        out = self._model.encode(
            texts,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        dense_vecs = out["dense_vecs"]
        lexical = out["lexical_weights"]
        results = []
        for i in range(len(texts)):
            results.append(
                EmbeddingResult(
                    dense=[float(x) for x in dense_vecs[i]],
                    sparse=_to_sparse(lexical[i]),
                )
            )
        return results


def _to_sparse(weights) -> SparseVector:
    """把 bge-m3 lexical_weights({token_id: weight})转为 SparseVector。"""
    indices, values = [], []
    for token_id, w in weights.items():
        indices.append(int(token_id))
        values.append(float(w))
    return SparseVector(indices=indices, values=values)
