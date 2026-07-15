"""Embedder 单元测试(mock BGEM3FlagModel,不加载真实权重)。

覆盖:dense/sparse 解析与类型转换、空输入、稀疏字典转 SparseVector。
真实模型加载在 e2e 测试验证。
"""

from __future__ import annotations

from collections import defaultdict
from unittest.mock import MagicMock

from app.services.embedder import Embedder, _to_sparse


def test_to_sparse_converts_token_map() -> None:
    """lexical_weights {token_id: weight} 应转为 SparseVector,类型为 int/float。"""
    w = defaultdict(float, {"7": 0.9, "128": 0.15})
    sv = _to_sparse(w)
    assert dict(zip(sv.indices, sv.values)) == {7: 0.9, 128: 0.15}
    assert all(isinstance(i, int) for i in sv.indices)
    assert all(isinstance(v, float) for v in sv.values)


def test_embed_empty_returns_empty() -> None:
    """空输入直接返回空,不调用模型。"""
    model = MagicMock()
    emb = Embedder("unused", model=model)
    assert emb.embed([]) == []
    model.encode.assert_not_called()


def test_embed_parses_dense_and_sparse() -> None:
    """embed 应解析 dense_vecs 与 lexical_weights。"""
    model = MagicMock()
    model.encode.return_value = {
        "dense_vecs": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        "lexical_weights": [
            defaultdict(float, {"1": 0.8}),
            defaultdict(float, {"2": 0.7, "3": 0.1}),
        ],
    }
    emb = Embedder("unused", model=model)
    out = emb.embed(["a", "b"])
    assert len(out) == 2
    assert out[0].dense == [0.1, 0.2, 0.3]
    assert out[0].sparse.indices == [1]
    assert dict(zip(out[1].sparse.indices, out[1].sparse.values)) == {2: 0.7, 3: 0.1}
    # 确认请求了 dense+sparse、不要 colbert
    _, kwargs = model.encode.call_args
    assert kwargs["return_dense"] and kwargs["return_sparse"]
    assert kwargs["return_colbert_vecs"] is False
