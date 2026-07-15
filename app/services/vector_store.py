"""Qdrant 向量库读写(设计 §6.1、§7)。

封装集合初始化、按 doc_id 幂等 upsert/删除、混合召回(dense+sparse, RRF)。
命名向量:dense(1024, Cosine) + sparse(bge-m3 lexical weights)。
"""

from __future__ import annotations

import uuid

from qdrant_client import QdrantClient, models

from app.models.schemas import Chunk, EmbeddingResult, Source

# point id 命名空间,配合 doc_id 生成稳定 uuid5,保证幂等
_NS = uuid.UUID("00000000-0000-0000-0000-000000000rag".replace("rag", "000"))
DENSE = "dense"
SPARSE = "sparse"


def point_id(doc_id: str, chunk_index: int) -> str:
    """由 doc_id + chunk_index 生成稳定 point id(幂等)。"""
    return str(uuid.uuid5(_NS, f"{doc_id}:{chunk_index}"))


class VectorStore:
    """Qdrant 封装。

    Args:
        client: QdrantClient 实例(便于测试注入)。
        collection: 集合名。
        dense_dim: 稠密向量维度。
    """

    def __init__(
        self, client: QdrantClient, collection: str, dense_dim: int = 1024
    ) -> None:
        self._client = client
        self._collection = collection
        self._dense_dim = dense_dim

    def ensure_collection(self) -> None:
        """确保集合存在(命名向量:dense + sparse),已存在则跳过。"""
        if self._client.collection_exists(self._collection):
            return
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config={
                DENSE: models.VectorParams(
                    size=self._dense_dim, distance=models.Distance.COSINE
                )
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams()},
        )
        # 为 doc_id 建索引,支撑按文档过滤/删除
        self._client.create_payload_index(
            collection_name=self._collection,
            field_name="doc_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )

    def delete_by_doc(self, doc_id: str) -> None:
        """删除指定文档的全部 points(重复上传前先清旧)。"""
        self._client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id", match=models.MatchValue(value=doc_id)
                        )
                    ]
                )
            ),
        )

    def upsert_chunks(
        self,
        doc_id: str,
        doc_name: str,
        chunks: list[Chunk],
        embeddings: list[EmbeddingResult],
        created_at: str,
    ) -> int:
        """写入文档的所有 chunk(dense+sparse+payload),返回写入数量。

        Args:
            doc_id: 文档唯一标识(内容 sha256)。
            doc_name: 原始文件名。
            chunks: 切分结果。
            embeddings: 与 chunks 一一对应的向量结果。
            created_at: ISO 时间戳(由调用方传入以便测试)。

        Raises:
            ValueError: chunks 与 embeddings 数量不一致。
        """
        if len(chunks) != len(embeddings):
            raise ValueError("chunks 与 embeddings 数量不一致")
        points = []
        for chunk, emb in zip(chunks, embeddings):
            points.append(
                models.PointStruct(
                    id=point_id(doc_id, chunk.chunk_index),
                    vector={
                        DENSE: emb.dense,
                        SPARSE: models.SparseVector(
                            indices=emb.sparse.indices, values=emb.sparse.values
                        ),
                    },
                    payload={
                        "doc_id": doc_id,
                        "doc_name": doc_name,
                        "chunk_index": chunk.chunk_index,
                        "section": chunk.section,
                        "text": chunk.text,
                        "char_start": chunk.char_start,
                        "char_end": chunk.char_end,
                        "created_at": created_at,
                    },
                )
            )
        self._client.upsert(collection_name=self._collection, points=points)
        return len(points)

    def hybrid_search(
        self,
        dense_vec: list[float],
        sparse_indices: list[int] | None = None,
        sparse_values: list[float] | None = None,
        top_k: int = 20,
    ) -> list[Source]:
        """混合召回:dense + sparse 双路 prefetch,RRF 融合(设计 §6.1、D3)。

        Args:
            dense_vec: 查询稠密向量。
            sparse_indices: 查询稀疏向量下标。
            sparse_values: 查询稀疏向量权重。
            top_k: 融合后返回条数。

        Returns:
            Source 列表,按融合得分降序。
        """
        prefetch = [
            models.Prefetch(query=dense_vec, using=DENSE, limit=top_k * 2),
        ]
        if sparse_indices and sparse_values:
            prefetch.append(
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_indices, values=sparse_values
                    ),
                    using=SPARSE,
                    limit=top_k * 2,
                )
            )
        resp = self._client.query_points(
            collection_name=self._collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
        return [self._to_source(p) for p in resp.points]

    def list_documents(self) -> list["DocumentInfo"]:
        """扫描集合,按 doc_id 聚合出文档列表与各自 chunk 数。"""
        from app.models.schemas import DocumentInfo

        agg: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self._collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                pl = p.payload or {}
                did = pl.get("doc_id", "")
                entry = agg.setdefault(
                    did, {"doc_name": pl.get("doc_name", ""), "chunks": 0}
                )
                entry["chunks"] += 1
            if offset is None:
                break
        return [
            DocumentInfo(doc_id=did, doc_name=v["doc_name"], chunks=v["chunks"])
            for did, v in agg.items()
        ]

    @staticmethod
    def _to_source(point: models.ScoredPoint) -> Source:
        """将 Qdrant 命中点转为 Source。"""
        p = point.payload or {}
        return Source(
            doc_id=p.get("doc_id", ""),
            doc_name=p.get("doc_name", ""),
            chunk_index=p.get("chunk_index", 0),
            section=p.get("section", ""),
            text=p.get("text", ""),
            score=point.score,
        )
