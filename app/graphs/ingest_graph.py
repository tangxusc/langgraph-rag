"""文档摄取状态图(设计 §5)。

流程:parse → chunk → embed(批量)→ upsert(先删旧,幂等)。
任一步抛错则整体失败,不写入脏数据(同步语义,D4)。
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.graphs.deps import Deps
from app.graphs.state import IngestState
from app.services.chunker import chunk_document
from app.services.parser import compute_doc_id, parse_to_markdown


def build_ingest_graph(deps: Deps):
    """构造摄取图。

    Args:
        deps: 服务依赖容器。

    Returns:
        已编译的 LangGraph 应用,invoke(IngestState) 执行摄取。
    """

    def parse_node(state: IngestState) -> IngestState:
        """解析文件为 Markdown 并计算 doc_id。"""
        content = state["content"]
        markdown = parse_to_markdown(content, state["filename"])
        return {"doc_id": compute_doc_id(content), "markdown": markdown}

    def chunk_node(state: IngestState) -> IngestState:
        """切分为带 section 的 chunk。"""
        chunks = chunk_document(
            state["markdown"], settings.chunk_size, settings.chunk_overlap
        )
        if not chunks:
            raise ValueError("切分结果为空,无可入库内容")
        return {"chunks": chunks}

    def embed_node(state: IngestState) -> IngestState:
        """分批向量化所有 chunk。"""
        texts = [c.text for c in state["chunks"]]
        embeddings = []
        batch = deps.embed_batch_size
        for i in range(0, len(texts), batch):
            embeddings.extend(deps.embedder.embed(texts[i : i + batch]))
        return {"embeddings": embeddings}

    def upsert_node(state: IngestState) -> IngestState:
        """先删旧 points 再写入(幂等),返回写入数。"""
        deps.vector_store.ensure_collection()
        deps.vector_store.delete_by_doc(state["doc_id"])
        written = deps.vector_store.upsert_chunks(
            doc_id=state["doc_id"],
            doc_name=state["filename"],
            chunks=state["chunks"],
            embeddings=state["embeddings"],
            created_at=state["created_at"],
        )
        return {"written": written}

    graph = StateGraph(IngestState)
    graph.add_node("parse", parse_node)
    graph.add_node("chunk", chunk_node)
    graph.add_node("embed", embed_node)
    graph.add_node("upsert", upsert_node)
    graph.add_edge(START, "parse")
    graph.add_edge("parse", "chunk")
    graph.add_edge("chunk", "embed")
    graph.add_edge("embed", "upsert")
    graph.add_edge("upsert", END)
    return graph.compile()
