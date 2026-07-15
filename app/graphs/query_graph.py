"""问答检索状态图(设计 §6)。

流程:load_history → rewrite → [chat 短路 | qa: embed → retrieve → rerank] → sources。
生成(generate)与会话写回(save_history)在 API 层做,因需 SSE 流式输出。
本图负责产出 intent 与精排后的 sources。
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.graphs.deps import Deps
from app.graphs.state import QueryState


def build_query_graph(deps: Deps):
    """构造问答图(截至 rerank,产出 sources)。

    Args:
        deps: 服务依赖容器。

    Returns:
        已编译的 LangGraph 应用,invoke(QueryState) 返回含 sources 的状态。
    """

    def load_history_node(state: QueryState) -> QueryState:
        """按 session_id 读取会话历史。"""
        history = deps.sessions.get_history(state["session_id"], state["now"])
        return {"history": history}

    def rewrite_node(state: QueryState) -> QueryState:
        """意图识别 + 解指代改写。"""
        out = deps.llm.rewrite(state["query"], state.get("history", []))
        return {"intent": out["intent"], "rewritten_query": out["rewritten_query"]}

    def retrieve_node(state: QueryState) -> QueryState:
        """向量化查询 → 混合召回 → rerank。"""
        emb = deps.embedder.embed([state["rewritten_query"]])[0]
        top_k = state.get("top_k") or settings.retrieve_top_k
        candidates = deps.vector_store.hybrid_search(
            dense_vec=emb.dense,
            sparse_indices=emb.sparse.indices,
            sparse_values=emb.sparse.values,
            top_k=top_k,
        )
        if not candidates:
            return {"sources": []}
        # rerank 精排,取 top_n
        pairs = deps.infinity.rerank(
            state["rewritten_query"], [c.text for c in candidates]
        )
        top_n = state.get("top_n") or settings.rerank_top_n
        sources = []
        for idx, score in pairs[:top_n]:
            src = candidates[idx]
            src.score = score  # 用 rerank 分数覆盖召回分数
            sources.append(src)
        return {"sources": sources}

    def route_after_rewrite(state: QueryState) -> str:
        """闲聊短路跳过检索,问答走检索。"""
        return "chat" if state.get("intent") == "chat" else "retrieve"

    def chat_node(state: QueryState) -> QueryState:
        """闲聊分支:无检索,sources 置空。"""
        return {"sources": []}

    graph = StateGraph(QueryState)
    graph.add_node("load_history", load_history_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("chat", chat_node)
    graph.add_edge(START, "load_history")
    graph.add_edge("load_history", "rewrite")
    graph.add_conditional_edges(
        "rewrite", route_after_rewrite, {"chat": "chat", "retrieve": "retrieve"}
    )
    graph.add_edge("retrieve", END)
    graph.add_edge("chat", END)
    return graph.compile()
