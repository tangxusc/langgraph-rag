"""LangGraph 状态定义(设计 §5、§6)。

用 TypedDict 描述摄取图与问答图在节点间传递的状态。
"""

from __future__ import annotations

from typing import TypedDict

from app.models.schemas import Chunk, EmbeddingResult, Source


class IngestState(TypedDict, total=False):
    """摄取图状态。"""

    content: bytes          # 原始文件字节
    filename: str           # 原始文件名
    created_at: str         # ISO 时间戳(入口注入,便于测试)
    doc_id: str             # 内容哈希
    markdown: str           # 解析后的 Markdown
    chunks: list[Chunk]     # 切分结果
    embeddings: list[EmbeddingResult]  # 向量化结果
    written: int            # 写入 point 数


class QueryState(TypedDict, total=False):
    """问答图状态。"""

    query: str                      # 用户原始输入
    session_id: str                 # 会话 ID
    now: float                      # 当前时间戳(入口注入)
    history: list[tuple[str, str]]  # 会话历史
    intent: str                     # qa | chat
    rewritten_query: str            # 改写后查询
    sources: list[Source]           # 精排后的证据
