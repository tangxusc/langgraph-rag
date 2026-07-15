"""文档切分(设计 D5:Markdown 结构感知 + 超长兜底)。

策略:
  1. 按 Markdown 标题层级(#/##/###)切分,每个 chunk 携带标题路径(section)。
  2. 若某 section 文本超过 chunk_size,再用递归字符切分二次拆分,防止超限。

对上层暴露 chunk_document(markdown_text) -> list[Chunk]。
"""

from __future__ import annotations

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from app.models.schemas import Chunk

# 按一到三级标题切分,元数据键即标题层级名
_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def _section_path(metadata: dict[str, str]) -> str:
    """由标题元数据拼出层级路径,如 "1 安装 > 1.2 依赖"。"""
    parts = [metadata[k] for k in ("h1", "h2", "h3") if metadata.get(k)]
    return " > ".join(parts)


def chunk_document(
    markdown_text: str, chunk_size: int, chunk_overlap: int
) -> list[Chunk]:
    """将 Markdown 文本切分为带 section 元数据的 chunk 列表。

    Args:
        markdown_text: markitdown 解析得到的 Markdown 文本。
        chunk_size: 超长 section 的兜底切分阈值(字符数)。
        chunk_overlap: 兜底切分的重叠字符数。

    Returns:
        Chunk 列表;chunk_index 全局连续,section 为标题路径。
        空文本或纯空白返回空列表。
    """
    if not markdown_text or not markdown_text.strip():
        return []

    # 第一步:按标题层级切分。strip_headers=False 保留标题行于正文,
    # 便于纯文本无标题时仍能落入一个 section。
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=_HEADERS, strip_headers=False
    )
    sections = header_splitter.split_text(markdown_text)

    # 第二步:对超长 section 递归兜底切分
    recursive = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    chunks: list[Chunk] = []
    cursor = 0  # 在原文中定位 char_start/char_end
    for sec in sections:
        section_path = _section_path(sec.metadata)
        # 超长则二次切分,否则整段作为一个 chunk
        pieces = (
            recursive.split_text(sec.page_content)
            if len(sec.page_content) > chunk_size
            else [sec.page_content]
        )
        for piece in pieces:
            if not piece.strip():
                continue
            start = markdown_text.find(piece, cursor)
            if start == -1:  # 兜底:定位失败则从当前游标记
                start = cursor
            end = start + len(piece)
            cursor = end
            chunks.append(
                Chunk(
                    text=piece,
                    chunk_index=len(chunks),
                    section=section_path,
                    char_start=start,
                    char_end=end,
                )
            )
    return chunks
