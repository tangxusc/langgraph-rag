"""文档解析(markitdown 封装)。

将上传的各类文档(pdf/docx/pptx/html/md/txt 等)解析为 Markdown 文本,
供后续 Markdown 结构感知切分使用。同时计算内容 sha256 作为 doc_id(D6)。
"""

from __future__ import annotations

import hashlib
import io

from markitdown import MarkItDown


def compute_doc_id(content: bytes) -> str:
    """由文件原始字节计算 doc_id(内容 sha256,D6 幂等去重基础)。"""
    return "sha256:" + hashlib.sha256(content).hexdigest()


def parse_to_markdown(content: bytes, filename: str) -> str:
    """将文件字节解析为 Markdown 文本。

    Args:
        content: 文件原始字节。
        filename: 原始文件名(用于类型推断)。

    Returns:
        解析出的 Markdown 文本。

    Raises:
        ValueError: 解析结果为空(不支持的格式或空文件)。
    """
    md = MarkItDown()
    # markitdown 通过流 + 文件名提示推断格式
    stream = io.BytesIO(content)
    result = md.convert_stream(stream, file_extension=_ext(filename))
    text = (result.text_content or "").strip()
    if not text:
        raise ValueError(f"解析结果为空,可能是不支持的格式或空文件: {filename}")
    return text


def _ext(filename: str) -> str:
    """提取文件扩展名(含点),无扩展名返回空串。"""
    dot = filename.rfind(".")
    return filename[dot:] if dot != -1 else ""
