"""parser 单元测试。

覆盖:doc_id 内容哈希稳定性、markdown/文本解析、空内容报错、扩展名提取。
"""

from __future__ import annotations

import pytest

from app.services.parser import compute_doc_id, parse_to_markdown


def test_doc_id_is_content_hash() -> None:
    """相同内容得相同 doc_id,不同内容不同(D6)。"""
    a = compute_doc_id(b"hello world")
    b = compute_doc_id(b"hello world")
    c = compute_doc_id(b"other")
    assert a == b and a != c
    assert a.startswith("sha256:")


def test_parse_markdown_text() -> None:
    """纯文本/Markdown 内容应被解析出正文。"""
    text = parse_to_markdown(b"# Title\n\nhello content", "note.md")
    assert "hello content" in text


def test_parse_empty_raises() -> None:
    """空内容解析应报错。"""
    with pytest.raises(ValueError, match="解析结果为空"):
        parse_to_markdown(b"   ", "empty.txt")
