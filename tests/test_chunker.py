"""切分器单元测试 + 模糊测试(D5)。

覆盖:标题层级切分与 section 路径、超长兜底切分、空输入、
以及 hypothesis 属性测试(任意输入不崩溃、约束成立)。
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from app.services.chunker import chunk_document


def test_empty_and_blank_input() -> None:
    """空串与纯空白返回空列表。"""
    assert chunk_document("", 512, 50) == []
    assert chunk_document("   \n  \t ", 512, 50) == []


def test_section_path_captured() -> None:
    """标题层级应体现在 section 路径。"""
    md = "# 安装\n准备工作\n## 依赖\n需要 python\n### 版本\n3.12"
    chunks = chunk_document(md, 512, 50)
    sections = {c.section for c in chunks}
    # 至少能识别出多级标题路径
    assert any("安装" in s for s in sections)
    assert any("依赖" in s for s in sections)


def test_chunk_index_is_continuous() -> None:
    """chunk_index 从 0 连续递增。"""
    md = "# A\n" + "内容一\n" + "## B\n" + "内容二\n"
    chunks = chunk_document(md, 512, 50)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_oversized_section_is_split() -> None:
    """超过 chunk_size 的 section 应被二次切分为多块。"""
    long_body = "这是一段很长的正文。" * 200  # 远超阈值
    md = f"# 大章节\n{long_body}"
    chunks = chunk_document(md, 100, 10)
    assert len(chunks) > 1  # 必然被拆分
    # 兜底切分后每块不应远超阈值(允许分隔符导致的少量超出)
    assert all(len(c.text) <= 100 + 50 for c in chunks)


def test_all_chunks_belong_to_same_oversized_section() -> None:
    """超长 section 拆分后各块保留同一 section 路径。"""
    md = "# 唯一章节\n" + ("内容 " * 300)
    chunks = chunk_document(md, 80, 10)
    assert len({c.section for c in chunks}) == 1


@settings(max_examples=100, deadline=None)
@given(
    text=st.text(min_size=0, max_size=2000),
    size=st.integers(min_value=20, max_value=500),
)
def test_fuzz_never_crashes_and_respects_bounds(text: str, size: int) -> None:
    """模糊测试:任意文本 + 任意阈值都不崩溃,输出结构合法。"""
    chunks = chunk_document(text, size, min(10, size // 2))
    # chunk_index 必须连续
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    # 非空文本切出的每个 chunk 文本非空白
    for c in chunks:
        assert c.text.strip() != ""
        assert c.char_end >= c.char_start
