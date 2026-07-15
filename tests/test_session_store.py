"""SessionStore 单元测试(D7/D8)。

覆盖:基本读写、TTL 过期、轮数上限截断、缺省 ID 生成、主动清理。
时间戳通过参数注入,确保测试确定性(不依赖真实时钟)。
"""

from __future__ import annotations

from app.services.session_store import SessionStore


def test_append_and_get_history() -> None:
    """写入后应能按序读回历史。"""
    store = SessionStore(ttl_seconds=100, max_turns=5)
    store.append("s1", "问题1", "回答1", now=0.0)
    store.append("s1", "问题2", "回答2", now=1.0)
    assert store.get_history("s1", now=2.0) == [
        ("问题1", "回答1"),
        ("问题2", "回答2"),
    ]


def test_history_empty_for_unknown_session() -> None:
    """未知会话返回空历史。"""
    store = SessionStore(ttl_seconds=100, max_turns=5)
    assert store.get_history("nope", now=0.0) == []


def test_ttl_expiry() -> None:
    """超过 TTL 的会话应被视为空并清理。"""
    store = SessionStore(ttl_seconds=10, max_turns=5)
    store.append("s1", "q", "a", now=0.0)
    # 11 秒后已超过 10 秒 TTL
    assert store.get_history("s1", now=11.0) == []


def test_ttl_boundary_not_expired() -> None:
    """恰好等于 TTL(边界)不算过期。"""
    store = SessionStore(ttl_seconds=10, max_turns=5)
    store.append("s1", "q", "a", now=0.0)
    assert store.get_history("s1", now=10.0) == [("q", "a")]


def test_max_turns_truncation() -> None:
    """超出 max_turns 时保留最近轮数。"""
    store = SessionStore(ttl_seconds=100, max_turns=2)
    for i in range(4):
        store.append("s1", f"q{i}", f"a{i}", now=float(i))
    hist = store.get_history("s1", now=10.0)
    assert hist == [("q2", "a2"), ("q3", "a3")]


def test_ensure_session_generates_id() -> None:
    """缺省会话 ID 时自动生成非空 ID。"""
    store = SessionStore(ttl_seconds=100, max_turns=5)
    sid = store.ensure_session(None)
    assert isinstance(sid, str) and len(sid) > 0
    # 传入已有 ID 时原样返回
    assert store.ensure_session("keep") == "keep"


def test_append_after_expiry_starts_fresh() -> None:
    """过期后再写入应重建会话,不含旧历史。"""
    store = SessionStore(ttl_seconds=10, max_turns=5)
    store.append("s1", "old", "old_a", now=0.0)
    store.append("s1", "new", "new_a", now=100.0)  # 已过期,重建
    assert store.get_history("s1", now=101.0) == [("new", "new_a")]


def test_purge_expired() -> None:
    """主动清理应移除过期会话并返回数量。"""
    store = SessionStore(ttl_seconds=10, max_turns=5)
    store.append("s1", "q", "a", now=0.0)
    store.append("s2", "q", "a", now=100.0)
    purged = store.purge_expired(now=105.0)
    assert purged == 1  # 仅 s1 过期
    assert store.get_history("s2", now=105.0) == [("q", "a")]
