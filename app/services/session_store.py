"""进程内会话历史存储(设计 D7/D8)。

用进程内字典保存多轮对话历史,带 TTL 惰性过期与轮数上限。
已知限制:进程重启或多实例部署会丢失会话;后续可替换为 Redis 实现,
接口保持不变。

注意:本模块显式接收 now 时间戳参数以便测试,不在内部调用时间函数。
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field


@dataclass
class _Turn:
    """一轮对话:用户问题与助手回答。"""

    query: str
    answer: str
    ts: float  # 写入时间戳(秒)


@dataclass
class _Session:
    """单个会话的历史记录。"""

    turns: list[_Turn] = field(default_factory=list)
    last_active: float = 0.0


class SessionStore:
    """线程安全的进程内会话存储。

    Args:
        ttl_seconds: 会话空闲过期时间(秒)。
        max_turns: 每个会话保留的最近轮数上限。
    """

    def __init__(self, ttl_seconds: int, max_turns: int) -> None:
        self._ttl = ttl_seconds
        self._max_turns = max_turns
        self._data: dict[str, _Session] = {}
        self._lock = threading.Lock()

    def _is_expired(self, sess: _Session, now: float) -> bool:
        """判断会话是否已超过 TTL。"""
        return (now - sess.last_active) > self._ttl

    def get_history(self, session_id: str, now: float) -> list[tuple[str, str]]:
        """读取会话最近历史(已过期则视为空)。

        Args:
            session_id: 会话标识。
            now: 当前时间戳(秒),由调用方传入以便测试。

        Returns:
            [(query, answer), ...] 按时间升序;无历史或已过期返回空列表。
        """
        with self._lock:
            sess = self._data.get(session_id)
            if sess is None or self._is_expired(sess, now):
                # 惰性清理:过期会话直接移除
                self._data.pop(session_id, None)
                return []
            return [(t.query, t.answer) for t in sess.turns]

    def ensure_session(self, session_id: str | None) -> str:
        """确保存在会话 ID,缺省则生成新的。

        Args:
            session_id: 客户端传入的会话 ID,可为 None。

        Returns:
            有效的会话 ID(原样返回或新生成)。
        """
        return session_id or uuid.uuid4().hex

    def append(self, session_id: str, query: str, answer: str, now: float) -> None:
        """追加一轮对话,并按 max_turns 截断最旧记录。

        Args:
            session_id: 会话标识。
            query: 用户本轮问题。
            answer: 助手本轮回答。
            now: 当前时间戳(秒)。
        """
        with self._lock:
            sess = self._data.get(session_id)
            # 已过期或不存在则重建,避免过期历史被复用
            if sess is None or self._is_expired(sess, now):
                sess = _Session()
                self._data[session_id] = sess
            sess.turns.append(_Turn(query=query, answer=answer, ts=now))
            # 仅保留最近 max_turns 轮
            if len(sess.turns) > self._max_turns:
                sess.turns = sess.turns[-self._max_turns :]
            sess.last_active = now

    def purge_expired(self, now: float) -> int:
        """主动清理所有过期会话,返回清理数量。"""
        with self._lock:
            expired = [
                sid for sid, s in self._data.items() if self._is_expired(s, now)
            ]
            for sid in expired:
                del self._data[sid]
            return len(expired)
