"""DeepSeek LLM 客户端(设计 D2:OpenAI 兼容协议)。

封装两类调用:
  1. rewrite:结合会话历史做意图识别 + 解指代改写(返回结构化 JSON)。
  2. generate_stream:基于检索证据流式生成答案(逐 token)。
"""

from __future__ import annotations

import json
from collections.abc import Iterator

from openai import OpenAI

from app.models.schemas import Source

# rewrite 提示词:要求模型输出严格 JSON,便于解析
_REWRITE_SYSTEM = (
    "你是检索助手的查询理解模块。结合对话历史,判断用户当前输入的意图,"
    "并把其中的指代(如'它''那个')改写为明确实体。"
    '只输出 JSON:{"intent":"qa"或"chat","rewritten_query":"改写后的完整查询"}。'
    "闲聊/问候类 intent 为 chat,其余为 qa。"
)


def _build_history_text(history: list[tuple[str, str]]) -> str:
    """把会话历史拼成提示文本。"""
    if not history:
        return "(无历史)"
    lines = [f"用户:{q}\n助手:{a}" for q, a in history]
    return "\n".join(lines)


def _build_context(sources: list[Source]) -> str:
    """把检索证据编号拼成上下文,供答案引用 [1][2]。"""
    blocks = []
    for i, s in enumerate(sources, 1):
        tag = f"[{i}] 来源:{s.doc_name}"
        if s.section:
            tag += f" / {s.section}"
        blocks.append(f"{tag}\n{s.text}")
    return "\n\n".join(blocks)


class LLMClient:
    """DeepSeek 客户端封装。

    Args:
        client: OpenAI 兼容客户端(便于测试注入 mock)。
        model: 模型名。
    """

    def __init__(self, client: OpenAI, model: str) -> None:
        self._client = client
        self._model = model

    def rewrite(self, query: str, history: list[tuple[str, str]]) -> dict[str, str]:
        """意图识别 + 解指代改写。

        Args:
            query: 用户当前输入。
            history: 会话历史 [(q, a), ...]。

        Returns:
            {"intent": "qa"|"chat", "rewritten_query": str}。
            解析失败时降级为 qa + 原始 query,保证主流程不中断。
        """
        user_msg = (
            f"对话历史:\n{_build_history_text(history)}\n\n当前输入:{query}"
        )
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _REWRITE_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content or "{}"
        try:
            data = json.loads(content)
            intent = data.get("intent", "qa")
            rewritten = data.get("rewritten_query") or query
            # 意图取值兜底,防止模型返回异常值
            if intent not in ("qa", "chat"):
                intent = "qa"
            return {"intent": intent, "rewritten_query": rewritten}
        except (json.JSONDecodeError, TypeError):
            # 解析失败降级:按问答处理,用原始 query
            return {"intent": "qa", "rewritten_query": query}

    def generate_stream(
        self, query: str, sources: list[Source]
    ) -> Iterator[str]:
        """基于检索证据流式生成答案,逐段产出文本增量。

        Args:
            query: (改写后的)用户查询。
            sources: 精排后的证据。

        Yields:
            答案文本增量(token 或片段)。
        """
        system = (
            "你是严谨的知识库问答助手。只依据提供的证据回答,"
            "在引用处标注来源编号如 [1][2];证据不足时明确说明无法回答,不要编造。"
        )
        user_msg = f"证据:\n{_build_context(sources)}\n\n问题:{query}"
        stream = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.3,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
