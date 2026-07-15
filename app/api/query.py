"""问答端点(设计 §8,D9:SSE 流式)。

事件序列:meta(session_id+intent) → sources → token* → done。
生成与会话写回在此层完成(因需流式);检索交给 query 图。
"""

from __future__ import annotations

import json
import time

from fastapi import APIRouter, Request
from sse_starlette.sse import EventSourceResponse

from app.models.schemas import QueryRequest

router = APIRouter()

_CHAT_HINT = "你好,我是知识库问答助手,请问有什么可以帮你?"
_NO_RECALL = "抱歉,知识库中没有检索到与该问题相关的内容,无法回答。"


@router.post("/query")
async def query(request: Request, body: QueryRequest) -> EventSourceResponse:
    """处理问答,返回 SSE 事件流。"""
    app = request.app
    deps = app.state.deps
    sessions = deps.sessions
    now = time.time()
    session_id = sessions.ensure_session(body.session_id)

    # 检索图:产出 intent 与 sources
    state = app.state.query_graph.invoke(
        {
            "query": body.query,
            "session_id": session_id,
            "now": now,
            "top_k": body.top_k,
            "top_n": body.top_n,
        }
    )
    intent = state.get("intent", "qa")
    sources = state.get("sources", [])

    def _event_stream():
        """生成 SSE 事件。"""
        # 1. meta
        yield {
            "event": "meta",
            "data": json.dumps(
                {"session_id": session_id, "intent": intent},
                ensure_ascii=False,
            ),
        }
        # 2. sources
        yield {
            "event": "sources",
            "data": json.dumps(
                [s.model_dump() for s in sources], ensure_ascii=False
            ),
        }
        # 3. 答案(逐 token)
        answer_parts: list[str] = []
        if intent == "chat":
            # 闲聊:固定问候,不走 LLM 检索问答
            answer_parts.append(_CHAT_HINT)
            yield {"event": "token", "data": json.dumps({"delta": _CHAT_HINT}, ensure_ascii=False)}
        elif not sources:
            # 无召回兜底
            answer_parts.append(_NO_RECALL)
            yield {"event": "token", "data": json.dumps({"delta": _NO_RECALL}, ensure_ascii=False)}
        else:
            for delta in deps.llm.generate_stream(
                state.get("rewritten_query", body.query), sources
            ):
                answer_parts.append(delta)
                yield {"event": "token", "data": json.dumps({"delta": delta}, ensure_ascii=False)}
        # 4. 写回会话历史 + done
        sessions.append(session_id, body.query, "".join(answer_parts), now)
        yield {"event": "done", "data": "{}"}

    return EventSourceResponse(
        _event_stream(), headers={"X-Session-Id": session_id}
    )
