"""API 层真实端到端测试(完整链路,全程不 mock)。

覆盖 test_e2e.py 未触及的部分:真实 FastAPI 应用经
  /documents 上传(解析 → 切分 → 进程内 bge-m3 嵌入 → 写 Qdrant)
  /query 问答(DeepSeek 改写 → 嵌入 → Qdrant 混合召回 → infinity rerank → DeepSeek 流式生成)
前置:RUN_E2E=1 且 qdrant/infinity 就绪、DEEPSEEK_API_KEY 有效。
使用独立测试集合并在结束后清理,避免污染生产集合。
"""

from __future__ import annotations

import json
import os

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai import OpenAI
from qdrant_client import QdrantClient

from app.api import documents, health, query
from app.config import Settings
from app.graphs.deps import Deps
from app.graphs.ingest_graph import build_ingest_graph
from app.graphs.query_graph import build_query_graph
from app.services.embedder import Embedder
from app.services.infinity_client import InfinityClient
from app.services.llm_client import LLMClient
from app.services.session_store import SessionStore
from app.services.vector_store import VectorStore

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_E2E") != "1", reason="需 RUN_E2E=1 且真实服务就绪"
)

# 独立测试集合名,避免污染生产 documents 集合
_E2E_COLLECTION = "e2e_api_test_collection"


def _service_up(url: str, path: str = "/") -> bool:
    """探测服务是否可达。"""
    try:
        httpx.get(f"{url}{path}", timeout=3.0)
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.fixture(scope="module")
def settings() -> Settings:
    """真实配置(从 .env 读取密钥与服务地址)。"""
    return Settings()


@pytest.fixture(scope="module")
def api_client(settings: Settings):
    """组装真实依赖的完整 FastAPI 应用,返回 TestClient。

    进程内仅加载一次 bge-m3;向量库指向独立测试集合,
    module 结束后删除集合以清理数据。跳过条件不满足时不进入本 fixture。
    """
    if not (
        _service_up(settings.infinity_url, "/health")
        and _service_up(settings.qdrant_url)
    ):
        pytest.skip("infinity/qdrant 未就绪")
    if not settings.deepseek_api_key:
        pytest.skip("DEEPSEEK_API_KEY 未配置")

    qdrant = QdrantClient(url=settings.qdrant_url)
    # 真实服务客户端,唯一差异是集合名换成隔离的测试集合
    deps = Deps(
        embedder=Embedder(
            model_path=settings.embed_model_path, use_fp16=settings.embed_use_fp16
        ),
        infinity=InfinityClient(
            base_url=settings.infinity_url,
            embed_model=settings.embed_model,
            rerank_model=settings.rerank_model,
        ),
        llm=LLMClient(
            client=OpenAI(
                api_key=settings.deepseek_api_key,
                base_url=settings.deepseek_base_url,
            ),
            model=settings.llm_model,
        ),
        vector_store=VectorStore(client=qdrant, collection=_E2E_COLLECTION),
        sessions=SessionStore(
            ttl_seconds=settings.session_ttl_seconds,
            max_turns=settings.session_max_turns,
        ),
    )
    deps.vector_store.ensure_collection()

    app = FastAPI()
    app.state.settings = settings
    app.state.deps = deps
    app.state.ingest_graph = build_ingest_graph(deps)
    app.state.query_graph = build_query_graph(deps)
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(query.router)

    try:
        yield TestClient(app)
    finally:
        # 清理:删除整个测试集合,不影响生产集合
        if qdrant.collection_exists(_E2E_COLLECTION):
            qdrant.delete_collection(_E2E_COLLECTION)


def _parse_sse(text: str) -> list[tuple[str, str]]:
    """把 SSE 原始文本解析为 [(event, data), ...]。"""
    events: list[tuple[str, str]] = []
    cur_event: str | None = None
    for line in text.splitlines():
        if line.startswith("event:"):
            cur_event = line[len("event:") :].strip()
        elif line.startswith("data:") and cur_event is not None:
            events.append((cur_event, line[len("data:") :].strip()))
    return events


# 上传文档内容:含唯一可验证事实,确保答案来自检索证据而非模型先验
_DOC = (
    "# 部署手册\n"
    "## 端口\n"
    "本系统的向量检索服务固定监听 7997 端口,不可修改。\n"
    "## 存储\n"
    "向量数据统一存放在 Qdrant,集合名为 documents。\n"
)


def test_api_full_qa_flow(api_client: TestClient) -> None:
    """真实完整链路:上传 → 混合召回+rerank → DeepSeek 生成引用答案。"""
    # 1. 上传文档,走真实摄取图(嵌入 + 写 Qdrant)
    r = api_client.post(
        "/documents",
        files={"file": ("deploy.md", _DOC.encode("utf-8"), "text/markdown")},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    doc_id = body["doc_id"]
    assert body["chunks"] >= 1

    # 2. 列表应能查到刚入库的文档
    docs = api_client.get("/documents").json()
    assert any(d["doc_id"] == doc_id for d in docs)

    # 3. 问答:问题答案只可能来自上传文档中的"7997"
    resp = api_client.post("/query", json={"query": "向量检索服务监听哪个端口?"})
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    kinds = [e for e, _ in events]
    # SSE 序列:meta 开头,含 sources,至少一个 token,done 收尾
    assert kinds[0] == "meta"
    assert "sources" in kinds
    assert kinds.count("token") >= 1
    assert kinds[-1] == "done"

    # meta 意图应判为 qa
    meta = json.loads(next(d for e, d in events if e == "meta"))
    assert meta["intent"] == "qa"

    # sources 非空且来自上传文档
    sources = json.loads(next(d for e, d in events if e == "sources"))
    assert len(sources) >= 1
    assert any(s["doc_id"] == doc_id for s in sources)

    # 拼接答案 token,应包含检索到的关键事实 7997
    answer = "".join(
        json.loads(d)["delta"] for e, d in events if e == "token"
    )
    assert "7997" in answer, f"答案未引用检索证据: {answer!r}"

    # 4. 清理该文档
    dr = api_client.delete(f"/documents/{doc_id}")
    assert dr.status_code == 200


def test_api_chat_intent_short_circuits(api_client: TestClient) -> None:
    """真实 DeepSeek 将纯问候判为 chat,返回固定问候且不走检索。"""
    resp = api_client.post("/query", json={"query": "你好呀"})
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    meta = json.loads(next(d for e, d in events if e == "meta"))
    assert meta["intent"] == "chat"
    # chat 分支 sources 必为空
    sources = json.loads(next(d for e, d in events if e == "sources"))
    assert sources == []
    answer = "".join(
        json.loads(d)["delta"] for e, d in events if e == "token"
    )
    assert "知识库问答助手" in answer


def test_api_health_all_ready(api_client: TestClient) -> None:
    """真实依赖全就绪时 health 应报 ok。"""
    r = api_client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["checks"]["qdrant"] is True
    assert body["checks"]["infinity"] is True
    assert body["checks"]["llm_configured"] is True
    assert body["status"] == "ok"
