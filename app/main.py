"""FastAPI 应用入口。

生命周期内构造依赖与两张 LangGraph 图,注册路由。
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import documents, health, query
from app.config import settings
from app.deps_provider import build_deps
from app.graphs.ingest_graph import build_ingest_graph
from app.graphs.query_graph import build_query_graph


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时装配依赖与图,存入 app.state。"""
    deps = build_deps(settings)
    app.state.settings = settings
    app.state.deps = deps
    app.state.ingest_graph = build_ingest_graph(deps)
    app.state.query_graph = build_query_graph(deps)
    # 确保集合存在
    try:
        deps.vector_store.ensure_collection()
    except Exception:  # noqa: BLE001 - 启动期 qdrant 未就绪不应阻断
        pass
    yield


app = FastAPI(title="LangGraph-RAG", lifespan=lifespan)
app.include_router(health.router)
app.include_router(documents.router)
app.include_router(query.router)
