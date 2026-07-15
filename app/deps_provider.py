"""运行期依赖装配。

集中构造真实服务客户端并组装为 Deps,供 FastAPI 应用注入。
测试时可用 build_deps 的替身或直接构造 Deps(mock)。
"""

from __future__ import annotations

from openai import OpenAI
from qdrant_client import QdrantClient

from app.config import Settings
from app.graphs.deps import Deps
from app.services.embedder import Embedder
from app.services.infinity_client import InfinityClient
from app.services.llm_client import LLMClient
from app.services.session_store import SessionStore
from app.services.vector_store import VectorStore


def build_deps(settings: Settings) -> Deps:
    """按配置构造真实依赖容器。"""
    embedder = Embedder(
        model_path=settings.embed_model_path, use_fp16=settings.embed_use_fp16
    )
    infinity = InfinityClient(
        base_url=settings.infinity_url,
        embed_model=settings.embed_model,
        rerank_model=settings.rerank_model,
    )
    llm = LLMClient(
        client=OpenAI(
            api_key=settings.deepseek_api_key or "sk-placeholder",
            base_url=settings.deepseek_base_url,
        ),
        model=settings.llm_model,
    )
    vector_store = VectorStore(
        client=QdrantClient(url=settings.qdrant_url),
        collection=settings.qdrant_collection,
    )
    sessions = SessionStore(
        ttl_seconds=settings.session_ttl_seconds,
        max_turns=settings.session_max_turns,
    )
    return Deps(
        embedder=embedder,
        infinity=infinity,
        llm=llm,
        vector_store=vector_store,
        sessions=sessions,
    )
