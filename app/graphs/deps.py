"""服务依赖容器。

聚合各服务客户端,供 LangGraph 图节点与 API 层共享。
集中构造便于测试时整体替换为 mock。
"""

from __future__ import annotations

from dataclasses import dataclass

from app.services.embedder import Embedder
from app.services.infinity_client import InfinityClient
from app.services.llm_client import LLMClient
from app.services.session_store import SessionStore
from app.services.vector_store import VectorStore


@dataclass
class Deps:
    """运行期依赖集合。

    embedder: 进程内 bge-m3(dense+sparse)。
    infinity: 仅用于 rerank(设计修订后不再用其嵌入)。
    """

    embedder: Embedder
    infinity: InfinityClient
    llm: LLMClient
    vector_store: VectorStore
    sessions: SessionStore
    embed_batch_size: int = 32
