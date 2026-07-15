"""应用配置。

集中管理所有可调参数,统一从环境变量 / .env 读取,避免散落硬编码。
所有默认值与设计文档 §9 保持一致。
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """全局配置项。

    通过环境变量或 .env 覆盖;字段名大写即为对应环境变量名。
    """

    # --- DeepSeek LLM(OpenAI 兼容协议)---
    deepseek_api_key: str = ""  # 密钥,生产必填;测试可留空并 mock
    deepseek_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"

    # --- 嵌入(设计修订:进程内 FlagEmbedding bge-m3,dense+sparse)---
    # infinity 0.0.75 不暴露 bge-m3 稀疏向量,故嵌入改为进程内本地加载。
    embed_model_path: str = "models/BAAI/bge-m3"
    embed_use_fp16: bool = False  # CPU 建议 False;GPU 可设 True 提速

    # --- Infinity 推理服务(仅 rerank)---
    infinity_url: str = "http://localhost:7997"
    embed_model: str = "BAAI/bge-m3"  # 保留:健康检查等引用
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    # --- Qdrant 向量库 ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents"

    # --- 切分参数(D5:超长 section 兜底切分)---
    chunk_size: int = 512
    chunk_overlap: int = 50

    # --- 检索参数 ---
    retrieve_top_k: int = 20
    rerank_top_n: int = 5

    # --- 摄取限制(D4)---
    max_upload_mb: int = 20

    # --- 会话(D7/D8:进程内存 + TTL)---
    session_ttl_seconds: int = 1800
    session_max_turns: int = 5

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


# 单例配置,供各模块导入复用
settings = Settings()
