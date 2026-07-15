"""健康检查端点(设计 §8)。

探测各依赖(qdrant / infinity / DeepSeek)连通性,任一不可用时报告降级。
"""

from __future__ import annotations

import httpx
from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/health")
def health(request: Request) -> dict:
    """返回各依赖健康状态。整体 status 在全部就绪时为 ok,否则 degraded。"""
    deps = request.app.state.deps
    settings = request.app.state.settings
    checks: dict[str, bool] = {}

    # Qdrant:列集合
    try:
        deps.vector_store  # noqa: B018 - 触发属性存在性
        httpx.get(f"{settings.qdrant_url}/readyz", timeout=3.0).raise_for_status()
        checks["qdrant"] = True
    except Exception:  # noqa: BLE001
        checks["qdrant"] = False

    # Infinity:/health
    try:
        httpx.get(f"{settings.infinity_url}/health", timeout=3.0).raise_for_status()
        checks["infinity"] = True
    except Exception:  # noqa: BLE001
        checks["infinity"] = False

    # DeepSeek:仅检查是否配置了密钥(不实际计费调用)
    checks["llm_configured"] = bool(settings.deepseek_api_key)

    status = "ok" if all(checks.values()) else "degraded"
    return {"status": status, "checks": checks}
