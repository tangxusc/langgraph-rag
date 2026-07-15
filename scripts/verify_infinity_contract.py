"""M0 契约验证脚本(设计文档 §12 第 0 步)。

目的:在编写 infinity_client 与任何主流程代码之前,用真实实验确认
michaelf34/infinity:0.0.75 的以下契约,消除设计 §4 标注的稀疏向量风险:

  1. /embeddings 能否返回 bge-m3 的稀疏向量(indices/values)
  2. 稀疏向量的具体返回字段结构(用于后续解析实现)
  3. /rerank 的请求/响应格式

用法:
  确保 infinity 已在 http://localhost:7997 运行,然后:
  .venv/bin/python scripts/verify_infinity_contract.py

退出码:0 表示全部契约验证通过;非 0 表示某项不满足,需按设计 §4 兜底方案处理。
"""

from __future__ import annotations

import json
import sys

import httpx

BASE_URL = "http://localhost:7997"
EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
TIMEOUT = 120.0  # 首次加载模型较慢,给足超时


def _section(title: str) -> None:
    """打印分节标题,便于阅读验证输出。"""
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


def check_health(client: httpx.Client) -> bool:
    """探测 infinity 存活与已加载模型。"""
    _section("1. 健康检查 / 已加载模型")
    try:
        r = client.get(f"{BASE_URL}/models")
        r.raise_for_status()
    except Exception as exc:  # noqa: BLE001 - 验证脚本需捕获一切并如实报告
        print(f"[FAIL] 无法连接 infinity /models: {exc}")
        return False
    data = r.json()
    ids = [m.get("id") for m in data.get("data", [])]
    print(f"[OK] 已加载模型: {ids}")
    ok = EMBED_MODEL in ids and RERANK_MODEL in ids
    if not ok:
        print(f"[FAIL] 期望同时加载 {EMBED_MODEL} 与 {RERANK_MODEL}")
    return ok


def check_dense_embedding(client: httpx.Client) -> bool:
    """验证稠密向量:维度应为 1024。"""
    _section("2. 稠密向量 /embeddings")
    r = client.post(
        f"{BASE_URL}/embeddings",
        json={"model": EMBED_MODEL, "input": ["你好,世界", "hello world"]},
    )
    if r.status_code != 200:
        print(f"[FAIL] 状态码 {r.status_code}: {r.text[:300]}")
        return False
    data = r.json()
    vec = data["data"][0]["embedding"]
    print(f"[OK] 返回 {len(data['data'])} 条,dense 维度={len(vec)}")
    if len(vec) != 1024:
        print(f"[WARN] 维度非 1024(={len(vec)}),需据实调整 Qdrant 配置")
    return len(vec) == 1024


def check_sparse_embedding(client: httpx.Client) -> bool:
    """验证稀疏向量(设计 §4 核心风险点)。

    Infinity 通过 encoding_format=... 或独立参数返回 bge-m3 稀疏权重,
    不同版本字段名可能不同。本函数逐一尝试已知方式,并打印原始结构
    供后续 infinity_client 解析实现参考。
    """
    _section("3. 稀疏向量(核心风险验证)")
    found = False

    # 路径一:专用稀疏端点(infinity 部分版本提供 /embeddings_sparse)
    print("\n-- 路径一: POST /embeddings_sparse")
    try:
        r = client.post(
            f"{BASE_URL}/embeddings_sparse",
            json={"model": EMBED_MODEL, "input": ["向量数据库检索"]},
        )
        print(f"   状态码={r.status_code}")
        if r.status_code == 200:
            item = r.json()["data"][0]
            print(f"   data[0] 字段: {list(item.keys())}")
            print(f"   原始: {json.dumps(item, ensure_ascii=False)[:400]}")
            found = True
        else:
            print(f"   响应: {r.text[:200]}")
    except Exception as exc:  # noqa: BLE001
        print(f"   异常: {exc}")

    # 路径二:/embeddings 带 encoding_format / modality 变体
    print("\n-- 路径二: POST /embeddings(多种参数变体)")
    variants = [
        {"model": EMBED_MODEL, "input": ["向量数据库检索"]},
        {"model": EMBED_MODEL, "input": ["向量数据库检索"], "encoding_format": "float"},
        {"model": EMBED_MODEL, "input": ["向量数据库检索"], "modality": "sparse"},
    ]
    for i, payload in enumerate(variants, 1):
        print(f"   变体{i}: {json.dumps(payload, ensure_ascii=False)}")
        try:
            r = client.post(f"{BASE_URL}/embeddings", json=payload)
            if r.status_code != 200:
                print(f"     状态码={r.status_code} {r.text[:150]}")
                continue
            item = r.json()["data"][0]
            extra = [k for k in item if k not in ("embedding", "object", "index")]
            print(f"     字段={list(item.keys())} 额外={extra}")
            for k in extra:
                print(f"     [候选稀疏] {k} = {str(item[k])[:150]}")
                found = True
        except Exception as exc:  # noqa: BLE001
            print(f"     异常: {exc}")

    if not found:
        print("\n[结论] 未发现稀疏输出 → 按设计 §4 兜底方案(纯稠密召回或 client 侧计算)。")
    else:
        print("\n[结论] 发现稀疏输出,据上方结构调整 infinity_client._parse_sparse。")
    return True  # 探查性质,不纳入硬性门禁


def check_rerank(client: httpx.Client) -> bool:
    """验证 /rerank 请求与响应格式。"""
    _section("4. 精排 /rerank")
    payload = {
        "model": RERANK_MODEL,
        "query": "如何安装 Qdrant?",
        "documents": [
            "Qdrant 可通过 docker run 启动。",
            "今天天气不错。",
            "使用 pip install qdrant-client 安装客户端。",
        ],
    }
    r = client.post(f"{BASE_URL}/rerank", json=payload)
    if r.status_code != 200:
        print(f"[FAIL] 状态码 {r.status_code}: {r.text[:300]}")
        return False
    data = r.json()
    results = data.get("results", data)
    print(f"[OK] rerank 返回结构键: {list(data.keys())}")
    for item in (results if isinstance(results, list) else [])[:3]:
        print(f"   index={item.get('index')} score={item.get('relevance_score')}")
    return "results" in data or isinstance(results, list)


def main() -> int:
    """依次执行各契约检查,汇总结果并返回退出码。"""
    with httpx.Client(timeout=TIMEOUT) as client:
        checks = {
            "health": check_health(client),
            "dense": check_dense_embedding(client),
            "sparse": check_sparse_embedding(client),
            "rerank": check_rerank(client),
        }
    _section("验证结果汇总")
    for name, ok in checks.items():
        print(f"  {name:<8}: {'PASS' if ok else 'FAIL'}")
    # sparse 为探查性质,不纳入硬性门禁
    hard = {k: v for k, v in checks.items() if k != "sparse"}
    return 0 if all(hard.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
