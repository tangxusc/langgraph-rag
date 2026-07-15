# LangGraph-RAG

基于 LangGraph + Qdrant + bge-m3 的检索增强问答系统。支持文档摄取、混合检索(稠密+稀疏 RRF 融合)、重排序、多轮会话与 SSE 流式问答。

## 架构

```
FastAPI (app) ──┬── LangGraph 摄取图: parse → chunk → embed → upsert
                ├── LangGraph 问答图: load_history → rewrite → retrieve → rerank
                ├── 进程内 FlagEmbedding: bge-m3 出 dense(1024)+ sparse
                ├── Infinity 服务: bge-reranker-v2-m3(仅 rerank)
                ├── Qdrant: 命名向量 dense(1024,Cosine) + sparse,RRF 融合
                └── DeepSeek: 意图改写 + 答案生成(OpenAI 兼容)
```

> 注:嵌入原计划由 infinity 提供,但 infinity 0.0.75 不暴露 bge-m3 稀疏向量,
> 故改为 API 进程内用 FlagEmbedding 加载 bge-m3(dense+sparse),infinity 仅保留 rerank。

详见 `design/detailed-design.md`。

## 环境要求

- Python 3.12(3.14 暂缺部分 ML 依赖 wheel)
- Docker + Docker Compose
- Apple Silicon 用户注意:infinity 镜像固定 `0.0.75`(最后一个带 arm64 的主标签)

## 快速开始

```bash
# 1. 预下载模型到本地(容器内 HF 下载在部分网络不稳定,故宿主机预下载后挂载)
bash scripts/download_models.sh

# 2. 启动 qdrant + infinity
docker compose up -d

# 3. 配置密钥
cp .env.example .env   # 填入 DEEPSEEK_API_KEY

# 4. 安装依赖并启动 API
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/uvicorn app.main:app --reload
```

## 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/documents` | 上传单文件,同步摄取 |
| GET | `/documents` | 列出已入库文档 |
| DELETE | `/documents/{doc_id}` | 删除文档 |
| POST | `/query` | 问答,返回 SSE 事件流(meta→sources→token→done) |
| GET | `/health` | 依赖健康检查 |

## 测试

```bash
.venv/bin/pytest                      # 单元测试 + 覆盖率(门禁 80%)
RUN_E2E=1 .venv/bin/pytest tests/test_e2e.py   # 端到端(需服务就绪)
```

## 已知问题与对策

- 容器内 HuggingFace 下载(hf_transfer / CDN SSL / 镜像 HEAD 重定向)在部分网络不稳定,故用 `scripts/download_models.sh` 宿主机预下载 + 离线挂载。
- 会话历史存于进程内存(带 TTL),重启或多实例会丢失;后续可替换为 Redis。
