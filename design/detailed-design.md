# LangGraph-RAG 详细设计文档

> 版本: v1.0(已定稿) · 日期: 2026-07-14
> 上游需求见 [`design.md`](./design.md)
> 所有关键决策已确认,见 §2;实现阶段以本文档为准。

## 1. 目标与范围

构建一个可本地/容器化部署的 RAG(检索增强生成)系统,支持:

- **文档摄取**:上传文档 → markitdown 解析 → 切分 chunk → bge-m3 生成稀疏+稠密向量 → 写入 Qdrant(同步完成)。
- **智能问答**:自然语言查询 → query 改写(意图识别) → 向量化 → 混合召回(hybrid) → rerank → DeepSeek LLM 自然语言回复,并返回引用来源。

非目标(本期不做):用户体系/鉴权、前端 UI、多租户隔离、分布式扩缩容、增量/异步任务队列。

## 2. 已确认的关键决策(Decision Record)

| # | 决策 | 结论 | 影响 |
|---|------|------|------|
| D1 | Embedding / Rerank 模型部署 | **嵌入(bge-m3 dense+sparse)在 API 进程内用 FlagEmbedding 完成;Rerank(bge-reranker-v2-m3)用 Infinity 现成镜像**,固定标签 `michaelf34/infinity:0.0.75` | 见 **D1-修订**。DeepSeek 不提供 embed/rerank,必须自托管。**注:`latest`/`0.0.76+` 已放弃 arm64,本机 Apple Silicon 须用带 arm64 的 `0.0.75`** |
| D1-修订 | 嵌入为何不走 Infinity | **M0 契约验证实测:infinity 0.0.75 的 `/embeddings` 不暴露 bge-m3 稀疏向量**(端点仅 embeddings/rerank/classify/image/audio,无 sparse;`modality` 只认 text/audio/image)。混合检索(D3)依赖稀疏向量,故嵌入改为 **API 进程内 `FlagEmbedding.BGEM3FlagModel` 从本地路径加载**,一次前向同出 dense(1024)+ sparse(lexical_weights)。Infinity 仅保留 rerank | 加载 ~1.8s;Infinity 只加载 reranker 一个模型;用户 16GB 内存足够两份模型并存 |
| D2 | LLM 供应商 | **DeepSeek**,OpenAI 兼容协议(`base_url`+`api_key`) | 用 `openai` SDK 接入,可平滑替换其他兼容服务 |
| D3 | 检索策略 | **混合召回 hybrid**:稀疏+稠密分别召回,RRF 融合 | Qdrant 原生 Query API + prefetch + fusion |
| D4 | 文档摄取方式 | **同步处理**,上传请求内完成全流程 | 无任务队列;需处理大文档超时(见 §11) |
| D5 | 切分策略 | **Markdown 结构感知**(标题切分为主 + 超长 section 递归兜底) | markitdown 输出即 Markdown;chunk 携带 section 元数据 |
| D6 | doc_id 生成 | **文件内容 sha256**,内容相同即同一文档,重复上传先删旧再写(幂等) | 自动去重;内容变更即产生新文档 |
| D7 | 多轮会话 | **有状态多轮**,`session_id` + 历史结合改写(解指代) | query 图 rewrite 节点读会话历史 |
| D8 | 会话存储 | **进程内内存**(带 TTL,单实例) | 不引入 Redis;api 重启会话丢失,仅适合单实例 |
| D9 | 输出方式 | **SSE 流式**,先发 `sources` 事件,再逐 token 发 `answer` | `/query` 走 `text/event-stream` |

## 3. 系统架构

### 3.1 组件拓扑(docker-compose)

```
                     ┌──────────────────────────────────────────┐
                     │            api (FastAPI + LangGraph)        │
   用户 ─HTTP/SSE────▶│  /documents  /query(SSE)  /health           │
                     │  ingest graph   query graph   session(内存) │
                     └──┬────────────────┬──────────┬──────────┬──────────┘
              parse/    │ embed(进程内)   │ rerank   │ vector   │ chat
              chunk     │ bge-m3 稠+稀    │(HTTP)    │(HTTP)     │(HTTPS)
              (进程内)   │ FlagEmbedding   ▼          ▼          ▼
           markitdown  └──┐            ┌──────────┐ ┌────────┐ ┌──────────┐
                          ▼            │ infinity │ │ qdrant │ │ DeepSeek │
                    (同进程加载权重)    │ reranker │ │        │ │ (外部云) │
                                       └──────────┘ └────────┘ └──────────┘
```

- `api`:主服务,承载 FastAPI 路由与两张 LangGraph 状态图(ingest / query),会话历史存于进程内内存(带 TTL)。markitdown 解析在进程内完成(纯 Python 库)。**bge-m3 嵌入(dense+sparse)亦在此进程内用 FlagEmbedding 从本地权重加载计算**(见 D1-修订)。
- `infinity`:michaelf34/infinity 现成镜像,**仅加载 bge-reranker-v2-m3(rerank)**,对外走 OpenAI 兼容 `/rerank`。
- `qdrant`:向量库,单集合命名向量(dense + sparse)。
- DeepSeek:外部云,仅 LLM 推理(query 改写 + 答案生成)。

### 3.2 分层代码结构(建议)

```
app/
  main.py                # FastAPI 入口、路由注册、生命周期
  config.py              # pydantic-settings 读取环境变量
  api/
    documents.py         # 上传/删除/列表
    query.py             # 问答
    health.py
  graphs/
    ingest_graph.py      # 摄取状态图
    query_graph.py       # 问答状态图
    state.py             # TypedDict 状态定义
  services/
    parser.py            # markitdown 封装
    chunker.py           # Markdown 结构感知切分 + 超长兜底
    embedder.py          # 进程内 bge-m3(FlagEmbedding),出 dense+sparse
    infinity_client.py   # 调用 infinity(仅 /rerank)
    llm_client.py        # DeepSeek(openai SDK)
    vector_store.py      # Qdrant 读写
    session_store.py     # 进程内会话历史(带 TTL)
  models/
    schemas.py           # Pydantic 请求/响应模型
tests/                   # pytest + e2e
docker-compose.yml
```

## 4. Embedding / Reranker 推理服务(D1 + D1-修订)

> **实现修订(经 M0 契约验证确认)**:原计划由 Infinity 同载 bge-m3(embed)+ bge-reranker(rerank)。M0 实测发现 **infinity 0.0.75 的 `/embeddings` 不暴露 bge-m3 稀疏向量**(端点仅 embeddings/rerank/classify/image/audio,无稀疏端点;`modality` 只认 text/audio/image)。由于混合检索(D3)必须要稀疏向量,**嵌入改为在 API 进程内用 FlagEmbedding 计算,Infinity 仅保留 rerank**。

### 4.1 嵌入:进程内 FlagEmbedding(bge-m3)

`app/services/embedder.py` 用 `FlagEmbedding.BGEM3FlagModel` 从**本地预下载权重**加载(`models/BAAI/bge-m3`,离线),一次 `encode` 同时产出稠密与稀疏:

```python
Embedder(model_path="models/BAAI/bge-m3", use_fp16=False)
  .embed(texts) -> [EmbeddingResult(dense: float[1024],
                                    sparse: {indices:int[], values:float[]})]
# 底层 BGEM3FlagModel.encode(return_dense=True, return_sparse=True):
#   dense_vecs: (N, 1024);lexical_weights: [{token_id: weight}, ...]
```

- 加载 ~1.8s(远快于 Infinity 的 CPU warmup 基准)。
- sparse 由 lexical_weights `{token_id: weight}` 转为 `SparseVector(indices, values)`。
- **注**:`encode` 为阻塞 CPU 计算,异步端点中应经线程池调用避免阻塞事件循环(见 §11)。

### 4.2 精排:Infinity(仅 rerank)

```yaml
# docker-compose 片段(节选)
infinity:
  image: michaelf34/infinity:0.0.75   # 0.0.75 是最后一个带 arm64 的主标签
  command: >
    v2
    --model-id /models/BAAI/bge-reranker-v2-m3   # 仅加载 reranker
    --batch-size 8                                # 调小以加快 CPU warmup(见 §11)
    --port 7997
  environment: { HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1" }
  volumes: ["./models:/models:ro"]                # 宿主机预下载后离线挂载
  ports: ["7997:7997"]
```

对外接口(OpenAI 兼容):
- `POST /rerank`:请求 `model=BAAI/bge-reranker-v2-m3`,body `{query, documents[]}`,返回 `{results:[{index, relevance_score}]}`(按分数降序)。

`infinity_client.py` 对上层暴露稳定内部接口,仅保留:
- `rerank(query, passages) -> [(index:int, score:float)]`(按分数降序)

## 5. 文档摄取流程(ingest,同步)

LangGraph 状态图节点串行执行,任一节点失败即整体回滚(不写入 Qdrant):

```
[接收文件] → parse → chunk → embed(批量) → upsert(Qdrant) → [返回统计]
```

| 节点 | 职责 | 关键点 |
|------|------|--------|
| parse | markitdown 将 pdf/docx/pptx/html/md 等解析为 Markdown 文本 | 保留标题层级,便于切分 |
| chunk | 见 §5.1 切分策略 | 记录 chunk 的 section 标题路径与原文位置元数据 |
| embed | 进程内 `embedder.embed()`(bge-m3 dense+sparse) | 分批(默认 32/批)控制内存与吞吐 |
| upsert | 写入 Qdrant,dense+sparse 命名向量 + payload | point id 用 `uuid5(doc_id, chunk_index)` 保证幂等 |

### 5.1 切分策略(D5:Markdown 结构感知 + 超长兜底)

markitdown 解析输出即 Markdown,按标题层级切分能最大程度保留 section 上下文:

1. **主切分**:用 `MarkdownHeaderTextSplitter` 按 `#/##/###` 标题层级切,每个 chunk 记录其**标题路径**(如 `1 安装 > 1.2 依赖`)写入 payload,便于召回时携带上下文、答案标注来源。
2. **超长兜底**:若某个 section 文本超过 `CHUNK_SIZE`(默认 512 token),对该 section 再用 `RecursiveCharacterTextSplitter` 二次切分(`overlap` 默认 50),防止单 chunk 超出 bge-m3 输入上限、稀释召回精度。
3. **过短合并**(可选):相邻极短 section 可合并,避免碎片化(实现期按语料实测调整)。

参数默认:`CHUNK_SIZE=512`、`CHUNK_OVERLAP=50`(仅超长兜底时生效),均可经环境变量调整。

### 5.2 幂等与去重(D6:内容哈希)

- `doc_id = "sha256:" + sha256(文件原始字节)`。内容相同即视为同一文档。
- 上传时若该 `doc_id` 已存在,**先按 `doc_id` 过滤删除旧 points,再写入新 points**,保证幂等、不产生重复数据。
- point id 用 `uuid5(doc_id, chunk_index)`,与 `doc_id` 同源,天然幂等。
- 文件内容变化 → sha256 变化 → 新 `doc_id` → 作为新文档入库(旧文档需显式 DELETE 清理)。

## 6. 问答流程(query)

LangGraph 状态图:

```
[query+session_id] → load_history → rewrite(意图识别+解指代改写)
     → embed → hybrid_retrieve → rerank → generate(SSE 流式) → save_history → [done]
                                                    │
                                        (无召回则走兜底回复分支)
```

| 节点 | 职责 | 说明 |
|------|------|------|
| load_history | 按 `session_id` 从内存会话存取最近 N 轮历史 | 无 session_id 则视为新会话 |
| rewrite | DeepSeek 结合历史判定意图、**解指代**并改写/扩展 query | 如"它/那个"→具体实体;输出结构化 `{intent, rewritten_query}`;闲聊类短路跳过检索 |
| embed | 对改写后 query 生成 dense+sparse 向量 | 复用进程内 `embedder.embed()` |
| hybrid_retrieve | Qdrant Query API,dense+sparse 双路 prefetch + RRF 融合 | `top_k` 召回(默认 20) |
| rerank | infinity 的 bge-reranker-v2-m3 对候选精排 | 取 rerank 后 `top_n`(默认 5)喂给 LLM |
| generate | DeepSeek 基于上下文流式生成答案 | 先发 `sources` 事件,再逐 token 发 `answer`;Prompt 要求基于证据回答,附引用编号 |
| save_history | 将本轮 (query, answer) 写回会话存 | 带 TTL,超时自动清理 |

### 6.1 混合召回细节(D3)

使用 Qdrant `query_points` 的 prefetch + fusion:

```python
client.query_points(
    collection_name=COLL,
    prefetch=[
        Prefetch(query=dense_vec,  using="dense",  limit=40),
        Prefetch(query=SparseVector(indices=..., values=...), using="sparse", limit=40),
    ],
    query=FusionQuery(fusion=Fusion.RRF),   # 倒数排名融合
    limit=20,
)
```

### 6.2 多轮会话(D7 + D8:有状态多轮,进程内存)

- 请求携带 `session_id`(缺省则服务端生成并在响应头返回)。
- **会话存储**:`session_store.py` 用进程内 `dict` 保存 `{session_id: [(role, content), ...]}`,每条记录带写入时间戳,读取时按 TTL(默认 30 分钟)惰性过期;后台可选定时清理。
- **历史用途**:仅供 rewrite 节点解指代/补全上下文;送入 LLM 生成的上下文仍以本轮检索到的证据为准,避免历史污染答案。
- **历史长度上限**:仅保留最近 N 轮(默认 5),控制 token 与内存占用。
- **已知限制(D8)**:api 重启或多实例部署会丢失会话。本期单实例可接受;后续如需持久化/横向扩展,`session_store` 接口不变,替换实现为 Redis 即可。

## 7. 数据模型(Qdrant)

单集合 `documents`,命名向量:

| 向量名 | 类型 | 维度/配置 | 距离 |
|--------|------|-----------|------|
| dense | 稠密 | 1024 | Cosine |
| sparse | 稀疏 | — | Dot(IDF 由 bge-m3 lexical weights 提供) |

Point payload(每个 chunk 一条):

```json
{
  "doc_id": "sha256:...",
  "doc_name": "handbook.pdf",
  "chunk_index": 3,
  "section": "1 安装 > 1.2 依赖",
  "text": "chunk 原文",
  "char_start": 1200,
  "char_end": 1712,
  "created_at": "2026-07-14T10:00:00Z"
}
```

- `section`:Markdown 标题路径(D5),召回时随来源返回,便于用户定位。
- 为 `doc_id` 建 payload 索引,支持按文档删除/过滤(去重与 DELETE 依赖它)。

## 8. API 设计

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/documents` | multipart 上传单文件,同步摄取,返回 `{doc_id, chunks, status}` |
| GET | `/documents` | 列出已入库文档(去重按 doc_id 聚合) |
| DELETE | `/documents/{doc_id}` | 删除该文档全部 points |
| POST | `/query` | body `{query, session_id?, top_k?, top_n?}`,返回 **SSE 事件流** |
| GET | `/health` | 依赖健康检查(qdrant / infinity / llm 连通性) |

`/query` 采用 **SSE 流式**(D9),`Content-Type: text/event-stream`,事件序列:

```
event: meta
data: {"session_id": "abc", "intent": "qa"}

event: sources
data: [{"doc_name":"handbook.pdf","section":"1.2 依赖","chunk_index":3,"text":"…","score":0.87}]

event: token
data: {"delta": "完整"}
event: token
data: {"delta": "答案[1]"}

event: done
data: {}
```

- `session_id`:请求可省略,服务端在首个 `meta` 事件与响应头 `X-Session-Id` 返回,供客户端后续多轮复用。
- 客户端未声明 `Accept: text/event-stream` 时,也可在 `meta`/`done` 之间累积 `token` 得到完整答案(便于测试用 httpx 收流后断言)。

## 9. 配置(环境变量)

```
DEEPSEEK_API_KEY=...                     # 你提供
DEEPSEEK_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
EMBED_MODEL_PATH=models/BAAI/bge-m3       # 进程内 FlagEmbedding 本地权重路径
EMBED_USE_FP16=false                       # CPU 建议 false;GPU 可 true 提速
INFINITY_URL=http://infinity:7997         # 仅 rerank
RERANK_MODEL=BAAI/bge-reranker-v2-m3
QDRANT_URL=http://qdrant:6333
QDRANT_COLLECTION=documents
CHUNK_SIZE=512                            # 超长 section 兜底切分阈值
CHUNK_OVERLAP=50
RETRIEVE_TOP_K=20
RERANK_TOP_N=5
MAX_UPLOAD_MB=20                          # 同步摄取的单文件上限
SESSION_TTL_SECONDS=1800                  # 会话内存过期(D8)
SESSION_MAX_TURNS=5                       # 保留最近轮数
```

密钥通过 `.env`(git 忽略)注入,不写入镜像与代码。

## 10. 技术栈与依赖

| 用途 | 库 |
|------|-----|
| Web | fastapi, uvicorn |
| 编排 | langgraph, langchain-core |
| LLM | openai(指向 DeepSeek) |
| 解析 | markitdown |
| 切分 | langchain-text-splitters |
| 向量库 | qdrant-client |
| 嵌入(进程内) | FlagEmbedding(bge-m3,dense+sparse) |
| Rerank 服务(容器) | michaelf34/infinity 镜像(仅 bge-reranker-v2-m3) |
| SSE | sse-starlette |
| 配置 | pydantic-settings |
| 测试 | pytest, pytest-asyncio, httpx, testcontainers, hypothesis(模糊测试) |

## 11. 同步摄取的风险与对策(D4)

- **大文档超时**:设定单文件大小上限(`MAX_UPLOAD_MB`,默认 20MB)与 uvicorn/网关超时;超限拒绝并提示。
- **长耗时阻塞**:embed 分批 + 合理并发;摄取端点用 async,避免阻塞事件循环。
- **进程内计算阻塞事件循环(修订后新增)**:embed(FlagEmbedding)是阻塞 CPU 计算,rerank 走 HTTP。CPU-only、低并发下当前直接同步调用可接受;若上并发,应把 `embedder.embed()` 经 `run_in_executor` 丢线程池(torch 计算释放 GIL,可并行),否则会冻住事件循环。
- **infinity CPU 启动慢**:infinity 启动 warmup 基准按 `batch-size` 跑推理,默认 32 在 CPU 上会导致启动 10+ 分钟;已设 `--batch-size 8` 降到几分钟。rerank 每次仅排 ~20 个候选,8 足够。
- **部分失败**:采用「全部成功才 upsert」策略,失败不留脏数据。
- 后续若需大批量,可平滑升级为任务队列(接口不变,内部改异步)。

## 12. 测试策略(TDD + e2e)

遵循 TDD:先写测试再实现。目标 **行覆盖率 ≥80%,分支覆盖率 ≥80%**。

- **契约验证脚本(实现第 0 步,已执行)**:实测结果——Infinity `/embeddings` **不返回** bge-m3 稀疏 `indices/values`,`/rerank` 返回 `{results:[{index, relevance_score}]}` 正常。据此触发 D1-修订:嵌入改用进程内 FlagEmbedding(§4.1)。
- **单元测试**:chunker(标题切分 + 超长兜底 + overlap 边界)、`embedder`(mock BGEM3FlagModel,dense/sparse 解析)、`infinity_client`(仅 rerank)/`llm_client`/`vector_store` 的请求构造与响应解析(mock HTTP)、`session_store`(TTL 过期、轮数上限)、graph 节点纯逻辑。
- **端到端测试**:docker-compose 起全栈(qdrant + infinity),真实上传 → 查询 → **消费 SSE 流** → 断言答案含引用;多轮场景断言指代被正确改写。
- **模糊测试(hypothesis)**:对 chunker、query 输入(空串/超长/特殊字符/多语言/畸形 Markdown)做属性测试,验证不崩溃、chunk 不超限、输出约束成立。
- **健康检查测试**:qdrant/infinity/DeepSeek 任一不可用时 `/health` 正确报告降级。
- **覆盖率门禁**:行覆盖率 ≥80%、分支覆盖率 ≥80%,纳入 CI(pytest-cov)。

## 13. 决策确认清单(全部已定稿)

| 项 | 位置 | 最终选择 |
|----|------|----------|
| Q1 embedder 选型 | §4 / D1+修订 | 嵌入:进程内 FlagEmbedding(bge-m3 dense+sparse);Rerank:Infinity(bge-reranker) |
| Q2 切分策略 | §5.1 / D5 | Markdown 结构感知 + 超长 section 递归兜底 |
| Q3 doc_id 生成 | §5.2 / D6 | 文件内容 sha256(自动去重幂等) |
| Q4 多轮会话 | §6.2 / D7 | 有状态多轮(session_id + 解指代) |
| Q4b 会话存储 | §6.2 / D8 | 进程内内存(带 TTL,单实例) |
| Q5 输出方式 | §8 / D9 | SSE 流式(先 sources 后逐 token) |

## 14. 实现里程碑(TDD 逐步推进)

1. **M0 契约验证**:起 infinity + qdrant,验证稀疏 embedding 与 rerank 返回格式(§12 第 0 步)。**结果:infinity 不出稀疏 → 触发 D1-修订(嵌入改进程内 FlagEmbedding)**。
2. **M1 基础设施**:config、schemas、docker-compose、`/health`。
3. **M2 摄取链路**:parser → chunker(含超长兜底)→ embedder.embed → vector_store.upsert,配单测 + e2e。
4. **M3 检索链路**:hybrid_retrieve(RRF)→ rerank,配单测 + e2e。
5. **M4 问答链路**:session_store → query 图(rewrite/generate)→ SSE 输出,配多轮 e2e。
6. **M5 收尾**:模糊测试、覆盖率门禁达标(≥80%/80%)、README 与文档同步。

每个里程碑遵循「先写测试 → 实现 → 测试转绿 → 提供证据」的流程,不合并未验证的主流程改动。
