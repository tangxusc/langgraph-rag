
# 项目简介
实现rag系统

# 主要业务

用户上传文档 -> markitdown 解析文档 -> 切分为chunk -> 向量化(稀疏,稠密向量),bge-m3模型 -> 写入qdrant

用户发起查询(自然语言) -> query改写 (意图识别) -> 向量化(稀疏,稠密向量) ->hyv4召回 -> qdrant -> rerank -> llm 自然语言回复


# 技术栈
python
fastapi
langgraph
qdrant
docker-compose