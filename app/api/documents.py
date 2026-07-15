"""文档管理端点(设计 §8)。

上传(同步摄取)、列表、删除。
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Request, UploadFile

from app.models.schemas import DocumentInfo, IngestResponse

router = APIRouter(prefix="/documents")


@router.post("", response_model=IngestResponse)
async def upload(request: Request, file: UploadFile) -> IngestResponse:
    """上传单文件并同步摄取。

    超过大小上限拒绝;解析/切分失败返回 4xx/5xx,不写脏数据。
    """
    settings = request.app.state.settings
    content = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"文件超过上限 {settings.max_upload_mb}MB",
        )
    created_at = datetime.now(timezone.utc).isoformat()
    try:
        result = request.app.state.ingest_graph.invoke(
            {
                "content": content,
                "filename": file.filename or "unnamed",
                "created_at": created_at,
            }
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return IngestResponse(
        doc_id=result["doc_id"],
        doc_name=file.filename or "unnamed",
        chunks=result["written"],
    )


@router.get("", response_model=list[DocumentInfo])
def list_docs(request: Request) -> list[DocumentInfo]:
    """列出已入库文档(按 doc_id 聚合)。"""
    return request.app.state.deps.vector_store.list_documents()


@router.delete("/{doc_id:path}")
def delete_doc(request: Request, doc_id: str) -> dict:
    """删除指定文档的全部 points。"""
    request.app.state.deps.vector_store.delete_by_doc(doc_id)
    return {"deleted": doc_id}
