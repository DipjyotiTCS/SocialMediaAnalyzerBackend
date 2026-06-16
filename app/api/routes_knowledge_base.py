from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from app.services.knowledge_base_service import KnowledgeBaseError, KnowledgeBaseService

router = APIRouter(prefix="/api/knowledge-base", tags=["knowledge-base"])


class KnowledgeBaseSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    limit: int | None = Field(default=None, ge=1, le=20)
    metadata: dict[str, Any] = Field(default_factory=dict)


@router.post("/ingest/pdf")
async def ingest_pdf_knowledge_base(
    file: UploadFile = File(...),
    replace_existing: bool = Query(default=True, description="If true, rebuilds the FAISS index using only this PDF. If false, appends this PDF to the existing index."),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    payload = await file.read()
    try:
        return KnowledgeBaseService().ingest_pdf(payload, source_filename=file.filename, replace_existing=replace_existing)
    except KnowledgeBaseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/status")
def knowledge_base_status():
    return KnowledgeBaseService().status()


@router.post("/search")
def search_knowledge_base(request: KnowledgeBaseSearchRequest):
    try:
        results = KnowledgeBaseService().search(request.query, metadata=request.metadata, limit=request.limit)
        return {"status": "completed", "total_results": len(results), "results": results}
    except KnowledgeBaseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/clear")
def clear_knowledge_base():
    return KnowledgeBaseService().clear()
