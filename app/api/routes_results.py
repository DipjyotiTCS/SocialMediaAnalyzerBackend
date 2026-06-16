from __future__ import annotations

from fastapi import APIRouter, HTTPException

from app.services.result_store import ResultStore

router = APIRouter(prefix="/api/social/results", tags=["results"])


@router.get("/{batch_id}")
def get_batch_results(batch_id: str):
    results = ResultStore().get_by_batch_id(batch_id)
    if not results:
        raise HTTPException(status_code=404, detail=f"No results found for batch_id={batch_id}")
    return {"batch_id": batch_id, "total_results": len(results), "results": results}


@router.get("/post/{post_id}")
def get_post_results(post_id: str):
    results = ResultStore().get_by_post_id(post_id)
    if not results:
        raise HTTPException(status_code=404, detail=f"No results found for post_id={post_id}")
    return {"post_id": post_id, "total_results": len(results), "results": results}
