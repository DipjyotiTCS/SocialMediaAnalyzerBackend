from __future__ import annotations

from fastapi import APIRouter, Query, status

from app.schemas.api_models import StoreSocialPostRequest, StoreSocialPostResponse, TopSocialPostsResponse
from app.services.result_store import ResultStore

router = APIRouter(prefix="/api/social/posts", tags=["social-posts"])


@router.post("", response_model=StoreSocialPostResponse, status_code=status.HTTP_201_CREATED)
def store_social_post(request: StoreSocialPostRequest) -> StoreSocialPostResponse:
    post_input = request.model_dump(exclude={"source_type", "batch_id"})
    record = ResultStore().store_social_post(
        post_input,
        source_type=request.source_type,
        batch_id=request.batch_id,
    )
    return StoreSocialPostResponse(
        status="completed",
        message="Social post stored successfully.",
        record=record,
    )


@router.get("", response_model=TopSocialPostsResponse)
def get_top_social_posts(
    limit: int = Query(default=15, ge=1, le=100, description="Number of latest social_posts records to return."),
) -> TopSocialPostsResponse:
    records = ResultStore().get_top_social_posts(limit=limit)
    return TopSocialPostsResponse(
        status="completed",
        limit=limit,
        total_records=len(records),
        records=records,
    )


@router.get("/top15", response_model=TopSocialPostsResponse)
def get_top_15_social_posts() -> TopSocialPostsResponse:
    records = ResultStore().get_top_social_posts(limit=15)
    return TopSocialPostsResponse(
        status="completed",
        limit=15,
        total_records=len(records),
        records=records,
    )
