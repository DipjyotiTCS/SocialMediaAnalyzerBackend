from __future__ import annotations

from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.graph.workflow import SocialMediaAgentWorkflow
from app.schemas.api_models import BatchResponse, ProcessResponse, ProcessSingleRequest
from app.services.csv_ingestion_service import CSVIngestionService

router = APIRouter(prefix="/api/social", tags=["social-processing"])


@router.post("/process", response_model=ProcessResponse)
def process_single(request: ProcessSingleRequest) -> ProcessResponse:
    workflow = SocialMediaAgentWorkflow()
    return workflow.process(request, source_type="api")


@router.post("/process/batch", response_model=BatchResponse)
async def process_batch(file: UploadFile = File(...)) -> BatchResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")
    if not file.filename.lower().endswith((".csv", ".txt")):
        raise HTTPException(status_code=400, detail="Only .csv or .txt CSV-formatted files are supported.")

    payload = await file.read()
    parser = CSVIngestionService()
    try:
        records = parser.parse_bytes(payload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to parse CSV: {exc}") from exc

    batch_id = f"BATCH-{uuid4().hex[:12].upper()}"
    workflow = SocialMediaAgentWorkflow()
    successful = 0
    failures: list[dict] = []

    for index, record in enumerate(records, start=1):
        try:
            workflow.process(record, source_type="csv", batch_id=batch_id)
            successful += 1
        except Exception as exc:  # keep processing remaining rows
            failures.append({"row_number": index, "post_id": record.post_id, "error": str(exc)})

    return BatchResponse(
        status="completed" if not failures else "completed_with_errors",
        batch_id=batch_id,
        total_records=len(records),
        successful=successful,
        failed=len(failures),
        results_url=f"/api/social/results/{batch_id}",
        failures=failures,
    )
