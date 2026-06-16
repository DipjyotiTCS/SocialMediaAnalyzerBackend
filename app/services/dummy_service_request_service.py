from __future__ import annotations

from datetime import datetime, timezone


class DummyServiceRequestService:
    def create_service_request(self, *, post_id: str | None, issue_type: str, priority: str, summary: str) -> dict:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        safe_post = post_id or "NOPOST"
        return {
            "service_request_id": f"SR-{stamp}-{safe_post}",
            "issue_type": issue_type,
            "priority": priority,
            "assigned_team": "Customer Support",
            "status": "Created",
            "summary": summary,
        }
