from __future__ import annotations

from datetime import datetime, timezone


class DummyCRMService:
    def create_sales_notification(self, *, post_id: str | None, lead_score: int | None, summary: str) -> dict:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        safe_post = post_id or "NOPOST"
        priority = "High" if (lead_score or 0) >= 85 else "Medium" if (lead_score or 0) >= 60 else "Low"
        return {
            "notification_id": f"SALES-{stamp}-{safe_post}",
            "sales_team": "Enterprise Legal Sales",
            "priority": priority,
            "lead_score": lead_score,
            "recommended_action": "Contact the user and offer a demo or product discussion.",
            "summary": summary,
        }

    def create_lead_capture(self, *, post_id: str | None, lead_score: int | None, summary: str) -> dict:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        safe_post = post_id or "NOPOST"
        return {
            "lead_id": f"LEAD-{stamp}-{safe_post}",
            "lead_score": lead_score,
            "lead_stage": "New social lead",
            "recommended_action": "Qualify the lead and route to the appropriate owner.",
            "summary": summary,
        }
