from __future__ import annotations

import csv
import io
from typing import Iterable

from app.schemas.social_post import SocialPostInput


class CSVIngestionService:
    """Parses the synthetic social media CSV files.

    The uploaded sample files contain repeated header rows inside the file; those rows are skipped.
    """

    FIELD_ALIASES = {
        "PostID": "post_id",
        "UserType": "user_type",
        "Platform": "platform",
        "Post": "post",
        "Comment": "comment",
        "Mention": "mention",
        "Likes": "likes",
        "Shares": "shares",
        "Hashtags": "hashtags",
        "LeadScore": "lead_score",
        "Category": "expected_category",
        "Sentiment": "expected_sentiment",
    }

    def parse_bytes(self, payload: bytes) -> list[SocialPostInput]:
        text = payload.decode("utf-8-sig")
        return self.parse_text(text)

    def parse_text(self, text: str) -> list[SocialPostInput]:
        stream = io.StringIO(text)
        reader = csv.DictReader(stream)
        records: list[SocialPostInput] = []

        for raw_row in reader:
            if not raw_row:
                continue
            if self._is_duplicate_header(raw_row):
                continue
            mapped = self._map_row(raw_row)
            if not mapped.get("post"):
                continue
            try:
                records.append(SocialPostInput(**mapped))
            except Exception as exc:
                raise ValueError(f"Invalid CSV row for post_id={mapped.get('post_id')}: {exc}") from exc
        return records

    def _is_duplicate_header(self, row: dict[str, str | None]) -> bool:
        return (row.get("PostID") or "").strip().lower() == "postid"

    def _map_row(self, row: dict[str, str | None]) -> dict:
        mapped: dict = {}
        for source, target in self.FIELD_ALIASES.items():
            value = row.get(source)
            if value is None or value == "":
                continue
            if target in {"likes", "shares", "lead_score"}:
                mapped[target] = self._safe_int(value)
            else:
                mapped[target] = value.strip() if isinstance(value, str) else value
        if not mapped.get("platform"):
            mapped["platform"] = "Unknown"
        return mapped

    @staticmethod
    def _safe_int(value: str | int | None) -> int | None:
        if value is None or value == "":
            return None
        try:
            return int(float(str(value).strip()))
        except ValueError:
            return None
