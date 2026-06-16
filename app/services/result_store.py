from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core.config_loader import get_settings


class ResultStore:
    def __init__(self, db_path: Path | None = None) -> None:
        settings = get_settings()
        self.db_path = db_path or settings.resolved_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    @staticmethod
    def _parse_json(raw: str | None) -> dict[str, Any]:
        if not raw:
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"_raw": raw}
        return parsed if isinstance(parsed, dict) else {"value": parsed}

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS social_posts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    post_id TEXT,
                    batch_id TEXT,
                    source_type TEXT,
                    input_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    post_id TEXT,
                    batch_id TEXT,
                    agent_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    output_json TEXT NOT NULL,
                    confidence_score REAL NOT NULL,
                    rationale TEXT,
                    evidence_json TEXT NOT NULL,
                    model_name TEXT,
                    llm_used INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS social_processing_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    post_id TEXT,
                    batch_id TEXT,
                    source_type TEXT,
                    intent TEXT,
                    sentiment TEXT,
                    selected_agents_json TEXT NOT NULL,
                    final_confidence_score REAL NOT NULL,
                    final_confidence_rationale TEXT,
                    final_response_json TEXT NOT NULL,
                    full_result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            try:
                conn.execute("ALTER TABLE agent_results ADD COLUMN llm_used INTEGER DEFAULT 0")
            except sqlite3.OperationalError:
                pass

    def save_result(self, result: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        post_id = result.get("post_id")
        batch_id = result.get("batch_id")
        source_type = result.get("source_type")

        with self._connect() as conn:
            # Do not insert into social_posts while processing.
            # Raw posts are now stored only through POST /api/social/posts.
            for agent_result in result.get("agent_results", []):
                conn.execute(
                    """
                    INSERT INTO agent_results
                    (post_id, batch_id, agent_name, status, output_json, confidence_score, rationale, evidence_json, model_name, llm_used, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        post_id,
                        batch_id,
                        agent_result.get("agent_name"),
                        agent_result.get("status"),
                        json.dumps(agent_result.get("output", {}), default=str),
                        float(agent_result.get("confidence_score", 0.0)),
                        agent_result.get("rationale"),
                        json.dumps(agent_result.get("evidence", []), default=str),
                        agent_result.get("model_name"),
                        1 if agent_result.get("llm_used") else 0,
                        now,
                    ),
                )
            final_confidence = result.get("final_confidence", {})
            intent = result.get("intent", {}).get("value") or result.get("intent", {}).get("intent_key")
            sentiment = result.get("sentiment", {}).get("value") or result.get("sentiment", {}).get("sentiment")
            conn.execute(
                """
                INSERT INTO social_processing_results
                (post_id, batch_id, source_type, intent, sentiment, selected_agents_json, final_confidence_score,
                 final_confidence_rationale, final_response_json, full_result_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    post_id,
                    batch_id,
                    source_type,
                    intent,
                    sentiment,
                    json.dumps(result.get("selected_agents", []), default=str),
                    float(final_confidence.get("score", 0.0)),
                    final_confidence.get("rationale"),
                    json.dumps(result.get("final_response", {}), default=str),
                    json.dumps(result, default=str),
                    now,
                ),
            )

    def get_by_batch_id(self, batch_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT full_result_json FROM social_processing_results WHERE batch_id = ? ORDER BY id",
                (batch_id,),
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def get_by_post_id(self, post_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT full_result_json FROM social_processing_results WHERE post_id = ? ORDER BY id DESC",
                (post_id,),
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def _social_post_row_to_record(self, row: sqlite3.Row) -> dict[str, Any]:
        input_json = self._parse_json(row["input_json"])
        record: dict[str, Any] = dict(input_json)
        record.update(
            {
                "id": row["id"],
                "post_id": row["post_id"],
                "batch_id": row["batch_id"],
                "source_type": row["source_type"],
                "created_at": row["created_at"],
                "input_json": input_json,
            }
        )
        return record

    def store_social_post(
        self,
        post_input: dict[str, Any],
        *,
        source_type: str = "api",
        batch_id: str | None = None,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        post_id = post_input.get("post_id")

        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "INSERT INTO social_posts (post_id, batch_id, source_type, input_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (post_id, batch_id, source_type, json.dumps(post_input, default=str), now),
            )
            row = conn.execute(
                """
                SELECT id, post_id, batch_id, source_type, input_json, created_at
                FROM social_posts
                WHERE id = ?
                """,
                (cursor.lastrowid,),
            ).fetchone()

        return self._social_post_row_to_record(row)

    def get_top_social_posts(self, limit: int = 15) -> list[dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 100))
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT id, post_id, batch_id, source_type, input_json, created_at
                FROM social_posts
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()

        return [self._social_post_row_to_record(row) for row in rows]

