"""Read-only aggregation of provider-reported token usage."""

from __future__ import annotations

from contextlib import closing
from datetime import date

from fastapi import APIRouter, HTTPException, Query

from backend.storage import db

router = APIRouter()

METRICS = """
    COUNT(*) AS requests,
    SUM(input_tokens) AS input_tokens,
    SUM(output_tokens) AS output_tokens,
    SUM(cached_tokens) AS cached_tokens,
    SUM(thinking_tokens) AS thinking_tokens,
    SUM(CASE WHEN input_tokens IS NOT NULL OR output_tokens IS NOT NULL
        THEN COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0) END) AS total_tokens,
    COALESCE(SUM(input_tokens IS NOT NULL AND output_tokens IS NOT NULL), 0) AS reported_requests,
    COALESCE(SUM(input_tokens IS NULL OR output_tokens IS NULL), 0) AS unreported_requests
"""


@router.get("/analytics/usage")
def usage_analytics(
    profile_id: int | None = Query(default=None, ge=1),
    session_id: str | None = Query(default=None, max_length=128),
    date_from: date | None = None,
    date_to: date | None = None,
):
    if date_from and date_to and date_from > date_to:
        raise HTTPException(status_code=422, detail="invalid_date_range")
    clauses: list[str] = []
    params: list[object] = []
    if profile_id is not None:
        clauses.append("profile_id = ?")
        params.append(profile_id)
    if session_id:
        session = db.get_session(session_id)
        if not session or (profile_id is not None and session["profile_id"] != profile_id):
            raise HTTPException(status_code=404, detail="session_not_found")
        clauses.append("session_id = ?")
        params.append(session_id)
    if date_from:
        clauses.append("substr(created_at,1,10) >= ?")
        params.append(date_from.isoformat())
    if date_to:
        clauses.append("substr(created_at,1,10) <= ?")
        params.append(date_to.isoformat())
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with closing(db._connect()) as conn:
        result = {
            "totals": dict(
                conn.execute(
                    "SELECT " + METRICS + " FROM token_usage_events" + where, params
                ).fetchone()
            ),
            "tracked_since": conn.execute(
                "SELECT MIN(created_at) FROM token_usage_events"
            ).fetchone()[0],
            "timezone": "UTC",
            "source": "provider_reported",
            "context": None,
        }
        groups = {
            "by_model": ("model", "model"),
            "by_tool": ("tool", "tool"),
            "by_date": ("substr(created_at,1,10)", "date"),
            "by_profile": ("profile_id", "profile_id"),
        }
        for key, (expression, alias) in groups.items():
            rows = conn.execute(
                f"SELECT {expression} AS {alias}, {METRICS} FROM token_usage_events"
                + where
                + f" GROUP BY {expression} ORDER BY {expression}",
                params,
            ).fetchall()
            result[key] = [dict(row) for row in rows]
        profiles = {row["id"]: row["name"] for row in conn.execute("SELECT id,name FROM profiles")}
        for row in result["by_profile"]:
            row["profile_name"] = profiles.get(
                row["profile_id"], "Удалённый профиль" if row["profile_id"] else "Без профиля"
            )
        if session_id:
            last = conn.execute(
                """SELECT input_tokens, context_limit FROM token_usage_events
                WHERE session_id = ? AND tool IN ('chat', 'vision', 'mcp_tools')
                ORDER BY created_at DESC LIMIT 1""",
                (session_id,),
            ).fetchone()
            if last:
                result["context"] = {
                    "used_tokens": last["input_tokens"],
                    "limit_tokens": last["context_limit"],
                    "source": "last_provider_prompt",
                }
    return result
