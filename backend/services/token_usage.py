"""Provider-reported usage only; no prompts or generated text are stored here."""

from __future__ import annotations

import inspect
import logging
from contextlib import closing
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from typing import Any
from uuid import uuid4

LOGGER = logging.getLogger(__name__)
_SCOPE: ContextVar[dict[str, Any]] = ContextVar("token_usage_scope", default={})


def attributed(tool: str | None = None):
    """Carry attribution through sync calls and generators, including worker entrypoints."""

    def decorate(function):
        try:
            signature = inspect.signature(function, eval_str=True)
        except NameError:
            signature = inspect.signature(function)

        def scope(args, kwargs):
            values = signature.bind_partial(*args, **kwargs).arguments
            data = dict(_SCOPE.get())
            req = values.get("req")
            prepared = values.get("prepared") or {}
            for name in ("profile_id", "session_id"):
                value = values.get(name, prepared.get(name, getattr(req, name, None)))
                if value is not None:
                    data[name] = value
            if tool:
                data["tool"] = tool
            # Pipeline entrypoints use persistent transcript/run IDs instead of profile IDs.
            if values.get("transcript_id") is not None or values.get("run_id") is not None:
                from backend.storage import db

                item = (
                    db.get_transcript(values["transcript_id"])
                    if values.get("transcript_id") is not None
                    else db.get_pipeline_run(values["run_id"])
                )
                if item:
                    data.update(
                        profile_id=item.get("profile_id"), session_id=item.get("session_id")
                    )
            return data

        if inspect.isgeneratorfunction(function):

            @wraps(function)
            def generator(*args, **kwargs):
                token = _SCOPE.set(scope(args, kwargs))
                try:
                    yield from function(*args, **kwargs)
                finally:
                    _SCOPE.reset(token)

            generator.__signature__ = signature
            return generator

        @wraps(function)
        def wrapped(*args, **kwargs):
            token = _SCOPE.set(scope(args, kwargs))
            try:
                return function(*args, **kwargs)
            finally:
                _SCOPE.reset(token)

        wrapped.__signature__ = signature
        return wrapped

    return decorate


def update_scope(**values: Any) -> None:
    _SCOPE.get().update({key: value for key, value in values.items() if value is not None})


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def record(
    response: dict[str, Any],
    model: str,
    *,
    context_limit: int | None = None,
    tool: str | None = None,
) -> None:
    """Record one provider invocation. Unknown fields stay NULL, never inferred from text."""
    from backend.storage import db

    scope = _SCOPE.get()
    try:
        with closing(db._connect()) as conn:
            conn.execute(
                """INSERT INTO token_usage_events
                (id,created_at,profile_id,session_id,model,tool,input_tokens,output_tokens,
                 cached_tokens,thinking_tokens,context_limit,source)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    uuid4().hex,
                    datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                    scope.get("profile_id"),
                    scope.get("session_id"),
                    str(response.get("model") or model),
                    tool or scope.get("tool") or "other",
                    _count(response.get("prompt_eval_count")),
                    _count(response.get("eval_count")),
                    None,
                    None,
                    _count(context_limit),
                    "ollama",
                ),
            )
            conn.commit()
    except Exception:
        # Telemetry must not turn a successful generation into a failed reply.
        LOGGER.warning("Could not persist provider token usage", exc_info=True)
