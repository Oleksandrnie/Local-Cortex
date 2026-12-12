"""Canonical source and runtime paths; importing this module never moves data."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

# Shared by the API and spawned workers; never exposed in settings or logs.
MCP_RUNTIME_ID = os.environ.setdefault("_LOCALCORTEX_MCP_RUNTIME_ID", secrets.token_hex(32))

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def resolve_path(raw: str | None, fallback: Path) -> Path:
    path = Path(raw).expanduser() if raw else fallback.expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


UI_DIR = PROJECT_ROOT / "frontend"
PROMPTS_DIR = PROJECT_ROOT / "backend" / "prompts"
DATA_DIR = resolve_path(os.getenv("LOCALCORTEX_DATA_DIR"), PROJECT_ROOT / "data")
LOG_DIR = resolve_path(os.getenv("LOCALCORTEX_LOG_DIR"), PROJECT_ROOT / ".temporary" / "logs")
DB_PATH = resolve_path(os.getenv("LOCALCORTEX_DB_PATH"), DATA_DIR / "db" / "localcortex.db")
RAG_SOURCE_DIR = resolve_path(os.getenv("LOCALCORTEX_RAG_SOURCE_DIR"), DATA_DIR / "rag_sources")
