"""Shared Ollama endpoint and CLI access; all model types use one provider store."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from backend.core import config


def _size_gb(size: Any) -> float | None:
    if not isinstance(size, (int, float)):
        return None
    return round(float(size) / (1024**3), 2)


def _native_ollama_base_url() -> str:
    """Return the native Ollama API base for an OpenAI-compatible base URL."""
    base = str(config.SETTINGS.base_url or "http://localhost:11434/v1").strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    return base or "http://localhost:11434"


def _redact_ollama_endpoint(endpoint: str) -> str:
    """Avoid writing credentials from a custom endpoint into application logs."""
    try:
        parsed = urlsplit(endpoint)
    except ValueError:
        return "<invalid Ollama endpoint>"
    if not parsed.scheme or not parsed.hostname:
        return "<invalid Ollama endpoint>"
    host = parsed.hostname
    if parsed.port:
        host = f"{host}:{parsed.port}"
    return urlunsplit((parsed.scheme, host, parsed.path, "", ""))


def _ollama_cli_info() -> dict[str, str | None]:
    """Resolve the CLI actually visible to this backend without making it required."""
    cli_path = shutil.which("ollama")
    if not cli_path:
        return {"path": None, "version": None, "error": "not found in PATH"}
    try:
        result = subprocess.run(
            [cli_path, "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
            env=config.OLLAMA_ENV,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"path": cli_path, "version": None, "error": str(exc)}
    if result.returncode != 0:
        return {
            "path": cli_path,
            "version": None,
            "error": (result.stderr or result.stdout or f"exit {result.returncode}").strip(),
        }
    return {
        "path": cli_path,
        "version": (result.stdout or result.stderr or "").strip(),
        "error": None,
    }
