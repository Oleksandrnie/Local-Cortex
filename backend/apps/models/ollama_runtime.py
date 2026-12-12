"""Discover installed/active Ollama models and provider-declared capabilities."""

from __future__ import annotations

import json
import re
import subprocess
from typing import Any
from urllib.request import Request
from fastapi import HTTPException
from backend.core import config
from backend.services.http_client import http_urlopen as urlopen
from .ollama_client import _native_ollama_base_url, _size_gb

OLLAMA_API_SHOW_TIMEOUT_SECONDS = 5
THINKING_VALUE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def _normalize_capabilities(value: Any) -> list[str]:
    if isinstance(value, str):
        raw_items = re.split(r"[\s,]+", value)
    elif isinstance(value, (list, tuple, set)):
        raw_items = value
    else:
        raw_items = []
    aliases = {"image": "vision", "images": "vision"}
    result: list[str] = []
    for item in raw_items:
        normalized = str(item or "").strip().lower().replace("-", "_")
        normalized = aliases.get(normalized, normalized)
        if normalized and normalized not in result:
            result.append(normalized)
    return result


def _normalize_thinking(value: Any) -> dict[str, Any] | None:
    """Keep only a bounded provider-declared control; absent is not unsupported."""
    if not isinstance(value, dict):
        return None
    raw_values = value.get("values")
    if not isinstance(raw_values, list) or not 1 <= len(raw_values) <= 32:
        return None

    def valid(item: Any) -> bool:
        return isinstance(item, bool) or (
            isinstance(item, str) and bool(THINKING_VALUE_RE.fullmatch(item))
        )

    if not all(valid(item) for item in raw_values):
        return None
    values: list[bool | str] = []
    for item in raw_values:
        if item not in values:
            values.append(item)
    default = value.get("default")
    if not valid(default) or default not in values:
        default = None
    return {"values": values, "default": default}


def _show_json_details(payload: dict[str, Any]) -> dict[str, Any]:
    raw_details = payload.get("details") if isinstance(payload.get("details"), dict) else {}
    model_info = payload.get("model_info") if isinstance(payload.get("model_info"), dict) else {}
    details: dict[str, Any] = {}

    architecture = str(
        raw_details.get("family") or model_info.get("general.architecture") or ""
    ).strip()
    parameters = str(raw_details.get("parameter_size") or "").strip()
    quantization = str(raw_details.get("quantization_level") or "").strip()
    if architecture:
        details["architecture"] = architecture
    if parameters:
        details["parameters"] = parameters
    if quantization:
        details["quantization"] = quantization

    context_length = next(
        (
            value
            for key, value in model_info.items()
            if str(key).endswith(".context_length") and isinstance(value, (int, float, str))
        ),
        None,
    )
    if context_length is not None:
        details["context_length"] = str(context_length)

    families = raw_details.get("families")
    if isinstance(families, list):
        normalized_families = [str(item).strip() for item in families if str(item or "").strip()]
        if normalized_families:
            details["families"] = normalized_families

    capabilities = _normalize_capabilities(
        payload.get("capabilities") or raw_details.get("capabilities")
    )
    if capabilities:
        details["capabilities"] = capabilities
        details["capabilities_confirmed"] = True
    thinking = _normalize_thinking(payload.get("thinking"))
    if thinking is None and "thinking" not in payload:
        # Native Ollama /api/show exposes capabilities + template, not a
        # thinking.values descriptor. A template that explicitly branches on
        # .IsThinkSet/.Think confirms a boolean control without model-name
        # guessing. Older qwen3-architecture templates only expose IsThinkSet;
        # their hybrid boolean contract is the same. Unknown templates stay unknown.
        template = payload.get("template")
        if (
            "thinking" in capabilities
            and isinstance(template, str)
            and re.search(r"\.IsThinkSet\b", template)
            and (re.search(r"\.Think\b", template) or architecture.casefold() == "qwen3")
        ):
            thinking = {"values": [True, False], "default": None}
    if thinking is not None:
        details["thinking"] = thinking
    return details


def _show_plain_details(stdout: str) -> dict[str, Any]:
    details: dict[str, Any] = {}
    in_capabilities = False
    capabilities: list[str] = []
    for line in (stdout or "").splitlines():
        stripped = line.strip()
        if not stripped:
            in_capabilities = False
            continue
        if stripped.lower() == "capabilities":
            in_capabilities = True
            continue
        if in_capabilities:
            normalized = _normalize_capabilities(stripped)
            if len(normalized) == 1:
                capability = normalized[0]
                if capability not in capabilities:
                    capabilities.append(capability)
                continue
            in_capabilities = False
        key, _, value = stripped.partition(" ")
        normalized_key = key.strip().lower().replace(" ", "_")
        clean_value = value.strip()
        if normalized_key in {"architecture", "parameters", "quantization"} and clean_value:
            details[normalized_key] = clean_value
        elif stripped.startswith("context length"):
            details["context_length"] = stripped.removeprefix("context length").strip()
        elif stripped.startswith("embedding length"):
            details["embedding_length"] = stripped.removeprefix("embedding length").strip()
    if capabilities:
        details["capabilities"] = capabilities
        details["capabilities_confirmed"] = True
    return details


def _show_model_details(model_name: str) -> dict[str, Any]:
    target = str(model_name or "").strip()
    if not target:
        return {}
    try:
        request = Request(
            f"{_native_ollama_base_url()}/api/show",
            data=json.dumps({"model": target}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=OLLAMA_API_SHOW_TIMEOUT_SECONDS) as response:
            payload = json.load(response)
        if isinstance(payload, dict) and not payload.get("error"):
            return _show_json_details(payload)
    except (OSError, ValueError):
        # Older/unreachable native endpoints retain the existing CLI discovery.
        pass
    command = ["ollama", "show", target, "--json"]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
            env=config.OLLAMA_ENV,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return {}
    if result.returncode == 0:
        try:
            payload = json.loads(result.stdout or "{}")
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            return _show_json_details(payload)

    error_text = str(result.stderr or result.stdout or "").lower()
    if (
        result.returncode != 0
        and "unknown flag" not in error_text
        and "unknown shorthand" not in error_text
    ):
        return {}
    try:
        plain = subprocess.run(
            ["ollama", "show", target],
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
            env=config.OLLAMA_ENV,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return {}
    if plain.returncode != 0:
        return {}
    return _show_plain_details(plain.stdout or "")


def _list_active_models() -> list[dict[str, Any]]:
    try:
        result = subprocess.run(
            ["ollama", "ps"],
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
            env=config.OLLAMA_ENV,
        )
    except FileNotFoundError as exc:  # pragma: no cover - зависит от окружения
        raise HTTPException(
            status_code=500, detail="Ollama не установлена или недоступна."
        ) from exc
    except subprocess.SubprocessError as exc:  # pragma: no cover - зависит от окружения
        raise HTTPException(status_code=500, detail="Ошибка обращения к Ollama.") from exc

    if result.returncode != 0:
        msg = (
            result.stderr or result.stdout or "не удалось получить список активных моделей"
        ).strip()
        raise HTTPException(status_code=500, detail={"code": "ollama_ps_failed", "message": msg})

    active: list[dict[str, Any]] = []
    for line in (result.stdout or "").splitlines():
        raw = line.strip()
        if not raw or raw.lower().startswith("name "):
            continue
        parts = raw.split()
        if not parts:
            continue
        active.append(
            {
                "name": parts[0],
                "id": parts[1] if len(parts) > 1 else None,
                "size_label": " ".join(parts[2:4]) if len(parts) > 3 else None,
                "processor": parts[4] if len(parts) > 4 else None,
                "context": parts[5] if len(parts) > 5 else None,
                "until": " ".join(parts[6:]) if len(parts) > 6 else None,
            }
        )
    return active


def _list_local_models() -> list[dict[str, Any]]:
    cmd_json = ["ollama", "list", "--json"]
    try:
        result = subprocess.run(
            cmd_json,
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
            env=config.OLLAMA_ENV,
        )
    except FileNotFoundError as exc:  # pragma: no cover - зависит от окружения
        raise HTTPException(
            status_code=500, detail="Ollama не установлена или недоступна."
        ) from exc
    except subprocess.SubprocessError as exc:  # pragma: no cover - зависит от окружения
        raise HTTPException(status_code=500, detail="Ошибка обращения к Ollama.") from exc

    stdout = result.stdout or ""
    stderr = (result.stderr or "").strip()
    fallback_plain = result.returncode != 0 and "unknown flag: --json" in stderr.lower()

    lines: list[str] = []
    if not fallback_plain:
        if result.returncode != 0:
            msg = stderr or "не удалось получить список моделей"
            raise HTTPException(
                status_code=500, detail={"code": "ollama_list_failed", "message": msg}
            )
        lines = stdout.splitlines()
    else:
        try:
            plain = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                check=False,
                timeout=20,
                env=config.OLLAMA_ENV,
            )
        except Exception as exc:  # pragma: no cover - зависит от окружения
            raise HTTPException(
                status_code=500, detail={"code": "ollama_list_failed", "message": str(exc)}
            ) from exc
        if plain.returncode != 0:
            msg = (plain.stderr or plain.stdout or "не удалось получить список моделей").strip()
            raise HTTPException(
                status_code=500, detail={"code": "ollama_list_failed", "message": msg}
            )
        lines = (plain.stdout or "").splitlines()
        lines = [line for line in lines if line.strip() and not line.lower().startswith("name ")]

    models: list[dict[str, Any]] = []
    for line in lines:
        raw = line.strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
            name = (payload.get("model") or payload.get("name") or "").strip()
            size = payload.get("size")
            modified_at = payload.get("modified_at")
            digest = payload.get("digest") or payload.get("id")
            size_label = None
            details = payload.get("details") if isinstance(payload.get("details"), dict) else {}
        except json.JSONDecodeError:
            parts = raw.split()
            if not parts:
                continue
            name = parts[0]
            size = None
            modified_at = None
            digest = parts[1] if len(parts) > 1 else None
            size_label = " ".join(parts[2:4]) if len(parts) > 3 else None
            modified_at = " ".join(parts[4:]) if len(parts) > 4 else None
            details = {}
        if not name:
            continue
        runtime_details = _show_model_details(name)
        if runtime_details:
            details = {**details, **runtime_details}
        # Only /show declares this control; never publish unvalidated list data.
        details.pop("thinking", None)
        thinking = _normalize_thinking(runtime_details.get("thinking"))
        if thinking is not None:
            details["thinking"] = thinking
        capabilities = _normalize_capabilities(details.get("capabilities"))
        models.append(
            {
                "name": name,
                "id": digest,
                "digest": digest,
                "size": size,
                "size_gb": _size_gb(size),
                "size_label": size_label,
                "modified_at": modified_at,
                "installed": True,
                "runtime_installed": True,
                "details": details,
                "capabilities": capabilities,
                "capabilities_confirmed": bool(
                    details.get("capabilities_confirmed") and capabilities
                ),
                "thinking": thinking,
            }
        )
    return models


def is_model_installed(model_name: str) -> bool:
    target = (model_name or "").strip()
    if not target:
        return False
    return any(item.get("name") == target for item in _list_local_models())


def delete_model(model_name: str) -> dict[str, Any]:
    target = (model_name or "").strip()
    if not target:
        raise HTTPException(
            status_code=422, detail={"code": "model_required", "message": "Укажите модель"}
        )

    try:
        result = subprocess.run(
            ["ollama", "rm", target],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
            env=config.OLLAMA_ENV,
        )
    except FileNotFoundError as exc:  # pragma: no cover - зависит от окружения
        raise HTTPException(
            status_code=500, detail="Ollama не установлена или недоступна."
        ) from exc
    except subprocess.SubprocessError as exc:  # pragma: no cover - зависит от окружения
        raise HTTPException(status_code=500, detail="Ошибка удаления модели через Ollama") from exc

    if result.returncode != 0:
        msg = (result.stderr or result.stdout or "Не удалось удалить модель").strip()
        raise HTTPException(status_code=500, detail={"code": "ollama_rm_failed", "message": msg})

    return {"deleted": target}
