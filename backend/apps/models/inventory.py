"""Compose model catalogs with runtime, shared storage and download state."""

from __future__ import annotations

import logging
from typing import Any
from fastapi import HTTPException
from backend.core import config
from . import downloads as model_downloads
from . import ollama_runtime, ollama_storage

LOGGER = logging.getLogger(__name__)


def _status_label(state: str) -> str:
    return {
        "active": "Активна",
        "installed": "Установлена",
        "downloading": "Загружается",
        "partial": "Недокачана",
        "configured": "Настроена, но не установлена",
        "missing": "Отсутствует",
    }.get(state, state)


def list_models() -> dict[str, Any]:
    error = None
    try:
        installed = ollama_runtime._list_local_models()
    except HTTPException as exc:
        installed = []
        error = exc.detail
        LOGGER.warning("Оllama list failed: %s", exc.detail)
    active_error = None
    try:
        active = ollama_runtime._list_active_models()
    except HTTPException as exc:
        active = []
        active_error = exc.detail
        LOGGER.warning("Оllama ps failed: %s", exc.detail)

    downloads = model_downloads._pull_statuses()
    storage_by_model, digest_models = ollama_storage._inspect_storage_manifests()
    partial_blobs = ollama_storage._list_partial_blobs(digest_models)
    partial_by_model = ollama_storage._partial_models_by_name(partial_blobs)

    active_names = {item.get("name") for item in active if item.get("name")}
    installed_by_name = {item.get("name"): item for item in installed if item.get("name")}
    installed_names = set(installed_by_name)
    configured_ids = {
        item.get("id")
        for item in [
            *config.MODEL_CATALOG,
            *getattr(config, "VISION_MODEL_CATALOG", []),
            *getattr(config, "UTILITY_MODEL_CATALOG", []),
        ]
        if item.get("id")
    }
    download_by_model = {
        item.get("model"): item
        for item in downloads
        if item.get("model") and item.get("state") in {"pending", "running", "paused"}
    }

    for item in installed:
        name = item.get("name")
        if not name:
            continue
        item["configured"] = name in configured_ids
        item["active"] = name in active_names
        item["downloading"] = name in download_by_model
        item["partial"] = name in partial_by_model and name not in installed_names
        item["partial_blob_found"] = name in partial_by_model
        item["missing"] = False
        item["not_installed"] = False
        item["state"] = "active" if item["active"] else "installed"
        item["status"] = item["state"]
        item["status_label"] = _status_label(item["state"])
        if storage_by_model.get(name):
            item["storage"] = ollama_storage._public_storage_summary(storage_by_model[name])

    def _catalog_item(item: dict[str, Any]) -> dict[str, Any]:
        model_id = str(item.get("id") or "").strip()
        installed_info = installed_by_name.get(model_id)
        download_info = download_by_model.get(model_id)
        partial_info = partial_by_model.get(model_id)
        storage_info = storage_by_model.get(model_id)
        runtime_installed = bool(installed_info)
        declared_capabilities = ollama_runtime._normalize_capabilities(item.get("capabilities"))
        runtime_capabilities = ollama_runtime._normalize_capabilities(
            (installed_info or {}).get("capabilities")
        )
        active_now = model_id in active_names
        downloading_now = bool(
            download_info and download_info.get("state") in {"pending", "running", "paused"}
        )
        partial_now = bool(partial_info and not runtime_installed)

        if downloading_now:
            state = "downloading"
        elif active_now:
            state = "active"
        elif runtime_installed:
            state = "installed"
        elif partial_now:
            state = "partial"
        else:
            state = "configured"

        return {
            **item,
            "name": model_id,
            "label": item.get("title"),
            "configured": True,
            "installed": runtime_installed,
            "runtime_installed": runtime_installed,
            "active": active_now,
            "downloading": downloading_now,
            "partial": partial_now,
            "partial_blob_found": bool(partial_info),
            "missing": not runtime_installed,
            "not_installed": not runtime_installed,
            "selected": False,
            "state": state,
            "status": state,
            "status_label": _status_label(state),
            "runtime": installed_info,
            "declared_capabilities": declared_capabilities,
            "capabilities": runtime_capabilities or declared_capabilities,
            "capabilities_confirmed": bool(
                installed_info
                and installed_info.get("capabilities_confirmed")
                and runtime_capabilities
            ),
            "thinking": ollama_runtime._normalize_thinking((installed_info or {}).get("thinking")),
            "download": download_info,
            "partial_info": ollama_storage._public_partial_summary(partial_info),
            "storage": ollama_storage._public_storage_summary(storage_info),
        }

    catalog = [_catalog_item(item) for item in config.MODEL_CATALOG]
    vision_catalog = [_catalog_item(item) for item in getattr(config, "VISION_MODEL_CATALOG", [])]
    utility = [_catalog_item(item) for item in getattr(config, "UTILITY_MODEL_CATALOG", [])]
    return {
        "installed": installed,
        "models": [item.get("name") for item in installed if item.get("name")],
        "active": active,
        "catalog": catalog,
        "vision_catalog": vision_catalog,
        "utility": utility,
        "recommended": catalog,
        "downloads": downloads,
        "partial_blobs": [ollama_storage._public_partial_blob(item) for item in partial_blobs],
        "storage_models": [
            summary
            for item in storage_by_model.values()
            if (summary := ollama_storage._public_storage_summary(item)) is not None
        ],
        "diagnostics": {
            "runtime_installed_count": len(installed_names),
            "active_count": len(active_names),
            "configured_count": len(configured_ids),
            "partial_blob_count": len(partial_blobs),
            "storage_model_count": len(storage_by_model),
            "runtime_available": not bool(active_error),
        },
        "error": "model_runtime_unavailable" if error else None,
    }
