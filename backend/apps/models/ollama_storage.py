"""Inspect the shared Ollama manifest/blob store without moving or deleting weights."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from backend.core import config
from .ollama_client import _size_gb


def _file_modified_at(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    except OSError:
        return None


def _digest_blob_name(digest: str) -> str:
    return str(digest or "").replace(":", "-")


def _partial_blob_digest(filename: str) -> str | None:
    base = str(filename or "").split("-partial", 1)[0]
    if not base.startswith("sha256-"):
        return None
    return base.replace("sha256-", "sha256:", 1)


def _ollama_store_dirs() -> list[Path]:
    candidates = [
        getattr(getattr(config, "MODEL_PATHS", None), "ollama", None),
        config.OLLAMA_ENV.get("OLLAMA_MODELS") if isinstance(config.OLLAMA_ENV, dict) else None,
        Path.home() / ".ollama" / "models",
    ]
    result: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser().resolve()
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        result.append(path)
    return result


def _manifest_model_name(manifest_path: Path, store_dir: Path) -> str | None:
    try:
        rel = manifest_path.relative_to(store_dir / "manifests")
    except ValueError:
        return None
    parts = rel.parts
    if len(parts) < 4:
        return None

    namespace = parts[1]
    model_parts = parts[2:-1]
    tag = parts[-1]
    if not model_parts or not tag:
        return None
    if namespace == "library":
        return f"{'/'.join(model_parts)}:{tag}"
    return f"{namespace}/{'/'.join(model_parts)}:{tag}"


def _inspect_storage_manifests() -> tuple[dict[str, dict[str, Any]], dict[str, set[str]]]:
    storage_by_model: dict[str, dict[str, Any]] = {}
    digest_models: dict[str, set[str]] = {}

    for store_dir in _ollama_store_dirs():
        manifests_dir = store_dir / "manifests"
        blobs_dir = store_dir / "blobs"
        if not manifests_dir.exists():
            continue
        for manifest_path in manifests_dir.rglob("*"):
            if not manifest_path.is_file() or manifest_path.name.startswith("."):
                continue
            model_name = _manifest_model_name(manifest_path, store_dir)
            if not model_name:
                continue
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue

            blobs: list[dict[str, Any]] = []
            missing_blobs: list[str] = []
            total_size = 0
            descriptors = []
            config_descriptor = payload.get("config")
            if isinstance(config_descriptor, dict):
                descriptors.append(config_descriptor)
            layers = payload.get("layers")
            if isinstance(layers, list):
                descriptors.extend(item for item in layers if isinstance(item, dict))

            for descriptor in descriptors:
                digest = str(descriptor.get("digest") or "").strip()
                if not digest:
                    continue
                size = descriptor.get("size")
                if isinstance(size, (int, float)):
                    total_size += int(size)
                blob_path = blobs_dir / _digest_blob_name(digest)
                present = blob_path.exists()
                if not present:
                    missing_blobs.append(digest)
                blobs.append(
                    {
                        "digest": digest,
                        "size": size if isinstance(size, (int, float)) else None,
                        "size_gb": _size_gb(size),
                        "present": present,
                    }
                )
                digest_models.setdefault(digest, set()).add(model_name)

            complete = bool(blobs) and not missing_blobs
            store_entry = {
                "store_path": str(store_dir),
                "manifest_path": str(manifest_path),
                "complete": complete,
                "missing_blobs": missing_blobs,
                "size": total_size or None,
                "size_gb": _size_gb(total_size) if total_size else None,
                "modified_at": _file_modified_at(manifest_path),
            }
            current = storage_by_model.setdefault(
                model_name,
                {
                    "model": model_name,
                    "storage_present": False,
                    "storage_size": None,
                    "storage_size_gb": None,
                    "stores": [],
                },
            )
            current["stores"].append(store_entry)
            if complete:
                current["storage_present"] = True
            if total_size and (
                not current.get("storage_size")
                or total_size > int(current.get("storage_size") or 0)
            ):
                current["storage_size"] = total_size
                current["storage_size_gb"] = _size_gb(total_size)

    return storage_by_model, digest_models


def _list_partial_blobs(digest_models: dict[str, set[str]]) -> list[dict[str, Any]]:
    partials: list[dict[str, Any]] = []
    for store_dir in _ollama_store_dirs():
        blobs_dir = store_dir / "blobs"
        if not blobs_dir.exists():
            continue
        for path in blobs_dir.glob("*-partial*"):
            if not path.is_file():
                continue
            digest = _partial_blob_digest(path.name)
            try:
                size = path.stat().st_size
            except OSError:
                size = None
            partials.append(
                {
                    "path": str(path),
                    "filename": path.name,
                    "store_path": str(store_dir),
                    "digest": digest,
                    "size": size,
                    "size_gb": _size_gb(size),
                    "modified_at": _file_modified_at(path),
                    "model_candidates": sorted(digest_models.get(digest or "", set())),
                }
            )
    partials.sort(key=lambda item: int(item.get("size") or 0), reverse=True)
    return partials


def _partial_models_by_name(partials: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for partial in partials:
        candidates = partial.get("model_candidates")
        if not isinstance(candidates, list):
            continue
        for model_name in candidates:
            target = str(model_name or "").strip()
            if not target:
                continue
            entry = result.setdefault(
                target,
                {
                    "model": target,
                    "count": 0,
                    "size": 0,
                    "size_gb": 0,
                    "largest_blob": None,
                    "store_paths": [],
                },
            )
            size = int(partial.get("size") or 0)
            entry["count"] = int(entry.get("count") or 0) + 1
            entry["size"] = int(entry.get("size") or 0) + size
            entry["size_gb"] = _size_gb(entry["size"])
            if size > int((entry.get("largest_blob") or {}).get("size") or 0):
                entry["largest_blob"] = partial
            store_path = partial.get("store_path")
            if store_path and store_path not in entry["store_paths"]:
                entry["store_paths"].append(store_path)
    return result


def _public_storage_summary(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if not value:
        return None
    return {
        "model": value.get("model"),
        "storage_present": bool(value.get("storage_present")),
        "storage_size": value.get("storage_size"),
        "storage_size_gb": value.get("storage_size_gb"),
        "stores_count": len(value.get("stores") or []),
    }


def _public_partial_summary(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if not value:
        return None
    return {
        "model": value.get("model"),
        "count": int(value.get("count") or 0),
        "size": int(value.get("size") or 0),
        "size_gb": value.get("size_gb"),
    }


def _public_partial_blob(value: dict[str, Any]) -> dict[str, Any]:
    return {
        "size": value.get("size"),
        "size_gb": value.get("size_gb"),
        "modified_at": value.get("modified_at"),
        "model_candidates": list(value.get("model_candidates") or []),
    }
