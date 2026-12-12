from __future__ import annotations

import os
import signal
import sys
import tempfile
import threading
import time
import shutil
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException

from backend.apps.chat import tasks as chat_tasks
from backend.storage import db
from backend.schemas import DatabaseCleanupRequest, DatabaseResetRequest
from backend.security import ADMIN_TOKEN_HEADER, require_admin_token
from scripts.clean_artifacts import clean_artifacts
from backend.apps.asr import tasks as transcribe_tasks
from backend.apps.tts import service as tts_service
from backend.apps.rag import service as rag_service
from backend.apps.chat.services import attachment_storage
from backend.core import config
from backend.core.networking import detect_private_lan_ipv4

router = APIRouter()
_USER_ID = os.getuid() if hasattr(os, "getuid") else 0
_DEFAULT_RUNTIME_DIR = Path(tempfile.gettempdir()) / f"localCortex-{_USER_ID}"
RUNTIME_DIR = Path(os.getenv("LOCALCORTEX_RUNTIME_DIR", str(_DEFAULT_RUNTIME_DIR)))
BACKEND_PID_FILE = RUNTIME_DIR / "backend.pid"


def get_network_address_items() -> list[dict[str, object]]:
    if os.getenv("LOCALCORTEX_LAN_MODE", "0").strip() != "1":
        return []
    lan_ip = detect_private_lan_ipv4()
    if not lan_ip:
        return []
    try:
        port = int(os.getenv("LOCALCORTEX_PORT", "8000"))
    except ValueError:
        return []
    return [
        {
            "id": "lan",
            "provider_id": "lan",
            "label": "LAN",
            "url": f"http://{lan_ip}:{port}/ui/gui_html.html",
            "detail": "HTTP без TLS и общей авторизации.",
            "trusted": False,
            "copyable": True,
            "priority": 10,
            "security_note": "Любое устройство с доступом к порту может читать и изменять данные localCortex. Используйте только в доверенной локальной сети.",
        }
    ]


def _read_pid(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        pid = int(raw)
    except ValueError:
        return None
    return pid if pid > 1 else None


def _terminate_pid(pid: int) -> bool:
    try:
        os.kill(pid, signal.SIGTERM)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return False


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _shutdown_worker() -> None:
    time.sleep(0.45)

    chat_tasks.cancel_all_tasks()
    transcribe_tasks.cancel_all_tasks()
    tts_service.cancel_all_tasks()

    backend_pid = _read_pid(BACKEND_PID_FILE)
    if backend_pid:
        _terminate_pid(backend_pid)
    _safe_unlink(BACKEND_PID_FILE)

    time.sleep(0.35)
    _terminate_pid(os.getpid())


def _restart_backend_worker() -> None:
    time.sleep(0.45)

    chat_tasks.cancel_all_tasks()
    transcribe_tasks.cancel_all_tasks()
    tts_service.cancel_all_tasks()

    argv = [sys.executable, *sys.argv]
    try:
        os.execv(sys.executable, argv)
    except OSError:
        os._exit(1)


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/version")
def version():
    return {"service": "localCortex", "api_version": 1}


@router.post("/runtime/shutdown")
def shutdown_runtime(admin_token: str | None = Header(default=None, alias=ADMIN_TOKEN_HEADER)):
    require_admin_token(admin_token)
    worker = threading.Thread(target=_shutdown_worker, daemon=True)
    worker.start()
    return {"status": "accepted", "message": "Shutdown started"}


@router.post("/runtime/restart")
def restart_backend_runtime(
    admin_token: str | None = Header(default=None, alias=ADMIN_TOKEN_HEADER),
):
    require_admin_token(admin_token)
    worker = threading.Thread(target=_restart_backend_worker, daemon=True)
    worker.start()
    return {"status": "accepted", "message": "Backend restart started"}


@router.post("/database/cleanup")
def cleanup_database(
    req: DatabaseCleanupRequest,
    admin_token: str | None = Header(default=None, alias=ADMIN_TOKEN_HEADER),
):
    require_admin_token(req.admin_token or admin_token)
    database_result = db.cleanup_database_garbage(vacuum=req.vacuum)
    try:
        artifacts = clean_artifacts()
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {**database_result, "cleaned_artifacts": artifacts}


@router.post("/database/reset")
def reset_database(
    req: DatabaseResetRequest,
    admin_token: str | None = Header(default=None, alias=ADMIN_TOKEN_HEADER),
):
    require_admin_token(req.admin_token or admin_token)
    if req.confirm != "RESET_DATABASE":
        raise HTTPException(
            status_code=422,
            detail={
                "code": "database_reset_confirmation_required",
                "message": "Подтвердите полную очистку БД.",
            },
        )

    chat_tasks.cancel_all_tasks()
    transcribe_tasks.cancel_all_tasks()
    tts_service.cancel_all_tasks()

    for profile in db.list_profiles(include_inactive=True):
        profile_id = profile.get("id")
        if profile_id is not None:
            rag_service.delete_profile_source_dir(int(profile_id))

    attachment_storage.delete_all_attachments()
    _clear_runtime_artifact_dirs()
    _clear_tts_data()
    try:
        clean_artifacts()
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    result = db.reset_database(vacuum=req.vacuum)
    rag_service.ensure_profile_source_dir(int(result["default_profile_id"]))
    if req.delete_models:
        _delete_downloaded_models()
    return result


def _clear_directory_contents(path: Path, *, preserve_gitkeep: bool = False) -> None:
    path = path.expanduser()
    if path.is_symlink():
        raise HTTPException(status_code=500, detail=f"Refusing symlinked cleanup path: {path.name}")
    path = path.resolve()
    if path == Path(path.anchor) or not path.exists():
        return
    if path.is_symlink() or not path.is_dir():
        raise HTTPException(status_code=500, detail=f"Unsafe cleanup path: {path.name}")
    for child in path.iterdir():
        if preserve_gitkeep and child.name == ".gitkeep":
            continue
        if child.is_symlink() or child.is_file():
            child.unlink(missing_ok=True)
        elif child.is_dir():
            shutil.rmtree(child)


def _clear_runtime_artifact_dirs() -> None:
    for path in (chat_tasks.TASKS_DIR, transcribe_tasks.TASKS_DIR):
        _clear_directory_contents(Path(path))


def _clear_tts_data() -> None:
    for path in (config.TTS_OUTPUT_DIR, config.TTS_HISTORY_DIR, config.TTS_TEMP_DIR):
        _clear_directory_contents(Path(path))


def _delete_downloaded_models() -> None:
    paths = config.MODEL_PATHS
    candidates = (
        paths.base,
        paths.ollama,
        paths.whisper,
        paths.whisper_cpp,
        paths.hf_cache,
        paths.ctranslate2_cache,
        paths.tts,
        paths.piper,
    )
    # Remove nested model directories once, and keep the tracked root marker.
    roots: list[Path] = []
    for candidate in candidates:
        resolved = Path(candidate).expanduser().resolve()
        if resolved == Path(resolved.anchor):
            raise HTTPException(status_code=500, detail="Refusing to clear filesystem root.")
        if any(resolved == parent or parent in resolved.parents for parent in roots):
            continue
        roots = [parent for parent in roots if parent not in resolved.parents]
        roots.append(resolved)
    for root in roots:
        _clear_directory_contents(root, preserve_gitkeep=root == paths.base.resolve())
    paths.ensure()
