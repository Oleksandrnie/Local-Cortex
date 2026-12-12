"""Manage shared Ollama download tasks for LLM, vision and embedding models."""

from __future__ import annotations

import json
import logging
import re
import signal
import subprocess
import threading
import time
import uuid
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request
from fastapi import HTTPException
from backend.core import config
from backend.services.http_client import http_urlopen as urlopen
from .ollama_client import _native_ollama_base_url, _redact_ollama_endpoint, _ollama_cli_info

LOGGER = logging.getLogger(__name__)
MODEL_PULLS: dict[str, dict[str, Any]] = {}
MODEL_PULL_PROCS: dict[str, subprocess.Popen] = {}
MODEL_PULL_STREAMS: dict[str, Any] = {}
MODEL_PULL_CANCEL_EVENTS: dict[str, threading.Event] = {}
MODEL_PULL_LOCK = threading.Lock()
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
PULL_LOG_TAIL_LIMIT = 80
OLLAMA_API_PULL_TIMEOUT_SECONDS = 15
OLLAMA_MODEL_REF_RE = re.compile(
    r"(?:[A-Za-z0-9][A-Za-z0-9._-]*(?::[0-9]+)?/)*"
    r"[A-Za-z0-9][A-Za-z0-9._-]*(?::[A-Za-z0-9_][A-Za-z0-9._-]*)?"
)


def validate_pull_model_ref(model: str) -> str:
    """Accept registry references only, never commands or CLI options."""
    if not isinstance(model, str) or len(model) > 200 or not OLLAMA_MODEL_REF_RE.fullmatch(model):
        raise HTTPException(
            status_code=422,
            detail={
                "code": "invalid_ollama_model_ref",
                "message": "Укажите корректное имя модели Ollama (до 200 символов), без команд, пробелов и shell-синтаксиса.",
            },
        )
    return model


def _normalize_pull_error_message(candidate: Any) -> str:
    text = ANSI_ESCAPE_RE.sub("", str(candidate or ""))
    text = text.replace("\r", "\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    progress_prefixes = (
        "pulling ",
        "verifying ",
        "writing manifest",
        "removing any unused layers",
        "success",
    )
    noise_markers = (" MB/", " GB/", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇")

    for line in reversed(lines):
        lowered = line.lower()
        if lowered in {"error", "failed"}:
            continue
        if lowered.startswith(progress_prefixes):
            continue
        if any(marker in line for marker in noise_markers):
            continue
        while lowered.startswith("error:"):
            line = line.split(":", 1)[1].strip()
            lowered = line.lower()
        if not line:
            continue

        network_markers = (
            "dial tcp",
            "connection refused",
            "connection reset",
            "context deadline exceeded",
            "tls handshake timeout",
            "i/o timeout",
            "no such host",
            "network is unreachable",
            "temporary failure",
            "unexpected eof",
            "service unavailable",
            "lookup ",
        )
        if any(marker in lowered for marker in network_markers):
            return f"Сетевая ошибка Ollama: {line}"
        return line
    return ""


def _extract_pull_error_message(*candidates: Any) -> str:
    for candidate in candidates:
        text = _normalize_pull_error_message(candidate)
        if not text:
            continue
        return text
    return ""


def _public_pull_status(data: dict[str, Any]) -> dict[str, Any]:
    copy = dict(data)
    copy.pop("_last_completed", None)
    copy.pop("_last_ts", None)
    copy.pop("output_tail", None)
    return copy


def _append_pull_output(task_id: str, line: str) -> None:
    clean = ANSI_ESCAPE_RE.sub("", str(line or "")).replace("\r", "\n").strip()
    if not clean:
        return
    with MODEL_PULL_LOCK:
        entry = MODEL_PULLS.get(task_id)
        if not entry:
            return
        tail = list(entry.get("output_tail") or [])
        tail.append(clean)
        entry["output_tail"] = tail[-PULL_LOG_TAIL_LIMIT:]


def _pull_statuses() -> list[dict[str, Any]]:
    with MODEL_PULL_LOCK:
        return [_public_pull_status(item) for item in MODEL_PULLS.values()]


def _update_pull(task_id: str, **fields: Any) -> None:
    with MODEL_PULL_LOCK:
        if task_id not in MODEL_PULLS:
            return
        MODEL_PULLS[task_id].update(fields)
        if fields.get("state") == "canceled":
            MODEL_PULL_PROCS.pop(task_id, None)


def _update_pull_progress(
    task_id: str, payload: dict[str, Any], progress: dict[str, float]
) -> None:
    """Apply one streamed `/api/pull` progress event to a download task."""
    status_text = str(payload.get("status") or payload.get("digest") or "").strip()
    error_text = str(payload.get("error") or payload.get("message") or "").strip()
    total = payload.get("total")
    completed = payload.get("completed")
    fields: dict[str, Any] = {
        "state": "running",
        "message": status_text or error_text or "Загрузка модели…",
    }
    if isinstance(total, (int, float)) and isinstance(completed, (int, float)) and total > 0:
        now = time.time()
        previous_completed = progress["completed"]
        delta_bytes = completed - previous_completed
        delta_time = max(now - progress["timestamp"], 1e-3)
        speed_mbps = None
        eta_seconds = None
        if delta_bytes > 0:
            bytes_per_second = delta_bytes / delta_time
            speed_mbps = round(bytes_per_second / (1024 * 1024), 2)
            eta_seconds = (
                round((total - completed) / bytes_per_second) if bytes_per_second else None
            )
        progress["completed"] = float(completed)
        progress["timestamp"] = now
        fields.update(
            completed=completed,
            total=total,
            percent=round(100 * completed / total, 2),
            speed_mbps=speed_mbps,
            eta_seconds=eta_seconds,
            _last_completed=completed,
            _last_ts=now,
        )
    _update_pull(task_id, **fields)


def _pull_was_canceled(task_id: str) -> bool:
    with MODEL_PULL_LOCK:
        entry = MODEL_PULLS.get(task_id, {})
        cancel_event = MODEL_PULL_CANCEL_EVENTS.get(task_id)
    return entry.get("state") == "canceled" or bool(cancel_event and cancel_event.is_set())


def _run_api_model_pull(task_id: str, model: str) -> bool:
    """Run a native Ollama `/api/pull` stream. Return False only when CLI fallback is safe."""
    endpoint = f"{_native_ollama_base_url()}/api/pull"
    body = json.dumps({"name": model, "stream": True}).encode("utf-8")
    request = Request(
        endpoint, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    _update_pull(
        task_id,
        transport="api",
        command="POST /api/pull",
        endpoint=_redact_ollama_endpoint(endpoint),
    )
    LOGGER.info(
        "Ollama pull task %s using HTTP API POST %s", task_id, _redact_ollama_endpoint(endpoint)
    )

    try:
        response = urlopen(request, timeout=OLLAMA_API_PULL_TIMEOUT_SECONDS)
    except HTTPError as exc:
        body_text = exc.read().decode("utf-8", errors="replace")
        message = _extract_pull_error_message(body_text, str(exc)) or f"Ollama API error {exc.code}"
        LOGGER.error("Ollama pull API request failed (%s): %s", exc.code, message)
        if exc.code in {404, 405, 501}:
            return False
        _update_pull(
            task_id,
            state="error",
            message=message,
            reason=message,
            finished_at=time.time(),
            stderr=body_text,
        )
        return True
    except (URLError, OSError) as exc:
        LOGGER.warning(
            "Ollama pull API is unavailable at %s: %s", _redact_ollama_endpoint(endpoint), exc
        )
        return False

    progress = {"completed": 0.0, "timestamp": time.time()}
    last_error = ""
    try:
        with MODEL_PULL_LOCK:
            MODEL_PULL_STREAMS[task_id] = response
        for raw_line in response:
            if _pull_was_canceled(task_id):
                break
            line = (
                raw_line.decode("utf-8", errors="replace").strip()
                if isinstance(raw_line, bytes)
                else str(raw_line).strip()
            )
            if not line:
                continue
            _append_pull_output(task_id, line)
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                last_error = line
                continue
            if not isinstance(payload, dict):
                last_error = line
                continue
            if payload.get("error"):
                last_error = str(payload["error"])
                break
            _update_pull_progress(task_id, payload, progress)
    except (HTTPError, URLError, OSError) as exc:
        if not _pull_was_canceled(task_id):
            last_error = str(exc)
            LOGGER.error("Ollama pull API stream failed: %s", exc)
    finally:
        try:
            response.close()
        except OSError:
            pass
        with MODEL_PULL_LOCK:
            MODEL_PULL_STREAMS.pop(task_id, None)

    finished = time.time()
    if _pull_was_canceled(task_id):
        _update_pull(
            task_id, state="canceled", message="Остановлено пользователем", finished_at=finished
        )
        return True
    if last_error:
        message = (
            _extract_pull_error_message(last_error) or "Не удалось скачать модель через Ollama API."
        )
        LOGGER.error("Ollama pull API error: %s", message)
        _update_pull(
            task_id,
            state="error",
            message=message,
            reason=message,
            finished_at=finished,
            stderr=last_error,
        )
        return True
    _update_pull(task_id, state="completed", message="Готово", finished_at=finished)
    return True


def _run_cli_model_pull(task_id: str, model: str, cli_path: str) -> None:
    """Compatible fallback for servers without `/api/pull`; never pass unsupported `--json`."""
    command = [cli_path, "pull", model]
    _update_pull(task_id, transport="cli", command=" ".join(command))
    LOGGER.info("Ollama pull task %s using CLI command: %s", task_id, " ".join(command))
    last_output_line = ""
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=config.OLLAMA_ENV,
        )
        with MODEL_PULL_LOCK:
            MODEL_PULL_PROCS[task_id] = process
        stdout, stderr = process.communicate()
        combined_lines = [
            line.strip() for line in f"{stdout}\n{stderr}".splitlines() if line.strip()
        ]
        for line in combined_lines[-PULL_LOG_TAIL_LIMIT:]:
            _append_pull_output(task_id, line)
        last_output_line = combined_lines[-1] if combined_lines else ""
    except FileNotFoundError:
        _update_pull(
            task_id, state="error", message="Ollama не установлена", finished_at=time.time()
        )
        return
    except (OSError, subprocess.SubprocessError) as exc:
        message = str(exc)
        LOGGER.error("Ollama CLI pull failed before completion: %s", message)
        _update_pull(
            task_id,
            state="error",
            message=message,
            reason=message,
            finished_at=time.time(),
            stderr=message,
        )
        return
    finally:
        with MODEL_PULL_LOCK:
            MODEL_PULL_PROCS.pop(task_id, None)

    finished = time.time()
    if _pull_was_canceled(task_id):
        _update_pull(
            task_id, state="canceled", message="Остановлено пользователем", finished_at=finished
        )
    elif process.returncode == 0:
        _update_pull(task_id, state="completed", message="Готово", finished_at=finished)
    else:
        message = (
            _extract_pull_error_message(last_output_line)
            or "Не удалось скачать модель через Ollama CLI."
        )
        stderr_text = (stderr or "").strip()
        LOGGER.error(
            "Ollama CLI pull failed (exit %s): %s; stderr: %s",
            process.returncode,
            message,
            stderr_text,
        )
        _update_pull(
            task_id,
            state="error",
            message=message,
            reason=message,
            finished_at=finished,
            stderr=stderr_text,
        )


def _run_model_pull(task_id: str, model: str) -> None:
    start_ts = time.time()
    cli_info = _ollama_cli_info()
    _update_pull(
        task_id,
        state="running",
        started_at=start_ts,
        cli_path=cli_info["path"],
        cli_version=cli_info["version"],
    )
    LOGGER.info(
        "Ollama pull task %s: cli_path=%s cli_version=%s endpoint=%s",
        task_id,
        cli_info["path"] or "<not found>",
        cli_info["version"] or cli_info["error"] or "<unknown>",
        _redact_ollama_endpoint(_native_ollama_base_url()),
    )
    if _pull_was_canceled(task_id):
        _update_pull(
            task_id, state="canceled", message="Остановлено пользователем", finished_at=time.time()
        )
        return
    api_handled = _run_api_model_pull(task_id, model)
    if not api_handled:
        cli_path = cli_info["path"]
        if cli_path:
            _run_cli_model_pull(task_id, model, cli_path)
        else:
            message = "Ollama API недоступен, а бинарник Ollama не найден в PATH."
            _update_pull(
                task_id, state="error", message=message, reason=message, finished_at=time.time()
            )
    with MODEL_PULL_LOCK:
        if task_id in MODEL_PULLS:
            MODEL_PULLS[task_id]["finished_at"] = (
                MODEL_PULLS[task_id].get("finished_at") or time.time()
            )
        MODEL_PULL_CANCEL_EVENTS.pop(task_id, None)


def start_model_pull(model: str) -> dict[str, Any]:
    validate_pull_model_ref(model)
    task_id = uuid.uuid4().hex
    entry = {
        "task_id": task_id,
        "model": model,
        "state": "pending",
        "message": "Запуск загрузки…",
        "started_at": None,
        "finished_at": None,
        "completed": None,
        "total": None,
        "output_tail": [],
        "transport": None,
    }
    with MODEL_PULL_LOCK:
        active = next(
            (
                item
                for item in MODEL_PULLS.values()
                if item.get("model") == model and item.get("state") in {"pending", "running"}
            ),
            None,
        )
        if active:
            return _public_pull_status(active)
        MODEL_PULLS[task_id] = entry
        MODEL_PULL_CANCEL_EVENTS[task_id] = threading.Event()

    thread = threading.Thread(target=_run_model_pull, args=(task_id, model), daemon=True)
    thread.start()
    return _public_pull_status(entry)


def cancel_model_pull(task_id: str) -> dict[str, Any]:
    with MODEL_PULL_LOCK:
        entry = MODEL_PULLS.get(task_id)
        process = MODEL_PULL_PROCS.get(task_id)
        stream = MODEL_PULL_STREAMS.get(task_id)
        cancel_event = MODEL_PULL_CANCEL_EVENTS.get(task_id)
    if not entry:
        raise HTTPException(status_code=404, detail="task_not_found")
    if entry.get("state") in {"completed", "error", "canceled"}:
        return _public_pull_status(entry)

    _update_pull(
        task_id, state="canceled", message="Остановлено пользователем", finished_at=time.time()
    )
    if cancel_event:
        cancel_event.set()
    if stream:
        try:
            stream.close()
        except OSError:
            pass
    if process and process.poll() is None:
        try:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        finally:
            with MODEL_PULL_LOCK:
                MODEL_PULL_PROCS.pop(task_id, None)

    return _public_pull_status(MODEL_PULLS[task_id])


def pause_model_pull(task_id: str) -> dict[str, Any]:
    with MODEL_PULL_LOCK:
        entry = MODEL_PULLS.get(task_id)
        process = MODEL_PULL_PROCS.get(task_id)
    if not entry:
        raise HTTPException(status_code=404, detail="task_not_found")
    if entry.get("transport") == "api":
        raise HTTPException(
            status_code=409,
            detail="Пауза недоступна для потоковой загрузки через Ollama API; остановите и возобновите загрузку позже.",
        )
    if entry.get("state") not in {"running"} or process is None:
        return _public_pull_status(entry)
    try:
        process.send_signal(signal.SIGSTOP)
        _update_pull(task_id, state="paused", message="Пауза", finished_at=None)
    except Exception as exc:  # pragma: no cover - сигналы зависят от ОС
        raise HTTPException(
            status_code=500, detail="Не удалось поставить загрузку модели на паузу."
        ) from exc
    return _public_pull_status(MODEL_PULLS[task_id])


def resume_model_pull(task_id: str) -> dict[str, Any]:
    with MODEL_PULL_LOCK:
        entry = MODEL_PULLS.get(task_id)
        process = MODEL_PULL_PROCS.get(task_id)
    if not entry:
        raise HTTPException(status_code=404, detail="task_not_found")
    if entry.get("state") not in {"paused"} or process is None:
        return _public_pull_status(entry)
    try:
        process.send_signal(signal.SIGCONT)
        _update_pull(task_id, state="running", message="Возобновлено", finished_at=None)
    except Exception as exc:  # pragma: no cover - сигналы зависят от ОС
        raise HTTPException(
            status_code=500, detail="Не удалось возобновить загрузку модели."
        ) from exc
    return _public_pull_status(MODEL_PULLS[task_id])


def pull_status(task_id: str) -> dict[str, Any]:
    with MODEL_PULL_LOCK:
        entry = MODEL_PULLS.get(task_id)
    if not entry:
        raise HTTPException(status_code=404, detail="task_not_found")
    return _public_pull_status(entry)


def pull_statuses() -> dict[str, Any]:
    return {"downloads": _pull_statuses()}
