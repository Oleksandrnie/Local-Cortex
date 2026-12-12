from __future__ import annotations

from backend.services.token_usage import attributed

import json
import logging
import math
import multiprocessing as mp
import os
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from secrets import token_hex
from tempfile import NamedTemporaryFile
from typing import Any

from backend.core import config
from backend.storage import db
from backend.apps.chat.service import (
    ChatService,
    assess_rag_answer,
    enforce_protected_output,
    guarded_completion,
    guarded_stream_completion,
    maybe_compress_session_history,
    sanitize_reply,
)
from backend.apps.chat.services import ollama_runtime, vision_context, vision_runtime

LOGGER = logging.getLogger(__name__)

TASKS_DIR = config.DATA_DIR / "chat_tasks"
TASKS_DIR.mkdir(parents=True, exist_ok=True)

_PROCESS_CTX = mp.get_context("spawn")
_LOCK = threading.Lock()
_TASKS: dict[str, dict[str, Any]] = {}
_STARTING_BY_PROFILE: dict[int, int] = {}
_FINAL_STATES = {"completed", "failed", "error", "cancelled"}
_ACTIVE_VISION_STATES = {"preparing", "analyzing", "loading_model", "generating", "streaming"}
CHAT_TASK_MAX_ACTIVE_PER_PROFILE = max(1, int(os.getenv("CHAT_TASK_MAX_ACTIVE_PER_PROFILE", "2")))
CHAT_TASK_MAX_ACTIVE_TOTAL = max(
    CHAT_TASK_MAX_ACTIVE_PER_PROFILE, int(os.getenv("CHAT_TASK_MAX_ACTIVE_TOTAL", "4"))
)
CHAT_TASK_BASE_TIMEOUT_SECONDS = 300
CHAT_TASK_MAX_TIMEOUT_SECONDS = 1800
# A planning allowance, not a throughput measurement: leave time for model load
# and prompt evaluation, then allow 10 generated tokens/second including thinking.
CHAT_TASK_BUDGET_TOKENS_PER_SECOND = 10
_timeout_override = os.getenv("CHAT_TASK_TIMEOUT_SECONDS", "").strip()
CHAT_TASK_TIMEOUT_SECONDS = max(30, int(_timeout_override)) if _timeout_override else None


# Messages at the worker boundary are owned by this backend. Never expose a
# provider/gateway exception message, even when it carries a recognized code.
_SAFE_TASK_ERROR_MESSAGES = {
    "ollama_tools_unsupported": "Выбранная модель не поддерживает инструменты для чтения почты. Выберите модель с поддержкой tools.",
    "mcp_permissions_unavailable": "Не удалось проверить разрешения MCP. Проверьте настройки почтового сервера.",
    "mcp_mail_tool_not_used": "Модель не вызвала почтовый инструмент. Доступ не проверен, почтовое действие не выполнено. Уточните запрос или выберите модель с поддержкой инструментов.",
    "mcp_mail_body_not_read": "Содержимое письма не прочитано. Метаданные поиска не подтверждают сумму и другие данные письма. Уточните письмо или выберите модель с поддержкой инструментов.",
    "mcp_mail_action_not_prepared": "Почтовое действие не подготовлено и не выполнено. Уточните параметры действия и повторите запрос.",
    "mcp_mail_action_invalid_state": "Почтовое действие не подтверждено. Проверьте его состояние в /mcp.",
    "mcp_mail_write_intent_required": "Почтовое действие требует явного запроса в текущем сообщении пользователя.",
    "write_grant_required": "Для этого профиля нет разрешения на изменение почты. Проверьте разрешения MCP.",
    "session_required": "Для почтового действия нужен активный чат текущего профиля.",
    "session_mismatch": "Чат не принадлежит текущему профилю. Откройте чат нужного профиля и повторите запрос.",
    "configuration_changed": "Настройки или разрешения MCP изменились. Проверьте сервер и запросите действие заново.",
    "confirmation_unavailable": "Сервер не предоставил безопасное подтверждение. Проверьте поддержку действий и form elicitation на почтовом сервере.",
    "action_limit": "Достигнут лимит ожидающих подтверждений. Откройте /mcp и обработайте подготовленные действия.",
    "mcp_telegram_profile_disabled": "Чтение почты через MCP отключено в профиле с Telegram-экспортом. Используйте отдельный профиль для почты.",
    "grant_required": "Для этого профиля нет разрешения на чтение почты. Проверьте разрешения MCP.",
    "server_unavailable": "MCP-сервер почты недоступен. Проверьте, что сервер запущен, и повторите запрос.",
    "mail_read_failed": "Почтовый сервер не смог выполнить запрос чтения. Проверьте подключение MCP и повторите запрос.",
    "invalid_arguments": "Модель передала некорректные параметры почтового запроса. Уточните запрос и повторите попытку.",
    "mcp_tool_arguments_invalid": "Модель передала некорректные параметры почтового запроса. Уточните запрос и повторите попытку.",
    "mcp_tool_call_invalid": "Модель вернула некорректный вызов почтового инструмента. Повторите запрос или выберите другую модель.",
    "tool_denied": "Запрошенное действие с почтой запрещено. Проверьте разрешения MCP для профиля.",
    "tool_unavailable": "Почтовый инструмент недоступен. Проверьте настройки MCP-сервера.",
    "response_too_large": "Ответ почтового сервера слишком велик. Ограничьте период или уточните поиск.",
    "mcp_result_budget_exceeded": "Результаты поиска почты слишком велики. Ограничьте период или уточните поиск.",
    "mcp_tool_deadline": "Поиск почты превысил лимит времени. Ограничьте период и повторите запрос.",
    "probe_timeout": "MCP-сервер не ответил вовремя. Проверьте подключение и повторите запрос.",
    "mcp_tool_call_limit": "Поиск почты достиг лимита вызовов инструментов. Уточните запрос и повторите попытку.",
    "mcp_tool_round_limit": "Модель не завершила поиск почты за допустимое число шагов. Уточните запрос или выберите другую модель.",
    "read_busy": "Сейчас выполняется слишком много запросов к почте. Повторите запрос позже.",
    "invalid_response": "MCP-сервер вернул некорректный ответ. Проверьте подключение почтового сервера.",
    "protocol_error": "MCP-сервер отклонил запрос. Проверьте настройки подключения.",
    "incompatible_protocol": "Версия протокола MCP-сервера не поддерживается. Проверьте настройки сервера.",
    "redirect_denied": "MCP-сервер перенаправил запрос. Укажите прямой адрес сервера в настройках MCP.",
}
_SAFE_TASK_ERROR_MESSAGES["mcp_mail_read_failed"] = _SAFE_TASK_ERROR_MESSAGES["mail_read_failed"]
_SAFE_TASK_ERROR_MESSAGES["mcp_tool_denied"] = _SAFE_TASK_ERROR_MESSAGES["tool_denied"]
_LEGACY_SAFE_TASK_MESSAGES = frozenset(
    {
        "Thinking budget exhausted before the model produced a final answer.",
        "The model response reached its token limit before completion.",
        "The model completed without a final answer.",
        "Модель вернула служебный формат вместо ответа. Повторите запрос.",
    }
)


def safe_task_error(exc: Exception) -> dict[str, str]:
    """Return public task metadata without copying untrusted error text."""
    detail = getattr(exc, "detail", None)
    code = detail.get("code") if isinstance(detail, dict) else None
    code = code or getattr(exc, "code", None) or "chat_generation_failed"
    # Diagnostic identifiers must not allow arbitrary provider text/log lines.
    if (
        not isinstance(code, str)
        or not code.isascii()
        or not code.replace("_", "").isalnum()
        or len(code) > 80
    ):
        code = "chat_generation_failed"
    message = _SAFE_TASK_ERROR_MESSAGES.get(code)
    if message is None:
        legacy_message = detail.get("message") if isinstance(detail, dict) else None
        message = (
            legacy_message
            if isinstance(legacy_message, str) and legacy_message in _LEGACY_SAFE_TASK_MESSAGES
            else "Local model generation failed."
        )
    return {"code": code, "message": message, "error_type": type(exc).__name__}


def _task_timeout_seconds(settings: dict[str, Any]) -> int:
    if CHAT_TASK_TIMEOUT_SECONDS is not None:
        return CHAT_TASK_TIMEOUT_SECONDS
    try:
        tokens = max(
            0, int(settings.get("provider_num_predict") or settings.get("max_tokens") or 0)
        )
    except (TypeError, ValueError, OverflowError):
        tokens = 0
    # Bound before conversion/division as well as after, for malformed settings.
    tokens = min(tokens, CHAT_TASK_MAX_TIMEOUT_SECONDS * CHAT_TASK_BUDGET_TOKENS_PER_SECOND)
    return min(
        CHAT_TASK_MAX_TIMEOUT_SECONDS,
        CHAT_TASK_BASE_TIMEOUT_SECONDS + math.ceil(tokens / CHAT_TASK_BUDGET_TOKENS_PER_SECOND),
    )


class ChatTaskCapacityError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _vision_runtime_kwargs(
    service: ChatService,
    vision_model: str,
    response_model: str,
    settings: dict[str, Any],
) -> dict[str, Any]:
    vision_settings = dict(settings)
    default_output_tokens = config.DEFAULT_RUNTIME_SETTINGS["vision_output_tokens"]
    try:
        vision_output_tokens = int(
            vision_settings.get("vision_output_tokens") or default_output_tokens
        )
    except (TypeError, ValueError):
        vision_output_tokens = default_output_tokens
    vision_settings["output_tokens"] = vision_output_tokens or default_output_tokens
    runtime_kwargs = service._runtime_kwargs(vision_model, vision_settings, vision=True)
    if vision_model != response_model:
        # The profile toggle belongs to the selected response model. Passing it
        # to a separate vision model can make Ollama reject a valid request.
        runtime_kwargs.pop("think", None)
        # A two-model image route is sequential on local hardware: release the
        # analyzer before Ollama loads the response model.
        runtime_kwargs["keep_alive"] = "0"
    return runtime_kwargs


def _reserve_starting_slot(profile_id: int | None) -> int:
    profile_key = int(profile_id or 0)
    with _LOCK:
        active_tasks = [task for task in _TASKS.values() if task.get("state") not in _FINAL_STATES]
        active_for_profile = sum(
            1 for task in active_tasks if int(task.get("profile_id") or 0) == profile_key
        )
        starting_for_profile = int(_STARTING_BY_PROFILE.get(profile_key) or 0)
        starting_total = sum(_STARTING_BY_PROFILE.values())
        if active_for_profile + starting_for_profile >= CHAT_TASK_MAX_ACTIVE_PER_PROFILE:
            raise ChatTaskCapacityError(
                "chat_profile_concurrency_exceeded",
                "The active profile has reached its chat task limit.",
            )
        if len(active_tasks) + starting_total >= CHAT_TASK_MAX_ACTIVE_TOTAL:
            raise ChatTaskCapacityError(
                "chat_runtime_concurrency_exceeded",
                "The localCortex runtime has reached its chat task limit.",
            )
        _STARTING_BY_PROFILE[profile_key] = starting_for_profile + 1
    return profile_key


def _release_starting_slot(profile_key: int) -> None:
    with _LOCK:
        remaining = max(0, int(_STARTING_BY_PROFILE.get(profile_key) or 1) - 1)
        if remaining:
            _STARTING_BY_PROFILE[profile_key] = remaining
        else:
            _STARTING_BY_PROFILE.pop(profile_key, None)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _generate_id() -> str:
    now = datetime.now(timezone.utc)
    return f"ct_{now:%Y%m%d_%H%M%S}_{token_hex(3)}"


def _artifact_path(task_id: str, suffix: str) -> Path:
    return TASKS_DIR / f"{task_id}.{suffix}.json"


def _safe_unlink(path: Path | str | None) -> None:
    if not path:
        return
    try:
        Path(path).unlink()
    except OSError:
        pass


def _read_json(path: Path | str | None) -> dict[str, Any] | None:
    if not path:
        return None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _atomic_write_json(path: Path | str, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w", delete=False, dir=str(target.parent), encoding="utf-8"
    ) as tmp_file:
        json.dump(payload, tmp_file, ensure_ascii=False, indent=2)
        tmp_file.flush()
        temp_name = tmp_file.name
    Path(temp_name).replace(target)


def _append_stream_chunk_jsonl(path: Path | str | None, sequence: int, text: str) -> None:
    if not path or not text:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"sequence": sequence, "text": text}
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        fh.flush()


def _append_delta_jsonl(path: Path | str | None, sequence: int, text: str) -> None:
    _append_stream_chunk_jsonl(path, sequence, text)


def _append_reasoning_jsonl(path: Path | str | None, sequence: int, text: str) -> None:
    _append_stream_chunk_jsonl(path, sequence, text)


def _public_task(task: dict[str, Any]) -> dict[str, Any]:
    result = (
        dict(task.get("result") or {})
        if isinstance(task.get("result"), dict)
        else task.get("result")
    )
    if isinstance(result, dict):
        reasoning = result.pop("reasoning", None)
        result["has_reasoning"] = bool(str(reasoning or "").strip())
    return {
        "id": task.get("id"),
        "state": task.get("state"),
        "created_at": task.get("created_at"),
        "updated_at": task.get("updated_at"),
        "session_id": task.get("session_id"),
        "conversation_id": task.get("session_id"),
        "profile_id": task.get("profile_id"),
        "model_name": task.get("model_name"),
        "role": task.get("role"),
        "user_message_id": task.get("user_message_id"),
        "assistant_message_id": task.get("assistant_message_id"),
        "task_id": task.get("id"),
        "message": task.get("message"),
        "error_code": task.get("error_code"),
        "used_settings": task.get("used_settings"),
        "router_notice": task.get("router_notice"),
        "result": result,
        "stream": bool(task.get("stream")),
        "streaming_enabled": bool(task.get("stream")),
        "attachment_ids": list(task.get("attachment_ids") or []),
        "vision_route": task.get("vision_route"),
        "timeout_seconds": task.get("timeout_seconds"),
    }


def _set_attachment_status(
    attachment_ids: list[str],
    status: str,
    *,
    error: str | None = None,
) -> None:
    for attachment_id in attachment_ids:
        try:
            db.update_chat_attachment(attachment_id, status=status, error=error)
        except Exception:
            pass


def _set_worker_status(
    status_path: str,
    attachment_ids: list[str],
    state: str,
    message: str,
) -> None:
    _set_attachment_status(attachment_ids, state)
    _atomic_write_json(status_path, {"state": state, "message": message})


@attributed("chat")
def _chat_worker(
    model_name: str,
    messages: list[dict[str, Any]],
    settings: dict[str, Any],
    session_id: str,
    profile_id: int | None,
    assistant_message_id: int | None,
    stream: bool,
    delta_path: str,
    reasoning_path: str,
    status_path: str,
    result_path: str,
    error_path: str,
    attachment_descriptors: list[dict[str, Any]] | None = None,
    vision_route: dict[str, Any] | None = None,
    rag_evidence_manifest: list[dict[str, Any]] | None = None,
    rag_diagnostics: dict[str, Any] | None = None,
    task_id: str | None = None,
) -> None:
    started_at = time.monotonic()
    attachment_descriptors = list(attachment_descriptors or [])
    attachment_ids = [
        str(item.get("id") or "") for item in attachment_descriptors if item.get("id")
    ]
    image_paths = [
        str(item.get("path") or "") for item in attachment_descriptors if item.get("path")
    ]
    derived_vision_context: str | None = None
    image_rag_included = False
    ocr_evidence: vision_context.OcrEvidence | None = None
    reasoning = ""
    done_reason: str | None = None
    eval_count: int | None = None
    diagnostics_enabled = bool(settings.get("chat_console_diagnostics_enabled", False))
    if diagnostics_enabled:
        LOGGER.info(
            "Chat task started task_id=%s model=%s thinking=%s budget_policy=%s provider_num_predict=%s stream=%s",
            task_id or "unknown",
            model_name,
            settings.get("ollama_think", "auto"),
            settings.get("generation_budget_policy", "unknown"),
            settings.get("provider_num_predict", settings.get("max_tokens")),
            bool(stream),
        )
    try:
        service = ChatService()
        completion_model = model_name
        completion_messages = messages
        runtime_mode = str((vision_route or {}).get("mode") or "")
        if attachment_descriptors:
            ocr_mode = vision_context.normalize_ocr_assist_mode(settings.get("ocr_assist"))
            ocr_evidence = vision_context.extract_ocr_evidence(
                image_paths,
                mode=ocr_mode,
                language=str(settings.get("ocr_language") or "").strip() or None,
            )
            completion_messages = vision_context.append_ocr_evidence(messages, ocr_evidence)
            _set_worker_status(
                status_path,
                attachment_ids,
                "loading_model",
                "Loading local vision model.",
            )
            vision_model = str((vision_route or {}).get("vision_model") or model_name)
            response_model = str((vision_route or {}).get("response_model") or model_name)
            max_total_bytes = int(
                settings.get("chat_image_max_total_bytes")
                or config.DEFAULT_RUNTIME_SETTINGS["chat_image_max_total_bytes"]
            )
            if runtime_mode == "ocr_only":
                _set_worker_status(
                    status_path,
                    attachment_ids,
                    "analyzing",
                    "Extracting text locally with OCR.",
                )
                if not ocr_evidence.text:
                    raise vision_runtime.VisionRuntimeError(
                        "OCR_EMPTY_RESULT",
                        "OCR-only режим не нашёл читаемый текст.",
                    )
                completion_model = response_model
                if response_model and response_model not in {
                    vision_runtime.AUTO_ROUTER_MODEL_ID,
                    vision_runtime.LOCAL_CALCULATOR_MODEL_ID,
                    "__ocr_only__",
                }:
                    completion_messages = vision_context.append_ocr_evidence(messages, ocr_evidence)
                else:
                    completion_model = "__ocr_only__"
                    completion_messages = []
            elif runtime_mode == "vision_context":
                image_rag_included = vision_context.explicitly_requests_image_rag(messages)
                if not image_rag_included:
                    # A multimodal instruction model can execute the current image
                    # request itself. Avoid a lossy second pass through a text-only
                    # model unless the user explicitly asks to combine image and RAG.
                    runtime_mode = "direct_vision"
                    completion_model = vision_model
                    completion_messages = vision_context.direct_image_response_messages(
                        completion_messages
                    )
                else:
                    _set_worker_status(
                        status_path,
                        attachment_ids,
                        "analyzing",
                        "Analyzing images locally.",
                    )
                    analysis_messages = vision_context.isolated_analysis_messages(
                        completion_messages
                    )
                    vision_runtime_kwargs = _vision_runtime_kwargs(
                        service, vision_model, response_model, settings
                    )
                    vision_analysis_result = guarded_completion(
                        analysis_messages,
                        lambda pass_messages: vision_runtime.chat_completion_result(
                            vision_model,
                            pass_messages,
                            image_paths,
                            max_total_bytes=max_total_bytes,
                            **vision_runtime_kwargs,
                        ),
                    )
                    enforce_protected_output(analysis_messages, vision_analysis_result.content)
                    enforce_protected_output(
                        analysis_messages, vision_analysis_result.reasoning, channel="reasoning"
                    )
                    service.require_final_answer(vision_analysis_result)
                    derived_vision_context = sanitize_reply(vision_analysis_result.content)
                    completion_model = response_model
                    completion_messages = vision_context.build_image_response_messages(
                        completion_messages,
                        derived_vision_context,
                        vision_model=vision_model,
                        attachment_count=len(attachment_descriptors),
                        include_rag=True,
                    )
            else:
                completion_model = vision_model
            _set_worker_status(
                status_path,
                attachment_ids,
                "generating",
                "Generating answer from image context.",
            )

        if stream:
            chunks: list[str] = []
            reasoning_chunks: list[str] = []
            sequence = 0
            reasoning_sequence = 0
            streaming_started = False
            if attachment_descriptors and runtime_mode not in {"vision_context", "ocr_only"}:
                direct_vision_kwargs = (
                    _vision_runtime_kwargs(service, completion_model, response_model, settings)
                    if runtime_mode in {"direct", "direct_vision"}
                    else service._runtime_kwargs(completion_model, settings, vision=True)
                )
                event_source = guarded_stream_completion(
                    completion_messages,
                    lambda pass_messages: vision_runtime.chat_completion_stream_events(
                        completion_model,
                        pass_messages,
                        image_paths,
                        max_total_bytes=int(
                            settings.get("chat_image_max_total_bytes")
                            or config.DEFAULT_RUNTIME_SETTINGS["chat_image_max_total_bytes"]
                        ),
                        **direct_vision_kwargs,
                    ),
                )
            elif runtime_mode == "ocr_only" and completion_model == "__ocr_only__":
                event_source = iter(
                    [
                        ollama_runtime.ChatStreamEvent(
                            content=ocr_evidence.text if ocr_evidence else ""
                        )
                    ]
                )
            else:
                event_source = service.chat_completion_stream_events(
                    completion_model,
                    completion_messages,
                    settings=settings,
                    profile_id=int(profile_id)
                    if profile_id is not None and not attachment_descriptors
                    else None,
                    session_id=session_id or None,
                )
            for event in event_source:
                if event.reasoning:
                    reasoning_chunks.append(event.reasoning)
                    reasoning = "".join(reasoning_chunks)
                    if assistant_message_id:
                        db.update_message(assistant_message_id, reasoning=reasoning)
                    reasoning_sequence += 1
                    _append_reasoning_jsonl(reasoning_path, reasoning_sequence, event.reasoning)
                if event.done:
                    done_reason = event.done_reason
                    eval_count = event.eval_count
                delta = event.content
                if not delta:
                    continue
                if not streaming_started:
                    _atomic_write_json(
                        status_path, {"state": "streaming", "message": "Chat generation streaming."}
                    )
                    _set_attachment_status(attachment_ids, "generating")
                    streaming_started = True
                sequence += 1
                chunks.append(delta)
                _append_delta_jsonl(delta_path, sequence, delta)
                if assistant_message_id:
                    db.append_message_content(assistant_message_id, delta, status="streaming")
            reasoning = "".join(reasoning_chunks)
            reply = sanitize_reply("".join(chunks))
        else:
            if attachment_descriptors and runtime_mode not in {"vision_context", "ocr_only"}:
                direct_vision_kwargs = (
                    _vision_runtime_kwargs(service, completion_model, response_model, settings)
                    if runtime_mode in {"direct", "direct_vision"}
                    else service._runtime_kwargs(completion_model, settings, vision=True)
                )
                completion_result = guarded_completion(
                    completion_messages,
                    lambda pass_messages: vision_runtime.chat_completion_result(
                        completion_model,
                        pass_messages,
                        image_paths,
                        max_total_bytes=int(
                            settings.get("chat_image_max_total_bytes")
                            or config.DEFAULT_RUNTIME_SETTINGS["chat_image_max_total_bytes"]
                        ),
                        **direct_vision_kwargs,
                    ),
                )
                reply = sanitize_reply(completion_result.content)
                reasoning = completion_result.reasoning
                done_reason = completion_result.done_reason
                eval_count = completion_result.eval_count
            elif runtime_mode == "ocr_only" and completion_model == "__ocr_only__":
                reply = ocr_evidence.text if ocr_evidence else ""
            else:
                completion_result = service.chat_completion_result(
                    completion_model,
                    completion_messages,
                    settings=settings,
                    profile_id=int(profile_id)
                    if profile_id is not None and not attachment_descriptors
                    else None,
                    session_id=session_id or None,
                )
                reply = completion_result.content
                reasoning = completion_result.reasoning
                done_reason = completion_result.done_reason
                eval_count = completion_result.eval_count
        enforce_protected_output(completion_messages, reply)
        enforce_protected_output(completion_messages, reasoning, channel="reasoning")
        service.require_final_answer(
            ollama_runtime.ChatCompletionResult(
                content=reply,
                reasoning=reasoning,
                done_reason=done_reason,
                eval_count=eval_count,
            )
        )
        result_payload: dict[str, Any] = {"reply": reply, "model": completion_model}
        result_payload["rag_answer_diagnostics"] = assess_rag_answer(
            reply,
            rag_evidence_manifest,
            rag_diagnostics,
        )
        if reasoning:
            result_payload["reasoning"] = reasoning
        if done_reason:
            result_payload["done_reason"] = done_reason
        if eval_count is not None:
            result_payload["eval_count"] = eval_count
        if derived_vision_context:
            result_payload["vision_context"] = derived_vision_context
        if ocr_evidence:
            result_payload["ocr_evidence"] = ocr_evidence.to_dict()
        if attachment_descriptors:
            result_payload["image_rag_included"] = image_rag_included
        _atomic_write_json(result_path, result_payload)
        _set_attachment_status(attachment_ids, "completed")
        if session_id:
            if assistant_message_id:
                db.update_message(
                    assistant_message_id,
                    content=reply,
                    reasoning=reasoning,
                    status="completed",
                    model=completion_model,
                    error=None,
                    is_partial=False,
                )
            if profile_id:
                try:
                    maybe_compress_session_history(
                        service=service,
                        session_id=session_id,
                        profile_id=profile_id,
                        model_name=completion_model,
                        settings=settings,
                    )
                except Exception:
                    pass
        if diagnostics_enabled:
            LOGGER.info(
                "Chat task completed task_id=%s model=%s elapsed_ms=%d done_reason=%s eval_count=%s",
                task_id or "unknown",
                completion_model,
                int((time.monotonic() - started_at) * 1000),
                done_reason or "unknown",
                eval_count if eval_count is not None else "unknown",
            )
    except Exception as exc:  # pragma: no cover - runtime path
        error = safe_task_error(exc)
        error_code = error["code"]
        message = error["message"]
        detail = getattr(exc, "detail", None)
        channel = detail.get("channel") if isinstance(detail, dict) else None
        error_channel = (
            channel
            if isinstance(channel, str) and channel in {"analysis", "final", "content", "reasoning"}
            else "unknown"
        )
        if diagnostics_enabled:
            LOGGER.error(
                "Chat task failed task_id=%s model=%s thinking=%s budget_policy=%s provider_num_predict=%s elapsed_ms=%d error_code=%s error_type=%s error_channel=%s message=%s",
                task_id or "unknown",
                model_name,
                settings.get("ollama_think", "auto"),
                settings.get("generation_budget_policy", "unknown"),
                settings.get("provider_num_predict", settings.get("max_tokens")),
                int((time.monotonic() - started_at) * 1000),
                error_code,
                type(exc).__name__,
                error_channel,
                message,
            )
        if assistant_message_id:
            try:
                update_fields: dict[str, Any] = {
                    "status": "failed",
                    "model": model_name,
                    "error": str(message),
                    "is_partial": False,
                }
                if error_code == "chat_final_answer_incomplete":
                    update_fields.update({"content": "", "reasoning": ""})
                db.update_message(assistant_message_id, **update_fields)
            except Exception:
                pass
        _set_attachment_status(attachment_ids, "failed", error=str(message))
        _atomic_write_json(error_path, error)


def _cleanup_task_files(task: dict[str, Any]) -> None:
    _safe_unlink(task.get("result_path"))
    _safe_unlink(task.get("error_path"))
    _safe_unlink(task.get("status_path"))


def _cleanup_failed_stream_artifacts(task: dict[str, Any]) -> None:
    _safe_unlink(task.get("delta_path"))
    _safe_unlink(task.get("reasoning_path"))


def _finalize_task_locked(task: dict[str, Any]) -> None:
    if task.get("state") in _FINAL_STATES:
        return

    result = _read_json(task.get("result_path"))
    error = _read_json(task.get("error_path"))
    cancel_requested = bool(task.get("cancel_requested")) or task.get("state") == "cancelling"

    if cancel_requested:
        task["state"] = "cancelled"
        task["message"] = "Chat generation cancelled."
        task["error_code"] = "task_cancelled"
        task["result"] = None
        _update_assistant_from_task(task, status="cancelled", error=task["message"])
        _set_attachment_status(
            list(task.get("attachment_ids") or []), "cancelled", error=task["message"]
        )
    elif result:
        task["state"] = "completed"
        task["message"] = "Chat generation completed."
        task["error_code"] = None
        task["result"] = result
        task["completed_model"] = str(result.get("model") or task.get("model_name") or "")
        _update_assistant_from_task(
            task,
            status="completed",
            content=str(result.get("reply") or ""),
            reasoning=str(result.get("reasoning") or ""),
            error=None,
        )
        _set_attachment_status(list(task.get("attachment_ids") or []), "completed", error=None)
    elif error:
        task["state"] = "failed"
        task["message"] = error.get("message") or "chat_generation_failed"
        task["error_code"] = error.get("code") or "chat_generation_failed"
        task["result"] = None
        _update_assistant_from_task(task, status="failed", error=task["message"])
        _set_attachment_status(
            list(task.get("attachment_ids") or []), "failed", error=str(task["message"])
        )
    else:
        task["state"] = "failed"
        task["message"] = "Chat process exited without result."
        task["error_code"] = "chat_generation_failed"
        task["result"] = None
        _update_assistant_from_task(task, status="failed", error=task["message"])
        _set_attachment_status(
            list(task.get("attachment_ids") or []), "failed", error=str(task["message"])
        )

    task["updated_at"] = _utc_now()
    task["pid"] = None
    task.pop("cancel_requested", None)
    task.pop("_process", None)
    task.pop("_monitor", None)
    _cleanup_task_files(task)
    if task.get("state") != "completed":
        _cleanup_failed_stream_artifacts(task)


def _update_assistant_from_task(
    task: dict[str, Any],
    *,
    status: str,
    content: str | None = None,
    reasoning: str | None = None,
    error: str | None = None,
) -> None:
    assistant_message_id = task.get("assistant_message_id")
    if not assistant_message_id:
        return
    try:
        updates: dict[str, Any] = {
            "status": status,
            "model": task.get("completed_model") or task.get("model_name"),
            "error": error,
            "is_partial": status in db.MESSAGE_ACTIVE_STATUSES,
        }
        if content is not None:
            updates["content"] = content
        if reasoning is not None:
            updates["reasoning"] = reasoning
        db.update_message(assistant_message_id, **updates)
    except Exception:
        pass


def _refresh_task_locked(task: dict[str, Any]) -> None:
    if task.get("state") in _FINAL_STATES:
        return
    status = _read_json(task.get("status_path"))
    status_state = str((status or {}).get("state") or "").strip()
    if status_state in _ACTIVE_VISION_STATES and task.get("state") not in {
        "cancelling",
        "cancelled",
    }:
        task["state"] = status_state
        task["message"] = str((status or {}).get("message") or "Chat generation in progress.")
        task["updated_at"] = _utc_now()
    process = task.get("_process")
    if process is not None and process.is_alive():
        return
    _finalize_task_locked(task)


def _monitor_task(task_id: str) -> None:
    process = None
    timeout_seconds = CHAT_TASK_BASE_TIMEOUT_SECONDS
    with _LOCK:
        task = _TASKS.get(task_id)
        if task:
            process = task.get("_process")
            timeout_seconds = task.get("timeout_seconds") or _task_timeout_seconds(
                task.get("used_settings") or {}
            )

    if process is not None:
        process.join(timeout=timeout_seconds)
        if process.is_alive():
            try:
                process.terminate()
            except Exception:
                pass
            process.join(timeout=1.5)
            if process.is_alive():
                try:
                    process.kill()
                except Exception:
                    pass
                process.join(timeout=1.0)
            with _LOCK:
                task = _TASKS.get(task_id)
                if task and task.get("state") not in _FINAL_STATES:
                    task["state"] = "failed"
                    task["message"] = (
                        f"Chat generation exceeded the {timeout_seconds}-second runtime timeout."
                    )
                    task["error_code"] = "chat_task_timeout"
                    task["result"] = None
                    task["updated_at"] = _utc_now()
                    task["pid"] = None
                    _update_assistant_from_task(task, status="failed", error=task["message"])
                    _set_attachment_status(
                        list(task.get("attachment_ids") or []), "failed", error=task["message"]
                    )
                    task.pop("_process", None)
                    task.pop("_monitor", None)
                    _cleanup_task_files(task)
                    _cleanup_failed_stream_artifacts(task)
            return

    with _LOCK:
        task = _TASKS.get(task_id)
        if not task:
            return
        _refresh_task_locked(task)


def create_completed_task(
    *,
    session_id: str,
    profile_id: int | None,
    model_name: str,
    role: str,
    used_settings: dict[str, Any],
    reply: str,
    user_message_id: int | None = None,
    assistant_message_id: int | None = None,
    router_notice: str | None = None,
    attachment_descriptors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    task_id = _generate_id()
    now = _utc_now()
    if assistant_message_id:
        db.update_message(
            assistant_message_id,
            content=reply,
            status="completed",
            model=model_name,
            error=None,
            task_id=task_id,
            is_partial=False,
        )
    task = {
        "id": task_id,
        "state": "completed",
        "created_at": now,
        "updated_at": now,
        "session_id": session_id,
        "profile_id": profile_id,
        "model_name": model_name,
        "role": role,
        "user_message_id": user_message_id,
        "assistant_message_id": assistant_message_id,
        "message": "Chat generation completed.",
        "error_code": None,
        "pid": None,
        "used_settings": used_settings,
        "router_notice": router_notice,
        "result": {"reply": reply},
        "stream": False,
        "attachment_ids": [
            str(item.get("id")) for item in (attachment_descriptors or []) if item.get("id")
        ],
        "vision_route": None,
    }
    for attachment_id in task["attachment_ids"]:
        db.update_chat_attachment(
            attachment_id,
            session_id=session_id,
            message_id=user_message_id,
            task_id=task_id,
            status="completed",
            error=None,
        )
    with _LOCK:
        _TASKS[task_id] = task
    return _public_task(task)


def create_failed_task(
    *,
    session_id: str,
    profile_id: int | None,
    model_name: str,
    role: str,
    used_settings: dict[str, Any],
    message: str,
    error_code: str = "chat_generation_failed",
    user_message_id: int | None = None,
    assistant_message_id: int | None = None,
    router_notice: str | None = None,
    attachment_descriptors: list[dict[str, Any]] | None = None,
    vision_route: dict[str, Any] | None = None,
) -> dict[str, Any]:
    task_id = _generate_id()
    now = _utc_now()
    if assistant_message_id:
        db.update_message(
            assistant_message_id,
            status="failed",
            model=model_name,
            error=message,
            task_id=task_id,
            is_partial=False,
        )
    task = {
        "id": task_id,
        "state": "failed",
        "created_at": now,
        "updated_at": now,
        "session_id": session_id,
        "profile_id": profile_id,
        "model_name": model_name,
        "role": role,
        "user_message_id": user_message_id,
        "assistant_message_id": assistant_message_id,
        "message": message,
        "error_code": error_code,
        "pid": None,
        "used_settings": used_settings,
        "router_notice": router_notice,
        "result": None,
        "stream": False,
        "attachment_ids": [
            str(item.get("id")) for item in (attachment_descriptors or []) if item.get("id")
        ],
        "vision_route": vision_route,
    }
    for attachment_id in task["attachment_ids"]:
        db.update_chat_attachment(
            attachment_id,
            session_id=session_id,
            message_id=user_message_id,
            task_id=task_id,
            status="failed",
            error=message,
        )
    with _LOCK:
        _TASKS[task_id] = task
    return _public_task(task)


def start_chat_task(
    *,
    session_id: str,
    profile_id: int | None,
    model_name: str,
    role: str,
    messages: list[dict[str, Any]],
    used_settings: dict[str, Any],
    user_message_id: int | None = None,
    assistant_message_id: int | None = None,
    router_notice: str | None = None,
    stream: bool = False,
    attachment_descriptors: list[dict[str, Any]] | None = None,
    vision_route: dict[str, Any] | None = None,
    rag_evidence_manifest: list[dict[str, Any]] | None = None,
    rag_diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    task_id = _generate_id()
    now = _utc_now()
    descriptors = list(attachment_descriptors or [])
    attachment_ids = [str(item.get("id")) for item in descriptors if item.get("id")]
    result_path = _artifact_path(task_id, "result")
    error_path = _artifact_path(task_id, "error")
    delta_path = _artifact_path(task_id, "deltas")
    reasoning_path = _artifact_path(task_id, "reasoning")
    status_path = _artifact_path(task_id, "status")

    if assistant_message_id:
        db.update_message(
            assistant_message_id,
            status="generating",
            model=model_name,
            task_id=task_id,
            is_partial=True,
        )
    for attachment_id in attachment_ids:
        db.update_chat_attachment(
            attachment_id,
            session_id=session_id,
            message_id=user_message_id,
            task_id=task_id,
            status="preparing",
            error=None,
        )

    profile_key = _reserve_starting_slot(profile_id)
    try:
        process = _PROCESS_CTX.Process(
            target=_chat_worker,
            args=(
                model_name,
                messages,
                used_settings,
                session_id,
                profile_id,
                assistant_message_id,
                bool(stream),
                str(delta_path),
                str(reasoning_path),
                str(status_path),
                str(result_path),
                str(error_path),
                descriptors,
                vision_route,
                list(rag_evidence_manifest or []),
                dict(rag_diagnostics or {}),
                task_id,
            ),
            daemon=True,
            name=f"localcortex_chat_{task_id}",
        )
        process.start()
    except Exception:
        _release_starting_slot(profile_key)
        _safe_unlink(result_path)
        _safe_unlink(error_path)
        _safe_unlink(delta_path)
        _safe_unlink(reasoning_path)
        _safe_unlink(status_path)
        if assistant_message_id:
            db.update_message(
                assistant_message_id,
                status="failed",
                model=model_name,
                error="Failed to start chat generation process.",
                is_partial=False,
            )
        _set_attachment_status(
            attachment_ids, "failed", error="Failed to start chat generation process."
        )
        raise

    task = {
        "id": task_id,
        "state": "preparing" if attachment_ids else "generating",
        "created_at": now,
        "updated_at": now,
        "session_id": session_id,
        "profile_id": profile_id,
        "model_name": model_name,
        "role": role,
        "user_message_id": user_message_id,
        "assistant_message_id": assistant_message_id,
        "message": "Chat generation started.",
        "error_code": None,
        "pid": process.pid,
        "used_settings": used_settings,
        "router_notice": router_notice,
        "result": None,
        "result_path": str(result_path),
        "error_path": str(error_path),
        "delta_path": str(delta_path),
        "reasoning_path": str(reasoning_path),
        "status_path": str(status_path),
        "stream": bool(stream),
        "cancel_requested": False,
        "attachment_ids": attachment_ids,
        "vision_route": vision_route,
        "_process": process,
        "timeout_seconds": _task_timeout_seconds(used_settings),
    }

    monitor = threading.Thread(
        target=_monitor_task,
        args=(task_id,),
        daemon=True,
        name=f"localcortex_chat_monitor_{task_id}",
    )
    task["_monitor"] = monitor

    with _LOCK:
        _TASKS[task_id] = task
    _release_starting_slot(profile_key)

    monitor.start()
    return _public_task(task)


def get_chat_task(task_id: str) -> dict[str, Any] | None:
    if not task_id:
        return None
    with _LOCK:
        task = _TASKS.get(task_id)
        if not task:
            return None
        _refresh_task_locked(task)
        return _public_task(task)


def _read_chat_task_chunks(
    task_id: str,
    *,
    path_key: str,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    if not task_id:
        return [], offset
    with _LOCK:
        task = _TASKS.get(task_id)
        chunk_path = task.get(path_key) if task else None
    if not chunk_path:
        return [], offset
    target = Path(str(chunk_path))
    if not target.exists():
        return [], offset

    chunks: list[dict[str, Any]] = []
    try:
        with target.open("rb") as fh:
            fh.seek(max(0, int(offset or 0)))
            for raw_line in fh:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict) and payload.get("text"):
                    chunks.append(
                        {
                            "sequence": payload.get("sequence"),
                            "text": str(payload.get("text") or ""),
                        }
                    )
            next_offset = fh.tell()
    except OSError:
        return chunks, offset
    return chunks, next_offset


def read_chat_task_deltas(task_id: str, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
    return _read_chat_task_chunks(task_id, path_key="delta_path", offset=offset)


def read_chat_task_reasoning(task_id: str, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
    return _read_chat_task_chunks(task_id, path_key="reasoning_path", offset=offset)


def cancel_chat_task(task_id: str) -> dict[str, Any] | None:
    if not task_id:
        return None

    process = None
    pid = None
    with _LOCK:
        task = _TASKS.get(task_id)
        if not task:
            return None
        _refresh_task_locked(task)
        if task.get("state") in _FINAL_STATES:
            return _public_task(task)

        task["cancel_requested"] = True
        task["state"] = "cancelling"
        task["message"] = "Stopping chat generation..."
        task["updated_at"] = _utc_now()
        process = task.get("_process")
        pid = task.get("pid")

    if process is not None and process.is_alive():
        try:
            process.terminate()
        except Exception:
            if pid:
                try:
                    os.kill(int(pid), signal.SIGTERM)
                except OSError:
                    pass
        process.join(timeout=1.5)
        if process.is_alive():
            try:
                process.kill()
            except Exception:
                if pid:
                    try:
                        os.kill(int(pid), signal.SIGKILL)
                    except OSError:
                        pass
            process.join(timeout=1.0)

    return get_chat_task(task_id)


def cancel_all_tasks() -> int:
    with _LOCK:
        task_ids = [
            task_id for task_id, task in _TASKS.items() if task.get("state") not in _FINAL_STATES
        ]

    cancelled = 0
    for task_id in task_ids:
        task = cancel_chat_task(task_id)
        if task is not None:
            cancelled += 1
    return cancelled
