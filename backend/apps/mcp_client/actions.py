"""Private fixed mail contracts and durable, single-use UI approvals.

No network operation is performed merely by importing this module. The only
write executor is reached after an atomic pending -> running transition.
"""

from __future__ import annotations

import json
import re
import secrets
import time
from contextlib import closing, contextmanager
from copy import deepcopy
from typing import Any

from backend.core import config
from backend.storage import db

_REF = {
    "mailbox": {"type": "string", "minLength": 1, "maxLength": 256},
    "uid": {"type": "integer", "minimum": 1, "maximum": 4294967295},
    "uidValidity": {"type": "string", "pattern": "^[0-9]{1,20}$"},
}
_ADDRESS_LIST = {
    "type": "array",
    "maxItems": 50,
    "items": {"type": "string", "format": "email", "maxLength": 254},
}
_COMPOSE = {
    "to": {**_ADDRESS_LIST, "minItems": 1},
    "cc": _ADDRESS_LIST,
    "bcc": _ADDRESS_LIST,
    "subject": {"type": "string", "maxLength": 998},
    "text": {"type": "string", "maxLength": 100000},
}


def _schema(properties, required):
    return {
        "type": "object",
        "properties": deepcopy(properties),
        "required": required,
        "additionalProperties": False,
    }


WRITE_TOOLS = {
    "create_draft": (
        "Prepare a text draft for one-time confirmation in /mcp.",
        _schema(_COMPOSE, ["to", "subject", "text"]),
    ),
    "send_email": (
        "Prepare a text email; sending requires exact-action confirmation in /mcp.",
        _schema(_COMPOSE, ["to", "subject", "text"]),
    ),
    "reply_email": (
        "Prepare a reply; actual recipients and body require confirmation in /mcp.",
        _schema({**_REF, "text": _COMPOSE["text"]}, [*_REF, "text"]),
    ),
    "move_email": (
        "Prepare moving one email; requires confirmation in /mcp.",
        _schema({**_REF, "destination": _REF["mailbox"]}, [*_REF, "destination"]),
    ),
    "delete_email": (
        "Prepare moving one email to Trash; never permanently delete. Requires confirmation in /mcp.",
        _schema({**_REF, "permanent": {"type": "boolean", "const": False}}, list(_REF)),
    ),
    "empty_trash": (
        "Prepare irreversible Trash cleanup; exact folder/count snapshot requires confirmation in /mcp.",
        _schema({}, []),
    ),
    "mark_email": (
        "Prepare marking one email read/unread; requires confirmation in /mcp.",
        _schema({**_REF, "seen": {"type": "boolean"}}, [*_REF, "seen"]),
    ),
}
REMOTE_CONFIRM_TOOLS = frozenset({"send_email", "reply_email", "delete_email", "empty_trash"})
WRITE_KEY = object()
_BOOT_ID = config.MCP_RUNTIME_ID
_ACTIONS_KEY = "mcp.actions.v1"
TTL_SECONDS = 240
MAX_ACTIONS = 64


def _service():
    from backend.apps.mcp_client import service

    return service


def _error(
    code="invalid_arguments", message="Параметры почтового действия некорректны.", status=400
):
    return _service().McpError(code, message, status)


def validate_args(operation: str, arguments: Any) -> dict[str, Any]:
    schema = WRITE_TOOLS[operation][1]
    if (
        not isinstance(arguments, dict)
        or set(arguments) - schema["properties"].keys()
        or set(schema["required"]) - arguments.keys()
    ):
        raise _error()
    args = deepcopy(arguments)
    for key, value in args.items():
        prop = schema["properties"][key]
        if prop["type"] == "boolean":
            if type(value) is not bool or (key == "permanent" and value is not False):
                raise _error()
        elif prop["type"] == "integer":
            if type(value) is not int or not prop["minimum"] <= value <= prop["maximum"]:
                raise _error()
        elif prop["type"] == "string":
            if not isinstance(value, str) or not prop.get("minLength", 0) <= len(value) <= prop.get(
                "maxLength", 100000
            ):
                raise _error()
            if key in {"mailbox", "destination"} and any(
                ord(c) < 32 or ord(c) == 127 for c in value
            ):
                raise _error()
            if key == "uidValidity" and not re.fullmatch(r"[0-9]{1,20}", value):
                raise _error()
            if key == "subject" and any(c in value for c in "\r\n\x00"):
                raise _error()
        elif prop["type"] == "array":
            if not isinstance(value, list) or not prop.get("minItems", 0) <= len(value) <= 50:
                raise _error()
            for address in value:
                if (
                    not isinstance(address, str)
                    or len(address) > 254
                    or not re.fullmatch(
                        r"[^\s<>@,;\x00-\x1f\x7f]+@[^\s<>@,;\x00-\x1f\x7f]+\.[^\s<>@,;\x00-\x1f\x7f]+",
                        address,
                    )
                ):
                    raise _error()
    if len(json.dumps(args, ensure_ascii=False).encode()) > 200000:
        raise _error()
    if operation == "delete_email":
        args.setdefault("permanent", False)
    return args


def _ownership(profile_id, session_id):
    if (
        type(profile_id) is not int
        or not isinstance(session_id, str)
        or not 1 <= len(session_id) <= 128
    ):
        raise _error("session_required", "Для подтверждения нужен чат текущего профиля.", 403)
    session = db.get_session(session_id)
    if (
        not session
        or session.get("profile_id") != profile_id
        or not _service()._profile_exists(profile_id)
    ):
        raise _error("session_mismatch", "Чат не принадлежит текущему профилю.", 403)


def _server(profile_id, server_id, operation, revision=None):
    service = _service()
    server = next((s for s in service._read_servers() if s.get("id") == server_id), None)
    if not server or profile_id not in service._write_profile_ids(server):
        raise _error(
            "write_grant_required", "Для этого профиля нет разрешения на изменение почты.", 403
        )
    if revision is not None and revision != server.get("revision"):
        raise _error(
            "configuration_changed",
            "Разрешение или настройки сервера изменились; запросите новое подтверждение.",
            409,
        )
    if not any(t.get("name") == operation for t in server.get("tools", []) if isinstance(t, dict)):
        raise _error("tool_unavailable", "Почтовый инструмент не опубликован сервером.", 404)
    service.canonicalize_url(server["url"])
    if not server.get("revision"):
        raise _error("configuration_changed", "Обновите разрешение на изменение почты.", 409)
    return server


@contextmanager
def _transaction():
    with closing(db._connect()) as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT value FROM app_settings WHERE key = ?", (_ACTIONS_KEY,)
        ).fetchone()
        try:
            actions = json.loads(row["value"]) if row else []
        except (ValueError, TypeError):
            actions = []
        if not isinstance(actions, list):
            actions = []
        now = time.time()
        for action in actions:
            if action["status"] == "pending" and (
                action.get("boot_id") != _BOOT_ID or action["expires_epoch"] <= now
            ):
                action["status"] = "expired"
                action.pop("request_state", None)
            elif action["status"] == "running" and action.get("boot_id") != _BOOT_ID:
                action["status"] = "unknown"
        try:
            yield actions
            conn.execute(
                "INSERT OR REPLACE INTO app_settings(key,value,updated_at) VALUES(?,?,?)",
                (_ACTIONS_KEY, json.dumps(actions, ensure_ascii=False), db._utcnow()),
            )
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


def _public(action):
    return {
        k: deepcopy(action[k])
        for k in (
            "id",
            "profile_id",
            "session_id",
            "operation",
            "preview",
            "status",
            "created_at",
            "expires_at",
            "result",
        )
        if k in action
    }


def list_actions(profile_id: int, session_id: str) -> list[dict[str, Any]]:
    _ownership(profile_id, session_id)
    with _service()._LOCK, _transaction() as actions:
        # Revocations also invalidate approvals before showing them to a user.
        for action in actions:
            if (
                action["status"] == "pending"
                and action["profile_id"] == profile_id
                and action["session_id"] == session_id
            ):
                try:
                    _server(
                        profile_id, action["server_id"], action["operation"], action["revision"]
                    )
                except _service().McpError:
                    action["status"] = "expired"
                    action.pop("request_state", None)
        return [
            _public(a)
            for a in actions
            if a["profile_id"] == profile_id and a["session_id"] == session_id
        ]


def _preview_result(result):
    # The installed MCP SDK uses input_required, elicitation/create, form mode,
    # and continuation fields in tools/call params (not a new RPC method).
    if result.get("isError") is True:
        raise _error(
            "confirmation_unavailable",
            "Сервер отклонил предварительный запрос. Проверьте WRITE_ACTIONS_ENABLED и поддержку form elicitation.",
            502,
        )
    requests = result.get("inputRequests")
    state = result.get("requestState")
    if (
        result.get("resultType") != "input_required"
        or not isinstance(requests, dict)
        or set(requests) != {"confirm"}
        or not isinstance(state, str)
        or not 1 <= len(state) <= 16384
    ):
        raise _error(
            "confirmation_unavailable",
            "Сервер не предоставил безопасное одноразовое подтверждение.",
            502,
        )
    request = requests["confirm"]
    if (
        not isinstance(request, dict)
        or request.get("method") != "elicitation/create"
        or not isinstance(request.get("params"), dict)
    ):
        raise _error(
            "confirmation_unavailable", "Форма подтверждения сервера не поддерживается.", 502
        )
    params = request["params"]
    schema = params.get("requestedSchema")
    if (
        params.get("mode", "form") != "form"
        or not isinstance(schema, dict)
        or schema.get("type") != "object"
        or not isinstance(schema.get("properties"), dict)
        or set(schema["properties"]) != {"confirm"}
        or not isinstance(schema["properties"]["confirm"], dict)
        or schema["properties"]["confirm"].get("type") != "boolean"
        or schema.get("required") != ["confirm"]
    ):
        raise _error(
            "confirmation_unavailable", "Форма подтверждения сервера не поддерживается.", 502
        )
    preview = params.get("message")
    if not isinstance(preview, str) or not preview or len(preview.encode()) > 200000:
        raise _error(
            "confirmation_unavailable", "Предварительный просмотр сервера некорректен.", 502
        )
    return preview, state


_OPERATION_LABELS = {
    "create_draft": "Создать черновик",
    "send_email": "Отправить письмо",
    "reply_email": "Ответить на письмо",
    "move_email": "Переместить письмо",
    "delete_email": "Переместить письмо в корзину",
    "empty_trash": "Безвозвратно очистить корзину",
    "mark_email": "Изменить отметку о прочтении",
}


def _action_preview(operation: str, args: dict[str, Any]) -> str:
    lines = ["Действие: " + _OPERATION_LABELS[operation]]
    if "to" in args:
        lines.extend(
            [
                "Кому: " + ", ".join(args["to"]),
                "Копия: " + (", ".join(args.get("cc", [])) or "нет"),
                "Скрытая копия: " + (", ".join(args.get("bcc", [])) or "нет"),
                "Тема: " + args["subject"],
            ]
        )
    if "mailbox" in args:
        lines.extend(
            [
                "Папка письма: " + args["mailbox"],
                "UID письма: " + str(args["uid"]),
                "UIDVALIDITY: " + args["uidValidity"],
            ]
        )
    if "destination" in args:
        lines.append("Целевая папка: " + args["destination"])
    if "seen" in args:
        lines.append("Отметить письмо как: " + ("прочитанное" if args["seen"] else "непрочитанное"))
    if operation == "delete_email":
        lines.append("Способ удаления: переместить в корзину")
    if "text" in args:
        lines.extend(["", "Полный текст письма:", args["text"]])
    return "\n".join(lines)


def prepare(profile_id, server_id, operation, arguments, session_id):
    args = validate_args(operation, arguments)  # all invalid_arguments precede I/O
    _ownership(profile_id, session_id)
    service = _service()
    with service._LOCK:
        server = deepcopy(_server(profile_id, server_id, operation))
    preview = _action_preview(operation, args)
    request_state = None
    if operation in REMOTE_CONFIRM_TOOLS:
        client = service._McpHttpClient(
            server["url"], _write_key=WRITE_KEY, _operation=operation, _preview=True
        )
        try:
            result = client.request("tools/call", {"name": operation, "arguments": args})
            remote_preview, request_state = _preview_result(result)
            preview += (
                "\n\nПодтверждаемые сервером сведения (недоверенные данные):\n" + remote_preview
            )
        finally:
            client.close()
    from datetime import datetime, timezone

    now = time.time()
    action = {
        "id": secrets.token_urlsafe(32),
        "profile_id": profile_id,
        "session_id": session_id,
        "server_id": server_id,
        "revision": server["revision"],
        "operation": operation,
        "arguments": args,
        "request_state": request_state,
        "preview": preview,
        "status": "pending",
        "created_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
        "expires_at": datetime.fromtimestamp(now + TTL_SECONDS, timezone.utc).isoformat(),
        "expires_epoch": now + TTL_SECONDS,
        "boot_id": _BOOT_ID,
    }
    with service._LOCK, _transaction() as actions:
        _server(profile_id, server_id, operation, server["revision"])
        _ownership(profile_id, session_id)
        # Keep bounded history; never evict a live approval.
        if len(actions) >= MAX_ACTIONS:
            actions[:] = [a for a in actions if a["status"] in {"pending", "running"}]
        if len(actions) >= MAX_ACTIONS:
            raise _error("action_limit", "Достигнут лимит ожидающих подтверждений.", 429)
        actions.append(action)
    return json.dumps(
        {
            "status": "requires_confirmation",
            "action_id": action["id"],
            "operation": operation,
            "preview": preview,
            "confirmation_url": "/mcp",
        },
        ensure_ascii=False,
    )


def _owned_action(actions, identifier, profile_id, session_id):
    action = next(
        (
            a
            for a in actions
            if a["id"] == identifier
            and a["profile_id"] == profile_id
            and a["session_id"] == session_id
        ),
        None,
    )
    if action is None:
        raise _error("action_not_found", "Подтверждение не найдено для этого чата и профиля.", 404)
    return action


def cancel(identifier: str, profile_id: int, session_id: str):
    _ownership(profile_id, session_id)
    with _service()._LOCK, _transaction() as actions:
        action = _owned_action(actions, identifier, profile_id, session_id)
        if action["status"] != "pending":
            raise _error("action_consumed", "Это подтверждение уже использовано или истекло.", 409)
        action["status"] = "cancelled"
        action.pop("request_state", None)
        return _public(action)


def confirm(identifier: str, profile_id: int, session_id: str):
    _ownership(profile_id, session_id)
    service = _service()
    # Hold the configuration lock from recheck through execution; DB transaction
    # serializes claims across requests/processes. Approval is consumed before I/O.
    with service._LOCK:
        with _transaction() as actions:
            action = _owned_action(actions, identifier, profile_id, session_id)
            if action["status"] != "pending":
                raise _error(
                    "action_consumed", "Это подтверждение уже использовано или истекло.", 409
                )
            server = _server(
                profile_id, action["server_id"], action["operation"], action["revision"]
            )
            args = validate_args(action["operation"], action["arguments"])
            saved = deepcopy(action)
            action["status"] = "running"
            action.pop("request_state", None)
        outcome = "unknown"
        client = None
        try:
            operation = saved["operation"]
            params = {"name": operation, "arguments": args}
            if operation in REMOTE_CONFIRM_TOOLS:
                params.update(
                    requestState=saved["request_state"],
                    inputResponses={"confirm": {"action": "accept", "content": {"confirm": True}}},
                )
            client = service._McpHttpClient(
                server["url"], _write_key=WRITE_KEY, _operation=operation
            )
            result = client.request("tools/call", params)
            # Never render remote errors, raw content, or request state in public actions.
            if result.get("isError") is True:
                # Provider failures can arrive after SMTP/IMAP accepted a change.
                # A remote error cannot establish that no side effect occurred.
                outcome = "unknown"
            elif (
                result.get("resultType", "complete") == "complete"
                and isinstance(result.get("content"), list)
                and result["content"]
                and all(
                    isinstance(item, dict)
                    and item.get("type") == "text"
                    and isinstance(item.get("text"), str)
                    for item in result["content"]
                )
            ):
                outcome = "completed"
        except Exception:
            # A timeout/disconnect may occur after a remote side effect. Never retry.
            outcome = "unknown"
        finally:
            if client:
                client.close()
        with _transaction() as actions:
            action = _owned_action(actions, identifier, profile_id, session_id)
            action["status"] = outcome
            action["result"] = {
                "message": {
                    "completed": "Сервер подтвердил выполнение действия.",
                    "failed": "Сервер отклонил действие. Проверьте WRITE_ACTIONS_ENABLED и настройки сервера.",
                    "unknown": "Результат неизвестен. Действие могло выполниться; автоматический повтор запрещён.",
                }[outcome]
            }
            return _public(action)
