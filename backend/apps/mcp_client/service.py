from __future__ import annotations

import ipaddress
import json
import math
import re
import threading
import secrets
import time
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from backend.storage import db
from backend.apps.mcp_client.actions import (
    WRITE_TOOLS as _WRITE_TOOLS,
    REMOTE_CONFIRM_TOOLS as _REMOTE_CONFIRM_TOOLS,
    WRITE_KEY as _WRITE_KEY,
)

SETTING_KEY = "mcp.servers.v1"
MAX_SERVERS = 8
MAX_NAME = 80
MAX_URL = 512
MAX_RESPONSE_BYTES = 512 * 1024
MAX_TOOLS = 100
MAX_PAGES = 4
TIMEOUT_SECONDS = 5.0
PROBE_DEADLINE_SECONDS = 15.0
PROTOCOL_VERSION = "2026-07-28"
SUPPORTED_VERSIONS = {"2026-07-28"}
_LOCK = threading.RLock()
_PROBES = threading.BoundedSemaphore(2)


class McpError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def canonicalize_url(raw: str) -> str:
    if not isinstance(raw, str) or not raw or len(raw) > MAX_URL:
        raise McpError("invalid_url", "Укажите корректный адрес MCP-сервера.")
    if any(ord(char) < 32 or char == "\\" for char in raw):
        raise McpError("invalid_url", "Адрес MCP-сервера содержит недопустимые символы.")
    try:
        parts = urlsplit(raw)
        port = parts.port
    except ValueError as exc:
        raise McpError("invalid_url", "Укажите корректный адрес MCP-сервера.") from exc
    if (
        parts.scheme.lower() != "http"
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
    ):
        raise McpError("invalid_url", "Разрешён только HTTP адрес локального MCP-сервера.")
    if parts.query or parts.fragment or len(parts.path) > 256 or not parts.path.startswith("/"):
        raise McpError("invalid_url", "Путь адреса некорректен; query и fragment запрещены.")
    if not re.fullmatch(r"/[A-Za-z0-9._~/-]*", parts.path) or any(
        part in {".", ".."} for part in parts.path.split("/")
    ):
        raise McpError("invalid_url", "Путь MCP-сервера содержит недопустимые символы.")
    host = parts.hostname.lower().rstrip(".")
    if host == "localhost":
        host = "127.0.0.1"
    else:
        try:
            parsed_ip = ipaddress.ip_address(host)
        except ValueError as exc:
            raise McpError("invalid_url", "Разрешены только 127.0.0.1 или localhost.") from exc
        if not isinstance(parsed_ip, ipaddress.IPv4Address) or str(parsed_ip) != "127.0.0.1":
            raise McpError("invalid_url", "Разрешены только 127.0.0.1 или localhost.")
    if port is None:
        port = 80
    if not 1 <= port <= 65535:
        raise McpError("invalid_url", "Порт должен быть от 1 до 65535.")
    path = parts.path or "/"
    return urlunsplit(("http", f"{host}:{port}", path, "", ""))


def _read_servers() -> list[dict[str, Any]]:
    with _LOCK:
        raw = db.get_app_setting(SETTING_KEY, "[]") or "[]"
        try:
            value = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return []
        return value if isinstance(value, list) else []


def list_servers() -> list[dict[str, Any]]:
    return [_public(item) for item in _read_servers() if isinstance(item, dict) and "id" in item]


def _save_servers(servers: list[dict[str, Any]]) -> None:
    db.set_app_setting(SETTING_KEY, json.dumps(servers, ensure_ascii=False, separators=(",", ":")))


def _public(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": item["id"],
        "name": item["name"],
        "url": item["url"],
        "status": item.get("status", "unchecked"),
        "checked_at": item.get("checked_at"),
        "error": item.get("error"),
        "protocol_version": item.get("protocol_version"),
        "server_info": item.get("server_info"),
        "tools": item.get("tools", []),
        "enabled_profile_ids": _enabled_profile_ids(item),
        "execution_enabled": bool(_enabled_profile_ids(item)),
        # Server-wide summary: write mode means at least one effective profile grant.
        # Per-profile authorization always uses the explicit read/write ID lists.
        "execution_mode": "mail_confirmed_write" if _write_profile_ids(item) else "mail_read_only",
        "write_enabled_profile_ids": _write_profile_ids(item),
    }


def _enabled_profile_ids(item: dict[str, Any]) -> list[int]:
    raw = item.get("enabled_profile_ids", [])
    if not isinstance(raw, list):
        return []
    return sorted({v for v in raw if type(v) is int and v > 0})


def _write_profile_ids(item: dict[str, Any]) -> list[int]:
    raw = item.get("write_enabled_profile_ids", [])
    return (
        sorted({v for v in raw if type(v) is int and v in _enabled_profile_ids(item)})
        if isinstance(raw, list)
        else []
    )


def set_write_profile_enabled(identifier: str, profile_id: int, enabled: bool) -> dict[str, Any]:
    if not _profile_exists(profile_id):
        raise McpError("profile_not_found", "Профиль не найден.", 404)
    with _LOCK:
        servers = _read_servers()
        item = next((s for s in servers if s.get("id") == identifier), None)
        if item is None:
            raise McpError("not_found", "MCP-сервер не найден.", 404)
        if enabled and profile_id not in _enabled_profile_ids(item):
            raise McpError(
                "grant_required", "Сначала разрешите чтение почты для этого профиля.", 403
            )
        ids = set(_write_profile_ids(item))
        ids.add(profile_id) if enabled else ids.discard(profile_id)
        item["write_enabled_profile_ids"] = sorted(ids)
        item["revision"] = secrets.token_hex(16)
        _save_servers(servers)
        return _public(item)


def _profile_exists(profile_id: int) -> bool:
    profile = db.get_profile(profile_id)
    return bool(profile and profile.get("is_active", 1))


def set_profile_enabled(identifier: str, profile_id: int, enabled: bool) -> dict[str, Any]:
    if not _profile_exists(profile_id):
        raise McpError("profile_not_found", "Профиль не найден.", 404)
    with _LOCK:
        servers = _read_servers()
        item = next((entry for entry in servers if entry.get("id") == identifier), None)
        if item is None:
            raise McpError("not_found", "MCP-сервер не найден.", 404)
        ids = set(_enabled_profile_ids(item))
        if enabled:
            ids.add(profile_id)
        else:
            ids.discard(profile_id)
        item["enabled_profile_ids"] = sorted(ids)
        if not enabled:
            item["write_enabled_profile_ids"] = [
                v for v in _write_profile_ids(item) if v != profile_id
            ]
        item["revision"] = secrets.token_hex(16)
        _save_servers(servers)
        return _public(item)


def _clean_name(value: Any) -> str:
    name = " ".join(str(value or "").split())
    if not name or len(name) > MAX_NAME:
        raise McpError("invalid_name", "Название должно содержать от 1 до 80 символов.")
    return name


def _new_record(name: str, url: str, identifier: str) -> dict[str, Any]:
    import uuid

    return {
        "id": identifier,
        "revision": uuid.uuid4().hex,
        "name": name,
        "url": url,
        "status": "unchecked",
        "checked_at": None,
        "error": None,
        "protocol_version": None,
        "server_info": None,
        "tools": [],
        "enabled_profile_ids": [],
        "write_enabled_profile_ids": [],
    }


def create_server(name: Any, url: Any) -> dict[str, Any]:
    clean_name = _clean_name(name)
    clean_url = canonicalize_url(url)
    with _LOCK:
        servers = _read_servers()
        if len(servers) >= MAX_SERVERS:
            raise McpError("server_limit", "Достигнут лимит MCP-серверов.", 409)
        import uuid

        item = _new_record(clean_name, clean_url, uuid.uuid4().hex)
        servers.append(item)
        _save_servers(servers)
        return _public(item)


def update_server(identifier: str, name: Any, url: Any) -> dict[str, Any]:
    clean_name = _clean_name(name)
    clean_url = canonicalize_url(url)
    with _LOCK:
        servers = _read_servers()
        for index, item in enumerate(servers):
            if item.get("id") == identifier:
                replacement = _new_record(clean_name, clean_url, identifier)
                servers[index] = replacement
                _save_servers(servers)
                return _public(replacement)
    raise McpError("not_found", "MCP-сервер не найден.", 404)


def delete_server(identifier: str) -> bool:
    with _LOCK:
        servers = _read_servers()
        filtered = [item for item in servers if item.get("id") != identifier]
        if len(filtered) == len(servers):
            return False
        _save_servers(filtered)
    return True


def _bounded_json(value: Any, depth: int = 0, *, max_string: int = 8192) -> bool:
    if depth > 8:
        return False
    if isinstance(value, float):
        return math.isfinite(value)
    if value is None or isinstance(value, (bool, int)):
        return True
    if isinstance(value, str):
        return len(value.encode("utf-8")) <= max_string
    if isinstance(value, list):
        return len(value) <= 256 and all(
            _bounded_json(item, depth + 1, max_string=max_string) for item in value
        )
    if isinstance(value, dict):
        return len(value) <= 256 and all(
            isinstance(k, str)
            and len(k) <= 256
            and _bounded_json(v, depth + 1, max_string=max_string)
            for k, v in value.items()
        )
    return False


def _parse_response(content_type: str, body: bytes, request_id: int | None) -> list[dict[str, Any]]:
    if len(body) > MAX_RESPONSE_BYTES:
        raise McpError("response_too_large", "MCP-сервер вернул слишком большой ответ.", 502)
    media_type = content_type.partition(";")[0].strip().lower()
    if media_type not in {"application/json", "text/event-stream"}:
        raise McpError("invalid_response", "MCP-сервер вернул неподдерживаемый тип ответа.", 502)
    text = body.decode("utf-8", errors="strict")
    messages: list[dict[str, Any]] = []
    if media_type == "text/event-stream":
        for block in text.replace("\r\n", "\n").split("\n\n"):
            data_lines = [
                line[5:].lstrip() for line in block.splitlines() if line.startswith("data:")
            ]
            if not data_lines:
                continue
            data = json.loads("\n".join(data_lines))
            if isinstance(data, dict):
                messages.append(data)
    else:
        data = json.loads(text)
        if isinstance(data, dict):
            messages.append(data)
    if request_id is not None:
        messages = [m for m in messages if type(m.get("id")) is int and m.get("id") == request_id]
        if len(messages) != 1:
            raise McpError("invalid_response", "MCP-сервер вернул некорректный ответ.", 502)
        message = messages[0]
        if message.get("jsonrpc") != "2.0" or ("result" in message) == ("error" in message):
            raise McpError("invalid_response", "MCP-сервер вернул некорректный ответ.", 502)
    return messages


class _McpHttpClient:
    def __init__(
        self,
        url: str,
        *,
        trusted_read_call: bool = False,
        _write_key: object = None,
        _operation: str | None = None,
        _preview: bool = False,
    ) -> None:
        self.url = url
        self.session_id: str | None = None
        self.version = PROTOCOL_VERSION
        self._client = httpx.Client(
            timeout=httpx.Timeout(TIMEOUT_SECONDS), follow_redirects=False, trust_env=False
        )
        self._next_id = 1
        self.total_bytes = 0
        self.deadline = time.monotonic() + PROBE_DEADLINE_SECONDS
        self._trusted_read_call = trusted_read_call
        self._write_operation = (
            _operation if _write_key is _WRITE_KEY and _operation in _WRITE_TOOLS else None
        )
        self._preview = _preview and self._write_operation in _REMOTE_CONFIRM_TOOLS

    def close(self) -> None:
        self._client.close()

    def _post(self, payload: dict[str, Any], *, request_id: int | None) -> dict[str, Any] | None:
        method = payload.get("method")
        allowed = {"server/discover", "tools/list"}
        if self._trusted_read_call or self._write_operation:
            allowed.add("tools/call")
        if method not in allowed:
            raise McpError("method_denied", "Этот MCP-метод запрещён для проверки.", 400)
        params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        headers["MCP-Protocol-Version"] = self.version
        headers["Mcp-Method"] = str(method)
        if method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name):
                raise McpError("tool_denied", "Этот почтовый инструмент запрещён.", 403)
            if self._write_operation:
                if name != self._write_operation or (
                    self._preview and name not in _REMOTE_CONFIRM_TOOLS
                ):
                    raise McpError("tool_denied", "Этот почтовый инструмент запрещён.", 403)
            elif name not in _MAIL_TOOLS:
                raise McpError("tool_denied", "Этот почтовый инструмент запрещён.", 403)
            headers["Mcp-Name"] = name
        meta = {
            "io.modelcontextprotocol/protocolVersion": self.version,
            "io.modelcontextprotocol/clientInfo": {"name": "localCortex", "version": "1.0"},
            "io.modelcontextprotocol/clientCapabilities": {"elicitation": {"form": {}}}
            if self._write_operation in _REMOTE_CONFIRM_TOOLS
            else {},
        }
        params = {**params, "_meta": meta}
        wire_payload = {**payload, "params": params}
        try:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise McpError(
                    "probe_timeout", "Проверка MCP-сервера превысила лимит времени.", 504
                )
            self._client.timeout = httpx.Timeout(min(TIMEOUT_SECONDS, remaining))
            with self._client.stream(
                "POST", self.url, headers=headers, content=json.dumps(wire_payload).encode("utf-8")
            ) as response:
                if response.is_redirect:
                    raise McpError(
                        "redirect_denied",
                        "MCP-сервер перенаправил запрос; перенаправления запрещены.",
                        502,
                    )
                if response.status_code == 202:
                    return None
                if response.status_code not in {200, 400, 404}:
                    raise McpError(
                        "server_unavailable", "Не удалось получить ответ от MCP-сервера.", 502
                    )
                if response.headers.get("Content-Encoding", "identity").lower() not in {
                    "identity",
                    "",
                }:
                    raise McpError(
                        "invalid_response", "Сжатые ответы MCP-сервера не поддерживаются.", 502
                    )
                chunks: list[bytes] = []
                size = 0
                if response.is_stream_consumed:
                    chunks.append(response.content)
                    size = len(response.content)
                    self.total_bytes += size
                else:
                    for chunk in response.iter_raw():
                        if time.monotonic() > self.deadline:
                            raise McpError(
                                "probe_timeout",
                                "Проверка MCP-сервера превысила лимит времени.",
                                504,
                            )
                        size += len(chunk)
                        self.total_bytes += len(chunk)
                        if size > MAX_RESPONSE_BYTES or self.total_bytes > MAX_RESPONSE_BYTES:
                            raise McpError(
                                "response_too_large",
                                "MCP-сервер вернул слишком большой ответ.",
                                502,
                            )
                        chunks.append(chunk)
                        if (
                            response.headers.get("content-type", "")
                            .partition(";")[0]
                            .strip()
                            .lower()
                            == "text/event-stream"
                        ):
                            # A final response completes this request even if the server
                            # keeps the SSE connection open. Only parse complete frames.
                            buffered = b"".join(chunks).replace(b"\r\n", b"\n")
                            boundary = buffered.rfind(b"\n\n")
                            if boundary >= 0:
                                complete = buffered[: boundary + 2]
                                events = _parse_response("text/event-stream", complete, None)
                                if any(
                                    type(event.get("id")) is int and event["id"] == request_id
                                    for event in events
                                ):
                                    chunks = [complete]
                                    break
                if size > MAX_RESPONSE_BYTES or self.total_bytes > MAX_RESPONSE_BYTES:
                    raise McpError(
                        "response_too_large", "MCP-сервер вернул слишком большой ответ.", 502
                    )
                if time.monotonic() > self.deadline:
                    raise McpError(
                        "probe_timeout", "Проверка MCP-сервера превысила лимит времени.", 504
                    )
                messages = _parse_response(
                    response.headers.get("content-type", ""), b"".join(chunks), request_id
                )
        except McpError:
            raise
        except (httpx.HTTPError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise McpError(
                "server_unavailable", "MCP-сервер недоступен или вернул некорректный ответ.", 502
            ) from exc
        for message in messages:
            if message.get("error"):
                error = message.get("error") if isinstance(message.get("error"), dict) else {}
                if error.get("code") == -32601:
                    raise McpError(
                        "incompatible_protocol",
                        "MCP-сервер не поддерживает получение метаданных по протоколу 2026-07-28.",
                        502,
                    )
                if error.get("code") == -32022:
                    error_data = error.get("data") if isinstance(error.get("data"), dict) else {}
                    supported = error_data.get("supported")
                    if isinstance(supported, list):
                        return {"__unsupported_versions": supported}
                raise McpError("protocol_error", "MCP-сервер отклонил запрос.", 502)
            result = message.get("result")
            if isinstance(result, dict):
                if result.get("resultType", "complete") != "complete" and not (
                    self._preview and result.get("resultType") == "input_required"
                ):
                    raise McpError(
                        "invalid_response",
                        "Проверка MCP не поддерживает дополнительные запросы ввода.",
                        502,
                    )
                if isinstance(message.get("_meta"), dict):
                    result["__response_meta"] = message["_meta"]
                return result
        raise McpError("invalid_response", "MCP-сервер вернул некорректный ответ.", 502)

    def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "tools/call" and not (self._trusted_read_call or self._write_operation):
            raise McpError("method_denied", "Этот MCP-метод запрещён.", 400)
        request_id = self._next_id
        self._next_id += 1
        result = self._post(
            {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params},
            request_id=request_id,
        )
        if result is None:
            raise McpError("invalid_response", "MCP-сервер не вернул результат запроса.", 502)
        supported = result.pop("__unsupported_versions", None)
        if supported is not None:
            if self._write_operation:
                raise McpError(
                    "incompatible_protocol",
                    "Подтверждённые операции требуют MCP 2026-07-28; повтор запрещён.",
                    502,
                )
            candidates = [
                version
                for version in supported
                if isinstance(version, str) and version in SUPPORTED_VERSIONS
            ]
            if not candidates:
                raise McpError(
                    "incompatible_protocol", "Версия протокола MCP-сервера не поддерживается.", 502
                )
            self.version = max(candidates)
            result = self._post(
                {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params},
                request_id=request_id,
            )
            if result is None or "__unsupported_versions" in result:
                raise McpError(
                    "incompatible_protocol",
                    "MCP-сервер не принял согласованную версию протокола.",
                    502,
                )
        return result

    def notify(self, method: str) -> None:
        self._post({"jsonrpc": "2.0", "method": method}, request_id=None)


def _metadata_text(value: Any, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())[:limit]


def _discover(url: str) -> dict[str, Any]:
    client = _McpHttpClient(url)
    try:
        discovery = client.request("server/discover", {})
        supported_versions = discovery.get("supportedVersions")
        if not isinstance(supported_versions, list):
            raise McpError(
                "incompatible_protocol", "Версия протокола MCP-сервера не поддерживается.", 502
            )
        candidates = [
            version
            for version in supported_versions
            if isinstance(version, str) and version in SUPPORTED_VERSIONS
        ]
        if not candidates:
            raise McpError(
                "incompatible_protocol", "Версия протокола MCP-сервера не поддерживается.", 502
            )
        client.version = max(candidates)
        metadata = discovery.get("_meta") if isinstance(discovery.get("_meta"), dict) else {}
        server_info = metadata.get("io.modelcontextprotocol/serverInfo")
        server_info = server_info if isinstance(server_info, dict) else {}
        capabilities = discovery.get("capabilities")
        if not isinstance(capabilities, dict) or not isinstance(capabilities.get("tools"), dict):
            raise McpError(
                "tools_unavailable", "MCP-сервер не объявляет поддержку инструментов.", 502
            )
        tools: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        cursor: str | None = None
        for _ in range(MAX_PAGES):
            params = {"cursor": cursor} if cursor else {}
            result = client.request("tools/list", params)
            page = result.get("tools")
            if not isinstance(page, list):
                raise McpError(
                    "invalid_response", "MCP-сервер вернул некорректный список инструментов.", 502
                )
            for entry in page:
                if not isinstance(entry, dict):
                    continue
                raw_name = entry.get("name")
                name = _metadata_text(raw_name, 128)
                description = _metadata_text(entry.get("description"), 2048)
                schema = entry.get("inputSchema")
                if (
                    not isinstance(raw_name, str)
                    or not name
                    or len(raw_name) > 128
                    or name != raw_name.strip()
                    or name in seen_names
                    or not isinstance(schema, dict)
                    or schema.get("type") != "object"
                    or not _bounded_json(schema)
                ):
                    continue
                if len(json.dumps(schema, ensure_ascii=False)) > 32768:
                    continue
                tools.append({"name": name, "description": description, "input_schema": schema})
                seen_names.add(name)
                if len(tools) > MAX_TOOLS:
                    raise McpError(
                        "tool_limit", "MCP-сервер опубликовал слишком много инструментов.", 502
                    )
                if sum(len(json.dumps(tool, ensure_ascii=False)) for tool in tools) > 256 * 1024:
                    raise McpError(
                        "metadata_too_large",
                        "Метаданные MCP-сервера превышают допустимый размер.",
                        502,
                    )
            next_cursor = result.get("nextCursor")
            if not next_cursor:
                break
            if not isinstance(next_cursor, str) or len(next_cursor) > 256:
                raise McpError("invalid_response", "MCP-сервер вернул некорректный cursor.", 502)
            cursor = next_cursor
        else:
            if cursor:
                raise McpError("page_limit", "Список инструментов превышает лимит страниц.", 502)
        return {
            "protocol_version": client.version,
            "server_info": {
                "name": _metadata_text(server_info.get("name"), 128),
                "version": _metadata_text(server_info.get("version"), 64),
            },
            "tools": tools,
        }
    finally:
        client.close()


def check_server(identifier: str) -> dict[str, Any]:
    if not _PROBES.acquire(blocking=False):
        raise McpError(
            "probe_busy", "Сейчас выполняется максимальное число проверок MCP-серверов.", 429
        )
    try:
        return _check_server(identifier)
    finally:
        _PROBES.release()


_MAIL_TOOLS: dict[str, tuple[str, dict[str, Any]]] = {
    "health_check": (
        "Check mail service health; optionally check IMAP.",
        {
            "type": "object",
            "properties": {"checkImap": {"type": "boolean"}},
            "additionalProperties": False,
        },
    ),
    "list_mailboxes": (
        "List mailboxes",
        {"type": "object", "properties": {}, "additionalProperties": False},
    ),
    "search_emails": (
        "Search mail by mailbox, sender, subject, text, read state, and result limit.",
        {
            "type": "object",
            "properties": {
                "mailbox": {"type": "string", "maxLength": 256},
                "text": {"type": "string", "maxLength": 256},
                "from": {"type": "string", "maxLength": 254},
                "subject": {"type": "string", "maxLength": 256},
                "seen": {"type": "boolean"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
            },
            "required": ["mailbox"],
            "additionalProperties": False,
        },
    ),
    "read_email": (
        "Read one email by mailbox, UID, and UID validity.",
        {
            "type": "object",
            "properties": {
                "mailbox": {"type": "string", "maxLength": 256},
                "uid": {"type": "integer", "minimum": 1, "maximum": 4294967295},
                "uidValidity": {"type": "string", "pattern": "^[0-9]{1,20}$"},
            },
            "required": ["mailbox", "uid", "uidValidity"],
            "additionalProperties": False,
        },
    ),
}
_READ_BUDGET = threading.BoundedSemaphore(4)


def get_read_tools(profile_id: int) -> list[dict[str, Any]]:
    """Return fixed, backend-authored mail read tool specs for explicitly granted servers."""
    if not _profile_exists(profile_id):
        return []
    output = []
    for server in _read_servers():
        if not isinstance(server, dict) or profile_id not in _enabled_profile_ids(server):
            continue
        sid = server.get("id")
        if not isinstance(sid, str):
            continue
        # Discovery is informational; only names from the immutable read allowlist are executable.
        discovered = {t.get("name") for t in server.get("tools", []) if isinstance(t, dict)}
        for remote_name, (description, schema) in _MAIL_TOOLS.items():
            if remote_name not in discovered:
                continue
            output.append(
                {
                    "type": "function",
                    "function": {
                        "name": f"mcp_{sid}_{remote_name}",
                        "description": description,
                        "parameters": deepcopy(schema),
                    },
                }
            )
    return output


def _validate_mail_args(tool_name: str, arguments: Any) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        raise McpError("invalid_arguments", "Параметры почтового запроса должны быть объектом.")
    allowed = {
        "list_mailboxes": set(),
        "health_check": {"checkImap"},
        "search_emails": {"mailbox", "text", "from", "subject", "seen", "limit"},
        "read_email": {"mailbox", "uid", "uidValidity"},
    }[tool_name]
    if set(arguments) - allowed:
        raise McpError("invalid_arguments", "Параметры почтового запроса некорректны.")
    out = dict(arguments)
    if tool_name not in {"list_mailboxes", "health_check"} and (
        not isinstance(out.get("mailbox"), str)
        or not 1 <= len(out["mailbox"]) <= 256
        or any(ord(char) < 32 or ord(char) == 127 for char in out["mailbox"])
    ):
        raise McpError("invalid_arguments", "Укажите корректный почтовый ящик.")
    limits = {"text": 256, "from": 254, "subject": 256}
    for key, maximum in limits.items():
        if key in out and (not isinstance(out[key], str) or len(out[key]) > maximum):
            raise McpError("invalid_arguments", "Параметры почтового поиска некорректны.")
    if "checkImap" in out and type(out["checkImap"]) is not bool:
        raise McpError("invalid_arguments", "checkImap должен быть логическим значением.")
    if "seen" in out and type(out["seen"]) is not bool:
        raise McpError("invalid_arguments", "Параметры почтового поиска некорректны.")
    if "limit" in out and (type(out["limit"]) is not int or not 1 <= out["limit"] <= 50):
        raise McpError("invalid_arguments", "Параметры почтового поиска некорректны.")
    if tool_name == "read_email":
        if type(out.get("uid")) is not int or not 1 <= out["uid"] <= 4294967295:
            raise McpError("invalid_arguments", "UID письма некорректен.")
        value = out.get("uidValidity")
        if not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,20}", value):
            raise McpError("invalid_arguments", "UID validity письма некорректен.")
    if tool_name == "search_emails":
        out.setdefault("limit", 20)
    return out


def call_read_tool(profile_id: int, name: str, arguments: dict[str, Any]) -> str:
    """Execute a granted, fixed read-only mail tool and return bounded JSON text."""
    match = re.fullmatch(
        r"mcp_([0-9a-f]{32})_(health_check|list_mailboxes|search_emails|read_email)", str(name)
    )
    if not match:
        raise McpError("tool_denied", "Этот почтовый инструмент запрещён.", 403)
    server_id, remote_name = match.groups()
    args = _validate_mail_args(remote_name, arguments)
    server = next(
        (s for s in _read_servers() if isinstance(s, dict) and s.get("id") == server_id), None
    )
    if not server or profile_id not in _enabled_profile_ids(server):
        raise McpError("grant_required", "Для этого профиля нет разрешения на чтение почты.", 403)
    if not _profile_exists(profile_id):
        raise McpError("profile_not_found", "Профиль не найден.", 404)
    if not any(
        isinstance(t, dict) and t.get("name") == remote_name for t in server.get("tools", [])
    ):
        raise McpError("tool_unavailable", "Почтовый инструмент не опубликован сервером.", 404)
    if not _READ_BUDGET.acquire(blocking=False):
        raise McpError("read_busy", "Достигнут лимит одновременных запросов к почте.", 429)
    client = None
    try:
        client = _McpHttpClient(server["url"], trusted_read_call=True)
        result = client.request("tools/call", {"name": remote_name, "arguments": args})
        if result.get("isError") is True:
            raise McpError(
                "mail_read_failed", "Почтовый сервер не смог выполнить запрос чтения.", 502
            )
        if (
            not _bounded_json(result, max_string=64 * 1024)
            or len(json.dumps(result, ensure_ascii=False).encode("utf-8")) > 64 * 1024
        ):
            raise McpError("response_too_large", "Результат чтения почты слишком велик.", 502)
        return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    finally:
        if client is not None:
            client.close()
        _READ_BUDGET.release()


def _check_server(identifier: str) -> dict[str, Any]:
    with _LOCK:
        servers = _read_servers()
        item = next((entry for entry in servers if entry.get("id") == identifier), None)
        if item is None:
            raise McpError("not_found", "MCP-сервер не найден.", 404)
        original_url = item["url"]
        original_revision = item.get("revision")
    try:
        result = _discover(original_url)
        patch = {"status": "connected", "error": None, **result}
    except McpError as exc:
        patch = {
            "status": "error",
            "error": {"code": exc.code, "message": exc.message},
            "protocol_version": None,
            "server_info": None,
            "tools": [],
        }
    except Exception:
        patch = {
            "status": "error",
            "error": {"code": "discovery_failed", "message": "Не удалось проверить MCP-сервер."},
            "protocol_version": None,
            "server_info": None,
            "tools": [],
        }
    with _LOCK:
        servers = _read_servers()
        for index, current in enumerate(servers):
            if current.get("id") == identifier and current.get("revision") == original_revision:
                current.update(patch)
                current["checked_at"] = datetime.now(timezone.utc).isoformat()
                servers[index] = current
                _save_servers(servers)
                return _public(current)
    raise McpError(
        "configuration_changed", "Настройки MCP-сервера изменились во время проверки.", 409
    )


# Fixed write vocabulary is authored locally; discovery never supplies executable schemas.


def get_mail_tools(profile_id: int) -> list[dict[str, Any]]:
    output = get_read_tools(profile_id)
    if not _profile_exists(profile_id):
        return output
    for server in _read_servers():
        if profile_id not in _write_profile_ids(server):
            continue
        discovered = {t.get("name") for t in server.get("tools", []) if isinstance(t, dict)}
        for operation, (description, schema) in _WRITE_TOOLS.items():
            if operation in discovered:
                output.append(
                    {
                        "type": "function",
                        "function": {
                            "name": f"mcp_{server['id']}_{operation}",
                            "description": description,
                            "parameters": deepcopy(schema),
                        },
                    }
                )
    return output


def call_mail_tool(
    profile_id: int, name: str, arguments: dict[str, Any], session_id: str | None = None
) -> str:
    from backend.apps.mcp_client import actions

    match = re.fullmatch(r"mcp_([0-9a-f]{32})_([a-z_]+)", str(name))
    if not match:
        raise McpError("tool_denied", "Этот почтовый инструмент запрещён.", 403)
    server_id, operation = match.groups()
    if operation in _MAIL_TOOLS:
        if session_id is not None:
            actions._ownership(profile_id, session_id)
        return call_read_tool(profile_id, name, arguments)
    if operation not in _WRITE_TOOLS:
        raise McpError("tool_denied", "Этот почтовый инструмент запрещён.", 403)
    return actions.prepare(profile_id, server_id, operation, arguments, session_id)


def list_actions(profile_id: int, session_id: str) -> list[dict[str, Any]]:
    from backend.apps.mcp_client.actions import list_actions as implementation

    return implementation(profile_id, session_id)


def confirm_action(identifier: str, profile_id: int, session_id: str) -> dict[str, Any]:
    from backend.apps.mcp_client.actions import confirm

    return confirm(identifier, profile_id, session_id)


def cancel_action(identifier: str, profile_id: int, session_id: str) -> dict[str, Any]:
    from backend.apps.mcp_client.actions import cancel

    return cancel(identifier, profile_id, session_id)
