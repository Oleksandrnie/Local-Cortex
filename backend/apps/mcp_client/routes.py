from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from backend.security import ADMIN_TOKEN_HEADER, require_admin_token
from backend.apps.mcp_client import service

router = APIRouter(prefix="/mcp", tags=["mcp"])


class ServerInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=80)
    url: str = Field(min_length=1, max_length=512)


class ProfileGrantInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool


def _authorized(token: str | None) -> None:
    require_admin_token(token)


def _translate(error: service.McpError) -> HTTPException:
    return HTTPException(
        status_code=error.status_code, detail={"code": error.code, "message": error.message}
    )


@router.get("/servers")
def list_servers(
    admin_token: str | None = Header(default=None, alias=ADMIN_TOKEN_HEADER),
) -> dict[str, Any]:
    _authorized(admin_token)
    return {"servers": service.list_servers()}


@router.post("/servers")
def add_server(
    req: ServerInput, admin_token: str | None = Header(default=None, alias=ADMIN_TOKEN_HEADER)
) -> dict[str, Any]:
    _authorized(admin_token)
    try:
        return service.create_server(req.name, req.url)
    except service.McpError as exc:
        raise _translate(exc) from exc


@router.patch("/servers/{server_id}")
def edit_server(
    server_id: str,
    req: ServerInput,
    admin_token: str | None = Header(default=None, alias=ADMIN_TOKEN_HEADER),
) -> dict[str, Any]:
    _authorized(admin_token)
    try:
        return service.update_server(server_id, req.name, req.url)
    except service.McpError as exc:
        raise _translate(exc) from exc


@router.post("/servers/{server_id}/profiles/{profile_id}")
def set_profile_grant(
    server_id: str,
    profile_id: int,
    req: ProfileGrantInput,
    admin_token: str | None = Header(default=None, alias=ADMIN_TOKEN_HEADER),
) -> dict[str, Any]:
    _authorized(admin_token)
    try:
        return service.set_profile_enabled(server_id, profile_id, req.enabled)
    except service.McpError as exc:
        raise _translate(exc) from exc


@router.delete("/servers/{server_id}")
def remove_server(
    server_id: str, admin_token: str | None = Header(default=None, alias=ADMIN_TOKEN_HEADER)
) -> dict[str, bool]:
    _authorized(admin_token)
    if not service.delete_server(server_id):
        raise HTTPException(
            status_code=404, detail={"code": "not_found", "message": "MCP-сервер не найден."}
        )
    return {"deleted": True}


@router.post("/servers/{server_id}/check")
def check_server(
    server_id: str, admin_token: str | None = Header(default=None, alias=ADMIN_TOKEN_HEADER)
) -> dict[str, Any]:
    _authorized(admin_token)
    try:
        return service.check_server(server_id)
    except service.McpError as exc:
        raise _translate(exc) from exc


@router.post("/servers/{server_id}/write-profiles/{profile_id}")
def set_write_profile_grant(
    server_id: str,
    profile_id: int,
    req: ProfileGrantInput,
    admin_token: str | None = Header(default=None, alias=ADMIN_TOKEN_HEADER),
) -> dict[str, Any]:
    _authorized(admin_token)
    try:
        return service.set_write_profile_enabled(server_id, profile_id, req.enabled)
    except service.McpError as exc:
        raise _translate(exc) from exc


class ActionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    profile_id: int = Field(gt=0)
    session_id: str = Field(min_length=1, max_length=128)


@router.get("/actions")
def list_actions(
    profile_id: int,
    session_id: str,
    admin_token: str | None = Header(default=None, alias=ADMIN_TOKEN_HEADER),
) -> dict[str, Any]:
    _authorized(admin_token)
    try:
        return {"actions": service.list_actions(profile_id, session_id)}
    except service.McpError as exc:
        raise _translate(exc) from exc


@router.post("/actions/{action_id}/confirm")
def confirm_action(
    action_id: str,
    req: ActionInput,
    admin_token: str | None = Header(default=None, alias=ADMIN_TOKEN_HEADER),
) -> dict[str, Any]:
    _authorized(admin_token)
    try:
        return service.confirm_action(action_id, req.profile_id, req.session_id)
    except service.McpError as exc:
        raise _translate(exc) from exc


@router.post("/actions/{action_id}/cancel")
def cancel_action(
    action_id: str,
    req: ActionInput,
    admin_token: str | None = Header(default=None, alias=ADMIN_TOKEN_HEADER),
) -> dict[str, Any]:
    _authorized(admin_token)
    try:
        return service.cancel_action(action_id, req.profile_id, req.session_id)
    except service.McpError as exc:
        raise _translate(exc) from exc
