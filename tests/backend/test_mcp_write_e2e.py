"""Synthetic CHAT -> pending approval -> privileged confirmation integration."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.core import config
from backend.storage import db
from backend.apps.mcp_client import routes, service as gateway
from backend.apps.chat.service import ChatService, build_messages
from backend.apps.chat.services import ollama_runtime


class MailWriteEndToEndTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db_path = patch.object(db, "DB_PATH", Path(temp.name) / "synthetic-write.sqlite")
        db_path.start()
        self.addCleanup(db_path.stop)
        settings = patch.object(
            config,
            "SETTINGS",
            replace(config.SETTINGS, admin_token="synthetic-write-admin"),
        )
        settings.start()
        self.addCleanup(settings.stop)
        db.init_db()
        self.profile = db.list_profiles()[0]["id"]
        self.session = db.create_session(
            self.profile, title="Synthetic confirmation", model_name="synthetic-model"
        )["id"]
        self.record = gateway.create_server("Synthetic mail", "http://127.0.0.1:3000/mcp")
        with patch.object(
            gateway,
            "_discover",
            return_value={
                "protocol_version": "2026-07-28",
                "server_info": {"name": "Synthetic", "version": "1"},
                "tools": [
                    {"name": name, "input_schema": {"type": "object"}}
                    for name in ["search_emails", "read_email", "create_draft"]
                ],
            },
        ):
            gateway.check_server(self.record["id"])
        gateway.set_profile_enabled(self.record["id"], self.profile, True)
        app = FastAPI()
        app.include_router(routes.router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.headers = {"X-LocalCortex-Admin-Token": "synthetic-write-admin"}

    def test_chat_cannot_write_without_explicit_action_confirmation(self):
        response = self.client.post(
            f"/mcp/servers/{self.record['id']}/write-profiles/{self.profile}",
            headers=self.headers,
            json={"enabled": True},
        )
        self.assertEqual(response.status_code, 200, response.text)
        to = "fixture@example.invalid"
        args = {
            "to": [to],
            "subject": "Synthetic draft",
            "text": "Synthetic body only.",
        }
        calls = []
        native_client = httpx.Client

        def mail_response(req):
            rpc = json.loads(req.content)
            self.assertEqual(rpc["method"], "tools/call")
            self.assertEqual(req.headers["Mcp-Name"], "create_draft")
            self.assertNotIn("X-LocalCortex-Admin-Token", req.headers)
            self.assertEqual(rpc["params"]["arguments"], args)
            calls.append(rpc["params"]["name"])
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": rpc["id"],
                    "result": {
                        "resultType": "complete",
                        "content": [{"type": "text", "text": "Synthetic draft created"}],
                    },
                },
                request=req,
            )

        tool = "mcp_" + self.record["id"] + "_create_draft"
        messages = build_messages(
            role="chat",
            user_query=f"Создай черновик письма на {to} с темой Synthetic draft и текстом Synthetic body only.",
            context=None,
            profile_system_prompt=None,
            transcript=None,
            criteria=[],
            history=[],
        )
        with (
            patch.object(
                gateway.httpx,
                "Client",
                side_effect=lambda *a, **k: native_client(
                    *a, transport=httpx.MockTransport(mail_response), **k
                ),
            ),
            patch.object(
                ollama_runtime,
                "_post_json_with_metal_recovery",
                return_value={
                    "message": {
                        "content": "",
                        "tool_calls": [{"function": {"name": tool, "arguments": args}}],
                    },
                    "done_reason": "stop",
                },
            ) as model,
        ):
            result = ChatService().chat_completion_result(
                "synthetic-model",
                messages,
                settings={},
                profile_id=self.profile,
                session_id=self.session,
            )
            self.assertIn("/mcp", result.content)
            self.assertEqual(
                model.call_count, 1, "Model must stop after creating a pending proposal"
            )
            self.assertEqual(calls, [], "Draft must not be written before the UI confirms")
            params = {"profile_id": self.profile, "session_id": self.session}
            pending = self.client.get("/mcp/actions", headers=self.headers, params=params).json()[
                "actions"
            ]
            self.assertEqual(len(pending), 1)
            action = pending[0]
            self.assertEqual(action["status"], "pending")
            self.assertIn(to, action["preview"])
            self.assertIn("Synthetic body only.", action["preview"])
            self.assertNotIn("request_state", action)
            path = "/mcp/actions/" + action["id"] + "/confirm"
            self.assertEqual(self.client.post(path, json=params).status_code, 403)
            self.assertEqual(calls, [])
            completed = self.client.post(path, headers=self.headers, json=params)
            self.assertEqual(completed.status_code, 200, completed.text)
            self.assertEqual(completed.json()["status"], "completed")
            self.assertEqual(calls, ["create_draft"])
            self.assertEqual(
                self.client.post(path, headers=self.headers, json=params).status_code,
                409,
            )
            self.assertEqual(calls, ["create_draft"])
