from __future__ import annotations

import json
import tempfile
import threading
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.storage import db
from backend.apps.mcp_client import service, actions, routes

REF = {"mailbox": "INBOX", "uid": 7, "uidValidity": "99"}
COMPOSE = {
    "to": ["recipient@example.invalid"],
    "cc": ["copy@example.invalid"],
    "bcc": ["hidden@example.invalid"],
    "subject": "Synthetic subject",
    "text": "Full synthetic body\nSecond line",
}
ARGS = {
    "create_draft": COMPOSE,
    "send_email": COMPOSE,
    "reply_email": {**REF, "text": "Synthetic reply"},
    "move_email": {**REF, "destination": "Archive"},
    "delete_email": REF,
    "empty_trash": {},
    "mark_email": {**REF, "seen": True},
}


def preview_result(
    message="Synthetic exact preview: Trash; count 2; UIDVALIDITY 99; UID digest synthetic",
):
    return {
        "resultType": "input_required",
        "requestState": "synthetic-signed-state",
        "inputRequests": {
            "confirm": {
                "method": "elicitation/create",
                "params": {
                    "mode": "form",
                    "message": message,
                    "requestedSchema": {
                        "type": "object",
                        "properties": {"confirm": {"type": "boolean"}},
                        "required": ["confirm"],
                    },
                },
            }
        },
    }


class MailWriteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path_patch = patch.object(db, "DB_PATH", Path(temp.name) / "synthetic.db")
        path_patch.start()
        self.addCleanup(path_patch.stop)
        db.init_db()
        self.profile_id = db.list_profiles()[0]["id"]
        self.session_id = db.create_session(self.profile_id, "Synthetic chat", "synthetic")["id"]
        self.server = service.create_server("Synthetic mail", "http://127.0.0.1:3000/mcp")
        self.sid = self.server["id"]
        servers = service._read_servers()
        servers[0]["tools"] = [{"name": n} for n in [*service._MAIL_TOOLS, *actions.WRITE_TOOLS]]
        service._save_servers(servers)
        service.set_profile_enabled(self.sid, self.profile_id, True)
        service.set_write_profile_enabled(self.sid, self.profile_id, True)
        self.calls = []
        self.effects = []
        self.mode = "ok"
        original = httpx.Client

        def client(*args, **kwargs):
            def handle(request):
                payload = json.loads(request.content)
                self.calls.append((request, payload))
                p = payload["params"]
                operation = p["name"]
                if operation in actions.REMOTE_CONFIRM_TOOLS:
                    assert p["_meta"]["io.modelcontextprotocol/clientCapabilities"] == {
                        "elicitation": {"form": {}}
                    }
                    if "requestState" not in p:
                        if self.mode == "no_elicitation":
                            result = {
                                "isError": True,
                                "content": [{"type": "text", "text": "untrusted secret detail"}],
                            }
                        elif self.mode == "bad_schema":
                            result = preview_result()
                            result["inputRequests"]["confirm"]["params"]["requestedSchema"][
                                "properties"
                            ]["extra"] = {"type": "string"}
                        else:
                            result = preview_result()
                        return httpx.Response(
                            200, json={"jsonrpc": "2.0", "id": payload["id"], "result": result}
                        )
                    assert p["requestState"] == "synthetic-signed-state"
                    assert p["inputResponses"] == {
                        "confirm": {"action": "accept", "content": {"confirm": True}}
                    }
                self.effects.append(deepcopy(p))
                if self.mode == "timeout":
                    raise httpx.ReadTimeout("synthetic ambiguous disconnect")
                if self.mode == "unsupported":
                    return httpx.Response(
                        400,
                        json={
                            "jsonrpc": "2.0",
                            "id": payload["id"],
                            "error": {"code": -32022, "data": {"supported": ["2026-07-28"]}},
                        },
                    )
                result = {"content": [{"type": "text", "text": '{"synthetic":"ok"}'}]}
                if self.mode == "malformed_complete":
                    result = {}
                if self.mode == "write_disabled":
                    result = {
                        "isError": True,
                        "content": [{"type": "text", "text": "untrusted disabled detail"}],
                    }
                return httpx.Response(
                    200, json={"jsonrpc": "2.0", "id": payload["id"], "result": result}
                )

            return original(*args, transport=httpx.MockTransport(handle), **kwargs)

        client_patch = patch.object(service.httpx, "Client", side_effect=client)
        client_patch.start()
        self.addCleanup(client_patch.stop)

    def prepare(self, operation="create_draft", **kwargs):
        return json.loads(
            service.call_mail_tool(
                self.profile_id,
                f"mcp_{self.sid}_{operation}",
                deepcopy(ARGS[operation]),
                session_id=kwargs.get("session_id", self.session_id),
            )
        )

    def confirm(self, pending):
        return service.confirm_action(pending["action_id"], self.profile_id, self.session_id)

    def test_all_seven_writes_are_pending_until_exact_ui_confirmation(self):
        for operation in ARGS:
            with self.subTest(operation=operation):
                before = len(self.effects)
                pending = self.prepare(operation)
                self.assertEqual(pending["status"], "requires_confirmation")
                self.assertEqual(len(self.effects), before)
                public = service.list_actions(self.profile_id, self.session_id)[-1]
                self.assertNotIn("requestState", json.dumps(public))
                self.assertNotIn("synthetic-signed-state", json.dumps(public))
                self.assertTrue(
                    public["preview"].startswith(
                        "Действие: " + actions._OPERATION_LABELS[operation]
                    )
                )
                self.assertNotIn(operation, public["preview"])
                self.assertEqual(self.confirm(pending)["status"], "completed")
                self.assertEqual(len(self.effects), before + 1)
                self.assertEqual(
                    self.effects[-1]["arguments"], actions.validate_args(operation, ARGS[operation])
                )
                with self.assertRaises(service.McpError):
                    self.confirm(pending)
        for request, payload in self.calls:
            self.assertEqual(request.headers["Mcp-Method"], "tools/call")
            self.assertEqual(request.headers["Mcp-Name"], payload["params"]["name"])
            self.assertEqual(request.headers["MCP-Protocol-Version"], "2026-07-28")

    def test_local_previews_do_not_call_network_and_preserve_full_arguments(self):
        for operation in ("create_draft", "move_email", "mark_email"):
            pending = self.prepare(operation)
            self.assertEqual(self.calls, [])
            self.assertEqual(self.effects, [])
            preview = service.list_actions(self.profile_id, self.session_id)[-1]["preview"]
            for key, value in ARGS[operation].items():
                if key == "seen":
                    self.assertIn("Отметить письмо как: прочитанное", preview)
                elif isinstance(value, list):
                    for entry in value:
                        self.assertIn(entry, preview)
                else:
                    self.assertIn(str(value), preview)
            self.assertNotIn('"mailbox":', preview)
            self.assertNotIn('"text":', preview)
            if operation == "create_draft":
                self.assertIn("Кому: recipient@example.invalid", preview)
                self.assertIn("Копия: copy@example.invalid", preview)
                self.assertIn("Скрытая копия: hidden@example.invalid", preview)
                self.assertIn("Тема: " + COMPOSE["subject"], preview)
                self.assertTrue(preview.endswith("Полный текст письма:\n" + COMPOSE["text"]))
                self.assertNotIn(r"\nSecond line", preview)
            else:
                self.assertIn("Папка письма: INBOX", preview)
                self.assertIn("UID письма: 7", preview)
                self.assertIn("UIDVALIDITY: 99", preview)
                if operation == "move_email":
                    self.assertIn("Целевая папка: Archive", preview)
            self.assertEqual(
                service.cancel_action(pending["action_id"], self.profile_id, self.session_id)[
                    "status"
                ],
                "cancelled",
            )
            with self.assertRaises(service.McpError):
                self.confirm(pending)

    def test_remote_preview_is_preserved_as_readable_text_without_json(self):
        for operation in actions.REMOTE_CONFIRM_TOOLS:
            with self.subTest(operation=operation):
                pending = self.prepare(operation)
                preview = pending["preview"]
                self.assertTrue(
                    preview.startswith("Действие: " + actions._OPERATION_LABELS[operation])
                )
                self.assertIn(
                    preview_result()["inputRequests"]["confirm"]["params"]["message"], preview
                )
                self.assertNotIn('"text":', preview)
                self.assertNotIn('"permanent":', preview)
                if "text" in ARGS[operation]:
                    self.assertIn("Полный текст письма:\n" + ARGS[operation]["text"], preview)
        unread = actions._action_preview("mark_email", {**REF, "seen": False})
        self.assertIn("Отметить письмо как: непрочитанное", unread)
        long_text = "Первая строка\n" + "я" * 5000 + "\nПоследняя строка"
        long_preview = actions._action_preview("create_draft", {**COMPOSE, "text": long_text})
        self.assertTrue(long_preview.endswith(long_text))

    def test_grants_default_off_and_read_revoke_url_edit_clear_write(self):
        self.assertEqual(service.list_servers()[0]["execution_mode"], "mail_confirmed_write")
        service.set_write_profile_enabled(self.sid, self.profile_id, False)
        self.assertEqual(service.list_servers()[0]["execution_mode"], "mail_read_only")
        self.assertFalse(
            any(
                t["function"]["name"].endswith("send_email")
                for t in service.get_mail_tools(self.profile_id)
            )
        )
        with self.assertRaises(service.McpError):
            self.prepare()
        service.set_write_profile_enabled(self.sid, self.profile_id, True)
        pending = self.prepare()
        service.set_profile_enabled(self.sid, self.profile_id, False)
        self.assertEqual(service.list_servers()[0]["write_enabled_profile_ids"], [])
        with self.assertRaises(service.McpError):
            self.confirm(pending)
        with self.assertRaises(service.McpError):
            service.set_write_profile_enabled(self.sid, self.profile_id, True)
        service.set_profile_enabled(self.sid, self.profile_id, True)
        service.set_write_profile_enabled(self.sid, self.profile_id, True)
        pending = self.prepare()
        service.update_server(self.sid, "New", "http://127.0.0.1:3010/mcp")
        self.assertEqual(service.list_servers()[0]["write_enabled_profile_ids"], [])
        with self.assertRaises(service.McpError):
            self.confirm(pending)
        self.assertEqual(self.effects, [])

    def test_expired_restart_forged_and_session_mismatch_never_execute(self):
        pending = self.prepare()
        with patch.object(actions.time, "time", return_value=actions.time.time() + 301):
            with self.assertRaises(service.McpError):
                self.confirm(pending)
            self.assertEqual(
                service.list_actions(self.profile_id, self.session_id)[0]["status"], "expired"
            )
        pending = self.prepare()
        with patch.object(actions, "_BOOT_ID", "different-process"):
            with self.assertRaises(service.McpError):
                self.confirm(pending)
        with self.assertRaises(service.McpError):
            service.confirm_action("forged", self.profile_id, self.session_id)
        wrong_session = db.create_session(self.profile_id, "Other synthetic", "synthetic")["id"]
        pending = self.prepare()
        with self.assertRaises(service.McpError):
            service.confirm_action(pending["action_id"], self.profile_id, wrong_session)
        with self.assertRaises(service.McpError):
            service.confirm_action(pending["action_id"], self.profile_id + 999, self.session_id)
        with self.assertRaises(service.McpError):
            self.prepare(session_id="forged-session")
        self.assertEqual(self.effects, [])

    def test_schema_and_unknown_tools_fail_before_network(self):
        cases = [
            ("send_email", {**COMPOSE, "subject": "Header\ninjection"}),
            ("send_email", {**COMPOSE, "to": ["bad\r\naddress@example.invalid"]}),
            ("delete_email", {**REF, "permanent": True}),
            ("mark_email", {**REF, "seen": 1}),
            ("move_email", {**REF, "destination": "Trash\n"}),
            ("empty_trash", {"mailbox": "INBOX"}),
            ("create_draft", {**COMPOSE, "confirm": True}),
            ("reply_email", {**REF, "uid": True, "text": "x"}),
        ]
        for operation, args in cases:
            with self.subTest(operation=operation), self.assertRaises(service.McpError) as caught:
                service.call_mail_tool(
                    self.profile_id, f"mcp_{self.sid}_{operation}", args, self.session_id
                )
            self.assertEqual(caught.exception.code, "invalid_arguments")
        with self.assertRaises(service.McpError):
            service.call_mail_tool(
                self.profile_id, f"mcp_{self.sid}_admin_forward", {}, self.session_id
            )
        self.assertEqual(self.calls, [])

    def test_missing_elicitation_and_remote_errors_remain_owned(self):
        for mode in ("no_elicitation", "bad_schema"):
            self.mode = mode
            with self.assertRaises(service.McpError) as caught:
                self.prepare("send_email")
            self.assertEqual(caught.exception.code, "confirmation_unavailable")
            self.assertNotIn("untrusted", caught.exception.message)
        self.assertEqual(self.effects, [])
        self.mode = "write_disabled"
        result = self.confirm(self.prepare("create_draft"))
        self.assertEqual(result["status"], "unknown")
        self.assertNotIn("untrusted", json.dumps(result))
        self.assertIn("могло выполниться", result["result"]["message"])

    def test_ambiguous_network_result_and_unsupported_version_are_never_retried(self):
        for mode in ("timeout", "unsupported", "malformed_complete", "write_disabled"):
            self.mode = mode
            pending = self.prepare()
            before = len(self.calls)
            result = self.confirm(pending)
            self.assertEqual(result["status"], "unknown")
            self.assertEqual(len(self.calls), before + 1)
            with self.assertRaises(service.McpError):
                self.confirm(pending)
            self.assertEqual(len(self.calls), before + 1)

    def test_concurrent_confirmation_claims_exactly_once(self):
        pending = self.prepare()
        outcomes = []

        def execute():
            try:
                outcomes.append(self.confirm(pending)["status"])
            except service.McpError:
                outcomes.append("denied")

        threads = [threading.Thread(target=execute) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertCountEqual(outcomes, ["completed", "denied"])
        self.assertEqual(len(self.effects), 1)

    def test_spawned_worker_approval_is_available_to_api_and_single_use(self):
        code = """
import sys
from pathlib import Path
from backend.storage import db
from backend.apps.mcp_client import service
db.DB_PATH = Path(sys.argv[1])
print(service.call_mail_tool(int(sys.argv[2]), sys.argv[3], {'to':['recipient@example.invalid'],'subject':'Spawned synthetic','text':'Synthetic body'}, sys.argv[4]))
"""
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                code,
                str(db.DB_PATH),
                str(self.profile_id),
                f"mcp_{self.sid}_create_draft",
                self.session_id,
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        pending = json.loads(result.stdout)
        self.assertEqual(
            service.list_actions(self.profile_id, self.session_id)[0]["status"], "pending"
        )
        self.assertEqual(self.confirm(pending)["status"], "completed")
        with self.assertRaises(service.McpError):
            self.confirm(pending)
        self.assertEqual(len(self.effects), 1)

    def test_metadata_and_read_client_cannot_invoke_writes(self):
        for kwargs in ({}, {"trusted_read_call": True}):
            client = service._McpHttpClient("http://127.0.0.1:3000/mcp", **kwargs)
            try:
                with self.assertRaises(service.McpError):
                    client.request("tools/call", {"name": "create_draft", "arguments": COMPOSE})
            finally:
                client.close()
        self.assertEqual(self.calls, [])

    def test_health_check_boolean_is_typed(self):
        self.assertEqual(
            service._validate_mail_args("health_check", {"checkImap": False}), {"checkImap": False}
        )
        for value in (1, "true", None):
            with self.assertRaises(service.McpError):
                service.call_read_tool(
                    self.profile_id, f"mcp_{self.sid}_health_check", {"checkImap": value}
                )
        self.assertEqual(self.calls, [])
        with self.assertRaises(service.McpError):
            service.call_mail_tool(
                self.profile_id, f"mcp_{self.sid}_health_check", {}, session_id="forged-session"
            )
        self.assertEqual(self.calls, [])

    def test_action_and_write_grant_endpoints_require_admin_and_ownership(self):
        app = FastAPI()
        app.include_router(routes.router)
        # Never instantiate a real networking client for the in-process API.
        with patch.object(
            routes,
            "_authorized",
            side_effect=lambda token: (
                None
                if token == "synthetic-admin"
                else (_ for _ in ()).throw(__import__("fastapi").HTTPException(403))
            ),
        ):
            api = TestClient(app)
            pending = self.prepare()
            url = f"/mcp/actions/{pending['action_id']}/confirm"
            self.assertEqual(
                api.post(
                    url, json={"profile_id": self.profile_id, "session_id": self.session_id}
                ).status_code,
                403,
            )
            grant_url = f"/mcp/servers/{self.sid}/write-profiles/{self.profile_id}"
            self.assertEqual(api.post(grant_url, json={"enabled": True}).status_code, 403)
            # Use the repository-owned header spelling.
            headers = {routes.ADMIN_TOKEN_HEADER: "synthetic-admin"}
            self.assertEqual(
                api.post(
                    url,
                    json={"profile_id": self.profile_id, "session_id": "wrong"},
                    headers=headers,
                ).status_code,
                403,
            )
            self.assertEqual(
                api.post(
                    url,
                    json={
                        "profile_id": self.profile_id,
                        "session_id": self.session_id,
                        "arguments": {},
                    },
                    headers=headers,
                ).status_code,
                422,
            )
            self.assertEqual(self.effects, [])
            response = api.post(
                url,
                json={"profile_id": self.profile_id, "session_id": self.session_id},
                headers=headers,
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["status"], "completed")


if __name__ == "__main__":
    unittest.main()
