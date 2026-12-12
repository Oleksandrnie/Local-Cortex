from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from backend.storage import db
from backend.apps.mcp_client import service


class MailGatewayTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        db_path = patch.object(db, "DB_PATH", Path(temp.name) / "mail-gateway.db")
        db_path.start()
        self.addCleanup(db_path.stop)
        db.init_db()
        self.profile_id = db.list_profiles()[0]["id"]
        self.identifier = "a" * 32
        self.servers = [
            {
                "id": self.identifier,
                "name": "Synthetic mail",
                "url": "http://127.0.0.1:3000/mcp",
                "tools": [
                    {"name": name, "description": "untrusted", "input_schema": {"type": "object"}}
                    for name in ("list_mailboxes", "search_emails", "read_email", "delete_email")
                ],
                "enabled_profile_ids": [],
            }
        ]
        reader = patch.object(service, "_read_servers", return_value=self.servers)
        reader.start()
        self.addCleanup(reader.stop)
        saver = patch.object(
            service,
            "_save_servers",
            side_effect=lambda value: self.servers.__setitem__(slice(None), value),
        )
        saver.start()
        self.addCleanup(saver.stop)

    def test_read_tools_only_exposes_fixed_allowlist_and_grants(self) -> None:
        names = [entry["function"]["name"] for entry in service.get_read_tools(self.profile_id)]
        self.assertEqual(names, [])
        self.servers[0]["enabled_profile_ids"] = [self.profile_id]
        names = [entry["function"]["name"] for entry in service.get_read_tools(self.profile_id)]
        self.assertEqual(
            names,
            [
                f"mcp_{self.identifier}_{name}"
                for name in ("list_mailboxes", "search_emails", "read_email")
            ],
        )
        self.assertNotIn("untrusted", json.dumps(service.get_read_tools(self.profile_id)))
        exposed = service.get_read_tools(self.profile_id)
        exposed[1]["function"]["parameters"]["properties"]["mailbox"]["maxLength"] = 1
        self.assertNotEqual(
            service.get_read_tools(self.profile_id)[1]["function"]["parameters"],
            exposed[1]["function"]["parameters"],
        )
        self.assertEqual(service.get_read_tools(99999), [])

    def test_grant_requires_existing_profile_and_is_persisted(self) -> None:
        with self.assertRaises(service.McpError) as caught:
            service.set_profile_enabled(self.identifier, 99999, True)
        self.assertEqual(caught.exception.status_code, 404)
        result = service.set_profile_enabled(self.identifier, self.profile_id, True)
        self.assertEqual(result["enabled_profile_ids"], [self.profile_id])
        self.assertEqual(
            service.set_profile_enabled(self.identifier, self.profile_id, False)[
                "enabled_profile_ids"
            ],
            [],
        )

    def test_arguments_and_tool_names_are_strict_before_network(self) -> None:
        with patch.object(
            service, "_McpHttpClient", side_effect=AssertionError("network call must not happen")
        ):
            with self.assertRaises(service.McpError):
                service.call_read_tool(
                    self.profile_id, f"mcp_{self.identifier}_search_emails", {"mailbox": "INBOX"}
                )
        self.servers[0]["enabled_profile_ids"] = [self.profile_id]
        with patch.object(
            service, "_McpHttpClient", side_effect=AssertionError("network call must not happen")
        ):
            with self.assertRaises(service.McpError):
                service.call_read_tool(
                    self.profile_id,
                    f"mcp_{self.identifier}_search_emails",
                    {"mailbox": "INBOX", "limit": 0},
                )
            with self.assertRaises(service.McpError):
                service.call_read_tool(self.profile_id, f"mcp_{self.identifier}_delete_email", {})
        with self.assertRaises(service.McpError):
            service._validate_mail_args("search_emails", {"mailbox": "IN\nBOX"})
        with self.assertRaises(service.McpError):
            service._validate_mail_args(
                "read_email", {"mailbox": "INBOX", "uid": 4294967296, "uidValidity": "12"}
            )

    def test_revocation_and_url_edit_disable_future_calls(self) -> None:
        service.set_profile_enabled(self.identifier, self.profile_id, True)
        service.set_profile_enabled(self.identifier, self.profile_id, False)
        with self.assertRaises(service.McpError):
            service.call_read_tool(self.profile_id, f"mcp_{self.identifier}_list_mailboxes", {})
        self.servers[0]["enabled_profile_ids"] = [self.profile_id]
        edited = service.update_server(self.identifier, "Changed URL", "http://127.0.0.1:3010/mcp")
        self.assertEqual(edited["enabled_profile_ids"], [])
        self.assertEqual(edited["tools"], [])

    def test_tool_call_returns_bounded_json_and_hides_remote_error_text(self) -> None:
        self.servers[0]["enabled_profile_ids"] = [self.profile_id]
        calls = []

        class Client:
            def __init__(self, url, *, trusted_read_call=False):
                assert trusted_read_call is True

            def request(self, method, params):
                calls.append((method, params))
                return {"content": [{"type": "text", "text": "synthetic mail"}]}

            def close(self):
                pass

        with patch.object(service, "_McpHttpClient", Client):
            result = service.call_read_tool(
                self.profile_id, f"mcp_{self.identifier}_search_emails", {"mailbox": "INBOX"}
            )
        self.assertEqual(json.loads(result)["content"][0]["text"], "synthetic mail")
        self.assertEqual(
            calls,
            [
                (
                    "tools/call",
                    {"name": "search_emails", "arguments": {"mailbox": "INBOX", "limit": 20}},
                )
            ],
        )

        class ErrorClient(Client):
            def request(self, method, params):
                return {
                    "isError": True,
                    "content": [{"type": "text", "text": "synthetic-private-provider-detail"}],
                }

        with patch.object(service, "_McpHttpClient", ErrorClient):
            with self.assertRaises(service.McpError) as caught:
                service.call_read_tool(self.profile_id, f"mcp_{self.identifier}_list_mailboxes", {})
        self.assertNotIn("synthetic-private-provider-detail", caught.exception.message)

    def test_wire_call_has_matching_mcp_name_and_accepts_bounded_large_mail(self) -> None:
        self.servers[0]["enabled_profile_ids"] = [self.profile_id]
        body_text = "x" * 10_000
        old_client = httpx.Client
        requests = []

        def fake_client(*args, **kwargs):
            def handler(request):
                requests.append(request)
                payload = json.loads(request.content)
                response = {
                    "jsonrpc": "2.0",
                    "id": payload["id"],
                    "result": {"content": [{"type": "text", "text": body_text}]},
                }
                return httpx.Response(200, json=response, request=request)

            return old_client(*args, transport=httpx.MockTransport(handler), **kwargs)

        with patch.object(service.httpx, "Client", side_effect=fake_client):
            result = service.call_read_tool(
                self.profile_id,
                f"mcp_{self.identifier}_read_email",
                {"mailbox": "INBOX", "uid": 4294967295, "uidValidity": "123"},
            )
        self.assertEqual(json.loads(result)["content"][0]["text"], body_text)
        self.assertEqual(requests[0].headers["Mcp-Name"], "read_email")
        self.assertEqual(requests[0].headers["Mcp-Method"], "tools/call")


if __name__ == "__main__":
    unittest.main()
