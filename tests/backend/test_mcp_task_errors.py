from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi import HTTPException

from backend.apps.chat import tasks
from backend.apps.mcp_client.service import McpError


class McpTaskErrorTests(unittest.TestCase):
    def test_known_failures_have_backend_owned_actionable_messages(self):
        expected_fragments = {
            "ollama_tools_unsupported": "не поддерживает",
            "mcp_permissions_unavailable": "разрешения",
            "mcp_telegram_profile_disabled": "Telegram",
            "grant_required": "разрешения",
            "server_unavailable": "недоступен",
            "mail_read_failed": "не смог",
            "mcp_mail_read_failed": "не смог",
            "invalid_arguments": "параметры",
            "mcp_tool_arguments_invalid": "параметры",
            "mcp_tool_call_invalid": "некорректный вызов",
            "tool_denied": "запрещено",
            "mcp_tool_denied": "запрещено",
            "tool_unavailable": "недоступен",
            "response_too_large": "слишком велик",
            "mcp_result_budget_exceeded": "слишком велики",
            "mcp_tool_deadline": "лимит времени",
            "probe_timeout": "не ответил вовремя",
            "mcp_tool_call_limit": "лимита вызовов",
            "mcp_tool_round_limit": "число шагов",
            "read_busy": "позже",
            "invalid_response": "некорректный ответ",
            "protocol_error": "отклонил",
            "incompatible_protocol": "протокола",
            "redirect_denied": "прямой адрес",
        }
        for code, fragment in expected_fragments.items():
            with self.subTest(code=code):
                exc = HTTPException(
                    502,
                    detail={"code": code, "message": "SYNTHETIC_PRIVATE_MAIL_AND_PROVIDER_TEXT"},
                )
                error = tasks.safe_task_error(exc)
                self.assertEqual(error["code"], code)
                self.assertEqual(error["error_type"], "HTTPException")
                self.assertIn(fragment, error["message"])
                self.assertNotIn("SYNTHETIC_PRIVATE", str(error))

    def test_gateway_exception_uses_code_without_exposing_message(self):
        error = tasks.safe_task_error(McpError("grant_required", "SYNTHETIC_PRIVATE_TEXT", 403))
        self.assertIn("разрешения", error["message"])
        self.assertEqual(error["error_type"], "McpError")
        self.assertNotIn("SYNTHETIC_PRIVATE_TEXT", str(error))

    def test_unknown_or_malformed_errors_remain_generic(self):
        for exc in (
            RuntimeError("SYNTHETIC_PRIVATE_TEXT"),
            HTTPException(
                502, detail={"code": "unknown_provider_error", "message": "SYNTHETIC_PRIVATE_TEXT"}
            ),
            HTTPException(
                502,
                detail={"code": "private text\nlog injection", "message": "SYNTHETIC_PRIVATE_TEXT"},
            ),
            HTTPException(
                502,
                detail={
                    "code": ["not", "an identifier"],
                    "message": {"mail": "SYNTHETIC_PRIVATE_TEXT"},
                },
            ),
        ):
            with self.subTest(error_type=type(exc).__name__):
                error = tasks.safe_task_error(exc)
                self.assertEqual(error["message"], "Local model generation failed.")
                self.assertNotIn("SYNTHETIC_PRIVATE", str(error))
                self.assertNotIn("log injection", str(error))

    def test_existing_safe_generation_message_is_preserved(self):
        message = "Thinking budget exhausted before the model produced a final answer."
        error = tasks.safe_task_error(
            HTTPException(502, detail={"code": "chat_final_answer_incomplete", "message": message})
        )
        self.assertEqual(error["message"], message)

    def test_worker_persists_safe_reason_and_logs_only_safe_error_metadata(self):
        private = "SYNTHETIC_PRIVATE_PROVIDER_CONTENT"
        exc = HTTPException(
            502,
            detail={
                "code": "ollama_tools_unsupported",
                "message": private,
                "channel": {"private": private},
            },
        )
        with (
            patch.object(tasks, "ChatService", side_effect=exc),
            patch.object(tasks, "_atomic_write_json") as write,
            patch.object(tasks, "_set_attachment_status"),
            patch.object(tasks.db, "update_message") as update,
            self.assertLogs(tasks.LOGGER, level="ERROR") as logs,
        ):
            tasks._chat_worker(
                "synthetic-model",
                [],
                {"chat_console_diagnostics_enabled": True},
                "synthetic-session",
                1,
                2,
                False,
                "unused-delta",
                "unused-reasoning",
                "unused-status",
                "unused-result",
                "unused-error",
            )
        artifact = write.call_args.args[1]
        self.assertEqual(artifact["code"], "ollama_tools_unsupported")
        self.assertEqual(artifact["error_type"], "HTTPException")
        self.assertIn("не поддерживает", artifact["message"])
        self.assertEqual(update.call_args.kwargs["error"], artifact["message"])
        self.assertNotIn(private, str(artifact))
        self.assertNotIn(private, " ".join(logs.output))
        self.assertIn("error_code=ollama_tools_unsupported", " ".join(logs.output))
        self.assertIn("error_type=HTTPException", " ".join(logs.output))


if __name__ == "__main__":
    unittest.main()
