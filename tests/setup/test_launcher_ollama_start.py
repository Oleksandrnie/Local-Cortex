"""Launcher recovery contracts without importing its bootstrap side effects."""

import ast
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
from urllib.parse import urlsplit

from backend.core.networking import is_loopback_bind_host


class OllamaStartupTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[2] / "run_localcortex.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "ensure_ollama_running"
        )
        self.process = Mock()
        self.namespace = {
            "OLLAMA_BASE_URL": "http://127.0.0.1:11434",
            "OLLAMA_HEALTH_URL": "http://127.0.0.1:11434/v1/models",
            "OLLAMA_LOG_FILE": "synthetic.log",
            "OLLAMA_ENV": {},
            "ROOT": Path("."),
            "append_ollama_log": Mock(),
            "is_loopback_bind_host": is_loopback_bind_host,
            "urlsplit": urlsplit,
            "subprocess": SimpleNamespace(Popen=self.process, STDOUT=-2),
            "time": SimpleNamespace(sleep=Mock()),
            "sys": SimpleNamespace(exit=Mock(side_effect=SystemExit)),
        }
        # Trusted launcher AST with mocked process/network dependencies.
        exec(  # nosec B102
            compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"),
            self.namespace,
        )

    def test_unavailable_external_or_https_endpoint_never_starts_local_service(self):
        for endpoint in ("http://192.0.2.1:11434", "https://localhost:11434"):
            with self.subTest(endpoint=endpoint):
                self.namespace["OLLAMA_BASE_URL"] = endpoint
                self.namespace["OLLAMA_HEALTH_URL"] = endpoint + "/v1/models"
                with (
                    patch("urllib.request.urlopen", side_effect=OSError("unavailable")),
                    redirect_stdout(io.StringIO()),
                ):
                    with self.assertRaises(SystemExit):
                        self.namespace["ensure_ollama_running"]()
                self.process.assert_not_called()

    def test_available_external_endpoint_is_used_without_local_start(self):
        self.namespace["OLLAMA_BASE_URL"] = "https://example.invalid"
        self.namespace["OLLAMA_HEALTH_URL"] = "https://example.invalid/v1/models"
        with patch("urllib.request.urlopen") as health, redirect_stdout(io.StringIO()):
            self.namespace["ensure_ollama_running"]()
        health.assert_called_once_with("https://example.invalid/v1/models", timeout=1)
        self.process.assert_not_called()

    def test_unavailable_loopback_starts_service_then_waits_for_health(self):
        with (
            patch("urllib.request.urlopen", side_effect=[OSError("unavailable"), MagicMock()]),
            patch("builtins.open"),
            redirect_stdout(io.StringIO()),
        ):
            self.namespace["ensure_ollama_running"]()
        self.process.assert_called_once()
        self.assertEqual(self.process.call_args.args[0], ["ollama", "serve"])


if __name__ == "__main__":
    unittest.main()
