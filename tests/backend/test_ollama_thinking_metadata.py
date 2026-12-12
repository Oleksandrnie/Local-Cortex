from __future__ import annotations

import io
import json
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.core import config
from backend.apps.models import service as model_service
from backend.apps.models import ollama_runtime as model_runtime
from backend.apps.models import downloads as model_downloads
from backend.apps.models import ollama_storage as model_storage


class OllamaThinkingMetadataTests(unittest.TestCase):
    def test_named_levels_are_normalized_without_raw_payload(self):
        details = model_runtime._show_json_details(
            {
                "thinking": {
                    "values": ["low", "medium", "high", "low"],
                    "default": "medium",
                    "path": "/secret",
                },
                "template": "/secret/raw-template",
            }
        )
        self.assertEqual(
            details, {"thinking": {"values": ["low", "medium", "high"], "default": "medium"}}
        )

    def test_boolean_levels_and_explicit_unsupported_are_preserved(self):
        for values, default in (([False, True], True), ([False], False), ([True], True)):
            with self.subTest(values=values):
                self.assertEqual(
                    model_runtime._normalize_thinking({"values": values, "default": default}),
                    {"values": values, "default": default},
                )

    def test_absent_and_malformed_metadata_are_unknown(self):
        malformed = [
            None,
            False,
            {},
            {"values": []},
            {"values": "low"},
            {"values": [1]},
            {"values": [None]},
            {"values": [{}]},
            {"values": ["low", "/secret/path"]},
            {"values": ["a" * 65]},
            {"values": ["low\n"]},
            {"values": ["low"] * 33},
        ]
        for value in malformed:
            with self.subTest(value=value):
                self.assertIsNone(model_runtime._normalize_thinking(value))
                self.assertNotIn("thinking", model_runtime._show_json_details({"thinking": value}))
        self.assertNotIn(
            "thinking", model_runtime._show_json_details({"capabilities": ["thinking"]})
        )
        self.assertNotIn(
            "thinking", model_runtime._show_plain_details("Capabilities\n  thinking\n")
        )

    def test_native_capability_and_boolean_template_expose_on_off_without_raw_template(self):
        payload = {
            "capabilities": ["completion", "thinking"],
            "template": "{{ if and .IsThinkSet (not .Think) }}disabled{{ else }}enabled{{ end }}",
        }
        details = model_runtime._show_json_details(payload)
        self.assertEqual(details["thinking"], {"values": [True, False], "default": None})
        self.assertNotIn("template", details)
        self.assertTrue(details["capabilities_confirmed"])

    def test_qwen3_architecture_accepts_older_is_think_set_template(self):
        payload = {
            "capabilities": ["completion", "thinking"],
            "model_info": {"general.architecture": "qwen3"},
            "template": "{{ if not .IsThinkSet }}{{ .Thinking }}{{ end }}",
        }
        self.assertEqual(
            model_runtime._show_json_details(payload)["thinking"],
            {"values": [True, False], "default": None},
        )
        payload["model_info"] = {"general.architecture": "unknown"}
        self.assertNotIn("thinking", model_runtime._show_json_details(payload))

    def test_capability_alone_or_template_alone_cannot_invent_control(self):
        for payload in [
            {"capabilities": ["thinking"]},
            {"capabilities": ["thinking"], "template": "{{ .Thinking }}"},
            {"template": "{{ if .IsThinkSet }}{{ .Think }}{{ end }}"},
            {"capabilities": ["completion"], "template": "{{ .IsThinkSet }}{{ .Think }}"},
        ]:
            with self.subTest(payload=payload):
                self.assertNotIn("thinking", model_runtime._show_json_details(payload))

    def test_explicit_provider_control_wins_over_native_template_evidence(self):
        for raw, expected in [
            ({"values": [False], "default": False}, {"values": [False], "default": False}),
            (
                {"values": ["low", "high"], "default": "low"},
                {"values": ["low", "high"], "default": "low"},
            ),
            (None, None),
            ({"values": []}, None),
        ]:
            with self.subTest(raw=raw):
                payload = {
                    "capabilities": ["thinking"],
                    "template": "{{ .IsThinkSet }}{{ .Think }}",
                    "thinking": raw,
                }
                self.assertEqual(
                    model_runtime._show_json_details(payload).get("thinking"), expected
                )

    def test_default_must_be_a_declared_typed_value(self):
        for default in (None, 0, 1, "high", {}, "/secret/path"):
            with self.subTest(default=default):
                self.assertEqual(
                    model_runtime._normalize_thinking(
                        {"values": [False, "low"], "default": default}
                    ),
                    {"values": [False, "low"], "default": None},
                )

    def test_native_show_uses_configured_endpoint_without_cli(self):
        payload = {
            "thinking": {"values": ["low", "high"], "default": "high"},
            "template": "/secret",
        }
        with (
            patch.object(
                config,
                "SETTINGS",
                SimpleNamespace(base_url="http://example.invalid:11434/v1/"),
            ),
            patch.object(
                model_runtime, "urlopen", return_value=io.BytesIO(json.dumps(payload).encode())
            ) as opener,
            patch.object(model_runtime.subprocess, "run") as run,
        ):
            details = model_runtime._show_model_details("custom:latest")
        request = opener.call_args.args[0]
        self.assertEqual(request.full_url, "http://example.invalid:11434/api/show")
        self.assertEqual(request.method, "POST")
        self.assertEqual(json.loads(request.data), {"model": "custom:latest"})
        self.assertEqual(details, {"thinking": payload["thinking"]})
        run.assert_not_called()

    def test_native_show_failure_or_invalid_payload_retains_json_cli_fallback(self):
        completed = subprocess.CompletedProcess(
            [], 0, stdout='{"thinking":{"values":[false],"default":false}}'
        )
        for raw in (b"not json", b"[]", b'{"error":"unavailable"}'):
            with (
                self.subTest(raw=raw),
                patch.object(model_runtime, "urlopen", return_value=io.BytesIO(raw)),
                patch.object(model_runtime.subprocess, "run", return_value=completed),
            ):
                self.assertEqual(
                    model_runtime._show_model_details("custom"),
                    {"thinking": {"values": [False], "default": False}},
                )
        with (
            patch.object(model_runtime, "urlopen", side_effect=OSError("offline")),
            patch.object(model_runtime.subprocess, "run", return_value=completed),
        ):
            self.assertEqual(
                model_runtime._show_model_details("custom")["thinking"]["values"], [False]
            )

    def test_inventory_propagates_native_boolean_template_metadata_to_custom_models(self):
        listing = json.dumps({"name": "renamed-hybrid:latest"})
        native = {
            "capabilities": ["completion", "thinking"],
            "template": "{{ if .IsThinkSet }}{{ if .Think }}on{{ else }}off{{ end }}{{ end }}",
        }
        with (
            patch.object(config, "MODEL_CATALOG", []),
            patch.object(config, "VISION_MODEL_CATALOG", []),
            patch.object(config, "UTILITY_MODEL_CATALOG", []),
            patch.object(
                model_runtime.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, stdout=listing),
            ),
            patch.object(
                model_runtime, "urlopen", return_value=io.BytesIO(json.dumps(native).encode())
            ),
            patch.object(model_runtime, "_list_active_models", return_value=[]),
            patch.object(model_downloads, "_pull_statuses", return_value=[]),
            patch.object(model_storage, "_inspect_storage_manifests", return_value=({}, {})),
            patch.object(model_storage, "_list_partial_blobs", return_value=[]),
        ):
            result = model_service.list_models()
        self.assertEqual(
            result["installed"][0]["thinking"], {"values": [True, False], "default": None}
        )
        self.assertFalse(result["installed"][0]["configured"])
        self.assertNotIn("template", result["installed"][0]["details"])

    def test_inventory_propagates_custom_and_catalog_metadata_without_raw_fields(self):
        catalog_model = "catalog:latest"
        custom_model = "custom:latest"
        listing = "\n".join(
            json.dumps({"name": name, "details": {"thinking": {"raw": "/secret"}}})
            for name in (catalog_model, custom_model)
        )
        metadata = {
            catalog_model: {"values": [False], "default": False},
            custom_model: {"values": ["low", "high"], "default": "low"},
        }

        def show(request, **_kwargs):
            name = json.loads(request.data)["model"]
            return io.BytesIO(
                json.dumps({"thinking": metadata[name], "template": "/secret"}).encode()
            )

        with (
            patch.object(config, "MODEL_CATALOG", [{"id": catalog_model}, {"id": "missing"}]),
            patch.object(config, "VISION_MODEL_CATALOG", []),
            patch.object(config, "UTILITY_MODEL_CATALOG", []),
            patch.object(
                model_runtime.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, stdout=listing),
            ),
            patch.object(model_runtime, "urlopen", side_effect=show),
            patch.object(model_runtime, "_list_active_models", return_value=[]),
            patch.object(model_downloads, "_pull_statuses", return_value=[]),
            patch.object(model_storage, "_inspect_storage_manifests", return_value=({}, {})),
            patch.object(model_storage, "_list_partial_blobs", return_value=[]),
        ):
            result = model_service.list_models()
        installed = {item["name"]: item for item in result["installed"]}
        for name, thinking in metadata.items():
            self.assertEqual(installed[name]["thinking"], thinking)
            self.assertEqual(installed[name]["details"]["thinking"], thinking)
        self.assertFalse(installed[custom_model]["configured"])
        self.assertEqual(result["catalog"][0]["thinking"], metadata[catalog_model])
        self.assertEqual(result["catalog"][0]["runtime"]["thinking"], metadata[catalog_model])
        self.assertIsNone(result["catalog"][1]["thinking"])
        self.assertNotIn("/secret", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
