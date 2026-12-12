"""Synthetic UI assembly contracts, including the complete DOM before ES modules."""

from html.parser import HTMLParser

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api import ui


class UiDocumentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "partials").mkdir()

    def write(self, name, content):
        (self.root / name).write_text(content, encoding="utf-8")

    def test_nested_fragments_are_present_before_script(self):
        self.write(
            "gui_html.html",
            '<!doctype html><!-- include: partials/main.html --><script type="module" src="js/app.js"></script>',
        )
        self.write("partials/main.html", "<main><!-- include: partials/settings.html --></main>")
        self.write("partials/settings.html", '<section id="settings">Synthetic settings</section>')
        actual = ui.render_document(self.root)
        self.assertIn('<main><section id="settings">Synthetic settings</section></main>', actual)
        self.assertLess(actual.index('id="settings"'), actual.index("<script"))
        self.assertNotIn("<!-- include:", actual)

    def test_rejects_escape_non_html_and_recursive_includes(self):
        for include in ("../outside.html", "gui_html.html", "partials/code.js"):
            with self.subTest(include=include):
                self.write("gui_html.html", f"<!-- include: {include} -->")
                with self.assertRaises(ValueError):
                    ui.render_document(self.root)
        self.write("gui_html.html", "<!-- include: partials/loop.html -->")
        self.write("partials/loop.html", "<!-- include: partials/loop.html -->")
        with self.assertRaisesRegex(ValueError, "Cyclic"):
            ui.render_document(self.root)

    def test_get_and_head_serve_assembled_document(self):
        self.write("gui_html.html", "<!doctype html><!-- include: partials/main.html -->")
        self.write("partials/main.html", "<main>Синтетический интерфейс</main>")
        app = FastAPI()
        app.include_router(ui.router)
        with patch.object(ui.config, "UI_DIR", self.root), TestClient(app) as client:
            response = client.get("/ui/gui_html.html")
            head = client.head("/ui/gui_html.html")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Синтетический интерфейс", response.text)
        self.assertNotIn("<!-- include:", response.text)
        self.assertEqual(head.status_code, 200)
        self.assertEqual(head.content, b"")
        self.assertEqual(head.headers["content-length"], response.headers["content-length"])


class UiSourceIntegrationTests(unittest.TestCase):
    def test_complete_source_has_unique_ids_and_final_bootstrap(self):
        class Document(HTMLParser):
            def __init__(self):
                super().__init__()
                self.ids = []
                self.scripts = []

            def handle_starttag(self, tag, attrs):
                values = dict(attrs)
                if "id" in values:
                    self.ids.append(values["id"])
                if tag == "script":
                    self.scripts.append(values)

        root = Path(__file__).resolve().parents[2] / "frontend"
        source = ui.render_document(root)
        document = Document()
        document.feed(source)
        self.assertEqual(len(document.ids), len(set(document.ids)))
        for required in ("composerForm", "settingsBackdrop", "profileSelect", "sendButton"):
            self.assertIn(required, document.ids)
        self.assertEqual(document.scripts, [{"type": "module", "src": "js/app.js"}])
        self.assertLess(source.index('id="settingsBackdrop"'), source.index("<script"))
        self.assertNotIn("<!-- include:", source)
