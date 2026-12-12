import argparse
import subprocess
import tempfile
from unittest.mock import patch
import importlib.util
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).parents[2] / "scripts" / "check_commit_data.py"
SPEC = importlib.util.spec_from_file_location("commit_data_gate", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class CommitDataGateTests(unittest.TestCase):
    def test_full_tree_checks_root_snapshot_paths(self):
        with tempfile.TemporaryDirectory(prefix="synthetic-data-gate-") as temp:
            root = Path(temp)

            def git(*args):
                return subprocess.run(
                    ["git", *args], cwd=root, check=True, capture_output=True, text=True
                )

            git("init", "-b", "snapshot")
            git("config", "user.name", "Synthetic Fixture")
            git("config", "user.email", "fixture@example.invalid")
            (root / "app/data").mkdir(parents=True)
            (root / "app/data/synthetic.db").write_text("synthetic regression fixture")
            (root / "source.py").write_text("# synthetic source")
            git("add", ".")
            git("commit", "-m", "synthetic root")
            original_run = subprocess.run
            with patch.object(
                MODULE.subprocess,
                "run",
                side_effect=lambda command, **kwargs: original_run(command, cwd=root, **kwargs),
            ):
                paths = MODULE.changed_paths(
                    argparse.Namespace(staged=False, range=None, full_tree=True)
                )
            self.assertEqual(paths, ["app/data/synthetic.db", "source.py"])
            self.assertTrue(any(MODULE.suspicious(path) for path in paths))

    def test_only_gitkeep_is_allowed_in_runtime_data_roots(self):
        for path in (
            "rag_sources/.gitkeep",
            "app/data/profile-3/.gitkeep",
            "data/.gitkeep",
            "logs/.gitkeep",
            "models/.gitkeep",
            "app/db/.gitkeep",
            "tmp_logs/.gitkeep",
        ):
            with self.subTest(path=path):
                self.assertFalse(MODULE.suspicious(path))
        for path in (
            "rag_sources/messages.html",
            "app/data/profile-3/history.db",
            "app/data/README.md",
            "data/profile-3/notes.txt",
            "data/db/synthetic.db",
            "logs/runtime.log",
            "models/weights.bin",
            "app/db/synthetic.db",
            "tmp_logs/runtime.log",
        ):
            with self.subTest(path=path):
                self.assertTrue(MODULE.suspicious(path))

    def test_user_export_and_database_names_are_blocked_anywhere(self):
        for path in (
            "tests/messages42.html",
            "fixtures/ChatExport_private.zip",
            "var/profile.sqlite3",
        ):
            with self.subTest(path=path):
                self.assertTrue(MODULE.suspicious(path))

    def test_normal_source_and_synthetic_inline_fixtures_are_not_path_blocked(self):
        for path in (
            "backend/apps/telegram_search/parser.py",
            "tests/backend/test_telegram_search.py",
            "frontend/gui_html.html",
            "docs/subsystems/telegram_export_search_spec.md",
            "tests/frontend/chat_history_loading.test.mjs",
        ):
            with self.subTest(path=path):
                self.assertFalse(MODULE.suspicious(path))


if __name__ == "__main__":
    unittest.main()
