"""Synthetic filesystem contracts for disposable artifact cleanup."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "clean_artifacts", ROOT / "scripts/clean_artifacts.py"
)
cleaner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cleaner)


class ArtifactCleanupTests(unittest.TestCase):
    def run_cleaner(self, root, *args):
        with (
            patch.object(cleaner, "ROOT", root),
            patch("sys.argv", ["clean_artifacts.py", *args]),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return cleaner.main()

    def test_preview_preserves_everything_and_apply_only_removes_allowlist(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [
                root / ".temporary" / name / "synthetic.txt" for name in cleaner.ARTIFACT_NAMES
            ]
            retained = [
                root / ".temporary/notes/synthetic.txt",
                root / "temporary/synthetic.txt",
                root / "data/synthetic.txt",
            ]
            for path in paths + retained:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("synthetic", encoding="utf-8")
            self.assertEqual(self.run_cleaner(root), 0)
            self.assertTrue(all(path.exists() for path in paths + retained))
            self.assertEqual(self.run_cleaner(root, "--apply"), 0)
            self.assertTrue(all(not path.exists() for path in paths))
            self.assertTrue(all(path.exists() for path in retained))

    def test_symlinked_root_or_artifact_is_rejected_before_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outside = root / "outside"
            outside.mkdir()
            base = root / ".temporary"
            try:
                base.symlink_to(outside, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("Directory symlinks are unavailable")
            with self.assertRaises(SystemExit):
                self.run_cleaner(root, "--apply")
            base.unlink()
            (base / "build").mkdir(parents=True)
            (base / "ruff").symlink_to(outside, target_is_directory=True)
            with self.assertRaises(SystemExit):
                self.run_cleaner(root, "--apply")
            self.assertTrue((base / "build").exists())
            self.assertTrue(outside.exists())


if __name__ == "__main__":
    unittest.main()
