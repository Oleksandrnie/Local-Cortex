"""Runtime paths are rooted in the checkout and preserve old files in place."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class RuntimePathsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="synthetic-runtime-paths-")
        self.addCleanup(self.temporary.cleanup)
        self.project = (Path(self.temporary.name) / "project").resolve()
        core = self.project / "backend" / "core"
        core.mkdir(parents=True)
        # Copy only production source into the isolated checkout, never runtime files.
        sources = [
            *(
                Path("backend/core") / name
                for name in ("paths.py", "config.py", "types.py", "defaults.py")
            ),
            Path("backend/apps/asr/catalog.py"),
            Path("backend/apps/models/catalogs/llm.py"),
            Path("backend/apps/models/catalogs/vision_llm.py"),
            Path("backend/apps/tts/defaults.py"),
        ]
        for source in sources:
            target = self.project / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / source, target)
        (core / "__init__.py").touch()
        (core.parent / "__init__.py").touch()
        self.other_cwd = Path(self.temporary.name) / "unrelated-working-directory"
        self.other_cwd.mkdir()

    def load_paths(self, **overrides):
        env = {"PATH": os.defpath, "HOME": self.temporary.name, **overrides}
        if "SYSTEMROOT" in os.environ:
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json, sys; "
                "sys.path.insert(0, sys.argv[1]); "
                "from backend.core import paths, config; "
                "print(json.dumps({"
                "'project': str(paths.PROJECT_ROOT), "
                "'data': str(paths.DATA_DIR), "
                "'logs': str(paths.LOG_DIR), "
                "'db': str(paths.DB_PATH), "
                "'rag': str(paths.RAG_SOURCE_DIR), "
                "'models': str(config.MODELS_DIR)}))",
                str(self.project),
            ],
            cwd=self.other_cwd,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(result.stdout)

    def test_canonical_defaults_ignore_and_preserve_existing_legacy_files(self):
        legacy = {
            "app/data/profile-7/sentinel.txt": b"synthetic legacy profile",
            "app/db/localcortex.db": b"synthetic legacy database sentinel",
            "tmp_logs/sentinel.log": b"synthetic legacy log",
            "logs/sentinel.log": b"synthetic old root log",
        }
        for relative, content in legacy.items():
            path = self.project / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        result = self.load_paths()
        expected = {
            "project": self.project,
            "data": self.project / "data",
            "logs": self.project / ".temporary/logs",
            "db": self.project / "data/db/localcortex.db",
            "rag": self.project / "data/rag_sources",
            "models": self.project / "models",
        }
        self.assertEqual(result, {key: str(path) for key, path in expected.items()})
        for relative, content in legacy.items():
            self.assertEqual((self.project / relative).read_bytes(), content)
        self.assertFalse((self.project / "data/profile-7/sentinel.txt").exists())
        self.assertFalse((self.project / "data/db/localcortex.db").exists())
        self.assertFalse((self.project / ".temporary/logs/sentinel.log").exists())
        self.assertTrue((self.project / ".temporary/logs").is_dir())

    def test_relative_environment_overrides_resolve_from_project_not_cwd(self):
        result = self.load_paths(
            LOCALCORTEX_DATA_DIR="custom/runtime",
            LOCALCORTEX_LOG_DIR="custom/logs",
            LOCALCORTEX_DB_PATH="custom/database/synthetic.db",
            LOCALCORTEX_RAG_SOURCE_DIR="custom/sources",
            MODELS_DIR="custom/models",
        )
        for key, relative in {
            "data": "custom/runtime",
            "logs": "custom/logs",
            "db": "custom/database/synthetic.db",
            "rag": "custom/sources",
            "models": "custom/models",
        }.items():
            self.assertEqual(result[key], str(self.project / relative))

    def test_absolute_overrides_and_derived_defaults_follow_explicit_data_root(self):
        external = (Path(self.temporary.name) / "external").resolve()
        result = self.load_paths(
            LOCALCORTEX_DATA_DIR=str(external / "runtime"),
            LOCALCORTEX_LOG_DIR=str(external / "logs"),
            MODELS_DIR=str(external / "models"),
        )
        self.assertEqual(result["data"], str(external / "runtime"))
        self.assertEqual(result["logs"], str(external / "logs"))
        self.assertEqual(result["models"], str(external / "models"))
        self.assertEqual(result["db"], str(external / "runtime/db/localcortex.db"))
        self.assertEqual(result["rag"], str(external / "runtime/rag_sources"))
        explicit = self.load_paths(
            LOCALCORTEX_DB_PATH=str(external / "database/synthetic.db"),
            LOCALCORTEX_RAG_SOURCE_DIR=str(external / "sources"),
        )
        self.assertEqual(explicit["db"], str(external / "database/synthetic.db"))
        self.assertEqual(explicit["rag"], str(external / "sources"))


if __name__ == "__main__":
    unittest.main()
