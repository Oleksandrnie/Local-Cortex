"""Offline contracts for isolated tool installation and runtime verification."""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


installer = load("dependency_group_installer", "setup/internal/install_dependencies.py")
setup = load("runtime_verify_setup", "setup/internal/setup_localcortex.py")


class DependencyGroupInstallTests(unittest.TestCase):
    def test_safety_install_uses_only_its_declared_dependencies(self):
        expected = installer.dependencies("repo-safety")
        self.assertTrue(expected)
        self.assertFalse(set(expected) & set(installer.dependencies("app")))
        with (
            patch.object(
                installer.argparse.ArgumentParser,
                "parse_args",
                return_value=argparse.Namespace(group="repo-safety"),
            ),
            patch.object(installer.sys, "prefix", "synthetic-venv"),
            patch.object(installer.subprocess, "run") as run,
        ):
            self.assertEqual(installer.main(), 0)
        self.assertEqual(
            run.call_args_list[0].args[0], [sys.executable, "-m", "pip", "install", *expected]
        )
        self.assertEqual(run.call_args_list[1].args[0], [sys.executable, "-m", "pip", "check"])

    def test_global_interpreter_is_rejected_before_install(self):
        with (
            patch.object(
                installer.argparse.ArgumentParser,
                "parse_args",
                return_value=argparse.Namespace(group="quality"),
            ),
            patch.object(installer.sys, "prefix", sys.base_prefix),
            patch.object(installer.subprocess, "run") as run,
            self.assertRaises(SystemExit),
        ):
            installer.main()
        run.assert_not_called()

    def test_verify_only_rejects_old_runtime_before_importing_packages(self):
        actual_run = subprocess.run

        def simulate_old_python(command, **kwargs):
            code = command[2]
            return actual_run(
                [sys.executable, "-c", "import sys; sys.version_info = (3, 11); " + code], **kwargs
            )

        with tempfile.TemporaryDirectory() as directory:
            python = Path(directory) / "python"
            python.touch()
            # Keep mocks local: patching these shared stdlib modules can leak
            # into unrelated runtime tests that use shutil or subprocess.
            with (
                patch.object(setup, "venv_python", return_value=python),
                patch.object(setup, "is_development_checkout", return_value=False),
                patch.object(
                    setup,
                    "shutil",
                    SimpleNamespace(which=lambda _command: "synthetic-tool"),
                ),
                patch.object(
                    setup,
                    "subprocess",
                    SimpleNamespace(run=simulate_old_python),
                ),
            ):
                self.assertFalse(setup.verify_environment("linux"))


if __name__ == "__main__":
    unittest.main()
