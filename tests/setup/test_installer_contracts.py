"""Synthetic installer checks: no dependency installs or model downloads."""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import call, patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "installer_contract_core", ROOT / "setup" / "internal" / "setup_localcortex.py"
)
assert SPEC and SPEC.loader
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


class InstallerContracts(unittest.TestCase):
    def test_manifest_declares_python_runtime_and_separate_developer_extras(self):
        manifest = tomllib.loads((ROOT / "pyproject.toml").read_text())
        project = manifest["project"]
        self.assertEqual(project["requires-python"], ">=3.12")
        runtime = {item.split("==")[0].split("[")[0].lower() for item in project["dependencies"]}
        self.assertTrue({"fastapi", "piper-tts", "faster-whisper", "pillow", "openpyxl"} <= runtime)
        self.assertFalse({"ruff", "bandit", "pip-audit", "ai-repo-safety"} & runtime)
        self.assertIn("quality", project["optional-dependencies"])
        self.assertIn("repo-safety", project["optional-dependencies"])
        self.assertFalse((ROOT / "app" / "requirements.txt").exists())

    def test_failed_install_command_is_reported_with_its_exit_status(self):
        with patch.object(
            setup.subprocess, "run", return_value=subprocess.CompletedProcess([], 17)
        ):
            with self.assertRaisesRegex(setup.SetupError, "exit code 17"):
                setup.run(["synthetic-installer", "package with spaces"])

    def test_python_below_minimum_stops_before_creating_environment(self):
        with patch.object(setup.sys, "version_info", (3, 11)), patch.object(setup, "run") as run:
            with self.assertRaisesRegex(setup.SetupError, r"Python 3\.12\+"):
                setup.install_project_dependencies()
        run.assert_not_called()

    def test_install_reuses_runtime_venv_and_checks_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "pyproject.toml"
            manifest.touch()
            python = root / "venv" / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.touch()
            with (
                patch.object(setup, "ROOT", root),
                patch.object(setup, "REQUIREMENTS", manifest),
                patch.object(setup, "VENV_DIR", root / "venv"),
                patch.object(setup, "venv_python", return_value=python),
                patch.object(setup.sys, "version_info", (3, 12)),
                patch.object(
                    setup.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)
                ),
                patch.object(setup, "run") as run,
            ):
                setup.install_project_dependencies()
            self.assertEqual(
                run.call_args_list,
                [
                    call([str(python), "-m", "pip", "install", "--upgrade", "pip"]),
                    call([str(python), "-m", "pip", "install", str(root)]),
                    call([str(python), "-m", "pip", "check"]),
                ],
            )

    def test_incompatible_environment_is_preserved_before_recreation(self):
        for existing_python in (True, False):
            with (
                self.subTest(existing_python=existing_python),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                manifest = root / "pyproject.toml"
                manifest.touch()
                venv = root / "venv"
                venv.mkdir()
                marker = venv / "synthetic-marker.txt"
                marker.write_text("synthetic preserved content")
                python = venv / "bin" / "python"
                if existing_python:
                    python.parent.mkdir()
                    python.touch()

                def fake_install(command):
                    if command[1:3] == ["-m", "venv"]:
                        python.parent.mkdir(parents=True)
                        python.touch()

                probes = (
                    [subprocess.CompletedProcess([], 1), subprocess.CompletedProcess([], 0)]
                    if existing_python
                    else [subprocess.CompletedProcess([], 0)]
                )
                with (
                    patch.object(setup, "ROOT", root),
                    patch.object(setup, "REQUIREMENTS", manifest),
                    patch.object(setup, "VENV_DIR", venv),
                    patch.object(setup, "DOT_VENV_DIR", root / ".venv"),
                    patch.object(setup, "venv_python", return_value=python),
                    patch.object(setup.sys, "version_info", (3, 12)),
                    patch.object(setup.subprocess, "run", side_effect=probes),
                    patch.object(setup, "run", side_effect=fake_install) as run,
                ):
                    setup.install_project_dependencies()
                backups = list(root.glob("venv-backup-*"))
                self.assertEqual(len(backups), 1)
                self.assertEqual(
                    (backups[0] / marker.name).read_text(), "synthetic preserved content"
                )
                self.assertFalse(marker.exists())
                self.assertTrue(python.exists())
                self.assertEqual(
                    run.call_args_list[0], call([setup.sys.executable, "-m", "venv", str(venv)])
                )

    def test_new_environment_with_wrong_version_stops_before_pip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "pyproject.toml"
            manifest.touch()
            with (
                patch.object(setup, "REQUIREMENTS", manifest),
                patch.object(setup, "VENV_DIR", root / "venv"),
                patch.object(setup, "DOT_VENV_DIR", root / ".venv"),
                patch.object(setup, "venv_python", return_value=root / "venv/bin/python"),
                patch.object(setup.sys, "version_info", (3, 12)),
                patch.object(
                    setup.subprocess, "run", return_value=subprocess.CompletedProcess([], 1)
                ),
                patch.object(setup, "run") as run,
            ):
                with self.assertRaisesRegex(setup.SetupError, "requires Python 3.12"):
                    setup.install_project_dependencies()
            self.assertEqual(len(run.call_args_list), 1)
            self.assertEqual(run.call_args.args[0][1:3], ["-m", "venv"])

    def test_verify_only_never_invokes_installers(self):
        with (
            patch.object(setup, "parse_args", return_value=argparse.Namespace(verify_only=True)),
            patch.object(setup, "host_os", return_value="linux"),
            patch.object(setup, "verify_environment", return_value=True) as verify,
            patch.object(setup, "install_system_dependencies") as system,
            patch.object(setup, "install_project_dependencies") as project,
            patch.object(setup, "install_developer_safety") as safety,
        ):
            self.assertEqual(setup.main(), 0)
        verify.assert_called_once_with("linux")
        system.assert_not_called()
        project.assert_not_called()
        safety.assert_not_called()

    def test_main_reports_install_failure_and_does_not_verify_success(self):
        with (
            patch.object(setup, "parse_args", return_value=argparse.Namespace(verify_only=False)),
            patch.object(setup, "host_os", return_value="linux"),
            patch.object(
                setup,
                "install_system_dependencies",
                side_effect=setup.SetupError("synthetic failure"),
            ),
            patch.object(setup, "install_project_dependencies") as project,
            patch.object(setup, "verify_environment") as verify,
        ):
            self.assertEqual(setup.main(), 1)
        project.assert_not_called()
        verify.assert_not_called()

    def test_linux_package_manager_commands_preserve_package_arguments(self):
        expected = {
            "apt-get": [
                ["sudo", "apt-get", "update"],
                ["sudo", "apt-get", "install", "-y", "synthetic-package"],
            ],
            "dnf": [["sudo", "dnf", "install", "-y", "synthetic-package"]],
            "pacman": [["sudo", "pacman", "-S", "--needed", "--noconfirm", "synthetic-package"]],
            "zypper": [["sudo", "zypper", "--non-interactive", "install", "synthetic-package"]],
        }
        for manager, commands in expected.items():
            with (
                self.subTest(manager=manager),
                patch.object(setup, "sudo_prefix", return_value=["sudo"]),
                patch.object(setup, "run") as run,
            ):
                setup.install_linux(manager, ["synthetic-package"])
                self.assertEqual(run.call_args_list, [call(command) for command in commands])

    @unittest.skipIf(os.name == "nt", "requires POSIX shell")
    def test_linux_terminal_dispatch_runs_non_executable_bootstrap(self):
        for terminal in ("x-terminal-emulator", "gnome-terminal", "konsole", "xterm"):
            with (
                self.subTest(terminal=terminal),
                tempfile.TemporaryDirectory(prefix="synthetic terminal ") as directory,
            ):
                project = Path(directory)
                bootstrap = project / "setup/internal/bootstrap.sh"
                bootstrap.parent.mkdir(parents=True)
                bootstrap.write_bytes((ROOT / "setup/internal/bootstrap.sh").read_bytes())
                bootstrap.chmod(0o644)
                bin_dir = project / "fake-bin"
                bin_dir.mkdir()
                # Isolate PATH so no real terminal, installer, or interpreter can run.
                for utility in ("dirname", "env"):
                    (bin_dir / utility).symlink_to(shutil.which(utility))
                scripts = {
                    "uname": '#!/bin/sh\nprintf "Linux\\n"\n',
                    terminal: '#!/bin/sh\nshift\nexec "$@"\n',
                    "python3.12": '#!/bin/sh\n[ "$1" = "-c" ] && exit 0\nprintf "%s\\n" "$@"\nexit 19\n',
                }
                for name, source in scripts.items():
                    executable = bin_dir / name
                    executable.write_text(source)
                    executable.chmod(0o755)
                arguments = ["--verify-only", "path with spaces", "", "literal!value", "*.txt"]
                result = subprocess.run(
                    ["/bin/sh", str(bootstrap), *arguments],
                    cwd=project.parent,
                    env={**os.environ, "PATH": str(bin_dir), "LOCALCORTEX_SETUP_TERMINAL": "0"},
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 19, result.stderr)
                self.assertEqual(
                    result.stdout.splitlines(),
                    [str(bootstrap.with_name("setup_localcortex.py")), *arguments],
                )

    def test_windows_candidate_probe_errors_continue_before_launching_payload(self):
        for name, payload in (
            ("bootstrap.ps1", "setup_localcortex.py"),
            ("start.ps1", "run_localcortex.py"),
        ):
            with self.subTest(name=name):
                source = (ROOT / "setup/internal" / name).read_text()
                # Structural coverage supplements POSIX execution; PS 5.1 needs a Windows host.
                self.assertRegex(
                    source,
                    re.compile(
                        r"foreach \(\$candidate in \$candidates\).*?try\s*\{\s*"
                        r"& \$candidate\.Command @Prefix -c [^\n]+2>\$null\s*"
                        r"\}\s*catch\s*\{\s*(?:#[^\n]*\n\s*)?continue\s*\}"
                        r"\s*if \(\$LASTEXITCODE -eq 0\)",
                        re.DOTALL | re.IGNORECASE,
                    ),
                )
                self.assertLess(
                    source.index('"-3.12"') if name == "bootstrap.ps1" else source.index("'-3.12'"),
                    source.index('"-3"') if name == "bootstrap.ps1" else source.index("'-3'"),
                )
                self.assertIn(payload, source)
                self.assertRegex(
                    source,
                    r"& \$Python\.Command @Prefix \$SetupCore @args"
                    if name == "bootstrap.ps1"
                    else r"& \$candidate\.Command @prefix \(Join-Path \$Root 'run_localcortex.py'\) @args",
                )
                self.assertIn(
                    "$SetupExit = $LASTEXITCODE"
                    if name == "bootstrap.ps1"
                    else "exit $LASTEXITCODE",
                    source,
                )

    @unittest.skipIf(os.name == "nt", "requires POSIX shell")
    def test_setup_wrappers_forward_arguments_from_paths_with_spaces(self):
        with tempfile.TemporaryDirectory(prefix="synthetic installer ") as directory:
            project = Path(directory)
            for name in (
                "setup/setup_macos.command",
                "setup/setup_linux.sh",
                "setup/internal/bootstrap.sh",
            ):
                destination = project / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes((ROOT / name).read_bytes())
            bin_dir = project / "fake-bin"
            bin_dir.mkdir()
            python = bin_dir / "python3.12"
            python.write_text(
                '#!/bin/sh\n[ "$1" = "-c" ] && exit 0\nprintf "%s\\n" "$@"\nexit 19\n'
            )
            python.chmod(0o755)
            arguments = ["--verify-only", "path with spaces", "", "literal!value", "*.txt"]
            for name in ("setup_macos.command", "setup_linux.sh"):
                with self.subTest(name=name):
                    result = subprocess.run(
                        ["/bin/sh", str(project / "setup" / name), *arguments],
                        cwd=project.parent,
                        env={
                            **os.environ,
                            "PATH": f"{bin_dir}:/usr/bin:/bin",
                            "LOCALCORTEX_SETUP_TERMINAL": "1",
                        },
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 19, result.stderr)
                    self.assertEqual(
                        result.stdout.splitlines(),
                        [str(project / "setup/internal/setup_localcortex.py"), *arguments],
                    )


if __name__ == "__main__":
    unittest.main()
