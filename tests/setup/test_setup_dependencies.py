from __future__ import annotations

import importlib.util
import io
import os
import tempfile
import unittest
import subprocess
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "setup_localcortex", ROOT / "setup" / "internal" / "setup_localcortex.py"
)
assert SPEC and SPEC.loader
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


class SetupDependencyTests(unittest.TestCase):
    def test_supported_operating_systems_are_normalized(self) -> None:
        expectations = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}
        for reported, expected in expectations.items():
            with (
                self.subTest(reported=reported),
                patch.object(setup.platform, "system", return_value=reported),
            ):
                self.assertEqual(setup.host_os(), expected)

    def test_unknown_operating_system_fails_explicitly(self) -> None:
        with patch.object(setup.platform, "system", return_value="Plan9"):
            with self.assertRaises(setup.SetupError):
                setup.host_os()

    def test_linux_package_manager_detection_has_stable_precedence(self) -> None:
        with patch.object(
            setup.shutil,
            "which",
            side_effect=lambda name: "/bin/apt-get" if name == "apt-get" else None,
        ):
            self.assertEqual(setup.linux_package_manager(), "apt-get")

    def test_missing_commands_only_returns_absent_tools(self) -> None:
        with patch.object(
            setup.shutil,
            "which",
            side_effect=lambda name: f"/bin/{name}" if name == "git" else None,
        ):
            self.assertEqual(setup.missing_commands(["git", "ffmpeg"]), ["ffmpeg"])

    def test_setup_builds_the_standard_whisper_cli_without_model_artifacts(self) -> None:
        source = (ROOT / "setup" / "internal" / "setup_localcortex.py").read_text(encoding="utf-8")
        self.assertNotIn("ollama pull", source)
        self.assertIn("setup_whisper_cpp_macos.sh", source)
        self.assertIn('"WHISPER_CPP_DOWNLOAD_MODEL": "0"', source)
        self.assertIn('"WHISPER_CPP_ENABLE_COREML": "0"', source)
        self.assertIn('"WHISPER_CPP_DOWNLOAD_VAD": "1"', source)

    def test_macos_whisper_cli_build_skips_when_already_executable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cli = Path(temp_dir) / "whisper-cli"
            cli.write_text("#!/bin/sh\n", encoding="utf-8")
            cli.chmod(0o755)
            vad_model = Path(temp_dir) / "ggml-silero-v6.2.0.bin"
            vad_model.write_bytes(b"vad")
            with (
                patch.object(setup, "WHISPER_CPP_CLI", cli),
                patch.object(setup, "WHISPER_CPP_VAD_MODEL", vad_model),
                patch.object(setup, "run") as run_mock,
            ):
                setup.build_whisper_cpp_cli("macos")
            run_mock.assert_not_called()

    def test_macos_whisper_setup_creates_relocatable_cli_link(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            whisper_dir = temp / "relocated" / "models" / "whisper_cpp"
            source_dir = whisper_dir / "source"
            build_dir = source_dir / "build"
            built_cli = build_dir / "bin" / "whisper-cli"
            built_cli.parent.mkdir(parents=True)
            built_cli.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            built_cli.chmod(0o755)
            (source_dir / ".git").mkdir()
            (build_dir / "CMakeFiles").mkdir()
            stale_cache = build_dir / "CMakeCache.txt"
            stale_cache.write_text(
                "CMAKE_HOME_DIRECTORY:INTERNAL=/old/checkout/models/whisper_cpp/source\n",
                encoding="utf-8",
            )

            fake_bin = temp / "fake-bin"
            fake_bin.mkdir()
            for command in ("git", "cmake", "curl"):
                stub = fake_bin / command
                stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                stub.chmod(0o755)

            stale_link = whisper_dir / "bin" / "whisper-cli"
            stale_link.parent.mkdir(parents=True)
            stale_link.symlink_to("/old/checkout/models/whisper_cpp/source/build/bin/whisper-cli")

            env = os.environ.copy()
            env.update(
                {
                    "PATH": f"{fake_bin}:{env.get('PATH', '')}",
                    "WHISPER_CPP_DIR": str(whisper_dir),
                    "WHISPER_CPP_SOURCE_DIR": str(source_dir),
                    "WHISPER_CPP_BUILD_DIR": str(build_dir),
                    "WHISPER_CPP_ENABLE_COREML": "0",
                    "WHISPER_CPP_DOWNLOAD_MODEL": "0",
                    "WHISPER_CPP_DOWNLOAD_VAD": "0",
                }
            )
            completed = subprocess.run(
                ["/bin/bash", str(ROOT / "setup" / "internal" / "setup_whisper_cpp_macos.sh")],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertEqual(completed.returncode, 0, completed.stderr or completed.stdout)
            self.assertTrue(stale_link.is_symlink())
            self.assertEqual(os.readlink(stale_link), "../source/build/bin/whisper-cli")
            self.assertTrue(os.access(stale_link, os.X_OK))
            self.assertFalse(stale_cache.exists())
            self.assertFalse((build_dir / "CMakeFiles").exists())

            setup_source = (ROOT / "setup" / "internal" / "setup_whisper_cpp_macos.sh").read_text(
                encoding="utf-8"
            )
            self.assertIn("-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON", setup_source)
            self.assertIn("-DCMAKE_BUILD_RPATH=@loader_path", setup_source)

    def test_setup_uses_canonical_requirements_and_runtime_venv(self) -> None:
        self.assertEqual(setup.REQUIREMENTS, ROOT / "pyproject.toml")
        self.assertEqual(setup.VENV_DIR, ROOT / "venv")
        self.assertEqual(setup.DOT_VENV_DIR, ROOT / ".venv")

    def test_developer_safety_setup_is_scoped_to_git_checkouts(self) -> None:
        source = (ROOT / "setup" / "internal" / "setup_localcortex.py").read_text(encoding="utf-8")
        self.assertIn("install_developer_safety()", source)
        self.assertIn('"install", "--install-tools"', source)
        self.assertIn('"git", "rev-parse", "--show-toplevel"', source)
        self.assertIn(
            "No Git checkout detected; skipping developer-only repository safeguards.", source
        )

    def test_development_checkout_detection_requires_checkout_root(self) -> None:
        completed = subprocess.CompletedProcess([], 0, stdout=f"{ROOT}\n", stderr="")
        with patch.object(setup.subprocess, "run", return_value=completed):
            self.assertTrue(setup.is_development_checkout())
        with patch.object(
            setup.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 128, stdout="", stderr="fatal"),
        ):
            self.assertFalse(setup.is_development_checkout())

    def test_developer_safety_setup_requires_confirmation(self) -> None:
        with (
            patch.object(setup, "is_development_checkout", return_value=True),
            patch.object(setup, "ask", return_value=False),
            self.assertRaisesRegex(
                setup.SetupError, "cannot complete without repository safeguards"
            ),
        ):
            setup.install_developer_safety()

    def test_all_setup_entry_points_are_collocated(self) -> None:
        entry_points = (
            "setup_macos.command",
            "setup_linux.sh",
            "setup_windows.bat",
        )
        for name in entry_points:
            with self.subTest(name=name):
                self.assertTrue((ROOT / "setup" / name).is_file())
                self.assertFalse((ROOT / name).exists())
        for name in ("setup_macos.command", "setup_linux.sh"):
            with self.subTest(executable=name):
                self.assertTrue(os.access(ROOT / "setup" / name, os.X_OK))

    def test_shell_entry_point_resolves_core_from_its_own_directory(self) -> None:
        source = (ROOT / "setup" / "internal" / "bootstrap.sh").read_text(encoding="utf-8")
        self.assertIn('PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)', source)
        self.assertIn('"$SCRIPT_DIR/setup_localcortex.py"', source)
        self.assertIn("python3.12 python3.13 python3.14 python3 python", source)

    def test_dot_venv_is_preserved_and_explained(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            requirements = temp / "requirements.txt"
            requirements.write_text("", encoding="utf-8")
            dot_venv = temp / ".venv"
            dot_venv.mkdir()
            output = io.StringIO()
            with (
                patch.object(setup, "REQUIREMENTS", requirements),
                patch.object(setup, "VENV_DIR", temp / "venv"),
                patch.object(setup, "DOT_VENV_DIR", dot_venv),
                patch.object(setup.sys, "version_info", (3, 12, 0)),
                patch.object(setup, "run"),
                patch.object(
                    setup.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)
                ),
                redirect_stdout(output),
            ):
                setup.install_project_dependencies()
            self.assertIn("The existing .venv is left untouched", output.getvalue())
            self.assertTrue(dot_venv.is_dir())

    def test_posix_start_launcher_prefers_runtime_venv(self) -> None:
        source = (ROOT / "setup" / "internal" / "start.sh").read_text(encoding="utf-8")
        self.assertLess(source.index("venv/bin/python"), source.index("python3.12 python3.13"))

    @unittest.skipIf(os.name == "nt", "POSIX launchers require /bin/sh")
    def test_posix_launchers_forward_arguments_and_exit_status(self) -> None:
        with tempfile.TemporaryDirectory(prefix="localcortex launcher ") as directory:
            project = Path(directory)
            names = ("start_linux.sh", "start_macos.command", "setup/internal/start.sh")
            for name in names:
                destination = project / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes((ROOT / name).read_bytes())
            python = project / "venv" / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.write_text(
                '#!/bin/sh\n[ "$1" = "-c" ] && exit 0\nprintf "%s\\n" "$@"\nexit 23\n',
                encoding="utf-8",
            )
            python.chmod(0o755)
            arguments = ["--lan", "--port-file", "path with spaces", "literal!value", "", "*.txt"]
            for name in names[:2]:
                with self.subTest(name=name):
                    completed = subprocess.run(
                        ["/bin/sh", str(project / name), *arguments],
                        cwd=project.parent,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(completed.returncode, 23, completed.stderr)
                    self.assertEqual(
                        completed.stdout.splitlines(), ["run_localcortex.py", *arguments]
                    )

    def test_windows_start_launcher_prefers_runtime_venv(self) -> None:
        source = (ROOT / "setup" / "internal" / "start.ps1").read_text(encoding="utf-8")
        self.assertLess(source.index(r"venv\Scripts\python.exe"), source.index("Command = 'py'"))

    def test_direct_python3_launcher_reaches_cli(self) -> None:
        completed = subprocess.run(
            [setup.sys.executable, "run_localcortex.py", "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr or completed.stdout)
        self.assertIn("Launch localCortex", completed.stdout)


if __name__ == "__main__":
    unittest.main()
