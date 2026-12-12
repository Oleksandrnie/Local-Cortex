from __future__ import annotations

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from scripts import scoped_push_gate as scoped
from scripts import setup_repo_safety as setup


ROOT = Path(__file__).resolve().parents[2]
GITLEAKS = ["gitleaks", "detect", "--source", ".", "--redact", "--no-banner", "--exit-code", "1"]
TRUFFLEHOG = [
    "trufflehog",
    "git",
    "file://.",
    "--no-update",
    "--since-commit",
    "old",
    "--exclude-paths",
    "/synthetic/exclusions",
    "--results=verified,unknown",
    "--fail",
]
SCOPE = scoped.PushScope("a" * 40, "b" * 40, "c" * 40, "refs/heads/publish")


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=root, text=True, stderr=subprocess.PIPE
    ).strip()


class RepositorySafetyHookTests(unittest.TestCase):
    def test_hooks_delegate_to_shared_runner(self) -> None:
        self.assertIn(
            '"$HOOK_DIR/../scripts/run_repo_safety_hook.sh" commit',
            (ROOT / ".githooks/pre-commit").read_text(),
        )
        self.assertIn(
            '"$HOOK_DIR/../scripts/run_repo_safety_hook.sh" push',
            (ROOT / ".githooks/pre-push").read_text(),
        )
        runner = (ROOT / "scripts/run_repo_safety_hook.sh").read_text()
        self.assertIn('scoped_push_gate.py" --from-hook', runner)
        self.assertNotIn("GIT_CONFIG_COUNT=", runner)

    def test_manual_push_gate_uses_the_same_adapter(self) -> None:
        with (
            patch.object(setup, "safety_python", return_value=Path("safety-python")),
            patch.object(setup, "run") as run,
        ):
            run.return_value.returncode = 17
            self.assertEqual(setup.gate("push"), 17)
        self.assertEqual(
            run.call_args.args[0], ["safety-python", str(ROOT / "scripts/scoped_push_gate.py")]
        )

    def test_commit_gate_is_unchanged(self) -> None:
        with (
            patch.object(setup, "safety_python", return_value=Path("safety-python")),
            patch.object(setup, "run") as run,
        ):
            run.return_value.returncode = 0
            self.assertEqual(setup.gate("commit"), 0)
        self.assertEqual(run.call_args.args[0][1:5], ["-m", "ai_repo_safety", "gate", "--when"])

    def test_scanner_scope_is_immutable_and_preserves_filters(self) -> None:
        leaks = scoped.scanner_command(GITLEAKS, SCOPE)
        truffle = scoped.scanner_command(TRUFFLEHOG, SCOPE)
        self.assertEqual(leaks[-1], f"--log-opts={SCOPE.base}..{SCOPE.head}")
        self.assertEqual(truffle[5], SCOPE.since)
        self.assertEqual(truffle[-3:], ["--branch", SCOPE.head, "--skip-additional-refs"])
        self.assertEqual(truffle[6:10], TRUFFLEHOG[6:10])
        self.assertEqual(TRUFFLEHOG[5], "old")

    def test_unexpected_scanner_commands_fail_closed(self) -> None:
        for command in (
            ["gitleaks", "git", "."],
            ["trufflehog", "filesystem", "."],
            TRUFFLEHOG[:-1],
        ):
            with self.subTest(command=command), self.assertRaises(RuntimeError):
                scoped.scanner_command(command, SCOPE)

    def test_full_history_scans_include_root_and_preserve_filters(self) -> None:
        full = scoped.PushScope("a" * 40, None, None, "refs/heads/publish")
        filesystem = ["trufflehog", "filesystem", ".", "--no-update", *TRUFFLEHOG[6:]]
        self.assertEqual(scoped.scanner_command(GITLEAKS, full)[-1], f"--log-opts={full.head}")
        for command in (TRUFFLEHOG, filesystem):
            adjusted = scoped.scanner_command(command, full)
            self.assertEqual(adjusted[:4], ["trufflehog", "git", "file://.", "--no-update"])
            self.assertEqual(adjusted[4:8], TRUFFLEHOG[6:])
            self.assertNotIn("--since-commit", adjusted)
            self.assertEqual(
                adjusted[-4:],
                ["--fail-on-scan-errors", "--branch", full.head, "--skip-additional-refs"],
            )

    def test_full_history_pipeline_audits_full_tree(self) -> None:
        package, gate, seen = self.fake_package()
        full = scoped.PushScope("a" * 40, "b" * 40, None, "refs/heads/publish")
        with (
            patch.dict(sys.modules, {"ai_repo_safety": package, "ai_repo_safety.gate": gate}),
            patch.object(scoped, "resolve_scope", return_value=full),
            patch.object(scoped.subprocess, "run") as audit,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(scoped.run_push_gate(ROOT, "origin/dev"), 0)
        self.assertEqual(audit.call_args.args[0][-1], "--full-tree")
        self.assertNotIn("--range", audit.call_args.args[0])

    def test_non_scanner_helpers_are_unchanged(self) -> None:
        command = ["python", "scan_mcp_config.py"]
        self.assertIs(scoped.scanner_command(command, SCOPE), command)

    def fake_package(self):
        package = ModuleType("ai_repo_safety")
        package.__version__ = scoped.SUPPORTED_VERSION
        gate = ModuleType("ai_repo_safety.gate")
        seen = []

        def run_cmd(command, **kwargs):
            seen.append((command, kwargs))
            return 0, "", ""

        def run_gate(root, *, when):
            self.assertEqual(when, "push")
            # Keep all upstream helper/policy operations in the pipeline.
            for command in (
                ["python", "forbid_sensitive_files.py", "--all"],
                ["python", "scan_mcp_config.py"],
                GITLEAKS,
                TRUFFLEHOG,
                ["python", "lockfile_audit.py"],
            ):
                code, _, _ = gate.run_cmd(command, cwd=root, timeout=300)
                if code:
                    return code
            return 0

        gate.run_cmd = run_cmd
        gate.run_gate = run_gate
        package.gate = gate
        return package, gate, seen

    def test_full_pipeline_preserves_inherited_git_config_and_restores_adapter(self) -> None:
        package, gate, seen = self.fake_package()
        original = gate.run_cmd
        config = {
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "test.inherited",
            "GIT_CONFIG_VALUE_0": "synthetic",
        }
        with (
            patch.dict(sys.modules, {"ai_repo_safety": package, "ai_repo_safety.gate": gate}),
            patch.object(scoped, "resolve_scope", return_value=SCOPE),
            patch.object(scoped.subprocess, "run") as path_audit,
            patch.dict(os.environ, config),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(scoped.run_push_gate(ROOT, "origin/dev"), 0)
            self.assertEqual({key: os.environ[key] for key in config}, config)
        self.assertIs(gate.run_cmd, original)
        self.assertEqual(len(seen), 5)
        self.assertIn("--all", seen[0][0])
        self.assertEqual(seen[-1][0], ["python", "lockfile_audit.py"])
        self.assertEqual(path_audit.call_args.args[0][-2:], ["--range", SCOPE.base])

    def test_scanner_failure_is_propagated_and_adapter_restored(self) -> None:
        for scanner in ("gitleaks", "trufflehog"):
            package, gate, _ = self.fake_package()
            original = gate.run_cmd

            def fail(command, **kwargs):
                return (
                    (183, "", "synthetic finding")
                    if command[0] == scanner
                    else original(command, **kwargs)
                )

            gate.run_cmd = fail
            with (
                self.subTest(scanner=scanner),
                patch.dict(sys.modules, {"ai_repo_safety": package, "ai_repo_safety.gate": gate}),
                patch.object(scoped, "resolve_scope", return_value=SCOPE),
                patch.object(scoped.subprocess, "run"),
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(scoped.run_push_gate(ROOT, "origin/dev"), 183)
            self.assertIs(gate.run_cmd, fail)

    def test_scanner_disappearing_during_gate_fails_closed(self) -> None:
        package, gate, _ = self.fake_package()
        original = gate.run_cmd

        def missing(command, **kwargs):
            return (
                (127, "", "not found")
                if command[0] == "trufflehog"
                else original(command, **kwargs)
            )

        gate.run_cmd = missing
        with (
            patch.dict(sys.modules, {"ai_repo_safety": package, "ai_repo_safety.gate": gate}),
            patch.object(scoped, "resolve_scope", return_value=SCOPE),
            patch.object(scoped.subprocess, "run"),
            redirect_stdout(io.StringIO()),
            self.assertRaises(RuntimeError),
        ):
            scoped.run_push_gate(ROOT, "origin/dev")
        self.assertIs(gate.run_cmd, missing)

    def test_package_upgrade_or_skipped_scanners_fail_closed(self) -> None:
        for version, skip in (("future-version", False), (scoped.SUPPORTED_VERSION, True)):
            package, gate, _ = self.fake_package()
            package.__version__ = version
            if skip:
                gate.run_gate = lambda *args, **kwargs: 0
            with (
                self.subTest(version=version, skip=skip),
                patch.dict(sys.modules, {"ai_repo_safety": package, "ai_repo_safety.gate": gate}),
                patch.object(scoped, "resolve_scope", return_value=SCOPE),
                patch.object(scoped.subprocess, "run"),
                redirect_stdout(io.StringIO()),
                self.assertRaises(RuntimeError),
            ):
                scoped.run_push_gate(ROOT, "origin/dev")


class GitFixture(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(prefix="synthetic-safety-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        git(self.root, "init", "-b", "publish")
        git(self.root, "config", "user.name", "Synthetic Fixture")
        git(self.root, "config", "user.email", "fixture@example.invalid")
        (self.root / "note.txt").write_text("Synthetic baseline\n")
        self.commit("base")
        self.base = git(self.root, "rev-parse", "HEAD")
        git(self.root, "update-ref", "refs/remotes/origin/dev", self.base)
        (self.root / "note.txt").write_text("Synthetic change\n")
        self.commit("change")
        self.head = git(self.root, "rev-parse", "HEAD")

    def commit(self, message: str) -> None:
        git(self.root, "add", "--all")
        git(self.root, "commit", "-m", message)


class GitScopeTests(GitFixture):
    def test_scope_uses_target_instead_of_same_branch_upstream(self) -> None:
        git(self.root, "config", "branch.publish.remote", "origin")
        git(self.root, "config", "branch.publish.merge", "refs/heads/publish")
        git(self.root, "update-ref", "refs/remotes/origin/publish", self.head)
        scope = scoped.resolve_scope(self.root, "origin/dev")
        self.assertEqual((scope.head, scope.base, scope.since), (self.head, self.base, self.base))

    def test_hook_accepts_only_the_checked_out_commit(self) -> None:
        scoped.resolve_scope(
            self.root,
            "origin/dev",
            f"refs/heads/publish {self.head} refs/heads/publish {self.base}\n",
        )
        for raw in (
            "malformed",
            f"refs/heads/other {self.head} refs/heads/other {self.base}",
            f"refs/heads/publish {self.base} refs/heads/publish {self.base}",
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                scoped.resolve_scope(self.root, "origin/dev", raw)

    def test_missing_base_scans_full_history_and_detached_head_fails_closed(self) -> None:
        scope = scoped.resolve_scope(self.root, "origin/missing")
        self.assertEqual(scope.head, self.head)
        self.assertIsNone(scope.base)
        self.assertIsNone(scope.since)
        git(self.root, "checkout", "--detach")
        with self.assertRaises(subprocess.CalledProcessError):
            scoped.resolve_scope(self.root, "origin/dev")

    def test_unrelated_base_scans_full_history(self) -> None:
        git(self.root, "checkout", "--orphan", "snapshot")
        self.commit("synthetic root snapshot")
        scope = scoped.resolve_scope(self.root, "origin/dev")
        self.assertEqual(scope.base, self.base)
        self.assertIsNone(scope.since)
        self.assertEqual(scope.head, git(self.root, "rev-parse", "HEAD"))

    def test_local_or_option_base_is_rejected(self) -> None:
        for base in ("publish", "--all", "--evil/value"):
            with self.subTest(base=base), self.assertRaises(ValueError):
                scoped.resolve_scope(self.root, base)


SAFETY_PYTHON = next(
    (
        path
        for path in (
            ROOT / ".repo-safety-venv/bin/python",
            ROOT / ".repo-safety-venv/Scripts/python.exe",
        )
        if path.is_file()
    ),
    None,
)


@unittest.skipUnless(
    SAFETY_PYTHON and shutil.which("gitleaks") and shutil.which("trufflehog"),
    "requires the repo safety environment and installed scanners",
)
class RealScannerTests(GitFixture):
    def prepare_scanner_fixture(self) -> None:
        # An explicit synthetic rule exercises blocking without real credentials
        # or contacting a credential verification endpoint.
        (self.root / ".gitleaks.toml").write_text("""[extend]
useDefault = true
[[rules]]
id = "synthetic-safety-marker"
description = "Synthetic regression marker"
regex = 'SYNTHETIC_BLOCK_ME_[A-Z]{5}'
""")
        (self.root / "scripts").mkdir()
        shutil.copyfile(
            ROOT / "scripts/check_commit_data.py", self.root / "scripts/check_commit_data.py"
        )
        self.commit("scanner fixture")
        self.base = git(self.root, "rev-parse", "HEAD")
        git(self.root, "update-ref", "refs/remotes/origin/dev", self.base)
        git(self.root, "checkout", "-b", "unrelated-archive")
        (self.root / "archived.txt").write_text("SYNTHETIC_BLOCK_ME_DEMOX\n")
        self.commit("synthetic unrelated finding")
        git(self.root, "checkout", "publish")
        (self.root / "note.txt").write_text("Clean proposed change\n")
        self.commit("clean proposal")

    def run_real_gate(self):
        code = (
            "import sys; from pathlib import Path; "
            "sys.path.insert(0,sys.argv[1]); from scripts.scoped_push_gate import run_push_gate; "
            'sys.exit(run_push_gate(Path(sys.argv[2]),"origin/dev"))'
        )
        return subprocess.run(
            [str(SAFETY_PYTHON), "-c", code, str(ROOT), str(self.root)],
            cwd=self.root,
            text=True,
            capture_output=True,
            timeout=45,
        )

    def prepare_root_snapshot(self, *, marker: bool, missing_base: bool = False) -> None:
        self.prepare_scanner_fixture()
        # Preserve old refs, including an archived finding, while publishing a
        # truly parentless synthetic snapshot with independent history.
        git(self.root, "checkout", "--orphan", "snapshot")
        if marker:
            (self.root / "root-marker.txt").write_text("SYNTHETIC_BLOCK_ME_DEMOX\n")
        self.commit("synthetic root snapshot")
        root_commit = git(self.root, "rev-parse", "HEAD")
        self.assertEqual(git(self.root, "rev-list", "--parents", "-n", "1", "HEAD"), root_commit)
        if marker:
            (self.root / "root-marker.txt").unlink()
            self.commit("remove root marker from current tree")
        if missing_base:
            git(self.root, "update-ref", "-d", "refs/remotes/origin/dev")

    def test_actual_scanners_ignore_unrelated_refs_for_root_snapshot(self) -> None:
        self.prepare_root_snapshot(marker=False)
        result = self.run_real_gate()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("full reachable HEAD", result.stdout)
        self.assertIn("--skip-additional-refs", result.stdout)

    def test_actual_scanners_ignore_old_refs_when_target_is_absent(self) -> None:
        self.prepare_root_snapshot(marker=False, missing_base=True)
        result = self.run_real_gate()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("full reachable HEAD", result.stdout)
        self.assertIn("scoped scanner: trufflehog git", result.stdout)

    def test_actual_scanners_block_root_finding_with_unrelated_target(self) -> None:
        self.prepare_root_snapshot(marker=True)
        result = self.run_real_gate()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("push gate blocked", result.stdout)

    def test_actual_scanners_block_root_finding_without_target(self) -> None:
        self.prepare_root_snapshot(marker=True, missing_base=True)
        result = self.run_real_gate()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("push gate blocked", result.stdout)

    def test_actual_package_and_scanners_ignore_unrelated_refs(self) -> None:
        self.prepare_scanner_fixture()
        result = self.run_real_gate()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("--branch", result.stdout)
        self.assertIn("push gate passed", result.stdout)

    def test_actual_package_blocks_a_finding_in_the_proposed_history(self) -> None:
        self.prepare_scanner_fixture()
        (self.root / "proposed.txt").write_text("SYNTHETIC_BLOCK_ME_DEMOX\n")
        self.commit("synthetic proposed finding")
        # A later deletion must not conceal a finding in an intermediate commit.
        (self.root / "proposed.txt").unlink()
        self.commit("remove synthetic marker")
        result = self.run_real_gate()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("push gate blocked", result.stdout)


if __name__ == "__main__":
    unittest.main()
