#!/usr/bin/env python3
"""Run the complete pinned safety gate with scanners scoped to the proposed branch.

ai-repo-safety 0.1.9 has no branch/range options. Adapt only its two scanner
commands; keep its sensitive-file, MCP, reporting and optional lockfile checks.
The version and command shapes are checked so an upgrade cannot silently scan
the wrong refs or omit a scanner. No installed package files are modified.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_VERSION = "0.1.9"


@dataclass(frozen=True)
class PushScope:
    head: str
    base: str | None
    since: str | None
    branch: str


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=root, text=True, stderr=subprocess.PIPE
    ).strip()


def resolve_scope(root: Path, base: str, hook_input: str | None = None) -> PushScope:
    base_ref = base if base.startswith("refs/remotes/") else f"refs/remotes/{base}"
    if "/" not in base or base.startswith("-"):
        raise ValueError("target must be a remote branch such as origin/dev")
    branch = git(root, "symbolic-ref", "--quiet", "HEAD")
    head = git(root, "rev-parse", "--verify", "HEAD^{commit}")
    exists = subprocess.run(["git", "show-ref", "--verify", "--quiet", base_ref], cwd=root)
    if exists.returncode not in (0, 1):
        exists.check_returncode()
    base_sha = (
        git(root, "rev-parse", "--verify", "--end-of-options", f"{base_ref}^{{commit}}")
        if exists.returncode == 0
        else None
    )
    since = None
    if base_sha:
        common = subprocess.run(
            ["git", "merge-base", head, base_sha], cwd=root, text=True, capture_output=True
        )
        if common.returncode == 0:
            since = common.stdout.strip()
        elif common.returncode != 1:
            common.check_returncode()
    if not all(
        re.fullmatch(r"[0-9a-f]{40,64}", value)
        for value in (head, base_sha, since)
        if value is not None
    ):
        raise ValueError("cannot resolve an unambiguous commit range")
    if hook_input is not None:
        for line in hook_input.splitlines():
            fields = line.split()
            if len(fields) != 4:
                raise ValueError("malformed pre-push input")
            local_ref, local_sha, _remote_ref, _remote_sha = fields
            if re.fullmatch(r"0{40,64}", local_sha):
                continue  # Deletion publishes no local commit.
            if local_ref != branch or local_sha != head:
                raise ValueError(
                    "push only the checked-out branch; other refs need their own safety check"
                )
    return PushScope(head=head, base=base_sha, since=since, branch=branch)


def scanner_command(command: list[str], scope: PushScope) -> list[str]:
    """Reject unknown scanner invocations rather than silently losing scope."""
    if command[0] == "gitleaks":
        if command != [
            "gitleaks",
            "detect",
            "--source",
            ".",
            "--redact",
            "--no-banner",
            "--exit-code",
            "1",
        ]:
            raise RuntimeError("unsupported Gitleaks command from the safety package")
        revision = f"{scope.base}..{scope.head}" if scope.since else scope.head
        return [*command, f"--log-opts={revision}"]
    if command[0] == "trufflehog":
        git_shape = (
            command[:5] == ["trufflehog", "git", "file://.", "--no-update", "--since-commit"]
            and len(command) == 10
            and command[6] == "--exclude-paths"
        )
        filesystem_shape = (
            command[:4] == ["trufflehog", "filesystem", ".", "--no-update"]
            and len(command) == 8
            and command[4] == "--exclude-paths"
        )
        if not (git_shape or filesystem_shape) or command[-2:] != [
            "--results=verified,unknown",
            "--fail",
        ]:
            raise RuntimeError("unsupported TruffleHog command from the safety package")
        # The package falls back to filesystem scanning for a parentless HEAD.
        # Always scan Git history, retaining its exact exclusions and policy.
        filters = command[6:] if git_shape else command[4:]
        result = ["trufflehog", "git", "file://.", "--no-update"]
        if scope.since:
            result += ["--since-commit", scope.since]
        return [
            *result,
            *filters,
            "--fail-on-scan-errors",
            "--branch",
            scope.head,
            "--skip-additional-refs",
        ]
    return command


def run_push_gate(root: Path, base: str, hook_input: str | None = None) -> int:
    import ai_repo_safety
    from ai_repo_safety import gate

    if ai_repo_safety.__version__ != SUPPORTED_VERSION:
        raise RuntimeError(
            "unsupported ai-repo-safety version; review the scoped adapter before upgrading"
        )
    scope = resolve_scope(root, base, hook_input)
    audit_args = ["--range", scope.base] if scope.since else ["--full-tree"]
    subprocess.run(
        [sys.executable, str(root / "scripts/check_commit_data.py"), *audit_args],
        cwd=root,
        check=True,
    )
    revision = (
        f"{scope.base[:12]}..{scope.head[:12]}"
        if scope.since
        else f"full reachable HEAD {scope.head[:12]}"
    )
    print(f"[repo-safety] proposed branch {scope.branch}: {revision}", flush=True)
    original_run_cmd = gate.run_cmd
    scanners_seen: set[str] = set()

    def scoped_run_cmd(command: list[str], **kwargs):
        adjusted = scanner_command(command, scope)
        if command[0] in ("gitleaks", "trufflehog"):
            scanners_seen.add(command[0])
            print("[repo-safety] scoped scanner: " + subprocess.list2cmdline(adjusted), flush=True)
        result = original_run_cmd(adjusted, **kwargs)
        if command[0] in ("gitleaks", "trufflehog") and result[0] == 127:
            # Upstream treats a disappeared TruffleHog executable as a skipped
            # success. Both required scanners must actually complete here.
            raise RuntimeError(f"required scanner {command[0]} could not execute")
        return result

    # This process runs one gate. Restore even on failure for callers/tests that
    # import the adapter; the dependency remains unchanged on disk.
    gate.run_cmd = scoped_run_cmd
    try:
        code = gate.run_gate(root, when="push")
    finally:
        gate.run_cmd = original_run_cmd
    if code == 0 and scanners_seen != {"gitleaks", "trufflehog"}:
        raise RuntimeError("the safety package did not run both required scanners")
    return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-hook", action="store_true", help="validate Git's pre-push refs from stdin"
    )
    args = parser.parse_args()
    try:
        return run_push_gate(
            ROOT,
            os.environ.get("LOCALCORTEX_SAFETY_BASE", "origin/dev"),
            sys.stdin.read() if args.from_hook else None,
        )
    except (ImportError, OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"[repo-safety] push gate blocked: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
