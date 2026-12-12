#!/usr/bin/env python3
"""Validate the Memory Bank map; optionally report routes affected since a Git revision."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

MAP_PATH = "docs/memory/feature-map.json"
PATH_FIELDS = ("entrypoints", "dependencies", "docs", "tests")
RUNTIME_ROOTS = (
    "data",
    "models",
    "rag_sources",
    "app/data",
    "app/db",
    "logs",
    "tmp_logs",
    ".temporary",
    "venv",
    ".venv",
    "node_modules",
    ".git",
)


class MemoryMapError(ValueError):
    """An invalid map or unavailable Git comparison."""


def runtime_path(value: str) -> bool:
    path = value.casefold()
    return any(path == prefix or path.startswith(prefix + "/") for prefix in RUNTIME_ROOTS) or any(
        part in ("node_modules", ".git") for part in path.split("/")
    )


def safe_path(value: object) -> bool:
    """Accept only unambiguous, portable paths relative to the repository."""
    return (
        isinstance(value, str)
        and bool(value)
        and not PurePosixPath(value).is_absolute()
        and not any(part in ("", ".", "..") for part in value.split("/"))
        and not any(ord(char) < 32 or ord(char) == 127 for char in value)
        and "\\" not in value
        and ":" not in value
        and not runtime_path(value)
    )


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise MemoryMapError("Duplicate JSON object key")
        result[key] = value
    return result


def validate_map(data: object, root: Path, *, check_files: bool = True) -> dict[str, dict]:
    """Validate structure and paths without opening any referenced file."""
    if not isinstance(data, dict) or not isinstance(data.get("routes"), list):
        raise MemoryMapError("The map must be an object containing a routes array")
    routes = {}
    root = root.resolve()
    for index, route in enumerate(data["routes"]):
        label = f"routes[{index}]"
        if not isinstance(route, dict):
            raise MemoryMapError(f"{label} must be an object")
        route_id = route.get("id")
        if not isinstance(route_id, str) or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9._-]*", route_id
        ):
            raise MemoryMapError(
                f"{label}.id must be a nonempty identifier (letters, digits, . _ -)"
            )
        if route_id in routes:
            raise MemoryMapError(f"Duplicate route id: {route_id}")
        if not isinstance(route.get("task"), str) or not route["task"].strip():
            raise MemoryMapError(f"{label}.task must be a nonempty string")
        for field in PATH_FIELDS:
            paths = route.get(field)
            if not isinstance(paths, list):
                raise MemoryMapError(f"{label}.{field} must be an array of file paths")
            seen = set()
            for path_index, value in enumerate(paths):
                location = f"{label}.{field}[{path_index}]"
                if not safe_path(value):
                    raise MemoryMapError(f"{location} must be a safe repository-relative file path")
                if value in seen:
                    raise MemoryMapError(f"{location} repeats a path")
                seen.add(value)
                if check_files:
                    try:
                        target = (root / value).resolve()
                        if not target.is_relative_to(root):
                            raise MemoryMapError(f"{location} resolves outside the repository")
                        if runtime_path(target.relative_to(root).as_posix()):
                            raise MemoryMapError(f"{location} resolves into a runtime directory")
                        if not target.is_file():
                            raise MemoryMapError(
                                f"{location} does not name an existing file: {value}"
                            )
                    except (OSError, RuntimeError) as exc:
                        raise MemoryMapError(f"{location} cannot be resolved safely") from exc
        routes[route_id] = route
    return routes


def _parse_map(raw: str) -> object:
    try:
        return json.loads(raw, object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError) as exc:
        raise MemoryMapError("The feature map must contain valid JSON with unique keys") from exc


def load_map(root: Path) -> dict[str, dict]:
    path = root / MAP_PATH
    try:
        target = path.resolve()
        if not target.is_relative_to(root.resolve()):
            raise MemoryMapError("The feature map resolves outside the repository")
        if runtime_path(target.relative_to(root.resolve()).as_posix()):
            raise MemoryMapError("The feature map resolves into a runtime directory")
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError, RuntimeError) as exc:
        raise MemoryMapError(f"Cannot read {MAP_PATH}") from exc
    return validate_map(_parse_map(raw), root)


def _git(root: Path, *args: str) -> bytes:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, check=False)
    if result.returncode:
        raise MemoryMapError("Git comparison failed; check the base revision and repository")
    return result.stdout


def changed_paths(root: Path, base: str) -> tuple[str, set[str]]:
    """Include committed, staged, unstaged, and nonignored untracked paths.

    Disabling rename detection includes both old and new names, including deletions.
    NUL separators preserve spaces and unusual filenames without shell interpolation.
    """
    revision = _git(root, "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}")
    commit = revision.decode("ascii").strip()
    commands = (
        ("diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", commit, "HEAD", "--"),
        ("diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", "--cached", "--"),
        ("diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", "--"),
        ("ls-files", "--others", "--exclude-standard", "-z", "--"),
    )
    paths = set()
    for command in commands:
        paths.update(
            path.decode("utf-8", errors="surrogateescape")
            for path in _git(root, *command).split(b"\0")
            if path
        )
    return commit, paths


def base_routes(root: Path, commit: str) -> dict[str, dict]:
    entries = _git(root, "ls-tree", "-z", commit, "--", MAP_PATH)
    if not entries:
        return {}
    # Never follow/read a historical symlink or a directory as JSON.
    if not entries.startswith((b"100644 blob ", b"100755 blob ")):
        raise MemoryMapError("The base feature map must be a regular file")
    try:
        raw = _git(root, "show", f"{commit}:{MAP_PATH}").decode("utf-8")
    except UnicodeError as exc:
        raise MemoryMapError("The base feature map must be UTF-8 JSON") from exc
    return validate_map(_parse_map(raw), root, check_files=False)


def route_paths(route: dict) -> set[str]:
    return {path for field in PATH_FIELDS for path in route[field]}


def report_changes(current: dict[str, dict], previous: dict[str, dict], paths: set[str]) -> None:
    print(f"Change review: {len(paths)} changed file(s); advisory only.")
    mapped = {MAP_PATH}
    affected = 0
    for route_id in sorted(current.keys() | previous.keys()):
        old, new = previous.get(route_id), current.get(route_id)
        references = (route_paths(old) if old else set()) | (route_paths(new) if new else set())
        mapped.update(references)
        changes = sorted(references & paths)
        if old != new or changes:
            affected += 1
            state = "added" if old is None else "removed" if new is None else "review"
            print(f"  {route_id} [{state}]")
            for path in changes:
                print(f"    {ascii(path)}")
    if not affected:
        print("  No mapped routes affected.")
    unmapped = paths - mapped
    if unmapped:
        print("  Unmapped changed files (consider whether a route needs updating):")
        for path in sorted(unmapped):
            print(f"    {ascii(path)}")


def main(argv: list[str] | None = None, *, root: Path | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", metavar="REV", help="report changes since REV, including local work"
    )
    args = parser.parse_args(argv)
    root = root or Path(__file__).resolve().parents[1]
    try:
        routes = load_map(root)
        print(f"Memory map valid ({len(routes)} routes).")
        if args.base is not None:
            commit, paths = changed_paths(root, args.base)
            report_changes(routes, base_routes(root, commit), paths)
    except MemoryMapError as exc:
        print(f"Memory map check failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
