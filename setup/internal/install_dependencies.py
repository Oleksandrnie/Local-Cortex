#!/usr/bin/env python3
"""Install one manifest group into an already prepared isolated environment."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def dependencies(group: str, manifest: Path = ROOT / "pyproject.toml") -> list[str]:
    with manifest.open("rb") as stream:
        project = tomllib.load(stream)["project"]
    return project["dependencies"] if group == "app" else project["optional-dependencies"][group]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("app", "quality", "repo-safety"))
    args = parser.parse_args()
    if sys.version_info < (3, 12) or sys.prefix == sys.base_prefix:
        parser.error("Use a prepared Python 3.12+ virtual environment.")
    subprocess.run([sys.executable, "-m", "pip", "install", *dependencies(args.group)], check=True)
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
