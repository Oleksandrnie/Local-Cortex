"""Preview or remove known disposable build/check artifacts in .temporary/."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_NAMES = ("build", "packaging", "dist", "ruff", "pycache")


def clean_artifacts(root: Path = ROOT) -> list[str]:
    """Remove only allowlisted disposable artifacts and return removed paths."""
    base = root / ".temporary"
    if base.is_symlink():
        raise ValueError("Refusing a symlinked .temporary directory.")
    candidates = [base / name for name in ARTIFACT_NAMES]
    if any(path.is_symlink() for path in candidates):
        raise ValueError("Refusing symlinked artifact directories.")

    removed: list[str] = []
    for path in candidates:
        if not path.exists():
            continue
        removed.append(path.relative_to(root).as_posix())
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    return removed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Delete the listed artifacts.")
    args = parser.parse_args()
    base = ROOT / ".temporary"
    candidates = [base / name for name in ARTIFACT_NAMES]
    # Validate all candidates before deleting anything. Never follow links outside the repo.
    try:
        if args.apply:
            removed = clean_artifacts(ROOT)
            for name in removed:
                print(f"Removing {name}")
            return 0
        if base.is_symlink() or any(path.is_symlink() for path in candidates):
            parser.error("Refusing symlinked artifact directories.")
    except ValueError as exc:
        parser.error(str(exc))
    for path in candidates:
        if not path.exists():
            continue
        print(f"{'Removing' if args.apply else 'Would remove'} {path.relative_to(ROOT)}")
    if not args.apply:
        print("Preview only. Use --apply after stopping builds and checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
