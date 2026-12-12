#!/usr/bin/env sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$SCRIPT_DIR"

if [ -x "$SCRIPT_DIR/venv/bin/python" ] && "$SCRIPT_DIR/venv/bin/python" -c 'import sys; raise SystemExit(sys.version_info < (3, 12))' >/dev/null 2>&1; then
  exec "$SCRIPT_DIR/venv/bin/python" run_localcortex.py "$@"
fi

for candidate in python3.12 python3.13 python3.14 python3 python; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; raise SystemExit(sys.version_info < (3, 12))' >/dev/null 2>&1; then
    exec "$candidate" run_localcortex.py "$@"
  fi
done

echo "Python 3.12+ is not installed or not available in PATH." >&2
exit 1
