#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$ROOT_DIR/app"
PYTHON="$APP_DIR/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  echo "Missing Python venv at: $PYTHON" >&2
  echo "Create it with: python3 -m venv app/.venv && app/.venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

cd "$APP_DIR"

if [[ $# -eq 0 ]]; then
  set -- --medium
fi

exec "$PYTHON" live.py "$@"
