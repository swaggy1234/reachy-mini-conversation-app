#!/usr/bin/env bash
# Launch ASD experiment WITHOUT restarting production and WITHOUT new robot media.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${REACHY_MINI_HOST:-192.168.1.141}"
PORT="${ASD_PORT:-8767}"
EXTRA=()
if [[ "${1:-}" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  HOST="$1"
  shift
fi
EXTRA=("$@")

# Prefer experiment venv (for optional torch); else conversation_app venv (numpy/cv2).
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
elif [[ -x "$ROOT/../../reachy_mini_conversation_app/.venv/bin/python" ]]; then
  PY="$ROOT/../../reachy_mini_conversation_app/.venv/bin/python"
else
  PY="python3"
fi

echo "Using $PY"
echo "Keep production Face Insight open: http://127.0.0.1:8765/"
echo "ASD dashboard will be: http://127.0.0.1:${PORT}/"
cd "$ROOT"
exec "$PY" app.py --host "$HOST" --port "$PORT" "${EXTRA[@]}"
