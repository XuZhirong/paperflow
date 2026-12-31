#!/usr/bin/env bash
set -euo pipefail

# Resolve project paths even when invoked through a symlink.
SOURCE_PATH="${BASH_SOURCE[0]}"
while [ -L "$SOURCE_PATH" ]; do
  LINK_DIR="$(cd -P "$(dirname "$SOURCE_PATH")" && pwd)"
  SOURCE_PATH="$(readlink "$SOURCE_PATH")"
  [[ "$SOURCE_PATH" != /* ]] && SOURCE_PATH="$LINK_DIR/$SOURCE_PATH"
done
PROJECT_ROOT="$(cd -P "$(dirname "$SOURCE_PATH")" && pwd)"

export PATH="${PATH:+$PATH:}$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
export LANG="${LANG:-en_US.UTF-8}"
export PYTHONUNBUFFERED=1

PORT="${PORT:-8765}"
HOST="127.0.0.1"
REBUILD=0
FORCE_SYNC=0
CHECK_ONLY=0
OPEN_BROWSER=0

usage() {
  cat <<'EOF'
Usage: ./start.sh [OPTIONS]

Options:
  --rebuild      Force rebuild of frontend/dist before starting
  --sync         Force uv sync --locked --python 3.12
  --port PORT    Override listen port (default: $PORT or 8765)
  --check-only   Prepare runtimes and frontend without starting the server
  --open         Open the browser when the server is ready
  -h, --help     Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --rebuild)
      REBUILD=1
      shift
      ;;
    --sync)
      FORCE_SYNC=1
      shift
      ;;
    --port)
      [ $# -ge 2 ] || { echo "[PaperFlow] Error: --port requires a value" >&2; exit 2; }
      PORT="$2"
      shift 2
      ;;
    --port=*)
      PORT="${1#*=}"
      shift
      ;;
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    --open)
      OPEN_BROWSER=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[PaperFlow] Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! [[ "$PORT" =~ ^[0-9]+$ ]] || [ "$PORT" -lt 1 ] || [ "$PORT" -gt 65535 ]; then
  echo "[PaperFlow] Error: Invalid PORT '$PORT'" >&2
  exit 2
fi

cd "$PROJECT_ROOT"

step() {
  if [[ -t 1 && ! ${NO_COLOR+x} && ${TERM:-dumb} != dumb ]]; then
    printf '\033[1;36m%s\033[0m\n' "$1"
  else
    printf '%s\n' "$1"
  fi
}

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    printf '[PaperFlow] %s\n' "$2" >&2
    exit 1
  fi
}

step "[1/4] Python 3.12 环境"
if [ "$FORCE_SYNC" -eq 1 ] || [ ! -x ".venv/bin/python" ] || ! .venv/bin/python -c \
  "import sys, fastapi, uvicorn, aiosqlite, httpx, bs4, lxml, numpy, pymupdf, pydantic, PIL, python_multipart; assert sys.version_info[:2] == (3, 12)" >/dev/null 2>&1; then
  require_cmd uv "Install uv (https://docs.astral.sh/uv/getting-started/installation/) and rerun ./start.sh."
  uv venv --python 3.12 --clear "$PROJECT_ROOT/.venv"
  uv sync --locked --python 3.12
else
  printf '  Ready (.venv).\n'
fi

step "[2/4] BabelDOC 0.8.2 引擎"
if [ ! -x ".babeldoc/bin/python" ] || ! .babeldoc/bin/python -c \
  "from importlib.metadata import version; import sys; assert sys.version_info[:2] == (3, 12) and version('babeldoc') == '0.8.2'" >/dev/null 2>&1; then
  require_cmd uv "Install uv (https://docs.astral.sh/uv/getting-started/installation/) and rerun ./start.sh."
  uv venv --python 3.12 --clear "$PROJECT_ROOT/.babeldoc"
  uv pip install --python "$PROJECT_ROOT/.babeldoc/bin/python" "babeldoc==0.8.2"
else
  printf '  Ready (.babeldoc).\n'
fi

build_frontend() {
  require_cmd npm "Building the frontend from source requires Node.js (24 recommended) and npm."
  printf '  Building the local frontend from source.\n'
  (
    cd frontend
    npm ci
    VITE_APP_MODE=local npm run build
  )
}

step "[3/4] 前端界面资源"
if [ "$REBUILD" -eq 1 ]; then
  build_frontend
else
  bootstrap_status=0
  .venv/bin/python scripts/bootstrap_ui.py || bootstrap_status=$?
  if [ "$bootstrap_status" -eq 2 ] && [ -f frontend/dist/index.html ]; then
    printf '  Using the existing frontend build.\n'
  elif [ "$bootstrap_status" -ne 0 ]; then
    build_frontend
  fi
fi

step "[4/4] 启动本地工作台"
DATA_DIR="${PAPERFLOW_DATA_DIR:-$PROJECT_ROOT/data}"
mkdir -p "$DATA_DIR/logs" "$DATA_DIR/papers"
chmod 700 "$DATA_DIR" "$DATA_DIR/logs" "$DATA_DIR/papers"

if [ "$CHECK_ONLY" -eq 1 ]; then
  printf '  Environment check passed.\n'
  exit 0
fi

if ! .venv/bin/python - "$HOST" "$PORT" <<'PY'
import socket
import sys

host, port = sys.argv[1], int(sys.argv[2])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
    probe.settimeout(0.3)
    if probe.connect_ex((host, port)) == 0:
        sys.exit(1)
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as binder:
    binder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        binder.bind((host, port))
    except OSError:
        sys.exit(1)
PY
then
  NEXT_PORT=$((PORT < 65535 ? PORT + 1 : 8766))
  printf '[PaperFlow] 端口 %s 已被占用 / Port %s is already in use.\n' "$PORT" "$PORT" >&2
  printf '[PaperFlow] 请关闭占用该端口的进程，或换端口启动 / Stop the existing process or run: ./start.sh --port %s\n' "$NEXT_PORT" >&2
  exit 1
fi

URL="http://${HOST}:${PORT}"
if [ "$OPEN_BROWSER" -eq 1 ]; then
  opener="xdg-open"
  if [ "$(uname -s)" = "Darwin" ]; then
    opener="open"
  fi
  if command -v "$opener" >/dev/null 2>&1; then
    .venv/bin/python - "$$" "$HOST" "$PORT" "$opener" <<'PY' &
import http.client
import json
import os
import subprocess
import sys
import time

pid, host, port, opener = sys.argv[1:]
deadline = time.monotonic() + 30
while time.monotonic() < deadline:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        break
    connection = http.client.HTTPConnection(host, int(port), timeout=1)
    try:
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        if response.status == 200:
            health = json.loads(response.read(4096))
            if isinstance(health, dict) and health.get("status") == "ok" and health.get("db_ready") is True:
                subprocess.run(
                    [opener, f"http://{host}:{port}"], check=False,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                break
    except (OSError, http.client.HTTPException, ValueError):
        pass
    finally:
        connection.close()
    time.sleep(0.25)
PY
  fi
fi
printf '  %s\n' "$URL"
exec .venv/bin/python -m backend.server --host "$HOST" --port "$PORT" --timeout-graceful-shutdown 10
