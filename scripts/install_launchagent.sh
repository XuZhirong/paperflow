#!/usr/bin/env bash
set -euo pipefail

if [ "$(uname -s)" != "Darwin" ]; then
  echo "[PaperFlow] LaunchAgent is supported only on macOS. Use ./start.sh instead." >&2
  exit 1
fi

SOURCE_PATH="${BASH_SOURCE[0]}"
while [ -L "$SOURCE_PATH" ]; do
  LINK_DIR="$(cd -P "$(dirname "$SOURCE_PATH")" && pwd)"
  SOURCE_PATH="$(readlink "$SOURCE_PATH")"
  [[ "$SOURCE_PATH" != /* ]] && SOURCE_PATH="$LINK_DIR/$SOURCE_PATH"
done
SCRIPT_DIR="$(cd -P "$(dirname "$SOURCE_PATH")" && pwd)"
PROJECT_ROOT="$(cd -P "$SCRIPT_DIR/.." && pwd)"

resolve_user_home() {
  if [ -n "${HOME:-}" ] && [ -d "$HOME" ]; then
    printf '%s' "$HOME"
    return
  fi
  local user_name resolved=""
  user_name="$(id -un)"
  resolved="$(dscacheutil -q user -a name "$user_name" | sed -n 's/^dir: //p' || true)"
  if [ -n "$resolved" ] && [ -d "$resolved" ]; then
    printf '%s' "$resolved"
    return
  fi
  echo "[PaperFlow] Error: Unable to determine user HOME directory." >&2
  exit 1
}

resolve_abs_path() {
  local raw="$1"
  if [[ "$raw" == "~"* ]]; then
    raw="${USER_HOME}${raw#\~}"
  fi
  if [[ "$raw" != /* ]]; then
    raw="${PROJECT_ROOT}/${raw}"
  fi
  printf '%s' "${raw%/}"
}

USER_HOME="$(resolve_user_home)"

# Explicit PATH for build/setup steps during installation
export PATH="${PATH:+$PATH:}$USER_HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"

LABEL="com.paperreader.local"
LAUNCH_AGENTS_DIR="$USER_HOME/Library/LaunchAgents"
PLIST_PATH="$LAUNCH_AGENTS_DIR/${LABEL}.plist"
PORT="${PORT:-8765}"
HOST="127.0.0.1"
DRY_RUN=0
REBUILD=0

usage() {
  cat <<'EOF'
Usage: scripts/install_launchagent.sh [OPTIONS]

Options:
  --dry-run      Generate plist to a temporary file and run `plutil -lint` without mutating launchd
  --rebuild      Force rebuild of frontend/dist before loading the LaunchAgent
  --port PORT    Listen port for PaperFlow (default: 8765)
  -h, --help     Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --rebuild)
      REBUILD=1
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

VENV_PYTHON="$PROJECT_ROOT/.venv/bin/python"
BABELDOC_PYTHON="$PROJECT_ROOT/.babeldoc/bin/python"

CUSTOM_DATA_DIR=""
if [ -n "${PAPERFLOW_DATA_DIR:-}" ]; then
  CUSTOM_DATA_DIR="$(resolve_abs_path "$PAPERFLOW_DATA_DIR")"
  DATA_DIR="$CUSTOM_DATA_DIR"
else
  DATA_DIR="$PROJECT_ROOT/data"
fi

LOGS_DIR="$DATA_DIR/logs"
STDOUT_LOG="$LOGS_DIR/launchagent.out.log"
STDERR_LOG="$LOGS_DIR/launchagent.err.log"
SERVICE_PATH_ENV="$PATH"

xml_escape() {
  local s="$1"
  s="${s//&/&amp;}"
  s="${s//</&lt;}"
  s="${s//>/&gt;}"
  s="${s//\"/&quot;}"
  s="${s//\'/&apos;}"
  printf '%s' "$s"
}

write_plist() {
  local target_file="$1"
  local extra_env=""
  if [ -n "$CUSTOM_DATA_DIR" ]; then
    extra_env="$(printf '\n        <key>PAPERFLOW_DATA_DIR</key>\n        <string>%s</string>' "$(xml_escape "$CUSTOM_DATA_DIR")")"
  fi

  cat >"$target_file" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>$(xml_escape "$LABEL")</string>
    <key>ProgramArguments</key>
    <array>
        <string>$(xml_escape "$VENV_PYTHON")</string>
        <string>-m</string>
        <string>backend.server</string>
        <string>--host</string>
        <string>$(xml_escape "$HOST")</string>
        <string>--port</string>
        <string>$(xml_escape "$PORT")</string>
        <string>--timeout-graceful-shutdown</string>
        <string>10</string>
    </array>
    <key>WorkingDirectory</key>
    <string>$(xml_escape "$PROJECT_ROOT")</string>
    <key>EnvironmentVariables</key>
    <dict>
        <key>PATH</key>
        <string>$(xml_escape "$SERVICE_PATH_ENV")</string>
        <key>HOME</key>
        <string>$(xml_escape "$USER_HOME")</string>
        <key>LANG</key>
        <string>en_US.UTF-8</string>
        <key>PYTHONUNBUFFERED</key>
        <string>1</string>${extra_env}
    </dict>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>ThrottleInterval</key>
    <integer>10</integer>
    <key>StandardOutPath</key>
    <string>$(xml_escape "$STDOUT_LOG")</string>
    <key>StandardErrorPath</key>
    <string>$(xml_escape "$STDERR_LOG")</string>
</dict>
</plist>
EOF
}

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/${LABEL}.XXXXXX")"
TMP_PLIST="${TMP_DIR}/${LABEL}.plist"
INSTALL_TMP=""
trap 'rm -rf "$TMP_DIR"; if [ -n "$INSTALL_TMP" ]; then rm -f "$INSTALL_TMP"; fi' EXIT

write_plist "$TMP_PLIST"
plutil -lint "$TMP_PLIST"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[PaperFlow] Dry-run succeeded: plist syntax valid via plutil -lint."
  echo "[PaperFlow] Target plist path: $PLIST_PATH"
  echo "[PaperFlow] ProgramArguments: $VENV_PYTHON -m backend.server --host $HOST --port $PORT --timeout-graceful-shutdown 10"
  echo "[PaperFlow] Data Dir: $DATA_DIR"
  if [ -n "$CUSTOM_DATA_DIR" ]; then
    echo "[PaperFlow] EnvironmentVariables includes PAPERFLOW_DATA_DIR=$CUSTOM_DATA_DIR"
  fi
  if [ ! -x "$VENV_PYTHON" ] || ! "$VENV_PYTHON" -c "import sys; assert sys.version_info[:2] == (3, 12)" >/dev/null 2>&1; then
    echo "[PaperFlow] Note: $VENV_PYTHON (Python 3.12) not ready yet (non-dry-run install will run uv venv/sync)."
  fi
  if [ ! -x "$BABELDOC_PYTHON" ] || ! "$BABELDOC_PYTHON" -c "from importlib.metadata import version; import sys; assert sys.version_info[:2] == (3, 12) and version('babeldoc') == '0.8.2'" >/dev/null 2>&1; then
    echo "[PaperFlow] Note: .babeldoc (Python 3.12 + babeldoc==0.8.2) not ready yet (non-dry-run install will bootstrap it)."
  fi
  if [ ! -f "$PROJECT_ROOT/frontend/dist/index.html" ]; then
    echo "[PaperFlow] Note: frontend/dist/index.html not built yet (non-dry-run install will download or build it automatically)."
  fi
  exit 0
fi

# 1. Ensure main Python 3.12 virtual environment (.venv)
if [ ! -x "$VENV_PYTHON" ] || ! "$VENV_PYTHON" -c "import sys, fastapi, uvicorn, aiosqlite, httpx, bs4, lxml, numpy, pymupdf, pydantic, PIL, python_multipart; assert sys.version_info[:2] == (3, 12)" >/dev/null 2>&1; then
  if command -v uv >/dev/null 2>&1; then
    echo "[PaperFlow] Syncing Python 3.12 virtual environment (.venv) via uv..."
    uv venv --python 3.12 --clear "$PROJECT_ROOT/.venv"
    (cd "$PROJECT_ROOT" && uv sync --locked --python 3.12)
  else
    echo "[PaperFlow] Error: $VENV_PYTHON (Python 3.12) is missing/incomplete and 'uv' was not found on PATH." >&2
    exit 1
  fi
fi

# 2. Ensure isolated BabelDOC 0.8.2 virtual environment (.babeldoc) for PDF fallback
if [ ! -x "$BABELDOC_PYTHON" ] || ! "$BABELDOC_PYTHON" -c "from importlib.metadata import version; import sys; assert sys.version_info[:2] == (3, 12) and version('babeldoc') == '0.8.2'" >/dev/null 2>&1; then
  if command -v uv >/dev/null 2>&1; then
    echo "[PaperFlow] Preparing isolated BabelDOC 0.8.2 environment (.babeldoc)..."
    uv venv --python 3.12 --clear "$PROJECT_ROOT/.babeldoc"
    uv pip install --python "$BABELDOC_PYTHON" "babeldoc==0.8.2"
  else
    echo "[PaperFlow] Error: .babeldoc (Python 3.12 + babeldoc==0.8.2) is missing and 'uv' was not found on PATH." >&2
    exit 1
  fi
fi

# 3. Ensure frontend/dist is ready (prefer verified prebuilt UI; fall back to local Vite build)
build_frontend() {
  if ! command -v npm >/dev/null 2>&1; then
    echo "[PaperFlow] Error: frontend/dist is missing and 'npm' was not found on PATH." >&2
    exit 1
  fi
  echo "[PaperFlow] Building local frontend/dist from source..."
  if [ ! -d "$PROJECT_ROOT/frontend/node_modules" ]; then
    (cd "$PROJECT_ROOT/frontend" && npm ci)
  fi
  (cd "$PROJECT_ROOT/frontend" && VITE_APP_MODE=local npm run build)
}

if [ "$REBUILD" -eq 1 ]; then
  build_frontend
else
  bootstrap_status=0
  (cd "$PROJECT_ROOT" && "$VENV_PYTHON" scripts/bootstrap_ui.py) || bootstrap_status=$?
  if [ "$bootstrap_status" -eq 2 ] && [ -f "$PROJECT_ROOT/frontend/dist/index.html" ]; then
    echo "[PaperFlow] Using existing frontend/dist build."
  elif [ "$bootstrap_status" -ne 0 ]; then
    build_frontend
  fi
fi

# 4. Create data/logs & LaunchAgents directories
mkdir -p "$DATA_DIR/papers" "$LOGS_DIR" "$LAUNCH_AGENTS_DIR"
chmod 700 "$DATA_DIR" "$DATA_DIR/papers" "$LOGS_DIR"

rotate_log_if_large() {
  local log_file="$1"
  local max_bytes=$((10 * 1024 * 1024))
  local keep_bytes=$((1024 * 1024))
  if [ -f "$log_file" ] && [ ! -L "$log_file" ]; then
    local size
    size="$(stat -f%z "$log_file" 2>/dev/null || wc -c <"$log_file" 2>/dev/null || echo 0)"
    if [ "$size" -gt "$max_bytes" ]; then
      local tmp_log
      tmp_log="$(mktemp "${LOGS_DIR}/.rotate.XXXXXX")"
      tail -c "$keep_bytes" "$log_file" >"$tmp_log" || true
      chmod 600 "$tmp_log"
      mv -f "$tmp_log" "$log_file"
      echo "[PaperFlow] Truncated oversized log (${size} bytes -> <=${keep_bytes} bytes): ${log_file}"
    fi
  fi
}

# 5. Install validated plist atomically
INSTALL_TMP="$(mktemp "${LAUNCH_AGENTS_DIR}/.${LABEL}.XXXXXX")"
cp "$TMP_PLIST" "$INSTALL_TMP"
chmod 644 "$INSTALL_TMP"
mv -f "$INSTALL_TMP" "$PLIST_PATH"
INSTALL_TMP=""

UID_NUM="$(id -u)"
DOMAIN="gui/${UID_NUM}"

# Unload existing instance if present (ignore errors if not loaded) and wait until launchd clears it
launchctl bootout "${DOMAIN}/${LABEL}" >/dev/null 2>&1 || launchctl bootout "$DOMAIN" "$PLIST_PATH" >/dev/null 2>&1 || true
for _ in $(seq 1 30); do
  if ! launchctl print "${DOMAIN}/${LABEL}" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

# Truncate oversized LaunchAgent logs (> 10 MB) once the old process has exited
rotate_log_if_large "$STDOUT_LOG"
rotate_log_if_large "$STDERR_LOG"

# Bootstrap LaunchAgent into user GUI session
launchctl bootstrap "$DOMAIN" "$PLIST_PATH"
launchctl enable "${DOMAIN}/${LABEL}" >/dev/null 2>&1 || true

# Verify /api/health responds
HEALTH_URL="http://${HOST}:${PORT}/api/health"
echo "[PaperFlow] Waiting for health check at ${HEALTH_URL}..."
HEALTH_BODY=""
for _ in $(seq 1 40); do
  if HEALTH_BODY="$(curl -fsS --max-time 2 "$HEALTH_URL" 2>/dev/null)"; then
    echo "[PaperFlow] LaunchAgent installed and healthy: ${HEALTH_BODY}"
    echo "[PaperFlow] Plist: ${PLIST_PATH}"
    echo "[PaperFlow] Logs:  ${STDOUT_LOG} / ${STDERR_LOG}"
    exit 0
  fi
  sleep 0.5
done

echo "[PaperFlow] Error: LaunchAgent loaded but ${HEALTH_URL} did not respond in time." >&2
echo "[PaperFlow] Inspect logs with: scripts/status.sh" >&2
if [ -f "$STDERR_LOG" ]; then
  echo "--- Last 20 lines of ${STDERR_LOG} ---" >&2
  tail -n 20 "$STDERR_LOG" >&2 || true
fi
exit 1
