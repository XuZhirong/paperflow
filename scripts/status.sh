#!/usr/bin/env bash
set -euo pipefail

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

LABEL="com.paperreader.local"
USER_HOME="$(resolve_user_home)"
export PATH="${PATH:+$PATH:}$USER_HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
PLIST_PATH="$USER_HOME/Library/LaunchAgents/${LABEL}.plist"
PORT="${PORT:-}"
HOST="127.0.0.1"
LOG_LINES=20
STRICT=0

usage() {
  cat <<'EOF'
Usage: scripts/status.sh [OPTIONS]

Options:
  --lines N      Number of recent log lines to display (default: 20)
  --port PORT    Port to probe (default: $PORT, then installed plist, then 8765)
  --strict       Exit non-zero if LaunchAgent is not loaded or /api/health is unreachable
  -h, --help     Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --lines)
      [ $# -ge 2 ] || { echo "[PaperFlow] Error: --lines requires a value" >&2; exit 2; }
      LOG_LINES="$2"
      shift 2
      ;;
    --lines=*)
      LOG_LINES="${1#*=}"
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
    --strict)
      STRICT=1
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

if [ -z "$PORT" ] && [ -f "$PLIST_PATH" ]; then
  for ((i = 0; ; i++)); do
    ARG="$(plutil -extract "ProgramArguments.$i" raw -o - "$PLIST_PATH" 2>/dev/null)" || break
    case "$ARG" in
      --port)
        PORT="$(plutil -extract "ProgramArguments.$((i + 1))" raw -o - "$PLIST_PATH" 2>/dev/null || true)"
        break
        ;;
      --port=*)
        PORT="${ARG#*=}"
        break
        ;;
    esac
  done
fi
PORT="${PORT:-8765}"
if ! [[ "$PORT" =~ ^[0-9]+$ ]] || [ "$PORT" -lt 1 ] || [ "$PORT" -gt 65535 ]; then
  echo "[PaperFlow] Error: Invalid port '$PORT'" >&2
  exit 2
fi

UID_NUM="$(id -u)"
DOMAIN="gui/${UID_NUM}"
HEALTH_URL="http://${HOST}:${PORT}/api/health"

DATA_DIR="${PAPERFLOW_DATA_DIR:-$PROJECT_ROOT/data}"
STDOUT_LOG="$DATA_DIR/logs/launchagent.out.log"
STDERR_LOG="$DATA_DIR/logs/launchagent.err.log"

if [ -z "${PAPERFLOW_DATA_DIR:-}" ] && [ -f "$PLIST_PATH" ]; then
  PLIST_OUT="$(plutil -extract StandardOutPath raw -o - "$PLIST_PATH" 2>/dev/null || true)"
  PLIST_ERR="$(plutil -extract StandardErrorPath raw -o - "$PLIST_PATH" 2>/dev/null || true)"
  [ -n "$PLIST_OUT" ] && STDOUT_LOG="$PLIST_OUT"
  [ -n "$PLIST_ERR" ] && STDERR_LOG="$PLIST_ERR"
fi

AGENT_LOADED=0
HEALTH_OK=0

echo "=== PaperFlow Service Status ==="
echo "Project Root : ${PROJECT_ROOT}"
echo "Plist Path   : ${PLIST_PATH} ($([ -f "$PLIST_PATH" ] && echo "present" || echo "absent"))"

if LAUNCH_INFO="$(launchctl print "${DOMAIN}/${LABEL}" 2>/dev/null)"; then
  AGENT_LOADED=1
  STATE_LINE="$(printf '%s\n' "$LAUNCH_INFO" | awk '/state =/{print $3; exit}')"
  PID_LINE="$(printf '%s\n' "$LAUNCH_INFO" | awk '/pid =/{print $3; exit}')"
  echo "LaunchAgent  : LOADED (state=${STATE_LINE:-unknown}, pid=${PID_LINE:-none})"
else
  echo "LaunchAgent  : NOT LOADED"
fi

if HEALTH_BODY="$(curl -fsS --max-time 3 "$HEALTH_URL" 2>/dev/null)"; then
  HEALTH_OK=1
  echo "Health Check : REACHABLE (${HEALTH_URL})"
  echo "Health JSON  : ${HEALTH_BODY}"
else
  echo "Health Check : UNREACHABLE (${HEALTH_URL})"
fi

echo ""
echo "=== Recent Stdout Log (${STDOUT_LOG}) ==="
if [ -f "$STDOUT_LOG" ]; then
  tail -n "$LOG_LINES" "$STDOUT_LOG" || true
else
  echo "(no stdout log yet)"
fi

echo ""
echo "=== Recent Stderr Log (${STDERR_LOG}) ==="
if [ -f "$STDERR_LOG" ]; then
  tail -n "$LOG_LINES" "$STDERR_LOG" || true
else
  echo "(no stderr log yet)"
fi

if [ "$STRICT" -eq 1 ] && { [ "$AGENT_LOADED" -ne 1 ] || [ "$HEALTH_OK" -ne 1 ]; }; then
  exit 1
fi
