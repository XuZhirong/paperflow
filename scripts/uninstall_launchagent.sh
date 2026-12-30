#!/usr/bin/env bash
set -euo pipefail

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
UID_NUM="$(id -u)"
DOMAIN="gui/${UID_NUM}"

echo "[PaperFlow] Unloading LaunchAgent (${LABEL})..."
if launchctl bootout "${DOMAIN}/${LABEL}" >/dev/null 2>&1; then
  echo "[PaperFlow] Unloaded active service ${DOMAIN}/${LABEL}."
elif [ -f "$PLIST_PATH" ] && launchctl bootout "$DOMAIN" "$PLIST_PATH" >/dev/null 2>&1; then
  echo "[PaperFlow] Unloaded service via ${PLIST_PATH}."
else
  echo "[PaperFlow] Service was not currently loaded."
fi

if [ -f "$PLIST_PATH" ]; then
  rm -f "$PLIST_PATH"
  echo "[PaperFlow] Removed plist: ${PLIST_PATH}"
else
  echo "[PaperFlow] Plist not present: ${PLIST_PATH}"
fi

echo "[PaperFlow] Uninstall complete. Local library data in data/ was preserved."
