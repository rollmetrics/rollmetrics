#!/usr/bin/env bash
# Refresh and verify RollMetrics YouTube cookies from a dedicated idle Chrome profile.
#
# Usage:
#   scripts/refresh_yt_cookies.sh --list-profiles
#   scripts/refresh_yt_cookies.sh --login [--profile "chrome:YtExport"]
#   scripts/refresh_yt_cookies.sh [--profile "chrome:YtExport"] [--out data/runtime/youtube_cookies_master.txt]
#   scripts/refresh_yt_cookies.sh --install-launchd [--profile "chrome:YtExport"]
#   scripts/refresh_yt_cookies.sh --uninstall-launchd

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
YTDLP_BIN="${YTDLP_BIN:-/opt/homebrew/bin/yt-dlp}"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
CHROME_LOCAL_STATE="${CHROME_LOCAL_STATE:-$HOME/Library/Application Support/Google/Chrome/Local State}"
PROFILE="chrome:YtExport"
OUT_PATH="$REPO_ROOT/data/runtime/youtube_cookies_master.txt"
PROBE_VIDEO="LJaD3OXjecM"
ACTION="refresh"
PLIST_LABEL="ca.rollmetrics.refresh-yt-cookies"
PLIST_PATH="$HOME/Library/LaunchAgents/$PLIST_LABEL.plist"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      PROFILE="$2"
      shift 2
      ;;
    --out)
      OUT_PATH="$2"
      shift 2
      ;;
    --probe-video)
      PROBE_VIDEO="$2"
      shift 2
      ;;
    --list-profiles)
      ACTION="list_profiles"
      shift
      ;;
    --login)
      ACTION="login"
      shift
      ;;
    --install-launchd)
      ACTION="install_launchd"
      shift
      ;;
    --uninstall-launchd)
      ACTION="uninstall_launchd"
      shift
      ;;
    -h|--help)
      sed -n '2,9p' "$0"
      exit 0
      ;;
    *)
      echo "[refresh_yt_cookies] unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

if [[ "$ACTION" == "list_profiles" ]]; then
  "$PYTHON_BIN" - "$CHROME_LOCAL_STATE" <<'PY'
import json
import sys
from pathlib import Path

ls = Path(sys.argv[1])
if not ls.exists():
    raise SystemExit(f"[refresh_yt_cookies] Chrome Local State not found at {ls}")
info = json.loads(ls.read_text(encoding="utf-8")).get("profile", {}).get("info_cache", {})
for folder, meta in sorted(info.items()):
    name = meta.get("name", "")
    user = meta.get("user_name", "") or "(not signed in)"
    print(f"  --profile \"chrome:{folder}\"   | name={name!r} | account={user}")
PY
  exit 0
fi

if [[ "$ACTION" == "uninstall_launchd" ]]; then
  launchctl unload "$PLIST_PATH" 2>/dev/null || true
  rm -f "$PLIST_PATH"
  echo "[refresh_yt_cookies] uninstalled $PLIST_PATH"
  exit 0
fi

if [[ "$ACTION" == "install_launchd" ]]; then
  mkdir -p "$HOME/Library/LaunchAgents" "$REPO_ROOT/data/runtime/logs"
  cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>$PLIST_LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>$REPO_ROOT/scripts/refresh_yt_cookies.sh</string>
    <string>--profile</string>
    <string>$PROFILE</string>
    <string>--out</string>
    <string>$OUT_PATH</string>
  </array>
  <key>StartCalendarInterval</key>
  <dict>
    <key>Weekday</key>
    <integer>1</integer>
    <key>Hour</key>
    <integer>6</integer>
    <key>Minute</key>
    <integer>30</integer>
  </dict>
  <key>StandardOutPath</key>
  <string>$REPO_ROOT/data/runtime/logs/refresh_yt_cookies.out.log</string>
  <key>StandardErrorPath</key>
  <string>$REPO_ROOT/data/runtime/logs/refresh_yt_cookies.err.log</string>
</dict>
</plist>
EOF
  launchctl unload "$PLIST_PATH" 2>/dev/null || true
  launchctl load "$PLIST_PATH"
  echo "[refresh_yt_cookies] installed weekly launchd agent (Mondays 06:30) at $PLIST_PATH"
  exit 0
fi

if [[ "$ACTION" == "login" ]]; then
  PROFILE_DIR="${PROFILE#chrome:}"
  if [[ "$PROFILE_DIR" == "$PROFILE" || -z "$PROFILE_DIR" ]]; then
    PROFILE_DIR="Default"
  fi
  echo "[refresh_yt_cookies] opening Chrome directly into profile '$PROFILE_DIR'..."
  open -na "Google Chrome" --args "--profile-directory=$PROFILE_DIR" "https://www.youtube.com"
  echo "[refresh_yt_cookies] 1. Confirm your YouTube avatar shows in the top right of that window."
  echo "[refresh_yt_cookies] 2. Close that '$PROFILE_DIR' Chrome window (do not sign out)."
  read -r -p "[refresh_yt_cookies] Press Enter here once that window is closed to export and verify cookies... "
fi

if [[ ! -x "$YTDLP_BIN" ]]; then
  echo "[refresh_yt_cookies] yt-dlp binary not found at $YTDLP_BIN" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT_PATH")"
TMP_DIR="$(mktemp -d /tmp/rm_cookie_refresh.XXXXXX)"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

TMP_EXPORT="$TMP_DIR/export.txt"
TMP_PROBE="$TMP_DIR/probe.txt"

echo "[refresh_yt_cookies] exporting from $PROFILE..."
"$YTDLP_BIN" \
  --cookies-from-browser "$PROFILE" \
  --cookies "$TMP_EXPORT" \
  --skip-download \
  --print "%(id)s %(height)s %(title)s" \
  "https://www.youtube.com/watch?v=$PROBE_VIDEO"

"$PYTHON_BIN" - "$TMP_EXPORT" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
lines = [l for l in path.read_text(encoding="utf-8", errors="ignore").splitlines() if l and not l.startswith("#")]
yt_names = {parts[5] for l in lines if "youtube.com" in l for parts in [l.split("\t")] if len(parts) >= 6}
missing = [k for k in ("LOGIN_INFO", "SAPISID") if k not in yt_names]
if missing:
    raise SystemExit(
        f"[refresh_yt_cookies] ERROR: exported jar is signed out of YouTube (missing {missing}). "
        "Run with --login to open that exact Chrome profile, sign in, close the window, and re-run."
    )
print(f"[refresh_yt_cookies] verified login cookies present ({len(lines)} total cookies)")
PY

cp "$TMP_EXPORT" "$TMP_PROBE"
chmod 600 "$TMP_PROBE"
"$YTDLP_BIN" \
  --cookies "$TMP_PROBE" \
  --skip-download \
  --print "[refresh_yt_cookies] probe OK: %(id)s %(height)sp %(title)s" \
  -f "bestvideo[height<=1080][height>=720]/best[height<=1080]" \
  "https://www.youtube.com/watch?v=$PROBE_VIDEO"

# Atomic install with chmod 400 so workers never mutate the master cookie jar.
chmod 600 "$OUT_PATH" 2>/dev/null || true
cp "$TMP_EXPORT" "$OUT_PATH.tmp"
chmod 400 "$OUT_PATH.tmp"
mv -f "$OUT_PATH.tmp" "$OUT_PATH"
echo "[refresh_yt_cookies] installed read-only master cookie jar at $OUT_PATH (chmod 400)"
