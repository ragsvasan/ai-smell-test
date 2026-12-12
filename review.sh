#!/usr/bin/env bash
# Launch the live local Prose Review Workbench (One-at-a-Time Focus Mode + Direct File Apply)
# Usage:
#   ./review.sh /path/to/manuscript.md [fiction|nonfiction|hybrid] [port]
#   ./review.sh /path/to/novel/drafts/ fiction 3132
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$SCRIPT_DIR/.review.pid"

if [ $# -lt 1 ]; then
  echo "Usage: $0 <manuscript-file-or-folder> [fiction|nonfiction|hybrid] [port]" >&2
  exit 1
fi

TARGET="$1"
PROFILE="${2:-fiction}"
PORT="${3:-3132}"

# Stop any previously running workbench server cleanly
if [ -f "$PID_FILE" ]; then
  OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
    kill "$OLD_PID" 2>/dev/null || true
    sleep 0.3
  fi
  rm -f "$PID_FILE"
fi

echo "Scanning $TARGET (profile=$PROFILE)..."
python3 "$SCRIPT_DIR/novel_smell.py" scan "$TARGET" --profile "$PROFILE"

echo "Starting live Review Workbench on http://127.0.0.1:$PORT ..."
nohup python3 "$SCRIPT_DIR/novel_smell.py" serve "$TARGET" --port "$PORT" > "$SCRIPT_DIR/.review.log" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" > "$PID_FILE"

sleep 0.6
if ! kill -0 "$SERVER_PID" 2>/dev/null; then
  echo "Failed to start workbench server. Log:" >&2
  cat "$SCRIPT_DIR/.review.log" >&2
  exit 1
fi

echo "Live Review Workbench ready at: http://127.0.0.1:$PORT (PID $SERVER_PID)"
echo "Stop anytime with: $SCRIPT_DIR/stop-review.sh"

# Open browser automatically on macOS / Linux if available
if command -v open >/dev/null 2>&1; then
  open "http://127.0.0.1:$PORT"
elif command -v xdg-open >/dev/null 2>&1; then
  xdg-open "http://127.0.0.1:$PORT"
fi
