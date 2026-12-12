#!/usr/bin/env bash
# Stop the background live Review Workbench started by ./review.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$SCRIPT_DIR/.review.pid"

if [ ! -f "$PID_FILE" ]; then
  echo "No live Review Workbench running."
  exit 0
fi

PID="$(cat "$PID_FILE" 2>/dev/null || true)"
if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
  kill "$PID"
  echo "Stopped Review Workbench (PID $PID)."
else
  echo "Review Workbench process already stopped."
fi
rm -f "$PID_FILE"
