#!/usr/bin/env bash
# Install (or remove with --uninstall) the Face Insight agent as a per-user launchd agent on the companion Mac.
set -euo pipefail
LABEL=lab.parcs.face-insight-agent
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
HERE="$(cd "$(dirname "$0")" && pwd)"
if [[ "${1:-}" == --uninstall ]]; then
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
  rm -f "$PLIST"; echo "Removed $LABEL"; exit 0
fi
CONFIG="$HOME/.config/face-insight/agent.json"
[[ -f "$CONFIG" ]] || { echo "Create $CONFIG first (copy $HERE/agent.example.json and edit the paths)." >&2; exit 1; }
PY="${PYTHON:-/usr/bin/python3}"
mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs/FaceInsight"
cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>$PY</string><string>$HERE/face_insight_agent.py</string></array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>$HOME/Library/Logs/FaceInsight/agent.log</string>
  <key>StandardErrorPath</key><string>$HOME/Library/Logs/FaceInsight/agent.log</string>
</dict></plist>
PL
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "Installed $LABEL; log: ~/Library/Logs/FaceInsight/agent.log"
