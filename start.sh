#!/usr/bin/env bash
# Start Face Insight with SDK media, or explicitly select the legacy browser camera.
# Ordinary use needs no terminal: Reachy Mini Control's Start runs this through the companion agent
# (companion/, see HANDOVER.md). Learned gaze models only ever run in read-only shadow.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
APP="$ROOT"
MODE=sdk
LAUNCH_FLAGS=()
ALL_TRACKING=0
if [[ "${1:-}" == --all-tracking ]]; then
  # --follow-voice plus the social/group gaze motors (the head follows talkers and moves between faces).
  ALL_TRACKING=1
  set -- --follow-voice "${@:2}"
fi
case "${1:-}" in
  --face-insight)
    shift
    ;;
  --follow-voice)
    # Full host: PARCS conversation, face/group gaze tracking and continuous "Hey Reachy" Follow
    # Voice, auto-armed at startup. A motion fault still waits for explicit operator clearance:
    #   echo verified_stop_containment_head_support_and_exclusive_control > /tmp/reachy-continuous/arm
    mkdir -p /tmp/reachy-continuous
    rm -f /tmp/reachy-continuous/arm
    export REACHY_MINI_PARCS_HOST=1 \
      REACHY_MINI_FOLLOW_VOICE_CONTINUOUS=1 REACHY_MINI_FOLLOW_VOICE_AUTO_ARM=1 \
      REACHY_MINI_SUPERVISED_VOICE_ARM_MARKER=/tmp/reachy-continuous/arm \
      REACHY_MINI_SUPERVISED_TRIAL_STEP_DEG=180 REACHY_MINI_COORDINATED_BODY=1 \
      REACHY_MINI_VOICE_ATTENTION=1 REACHY_MINI_VOICE_ORIENT_MOTORS=1 \
      REACHY_MINI_SPEECH_DIRECTION=1 REACHY_MINI_SPEECH_DIRECTION_REFLECT=0 REACHY_MINI_SPEECH_DIRECTION_MOTORS=0 \
      REACHY_MINI_WAKE_ANY_SPEECH=0 REACHY_MINI_WAKE_SHORT_UTTERANCE=0 \
      REACHY_MINI_VOICE_NO_HESITATION=1 \
      REACHY_MINI_POLICY_LOG=1 \
      REACHY_MINI_SOCIAL_ATTENTION_SHADOW=1 REACHY_MINI_SOCIAL_ATTENTION_MOTORS=0 \
      REACHY_MINI_PARCS_SOCIAL_GAZE_MOTORS=0 REACHY_MINI_MULTIPARTY_ATTENTION=0 \
      REACHY_MINI_HEAD_TRACKING=0 REACHY_MINI_SUPERVISED_SHADOW=0 REACHY_MINI_SUPERVISED_SMOKE_MARKER= \
      REACHY_MINI_FACE_BACKEND=insightface REACHY_MINI_FACE_DETECTOR=yolo REACHY_MINI_FACE_IDENTITY=1 \
      REACHY_MINI_FACE_AUTO_CONFIRM=1 REACHY_MINI_VISION_SOURCE=sdk REACHY_MINI_PREVIEW_MODE=mjpeg \
      REACHY_MINI_BROWSER_ONLY_VIDEO=0 REACHY_MINI_ROBOT_AUDIO=off \
      REACHY_MINI_ATTENTION_POLICY="${REACHY_MINI_ATTENTION_POLICY:-shadow}"
    if [[ "$ALL_TRACKING" == 1 ]]; then
      export REACHY_MINI_SOCIAL_ATTENTION_MOTORS=1 REACHY_MINI_PARCS_SOCIAL_GAZE_MOTORS=1
    fi
    LAUNCH_FLAGS+=(--keep-env)
    shift
    ;;
  --legacy-h264)
    MODE=h264
    LAUNCH_FLAGS+=(--legacy-h264)
    shift
    ;;
  -h|--help)
    echo "Usage: ./start.sh [--face-insight | --follow-voice | --all-tracking | --legacy-h264] [--head-tracking] [ROBOT_HOST]"
    echo "  --follow-voice   Full host: conversation, face/group gaze and Hey Reachy Follow Voice (auto-armed)"
    echo "  --all-tracking   --follow-voice plus social/group gaze motors (head follows talkers)"
    echo "  Default          SDK audio and MJPEG with gaze Off"
    echo "  --legacy-h264    Browser video without SDK conversation audio"
    echo "  --head-tracking  Enable ordinary physical face-following at startup"
    exit 0
    ;;
esac
if [[ "${1:-}" == --head-tracking ]]; then
  LAUNCH_FLAGS+=(--head-tracking)
  shift
fi
if [[ $# -gt 1 || "${1:-}" == -* ]]; then
  echo "Usage: ./start.sh [--face-insight | --follow-voice | --all-tracking | --legacy-h264] [--head-tracking] [ROBOT_HOST]" >&2
  exit 2
fi
if [[ -z "${1:-}" && -z "${REACHY_MINI_HOST:-}" ]]; then
  # The robot's IP changes with the Wi-Fi network; find it by its mDNS name.
  REACHY_MINI_HOST="$(dscacheutil -q host -a name reachy-mini.local 2>/dev/null | awk '/^ip_address:/{print $2; exit}')"
fi
HOST="${1:-${REACHY_MINI_HOST:-reachy-mini.local}}"
export REACHY_MINI_HOST="$HOST"
echo "Reachy Mini host: $HOST"

if [[ ! -d "$APP" ]]; then
  echo "Missing $APP — clone/sync the conversation app checkout first." >&2
  exit 1
fi

PY="$APP/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "Missing $PY — create the app venv first (uv sync / .venv)." >&2
  exit 1
fi

if [[ "$MODE" == sdk && "${REACHY_MINI_SOFTWARE_H264:-0}" == 1 && "$(uname -s)" == Darwin ]]; then
  export GST_PLUGIN_FEATURE_RANK="${GST_PLUGIN_FEATURE_RANK:+$GST_PLUGIN_FEATURE_RANK,}vtdec_hw:0,vtdec:0,avdec_h264:257"
fi

exec "$PY" "$APP/start_app.py" --host "$HOST" ${LAUNCH_FLAGS[@]+"${LAUNCH_FLAGS[@]}"}
