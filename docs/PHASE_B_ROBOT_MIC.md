# Phase B — Robot microphone via Face Insight WebRTC

**Status:** Implemented behind default-OFF flags. **Not live until approved restart.**  
**Motors / multiparty / offscreen orientation:** still OFF.

## Verdict

The existing Face Insight `:8765` WebRTC peer **can** negotiate robot Opus alongside H.264.
SDK 1.11.0 has **no** audio-only WebRTC client; flipping `BROWSER_ONLY_VIDEO=0` would open a
second video peer and regress smooth H.264. Phase B keeps `no_media` and bridges PCM from the
**same** browser peer.

## Flags (after approved restart)

```bash
export REACHY_MINI_BROWSER_ONLY_VIDEO=1          # unchanged
export REACHY_MINI_ROBOT_AUDIO=browser           # default: off
export REACHY_MINI_VOICE_ATTENTION=1             # dry-run wake × DoA (motors still off)
# REACHY_MINI_VOICE_ORIENT_MOTORS — not implemented / keep unset
```

## PCM path

```
Daemon GstMediaServer (Opus + H.264)
  → Face Insight RTCPeerConnection (offerToReceiveAudio when flagged)
  → AudioWorklet Int16 (video element stays muted / video-only MediaStream)
  → POST /mic_pcm  (bounded LatestAudioSlot)
  → LocalStream.record_loop drain
  → HuggingFaceRealtimeHandler.receive
  → people.hear(transcript) → VoiceAttentionBridge
```

DoA remains independent: `GET /api/state/doa` → SharedDoAService → history ring buffer.

## Transcript ↔ DoA timing

Final HF transcripts often arrive **after** speech ends. The bridge correlates against
buffered DoA samples from `speech_started`…`speech_stopped` (server VAD), not only the
latest DoA age at transcript arrival.

## Own-speech guard

While `people.set_responding(True)`, the PCM slot is muted and wake matching is suppressed.

## Safe live mic test (after restart approval)

1. Restart production with `REACHY_MINI_ROBOT_AUDIO=browser` + `VOICE_ATTENTION=1`.
2. Open **only** http://127.0.0.1:8765/ (sole WebRTC consumer).
3. Confirm HUD: Robot mic → CONNECTED; H.264 still advancing.
4. Say “Hey Reachy” from LEFT / FRONT / RIGHT (no motors).
5. Compare physical direction vs DoA bin + proposed gaze yaw on the compass.
6. Confirm unrelated chatter does not create OFFSCREEN_VOICE_TARGET.
7. Confirm Reachy’s reply does not re-trigger wake (mic muted while responding).

## Non-goals / blockers for physical voice orientation

- No motor commands from voice attention yet.
- Robot **speaker** PCM still unavailable under `no_media` (TTS play path unchanged).
- Live recognition requires the approved restart + HF realtime configured.
- Hardware-free tests inject PCM / transcripts; they do not prove wireless Opus on this process.
