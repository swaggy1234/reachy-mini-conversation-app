# Active Speaker Detection experiment

Isolated from production identity / GroupAttention / motors.

## Root cause of “DoA works but never selects a speaker”

Earlier exploratory observations suggested these possible contributors. The historical offset was never validated against known positions:

| Symptom | Cause |
|---|---|
| Centered face rejected while speaking | A possible ReSpeaker-to-camera yaw offset |
| Active speaker dropped every few frames | `speech_detected` **flickers**; old code zeroed scores on every `false` |
| Absolute Gaussian score always low | Matching used uncalibrated absolute angle, not relative error after offset |

### Fixes (not “raise the threshold”)

1. **DoA↔camera offset** from independently checked captures, locked during use.
2. **Speech hold** 450 ms so flicker does not clear the speaker.
3. Rank by **calibrated angular error**; reject only if error `> 0.40 rad`.
4. Live **debug panel**: raw DoA, calibrated DoA, offset, per-face bearing, error°, decide notes.

## Dashboards

| Mode | URL | Notes |
|---|---|---|
| Bridge (default) | http://127.0.0.1:8767/ | Reuses production `:8765` tracks + `/raw.jpg` + daemon DoA |
| Live AV + LR-ASD | http://127.0.0.1:8767/ | **Close `:8765` first** — this tab is the sole WebRTC consumer; `offerToReceiveAudio: true` |

## Launch

```bash
cd experiments/active_speaker

# 1) DoA debug + calibrated association (production stays up)
.venv/bin/python app.py --host 192.168.1.141 --port 8767 --mode bridge

# 2) Same + LR-ASD scores when face crops + audio available
.venv/bin/python app.py --host 192.168.1.141 --port 8767 --mode bridge --lrasd

# 3) Live neural AV (CLOSE Face Insight :8765 first — no second WebRTC)
.venv/bin/python app.py --host 192.168.1.141 --port 8767 --mode live-av --lrasd
```

Setup once:

```bash
cd experiments/active_speaker
../../reachy_mini_conversation_app/.venv/bin/python -m venv .venv
.venv/bin/pip install -r requirements.txt
# weights already at weights/pretrain_AVA.model
.venv/bin/python scripts/verify_lrasd.py
```

## Model choice

| Option | Status |
|---|---|
| **LR-ASD** AVA pretrain | **Selected** — public weights, ~0.84M params, verified forward on this Mac (`smoke scores` OK) |
| MuVAP | ASD code not released |
| TalkNet / Light-ASD | Lineage; LR-ASD preferred |

### LR-ASD I/O

- Faces: 112×112 gray, causal rolling window (default 25 frames @ ~25 FPS timeline)
- Audio: 16 kHz mono → 13-D MFCC (`python_speech_features`)
- First CPU infer ~1–9 s cold; subsequent windows much faster

## Audio / video access findings

| Path | Finding |
|---|---|
| Production Face Insight WebRTC | **`offerToReceiveAudio: false`** — video only; no robot mic PCM in the browser |
| Production mic in `BROWSER_ONLY` | SDK `no_media` — conversation app skips robot mic |
| Daemon DoA REST | Works without a media client |
| Live-AV experiment page | Requests **audio+video**, AudioWorklet → `/ingest_audio`, `requestVideoFrameCallback` → `/ingest_jpeg` @ ~25 Hz |
| Competing media | **Do not** open `:8765` and live-av together |

## What to look at in the debug panel

- `speech raw / held` — flicker vs held speech
- `DoA raw` vs `DoA calibrated` vs `offset`
- Per-track `Bearing°`, `Err°`, `decide_note` (`SELECTED…` / `reject_err=…` / `no_speech_hold`)
- Yellow tick on angle bar = calibrated DoA; colored dots = face bearings

## Multimodal attribution (current policy)

`SpeakerAttributionManager` (`attribution.py`):

| Situation | Behavior |
|---|---|
| 2+ faces, no LR-ASD scores | **`unknown_speaker`** — **never** pick by DoA angle alone |
| 2+ faces, LR-ASD ready | Rank by LR-ASD (+ mouth support, DoA as weak prior) |
| 1 face, neural unavailable | Optional single-face DoA fallback only |
| Neural AV missing | Dashboard shows **NEURAL ASD UNAVAILABLE** — no green DoA lie |

Mouth motion (`mouth_motion.py`) is **supporting evidence only** (lower-face crop Δ). MediaPipe is optional later.

## Blockers remaining

1. Production Face Insight WebRTC is **`offerToReceiveAudio: false`** — no robot mic PCM on `:8765`. Enabling audio there needs explicit approval (shared pipeline).
2. Bridge mode still sees faces at production **~5 Hz** — LR-ASD wants ~25 FPS face tracks (use `live-av`).
3. Need a real multi-person take-turns clip for offline F1; run:
   `.venv/bin/python scripts/verify_lrasd.py --video /path/to/sync_clip.mp4`

## Controlled offset and heading checks

The dashboard never learns an offset from visible faces or guesses about who
is speaking. Startup without a calibration file uses a locked, unvalidated
zero offset. A controlled fit subtracts the median signed error measured
at known positions, then evaluates it on a separate capture. Both captures
must have stationary measured pose and enough firmware-flagged samples
at each position. The fit prints raw and calibrated signed errors and
refuses to write an artifact when the held-out error exceeds the offline
acceptance checks. The thresholds are conservative engineering checks,
with 15° maximum held-out median absolute error per position, stable angle
spread, and no meaningful worsening relative to raw. Hardware accuracy
depends on the physical setup and still needs review.

### Capture

Keep the robot base and head stationary and keep microphone distance and
volume consistent. Mark straight ahead and 45° left/right relative to the
head. The array references for those marks are 90°, 45° and 135°. From the
wrapper repository root, run this command twice, using two filenames and
independent speech takes:

```bash
reachy_mini_conversation_app/.venv/bin/python   reachy_mini_conversation_app/tools/capture_doa.py --host 192.168.1.141   --condition all --left-deg 45 --right-deg 135 --hz 8 --seconds 12   --output /tmp/reachy-doa-training.json
```

Use `/tmp/reachy-doa-validation.json` the second time. At each prompt,
set up before pressing Enter. Keep silence during silence. For each fixed
position speak the same two-to-three-second phrase two or three times.
The moving window is diagnostic only. Use the robot-only window only
when existing approved playback is available. If unavailable, leave it
silent and exclude it from playback conclusions. Capture these remaining
checks as separate runs of the same command with new output filenames:

- `--condition offscreen`: one visible person stays silent while another
  person outside the camera's view speaks. The visible listener should
  remain unassigned.
- `--condition two_visitors`: two people stay in view at separated,
  measured angles and alternate speaking. Include one overlap to verify
  that it remains unknown. Inspect the recorded VAD interval and firmware
  flag coverage before treating the case as an attribution trial.

Fit only the fixed left, front, and right windows:

```bash
experiments/active_speaker/.venv/bin/python experiments/active_speaker/calibration.py   --train /tmp/reachy-doa-training.json --validate /tmp/reachy-doa-validation.json   --left-deg 45 --right-deg 135 --output /tmp/reachy-doa-locked.json
```

For a separately approved dashboard startup, pass
`--calibration /tmp/reachy-doa-locked.json` to the existing bridge launcher.
The old running dashboard keeps its loaded code and calibration until
that startup.

### Coordinate and evidence conventions

- Raw DoA and face bearings use the head-mounted semicircle, with
  0° left, 90° forward, and 180° right. Calibrated DoA is raw minus the
  locked offset. Signed head-relative yaw is 90° minus the array angle.
- Measured head and body yaw use the robot's kinematic reference. Zero
  is its neutral forward axis, positive is left, and negative is right.
  Head yaw relative to the body subtracts measured body yaw. The voice
  bearing in the robot reference rotates the head-relative vector by
  the measured head matrix once. An absolute room heading requires an
  external room reference and is unavailable here.
- The daemon exposes no hardware timestamp for DoA. The live pose
  conversion is approximate and gated by local HTTP receipt skew.
  Temporal attribution uses the production Face Insight interval
  diagnostics and monoclock frame timestamp, not the latest pose
  transformed at final transcript arrival. Without a fresh closed
  interval, corroborated firmware speech, and agreeing face geometry,
  attribution remains UNKNOWN.
- The dashboard reads the existing VoiceAttentionBridge diagnostics and
  existing social primary. Its calibrated cross-check emits a shadow
  proposal and never replaces that primary, verifies an identity, or
  grants motor authority. Existing browser mic/VAD must already be
  available for a closed-turn comparison.
