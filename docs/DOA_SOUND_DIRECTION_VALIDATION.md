# Sound direction — verified convention + manual validation

## How Reachy computes DoA (SDK 1.11.0)

**Not host-side TDOA/GCC-PHAT.** The Python SDK reads a firmware register on the
ReSpeaker / XMOS **XVF3800** USB audio card:

| Layer | File / API | Role |
|---|---|---|
| USB parameter | `reachy_mini/media/audio_control_utils.py` `DOA_VALUE_RADIANS` `(20, 19, 2, "ro", "radians")` | Two floats: angle + speech flag |
| Helper | `reachy_mini/media/audio_doa.py` `AudioDoA.get_DoA()` | Returns `(angle_radians, speech_detected)` |
| Daemon HTTP | `GET /api/state/doa` → `DoAInfo` | `{angle, speech_detected}` |
| On-chip | XMOS XVF3800 adaptive **beamforming** + beam selection | Free-running scan beam + focused beams; processed DoA from speech energy × azimuths (XMOS user guide) |

**Confidence:** `/api/state/doa` does **not** expose a localization confidence,
energy, or quality score. Only `angle` + `speech_detected`. (Chip can expose
`AEC_SPENERGY_VALUES` via other USB params; the conversation app does not poll those yet.)

## Angle convention (verified)

From `audio_doa.py` and `daemon/.../state.py` `get_doa`:

- Units: **radians**, continuous on the array semicircle
- **0 = LEFT**, **π/2 = FRONT**, **π = RIGHT**
- Frame: **microphone array / robot-head relative** (not world)
- Head/body rotation: convert with `R_head @ [sin(a), cos(a), 0]` → world yaw
  (same as `SoundDirectionReader`)

## Face Insight compass

After an approved restart with this tree:

1. Open http://127.0.0.1:8765/
2. Speak from LEFT / CENTER / RIGHT
3. Watch the semicircle needle + console block (`SPEECH DETECTED` / `QUIET`)
4. Quiet: last speech angle is labeled **historical only**

## Manual LEFT / CENTER / RIGHT test (no motors)

```bash
cd reachy_mini_conversation_app
.venv/bin/python tools/test_doa_spatial.py --host 192.168.1.141 --timeout 0.8 --hz 4
```

| Physical | Expected bin | Expected angle |
|---|---|---|
| Left of robot | LEFT | near 0 rad / 0° |
| In front | CENTER | near π/2 / 90° |
| Right of robot | RIGHT | near π / 180° |

Record: reported rad/deg, age ms, latency ms, speech flag, jitter across repeats.
**Do not command motors.** Keep multiparty OFF.

## Voice attention dry-run (default OFF)

```bash
export REACHY_MINI_VOICE_ATTENTION=1   # after approved restart
# REACHY_MINI_VOICE_ORIENT_MOTORS is intentionally unimplemented / off
```

Wake phrases (phrase-aware): `Hey Reachy`, `Hi Reachy`, `Hello Reachy`, `Reachy`,
and context-only `Hi`/`Hello`/`Hey` when idle.

**Robot mic PCM (Phase B, default OFF):** set `REACHY_MINI_ROBOT_AUDIO=browser`
after an approved restart. Face Insight negotiates Opus on the **same** H.264
WebRTC peer, POSTs Int16 to `/mic_pcm`, and `LocalStream` drains into HF STT.
See `docs/PHASE_B_ROBOT_MIC.md`. DoA itself already works via daemon USB
(independent of conversation mic). Without the flag / restart, transcripts only
arrive from injected tests or a non-production audio path.
