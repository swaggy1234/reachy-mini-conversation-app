# Active speaker detection — model & DoA research

## Reachy Mini native DoA (verified on this robot)

| Item | Result |
|---|---|
| Daemon endpoint | `GET http://<robot>:8000/api/state/doa` |
| Observed payload | `{"angle": <float rad>, "speech_detected": <bool>}` |
| Live check (no app restart) | **Works** — angles ~1.26–1.62 rad, `speech_detected` toggles with speech |
| SDK | `reachy_mini==1.11.0` exposes `reachy_mini.media.audio_doa.AudioDoA` (USB ReSpeaker helper) |
| Wireless path used here | Prefer **REST DoA** so we do not open a second media/WebRTC client |
| HF example | [sound_doa](https://huggingface.co/docs/reachy_mini/v1.13.0/examples/sound_doa) polls the same endpoint then `look_at_world` — we **omit** head motion for this experiment |
| Firmware | Docs say ReSpeaker firmware ≥2.1.0; we did **not** upgrade firmware (per request) |
| Production note | Conversation app often logs DoA HTTP timeouts under Wi‑Fi load; REST still returns data when polled lightly |

Angle convention (SDK docstring): `0` left, `π/2` front/back, `π` right.

## Model comparison (for Mac streaming)

| Project | Role | Public weights? | Streaming / causal? | Mac realism | Verdict |
|---|---|---|---|---|---|
| **LR-ASD** (IJCV 2025) | AV active speaker per face crop | **Yes** — `weight/pretrain_AVA.model` (~3.4 MB) + TalkSet finetune | Offline demo upstream; we wrap a **causal rolling window** | ~0.84 M params / 0.51 G FLOPs — feasible CPU/MPS | **Primary neural choice** |
| **Light-ASD** (CVPR 2023) | Predecessor of LR-ASD | Via Light-ASD / same lineage | Same family | Similar | Prefer LR-ASD (newer + weights in-repo) |
| **TalkNet** (ACM MM 2021) | Classic AV-ASD | Yes (`pretrain_AVA.model` via gdown) | Mostly offline clip scoring | Heavier than LR-ASD | Fallback reference; LR-ASD cites it |
| **MuVAP** (Interspeech 2026) | Multiparty **turn-taking / VAP**, uses a modified TalkNet ASD inside | VAP weights on HF; **ASD module code “coming soon”** | Paper is causal | Not runnable as ASD today | **Blocked** for this experiment |

### Why LR-ASD over MuVAP / TalkNet for this checkout

1. Pretrained checkpoints are public in-repo (no gdrive friction for AVA weight).
2. Lightweight enough for Apple Silicon CPU/MPS exploratory streaming.
3. Same face/audio preprocessing family as TalkNet (112² gray faces, 16 kHz MFCC @ 25 FPS timeline).
4. MuVAP’s released artifacts are **VAP turn-taking**, not a drop-in ASD demo; ASD code not published yet.

### LR-ASD preprocessing (from upstream / TalkNet lineage)

- Visual: grayscale face **112×112**, normalized `(x/255 - 0.4161) / 0.1688`
- Audio: **16 kHz** mono → 13-D MFCC; `winlen/winstep` scaled as `* 25/fps` with nominal **25 FPS**
- Audio feature length ≈ **4 × T** visual frames
- Upstream `ASD` class hard-codes `.cuda()` — our loader runs **CPU/MPS** and only the `ASD_Model` + `lossAV.FC` head

## Camera / audio architecture constraints

| Stream | How this experiment uses it | Competing media? |
|---|---|---|
| Face boxes / names | Poll production `http://127.0.0.1:8765/overlay.json` | No |
| Pixels | Poll production `/raw.jpg` (browser JPEG path) | No |
| DoA | Daemon `/api/state/doa` | No |
| Robot mic PCM | **Not available** while production runs `BROWSER_ONLY` / `no_media` | Opening SDK WebRTC audio would fight production |
| Higher-rate H.264 decode | Possible only as **sole** WebRTC consumer (stop production) — **not done** without approval | Would compete if both run |

**5 Hz JPEG is insufficient for AVA-grade AV-ASD.** The DoA+geometry backend is the reliable live demo under the current production architecture. LR-ASD is optional and needs an experiment venv + a future non-competing audio path (or exclusive-camera mode after an approved production stop).

## States we expose

| State | Meaning |
|---|---|
| `silence` | `speech_detected=false` |
| `visible_speaker` | Speech + one face clearly best by DoA/(ASD) |
| `overlapping_speech` | Speech + two faces both strong / within margin |
| `offscreen_speaker` | Speech but no face aligns (or no tracks) |
| `unknown_speaker` | Ambiguous evidence — **no forced assignment** |

Scoring **never** uses face box area / proximity as a speaker prior.
