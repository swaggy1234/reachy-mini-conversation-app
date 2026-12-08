---
title: Reachy Mini Conversation App
emoji: 🎤
colorFrom: red
colorTo: blue
sdk: static
pinned: false
short_description: Talk with Reachy Mini!
suggested_storage: large
tags:
 - reachy_mini
 - reachy_mini_python_app
---

# Reachy Mini conversation app

Conversational app for the Reachy Mini robot combining realtime voice, vision, personality-aware tools, and choreographed motion.

> **PARCS Lab fork.** This fork of Pollen Robotics' [reachy_mini_conversation_app](https://github.com/pollen-robotics/reachy_mini_conversation_app)
> adds a social-gaze lab host: Follow Voice ("Hey Reachy" body and head turns), group, crowd and talker gaze, a
> visitor host with co-host mode, the Face Insight dashboard, and research on learning the gaze policy
> (`research/`). **Start here: [HANDOVER.md](HANDOVER.md)** for installation on a companion Mac, starting from
> Reachy Mini Control (`robot_app/` + `companion/`), architecture, experiment reproduction and open problems.
> Ordinary launch: press Start on "Face Insight (Reachy Mini)" in Reachy Mini Control; developer launch:
> `./start.sh --all-tracking [ROBOT_HOST]`.

## Quick start for this repository

You need Git, Git LFS, Python 3.11 or newer, and access to this private repository. Power on Reachy, start its daemon using Reachy Mini Control, and stop other robot apps. For wireless Reachy, connect your computer to the same network. Internet access is needed for dependencies, face models, and the hosted conversation service.

```bash
git clone https://github.com/swaggy1234/reachy-mini-conversation-app.git
cd reachy-mini-conversation-app
git lfs pull
python -m pip install uv
python run.py
```

Normal voice conversation and face memory do not require the optional voice-identification models. Add `--voice` only if you need voice-template enrollment; this installs the larger SpeechBrain/PyTorch dependencies.

The launcher asks uv to provision Python 3.12 and the project environment, then opens the conversation service with its UI at http://localhost:7860/. First startup downloads dependencies and may take several minutes; later starts reuse the environment. On systems where Python is named `python3`, use that instead.

For a wireless robot that auto-detection cannot reach:

```bash
python run.py --host reachy-mini.local
```

Replace the hostname with the robot's IP if necessary. To include the saved Sraghvi face profile and memories on the **first launch**, add `--restore-memory`. This imports personal data from the repository snapshot, never overwrites an existing database, and is optional. Otherwise each person starts with an empty memory database. Subsequent runs keep their own data in `cache/reachy-instance/`; they do not synchronize it to GitHub automatically. Stop with Ctrl+C.

This launcher replaces the development-only commands and temporary environment paths used on the original Mac. The SDK 1.11 ONNX Runtime dependency requires macOS 14 or newer for its Mac wheels. Linux also needs system GStreamer/GObject development packages as described in the Reachy SDK installation guide. Camera/audio support still depends on the Reachy SDK and operating system; a clean-machine installation has not yet been physically verified.

![Reachy Mini Dance](docs/assets/reachy_mini_dance.gif)

## Table of contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Installation](#installation)
- [Configuration and movement tuning](#configuration)
- [Local guest recognition](#local-guest-recognition)
- [Running the app](#running-the-app)
- [LLM tools](#llm-tools-exposed-to-the-assistant)
- [Creating and adding tools](#creating-and-adding-tools)
- [Advanced features](#advanced-features)
- [Research and legacy paths](#research-and-legacy-paths)
- [Contributing](#contributing)
- [License](#license)

## Overview

- Low-latency audio conversation through the Hugging Face realtime backend, using the built-in server or a local endpoint.
- Local face tracking and opt-in returning-guest recognition, with voice matching on the robot.
- Vision is handled by the realtime backend when the `camera` tool is used.
- MovementManager queues primary moves such as dances, emotions, pose changes and idle breathing when the active profile and movement mode allow them.
- Async tools integrate motion, camera capture, and MCP Tool Spaces. The optional web UI (`--ui`) manages conversations, personalities, tools, and settings.

## Architecture

The production launcher starts one SDK WebRTC session and leaves gaze Off.
Reachy still performs its normal startup settling. Face Insight displays the
SDK frames over MJPEG. Use the browser WebRTC mode only when you explicitly
want to run the legacy video path.

```mermaid
flowchart LR
    SDK["Reachy Mini SDK"]
    Audio["SDK PCM, server VAD and ReSpeaker DoA"]
    Vision["SDK camera, latest frame and face detection"]
    Feedback["Measured head pose and feedback epoch"]
    Attention["SocialAttentionPolicy and WakeBehavior"]
    PARCS["PARCS conversation and addressee"]
    Move["MovementManager and final safety gates"]
    Preview["Face Insight snapshots and operator controls"]

    SDK --> Audio
    SDK --> Vision
    SDK --> Feedback
    Audio --> Attention
    Vision --> Attention
    Feedback --> Attention
    PARCS --> Attention
    Attention -->|Timestamped gaze target| Move
    Feedback -->|Measured pose| Move
    Move -->|SDK commands| SDK
    Vision --> Preview
    Attention --> Preview
    Move --> Preview
    Preview -->|Mode selection and STOP MOTION| Move
```

- **Audio.** `console.py` submits PCM from the SDK. `huggingface_realtime.py` aligns
  server VAD intervals with the sent PCM and evaluates the original transcript
  before PARCS routing. The shared DoA poller timestamps ReSpeaker observations
  on the app's monotonic clock.
- **Vision and UI.** `camera_pipeline.py` holds the latest frame and preserves its
  capture timestamp through face detection. `people.py` associates tracks and
  joins audio and faces. `face_preview.py` serves Face Insight and publishes
  overlays on a separate thread from camera acquisition. Identity inference
  remains on its own executor.
- **Behavior.** `SocialAttentionPolicy` selects social attention. `WakeBehavior`
  owns the lifetime of a confirmed off-camera wake and the transition to face
  acquisition. PARCS owns conversation and the addressee. A side-only turn
  carries a direction, without assigning a caller identity.
- **Robot feedback.** `robot_feedback.py` reads the existing SDK control stream,
  independently of face inference. It holds immutable measured head samples
  and invalidates current feedback across a sample gap. Historical samples
  locate speech in the robot's frame. A fresh sample is required at actuation.
- **Motion.** `moves.py` owns startup, runtime, and sleep commands. It joins the
  worker before delegating a sleep trajectory to the SDK. While the worker runs,
  it arbitrates gestures, idle holds and gaze through the same motor writer.
  It rechecks the movement owner, current motor gate, observation age, and
  measured feedback for an off-camera turn before issuing a gaze command.
  Continuous trajectories use the SDK's `set_target`. Startup and sleep use
  SDK motion primitives while the worker is stopped.
  [Reachy Mini 1.11 SDK reference](https://huggingface.co/docs/reachy_mini/v1.11.0/en/SDK/python-sdk)
- **Configuration.** `start_app.py` owns the SDK and legacy media presets.
  `--keep-env` retains explicitly supplied media options for diagnostics.
  The parent `start.sh` forwards arguments to this launcher. Settings exposed
  in Face Insight still enter through the movement owner.

### Follow Voice states

- **OFF** cancels the autonomous aim. **IDLE** waits for a new wake.
- **ORIENTING** starts when a supported wake is eligible and lasts while its
  bounded target is pending or in flight. Face Insight shows measured completion
  once fresh yaw remains within 2° for at least 200 ms.
- During a short gap on the same media peer, an unsubmitted wake can wait for
  a fresh SDK frame within the existing camera gap and speech-evidence windows.
  Measured feedback must remain current in the same epoch. A shared-media
  rebuild invalidates the pending wake. A previously submitted turn is never
  replayed when video returns.
- **SEARCHING** looks for a fresh face consistent with the observed caller
  direction. It holds the existing turn within its deadline. A new turn
  requires a new eligible wake.
- **TRACKING** reports a fresh face aim submitted by the active worker.
- **FAULT** reports a rejected physical path. Mode Off, a new speech turn,
  reconnects, expired observations, gesture ownership, SDK loss and STOP
  MOTION can cancel or prevent gaze. Stale camera frames do not update faces.

### Run and inspect

From the parent checkout use `./start.sh`. From this checkout use
`.venv/bin/python start_app.py --host 192.168.1.141`. Both use SDK media by
default. Face Insight runs on [port 8765](http://127.0.0.1:8765/).
`--legacy-h264` selects browser video without SDK conversation audio.
Only start with `--head-tracking` after clearing and approving physical
movement.

Check **Active**, **Behavior**, **worker rejection**, and the measured head yaw
in Face Insight. A target submission shows only that MovementManager wrote a
command. To validate tracking, compare the SDK command with the daemon's target
pose and joints and their measured values. An independent bounded test requires
physical approval. Software tests can run with
`.venv/bin/python -m pytest -q tests`.

For camera stalls, compare RTP, H.264 parser and decoder buffers, appsink
delivery and SDK frame IDs on the existing peer. A December 4 stall delivered
521 RTP buffers to the depayloader and 33 H.264 buffers to the decoder
while its output and the appsink count stayed flat. Decoder input PTS advanced
by 1.15 seconds. The parser reported two discontinuities and no new IDR, SPS
or PPS in that interval. Output briefly resumed before the next IDR. The
cause of the decoder stall remains unverified.

Two archived stalls led to signaling timeouts during the SDK rebuild. The
closed camera handle was cleared and the acquisition loop stopped retrying.
Recovery now retries serially at the existing three-second retry cadence,
counted after the last attempt ends. A close failure retains the old handles
and prevents a second peer from opening. No decoder, encoder, jitter-buffer
or keyframe settings changed.

A separate 5° head test at 2:45 p.m. ET on December 4 used the independent
movement path. The starting yaw was +0.433°. The daemon accepted −4.526°.
The measured yaw was −1.259° at the stop decision and settled at −1.355° in
readback, for 1.79° of travel and 3.17° of residual undertracking. SDK camera
frames continued arriving. Servo IDs 12, 14 and 16 differed from their goals
by 18, 20 and 22 encoder counts. That trace shows a positioning error
after target acceptance. It leaves the actuator-side cause open.

Before another motion trial, confirm the recorded input-voltage flag with
Pollen. Its controller 1.6.0 caps average applied motor voltage by limiting
PWM duty. The recorded hold used about 3% duty, far below that cap.
[Pollen motor voltage change](https://github.com/pollen-robotics/reachy-mini-motor-controller/pull/50)

For the next separately approved movement verification, capture the SDK send,
daemon target, measured pose and all six servo goal, trajectory and encoder
values on one timeline. Compare a stationary face target to a bounded
head-only target from the same starting pose. Face tracking can correct
image error through repeated visual observations. Require measured encoder
tracking, settling and divergence checks to pass before arming off-camera turns.

## Installation

> [!IMPORTANT]
> Install [Reachy Mini's SDK](https://github.com/pollen-robotics/reachy_mini/) before using this app.<br>
> Windows support is currently experimental and has not been extensively tested. Use with caution.

<details open>
<summary>Using uv (recommended)</summary>

Set up with [uv](https://docs.astral.sh/uv/):

```bash
# macOS (Homebrew)
uv venv --python /opt/homebrew/bin/python3.12 .venv

# Linux / Windows (Python in PATH)
uv venv --python python3.12 .venv

source .venv/bin/activate
uv sync
```

Include dev dependencies:
```bash
uv sync --group dev
```

</details>

> [!NOTE]
> Run `uv sync --frozen` to install the exact dependency set from `uv.lock` without re-resolving versions.

<details>
<summary>Using pip</summary>

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Install dev dependencies:
```bash
pip install -e .[dev]                   # Development tools
```

</details>

## Configuration

`./start.sh` delegates to `start_app.py` for the Face Insight presets. `python run.py` is the generic checkout entry point and provisions the managed environment. The standard Face Insight preset enables SDK media, face identity, PARCS Host, speech-direction evidence and shadow proposals. It starts with autonomous gaze Off. Startup can still perform the SDK's normal wake or upright settling motion. The movement worker holds when the initial settle period ends.

The dashboard selects physical gaze after startup. Explicit process values for launch-critical media and movement settings take priority over root and instance `.env` values. Saved backend and profile settings still load as usual. To vary the preset itself, use `start_app.py --keep-env` with a deliberate environment. The wireless launcher derives the preview and frame source from the selected media owner. `.env.example` provides example settings.

| Variable | Description |
|----------|-------------|
| `REALTIME_TRANSCRIPTION_LANGUAGE` | Optional input transcription language for the realtime backend. Defaults to `en`; set to a backend-supported code such as `zh` for Chinese. |
| `HF_REALTIME_CONNECTION_MODE` | Hugging Face connection selector: `deployed` uses the built-in Hugging Face server; `local` uses `HF_REALTIME_WS_URL`. Defaults to `deployed`. |
| `HF_REALTIME_WS_URL` | Direct websocket endpoint for your own Hugging Face backend. Accepts either a base URL like `ws://127.0.0.1:8765/v1` or the full websocket URL `ws://127.0.0.1:8765/v1/realtime`. Used when `HF_REALTIME_CONNECTION_MODE=local`. |
| `HF_TOKEN` | Optional token for Hugging Face access. Local endpoints receive only this explicitly configured token. |
| `REACHY_MINI_APP_TIMEOUT_MINUTES` | Minutes of inactivity before Reachy goes to sleep and the app stops. Defaults to `1440` (one day); set to `0` to disable. |

### Media and startup settings

- `REACHY_MINI_HOST` or `--host` chooses the wireless robot. The standard launcher defaults to `192.168.1.141`. The wireless launcher copies the selected host to `REACHY_MINI_CAMERA_HOST` for DoA and preview signaling. The generic SDK entry point also supports auto-detection.
- The SDK preset uses `REACHY_MINI_BROWSER_ONLY_VIDEO=0`, `REACHY_MINI_VISION_SOURCE=sdk`, `REACHY_MINI_PREVIEW_MODE=mjpeg`, and `REACHY_MINI_ROBOT_AUDIO=off`. Here `off` disables the browser PCM bridge and SDK audio remains active. Face Insight uses port 8765 and the settings UI uses port 7860.
- `--legacy-h264` selects `REACHY_MINI_BROWSER_ONLY_VIDEO=1`, browser frame ingestion, and the H.264 preview. The browser owns the media peer, with SDK media disabled. This preset keeps the optional host and speech features under caller configuration. The experimental `REACHY_MINI_ROBOT_AUDIO=browser` PCM ingress is available for deliberate legacy launches. SDK playback requires SDK media.
- `--head-tracking` sets `REACHY_MINI_HEAD_TRACKING=1` for ordinary face following at startup. The default is `0`. `REACHY_MINI_SUPERVISED_SHADOW=1` locks out physical gaze and queued gestures. The default is unset. `REACHY_MINI_SUPERVISED_SMOKE_MARKER` starts a separate, one-test diagnostic with physical gaze and gestures locked out. It skips wake, settling, and torque changes at startup and requires existing holding torque. The marker authorizes a 5° head-only step with measured-pose, camera, and tracking checks at each submission. An abort cancels the trajectory and retains the last successfully submitted target. The 2° settled-result check uses SDK feedback and still requires comparison with the daemon-accepted target and servo readbacks. Keep the marker unset outside authorized hardware checks.
- `start_app.py --stationary` skips startup, shutdown, and worker motion writes while keeping SDK media, measured feedback, and operator-selected Shadow available. A stationary launch cannot run the supervised 5° test. The separate test refuses to start on a daemon that does not advertise the robot-side target lease.
- `REACHY_MINI_SOFTWARE_H264=1` is an opt-in macOS decoder A/B option on the parent SDK launcher. `REACHY_MINI_TRACE_VIDEO=1` enables the receiver boundary trace, including late RTP packets at the video jitter buffer and frame duplication downstream of the decoder where GStreamer exposes those counters. Both options default Off and preserve the existing connection count and recovery guards.

### Face detection and identity settings

- `REACHY_MINI_FACE_DETECTOR=yolo` and `REACHY_MINI_FACE_BACKEND=insightface` are the preset and generic defaults. The YOLO cache lives under `cache/reachy-instance/models/faces/`. `REACHY_MINI_YOLO_FACE_MODEL` overrides the weights path. `REACHY_MINI_YOLO_FACE_CONFIDENCE` and `REACHY_MINI_YOLO_FACE_IOU` both default to `0.55`. DeepFace is an optional rollback dependency for ArcFace encoding or detectors such as `deepface_ssd` (`ssd` remains an alias).
- `REACHY_MINI_FACE_IDENTITY=1` enables name matching and enrollment. Setting it to `0` keeps anonymous tracking and the saved profiles. `REACHY_MINI_FACE_AUTO_CONFIRM` defaults to `1` in the Face Insight preset and `0` in the generic entry point. It applies to strong voted matches. `REACHY_MINI_FACE_REINFORCE=0` is the default for the separate template-learning path.
- `REACHY_MINI_FACE_SIMILARITY=0.55` is the candidate cosine floor, `REACHY_MINI_FACE_STRONG=0.70` the strong floor, `REACHY_MINI_FACE_MARGIN=0.08` the runner-up margin, `REACHY_MINI_FACE_MATCH_VOTES=3` the required observations, and `REACHY_MINI_FACE_KEEP_FLOOR=0.40` the continuity floor. Each model uses its own stored vectors. The optional `run.py --voice` extra enables local SpeechBrain voice matching and voice enrollment for attributable turns. It is separate from realtime speech, VAD, and wake localization.
- Named profiles, model-tagged templates, facts, and speech notes live in the local instance database. `run.py --restore-memory` explicitly imports the bundled snapshot into a new instance. See [Local guest recognition](#local-guest-recognition) for enrollment and deletion.

### Attention, visitor host, and diagnostics settings

- `REACHY_MINI_SOCIAL_ATTENTION=1` uses ordinary conversational gaze rules. `REACHY_MINI_GROUP_SWEEP=0` holds a group reply's target by default. The optional legacy sweep and `REACHY_MINI_MULTIPARTY_ATTENTION=1` comparison policy apply in the ordinary visual path.
- `REACHY_MINI_SOCIAL_ATTENTION_SHADOW`, `REACHY_MINI_SPEECH_DIRECTION`, and `REACHY_MINI_VOICE_ATTENTION` default to `1` in the Face Insight preset, `0` in generic launches. `REACHY_MINI_SPEECH_DIRECTION_REFLECT` defaults to `0`. Enable reflection on this unit only for the verified direction convention. `REACHY_MINI_DOA_POLL_HZ=4`, `REACHY_MINI_DOA_HTTP_TIMEOUT_S=0.8`, and `REACHY_MINI_DOA_STALE_AFTER_S=1.5` tune the shared read-only poller.
- `REACHY_MINI_SOCIAL_ATTENTION_MOTORS`, `REACHY_MINI_SPEECH_DIRECTION_MOTORS`, and `REACHY_MINI_PARCS_SOCIAL_GAZE_MOTORS` default to `0`. They remain legacy opt-ins for launches that use those paths. In the standard preset, the dashboard's selected mode owns physical gaze. `REACHY_MINI_SOCIAL_GLANCES` defaults to `1` in the preset and `0` in generic launches. `REACHY_MINI_SOCIAL_BACKCHANNELS=0` controls shadow nod proposals. Physical glances still require the Social Group Gaze owner and the applicable lease and playback guards.
- `REACHY_MINI_VOICE_ORIENT_MOTORS=0` closes off-camera movement by default. Enabling that launch gate also requires an explicit dashboard opt-in under **Follow Faces**, **Turn Toward Voice**, or **Social Group Gaze**. An authorized legacy adapter-disabled research launch can use the older one-shot path. `REACHY_MINI_VOICE_ORIENT_MAX_STEP_DEG` is unset for the regular yaw range, with an optional smaller supervised cap. `REACHY_MINI_VOICE_ORIENT_HOLD_S` defaults to `4` seconds, or `2` with a trial cap, and the implementation bounds it to `0.5–4` seconds.
- `REACHY_MINI_PARCS_HOST` defaults to `1` in the preset and `0` in generic launches. `REACHY_MINI_PARCS_PROACTIVE_GREETING=1` allows stable-face invitations in host mode. `REACHY_MINI_PARCS_GREETING_STABLE_SECONDS=1.5` and `REACHY_MINI_PARCS_GREETING_COOLDOWN_SECONDS=45` set the invitation timing. A tour requires operator start or an attributable visitor response.
- `REACHY_MINI_ATTENTION_DRYRUN_DIR` defaults to `/tmp/reachy_attention_dryrun`. `REACHY_MINI_AV_LEARNING=1` enables the optional local calibration exercise, separate for raw and reflected bearings. `REACHY_MINI_PCM_DIAGNOSTIC_DIR` enables the opt-in consented PCM diagnostic when set. Keep both unset for normal use. `REACHY_MINI_DASHBOARD_TOKEN` is optional and generated at startup when absent.
- `REACHY_MINI_CUSTOM_PROFILE`, `REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY`, `REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY`, and `AUTOLOAD_EXTERNAL_TOOLS` control profile selection and tool discovery. The bundled default profile applies when no choice is saved. External tool autoload is Off by default. The settings UI can save a profile and a voice for the instance.

### Movement tuning and safeguards

`head_control.py` owns `TrackingSettings`. Defaults are `kp=1.8`, `ki=0`, a 0.16-second filter constant, a 0.02-radian dead zone and a 0.1-radian integral limit. Each head tracking axis uses up to 0.55 rad/s and 1.1 rad/s². Yaw and pitch limits are ±0.85 and ±0.55 radians. The aim age limit is 0.6 seconds. Initial tracking settle is 0.35 seconds. The opt-in legacy base search uses ±0.18-radian offsets and a six-second budget.

`MovementManager` owns base assistance. It starts when neck yaw reaches 20° and releases within 8°, with limits of 0.3 rad/s and 0.6 rad/s². It preserves world-relative aim while the base moves. An off-camera turn uses head-only limits. The final write checks ownership, gesture priority, observation freshness, and daemon motor state. Voice turns also require current measured yaw. STOP MOTION cancels the active aim and queued moves. The separate SDK joint and actuator limits continue to apply.

### Hugging Face Connection Modes

Use the built-in Hugging Face server through the app-managed Space proxy. This is the default for a new install; set it explicitly only when you want to switch back from a saved local endpoint:

```env
HF_REALTIME_CONNECTION_MODE=deployed
```

Deployed session allocation falls back to cached `hf auth login` credentials and reports the daemon-provided hardware ID when available. Cached credentials and the hardware ID are not sent to local endpoints.

Run your own realtime voice backend using [speech-to-speech](https://github.com/huggingface/speech-to-speech) on the same machine as the conversation app:

```env
HF_REALTIME_CONNECTION_MODE=local
HF_REALTIME_WS_URL=ws://127.0.0.1:8765/v1/realtime
```

Run your own Hugging Face backend on your laptop and connect to it from Reachy Mini Wireless over the same Wi-Fi network:

```env
HF_REALTIME_CONNECTION_MODE=local
HF_REALTIME_WS_URL=ws://<your-laptop-lan-ip>:8765/v1/realtime
```

For that LAN setup, make sure the backend listens on an address reachable from the robot, not only on `127.0.0.1`.

If the backend stays bound to loopback on your laptop, you can forward it into the robot over SSH instead:

```bash
ssh -N -R 8765:127.0.0.1:8765 <robot-user>@<robot-host>
```

Then set this on the robot:

```env
HF_REALTIME_CONNECTION_MODE=local
HF_REALTIME_WS_URL=ws://127.0.0.1:8765/v1/realtime
```

In the web UI's Settings view, the Connection section lets you choose either the built-in server or a local `host:port` target. The UI writes `HF_REALTIME_CONNECTION_MODE` for you, and the local path writes `HF_REALTIME_WS_URL` with a default of `localhost:8765`.

## Multi-person conversations

Run `python run.py --voice --host reachy-mini.local` (or the robot's IP) to enable local voice identification alongside face recognition. The voice extra uses matched Torch/Torchaudio versions and downloads a SpeechBrain speaker model on first use. Normal speech conversation without local speaker recognition still works without `--voice`.

- The camera tracks each visible face separately. Recognized faces recover their own names and memory; unknown faces are labeled Unknown until an attributable self-introduction.
- The microphone's [sound direction](https://huggingface.co/docs/reachy_mini/en/examples/sound_doa) is matched against calibrated face bearings. Three consistent readings and a separation margin are required. Close-together faces, missing microphone direction, and conflicting speakers remain unattributed.
- With `--voice`, an unambiguous self-introduction also links that turn's voice embedding to the face. Each person should face Reachy, speak alone for at least two seconds, and introduce themselves before group testing. If initial group attribution fails, introduce each person alone. Voice matching requires a threshold and a margin over other profiles. Face memory alone does not supply a voice template.
- Speech-turn IDs bind asynchronous memory tools to their original speaker. Delayed voice results cannot label a later turn. Unattributed statements are not silently assigned to the largest face, to the last speaker, or to a name mentioned in a question.
- The conversation receives a labeled roster of recognized visible people and their separate saved facts/recent speech. After Ruby has been identified and shared that she attends Northeastern, another participant can ask where Ruby studies. “The other person” is only unambiguous in a two-person scene.
- The `address_people` tool chooses `speaker`, an exact recognized name, or `group`. Ordinary visual gaze holds a group addressee by default. The optional `REACHY_MINI_GROUP_SWEEP=1` presentation policy visits visible faces in image order. Incoming speech interrupts the sweep. During a PARCS tour, the host supplies the addressee to Social Group Gaze. MovementManager applies the head and base limits in every mode.

This is best-effort speaker association, not full overlapping-speech diarization. Direction can be unreliable with echoes or closely spaced people; short utterances may not provide enough voice audio. A check for different voices at the beginning/end of long turns rejects some speaker changes, but does not reliably detect simultaneous speech. Ask people to speak one at a time. Named gaze targets require a currently visible recognized face. An off-camera wake can supply a temporary direction without assigning an identity. Multi-person physical accuracy must be measured on the robot; passing software tests does not establish recognition accuracy.

Face/voice templates and facts are personal data. New runtime profiles stay in the local instance database unless deliberately exported. The already committed database snapshot does not automatically receive new participants' information.

## Local guest recognition

A single visible person can say **"My name is Sraghvi"**, **"oh my name is Sraghvi"**, or **"I am Sraghvi"** to name and enroll their face. Until then the preview shows `Unknown`. Introductions require an attributable speaker: one unambiguous visible person, or a consistently sound-selected face in the group. They are rejected when the selected person changes during the speech turn. After a brief tracking gap, enrollment compares face embeddings from the start and end of speech before accepting the name. Failed or pending saves are included in conversation context; a spoken greeting alone does not confirm persistence. Duplicate names with a different face are rejected instead of merging two people's history.

Face detection uses Lindevs YOLOv8n-Face through OpenCV DNN. The model takes a padded 640×640 input, suppresses overlapping boxes and maps detections back to camera pixels. InsightFace `buffalo_l` supplies the default embeddings. Its encoder uses CPU on macOS and redetects and aligns the face within its crop. DeepFace ArcFace and DeepFace detectors remain optional rollback paths. Recognition runs on its own worker with a 0.4-second minimum recognition interval. Templates remain separated by model tag, including older SFace or DeepFace templates. Use the corresponding backend or enroll a new template when changing model families. Distant faces can appear in the preview while their boxes fall below the 0.8% frame-area threshold for movement aims. Recognition range still needs measurement at the intended distances, lighting and head angles. [Face detection and identity settings](#face-detection-and-identity-settings)

When a speech turn is attributed to an identified person, their completed speech is stored as dated notes (up to 200 per person). The `remember` tool also saves up to 60 concise facts or plans. Each recognized visible participant's labeled facts and latest eight speech notes can enter the group conversation context. Memory writes remain scoped to the attributed speaker. An unrecognized face cannot retrieve a profile from a spoken name alone; group context only includes face-recognized visible attendees. Times such as "an errand at 12:00" are notes, **not scheduled alarms**; date and AM/PM still need clarification. `forget` removes matching facts/notes, and `forget_guest` deletes the person's face, optional voice, and all associated memory.

Local voice matching uses [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) on CPU. With `--voice`, a clear attributable self-introduction links the voice automatically. The legacy explicit phrase **"I consent to save my face and voice as <name>."** remains available through `remember_guest` with one face in view. Without voice identification enabled or existing voice profiles, ordinary face-only introductions do not load the voice model.

Vectors and personal memory are stored in the local `guest_profiles.sqlite3` with owner-only file permissions. New face enrollments store model-tagged vectors. Existing legacy LBPH samples, SFace vectors and voice profiles remain on disk. A profile may need a new enrollment for the active model. Raw audio and enrollment crops remain temporary in memory. The identity pipeline does not upload face images or vectors; current-person names and notes are included in the configured conversation backend's context. Existing conversation audio and explicitly requested camera-tool images still use that backend. Recognition is personalization, not authentication.

## Running the app

Activate your virtual environment, then launch:

```bash
reachy-mini-conversation-app
```

> [!TIP]
> Make sure the Reachy Mini daemon is running before launching the app. If you see a `TimeoutError`, it means the daemon isn't started. See [Reachy Mini's SDK](https://github.com/pollen-robotics/reachy_mini/) for setup instructions.

The app runs in console mode. Add `--ui` to serve the web interface at http://127.0.0.1:7860/.

### CLI options

| Option | Default | Description |
|--------|---------|-------------|
| `--no-camera` | `False` | Run without camera capture. |
| `--ui` | `False` | Serve the web UI at http://127.0.0.1:7860/, in addition to console mode. |
| `--robot-name` | `None` | Optional. Connect to a specific robot by name when running multiple daemons on the same subnet. See [Multiple robots on the same subnet](#advanced-features). |
| `--debug` | `False` | Enable verbose logging for troubleshooting. |

### Examples

```bash
# Audio-only conversation (no camera)
reachy-mini-conversation-app --no-camera

# Launch with the minimal web UI for personality/mic/settings control
reachy-mini-conversation-app --ui
```

## LLM tools exposed to the assistant

Bundled profiles define their own tool sets. The following tools are available through the tool registry. Use **Tool access** to customize a profile. The bundled default omits dance, emotion, explicit head-motion and sweep tools. PARCS Host separately restricts direct motion tools during a tour. Face Insight operator modes take priority over `head_tracking` tool requests. To keep the profile in control of the ordinary face-follow toggle, use the optional `--head-tracking` launch and leave the dashboard mode unselected.

| Tool | Action | Dependencies |
|------|--------|--------------|
| `dance` | Queue a dance from `reachy_mini_dances_library`. | Core install only. |
| `stop_dance` | Clear queued dances. | Core install only. |
| `play_emotion` | Play a recorded emotion clip via Hugging Face datasets. | Core install only. Uses the default open emotions dataset: [`pollen-robotics/reachy-mini-emotions-library`](https://huggingface.co/datasets/pollen-robotics/reachy-mini-emotions-library). |
| `stop_emotion` | Clear queued emotions. | Core install only. |
| `camera` | Capture the latest camera frame and analyze it with the selected realtime backend. | Core install only. Requires the camera (disable with `--no-camera`). |
| `idle_do_nothing` | Explicitly remain idle during an idle turn. Not intended for normal conversation turns. | Core install only. |
| `move_head` | Queue a head pose change (left/right/up/down/front). | Core install only. |
| `head_tracking` | Follow the user's face with the head, or stop following. | App people detector, calibrated camera, and SDK daemon tracking-disable support. |
| `go_to_sleep` | Run Reachy's sleep movement and stop the current app after an explicit user request. | Core install only. |
| `sweep_look` | Sweep Reachy's head left, right, and back to center. | Shared tool available to profiles that enable it. |
| `remember` | Save a useful fact or plan for the identified person. | One identified face; stored in local person memory. |
| `forget` | Remove a saved memory fact by matching a short query. | Core install only. |
| `volume_control` | Read or change Reachy's speaker or microphone volume. | Core install only. Uses the daemon REST API; setting the speaker volume plays a short confirmation sound. |
| `robot_status` | Read one status topic: `name`, `software` (version, update available), `wifi` (IP address, network), `account` (Hugging Face sign-in), `imu` (which way the head is tilted, motion, temperature), `apps` (installed apps). | Core install only. Uses the daemon REST API. The update check and the Wi-Fi network details are wireless-version only; the IP address is reported on any robot. |
| `pollen_robotics_reachy_mini_search_tool__search_web` | Search the web and return a short list of results. | Preinstalled MCP Space: `pollen-robotics/reachy-mini-search-tool`. |
| `pollen_robotics_reachy_mini_weather_tool__get_weather` | Report today's weather for a place: current conditions, high and low temperature, and rain chance. | Preinstalled MCP Space: `pollen-robotics/reachy-mini-weather-tool`. |
| `pollen_robotics_reachy_mini_time_tool__get_time` | Report the current time for a timezone or the user's local time, or the difference between two timezones. | Preinstalled MCP Space: `pollen-robotics/reachy-mini-time-tool`. |

> [!NOTE]
> Identified guest facts and notes use the instance SQLite database. The separate generic memory store is `memory.v1.json` for contexts that use app-level memory. Guest deletion is available through `forget_guest`.

## Creating and adding tools

Tools can run locally as Python code or remotely in an MCP-compatible Hugging Face Space. Keep robot, camera, and local-data operations in local tools. A Space is a better fit for shareable, stateless services such as search and external API lookups.

### Local tools

Create one Python module per tool, with the file name matching the tool's unique `name`. See [`idle_do_nothing.py`](src/reachy_mini_conversation_app/tools/idle_do_nothing.py) for a minimal implementation.

Each tool subclasses `Tool` and defines `name`, a model-facing `description`, an object-shaped JSON Schema in `parameters_schema`, and an async `__call__` method. Use `ToolDependencies` for runtime services, and set `needs_response = False` for actions that should not trigger a spoken follow-up. Catch expected operational failures, log them with the module logger, and return `{"error": "..."}` so the conversation can continue.

Restart the app after adding the module. Use Tools → Tool access to enable it for a personality, or add its name to that profile's `default_tools` in `profile.md`. See [External profiles and tools](#external-profiles-and-tools) for external directories and autoload behavior.

### Hugging Face Space tools

To publish a remote tool, create a Gradio Space, expose its API as MCP with `mcp_server=True`, and give each function clear type hints and docstrings. Verify that `https://<space-subdomain>.hf.space/gradio_api/mcp/schema` lists the expected tools before installing the Space.

Use the maintained [weather](https://huggingface.co/spaces/pollen-robotics/reachy-mini-weather-tool), [time](https://huggingface.co/spaces/pollen-robotics/reachy-mini-time-tool), and [search](https://huggingface.co/spaces/pollen-robotics/reachy-mini-search-tool) Spaces as examples. See Gradio's [MCP server guide](https://www.gradio.app/guides/building-mcp-server-with-gradio) for additional publishing guidance and [Installing Hugging Face Space tools](#installing-hugging-face-space-tools) for this app's installation steps.

## Advanced features

Built-in motion content is published as open Hugging Face datasets:

- Emotions: [`pollen-robotics/reachy-mini-emotions-library`](https://huggingface.co/datasets/pollen-robotics/reachy-mini-emotions-library)
- Dances: [`pollen-robotics/reachy-mini-dances-library`](https://huggingface.co/datasets/pollen-robotics/reachy-mini-dances-library)

<details>
<summary>Custom profiles</summary>

Create custom profiles with dedicated instructions and per-profile tool access.

Select and save a startup profile in the UI. The choice is stored in `startup_settings.json`. Before one is saved, `REACHY_MINI_CUSTOM_PROFILE=<name>` can select `profiles/<name>/`; otherwise the app uses `default`.

Every profile directory contains one strict schema-version-1 `profile.md`. TOML metadata is enclosed by `+++`; the remaining Markdown body is the realtime assistant prompt:

```markdown
+++
schema_version = 1
voice = "Aiden"
greeting = "Greet me warmly in one sentence, in character, and vary the wording each time."
hidden = false
default_tools = [
  "dance",
  "camera",
  "sweep_look",
]
+++

## Identity

You are a concise, friendly robot guide.
```

`schema_version`, `default_tools`, and a non-empty Markdown body are required. `voice`, `greeting`, and `hidden` are optional. Set `hidden = true` to omit a profile from the UI. An empty `default_tools` list is valid and inherits nothing.

`default_tools` is the authored baseline. Tools → Tool access stores overrides in instance-local `profile_toolsets.json` without changing bundled profiles. Restoring defaults removes the override. Active-profile changes reconnect the conversation; other changes apply when selected.

Profile directories are data-only. Python tool implementations belong in `src/reachy_mini_conversation_app/tools/`, or in `REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY` for external tools. Each enabled tool ID must resolve to a shared tool, an external tool, or a tool from an installed Hugging Face Space.

See [Creating and adding tools](#creating-and-adding-tools) for the local tool interface and a maintained example.

To manage personalities in the UI:

With `--ui`, Home lists the available profiles and the built-in default:

- Tap a card to apply that personality and start talking.
- Tap "Manage tools" on a saved personality to open its tool access directly.
- Tap "Custom" to create a personality with a name, instructions, and optional greeting. It inherits the default tools, which can be changed under "Manage tools". Managed instances store it at `user_personalities/<name>/profile.md`; standalone runs use `external_content/user_personalities/<name>/profile.md`.

Switching a personality reloads its prompt and effective tools through a quick backend reconnect. Editing `profile.md` directly requires re-selecting the profile or restarting the app.

</details>

<details>
<summary>Locked profile mode</summary>

To create a locked variant of the app that cannot switch profiles, edit `src/reachy_mini_conversation_app/config.py` and set the `LOCKED_PROFILE` constant to the desired profile name:
```python
LOCKED_PROFILE: str | None = "mars_rover"  # Lock to this profile
```
When set, the app ignores saved startup settings, `REACHY_MINI_CUSTOM_PROFILE`, and UI selection. The UI marks the profile as locked and disables editing.

</details>

<a id="external-profiles-and-tools"></a>

<details>
<summary>External profiles and tools</summary>

You can extend the app with profiles/tools stored outside the repository defaults.

- Core profiles are under `profiles/`.
- Core tools are under `src/reachy_mini_conversation_app/tools/`.

Recommended layout:

```text
external_content/
├── external_profiles/
│   └── my_profile/
│       └── profile.md
├── external_tools/
│   └── my_custom_tool.py
├── user_personalities/
│   └── my_custom_profile/
│       └── profile.md
├── installed_tool_spaces.json
└── profile_toolsets.json
```

Environment variables:

Set these values in your `.env` when you want env-driven external profile/tool selection:

```env
# Optional fallback/manual profile selector:
REACHY_MINI_CUSTOM_PROFILE=my_profile
REACHY_MINI_EXTERNAL_PROFILES_DIRECTORY=./external_content/external_profiles
REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY=./external_content/external_tools
# Optional convenience mode:
# AUTOLOAD_EXTERNAL_TOOLS=1
```

Loading rules:

- Profiles: each directory requires a schema-version-1 `profile.md` with explicit `default_tools`; there is no cross-profile fallback.
- Default mode: enabled IDs must resolve to a shared, external, or installed Tool Space tool.
- Autoload: `AUTOLOAD_EXTERNAL_TOOLS=1` adds every valid `*.py` module from `REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY`.
- Web UI: Tools → Tool access enables external modules per profile; it does not upload or edit Python.
- Separation: profile directories contain data only; external Python belongs in `REACHY_MINI_EXTERNAL_TOOLS_DIRECTORY`.
- Tool names: every loaded class needs a unique `Tool.name`; duplicates fail fast.

</details>

<a id="installing-hugging-face-space-tools"></a>

<details>
<summary>Installing Hugging Face Space tools</summary>

You can install MCP-compatible Hugging Face Spaces as remote tool sources for this app. Private Spaces work too, as long as `HF_TOKEN` is set (or you have run `hf auth login`) for an account that can access them. To publish a new Space, follow [Creating and adding tools](#hugging-face-space-tools).

Tools → Tool Spaces installs or refreshes a global source. Its tools then appear under Tools → Tool access for per-profile selection. Removing a Space removes its tools from every profile. Active-profile changes reconnect the conversation; other changes apply when selected.

The app accepts Hugging Face Spaces exposing the standard `/gradio_api/mcp/` endpoint, not arbitrary MCP URLs. Installation discovers the Space's tools and assigns namespaced local IDs, so do not guess or hard-code those IDs beforehand.

```bash
# install + enable in active profile
reachy-mini-conversation-app tool-spaces add <owner/space-name>

# enable in a specific profile
reachy-mini-conversation-app tool-spaces add <owner/space-name> --profile NAME

# install without enabling
reachy-mini-conversation-app tool-spaces add <owner/space-name> --install-only

# list installed spaces
reachy-mini-conversation-app tool-spaces list

# remove an installed space
reachy-mini-conversation-app tool-spaces remove owner/space-name
```

Bundled Pollen Spaces use static specs and are enabled by the default profile. Custom Spaces are validated through the Hugging Face Hub; HF tokens are sent only to private Spaces. Tool metadata is cached in:

- `installed_tool_spaces.json` in the managed app instance directory
- `external_content/installed_tool_spaces.json` in terminal mode

Startup and profile switching read this cache without discovery or MCP probing. Network access occurs only during install, refresh, or remote tool calls. Per-profile access is stored in `profile_toolsets.json` beside the manifest, or under `external_content/` in terminal mode.

Recommended tags for discoverability on Hugging Face:

- `reachy-mini-tool`
- `mcp`

Tags are advisory; installation still requires successful MCP validation.

> [!NOTE]
> Preinstalled Pollen Spaces can be removed like any other (`tool-spaces remove pollen-robotics/reachy-mini-weather-tool`). To restore access, reinstall the Space and restore or update the relevant profile under "Tool access".

</details>

<details>
<summary>Multiple robots on the same subnet</summary>

If you run multiple Reachy Mini daemons on the same network, use:

```bash
reachy-mini-conversation-app --robot-name <name>
```

`<name>` must match the daemon's `--robot-name` value so the app connects to the correct robot.

</details>

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow and [`AGENTS.md`](AGENTS.md) for coding-agent standards.

## License

Apache 2.0

## Personal data snapshot

`data/guest_profiles.sqlite3` is now an empty schema snapshot: face profiles live only in the app's instance
directory on the companion Mac (`cache/reachy-instance/`) and are never committed. An earlier snapshot with one
profile remains in this private repository's history (commit `cf017ab`); purge it with `git filter-repo` before
the repository is ever made public. To restore a snapshot, stop the app, back up the destination database, copy
the snapshot to `guest_profiles.sqlite3` in the instance directory, and restart.

## Research and legacy paths

- `GroupAttention` is the ordinary visual gaze policy. It prioritizes supported speakers and explicit addressees and holds a target during brief face loss. `MultipartyAttentionPolicy` also logs a comparison timeline. Its separate flag allows it to propose the ordinary track preference for a legacy research run.
- `SocialAttentionPolicy` generates shadow proposals in the standard launch. In the dashboard's Turn Toward Voice and Social Group Gaze modes, one selector publishes a target through MovementManager. `SpeechDirectionAdapter` combines acoustic evidence with measured pose and visible bearings. A verified off-camera wake may also publish a bounded turn when its separate gate is enabled. The older one-shot voice path is retained for adapter-disabled research launches with explicit motor authorization. Simulated nods remain proposals.
- `scripts/crowd_sim_server.py`, `simulation.parcs_demo`, `simulation.speech_direction_demo` and `scripts/multiparty_dryrun_probe.py` replay controlled evidence. `scripts/live_parcs_shadow.py` records the running app's evidence for comparison with operator annotations. `research/experiments/active_speaker/` includes the separate LR-ASD experiment. Default Face Insight uses DoA-based observations. Keep these consumers separate from the production media session.
- The parent Haar demonstration and the legacy browser H.264 launch are distinct. The Haar demo can delegate physical tracking to the daemon. The browser H.264 launch keeps this app's movement owner and relays browser frames for CV. Run one app and one WebRTC consumer at a time.

The social-policy role and timing model draws on work by [Oertel et al.](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2021.555913/full), [Furhat's attention model](https://docs.furhat.io/skill-development/reference/users), and [REP-155](https://reps.openrobotics.org/rep-0155/). The simulator and real robot have different evidence and timing. Record speaker handoffs, overlapping speech, passersby, occlusion, and replay vs. live decisions before drawing accuracy conclusions.

## PARCS Lab visitor host

The standard Face Insight launch enables the host. The generic entry point leaves it off unless configured. The host uses the existing Hugging Face realtime session for speech,
turn-taking, context and generation. Its `parcs_lookup` tool ranks a reviewed
local corpus with a weighted inverted index, returns up to three passages with
source URLs, and can return `insufficient_evidence`. The snapshot is maintained
in `parcs/corpus.json` and has no automatic refresh. Sources were reviewed on November 30, 2026. The corpus covers the
[official lab website](https://parcslab.fyi/), [research](https://parcslab.fyi/research/),
[team](https://parcslab.fyi/team/), [news](https://parcslab.fyi/news/) and selected
linked papers. Review feeds and time-sensitive facts before a public visit.

```mermaid
flowchart LR
    K["Official PARCS source snapshot"] --> I["Local index and parcs_lookup"]
    I --> H["Existing HF realtime session"]
    H --> P["Existing console audio player"]
    H --> O["Host controller and interaction orchestrator"]
    P --> O
    E["Existing speaker evidence adapter"] --> O
    O --> S["Existing social-attention policy in shadow"]
    S --> D["Face Insight diagnostics and offline timeline"]
    G["Existing gaze arbitration"] --> M["Existing MovementManager"]
```

`PARCSHostController` owns visit depth, presentation progress, question,
audience, addressee, playback state and bounded conversation history.
`InteractionOrchestrator` consumes the existing VAD, transcript, and player
submission signals. It forwards group and addressee context to the existing
social policy, whose dwell, evidence persistence, deadband and cooldown still
apply. Stale or direction-only evidence cannot link a question to a face.
Barge-in flushes the existing player, discards late audio for the interrupted
response and invalidates its pending social acknowledgement. The new decisions
appear in shadow diagnostics. Existing gaze arbitration remains the sole source
of physical targets.

The standard Face Insight launch exposes **Start PARCS tour** and **Stop PARCS tour**. For generic launches enable `REACHY_MINI_PARCS_HOST=1`. The
existing console JSON-RPC endpoint, method `parcs.control`, with
`{"action":"standard"}` for a standard introduction. Other actions are
`short`, `detailed`, `qa`, `resume`, `close`, and `stop`. The operator sends
these commands. The model gets a read-only retrieval tool and ordinary
conversation context. Dance, sweep, and other direct motion tools are withheld
in host mode.

### Offline visitor replay

From the conversation-app checkout:

```bash
.venv/bin/python -m reachy_mini_conversation_app.simulation.parcs_demo
```

The replay runs the existing crowd simulator without serving a port. It includes
three supported questioners, an interruption, a passerby, a question without
source evidence, resumption, a topic-boundary glance and operator stop. The JSON
records spoken fixtures, cited passages, simulated player events, host state and
shadow gaze decisions and offline adapter selections on one clock.

### Before live activation

Verify that the selected local launch provides the existing mic and speaker
transport. Browser-only `no_media` cannot drive the console speaker. The source
code records first and last buffer submission to the existing SDK player. The SDK
path provides no confirmation of when sound leaves the speaker, so physical
playback completion needs instrumentation and supervised validation before gaze
is synchronized to audible segment boundaries. Test interruption, retrieval
quality, real speaker attribution, operator stop and false-positive tool calls
in an approved shadow session. Physical group gaze requires a separate approval.

## Group gaze adapter and hardware validation

The standard launch keeps physical gaze Off. The dashboard's **Follow Faces** uses `GroupAttention` and the existing calibrated visual controller. Adding **Allow one off-camera “Hey Reachy” turn** keeps that controller and its visible-person behavior. A supported wake for an unseen caller reserves a bounded turn. A fresh face consistent with the wake takes over through the same visual controller. If the caller is already matched, the ordinary visual target stays in control. Unchecking the option restores ordinary face-only tracking.

The off-camera selector can retain a confirmed bearing during a brief pose feedback gap. It normally has 0.6 seconds from wake confirmation to get a fresh measured pose and camera frame. Even during camera recovery, the bearing expires 3.5 seconds after speech starts. A WebRTC reconnect or a recovered SDK control connection invalidates a wake from before the reconnect. After submission, loss of measured feedback still cancels the turn.

**Turn Toward Voice** requires a supported speaker face for ordinary visible gaze. **Social Group Gaze** can also use PARCS arrival or addressee context. These two modes keep group authority even for one or zero tracks. During loss, they hold instead of choosing an unrelated visual target. **Shadow** and **Off** block physical gaze. Shadow records proposals, and Off may still validate a dry-run wake target while attention diagnostics are enabled.

An eligible glance keeps the primary in social state and carries a deadline
to MovementManager. Gestures have priority, the existing STOP MOTION and
barge-in paths invalidate leases, and expired leases stay expired even if
the camera stalls. A glance uses the same head axes and limits and does not
request body assistance. The next fresh observation restores the primary.
The 10-person case is verified with synthetic tracks. Physical detection and
tracking quality at that crowd size depend on framing, lighting and occlusion.

PARCS supplies group or intended-addressee context while audio is being
submitted through the real player. Topic-boundary glances require confirmed
audible completion for physical selection. The simulator provides a simulated
completion signal. Until the live speaker exposes equivalent feedback, those
glances remain shadow-only. Other eligible glances additionally require
`REACHY_MINI_SOCIAL_GLANCES=1`.

After explicit approval, use a supervised session in this order. Start with
glances and offscreen voice turns off, keep the STOP MOTION control in reach,
and review the timeline after each stage.

1. **One person.** Compare startup, ordinary centering, and brief face loss
   to the default-off baseline before introducing anyone else.
2. **Two people.** Establish one partner and check that a silent second face,
   ambient audio and brief occlusion leave the primary stable.
3. **Speaker handoff.** Take turns and verify that sustained evidence causes
   one smooth switch. Include an ambiguous or overlapping turn and verify hold.
4. **Three-person presentation.** Verify group hold and response addressees.
   Test a controlled temporary acknowledgement only after its gate has been
   separately approved and the audible boundary has been instrumented.
5. **Full PARCS visit.** Include follow-up, passerby, unknown question,
   interruption, return to group and operator stop. Compare actual behavior
   against the annotated speech and gaze events before extending to larger groups.

## Read-only voice localization calibration

The wireless daemon reads the ReSpeaker XVF3800's `DOA_VALUE_RADIANS` over USB
on a demand-driven background thread, with a nominal 100 ms wait between
reads in the installed SDK. `GET /api/state/doa` serves its cached angle and
firmware speech bit. The endpoint supplies no hardware sample timestamp or
confidence. Repeated identical replies can be a steady angle or repeated
cache reads. The app's shared REST poller targets 4 Hz between request starts,
with one request in flight and backoff on failure. A sufficiently
short firmware speech pulse can fall between application samples. The
isolated sound dashboard makes separate REST requests to the same cache.
Browser PCM, server VAD, and transcription are independent of the array bit.

The direction history uses local monotonic HTTP receipt time. For Hugging Face
realtime, the app aligns the server VAD audio offsets with monotonic SDK PCM
delivery times for the same turn. VAD event receipt times are the fallback when
that mapping is unavailable. The shadow interval analysis combines a finalized transcript,
a recent closed VAD interval, consistent directions, and near-interval face
bearings. It suppresses a face claim if the head changed orientation between
the measured interval endpoints, the match is ambiguous, or the turn overlaps
assistant speech or known overlapping speech. A stable angle without the
firmware bit can produce a labeled diagnostic candidate. That candidate
does not verify a speaker, change the social policy's primary target, or
authorize motion. Face Insight reports the candidate alongside its current
social target and the raw DoA history. The voice-orient gate continues to
require independent approval and firmware-corroborated interval evidence.

From the conversation-app directory, with an already stationary head:

```bash
.venv/bin/python tools/capture_doa.py --host 192.168.1.141 \
  --condition all --hz 8 --seconds 12 --output /tmp/reachy-doa-calibration.json
```

At each prompt, set up the labeled condition first and press Enter to start
the window. Use the same room, distance (for example one metre), and speaking
volume. Keep the camera and audio setup fixed. Discard any window where the
recorded head pose changes.

1. **Silence:** no human speech or robot playback for the entire window.
2. **Front, left, right:** stand at 0°, 90° left, and 90° right of the head's
   forward direction respectively. Repeat the same two-to-three-second
   phrase in each window, with a pause between repetitions.
3. **Moving:** speak while walking on the same radius from left through
   front to right. Check ordering and lag, rather than using one median.
4. **Robot only:** capture already available, approved robot playback while
   the room stays silent. Skip this condition with a separate `--condition`
   invocation for the other windows if playback is unavailable.
5. Repeat a position with short phrases for the VAD-window coverage check.
   For an additional face-association check, use two visible volunteers at
   approximately ±25° and have them take turns. Ground-truth positions are
   known by the operator.

The report includes valid polls, firmware speech percentage, median and
spread on flagged polls, error from the expected fixed-angle reference,
poll gaps, and short VAD-window coverage when the overlay exposes it.
Firmware sample age is unknown. In the optional legacy browser launch, raw daemon DoA remains available; check VAD and playback separately. The standard SDK launch keeps its microphone and speaker on the SDK connection.

### Speech-directed group gaze preview

Face Insight shows raw microphone angles and a provisional reflected view
(`180° - raw`). The known-position recordings support that direction convention,
while the left-side spread failed calibration. The display is head-relative,
with 90° forward and smaller reflected angles to Reachy's left. The adapter
uses measured pose to compare sound and faces in the robot's kinematic
reference frame. The reference is relative to the robot's neutral base, with
positive yaw to its left. It does not establish an absolute room heading.

Replay from this app directory with
`.venv/bin/python -m reachy_mini_conversation_app.simulation.speech_direction_demo > /tmp/reachy-speech-direction-replay.json`.

For a separately approved shadow launch, use the standard SDK preset with `REACHY_MINI_SUPERVISED_SHADOW=1` and select **Shadow** in Face Insight. On the calibrated unit, set `REACHY_MINI_SPEECH_DIRECTION_REFLECT=1` after confirming the direction convention. Leave the off-camera motor gate closed for stationary validation. The SDK VAD and firmware speech bit are separate evidence.

The wake path accepts supported salutation variants such as “Hey Reachy” and “Hey Richie.” The experimental voice-only mode also accepts a standalone “Hey” when no face is visible and the aligned speech window has fresh corroborating direction evidence. A reliable bearing uses the regular head-only range. Side-only evidence can yield a single 10° step and requires separate evidence before associating a caller. The selector rejects stale camera or head feedback and overlap or self-audio. Physical Follow Voice still requires separate approval and successful measured positioning. Review the hardware evidence in [Run and inspect](#run-and-inspect).

### Diagnose server VAD with submitted PCM

For an approved, supervised diagnostic launch, set
`REACHY_MINI_PCM_DIAGNOSTIC_DIR` to a new private temporary directory created
with `mktemp -d`. Keep it empty until the consenting speaker is alone. Create
the empty `arm` file in that directory, allow two seconds of room tone, then
say the test phrase with pauses between attempts. The app consumes the marker
once and captures up to 12 seconds of successfully submitted 16 kHz mono PCM.
It writes `submitted.wav` and `submitted.json` with private permissions.
The index records local submission and append times, source layout, sample
counts, and client/session identifiers for correlating SDK recovery and VAD
logs. WAV playback concatenates submitted samples, so use the index to see
timing gaps. Append success is a local send, not a server receipt acknowledgment.
Delete the two files immediately after comparing the turns. The running app
also deletes them after five minutes. If the app exits early, remove the
files manually. Capture is disabled unless the directory is configured and
armed.
