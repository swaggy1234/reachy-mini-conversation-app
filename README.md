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
- [Configuration](#configuration)
- [Local guest recognition](#local-guest-recognition)
- [Running the app](#running-the-app)
- [LLM tools](#llm-tools-exposed-to-the-assistant)
- [Creating and adding tools](#creating-and-adding-tools)
- [Advanced features](#advanced-features)
- [Contributing](#contributing)
- [License](#license)

## Overview

- Low-latency audio conversation through the Hugging Face realtime backend, using the built-in server or a local endpoint.
- Local face tracking and opt-in returning-guest recognition, with voice matching on the robot.
- Vision is handled by the realtime backend when the `camera` tool is used.
- Layered motion system queues primary moves (dances, emotions, goto poses, breathing) while blending speech-reactive wobble.
- Async tools integrate motion, camera capture, and MCP Tool Spaces. The optional web UI (`--ui`) manages conversations, personalities, tools, and settings.

## Architecture

The app connects the user, AI services, and robot hardware:

<p align="center">
  <img src="docs/assets/conversation_app_arch.svg" alt="Architecture Diagram" width="600"/>
</p>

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

The default setup uses the Hugging Face backend and does not require an API key.

Copy `.env.example` to `.env` when you want to point Hugging Face at your own local endpoint.

| Variable | Description |
|----------|-------------|
| `REALTIME_TRANSCRIPTION_LANGUAGE` | Optional input transcription language for the realtime backend. Defaults to `en`; set to a backend-supported code such as `zh` for Chinese. |
| `HF_REALTIME_CONNECTION_MODE` | Hugging Face connection selector: `deployed` uses the built-in Hugging Face server; `local` uses `HF_REALTIME_WS_URL`. Defaults to `deployed`. |
| `HF_REALTIME_WS_URL` | Direct websocket endpoint for your own Hugging Face backend. Accepts either a base URL like `ws://127.0.0.1:8765/v1` or the full websocket URL `ws://127.0.0.1:8765/v1/realtime`. Used when `HF_REALTIME_CONNECTION_MODE=local`. |
| `HF_TOKEN` | Optional token for Hugging Face access. Local endpoints receive only this explicitly configured token. |
| `REACHY_MINI_APP_TIMEOUT_MINUTES` | Minutes of inactivity before Reachy goes to sleep and the app stops. Defaults to `1440` (one day); set to `0` to disable. |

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

Startup smoothly returns an already-awake head to an upright neutral pose before searching or tracking. The default profile keeps replies in English unless a language change is explicitly requested.

During face tracking, the base gently follows when head yaw relative to the base exceeds 20°, stopping assistance within 8°. The head keeps its world-relative aim while the base moves. Assistance uses the existing speed and acceleration limits and decelerates when face observations expire. These thresholds are comfort tuning values, not hardware limits.

## Multi-person conversations

Run `python run.py --voice --host reachy-mini.local` (or the robot's IP) to enable local voice identification alongside face recognition. The voice extra uses matched Torch/Torchaudio versions and downloads a SpeechBrain speaker model on first use. Normal speech conversation without local speaker recognition still works without `--voice`.

- The camera tracks each visible face separately. Recognized faces recover their own names and memory; unknown faces are labeled Unknown until an attributable self-introduction.
- The microphone's [sound direction](https://huggingface.co/docs/reachy_mini/en/examples/sound_doa) is matched against calibrated face bearings. Three consistent readings and a separation margin are required. Close-together faces, missing microphone direction, and conflicting speakers remain unattributed.
- With `--voice`, an unambiguous self-introduction also links that turn's voice embedding to the face. Each person should face Reachy, speak alone for at least two seconds, and introduce themselves before group testing. If initial group attribution fails, introduce each person alone. Voice matching requires a threshold and a margin over other profiles. Face memory alone does not supply a voice template.
- Speech-turn IDs bind asynchronous memory tools to their original speaker. Delayed voice results cannot label a later turn. Unattributed statements are not silently assigned to the largest face, to the last speaker, or to a name mentioned in a question.
- The conversation receives a labeled roster of recognized visible people and their separate saved facts/recent speech. After Ruby has been identified and shared that she attends Northeastern, another participant can ask where Ruby studies. “The other person” is only unambiguous in a two-person scene.
- The `address_people` tool chooses `speaker`, an exact recognized name, or `group`. Group mode visits visible faces in image order, waits three seconds at each, and reverses at the edges. Incoming speech interrupts group mode. All targets still pass through the existing acceleration/speed-limited head and base controller.

This is best-effort speaker association, not full overlapping-speech diarization. Direction can be unreliable with echoes or closely spaced people; short utterances may not provide enough voice audio. A check for different voices at the beginning/end of long turns rejects some speaker changes, but does not reliably detect simultaneous speech. Ask people to speak one at a time. Gaze targets are limited to currently visible faces, not a persistent map of people outside the camera view. Multi-person physical accuracy must be measured on the robot; passing software tests does not establish recognition accuracy.

Face/voice templates and facts are personal data. New runtime profiles stay in the local instance database unless deliberately exported. The already committed database snapshot does not automatically receive new participants' information.

## Local guest recognition

A single visible person can say **"My name is Sraghvi"**, **"oh my name is Sraghvi"**, or **"I am Sraghvi"** to name and enroll their face. Until then the preview shows `Unknown`. Introductions require an attributable speaker: one unambiguous visible person, or a consistently sound-selected face in the group. They are rejected when the selected person changes during the speech turn. After a brief tracking gap, enrollment compares face embeddings from the start and end of speech before accepting the name. Failed or pending saves are included in conversation context; a spoken greeting alone does not confirm persistence. Duplicate names with a different face are rejected instead of merging two people's history.

Face identity uses [DeepFace](https://github.com/serengil/deepface) ArcFace embeddings. Detection defaults to [Lindevs YOLOv8n-Face](https://github.com/lindevs/yolov8-face) ONNX through OpenCV DNN (`REACHY_MINI_FACE_DETECTOR=yolo`). Weights live under gitignored `cache/reachy-instance/models/faces/` (override with `REACHY_MINI_YOLO_FACE_MODEL`). DeepFace `ssd` remains available as rollback via `deepface_ssd` (or legacy `ssd`). `opencv` and `yunet` are refused. On the YOLO path, frames are padded to a square, run at 640×640, then boxes are NMS'd and mapped back to camera pixels. ArcFace embeddings of an already cropped face still use `detector_backend="skip"`. Models load once. Recognition runs on a worker about every 0.4 seconds and does not command the head; the gaze thread only publishes aims to the existing movement loop. Returning faces need two agreeing matches. ArcFace matching defaults to cosine similarity 0.45 on L2-normalized vectors (stricter than DeepFace's published 0.32), plus a margin over the next candidate. Override with `REACHY_MINI_FACE_SIMILARITY`. Cosine 0.9 is not a "90% match" and will almost never accept a live webcam face. These are conservative starting settings, not a guarantee of recognition accuracy. Older OpenCV SFace vectors stay in the database and are never compared with ArcFace; that person needs to introduce themselves again.

When a speech turn is attributed to an identified person, their completed speech is stored as dated notes (up to 200 per person). The `remember` tool also saves up to 60 concise facts or plans. Each recognized visible participant's labeled facts and latest eight speech notes can enter the group conversation context. Memory writes remain scoped to the attributed speaker. An unrecognized face cannot retrieve a profile from a spoken name alone; group context only includes face-recognized visible attendees. Times such as "an errand at 12:00" are notes, **not scheduled alarms**; date and AM/PM still need clarification. `forget` removes matching facts/notes, and `forget_guest` deletes the person's face, optional voice, and all associated memory.

Local voice matching uses [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) on CPU. With `--voice`, a clear attributable self-introduction links the voice automatically. The legacy explicit phrase **"I consent to save my face and voice as <name>."** remains available through `remember_guest` with one face in view. Without voice identification enabled or existing voice profiles, ordinary face-only introductions do not load the voice model.

Vectors and personal memory are stored in the local `guest_profiles.sqlite3` with owner-only file permissions. New face enrollments store ArcFace vectors tagged with the model name, not image crops. Existing legacy LBPH samples, SFace vectors, and voice profiles are preserved. Legacy faces need a fresh introduction to acquire ArcFace vectors. Raw audio and enrollment crops remain temporary in memory. The identity pipeline does not upload face images or vectors; current-person names and notes are included in the configured conversation backend's context. Existing conversation audio and explicitly requested camera-tool images still use that backend. Recognition is personalization, not authentication.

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

The default profile exposes these tools. Use Tools → Tool access to customize any profile.
Every bundled profile enables `head_tracking` by default; users can still disable it per personality.

On startup, the movement worker begins at the measured robot pose, settles for 0.8 seconds, and performs one slow base sweep left, right, and back. The head keeps its roll, pitch, height, and orientation relative to the base during the sweep. If nobody appears, it stops and holds. Saying **"Hi Reachy"**, **"Hey Reachy"**, or **"Hello Reachy"** requests another sweep through the existing completed-transcription path; this is not an offline wake-word detector. A face entering the camera view can also resume tracking without a new greeting.

The app disables daemon tracking, automatic body-yaw selection, and audio wobbling while it owns movement. Idle breathing is suppressed during tracking/search/hold. The camera worker targets 20 detections per second; the movement owner runs at 60 Hz. These rates intentionally differ. Face observations carry receipt times and the head pose before detection, so projection can compensate for movement during inference. The SDK does not expose the camera exposure timestamp here, so camera/network latency still requires on-robot measurement. Old observations cause smooth deceleration rather than repeated correction from stale pixels. Face recognition runs separately at at most 2.5 Hz and never queues a backlog of frames.

Tracking acquires the largest face and retains its id through brief gaps. It filters angular error and limits angular velocity and acceleration, including braking near angle limits. Dances and explicit moves take priority, with a 0.5-second transition into the gesture; tracking resumes from its last commanded pose and requires a new observation. Speaking alone does not interrupt tracking.

`TrackingSettings` in `head_control.py`, optionally passed to `MovementManager`, contains the tuning values. Defaults: `kp=2.0`, `ki=0.0`, `filter_tau=0.12` seconds, `max_speed=0.6` rad/s, `max_acceleration=1.2` rad/s² per head axis, and a 0.3-second observation timeout. Targets are bounded to ±0.9 radians yaw and ±0.45 radians pitch. Search uses ±0.45-radian base offsets, a maximum base speed of 0.3 rad/s, and 0.6 rad/s² acceleration. The scan ends within the 18-second search budget plus deceleration. Integral action includes anti-windup but is disabled initially. Debug logging reports observation age and commanded angular velocities. Physical smoothness, camera latency, and face-match thresholds still require testing on your robot; explicit gestures are not constrained by these tracking limits.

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
| `sweep_look` | Sweep Reachy's head left, right, and back to center. | Shared tool, enabled by default in the default profile. |
| `remember` | Save a useful fact or plan for the identified person. | One identified face; stored in local person memory. |
| `forget` | Remove a saved memory fact by matching a short query. | Core install only. |
| `volume_control` | Read or change Reachy's speaker or microphone volume. | Core install only. Uses the daemon REST API; setting the speaker volume plays a short confirmation sound. |
| `robot_status` | Read one status topic: `name`, `software` (version, update available), `wifi` (IP address, network), `account` (Hugging Face sign-in), `imu` (which way the head is tilted, motion, temperature), `apps` (installed apps). | Core install only. Uses the daemon REST API. The update check and the Wi-Fi network details are wireless-version only; the IP address is reported on any robot. |
| `pollen_robotics_reachy_mini_search_tool__search_web` | Search the web and return a short list of results. | Preinstalled MCP Space: `pollen-robotics/reachy-mini-search-tool`. |
| `pollen_robotics_reachy_mini_weather_tool__get_weather` | Report today's weather for a place: current conditions, high and low temperature, and rain chance. | Preinstalled MCP Space: `pollen-robotics/reachy-mini-weather-tool`. |
| `pollen_robotics_reachy_mini_time_tool__get_time` | Report the current time for a timezone or the user's local time, or the difference between two timezones. | Preinstalled MCP Space: `pollen-robotics/reachy-mini-time-tool`. |

> [!NOTE]
> `remember`/`forget` facts are stored in `memory.v1.json` inside the app's instance data directory (`~/.local/share/reachy_mini_conversation_app/` by default, or the instance path used by the desktop launcher). `forget` only removes facts matched by query. To reset all remembered facts, delete this file.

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

This private repository includes `data/guest_profiles.sqlite3`, an explicitly requested snapshot of local face profiles, face vectors, saved facts, and conversation notes. It contains personal data and is retained in Git history. Runtime changes do not automatically update this snapshot.

To restore it, stop the app, back up the destination database, and copy the snapshot to `guest_profiles.sqlite3` inside the app's instance directory. The current Mac launcher uses `cache/reachy-instance/`. Restart with that same instance directory. Model downloads and credentials are not part of this snapshot.

## Research social attention (offline and shadow)

```mermaid
flowchart LR
    P["Existing face tracker and identity"] --> E["Existing SpeakerEvidenceAdapter"]
    A["Existing SharedDoAService and speech evidence"] --> E
    A --> V["Existing DoAHistoryBuffer and VoiceAttentionBridge"]
    E --> G["Existing GroupAttention and multiparty policy"]
    G --> M["Existing MovementManager and head_control"]
    V --> O["Existing independent voice-orient gate"]
    O --> M
    E --> S["New social attention policy and scheduler"]
    V --> S
    D["Existing dialogue state and explicit addressee"] --> G
    D --> S
    C["Existing isolated crowd simulator"] --> S
    S --> U["Face Insight diagnostics and simulated timeline"]
```

`attention/social_attention.py` owns transient participant roles, dwell and speaker hysteresis,
glance scheduling, and visual backchannel proposals. `people.py` passes the existing
speaker adapter output, dialogue state and a short-lived copy of approved-to-propose
offscreen voice events to this policy. The shadow receives the latest observation at
most every 200 ms. It does not schedule catch-up ticks. The production gaze selection
and the existing VoiceAttentionBridge motor gate continue through their existing paths.

Enable the diagnostics on a future local startup with
`REACHY_MINI_SOCIAL_ATTENTION_SHADOW=1`. The existing `REACHY_MINI_SOCIAL_ATTENTION`
setting already selects behavior inside GroupAttention. The two shadow-only options,
`REACHY_MINI_SOCIAL_GLANCES=1` and `REACHY_MINI_SOCIAL_BACKCHANNELS=1`, expose additional
proposals. Their defaults are off. The offline simulator enables both to exercise the full
proposal repertoire. The separate, default-off group gaze adapter is described below.

### Research and tuning

- Oertel et al. motivate estimated speaker, attentive participant, side participant, and
  bystander roles, temporal stability and context-dependent visual feedback. Their
  experiment used human-marked feedback opportunities. Here, a quiet turn ending is
  a conservative substitute for a nod proposal. Reachy has no precise eye-gaze
  observations in this policy. [Oertel et al., especially §4.4 and §5.4](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2021.555913/full)
- Furhat separates the conversation partner from a momentary glance and supports
  group attention and head-motion slack. Reachy preserves the partner across glances
  and suppresses glance proposals when fresh bearings are within six degrees. Any
  future physical deadband belongs in the existing motion arbitration path.
  [Furhat users and attention](https://docs.furhat.io/skill-development/reference/users)
- REP-155 motivates treating a face track, persistent identity and voice evidence as
  separate records. This policy keys on transient tracks. Speaker and role inference
  use temporal speech support or explicit address. A visible face can remain a
  bystander. [REP-155](https://reps.openrobotics.org/rep-0155/)

The timings in `SocialConfig` are engineering starting points. Three seconds of primary
dwell and 0.6 seconds of continuous speaker support suppress short competing claims.
An arrival needs 0.8 seconds of visibility, can receive one 0.6-second glance, and shares a
four-second glance cooldown. The one-second loss grace matches the existing face coast.
Participation history expires after 45 seconds. DoA alone cannot assert a speaker,
and overlapping audio depends on upstream ambiguity reporting. Quiet unengaged groups
receive a stable group-orientation proposal without a geometric target.

### Validation before physical activation

1. Replay the existing crowd simulator catalog and `social_arrival_and_occlusion`,
   `social_uncertain_and_offscreen` and `social_single_to_group_reply` scenarios. Review social events alongside the
   simulator's baseline gaze timeline.
2. In a separately approved maintenance window, enable shadow diagnostics and record
   scripted sessions with two, three and five people. Include long turns, overlapping
   speech, bystanders, arrivals, brief occlusion and explicitly addressed replies.
3. Compare primary target continuity, supported-switch latency, mistaken glances,
   face-loss recovery, and missed acknowledgements against annotated observations.
   Verify how often speech evidence is ambiguous before tuning dwell or persistence.
4. Before any physical test, integrate a single motion-owner adapter, connect actual
   completion and cancel signals, and validate angular deadband and existing emergency
   stop behavior offline. Review separate approvals for social turns, glances, nods,
   and offscreen orientation. Start with supervised single-axis trials.

## PARCS Lab visitor host

The default-off host uses the existing Hugging Face realtime session for speech,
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

For a future approved run, opt in with `REACHY_MINI_PARCS_HOST=1`. Use the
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

`REACHY_MINI_SOCIAL_ATTENTION_MOTORS=0` is the default. The opt-in adapter
uses the same calibrated tracking publication as single-person gaze. With
group authority, it offers MovementManager one fresh face aim. GroupAttention
and the older multiparty preference cannot also choose a target for that
publication. A true singleton returns to the original face-centering path.
A temporarily lost primary suppresses other face aims while the existing
controller settles. The adapter accepts neither offscreen turns nor nods.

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
cache reads. The app's shared REST poller defaults to 4 Hz, so a sufficiently
short firmware speech pulse can fall between application samples. The
isolated sound dashboard makes separate REST requests to the same cache.
Browser PCM, server VAD, and transcription are independent of the array bit.

The application history uses local monotonic receipt time and the VAD
event window. The shadow interval analysis combines a finalized transcript,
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
Firmware sample age is unknown. The current local browser-only launch may
lack mic PCM/STT and output playback. The raw daemon capture still works in
that launch. Report missing VAD or playback separately.
