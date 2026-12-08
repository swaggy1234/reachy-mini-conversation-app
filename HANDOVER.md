# Handover: PARCS Lab social-gaze host on Reachy Mini

Sraghvi Anchaliya, PARCS Lab (supervisor: Zhi Tan), December 2026. This is the starting point for the next
researcher. It explains what the system is, how to run it, how it is built, how to reproduce the experiments,
and what is still unsolved.

The project is a fork of Pollen Robotics' [Reachy Mini conversation app](https://github.com/pollen-robotics/reachy_mini_conversation_app)
(Apache 2.0). Everything Pollen wrote keeps its original licence and attribution; the PARCS additions are the
social-gaze host, the Face Insight dashboard, Follow Voice, the policy-learning research in `research/`, and the
Reachy Mini Control integration in `robot_app/` and `companion/`.

## What it does

Reachy Mini Wireless acts as a lab host. It turns body and head toward a "Hey Reachy" caller, including callers
outside the camera view; shares its gaze among several people (one person: face tracking; two or three: turn
taking; four or more: a slow crowd pan; a sustained talker: talker first); recognises enrolled faces; gives a
walk-up tour and answers questions about the lab; and, in co-host mode, addresses a remembered audience while a
human presents. Everything is visible on the Face Insight dashboard (http://127.0.0.1:8765/): face boxes and
names, sound direction, the active gaze behaviour, a live transcript, the face gallery, Bad Gaze corrections, and
the read-only Neural Attention panel.

## Hardware and the companion computer (required)

A companion Mac on the same Wi-Fi network as the robot **is required**. On Reachy Mini Wireless, apps started from
Reachy Mini Control run on the robot's own onboard computer, but this system needs a laptop-class CPU: YOLOv8-face
detection takes about 50-60 ms per frame and InsightFace recognition, the conversation session and the gaze
policy run alongside it. The full application has never been run on the robot's onboard computer, so that is
unsupported. Tested companion: an Apple-silicon MacBook on macOS 13 (the `onnxruntime<1.20` pin in
`pyproject.toml` exists because newer wheels need macOS 14).

The robot therefore runs only a tiny, inert launcher (`robot_app/`): it never commands a motor and never opens
the camera or microphone. The companion Mac runs everything else.

## Ordinary use (no terminal)

1. Power on Reachy Mini, open **Reachy Mini Control** on the companion Mac and connect to the robot.
2. In the app list choose **Face Insight (Reachy Mini)** (`reachy_mini_multi_face_detection`) and press **Start**.
3. The right-hand panel shows "Face Insight is starting on your Mac…" and switches to the dashboard when the app
   is up (about 20-60 s; the first start downloads face models). The robot plays its wake-up move: stand clear.
4. Press **Stop** in Reachy Mini Control to end the session. The agent stops the app (clean SIGINT first) and the
   neural shadow process.

What happens underneath: Control starts the launcher on the robot; the Face Insight agent on the Mac (a per-user
launchd job) polls the robot daemon once a second, sees the launcher running, and starts `start.sh --all-tracking`
and then the read-only neural shadow once the new policy log appears. When the launcher stops, the agent stops both
process groups (SIGINT, then SIGTERM, then SIGKILL). If the robot is unreachable for 60 s the agent also stops.

The **STOP MOTION** button on every dashboard tab stops all motion. A motion fault latches until the operator
verifies the robot and clears it; only a lost connection clears itself after verified recovery.

## Installation (once per companion Mac)

Install outside `~/Desktop`, `~/Documents` and `~/Downloads`: macOS privacy protection blocks launchd jobs from
reading those folders, so an app installed there cannot be started from Reachy Mini Control.

```bash
mkdir -p ~/PARCS && cd ~/PARCS
git clone https://github.com/swaggy1234/reachy-mini-conversation-app.git reachy-face-insight
cd reachy-face-insight && git checkout final-submission && git lfs pull
uv sync                                    # app environment (.venv), Python 3.12 (pinned in .python-version;
                                           # a conda Python breaks the bundled GStreamer)
uv pip install --no-deps insightface==2.1 && uv pip install onnx==1.16.2 scikit-image==0.26.0 scipy==1.18.1 tqdm
                                           # face recognition (not in uv.lock; without it faces are detected
                                           # but never recognised: "No module named 'insightface'")
uv venv research/.venv --python 3.12 && uv pip install -p research/.venv -r research/policy_training/requirements.txt
hf auth login                              # the conversation session uses your Hugging Face login
```

Robot side (once per robot): in Reachy Mini Control install the private space
`sraghvia/reachy-mini-multi-face-detection` (or publish `robot_app/` to your own space and install that; keep
the app name `reachy_mini_multi_face_detection` or change `app_name` in the agent config).

Agent (once per Mac):

```bash
mkdir -p ~/.config/face-insight
cp companion/agent.example.json ~/.config/face-insight/agent.json   # then edit robot_host and the paths
companion/install_agent.sh                 # installs and starts the launchd job; --uninstall removes it
```

Logs: `~/Library/Logs/FaceInsight/{agent,app,shadow}.log`. Per-frame policy logs: `~/reachy_policy_logs/`.

## Moving the companion service to another lab computer

Nothing ties the project to one person's Mac: the robot side is the published launcher, and the companion side is
this repository plus three local items (the agent config, the Hugging Face login and, optionally, the face
database). To move it:

1. On the old Mac, stop the app from Reachy Mini Control, then remove the agent:
   `companion/install_agent.sh --uninstall`.
2. On the new Mac (macOS 13 or later, Apple silicon tested; same Wi-Fi as the robot), follow *Installation*
   above. Log in to Hugging Face with a lab-owned account (`hf auth login`) rather than a personal one, and make
   sure that account can read the robot launcher space (or republish `robot_app/` to a lab space).
3. Copy `~/.config/face-insight/agent.json` from `companion/agent.example.json` and set `robot_host`, `workdir`
   and the three absolute paths to the new clone. `companion/install_agent.sh` then installs the launchd job.
4. Face profiles: by default start with an empty gallery (people re-enrol on first meeting). To carry them over,
   copy `cache/reachy-instance/guest_profiles.sqlite3` with `sqlite3 OLD ".backup NEW"` over an encrypted
   channel, only if the enrolled people agreed, and delete it from the old Mac afterwards. Never commit it.
   Also copy `cache/reachy-instance/models/` (face detection/recognition and speaker models, ~49 MB, no
   personal data); the YOLO face detector is loaded from there and is not fetched automatically.
5. Verify: press Start in Control; `~/Library/Logs/FaceInsight/agent.log` shows the app and the shadow
   starting, the right-hand panel shows the dashboard, and Stop leaves no `run.py` or `shadow_policy.py`
   process (`pgrep -f run.py`).

The agent is a launchd job, so the companion must be a Mac. A Linux companion would need an equivalent systemd
user unit for `companion/face_insight_agent.py` (stdlib only); that has not been built or tested.

Manual launch for development (bypasses Control): `./start.sh --all-tracking [ROBOT_HOST]`. Only one copy may
control the robot; `start_app.py` stops a previous `run.py` before starting.

## Architecture

```
Camera (WebRTC) ─┐   YOLO faces · InsightFace identity · capture-time world bearings
Mic array (DoA) ─┼─► people.py ──► priority-ordered gaze policy ──► MovementManager ──► head + body
Speech-to-text ──┘      │            1 Stop/fault  2 Wake turn  3 Survey  4 Co-host     (sole motor writer:
                        │            5 Talker  6 Group (turns / crowd pan)  7 Individual  limits, fresh feedback,
                        │                                                              faults, STOP)
                        └─► policy_log.py ──► ~/reachy_policy_logs/policy-*.jsonl ──► research/ shadow (read-only)
                                                                                       └► neural_status.json ─► dashboard panel
```

Key files (all under `src/reachy_mini_conversation_app/`):

- `moves.py`: MovementManager, the only component that writes motor targets; Follow Voice trial envelope, pose
  and tilt checks, fault latching, feedback-gap ride-through, the held-height fix for the neck ratchet.
- `people.py`: perception loop, face tracks, world bearings at capture time, gaze-behaviour selection, policy log.
- `attention/`: group framing and crowd pan, survey, presenter (co-host), social attention, voice orientation,
  `policy_mode.py` (rule / shadow; hybrid is refused).
- `parcs/`: the visitor host (state machine, tour, Q&A over a reviewed local corpus, co-host detection).
- `face_preview.py`, `dashboard.py`: the Face Insight dashboard and its APIs.
- `policy_log.py`: per-frame behaviour-cloning rows. Schema 2 rows keep `obs` (known before the decision) apart
  from `teacher` (the rules' outputs, i.e. labels that must never be model inputs). Bad Gaze adds `desired`.
- `robot_app/`: the inert launcher published as a Hugging Face space. `companion/`: the Mac agent.

Safety invariants (do not weaken): MovementManager is the sole motor writer; motion needs fresh measured feedback;
faults latch until operator clearance; STOP is always available; body ±110° software limit (90° when searching
behind); learned models never reach MovementManager (the app environment does not even contain scikit-learn or
PyTorch; the shadow runs in a separate process and only writes a status file the dashboard displays).

## Research: learning the gaze policy

`research/policy_training/` holds the behaviour-cloning work (see `research/README.md` for exact commands).

Final result (frozen, controlled): on 42,312 held-out frames from two 8 December sessions, replayed through the
live shadow code with checksummed logs, v2 features (persistent people memory) raised agreement with the rule
policy from 77.2% to 87.6% (random forest), 75.4% to 85.6% (MLP) and 63.1% to 73.4% (GRU), and lowered GRU
calibration error from 0.142 to 0.083; but v2 predictions switched behaviour 4-8.5 times a minute against 2.01
for the rules. A limited GRU hybrid failed its six pre-registered acceptance criteria on held-out data (it passed
3 of 6), so learned models run only as a read-only shadow. Agreement measures imitation of the rules, not better
gaze: only 7 operator corrections exist and none carries a desired label.

## Data and privacy

Face profiles live only on the companion Mac (`cache/reachy-instance/guest_profiles.sqlite3`) and are never
committed; `data/guest_profiles.sqlite3` in the repo is an empty schema snapshot. Note: an October 2026 commit
(`cf017ab`) in this private repository's history contains an earlier snapshot with one profile (two face vectors,
two facts, eight utterances); purge it with `git filter-repo` before ever making the repository public. Policy
logs contain face-box geometry, track ids, speech-direction estimates and decisions, plus (schema 2) host state
that can include the last question asked; they are kept out of Git. Raw logs used for the final results are
archived locally by the lab (checksums in `research/policy_training/FROZEN_SHA256SUMS`).

## Known limitations and open problems

- Companion Mac required; the robot's onboard computer is not used for perception.
- Sound direction: ~23° systematic offset (learned online from faces), jumpy readings, and no front/back
  distinction (mirror search). Robot audio drops out on busy Wi-Fi.
- Dim light weakens face recognition; chatter in a noisy room can pull the head.
- A wake call during the return to centre is dropped.
- The neck sagged ~1.6 mm per Follow Voice re-arm (commanded height -4.4 → -16.9 mm in one session), because
  each re-arm adopted the measured (load-sagged) height and nothing restored the upright height. Fixed in two
  parts (both regression-tested): re-arms keep the commanded height, and the startup settle's upright neutral
  height (0 mm) is held from launch, with STOP and mode changes returning to it. A head measured more than 6 mm
  below upright after the settle is not forced: it keeps its measured height and the startup log line
  "Startup posture: commanded … measured …" shows the gap to investigate (mechanics, load, calibration).
- Learned policies imitate the rules and are unstable (frequent switching); confidence drifted within a session.
  Next steps: labelled Bad Gaze corrections (the dashboard now records "should have…"), targeted sessions for
  crowds and talkers, visual active-speaker detection (`research/experiments/active_speaker/`), and a visitor
  study comparing rule-based and learned gaze with MovementManager kept as the shield.
- Installing the launcher on the robot also upgrades packages in the robot's shared app environment
  (`/venvs/apps_venv`); the daemon itself is unaffected.

## Tests

`uv run pytest` (1,062 passed, 1 skipped at hand-over). Each robot failure was reproduced as a regression test
before being fixed; tests verify decision logic, not physical behaviour.
