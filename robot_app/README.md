---
title: Face Insight (Reachy Mini)
emoji: 👥
colorFrom: yellow
colorTo: gray
sdk: static
pinned: false
short_description: PARCS social-gaze host; launcher for a companion Mac.
tags:
  - reachy_mini
  - reachy_mini_python_app
---

# Face Insight launcher for Reachy Mini

Robot-side launcher for the PARCS Lab social-gaze host. Pressing **Start** in Reachy Mini Control runs this inert
app on the robot (no motors, no camera, no microphone); the Face Insight agent on the companion Mac sees it and
starts the full application, and this panel opens the Mac's Face Insight dashboard. **Stop** ends both.

A companion Mac is required: face detection and recognition, conversation and the gaze policy run there.
Source, installation and handover notes: see the project repository's `HANDOVER.md`.
