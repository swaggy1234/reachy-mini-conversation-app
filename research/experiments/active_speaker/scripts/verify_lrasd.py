#!/usr/bin/env python3
"""Verify LR-ASD pretrained weights load and score a synchronized clip.

Usage:
  .venv/bin/python scripts/verify_lrasd.py
  .venv/bin/python scripts/verify_lrasd.py --video path/to/clip.mp4

Without --video: synthetic two-face smoke test (model forward only).
With --video: run sliding-window scores on detected faces (OpenCV Haar) + audio track.
"""

from __future__ import annotations
import sys
import time
import argparse
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def smoke_forward() -> None:
    """Run one LR-ASD forward pass on synthetic faces and a tone burst."""
    from asd_lrasd import LRASDStreamer

    eng = LRASDStreamer(window_frames=16)
    # Fake 16 gray faces + ~16*640 PCM samples of silence with a tone burst.
    faces = (np.random.rand(16, 112, 112) * 40 + 80).astype(np.uint8)
    for i, f in enumerate(faces):
        eng.push_face(1, cv2.cvtColor(f, cv2.COLOR_GRAY2BGR), [0, 0, 112, 112])
    sr = 16000
    t = np.arange(16 * 640) / sr
    pcm = (0.05 * np.sin(2 * np.pi * 180 * t) * 32767).astype(np.int16)
    eng.push_audio(pcm)
    scores, ms = eng.scores()
    print(f"smoke scores={scores} infer_ms={ms:.1f} device={eng.device}")


def run_video(path: Path) -> None:
    """Print sliding-window LR-ASD scores for YOLO-detected faces in a video clip."""
    from asd_lrasd import LRASDStreamer

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    # Extract audio via ffmpeg if available.
    wav = path.with_suffix(".asd16k.wav")
    import subprocess

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            str(wav),
        ],
        check=False,
        capture_output=True,
    )
    audio = np.zeros(0, dtype=np.int16)
    if wav.is_file():
        import wave

        with wave.open(str(wav), "rb") as w:
            assert w.getnchannels() == 1 and w.getframerate() == 16000
            audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)

    # Prefer production YOLO face detector (OpenCV 5 removed CascadeClassifier).
    sys.path.insert(0, str(ROOT.parents[1] / "reachy_mini_conversation_app" / "src"))
    from reachy_mini_conversation_app.face_yolo import detect_face_boxes_yolo

    eng = LRASDStreamer(window_frames=25)
    frame_i = 0
    last_print = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = [(x, y, w, h) for x, y, w, h, _c in detect_face_boxes_yolo(frame)]
        dets = sorted(dets, key=lambda b: b[0])
        # Push audio corresponding to this frame timeline.
        a0 = int(frame_i / fps * 16000)
        a1 = int((frame_i + 1) / fps * 16000)
        if a1 <= len(audio):
            eng.push_audio(audio[a0:a1])
        for i, (x, y, w, h) in enumerate(dets[:3], start=1):
            eng.push_face(i, frame, [int(x), int(y), int(w), int(h)])
        scores, ms = eng.scores()
        now = time.time()
        if now - last_print > 0.5:
            print(f"t={frame_i / fps:.2f}s faces={len(dets)} scores={scores} infer_ms={ms:.0f}")
            last_print = now
        frame_i += 1
    cap.release()
    print(f"done frames={frame_i}")


def main() -> int:
    """Run the smoke test and, with ``--video``, score the given clip."""
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, default=None)
    args = p.parse_args()
    print("loading LR-ASD…")
    t0 = time.perf_counter()
    smoke_forward()
    print(f"smoke ok in {time.perf_counter() - t0:.2f}s")
    if args.video:
        run_video(args.video)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
