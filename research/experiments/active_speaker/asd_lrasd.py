"""Optional LR-ASD streaming scorer (causal rolling window).

Requires an experiment venv with ``torch`` + ``python_speech_features``.
Uses vendored LR-ASD model code under ``vendor/lrasd`` and weights in ``weights/``.

Training assumptions (from TalkNet / LR-ASD lineage):
  - face crops: 112×112 grayscale
  - audio: 16 kHz mono; MFCC 13-dim with win/step scaled as if video were 25 FPS
  - visual tensor shape: (B, T, 112, 112)
  - audio MFCC length ≈ 4 * T

At production ~5 Hz JPEG, T grows slowly — scores are exploratory, not AVA-grade.
"""

from __future__ import annotations
import sys
import math
import time
import importlib.util
from typing import Any
from pathlib import Path
from collections import deque, defaultdict

import cv2
import numpy as np
from numpy.typing import NDArray


ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor" / "lrasd"
WEIGHT_DEFAULT = ROOT / "weights" / "pretrain_AVA.model"


def torch_available() -> bool:
    """Return whether torch is importable."""
    return importlib.util.find_spec("torch") is not None


class LRASDStreamer:
    """Per-track rolling face crops + shared audio → speaking probability."""

    def __init__(
        self,
        weight_path: Path | None = None,
        *,
        window_frames: int = 25,
        device: str | None = None,
    ) -> None:
        """Load LR-ASD weights and set up per-track face and shared audio buffers."""
        if not torch_available():
            raise RuntimeError("torch not installed — create experiments/active_speaker/.venv")
        import torch

        self.torch = torch
        self.window = max(8, int(window_frames))
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self._faces: dict[int, deque[NDArray[np.uint8]]] = defaultdict(lambda: deque(maxlen=self.window))
        self._audio = deque(maxlen=self.window * 640)  # ~16kHz / 25fps ≈ 640 samples/frame
        self._model = None
        self._fc = None
        self._load(weight_path or WEIGHT_DEFAULT)

    def _load(self, path: Path) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        if str(VENDOR) not in sys.path:
            sys.path.insert(0, str(VENDOR))
        from model.Model import ASD_Model  # type: ignore

        model = ASD_Model()
        fc = nn.Linear(128, 2)
        blob = torch.load(str(path), map_location="cpu")
        model_sd = model.state_dict()
        fc_sd = fc.state_dict()
        loaded_model, loaded_fc = {}, {}
        for k, v in blob.items():
            k2 = k.replace("module.", "")
            if k2.startswith("model."):
                loaded_model[k2[len("model.") :]] = v
            elif k2.startswith("lossAV.FC."):
                loaded_fc[k2[len("lossAV.FC.") :]] = v
        model_sd.update({k: v for k, v in loaded_model.items() if k in model_sd})
        fc_sd.update({k: v for k, v in loaded_fc.items() if k in fc_sd})
        model.load_state_dict(model_sd, strict=False)
        fc.load_state_dict(fc_sd, strict=False)
        model.to(self.device).eval()
        fc.to(self.device).eval()
        self._model = model
        self._fc = fc
        self._F = F

    def push_audio(self, pcm16_mono_16k: NDArray[np.int16]) -> None:
        """Append 16 kHz mono PCM16 samples to the rolling audio buffer."""
        if pcm16_mono_16k.size == 0:
            return
        self._audio.extend(pcm16_mono_16k.astype(np.int16).tolist())

    def push_face(self, track_id: int, frame_bgr: NDArray[np.uint8], box: list[int]) -> None:
        """Crop, grayscale and resize a face box to 112x112 and append it to the track buffer."""
        x, y, w, h = [int(v) for v in box[:4]]
        if w < 8 or h < 8:
            return
        H, W = frame_bgr.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (112, 112))
        self._faces[track_id].append(gray)

    def scores(self) -> tuple[dict[int, float], float]:
        """Return {track_id: P(speaking)} and inference latency ms."""
        t0 = time.perf_counter()
        out: dict[int, float] = {}
        if self._model is None or self._fc is None:
            return out, 0.0
        # Need enough audio for MFCC of length ~4T
        min_t = 8
        for tid, faces in list(self._faces.items()):
            if len(faces) < min_t:
                continue
            T = len(faces)
            need = int(round(T * 640))
            if len(self._audio) < need:
                continue
            audio = np.asarray(list(self._audio)[-need:], dtype=np.int16)
            try:
                score = self._infer_one(np.stack(list(faces), axis=0), audio, T)
            except Exception:
                continue
            out[tid] = score
        return out, (time.perf_counter() - t0) * 1000.0

    def _infer_one(self, faces: NDArray[np.uint8], audio: NDArray[np.int16], T: int) -> float:
        import torch
        import python_speech_features  # type: ignore

        # Scale MFCC windows as TalkNet/LR-ASD: assume nominal 25 FPS timeline.
        fps = 25.0
        mfcc = python_speech_features.mfcc(
            audio.astype(np.float32),
            16000,
            numcep=13,
            winlen=0.025 * 25 / fps,
            winstep=0.010 * 25 / fps,
        )
        max_audio = int(T * 4)
        if mfcc.shape[0] < max_audio:
            pad = max_audio - mfcc.shape[0]
            mfcc = np.pad(mfcc, ((0, pad), (0, 0)), mode="edge")
        mfcc = mfcc[:max_audio]

        visual = torch.from_numpy(faces.astype(np.float32)).unsqueeze(0).to(self.device)
        audio_t = torch.from_numpy(mfcc.astype(np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            a = self._model.forward_audio_frontend(audio_t)
            v = self._model.forward_visual_frontend(visual)
            av = self._model.forward_audio_visual_backend(a, v)
            logits = self._fc(av.squeeze(1) if av.dim() > 2 else av)
            # Last temporal frame probability (causal: no future frames in window).
            probs = self._F.softmax(logits, dim=-1)
            p = float(probs[-1, 1].detach().cpu().item())
        if not math.isfinite(p):
            return 0.0
        return min(1.0, max(0.0, p))


def try_create_lrasd(**kwargs: Any) -> LRASDStreamer | None:
    """Return an LR-ASD streamer, or None if torch, the weights or loading are unavailable."""
    if not torch_available():
        return None
    if not WEIGHT_DEFAULT.is_file():
        return None
    try:
        return LRASDStreamer(**kwargs)
    except Exception:
        return None
