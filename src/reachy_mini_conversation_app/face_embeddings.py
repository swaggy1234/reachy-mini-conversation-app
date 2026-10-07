"""Local face alignment and SFace embeddings using pinned OpenCV models."""

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from huggingface_hub import hf_hub_download


def load_face_detector(model_directory: Path | None = None) -> cv2.FaceDetectorYN:
    """Load the pinned YuNet detector for an independent inference worker."""
    detector_path = hf_hub_download(
        repo_id="opencv/face_detection_yunet",
        filename="face_detection_yunet_2023mar.onnx",
        revision="3cc26e7f1014a5ee5d74a42acee58bafc9d0a310",
        cache_dir=str(model_directory) if model_directory is not None else None,
    )
    return cv2.FaceDetectorYN.create(detector_path, "", (320, 320), score_threshold=0.85)


class FaceEncoder:
    """Load face models only in the identity worker, away from motion control."""

    def __init__(self, model_directory: Path) -> None:
        """Configure the private on-device model cache."""
        self.model_directory = model_directory
        self._detector: cv2.FaceDetectorYN | None = None
        self._recognizer: cv2.FaceRecognizerSF | None = None

    def encode(self, image: NDArray[np.uint8]) -> NDArray[np.float32]:
        """Return a normalized embedding for one clearly visible aligned face."""
        if self._detector is None or self._recognizer is None:
            recognizer_path = hf_hub_download(
                repo_id="opencv/face_recognition_sface",
                filename="face_recognition_sface_2021dec.onnx",
                revision="3d7082438a6e4551e840c9b2bb60b71e8da4b524",
                cache_dir=str(self.model_directory),
            )
            self._detector = load_face_detector(self.model_directory)
            self._recognizer = cv2.FaceRecognizerSF.create(recognizer_path, "")
        if image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("A color face image is required")
        height, width = image.shape[:2]
        scale = 320.0 / max(height, width)
        resized = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
        self._detector.setInputSize((resized.shape[1], resized.shape[0]))
        _, faces = self._detector.detect(resized)
        if faces is None or len(faces) != 1:
            raise ValueError("Look toward the camera with one unobstructed face")
        aligned = self._recognizer.alignCrop(resized, faces[0])
        vector = np.asarray(self._recognizer.feature(aligned), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vector))
        if vector.size != 128 or not np.isfinite(norm) or norm <= 0:
            raise ValueError("The face model returned an invalid embedding")
        return vector / norm
