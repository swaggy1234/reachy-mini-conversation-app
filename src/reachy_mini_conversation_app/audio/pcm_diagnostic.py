"""One-shot capture of the mono PCM submitted by the realtime handler."""

import os
import json
import stat
import wave
import asyncio
import logging
from typing import BinaryIO, NamedTuple
from pathlib import Path


logger = logging.getLogger(__name__)


class PCMChunk(NamedTuple):
    """Timing and source metadata for one successful append."""

    submitted_at: float
    appended_at: float
    samples: int
    source_shape: tuple[int, ...]
    source_dtype: str
    media_client: int
    realtime_session: int
    stream_sample_end: int | None


class PCMSubmitCapture:
    """Capture at most 12 seconds in an operator-armed private directory."""

    duration_s = 12
    retention_s = 300

    def __init__(self, directory: Path, rate: int) -> None:
        """Require a private, operator-provided diagnostic directory."""
        mode = directory.lstat().st_mode
        if not stat.S_ISDIR(mode) or mode & 0o077:
            raise OSError("PCM diagnostic requires a private, non-symlink directory (0700)")
        self.directory = directory
        self.rate = rate
        self.start: float | None = None
        self.probe_at = 0.0
        self.finished = False
        self.frames: list[tuple[bytes, PCMChunk]] = []
        self.byte_count = 0

    def accepts(self, stamp: float) -> bool:
        """Check the one-shot arm marker before a submission."""
        if self.finished:
            return False
        if self.start is not None:
            return stamp < self.start + self.duration_s
        if stamp < self.probe_at:
            return False
        self.probe_at = stamp + 0.25
        try:
            self.directory.joinpath("arm").unlink()
        except FileNotFoundError:
            return False
        except OSError as exc:
            logger.warning("PCM diagnostic could not consume arm marker: %s", exc)
            self.finished = True
            return False
        self.start = stamp
        asyncio.get_running_loop().call_later(self.duration_s, self.finish)
        logger.info("PCM diagnostic armed at mono=%.6f for %ss", stamp, self.duration_s)
        return True

    def append(self, pcm: bytes, chunk: PCMChunk) -> None:
        """Store a successfully submitted chunk without altering its bytes."""
        if self.finished:
            return
        if self.byte_count + len(pcm) > self.rate * 2 * self.duration_s:
            self.finish()
            return
        self.frames.append((pcm, chunk))
        self.byte_count += len(pcm)

    def finish(self) -> None:
        """Write a single private clip and its timestamp index."""
        if self.finished:
            return
        self.finished = True
        if not self.frames:
            return
        wav_path = self.directory / "submitted.wav"
        index_path = self.directory / "submitted.json"
        created: list[Path] = []
        try:
            with self._open_private(wav_path) as output:
                created.append(wav_path)
                with wave.open(output, "wb") as wav:
                    wav.setparams((1, 2, self.rate, 0, "NONE", "not compressed"))
                    wav.writeframes(b"".join(pcm for pcm, _ in self.frames))
            with self._open_private(index_path) as output:
                created.append(index_path)
                output.write(
                    json.dumps(
                        {
                            "start_mono": self.start,
                            "rate_hz": self.rate,
                            "channel_selection": "channel_0_if_stereo",
                            "chunks": [chunk._asdict() for _, chunk in self.frames],
                        }
                    ).encode("utf-8")
                )
        except OSError as exc:
            logger.warning("Could not save PCM diagnostic: %s", exc)
            self._remove(created)
        else:
            asyncio.get_running_loop().call_later(self.retention_s, self._remove, created)
            logger.info("PCM diagnostic saved %d samples for five minutes", self.byte_count // 2)
        finally:
            self.frames.clear()

    @staticmethod
    def _open_private(path: Path) -> BinaryIO:
        return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")

    @staticmethod
    def _remove(paths: list[Path]) -> None:
        for path in paths:
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Could not remove PCM diagnostic %s: %s", path.name, exc)
