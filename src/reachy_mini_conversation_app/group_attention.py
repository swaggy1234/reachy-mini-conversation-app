"""Sound-to-face association and deliberate group gaze selection."""

import math
import time
import logging
from collections import deque

import numpy as np
import requests

from reachy_mini import ReachyMini


logger = logging.getLogger(__name__)


class SoundDirectionReader:
    """Read microphone direction in world coordinates without commanding motion."""

    def __init__(self, robot: ReachyMini) -> None:
        """Reuse an HTTP connection to the robot's public sound-direction endpoint."""
        self.robot = robot
        self.url = f"http://{robot.client.host}:{robot.client.port}/api/state/doa"
        self.client = requests.Session()
        self.last_error_at = -60.0

    def __call__(self) -> float | None:
        """Return a world yaw only when the microphone reports speech."""
        try:
            response = self.client.get(self.url, timeout=0.3)
            response.raise_for_status()
            reading = response.json()
            if not isinstance(reading, dict) or reading.get("speech_detected") is not True:
                return None
            angle = float(reading["angle"])
            if not math.isfinite(angle):
                return None
            direction = self.robot.get_current_head_pose()[:3, :3] @ np.array([math.sin(angle), math.cos(angle), 0.0])
            return math.atan2(float(direction[1]), float(direction[0]))
        except (requests.RequestException, ValueError, KeyError, TypeError, RuntimeError) as exc:
            now = time.monotonic()
            if now - self.last_error_at >= 30:
                logger.warning("Sound direction unavailable: %s", exc)
                self.last_error_at = now
            return None

    def close(self) -> None:
        """Release the HTTP connection after the polling worker stops."""
        self.client.close()


class GroupAttention:
    """Select an unambiguous speaker or scan visible faces with a dwell period."""

    def __init__(self) -> None:
        """Initialize sound consensus and a left-to-right gaze sequence."""
        self.sound_votes: deque[tuple[float, int]] = deque()
        self.speaker: int | None = None
        self.speaker_at = 0.0
        self.target: int | None = None
        self.target_since = 0.0
        self.direction = 1

    def observe(self, bearings: list[tuple[int, float]], sound_yaw: float | None, now: float) -> int | None:
        """Require repeated, separated direction matches before selecting a face."""
        ranked = (
            sorted(
                (abs(math.atan2(math.sin(yaw - sound_yaw), math.cos(yaw - sound_yaw))), person)
                for person, yaw in bearings
            )
            if sound_yaw is not None
            else []
        )
        if (
            not ranked
            or ranked[0][0] > math.radians(15)
            or (len(ranked) > 1 and ranked[1][0] - ranked[0][0] < math.radians(8))
        ):
            self.sound_votes.clear()
            return None
        person = ranked[0][1]
        self.sound_votes.append((now, person))
        while self.sound_votes and now - self.sound_votes[0][0] > 0.5:
            self.sound_votes.popleft()
        recent = list(self.sound_votes)[-3:]
        if len(recent) == 3 and all(vote == person for _, vote in recent):
            self.speaker, self.speaker_at = person, now
            return person
        return None

    def choose(self, ordered_ids: list[int], now: float, *, responding: bool, speaker: int | None) -> int | None:
        """Follow a speaker, otherwise visit each visible face slowly while addressing the group."""
        if not ordered_ids:
            self.target = None
            return None
        if speaker in ordered_ids:
            self.target = speaker
            self.target_since = now
        elif self.target not in ordered_ids:
            self.target = ordered_ids[0]
            self.target_since = now
        elif responding and len(ordered_ids) > 1 and now - self.target_since >= 3.0:
            index = ordered_ids.index(self.target) + self.direction
            if not 0 <= index < len(ordered_ids):
                self.direction *= -1
                index = ordered_ids.index(self.target) + self.direction
            self.target = ordered_ids[index]
            self.target_since = now
        return self.target
