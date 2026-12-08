"""Timestamped measured head pose from the existing SDK control connection."""

import math
import time
import logging
import threading
from collections import deque
from dataclasses import replace, dataclass
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from reachy_mini.io.protocol import HeadPoseMsg, JointPositionsMsg
from reachy_mini.io.ws_client import WSClient


logger = logging.getLogger(__name__)
HEAD_POSE_MAX_SKEW_S = 0.18


@dataclass(frozen=True)
class MeasuredHeadPose:
    """A measured SDK head pose on the application's monotonic clock."""

    timestamp: float
    matrix: NDArray[np.float64]
    feedback_epoch: float
    body_yaw: float | None = None
    antennas: tuple[float, float] | None = None
    joints_received_at: float | None = None

    @property
    def yaw(self) -> float:
        """Return measured yaw in radians."""
        return math.atan2(float(self.matrix[1, 0]), float(self.matrix[0, 0]))


class HeadPoseFeedback:
    """Keep historical and current measured samples distinct from motor commands."""

    def __init__(self) -> None:
        """Initialize an empty feedback history."""
        self._lock = threading.Lock()
        self._poses: deque[MeasuredHeadPose] = deque(maxlen=256)
        self._epoch = 0.0
        self._motor_epoch = 0.0
        self._last_motor_timestamp: float | None = None

    @property
    def epoch(self) -> float:
        """Return the start of the current uninterrupted feedback epoch."""
        with self._lock:
            return self._epoch

    def observe(
        self,
        timestamp: float,
        pose: NDArray[np.float64] | None,
        *,
        epoch: float | None = None,
        body_yaw: float | None = None,
        antennas: tuple[float, float] | None = None,
        joints_received_at: float | None = None,
    ) -> None:
        """Store a measured pose or advance the epoch after a feedback gap."""
        matrix = None
        if pose is not None and pose.shape == (4, 4) and np.isfinite(pose).all():
            matrix = pose.copy()
            matrix.setflags(write=False)
        gap_log: tuple[str, float] | None = None
        with self._lock:
            if self._poses and epoch is None:
                expiry = self._poses[-1].timestamp + HEAD_POSE_MAX_SKEW_S
                if self._epoch < expiry < timestamp:
                    self._epoch = expiry
                    gap_log = ("pose", timestamp - self._poses[-1].timestamp)
            if matrix is not None:
                if body_yaw is not None and antennas is not None:
                    joints_received_at = timestamp if joints_received_at is None else joints_received_at
                    if self._last_motor_timestamp is not None:
                        expiry = self._last_motor_timestamp + HEAD_POSE_MAX_SKEW_S
                        if expiry < joints_received_at:
                            self._motor_epoch = expiry
                            if gap_log is None:
                                gap_log = ("joints", joints_received_at - self._last_motor_timestamp)
                    self._last_motor_timestamp = joints_received_at
                self._poses.append(
                    MeasuredHeadPose(
                        timestamp,
                        matrix,
                        self._epoch if epoch is None else epoch,
                        body_yaw,
                        antennas,
                        joints_received_at,
                    )
                )
        if gap_log is not None:
            logger.info("SDK %s feedback gap %.0f ms; continuity epoch advanced", gap_log[0], 1000 * gap_log[1])

    def subscribe_sdk(self, client: WSClient) -> Callable[[], None]:
        """Capture measured messages on the existing SDK receive thread.

        SDK 1.11 sends joints before head pose on the same ordered stream. Its
        cache events are level-triggered and can lose one half of a pair when
        cleared by a polling consumer. Consume each joint message at most once.
        """
        dispatch = client._dispatch
        joints: tuple[float, JointPositionsMsg] | None = None

        def receive(message: object) -> None:
            nonlocal joints
            received_at = time.monotonic()
            dispatch(message)
            if isinstance(message, JointPositionsMsg):
                joints = received_at, message
            elif isinstance(message, HeadPoseMsg):
                pair, joints = joints, None
                pose = np.asarray(message.head_pose, dtype=np.float64)
                if pair is not None:
                    joints_at, measurement = pair
                    head = measurement.head_joint_positions
                    antennas = measurement.antennas_joint_positions
                    if (
                        0 <= received_at - joints_at <= HEAD_POSE_MAX_SKEW_S
                        and len(head) == 7
                        and len(antennas) == 2
                        and all(math.isfinite(angle) for angle in (*head, *antennas))
                    ):
                        self.observe(
                            received_at,
                            pose,
                            body_yaw=head[0],
                            antennas=(antennas[0], antennas[1]),
                            joints_received_at=joints_at,
                        )
                        return
                self.observe(received_at, pose)

        client._dispatch = receive

        def unsubscribe() -> None:
            if client._dispatch is receive:
                client._dispatch = dispatch

        return unsubscribe

    def near(self, timestamp: float, *, after: float) -> MeasuredHeadPose | None:
        """Find the nearest pose within the skew limit and the requested observation window."""
        if timestamp <= after:
            return None
        with self._lock:
            poses = tuple(self._poses)
        return min(
            (
                sample
                for sample in poses
                if sample.timestamp > after
                and sample.feedback_epoch <= timestamp
                and abs(sample.timestamp - timestamp) <= HEAD_POSE_MAX_SKEW_S
            ),
            key=lambda sample: abs(sample.timestamp - timestamp),
            default=None,
        )

    def current_yaw(self, epoch: float, now: float) -> float | None:
        """Read fresh measured yaw from the same uninterrupted feedback epoch."""
        sample = self.current_sample(now)
        return sample.yaw if sample is not None and sample.feedback_epoch == epoch else None

    def current_sample(self, now: float) -> MeasuredHeadPose | None:
        """Return a measured sample only while its SDK feedback is fresh."""
        return self.at_frame_receipt(now)

    def current_motor_sample(self, now: float) -> MeasuredHeadPose | None:
        """Return fresh measured head, body and antenna positions for motion control."""
        return self.at_frame_receipt(now, require_joints=True)

    def latest_observation(self) -> tuple[float | None, float]:
        """Return the last receipt timestamp and current continuity epoch for diagnostics."""
        with self._lock:
            return (self._poses[-1].timestamp if self._poses else None, self._epoch)

    def at_frame_receipt(self, timestamp: float, *, require_joints: bool = False) -> MeasuredHeadPose | None:
        """Use the newest measured sample at or before frame receipt in this epoch."""
        with self._lock:
            for sample in reversed(self._poses):
                if sample.timestamp > timestamp:
                    continue
                if require_joints:
                    if sample.joints_received_at is None:
                        continue
                    if not max(self._epoch, self._motor_epoch) < sample.joints_received_at:
                        break
                if (
                    sample.feedback_epoch == self._epoch
                    and sample.timestamp > self._epoch
                    and timestamp - sample.timestamp <= HEAD_POSE_MAX_SKEW_S
                ):
                    if require_joints:
                        assert sample.joints_received_at is not None
                        if timestamp - sample.joints_received_at > HEAD_POSE_MAX_SKEW_S:
                            break
                        return replace(
                            sample,
                            timestamp=sample.joints_received_at,
                            feedback_epoch=max(self._epoch, self._motor_epoch),
                        )
                    return sample
                break
        return None

    def sample(
        self,
        feedback: threading.Event,
        read_pose: Callable[[], NDArray[np.float64]],
        read_joints: Callable[[], tuple[list[float], list[float]]] | None = None,
        joints_received: threading.Event | None = None,
    ) -> None:
        """Sample the SDK cache only after a new head-pose message arrives."""
        feedback.clear()
        if joints_received is not None:
            joints_received.clear()
        wait_started = time.monotonic()
        received = feedback.wait(0.12)
        stamp = time.monotonic()
        pose = None
        body_yaw = None
        antennas = None
        if received and stamp - wait_started <= 0.15:
            try:
                pose = np.asarray(read_pose(), dtype=np.float64)
            except (AssertionError, RuntimeError, OSError, ValueError):
                logger.debug("SDK head pose unavailable", exc_info=True)
        if pose is not None and read_joints is not None and joints_received is not None and joints_received.is_set():
            # The daemon publishes measured joints immediately before the corresponding head pose.
            try:
                head_joints, antenna_joints = read_joints()
                if (
                    len(head_joints) == 7
                    and len(antenna_joints) == 2
                    and all(math.isfinite(value) for value in (*head_joints, *antenna_joints))
                ):
                    body_yaw = float(head_joints[0])
                    antennas = (float(antenna_joints[0]), float(antenna_joints[1]))
            except (AssertionError, RuntimeError, OSError, TypeError, ValueError):
                logger.debug("SDK joints unavailable for movement hold", exc_info=True)
        self.observe(stamp, pose, body_yaw=body_yaw, antennas=antennas)

    def run(
        self,
        stop: threading.Event,
        feedback: threading.Event,
        read_pose: Callable[[], NDArray[np.float64]],
        read_joints: Callable[[], tuple[list[float], list[float]]] | None = None,
        joints_received: threading.Event | None = None,
    ) -> None:
        """Collect measured SDK feedback independently of camera or audio processing."""
        while not stop.is_set():
            self.sample(feedback, read_pose, read_joints, joints_received)
            stop.wait(0.03)


class SdkLinkSupervisor:
    """Reconnect the SDK WebSocket (feedback + commands) after it closes or goes silent.

    SDK 1.11's ``WSClient`` never reconnects: when the socket closes, its receive loop exits silently
    and measured feedback stops for the life of the process. This restores the data link only. Motion
    safety is unchanged: a feedback gap during a turn still latches a motion fault, and a fault still
    needs explicit operator clearance after verified recovery.
    """

    def __init__(self, client: WSClient, *, silence_s: float = 5.0, retry_s: float = 2.0) -> None:
        """Wrap the client's dispatch to timestamp every received message."""
        self._client = client
        self._silence_s = silence_s
        self._retry_s = retry_s
        self._last_message = time.monotonic()
        self._next_attempt = 0.0
        self.reconnects = 0
        dispatch = client._dispatch

        def receive(message: object) -> None:
            self._last_message = time.monotonic()
            dispatch(message)

        client._dispatch = receive

    def run(self, stop: threading.Event) -> None:
        """Check the link twice a second until stopped."""
        while not stop.wait(0.5):
            try:
                self.check(time.monotonic())
            except Exception:
                logger.warning("SDK link supervisor check failed", exc_info=True)

    def check(self, now: float) -> bool:
        """Reconnect if the receive loop died or the stream went silent; return True on reconnect."""
        client = self._client
        if client._stop_event.is_set():
            return False  # Deliberate disconnect.
        thread = client._recv_thread
        alive = thread is not None and thread.is_alive()
        silent_for = now - self._last_message
        if alive and silent_for < self._silence_s:
            return False
        if now < self._next_attempt:
            return False
        self._next_attempt = now + self._retry_s
        logger.warning(
            "SDK WebSocket %s (silent %.1f s); reconnecting feedback/command link",
            "receive loop alive but stalled" if alive else "closed",
            silent_for,
        )
        old = client._ws
        if old is not None and alive:
            try:
                old.close()
            except Exception:
                pass
            if thread is not None:
                thread.join(timeout=1.0)
        import websockets.exceptions
        import websockets.sync.client as ws_sync

        from reachy_mini.io.ws_client import _is_loopback_host

        uri = f"ws://{client.host}:{client.port}/ws/sdk"
        try:
            ws = ws_sync.connect(
                uri,
                compression=None if _is_loopback_host(client.host) else "deflate",
                open_timeout=3.0,
            )
        except (OSError, websockets.exceptions.InvalidHandshake, TimeoutError) as exc:
            logger.warning("SDK WebSocket reconnect failed: %s", exc)
            return False
        client._ws = ws
        client._recv_thread = threading.Thread(target=client._recv_loop, daemon=True, name="sdk-ws-recv")
        client._recv_thread.start()
        client._is_alive = True
        self._last_message = now
        self.reconnects += 1
        logger.warning("SDK WebSocket reconnected (#%d); feedback resumes in a new continuity epoch", self.reconnects)
        return True
