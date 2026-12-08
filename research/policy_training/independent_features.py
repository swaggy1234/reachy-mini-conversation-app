"""Teacher-independent features for Reachy Mini's social-attention policy.

Built only from what the robot senses and its own body state, never from the rule policy's decisions:
  camera    face boxes (position, size, freshness, recognised or not)
  memory    people remembered from recent face sightings (re-derived here from face bearings, not the
            teacher's GroupFraming memory)
  audio     sound direction and whether speech evidence is present this frame
  pose      measured head and body yaw (proprioception)
  operator  the operator's settings: gaze mode and whether group gaze is enabled
  history   causal summaries of the last seconds: speech duration and stability, reply activity,
            face-count changes, head motion, time since faces/speech

Excluded (they come out of the teacher): interaction_state, primary_track, speaker_track, survey, acquiring_face,
offscreen, n_remembered, behaviour, target, world_yaw.

``FeatureStream`` is causal: feed rows in time order; each feature uses only the current and earlier rows. The
same class runs offline (training) and online (the shadow process), so there is no train/serve skew.
"""

from __future__ import annotations
import math
from collections import deque


FX_PX, CX_PX, WIDTH_PX = 550.3564, 638.0112, 1280.0  # Reachy Mini camera intrinsics (SDK camera_constants).
MEMORY_S = 30.0  # Remember a face bearing this long.
CLUSTER_RAD = math.radians(8)  # Bearings closer than this are one person.
SPEECH_GAP_S = 0.8  # Gaps shorter than this keep the same stretch of speech.
CAP_S = 30.0
MODES = ["off", "face", "voice", "social", "shadow"]
EVIDENCE = ["none", "vad_direction", "firmware_direction"]

FRAME_FEATURES = (
    [
        "n_visible",
        "n_fresh",
        "n_known",
        "big_area",
        "big_cx",
        "big_cy",
        "spread_cx",
        "centre_offset",
        "speech_now",
        "speech_rel_head",
        "speech_to_nearest_face",
        "responding",
        "head_yaw",
        "body_yaw",
        "neck_yaw",
        "group_enabled",
    ]
    + [f"mode_{m}" for m in MODES]
    + [f"evidence_{e}" for e in EVIDENCE]
)
HISTORY_FEATURES = [
    "mem_people",
    "mem_extent",
    "mem_people_in_view",
    "speech_run_s",
    "since_speech_s",
    "speech_frac_3s",
    "speech_frac_10s",
    "speech_bearing_std_3s",
    "speech_to_mem_person",
    "reply_run_s",
    "since_reply_s",
    "reply_frac_10s",
    "faces_max_5s",
    "faces_mean_5s",
    "since_face_s",
    "since_new_face_s",
    "head_vel",
    "head_range_5s",
    "body_vel",
]
FEATURES = FRAME_FEATURES + HISTORY_FEATURES
FEATURE_VERSION = 2  # 2: PeopleMemory replaces the version-1 bearing clusters (same feature names and order).
ROBOT_MOTION = {"head_vel", "head_range_5s", "body_vel"}


def _num(value: object, default: float = 0.0) -> float:
    return (
        float(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        else default
    )


def _wrap(a: float) -> float:
    return math.remainder(a, math.tau)


def face_bearing(head_yaw: float, cx: float) -> float:
    """Room bearing of a face from the measured head yaw and its image column (left of centre = positive yaw)."""
    return _wrap(head_yaw - math.atan((cx * WIDTH_PX - CX_PX) / FX_PX))


class PeopleMemory:
    """Persistent people in the room from face sightings alone (no teacher memory).

    Each person keeps a smoothed world bearing, the camera track ids seen on them, and who they have appeared
    beside. Association: a known track id first, else the nearest person within MATCH_RAD. Two people are merged
    when their bearings converge, unless they were ever visible side by side in one frame. A person counts only
    after CONFIRM_HITS sightings. Someone who should be in view but has not been seen for GONE_IN_VIEW_S has left;
    anyone unseen for FORGET_S is forgotten. Bearings use the head yaw LAG_S before the row (camera latency) and only
    frames where the head turns slower than STILL_RAD_S, where the bearing estimate is reliable.
    """

    MATCH_RAD = math.radians(15)
    MERGE_RAD = math.radians(10)
    CONFIRM_HITS = 4
    GONE_IN_VIEW_S = 4.0
    FORGET_S = 60.0
    LAG_S = 0.2
    STILL_RAD_S = math.radians(25)
    EDGE_RAD = math.radians(8)  # Margin inside the field of view for "should be visible".

    def __init__(self) -> None:
        """Start with no people, ids or head-yaw history."""
        self.people: list[dict] = []
        self.next_id = 0
        self.heads: deque = deque()  # (t, head_yaw)

    def head_at(self, t: float) -> float:
        """Return the head yaw at time ``t``, interpolated from the recent head history."""
        hs = self.heads
        if not hs:
            return 0.0
        if t <= hs[0][0]:
            return hs[0][1]
        for (t0, h0), (t1, h1) in zip(reversed(list(hs)[:-1]), reversed(list(hs)[1:])):
            if t0 <= t <= t1:
                return h0 + (h1 - h0) * ((t - t0) / max(1e-6, t1 - t0))
        return hs[-1][1]

    def update(self, t: float, head: float, faces: list[dict], capture_head: float | None = None) -> None:
        """Update people from one frame of face sightings, then merge, expire and forget them."""
        self.heads.append((t, head))
        while self.heads and t - self.heads[0][0] > 2.0:
            self.heads.popleft()
        old = next(((tt, h) for tt, h in self.heads if t - tt <= 0.3), self.heads[0])
        speed = abs(_wrap(head - old[1])) / max(1e-3, t - old[0]) if t - old[0] > 0.05 else 0.0
        cam = capture_head if capture_head is not None else self.head_at(t - self.LAG_S)
        fresh = [f for f in faces if f.get("fresh")]
        seen_ids = {f.get("id") for f in faces}
        if speed <= self.STILL_RAD_S:
            matched: list[dict] = []
            for f in sorted(fresh, key=lambda f: _num(f.get("cx"), 0.5)):
                b = face_bearing(cam, _num(f.get("cx"), 0.5))
                person = next((p for p in self.people if f.get("id") in p["ids"] and p not in matched), None)
                if person is None:
                    near = [
                        p for p in self.people if p not in matched and abs(_wrap(p["bearing"] - b)) < self.MATCH_RAD
                    ]
                    person = min(near, key=lambda p: abs(_wrap(p["bearing"] - b)), default=None)
                if person is None:
                    person = {
                        "pid": self.next_id,
                        "bearing": b,
                        "ids": set(),
                        "hits": 0,
                        "first": t,
                        "last": t,
                        "beside": set(),
                    }
                    self.next_id += 1
                    self.people.append(person)
                person["bearing"] = _wrap(person["bearing"] + 0.15 * _wrap(b - person["bearing"]))
                person["ids"].add(f.get("id"))
                person["hits"] += 1
                person["last"] = t
                matched.append(person)
            for p in matched:
                p["beside"] |= {q["pid"] for q in matched if q is not p}
        else:
            for p in self.people:  # Moving head: keep known tracks alive without trusting their bearing.
                if p["ids"] & seen_ids:
                    p["last"] = t
        self._merge()
        half = math.atan(CX_PX / FX_PX) - self.EDGE_RAD
        keep = []
        for p in self.people:
            unseen = t - p["last"]
            in_view = abs(_wrap(p["bearing"] - head)) <= half and speed <= self.STILL_RAD_S
            if (
                unseen > self.FORGET_S
                or (in_view and unseen > self.GONE_IN_VIEW_S)
                or (p["hits"] < self.CONFIRM_HITS and unseen > 2.0)
            ):
                continue
            keep.append(p)
        self.people = keep

    def _merge(self) -> None:
        merged = True
        while merged:
            merged = False
            for i, a in enumerate(self.people):
                for b in self.people[i + 1 :]:
                    if b["pid"] in a["beside"] or abs(_wrap(a["bearing"] - b["bearing"])) >= self.MERGE_RAD:
                        continue
                    keep, drop = (a, b) if a["hits"] >= b["hits"] else (b, a)
                    keep["ids"] |= drop["ids"]
                    keep["hits"] += drop["hits"]
                    keep["last"] = max(keep["last"], drop["last"])
                    keep["beside"] |= drop["beside"]
                    self.people.remove(drop)
                    merged = True
                    break
                if merged:
                    break

    def confirmed(self) -> list[dict]:
        """Return people with at least ``CONFIRM_HITS`` sightings."""
        return [p for p in self.people if p["hits"] >= self.CONFIRM_HITS]


class FeatureStream:
    """Causal feature extractor. version=1: the original 30-s bearing clusters; version=2: PeopleMemory."""

    def __init__(self, version: int = 2) -> None:
        """Select the feature ``version`` and clear all history."""
        self.version = version
        self.reset()

    def reset(self) -> None:
        """Clear all rolling history and memory."""
        self.speech = deque()  # (t, heard, bearing)
        self.reply = deque()  # (t, responding)
        self.faces = deque()  # (t, n_visible)
        self.head = deque()  # (t, head_yaw, body_yaw)
        self.memory: list[list[float]] = []  # [bearing, last_seen] (version 1)
        self.people = PeopleMemory()  # (version 2)
        self.ids: set = set()
        self.speech_since = self.reply_since = None
        self.last_speech = self.last_reply = self.last_face = self.last_new_face = None
        self.prev_t = None

    @staticmethod
    def _trim(q: deque, t: float, keep: float) -> None:
        while q and t - q[0][0] > keep:
            q.popleft()

    def push(self, row: dict) -> list[float]:
        """Return the causal feature vector for one log row, resetting after a gap over 10 s."""
        t = float(row["t"])
        if self.prev_t is not None and t - self.prev_t > 10.0:
            self.reset()  # A gap in the log (app restart, stall): history starts again.
        self.prev_t = t
        faces = row.get("faces") or []
        head, body = _num(row.get("head_yaw")), _num(row.get("body_yaw"))
        fresh = [f for f in faces if f.get("fresh")]
        big = max(faces, key=lambda f: _num(f.get("area")), default=None)
        xs = [_num(f.get("cx"), 0.5) for f in faces]
        bearings = [face_bearing(head, _num(f.get("cx"), 0.5)) for f in fresh]
        speech = row.get("speech_yaw")
        heard = isinstance(speech, (int, float)) and math.isfinite(speech)
        sp = float(speech) if heard else 0.0
        responding = bool(row.get("responding"))

        # ---- memory: remembered people from fresh face bearings.
        if self.version >= 2:
            self.people.update(t, head, faces, row.get("capture_head_yaw"))
            mem = [p["bearing"] for p in self.people.confirmed()]
        else:
            for b in bearings:
                near = min(self.memory, key=lambda m: abs(_wrap(m[0] - b)), default=None)
                if near is not None and abs(_wrap(near[0] - b)) < CLUSTER_RAD:
                    near[0], near[1] = _wrap(near[0] + 0.2 * _wrap(b - near[0])), t
                else:
                    self.memory.append([b, t])
            self.memory = [m for m in self.memory if t - m[1] <= MEMORY_S]
            mem = [m[0] for m in self.memory]
        if mem:
            ref = mem[0]
            rel = [_wrap(b - ref) for b in mem]
            extent = max(rel) - min(rel)
        else:
            extent = 0.0
        half_fov = math.atan(CX_PX / FX_PX)
        in_view = sum(abs(_wrap(b - head)) <= half_fov for b in mem)

        # ---- speech history.
        self.speech.append((t, heard, sp))
        self._trim(self.speech, t, 10.0)
        if heard:
            if self.last_speech is None or t - self.last_speech > SPEECH_GAP_S:
                self.speech_since = t
            self.last_speech = t
        speech_run = (t - self.speech_since) if heard and self.speech_since is not None else 0.0
        recent = [(tt, b) for tt, h, b in self.speech if h and t - tt <= 3.0]
        if len(recent) >= 2:
            s, c = sum(math.sin(b) for _, b in recent), sum(math.cos(b) for _, b in recent)
            r = min(1.0, math.hypot(s, c) / len(recent))
            bearing_std = math.sqrt(max(0.0, -2.0 * math.log(max(r, 1e-6))))
        else:
            bearing_std = 0.0
        frac3 = sum(h for tt, h, _ in self.speech if t - tt <= 3.0) / max(
            1, sum(1 for tt, _, _ in self.speech if t - tt <= 3.0)
        )
        frac10 = sum(h for _, h, _ in self.speech) / max(1, len(self.speech))
        to_face = min((abs(_wrap(sp - b)) for b in bearings), default=math.pi) if heard else math.pi
        to_mem = min((abs(_wrap(sp - b)) for b in mem), default=math.pi) if heard else math.pi

        # ---- reply (the robot's own speech) history.
        self.reply.append((t, responding))
        self._trim(self.reply, t, 10.0)
        if responding:
            if self.last_reply is None or t - self.last_reply > 1.0:
                self.reply_since = t
            self.last_reply = t
        reply_run = (t - self.reply_since) if responding and self.reply_since is not None else 0.0

        # ---- face history.
        self.faces.append((t, len(faces)))
        self._trim(self.faces, t, 5.0)
        if fresh:
            self.last_face = t
        new_ids = {f.get("id") for f in faces} - self.ids
        if new_ids and self.ids:
            self.last_new_face = t
        self.ids |= {f.get("id") for f in faces}

        # ---- robot motion.
        self.head.append((t, head, body))
        self._trim(self.head, t, 5.0)
        old = next(((tt, h, b) for tt, h, b in self.head if t - tt <= 0.5), self.head[0])
        dt = max(1e-3, t - old[0])
        head_vel = abs(_wrap(head - old[1])) / dt if t - old[0] > 0.05 else 0.0
        body_vel = abs(_wrap(body - old[2])) / dt if t - old[0] > 0.05 else 0.0
        hs = [_wrap(h - head) for _, h, _ in self.head]

        def since(last):
            return min(CAP_S, t - last) if last is not None else CAP_S

        frame = (
            [
                len(faces),
                len(fresh),
                sum(bool(f.get("known")) for f in faces),
                _num(big.get("area")) if big else 0.0,
                _num(big.get("cx"), 0.5) if big else 0.5,
                _num(big.get("cy"), 0.5) if big else 0.5,
                (max(xs) - min(xs)) if len(xs) > 1 else 0.0,
                min((abs(x - 0.5) for x in xs), default=0.5),
                float(heard),
                abs(_wrap(sp - head)) if heard else 0.0,
                to_face,
                float(responding),
                head,
                body,
                _wrap(head - body),
                float(bool(row.get("group_enabled"))),
            ]
            + [float(row.get("operator_mode") == m) for m in MODES]
            + [float((row.get("speech_evidence") or "none") == e) for e in EVIDENCE]
        )
        history = [
            len(mem),
            extent,
            in_view,
            speech_run,
            since(self.last_speech),
            frac3,
            frac10,
            bearing_std,
            to_mem,
            reply_run,
            since(self.last_reply),
            sum(r for _, r in self.reply) / max(1, len(self.reply)),
            max(n for _, n in self.faces),
            sum(n for _, n in self.faces) / len(self.faces),
            since(self.last_face),
            since(self.last_new_face),
            head_vel,
            max(hs) - min(hs),
            body_vel,
        ]
        return frame + history
