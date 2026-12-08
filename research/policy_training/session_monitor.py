"""Watch the live policy log: sample count, behaviour mix, and what to do next for the rare behaviours.

Read-only with respect to the app: it only reads the JSONL file the running app writes
(``REACHY_MINI_POLICY_LOG=1`` -> ``~/reachy_policy_logs/policy-YYYYmmdd-HHMMSS.jsonl``) and never talks to the
robot. Each run gets a session id (the log file's stem), and a session folder under
``policy_training/sessions/<id>/`` with:
  manifest.json      session id, source file, first/last timestamps, counts per behaviour, updated live
  corrections.jsonl  the operator's "Bad gaze" rows only, kept apart from the training rows
The original log files are never modified; the session's training rows stay in the app's own file.

Usage:
  policy_training/.venv/bin/python policy_training/session_monitor.py            # follow the newest log
  policy_training/.venv/bin/python policy_training/session_monitor.py --once     # print once and exit
"""

from __future__ import annotations
import os
import glob
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from collections import Counter

import train_policy as tp


CLASSES = [
    "One person",
    "Waiting / listening",
    "Group turn-taking",
    "Co-host: audience",
    "Crowd pan",
    "Holding on a talker",
]
TARGET = 1000  # Frames per behaviour worth aiming for in one session (about a minute of each at ~18 fps).
HOW = {
    "One person": "Stand alone in front of Reachy and talk to it.",
    "Waiting / listening": "Step out of view, or say 'Hey Reachy' from off-camera and stay quiet.",
    "Group turn-taking": "Two or three people stand side by side in view, mostly quiet, for 30 s or more.",
    "Co-host: audience": "Set the gaze mode to Social, stand as co-host and ask Reachy to address the group "
    "(it must be answering to the whole audience) with others in front.",
    "Crowd pan": "Four or more people (or faces spread across the room) in a row; stay quiet so it pans the row.",
    "Holding on a talker": "In a group, one person talks steadily for 2-10 s (at least 1 s of continuous "
    "speech); others stay quiet. Repeat with different talkers and positions.",
}


def newest_log(log_dir: str) -> Path:
    """Return the newest policy log in ``log_dir``, exiting if there is none."""
    files = sorted(glob.glob(os.path.join(os.path.expanduser(log_dir), "policy-*.jsonl")))
    if not files:
        raise SystemExit(f"No policy logs in {log_dir}. Is the app running with REACHY_MINI_POLICY_LOG=1?")
    return Path(files[-1])


class Session:
    """Tail one live policy log and keep its per-behaviour counts, corrections and manifest."""

    def __init__(self, path: Path, out_root: Path) -> None:
        """Open the session output folder and resume the saved correction count."""
        self.path, self.id = path, path.stem
        self.dir = out_root / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.offset, self.counts, self.other = 0, Counter(), Counter()
        self.first = self.last = None
        self.corrections: list[dict] = []
        existing = self.dir / "corrections.jsonl"
        self._seen_corr = existing.read_text().count("\n") if existing.exists() else 0

    def poll(self) -> None:
        """Read newly completed log lines, update counts and corrections, and save."""
        with self.path.open(encoding="utf-8") as handle:
            handle.seek(self.offset)
            chunk = handle.read()
        complete, _, _partial = chunk.rpartition("\n")
        if not complete:
            return
        self.offset += len(complete.encode("utf-8")) + 1
        for line in complete.split("\n"):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            t = row.get("t")
            self.first = t if self.first is None else self.first
            self.last = t or self.last
            if row.get("event"):
                self.corrections.append(row)
                continue
            label = tp.GROUPS.get(row.get("behaviour") or "")
            (self.counts if label else self.other)[label or str(row.get("behaviour"))] += 1
        self._save()

    def _save(self) -> None:
        if len(self.corrections) > self._seen_corr:
            with (self.dir / "corrections.jsonl").open("a", encoding="utf-8") as fh:
                for row in self.corrections[self._seen_corr :]:
                    fh.write(json.dumps(row) + "\n")
            self._seen_corr = len(self.corrections)

        def stamp(t):
            return datetime.fromtimestamp(t).isoformat(timespec="seconds") if t else None

        manifest = {
            "session_id": self.id,
            "source_log": str(self.path),
            "started": stamp(self.first),
            "last_frame": stamp(self.last),
            "labelled_frames": sum(self.counts.values()),
            "per_behaviour": {c: self.counts.get(c, 0) for c in CLASSES},
            "unlabelled_reasons": dict(self.other),
            "bad_gaze_corrections": len(self.corrections),
            "features": len(tp.FEATURES),
        }
        (self.dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    def report(self) -> str:
        """Return a text summary of labelled frames per behaviour and what is still short."""
        total = sum(self.counts.values())
        mins = (self.last - self.first) / 60 if self.first and self.last else 0.0
        lines = [
            f"session {self.id}   {total:,} labelled frames over {mins:.1f} min   "
            f"Bad gaze corrections: {len(self.corrections)}"
        ]
        for c in CLASSES:
            n = self.counts.get(c, 0)
            bar = "#" * min(40, round(40 * n / max(1, total)))
            lines.append(f"  {c:22s} {n:7,d}  {n / max(1, total):6.1%}  {bar}")
        short = sorted((c for c in CLASSES if self.counts.get(c, 0) < TARGET), key=lambda c: self.counts.get(c, 0))
        if short:
            lines.append("Still short (fewest first):")
            lines += [f"  - {c} ({self.counts.get(c, 0)}/{TARGET}): {HOW[c]}" for c in short]
        return "\n".join(lines)


def main() -> None:
    """Monitor the newest (or given) policy log and print progress until stopped."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--logs", default="~/reachy_policy_logs")
    parser.add_argument("--file", help="A specific log file (default: the newest)")
    parser.add_argument("--out", default=str(Path(__file__).parent / "sessions"))
    parser.add_argument("--every", type=float, default=5.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    session = Session(Path(args.file) if args.file else newest_log(args.logs), Path(args.out))
    while True:
        session.poll()
        print(("" if args.once else "\033[2J\033[H") + session.report(), flush=True)
        if args.once:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
