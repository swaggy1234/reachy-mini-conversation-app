#!/usr/bin/env python3
"""Out-of-process Phase-3 dry-run probe against live /overlay.json.

Does NOT restart production, enable REACHY_MINI_MULTIPARTY_ATTENTION, or
command motors. Uses the same SpeakerEvidenceAdapter as the simulator.

One-person checklist (log while performing):
  1 visible speaking · 1 visible silent · move while speaking · move while silent
  · leave frame · speech with no face · background noise · tracking interruptions
"""

from __future__ import annotations
import re
import sys
import json
import time
import argparse
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reachy_mini_conversation_app.multiparty_attention import (  # noqa: E402
    VisiblePerson,
    AttentionDryRunLog,
    MultipartyAttentionPolicy,
)
from reachy_mini_conversation_app.speaker_evidence_adapter import (  # noqa: E402
    DoAFaceClaim,
    AudioObservation,
    VisualObservation,
    SpeakerEvidenceAdapter,
)


def _fetch(url: str, timeout: float = 1.5) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_hud(hud: list[str]) -> dict:
    text = " | ".join(hud or [])
    state = "IDLE"
    m = re.search(r"state=([A-Z_]+)", text)
    if m:
        state = m.group(1)
    gaze = None
    m = re.search(r"gaze=(\d+|-) ", text) or re.search(r"gaze=(\d+|-)$", text)
    if m and m.group(1) != "-":
        gaze = int(m.group(1))
    addressee = None
    m = re.search(r"addressee=(\d+|-)", text)
    if m and m.group(1) != "-":
        addressee = int(m.group(1))
    return {"state": state, "gaze": gaze, "addressee": addressee}


def main() -> int:
    """Poll the overlay for multiparty dry-run decisions and append them to a JSONL file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765/overlay.json")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--hz", type=float, default=5.0)
    parser.add_argument(
        "--out",
        default="/tmp/reachy_attention_dryrun/live_probe_decisions.jsonl",
    )
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    policy = MultipartyAttentionPolicy()
    adapter = SpeakerEvidenceAdapter()
    log = AttentionDryRunLog(export_path=out)
    interval = 1.0 / max(0.5, args.hz)
    end = time.monotonic() + args.seconds
    samples = 0
    empty = 0
    last_ids: tuple[int, ...] = ()
    continuity_breaks = 0
    scenarios: dict[str, int] = {
        "n0": 0,
        "n1": 0,
        "n2": 0,
        "n3plus": 0,
        "speech_active": 0,
        "doa_claim": 0,
        "verified_speaker": 0,
        "unknown": 0,
        "offscreen": 0,
    }

    print(f"dry-run probe → {args.url} for {args.seconds:.0f}s (motors untouched)", flush=True)
    with out.open("a", encoding="utf-8") as fh:
        while time.monotonic() < end:
            t0 = time.monotonic()
            now = time.monotonic()
            try:
                data = _fetch(args.url)
            except Exception as exc:  # noqa: BLE001
                print(f"fetch_error: {exc}", flush=True)
                time.sleep(interval)
                continue

            tracks = [t for t in (data.get("tracks") or []) if t.get("box")]
            if not tracks:
                empty += 1
            asd = data.get("asd") or {}
            mp_overlay = data.get("multiparty") or {}
            hud = _parse_hud(list(data.get("hud") or []))

            people: list[VisiblePerson] = []
            for t in tracks:
                box = t.get("box") or [0, 0, 0, 0]
                area = float(box[2]) * float(box[3]) if len(box) >= 4 else 0.0
                cx = float(box[0] + box[2] / 2.0) if len(box) >= 4 else 0.0
                cy = float(box[1] + box[3] / 2.0) if len(box) >= 4 else 0.0
                people.append(
                    VisiblePerson(
                        track_id=int(t["id"]),
                        center_xy=(cx, cy),
                        box_area=area,
                        identity_name=t.get("name") if t.get("named") else None,
                        observation_age_s=float(data.get("camera_age") or 0.0),
                    )
                )
            ids = tuple(sorted(p.track_id for p in people))
            if last_ids and ids and set(ids) != set(last_ids):
                continuity_breaks += 1
            last_ids = ids or last_ids

            n = len(people)
            scenarios["n0" if n == 0 else "n1" if n == 1 else "n2" if n == 2 else "n3plus"] += 1
            doa_ids = list(asd.get("active_ids") or [])
            speech_held = bool(asd.get("speech_detected_held"))
            speech_raw = bool(asd.get("speech_detected_raw") or asd.get("speech_detected"))
            if speech_held or speech_raw:
                scenarios["speech_active"] += 1
            if doa_ids:
                scenarios["doa_claim"] += 1
            doa_track = int(doa_ids[0]) if doa_ids else None
            state_name = str(asd.get("state") or "unknown_speaker")

            packet = adapter.adapt(
                visual=VisualObservation(
                    people=tuple(people),
                    timestamp_mono=now - float(data.get("camera_age") or 0.0),
                    frame_id=int(data.get("frame_id") or 0) or None,
                ),
                audio=AudioObservation(
                    speech_detected=speech_held or speech_raw,
                    doa_angle_rad=(
                        float(asd["doa_angle"])
                        if asd.get("doa_angle") is not None
                        else (float(asd["doa_calibrated"]) if asd.get("doa_calibrated") is not None else None)
                    ),
                    timestamp_mono=now,
                    source="overlay_asd",
                    ok=True,
                ),
                doa_claim=DoAFaceClaim(
                    track_id=doa_track,
                    confident=bool(doa_track is not None and state_name == "visible_speaker"),
                    scene=state_name,
                    reason=str(asd.get("reason") or ""),
                    active_ids=tuple(int(x) for x in doa_ids),
                ),
                conversation_speech_active=speech_held or speech_raw,
                asd_scores=None,
                now=now,
                allow_asd_verified=False,
            )
            if packet.verified:
                scenarios["verified_speaker"] += 1
            if packet.unknown:
                scenarios["unknown"] += 1
            if packet.offscreen_speech:
                scenarios["offscreen"] += 1

            evidence = packet.to_policy_evidence()
            actual = hud["gaze"]
            if actual is None and mp_overlay.get("actual_gaze_track_id") is not None:
                actual = int(mp_overlay["actual_gaze_track_id"])
            if actual is None:
                for t in tracks:
                    if t.get("gaze") or ("G" in str(t.get("markers") or "")):
                        actual = int(t["id"])
                        break

            state = (
                hud["state"]
                if hud["state"] in {"IDLE", "GREETING", "LISTENING", "THINKING", "SPEAKING", "TURN_YIELDING"}
                else "IDLE"
            )
            decision = policy.decide(
                people=people,
                speaker=evidence,
                conversation_state=state,  # type: ignore[arg-type]
                addressee_id=hud["addressee"],
                previous_gaze_id=actual,
                now=now,
            )
            log.record(
                decision=decision,
                actual_gaze_id=actual,
                people=people,
                observation_latency_ms=float(data.get("camera_age") or 0.0) * 1000.0,
                frame_id=int(data.get("frame_id") or 0),
            )
            row = {
                "t": time.time(),
                "visible_tracks": list(ids),
                "speech_active": packet.speech_active,
                "doa_angle_rad": packet.doa_angle_rad,
                "audio_timestamp_mono": packet.audio_timestamp_mono,
                "face_timestamp_mono": packet.visual_timestamp_mono,
                "av_skew_s": packet.av_skew_s,
                "detected_speaker_id": packet.detected_track_id,
                "evidence_source": packet.source,
                "evidence_confidence": packet.confidence,
                "evidence_verified": packet.verified,
                "evidence_scene": packet.scene,
                "evidence_unknown": packet.unknown,
                "evidence_reason": packet.reason,
                "proposed_gaze": decision.gaze_track_id,
                "actual_gaze": actual,
                "decision_reason": decision.reason,
                "overlay_multiparty_present": bool(mp_overlay),
            }
            fh.write(json.dumps(row) + "\n")
            samples += 1
            if samples % 10 == 1:
                print(
                    f"[{samples}] n={n} ids={ids} speech={packet.speech_active} "
                    f"doa={packet.doa_angle_rad} det={packet.detected_track_id} "
                    f"src={packet.source} verified={packet.verified} "
                    f"proposed={decision.gaze_track_id} why={decision.reason}",
                    flush=True,
                )
            elapsed = time.monotonic() - t0
            time.sleep(max(0.0, interval - elapsed))

    summary = {
        "samples": samples,
        "empty_frames": empty,
        "track_set_changes": continuity_breaks,
        "scenario_counts": scenarios,
        "metrics": log.metrics_snapshot(),
        "note": (
            "DoA / sole-visible never marked verified. "
            "Production motors unchanged; REACHY_MINI_MULTIPARTY_ATTENTION stays 0."
        ),
        "export": str(out),
    }
    summary_path = out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {out} and {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
