"""Record Face Insight and local audio events alongside manual speaker labels."""

import sys
import json
import math
import time
import asyncio
import argparse
from queue import SimpleQueue
from select import select
from pathlib import Path
from datetime import datetime
from threading import Event, Thread
from urllib.request import urlopen

import websockets


def read_overlay(url):
    """Fetch and decode the overlay JSON from the preview server."""
    with urlopen(url, timeout=1) as response:
        return json.load(response)


def live_shadow(overlay):
    """Return whether the overlay shows SDK-fed PARCS diagnostics in dry-run shadow mode."""
    attention = overlay.get("multiparty") or {}
    return (
        overlay.get("source") == "sdk_get_frame"
        and attention.get("speech_direction") is not None
        and attention.get("social") is not None
        and attention.get("parcs_host") is not None
        and attention.get("gaze_mode") in {"off", "shadow"}
        and attention.get("dry_run") is True
        and attention.get("group_gaze_enabled") is False
        and attention.get("speech_direction_motors") is False
        and not attention.get("applied")
        and not attention.get("social_actuation")
    )


def observation(overlay, actual, now, frame_still_s):
    """Build one labelled observation row from the overlay's attention diagnostics."""
    asd = overlay.get("asd") or {}
    direction = asd.get("doa") or {}
    attention = overlay["multiparty"]
    raw = direction.get("fresh_angle_rad")
    detected = attention.get("detected_speaker_id")
    proposal = attention["speech_direction"]
    social = attention.get("social") or {}
    social_proposal = attention.get("social_proposal") or {}
    observed_at = attention.get("capture_timestamp_mono") or attention.get("face_timestamp_mono")
    face_age = now - observed_at if observed_at is not None else None
    camera_age = overlay.get("camera_age") or 0.0
    stalled = max(camera_age, frame_still_s) >= 0.5
    fresh = not stalled and face_age is not None and 0 <= face_age <= 0.6
    actual_ids = set(actual) if actual is not None else None

    def agreement(candidate):
        if not fresh:
            return "stale_observation"
        if actual_ids is None:
            return "unlabeled"
        if len(actual_ids) > 1:
            return "overlap_abstention" if candidate is None else "overlap_claim"
        if not actual_ids:
            return "quiet" if candidate is None else "false_speech_claim"
        if candidate is None:
            return "unknown"
        return "match" if candidate in actual_ids else "wrong_track"

    return {
        "frame": overlay.get("frame_id"),
        "camera_age_s": camera_age,
        "frame_still_s": frame_still_s,
        "camera_stalled": stalled,
        "face_tracks": [
            {"id": track["id"], "stale_box": bool(track.get("stale"))} for track in overlay.get("tracks", [])
        ],
        "face_timestamp_mono": observed_at,
        "face_age_s": face_age,
        "face_observation_fresh": fresh,
        "audio_timestamp_mono": attention.get("audio_timestamp_mono"),
        "raw_doa_rad": raw,
        "reflected_doa_rad": math.pi - raw if raw is not None else None,
        "firmware_speech": direction.get("speech_detected", asd.get("speech_detected_raw")),
        "doa_status": direction.get("status"),
        "doa_age_s": direction.get("observation_age_s"),
        "vad_speech": asd.get("vad_speech"),
        "assistant_speaking": asd.get("assistant_speaking"),
        "ground_truth": actual,
        "detected": detected,
        "detector_confidence": attention.get("evidence_confidence"),
        "detector_reason": attention.get("evidence_reason"),
        "detector_agreement": agreement(detected),
        "direction": proposal,
        "direction_agreement": agreement(proposal.get("track_id")),
        "proposed_gaze": social_proposal.get("target"),
        "proposed_aim_px": attention.get("social_aim_px"),
        "audio_orientation_yaw_rad": attention.get("audio_orientation_yaw_rad"),
        "interaction_state": attention.get("interaction_state"),
        "wake_seek_reason": attention.get("wake_seek_reason"),
        "gaze_reason": social_proposal.get("reason"),
        "social_reason": social.get("reason"),
        "social_mode": social.get("mode"),
        "host": attention.get("parcs_host"),
    }


async def monitor_audio(url, stop, queue):
    """Observe the existing RPC socket events without opening another media peer."""
    levels = set()

    def record(kind, **payload):
        queue.put((kind, {"audio_event_mono": time.monotonic(), **payload}))

    try:
        async with websockets.connect(url, open_timeout=3, close_timeout=1) as socket:
            record("audio_observer_connected")
            while not stop.is_set():
                try:
                    message = json.loads(await asyncio.wait_for(socket.recv(), timeout=0.25))
                except asyncio.TimeoutError:
                    continue
                method = message.get("method")
                params = message.get("params") or {}
                if method == "conversation.activity":
                    reason = params.get("reason")
                    if reason == "user_speech_started":
                        levels.discard("user")
                    if reason == "response_created":
                        levels.discard("assistant")
                    if reason != "assistant_audio_delta":
                        record("audio_activity", reason=reason)
                elif method == "conversation.transcript" and params.get("final"):
                    record("final_transcript", role=params.get("role"), text=params.get("text"))
                elif method == "conversation.level":
                    role = params.get("role")
                    if params.get("rms", 0) > 0 and role not in levels:
                        levels.add(role)
                        record("nonzero_audio_level", role=role, scaled_rms=params["rms"])
    except (OSError, TimeoutError, websockets.WebSocketException, ValueError) as error:
        record("audio_observer_error", reason=str(error))


def main():
    """Record live PARCS shadow observations with operator labels to a JSONL file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765/overlay.json")
    parser.add_argument("--rpc-url", default="ws://127.0.0.1:7860/rpc")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not live_shadow(read_overlay(args.url)):
        parser.exit(1, "Expected SDK-fed PARCS shadow diagnostics with Head tracking Off. The tour can be idle.\n")

    print("Enter track IDs (1 or 1,2), quiet, uncertain, heard, mark TEXT, or quit.", flush=True)
    label = None
    events = SimpleQueue()
    stop = Event()
    observer = Thread(target=asyncio.run, args=(monitor_audio(args.rpc_url, stop, events),), daemon=True)
    with args.out.open("x") as output:

        def write(kind, **payload):
            output.write(
                json.dumps(
                    {
                        "event": kind,
                        "operator_mono": time.monotonic(),
                        "wall_time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                        **payload,
                    }
                )
                + "\n"
            )
            output.flush()

        def drain_audio():
            while not events.empty():
                kind, payload = events.get()
                write(kind, **payload)

        previous = None
        last_frame = None
        last_frame_change = time.monotonic()
        observer.start()
        try:
            while True:
                drain_audio()
                if select([sys.stdin], [], [], 0.1)[0]:
                    line = sys.stdin.readline().strip()
                    command = line.lower()
                    if not command or command == "quit":
                        break
                    if command == "heard":
                        write("physical_audibility_confirmed")
                    elif command.startswith("mark "):
                        write("operator_note", text=line[5:].strip())
                    else:
                        try:
                            label = (
                                None
                                if command == "uncertain"
                                else []
                                if command == "quiet"
                                else [int(track.strip()) for track in command.split(",")]
                            )
                        except ValueError:
                            print("Use track IDs, quiet, uncertain, heard, mark TEXT, or quit.", flush=True)
                            continue
                        write("ground_truth", track_ids=label)
                try:
                    overlay = read_overlay(args.url)
                except (OSError, ValueError) as error:
                    write("read_error", reason=str(error))
                    continue
                if not live_shadow(overlay):
                    write("capture_stopped", reason="SDK PARCS shadow diagnostics or tracking-off setting changed")
                    break
                now = time.monotonic()
                if overlay.get("frame_id") != last_frame:
                    last_frame = overlay.get("frame_id")
                    last_frame_change = now
                row = observation(overlay, label, now, now - last_frame_change)
                if previous is not None:
                    if row["camera_stalled"] != previous["camera_stalled"]:
                        write("camera_stall" if row["camera_stalled"] else "camera_resumed", frame=row["frame"])
                    if row["detected"] != previous["detected"]:
                        write("detected_handoff", previous=previous["detected"], current=row["detected"])
                    if row["direction"].get("track_id") != previous["direction"].get("track_id"):
                        write(
                            "direction_handoff",
                            previous=previous["direction"].get("track_id"),
                            current=row["direction"].get("track_id"),
                        )
                    stamp = row["host"].get("last_interruption_mono")
                    if stamp is not None and stamp != previous["host"].get("last_interruption_mono"):
                        write("interruption", host_mono=stamp)
                write("sample", **row)
                previous = row
        finally:
            stop.set()
            observer.join(timeout=5)
            drain_audio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
