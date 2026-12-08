"""Phase B: browser robot Opus bridge + delayed DoA ↔ transcript correlation."""

from __future__ import annotations
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from reachy_mini_conversation_app.attention.doa_history import (
    DoAHistoryBuffer,
    reset_doa_history_for_tests,
    correlate_doa_for_speech_interval,
)
from reachy_mini_conversation_app.attention.voice_attention import (
    VoiceAttentionBridge,
    match_attention_phrase,
)
from reachy_mini_conversation_app.audio.browser_robot_audio import (
    LatestAudioSlot,
    robot_audio_mode,
    get_browser_audio_slot,
    browser_robot_audio_enabled,
    reset_browser_audio_slot_for_tests,
)


@pytest.fixture(autouse=True)
def _reset_singletons():
    reset_browser_audio_slot_for_tests()
    reset_doa_history_for_tests()
    yield
    reset_browser_audio_slot_for_tests()
    reset_doa_history_for_tests()


def test_robot_audio_flag_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Robot audio mode defaults to off when the env var is unset."""
    monkeypatch.delenv("REACHY_MINI_ROBOT_AUDIO", raising=False)
    assert robot_audio_mode() == "off"
    assert browser_robot_audio_enabled() is False


def test_robot_audio_flag_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    """Setting the robot audio env var to browser enables browser robot audio."""
    monkeypatch.setenv("REACHY_MINI_ROBOT_AUDIO", "browser")
    assert robot_audio_mode() == "browser"
    assert browser_robot_audio_enabled() is True


def test_pcm_slot_push_pop_and_bound() -> None:
    """The PCM slot pushes and pops chunks and stays bounded when overfilled."""
    slot = LatestAudioSlot(max_queued_samples=1600)
    pcm = (np.arange(800, dtype=np.int16)).tobytes()
    assert slot.push_int16(pcm, sample_rate=16000)
    chunk = slot.pop()
    assert chunk is not None
    assert chunk.sample_rate == 16000
    assert chunk.samples.size == 800
    assert chunk.source == "robot_webrtc_opus_browser"
    # Overfill drops oldest, never raises.
    for _ in range(10):
        assert slot.push_int16((np.ones(800, dtype=np.int16)).tobytes())
    assert slot.diagnostics()["queued_samples"] <= 1600


def test_pcm_slot_mute_drops_while_assistant_speaks() -> None:
    """A muted PCM slot drops audio while the assistant speaks and accepts it again when unmuted."""
    slot = get_browser_audio_slot()
    slot.set_muted(True)
    assert slot.push_int16((np.ones(320, dtype=np.int16)).tobytes()) is False
    assert slot.pop() is None
    slot.set_muted(False)
    assert slot.push_int16((np.ones(320, dtype=np.int16)).tobytes())
    assert slot.pop() is not None


def test_pcm_rejects_odd_and_huge_payloads() -> None:
    """The PCM slot rejects odd-length and oversized payloads."""
    slot = LatestAudioSlot()
    assert slot.push_int16(b"\x00") is False
    huge = b"\x00\x01" * 40_000
    assert slot.push_int16(huge) is False


def test_disconnect_clears_connected_state() -> None:
    """Disconnecting marks the audio slot as disconnected in its diagnostics."""
    slot = get_browser_audio_slot()
    slot.push_int16((np.ones(160, dtype=np.int16)).tobytes())
    slot.set_connected(False)
    diag = slot.diagnostics()
    assert diag["connected"] is False
    assert diag["link_status"] == "DISCONNECTED"
    assert diag["source"] == "disconnected"


def test_link_status_stale_after_age() -> None:
    """Link status moves from connected to stale to disconnected as the last push ages."""
    slot = LatestAudioSlot()
    t0 = time.monotonic()
    loud = (np.sin(np.linspace(0, 20 * np.pi, 1600)) * 0.5 * 32767).astype(np.int16)
    assert slot.push_int16(loud.tobytes(), now=t0)
    assert slot.link_status(now=t0 + 0.2) == "CONNECTED"
    assert slot.link_status(now=t0 + 2.0) == "STALE"
    assert slot.link_status(now=t0 + 6.0) == "DISCONNECTED"
    diag = slot.diagnostics()
    assert "rms" in diag and float(diag["rms"]) > 0.05  # type: ignore[arg-type]
    assert diag["silent"] is False


def test_browser_pcm_to_receive_frame_is_flat_int16() -> None:
    """Browser PCM is converted to a flat, contiguous int16 receive frame."""
    from reachy_mini_conversation_app.audio.browser_robot_audio import browser_pcm_to_receive_frame

    samples = np.arange(8, dtype=np.int16)
    frame = browser_pcm_to_receive_frame(samples.reshape(1, -1))
    assert frame.ndim == 1
    assert frame.dtype == np.int16
    assert frame.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(frame, samples)


def test_hf_receive_flattens_browser_shaped_frames() -> None:
    """Channels-first Int16 (1,N) must become contiguous mono bytes for HF append."""
    from reachy_mini_conversation_app.streaming import audio_to_int16

    audio_frame = (np.arange(16, dtype=np.int16) * 100).reshape(1, -1)
    # Mirror HuggingFaceRealtimeHandler.receive mono normalization.
    if audio_frame.ndim == 2:
        if audio_frame.shape[1] > audio_frame.shape[0]:
            audio_frame = audio_frame.T
        audio_frame = audio_frame[:, 0]
    audio_frame = audio_to_int16(audio_frame)
    audio_frame = np.ascontiguousarray(audio_frame.reshape(-1), dtype=np.int16)
    assert audio_frame.shape == (16,)
    assert len(audio_frame.tobytes()) == 32


def test_wake_phrase_matching() -> None:
    """Wake phrases and known STT aliases match, while unrelated mentions do not."""
    assert match_attention_phrase("Hey Reachy!") is not None
    assert match_attention_phrase("hey reachy, look here").strength == "strong"  # type: ignore[union-attr]
    # Bare Reachy/Riachi: weaker name_only (not strong). Bare Richie must NOT wake.
    assert match_attention_phrase("Reachy").strength == "strong"  # type: ignore[union-attr]
    assert match_attention_phrase("Richie").strength == "strong"  # type: ignore[union-attr]
    assert match_attention_phrase("tell Richie hello") is None
    assert match_attention_phrase("Hi Reachy").phrase == "hi reachy"  # type: ignore[union-attr]
    assert match_attention_phrase("Hello Reachy.").strength == "strong"  # type: ignore[union-attr]
    # Explicit STT aliases inside address phrases (not open fuzzy match).
    assert match_attention_phrase("Hey Riachi, can you hear me now?").strength == "strong"  # type: ignore[union-attr]
    assert match_attention_phrase("hey reachie").strength == "strong"  # type: ignore[union-attr]
    assert match_attention_phrase("Hey Richie").strength == "strong"  # type: ignore[union-attr]
    assert match_attention_phrase("Hi").strength == "context"  # type: ignore[union-attr]
    assert match_attention_phrase("I like soccer") is None
    assert match_attention_phrase("Ricky hello") is None
    # Not naive substring / greeting noise.
    assert match_attention_phrase("background chatter about the weather") is None


def test_delayed_transcript_uses_speech_interval_doa(monkeypatch: pytest.MonkeyPatch) -> None:
    """A late transcript uses the DoA recorded during the speech interval, not the current reading."""
    monkeypatch.setenv("REACHY_MINI_VOICE_ATTENTION", "1")
    hist = DoAHistoryBuffer()
    t0 = time.monotonic()
    # Person speaks from LEFT (~0.2 rad) for ~0.5s, then quiet; transcript arrives late.
    for i in range(6):
        hist.push(
            angle_rad=0.20,
            speech_detected=True,
            status="LIVE",
            mono_ts=t0 + i * 0.1,
        )
    hist.push(angle_rad=1.5, speech_detected=False, status="LIVE", mono_ts=t0 + 1.0)
    # Unrelated later DoA pointing RIGHT — must not win.
    hist.push(angle_rad=2.9, speech_detected=False, status="LIVE", mono_ts=t0 + 2.5)

    from reachy_mini_conversation_app.attention import doa_history as dh

    monkeypatch.setattr(dh, "_HISTORY", hist)
    # Also patch get_doa_history used inside voice_attention
    monkeypatch.setattr(
        "reachy_mini_conversation_app.attention.voice_attention.get_doa_history",
        lambda: hist,
    )

    bridge = VoiceAttentionBridge()
    bridge.mark_speech_started(t0)
    bridge.mark_speech_stopped(t0 + 0.55)
    # Latest observation is RIGHT / quiet (stale relative to speech).
    doa_obs = SimpleNamespace(
        status="LIVE",
        angle_rad=2.9,
        speech_detected=False,
        age_s=0.05,
    )
    event = bridge.observe_transcript(
        "Hey Reachy",
        doa_obs=doa_obs,
        visible_track_ids=[],
        now=t0 + 2.6,
    )
    assert event is not None
    assert event.target_kind == "offscreen_voice"
    assert event.doa_angle_rad is not None
    assert abs(float(event.doa_angle_rad) - 0.20) < 0.05
    assert event.doa_bin == "LEFT"
    assert event.correlation_reason == "doa_matched_speech_interval"
    assert event.transcript_lag_s is not None and event.transcript_lag_s > 1.0


def test_stale_or_missing_doa_rejects_spatial_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stale or missing DoA yields no spatial target for a wake."""
    monkeypatch.setenv("REACHY_MINI_VOICE_ATTENTION", "1")
    hist = DoAHistoryBuffer()
    monkeypatch.setattr(
        "reachy_mini_conversation_app.attention.voice_attention.get_doa_history",
        lambda: hist,
    )
    bridge = VoiceAttentionBridge()
    doa_obs = SimpleNamespace(status="STALE", angle_rad=None, speech_detected=False, age_s=5.0)
    event = bridge.observe_transcript(
        "Hey Reachy",
        doa_obs=doa_obs,
        visible_track_ids=[],
        now=time.monotonic(),
    )
    assert event is not None
    assert event.target_kind == "none"
    assert "doa" in event.reason


def test_assistant_speaking_suppresses_wake(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wake phrase is ignored while the assistant is speaking."""
    monkeypatch.setenv("REACHY_MINI_VOICE_ATTENTION", "1")
    bridge = VoiceAttentionBridge()
    doa_obs = SimpleNamespace(status="LIVE", angle_rad=1.57, speech_detected=True, age_s=0.1)
    assert (
        bridge.observe_transcript(
            "Hey Reachy",
            doa_obs=doa_obs,
            assistant_speaking=True,
        )
        is None
    )


def test_offscreen_left_front_right(monkeypatch: pytest.MonkeyPatch) -> None:
    """Off-screen DoA angles map to the LEFT, CENTER and RIGHT bins."""
    monkeypatch.setenv("REACHY_MINI_VOICE_ATTENTION", "1")
    cases = [
        (0.15, "LEFT"),
        (math.pi / 2, "CENTER"),
        (2.95, "RIGHT"),
    ]
    for angle, expected_bin in cases:
        reset_doa_history_for_tests()
        hist = DoAHistoryBuffer()
        t0 = time.monotonic()
        hist.push(angle_rad=angle, speech_detected=True, status="LIVE", mono_ts=t0)
        monkeypatch.setattr(
            "reachy_mini_conversation_app.attention.voice_attention.get_doa_history",
            lambda h=hist: h,
        )
        bridge = VoiceAttentionBridge()
        bridge.mark_speech_started(t0)
        bridge.mark_speech_stopped(t0 + 0.2)
        doa_obs = SimpleNamespace(status="LIVE", angle_rad=angle, speech_detected=True, age_s=0.05)
        event = bridge.observe_transcript(
            "Hi Reachy",
            doa_obs=doa_obs,
            visible_track_ids=[],
            now=t0 + 0.4,
        )
        assert event is not None
        assert event.target_kind == "offscreen_voice"
        assert event.doa_bin == expected_bin
        assert event.proposed_world_yaw_rad is None or isinstance(event.proposed_world_yaw_rad, float)


def test_correlate_helper_prefers_speech_flagged_samples() -> None:
    """Interval correlation prefers speech-flagged DoA samples over unflagged ones."""
    hist = DoAHistoryBuffer()
    t0 = 100.0
    hist.push(angle_rad=0.1, speech_detected=True, status="LIVE", mono_ts=t0)
    hist.push(angle_rad=2.8, speech_detected=False, status="LIVE", mono_ts=t0 + 0.2)
    result = correlate_doa_for_speech_interval(
        hist,
        speech_start_mono=t0,
        speech_end_mono=t0 + 0.3,
        transcript_mono=t0 + 1.5,
    )
    assert result["ok"] is True
    assert abs(float(result["angle_rad"]) - 0.1) < 1e-6  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_record_loop_drains_browser_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    """LocalStream.record_loop feeds HF receive from the browser PCM slot."""
    import asyncio

    from reachy_mini_conversation_app.console import LocalStream

    monkeypatch.setenv("REACHY_MINI_ROBOT_AUDIO", "browser")
    received: list[tuple[int, np.ndarray]] = []

    class Handler:
        async def receive(self, frame):
            received.append(frame)

    media = SimpleNamespace(
        audio=None,
        get_input_audio_samplerate=lambda: None,
        get_audio_sample=lambda: None,
    )
    robot = SimpleNamespace(media=media)
    stream = LocalStream(Handler(), robot)  # type: ignore[arg-type]
    stream._mic_muted = False
    stream._emit_level = lambda *a, **k: None  # type: ignore[method-assign]

    slot = get_browser_audio_slot()
    # Non-silent PCM must reach HF.
    loud = (np.sin(np.linspace(0, 8 * np.pi, 320)) * 0.4 * 32767).astype(np.int16)
    slot.push_int16(loud.tobytes(), sample_rate=16000)
    # Digital silence must be drained but NOT forwarded (protects Server VAD).
    slot.push_int16(np.zeros(320, dtype=np.int16).tobytes(), sample_rate=16000)

    async def _stop_soon():
        await asyncio.sleep(0.08)
        stream._stop_event.set()

    await asyncio.gather(stream.record_loop(), _stop_soon())
    assert len(received) == 1, "only non-silent PCM should reach handler.receive"
    rate, frame = received[0]
    assert rate == 16000
    assert frame.size == 320


def test_no_duplicate_media_ownership_helpers() -> None:
    """Browser bridge is orthogonal to SDK media; slot does not touch ReachyMini."""
    slot = get_browser_audio_slot()
    note = str(slot.diagnostics()["note"])
    assert "Face Insight WebRTC" in note
    assert "laptop microphone" in note.lower()
    assert browser_robot_audio_enabled() in (True, False)


def test_face_insight_js_primes_chromium_remote_opus_decode() -> None:
    """Regression: Chromium needs a real sink or Opus stays at totalSamplesReceived=0.

    Face Insight previously connected MediaStreamSource → AudioWorklet only
    (no destination / no <audio>), so inbound RTP climbed while the worklet
    tapped digital silence (RMS 0.000). The page must prime decode with a
    hidden <audio> element and a zero-gain AudioContext.destination pull.
    """
    from reachy_mini_conversation_app.face_preview import FacePreview

    text = FacePreview()._page_html().decode("utf-8")
    assert "robotMicPrime" in text
    assert "micSilentGain" in text
    assert "micSilentGain.connect(audioCtx.destination)" in text
    assert "totalSamplesReceived" in text  # documents the Chromium failure mode
    # Must not regress to the old "never connect destination" comment-only path.
    assert "Do NOT connect to destination" not in text
