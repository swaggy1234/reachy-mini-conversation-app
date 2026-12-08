import os
import json
import time
import uuid
import base64
import random
import asyncio
import logging
from typing import TYPE_CHECKING, Any, Final, Tuple, Optional
from pathlib import Path
from collections import deque

import httpx
import numpy as np
from openai import AsyncOpenAI
from pydantic import Field, BaseModel
from numpy.typing import NDArray
from huggingface_hub import get_token
from typing_extensions import Literal, TypedDict
from openai.types.realtime import (
    AudioTranscriptionParam,
    RealtimeAudioConfigParam,
    RealtimeToolsConfigParam,
    RealtimeFunctionToolParam,
    RealtimeAudioConfigInputParam,
    RealtimeAudioConfigOutputParam,
    RealtimeSessionCreateRequestParam,
)
from websockets.exceptions import ConnectionClosedError
from openai.types.realtime.realtime_audio_input_turn_detection_param import ServerVad

from reachy_mini_conversation_app import live_transcript
from reachy_mini_conversation_app.tools import core_tools
from reachy_mini_conversation_app.config import (
    HF_LOCAL_CONNECTION_MODE,
    config,
    get_default_voice,
    set_custom_profile,
    get_available_voices,
    get_hf_direct_ws_url,
    parse_hf_realtime_url,
    get_hf_connection_selection,
)
from reachy_mini_conversation_app.prompts import (
    get_session_voice,
    get_session_instructions,
    get_session_greeting_prompt,
)
from reachy_mini_conversation_app.streaming import AdditionalOutputs, audio_to_int16
from reachy_mini_conversation_app.parcs.host import (
    HOST_MOTION_TOOLS,
    InteractionOrchestrator,
    host_enabled,
    host_instructions,
)
from reachy_mini_conversation_app.tools.core_tools import (
    ToolSpec,
    ToolDependencies,
    get_tool_specs,
)
from reachy_mini_conversation_app.parcs.tour_intent import is_topic_reference
from reachy_mini_conversation_app.audio.pcm_diagnostic import PCMChunk, PCMSubmitCapture
from reachy_mini_conversation_app.conversation_handler import ConversationHandler
from reachy_mini_conversation_app.tools.background_tool_manager import (
    ToolCallRoutine,
    ToolNotification,
    BackgroundToolManager,
)


if TYPE_CHECKING:
    from openai.resources.realtime.realtime import AsyncRealtimeConnection


logger = logging.getLogger(__name__)

_RESPONSE_DONE_TIMEOUT: Final[float] = 30.0
_RESPONSE_REJECTION_RETRY_DELAY: Final[float] = 0.5


def _parcs_wake_remainder(transcript: str) -> str | None:
    """Return the question after a recognized, leading wake phrase."""
    from reachy_mini_conversation_app.attention.voice_attention import strip_wake_prefix

    return strip_wake_prefix(transcript)


class _InputAudioClock:
    """Map server input-audio offsets to local PCM delivery times without retaining audio."""

    def __init__(self, rate: int) -> None:
        self.rate = rate
        self.valid = True
        self.samples = 0
        self.chunks: deque[tuple[int, int, float]] = deque(maxlen=2048)

    def append(self, rate: int, count: int, received_at: float) -> None:
        if rate != self.rate:
            self.valid = False
        if self.valid:
            self.chunks.append((self.samples, self.samples + count, received_at))
            self.samples += count

    def at(self, milliseconds: int | None, *, end: bool = False) -> float | None:
        if not self.valid or type(milliseconds) is not int:
            return None
        sample = milliseconds * self.rate / 1000
        for first, last, received_at in reversed(self.chunks):
            contains_sample = first < sample <= last if end else first <= sample < last
            if contains_sample:
                return received_at - (last - sample) / self.rate
        return None


class InputTranscriptChunksByItem(BaseModel):
    """Current item_id and its accumulated deltas. Only one item at a time."""

    item_id: str | None = None
    deltas: list[str] = Field(default_factory=list)


def to_realtime_tools_config(tool_specs: list[ToolSpec]) -> RealtimeToolsConfigParam:
    """Convert app tool specs to the OpenAI-compatible realtime session shape."""
    realtime_tools: RealtimeToolsConfigParam = []
    for spec in tool_specs:
        realtime_tools.append(
            RealtimeFunctionToolParam(
                type="function",
                name=spec["name"],
                description=spec["description"],
                parameters=spec["parameters"],
            )
        )
    return realtime_tools


class HFNativeRateAudioPCM(TypedDict):
    """Hugging Face extension for native-rate PCM audio."""

    type: Literal["audio/pcm"]
    rate: None


def _native_rate_audio_pcm() -> HFNativeRateAudioPCM:
    """Return the Hugging Face native-rate PCM config."""
    return {"type": "audio/pcm", "rate": None}


def _build_openai_compatible_client_from_realtime_url(
    realtime_url: str,
    bearer_token: str | None,
) -> tuple[AsyncOpenAI, dict[str, str]]:
    """Build an OpenAI-compatible realtime client from a direct websocket/base URL."""
    parsed = parse_hf_realtime_url(realtime_url)
    client = AsyncOpenAI(
        api_key=bearer_token or "DUMMY",
        base_url=parsed.base_url,
        websocket_base_url=parsed.websocket_base_url,
    )
    return client, parsed.connect_query


class HuggingFaceRealtimeHandler(ConversationHandler):
    """Realtime stream handler for the Hugging Face OpenAI-compatible endpoint."""

    SAMPLE_RATE = 16000
    _input_audio_clock: _InputAudioClock | None = None

    def __init__(
        self,
        deps: ToolDependencies,
        instance_path: Optional[str] = None,
        startup_voice: Optional[str] = None,
    ):
        """Initialize the handler."""
        super().__init__()

        self.deps = deps
        self._pcm_capture: PCMSubmitCapture | None = None
        diagnostic_dir = os.getenv("REACHY_MINI_PCM_DIAGNOSTIC_DIR")
        if diagnostic_dir:
            try:
                self._pcm_capture = PCMSubmitCapture(Path(diagnostic_dir), self.SAMPLE_RATE)
            except OSError as exc:
                logger.warning("PCM diagnostic is disabled: %s", exc)
        if host_enabled() and deps.parcs_host is None:
            deps.parcs_host = InteractionOrchestrator()
        self._parcs_response_id: str | None = None
        self._parcs_interrupted_ids: deque[str] = deque(maxlen=32)
        self._parcs_protected_turns: deque[str] = deque(maxlen=32)
        self._parcs_completed_turns: deque[str] = deque(maxlen=64)
        self._parcs_transcript_pending_until = 0.0
        self._last_sdk_mic_client: object | None = None
        self._last_sdk_mic_at = float("-inf")
        self._sdk_playout_until = 0.0

        self.client: AsyncOpenAI
        self.connection: "AsyncRealtimeConnection | None" = None
        self.output_queue: "asyncio.Queue[Tuple[int, NDArray[np.int16]] | AdditionalOutputs]" = asyncio.Queue()

        self.instance_path = instance_path
        self._voice_override: str | None = self._normalize_startup_voice(startup_voice)
        self._realtime_connect_query: dict[str, str] = {}

        # Debouncing for partial transcripts
        self.partial_transcript_task: asyncio.Task[None] | None = None
        self.partial_debounce_delay = 0.5  # seconds
        self.input_transcript_chunks_by_item = InputTranscriptChunksByItem()

        # Internal lifecycle flags
        self._connected_event: asyncio.Event = asyncio.Event()

        # Background tool manager
        self.tool_manager = BackgroundToolManager()

        # Response-in-progress guard: the Realtime API only allows one active
        # response per conversation at a time.  A dedicated worker task
        # (_response_sender_loop) dequeues and sends one request at a time
        self._pending_responses: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._response_done_event: asyncio.Event = asyncio.Event()
        self._response_done_event.set()
        self._response_started_or_rejected_event: asyncio.Event = asyncio.Event()
        self._last_response_rejected: bool = False
        self._response_memory_turns: dict[str, int] = {}
        self._turn_user_done_at: float | None = None
        self._turn_response_created_at: float | None = None
        self._turn_first_audio_at: float | None = None
        self._startup_greeting_sent = False
        self._in_flight_tool_calls: set[str] = set()
        self._tool_batch_needs_response = False

    @staticmethod
    def _sanitize_tool_result_for_model(tool_name: str, tool_result: dict[str, Any]) -> dict[str, Any]:
        """Remove bulky transport-only fields before echoing tool output back to the model."""
        if tool_name == "camera" and "b64_im" in tool_result:
            sanitized = dict(tool_result)
            sanitized.pop("b64_im", None)
            sanitized["image_attached"] = True
            return sanitized
        return tool_result

    def _normalize_startup_voice(self, voice: str | None) -> str | None:
        """Return a valid persisted startup voice, or None."""
        return self._resolve_backend_voice(voice, source="persisted startup voice")

    async def _wait_for_response_done_before_tool_result(self) -> bool:
        """Return whether the function-call response finished before sending tool output."""
        if self._response_done_event.is_set():
            return True

        try:
            await asyncio.wait_for(
                self._response_done_event.wait(),
                timeout=_RESPONSE_DONE_TIMEOUT,
            )
            return True
        except asyncio.TimeoutError:
            return False

    def _resolve_backend_voice(
        self,
        voice: str | None,
        *,
        source: str,
        fallback: str | None = None,
    ) -> str | None:
        """Return a backend-supported voice, optionally falling back when unsupported."""
        available_voices = get_available_voices()
        voice_value = (voice or "").strip()
        if not voice_value:
            return fallback

        voice_by_lowercase = {candidate.lower(): candidate for candidate in available_voices}
        normalized_voice = voice_by_lowercase.get(voice_value.lower())
        if normalized_voice is not None:
            return normalized_voice

        if voice:
            logger.warning(
                "Ignoring unsupported %s %r; expected one of %s",
                source,
                voice,
                available_voices,
            )
        return fallback

    def _session_instructions(self) -> str:
        instructions = get_session_instructions(self.instance_path)
        host = self.deps.parcs_host
        return instructions if host is None else instructions + host_instructions(host)

    def interrupt_parcs_playback(self) -> None:
        """Discard late audio and boundaries from the interrupted response."""
        if self.deps.parcs_host is None:
            return
        if self._parcs_response_id is not None:
            self._parcs_interrupted_ids.append(self._parcs_response_id)
        self.deps.parcs_host.interrupt(time.monotonic())

    async def stop_parcs_response(self) -> None:
        """Cancel queued and active output for an operator-stopped visit."""
        while not self._pending_responses.empty():
            self._pending_responses.get_nowait()
        self._in_flight_tool_calls.clear()
        self._tool_batch_needs_response = False
        if self.connection is not None and not self._response_done_event.is_set():
            try:
                await self.connection.response.cancel()
            except Exception:
                logger.debug("PARCS response cancellation was unavailable", exc_info=True)

    def _get_session_config(self, tool_specs: list[ToolSpec]) -> RealtimeSessionCreateRequestParam:
        """Return the Hugging Face OpenAI-compatible session config."""
        return RealtimeSessionCreateRequestParam(
            type="realtime",
            instructions=self._session_instructions(),
            audio=RealtimeAudioConfigParam(
                input=RealtimeAudioConfigInputParam(
                    # The OpenAI SDK type only includes 24 kHz PCM, but the HF
                    # compatible server uses rate=None for native 16 kHz mode.
                    format=_native_rate_audio_pcm(),  # type: ignore[typeddict-item]
                    transcription=AudioTranscriptionParam(
                        model="gpt-4o-transcribe",
                        language=config.REALTIME_TRANSCRIPTION_LANGUAGE,
                        # Bias the transcriber toward the robot's name; it has heard "Hey Reachy" as
                        # "Heritage", "Harry G", "Hey Ricky" and "Hey Reggie" on the wireless robot.
                        prompt='The robot is called Reachy. People wake it by saying "Hey Reachy".',
                    ),
                    turn_detection=ServerVad(
                        type="server_vad",
                        interrupt_response=self.deps.parcs_host is None,
                        create_response=self.deps.parcs_host is None,
                    ),
                ),
                output=RealtimeAudioConfigOutputParam(
                    format=_native_rate_audio_pcm(),  # type: ignore[typeddict-item]
                    voice=self.get_current_voice(),
                ),
            ),
            tools=to_realtime_tools_config(tool_specs),
            tool_choice="auto",
        )

    def _is_connected(self) -> bool:
        """Return whether the realtime connection is open."""
        return self.connection is not None

    def _idle_behavior_ready(self) -> bool:
        """Hold idle behavior while a model response is still active."""
        return self._response_done_event.is_set()

    async def _cancel_partial_transcript_task(self) -> None:
        if self.partial_transcript_task and not self.partial_transcript_task.done():
            self.partial_transcript_task.cancel()
            try:
                await self.partial_transcript_task
            except asyncio.CancelledError:
                pass

    async def change_voice(self, voice: str) -> str:
        """Change only the voice, updating the active session when possible."""
        default_voice = get_default_voice()
        resolved_voice = (
            self._resolve_backend_voice(voice, source="requested voice", fallback=default_voice) or default_voice
        )
        self._voice_override = resolved_voice
        if self.connection is not None:
            try:
                await self.connection.session.update(
                    session=RealtimeSessionCreateRequestParam(
                        type="realtime",
                        audio=RealtimeAudioConfigParam(
                            output=RealtimeAudioConfigOutputParam(
                                voice=resolved_voice,
                            ),
                        ),
                    ),
                )
                return f"Voice changed to {resolved_voice}."
            except Exception as e:
                logger.warning("Failed to update live session for voice change: %s", e)
                return "Voice change failed. Will take effect on next connection."
        return "Voice changed. Will take effect on next connection."

    def get_current_voice(self) -> str:
        """Return the voice currently selected for this handler."""
        default_voice = get_default_voice()
        voice = self._voice_override or get_session_voice(default=default_voice)
        return self._resolve_backend_voice(voice, source="session voice", fallback=default_voice) or default_voice

    async def _refresh_people_instructions(self) -> bool:
        """Push the per-face speaker card into the live session without restarting it."""
        if self.connection is None:
            return False
        try:
            await self.connection.session.update(
                session=RealtimeSessionCreateRequestParam(
                    type="realtime",
                    instructions=self._session_instructions(),
                ),
            )
        except Exception:
            logger.debug("Could not refresh the speaker card", exc_info=True)
            return False
        return True

    def note_sdk_playback(self, duration_s: float) -> None:
        """Keep invitations from interrupting audio already submitted to SDK playback."""
        now = time.monotonic()
        self._sdk_playout_until = max(now, self._sdk_playout_until) + max(0.0, duration_s)

    def note_sdk_playback_cleared(self) -> None:
        """Forget the SDK playout deadline after the player queue was flushed."""
        self._sdk_playout_until = 0.0

    def sdk_microphone_ready(self, now: float) -> bool:
        """Require recent PCM submitted from the current SDK media client."""
        media = getattr(self.deps.reachy_mini, "media", None)
        audio = getattr(media, "audio", None)
        return (
            self.connection is not None
            and audio is not None
            and audio is self._last_sdk_mic_client
            and 0 <= now - self._last_sdk_mic_at <= 1.0
        )

    def _parcs_audio_ready(self, now: float) -> bool:
        media = getattr(self.deps.reachy_mini, "media", None)
        return self.sdk_microphone_ready(now) and getattr(getattr(media, "audio", None), "_appsrc", True) is not None

    async def _maybe_offer_parcs_tour(self) -> None:
        host = self.deps.parcs_host
        if host is None or getattr(self.deps.movement_manager, "supervised_voice_trial", False) is True:
            return
        now = time.monotonic()
        offer = host.reserve_greeting(
            now,
            audio_ready=self._parcs_audio_ready(now),
            conversation_idle=(
                self._response_done_event.is_set()
                and self._pending_responses.empty()
                and self.output_queue.empty()
                and not self._in_flight_tool_calls
                and now >= max(self._parcs_transcript_pending_until, self._sdk_playout_until)
            ),
        )
        if offer is None:
            return
        if not await self._refresh_people_instructions():
            host.cancel_greeting(time.monotonic(), "unsent", unsent_only=True)
            return
        now = time.monotonic()
        if not host.dispatch_greeting(offer, now, audio_ready=self._parcs_audio_ready(now)):
            return
        try:
            audience = "the group" if len(offer.tracks) > 1 else "one visitor"
            await self.say(
                f"[Operator request] Greet {audience} with a brief, natural PARCS tour invitation. "
                "Introduce yourself as Reachy. Vary the wording, use no names and pause for a reply."
            )
        except Exception:
            host.cancel_greeting(time.monotonic(), "greeting_send_failed")
            logger.warning("Could not queue the PARCS visitor invitation", exc_info=True)

    async def _watch_person_context(self) -> None:
        last_instructions = ""
        while self.connection is not None:
            await asyncio.sleep(0.5)
            if self.deps.people is None:
                continue
            try:
                await self._maybe_offer_parcs_tour()
                instructions = self._session_instructions()
                if instructions != last_instructions and await self._refresh_people_instructions():
                    last_instructions = instructions
            except Exception:
                logger.warning("Could not update returning-person context", exc_info=True)

    async def apply_personality(self, profile: str | None) -> str:
        """Apply a personality to the active or next realtime connection."""
        previous_profile = config.REACHY_MINI_CUSTOM_PROFILE
        set_custom_profile(profile)
        try:
            instructions = self._session_instructions()
            voice = self.get_current_voice()
            core_tools.initialize_tools(force=True)
        except Exception as exc:
            set_custom_profile(previous_profile)
            logger.error("Failed to resolve personality %r: %s", profile, exc)
            return f"Failed to apply personality: {exc}"

        if self.connection is not None:
            try:
                await self.connection.session.update(
                    session=RealtimeSessionCreateRequestParam(
                        type="realtime",
                        instructions=instructions,
                        audio=RealtimeAudioConfigParam(
                            output=RealtimeAudioConfigOutputParam(
                                voice=voice,
                            ),
                        ),
                    ),
                )
                logger.info("Applied personality via live update: %s", profile or "default")
            except Exception as exc:
                logger.warning("Live update failed; will restart session: %s", exc)

            try:
                await self._restart_session()
                return "Applied personality and restarted realtime session."
            except Exception as exc:
                logger.warning("Failed to restart session after apply: %s", exc)
                return "Applied personality. Will take effect on next connection."

        logger.info(
            "Applied personality recorded: %s (no live connection; will apply on next session)",
            profile or "default",
        )
        return "Applied personality. Will take effect on next connection."

    async def _emit_debounced_partial(self, transcript: str, item_id: str, sequence_counter: int) -> None:
        """Emit partial transcript after debounce delay."""
        try:
            await asyncio.sleep(self.partial_debounce_delay)

            input_transcript = self.input_transcript_chunks_by_item
            if input_transcript.item_id == item_id and len(input_transcript.deltas) - 1 == sequence_counter:
                await self.output_queue.put(AdditionalOutputs({"role": "user_partial", "content": transcript}))
                logger.debug(f"Debounced partial emitted: {transcript}")
        except asyncio.CancelledError:
            logger.debug("Debounced partial cancelled")
            raise

    def _record_partial_transcript_delta(
        self,
        input_transcript: InputTranscriptChunksByItem,
        item_id: str,
        delta: str,
    ) -> None:
        """Append an incremental partial transcript fragment for one item."""
        if input_transcript.item_id != item_id:
            input_transcript.item_id = item_id
            input_transcript.deltas = [delta]
            return
        input_transcript.deltas.append(delta)

    async def start_up(self) -> None:
        """Start the handler with minimal retries on unexpected websocket closure."""
        self.client = await self._build_realtime_client()

        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                await self._run_realtime_session()
                # Normal exit from the session, stop retrying
                return
            except ConnectionClosedError as e:
                # Abrupt close (e.g., "no close frame received or sent") → retry
                logger.warning("Realtime websocket closed unexpectedly (attempt %d/%d): %s", attempt, max_attempts, e)
                if attempt < max_attempts:
                    self.client = await self._build_realtime_client()
                    # exponential backoff with jitter
                    base_delay = 2 ** (attempt - 1)  # 1s, 2s, 4s, 8s, etc.
                    jitter = random.uniform(0, 0.5)
                    delay = base_delay + jitter
                    logger.info("Retrying in %.1f seconds...", delay)
                    await asyncio.sleep(delay)
                    continue
                raise
            finally:
                # never keep a stale reference
                self.connection = None
                try:
                    self._connected_event.clear()
                except Exception:
                    pass

    async def _restart_session(self) -> None:
        """Force-close the current session and start a fresh one in background.

        Does not block the caller while the new session is establishing.
        """
        try:
            if self.connection is not None:
                try:
                    await self.connection.close()
                except Exception:
                    pass
                finally:
                    self.connection = None

            # Ensure we have a client (start_up must have run once)
            if getattr(self, "client", None) is None:
                logger.warning("Cannot restart: realtime client not initialized yet.")
                return

            # Fire-and-forget new session and wait briefly for connection
            try:
                self._connected_event.clear()
            except Exception:
                pass
            self.client = await self._build_realtime_client()
            asyncio.create_task(self._run_realtime_session(), name="realtime-session-restart")
            try:
                await asyncio.wait_for(self._connected_event.wait(), timeout=5.0)
                logger.info("Realtime session restarted and connected.")
            except asyncio.TimeoutError:
                logger.warning("Realtime session restart timed out; continuing in background.")
        except Exception as e:
            logger.warning("_restart_session failed: %s", e)

    async def _safe_response_create(self, **kwargs: Any) -> None:
        """Enqueue a response.create() kwargs for the sender worker _response_sender_loop().

        This method never blocks the caller.
        """
        await self._pending_responses.put(kwargs)

    async def say(self, text: str) -> None:
        """Inject ``text`` as a turn and have the model voice it now.

        Mirrors the startup-greeting path: create a user message item, then
        queue a ``response.create`` through the serial sender. Not verbatim TTS
        (speech-to-speech may rephrase). Raises if the session is closed.
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("say: empty text")
        if not self.connection:
            raise RuntimeError("say: no active session")
        await self.connection.conversation.item.create(
            item={
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        )
        self._mark_activity("say")
        await self._safe_response_create()

    async def play_supervised_voice_cue(self) -> bool:
        """Try the optional speaker cue independently of movement arming."""
        now = time.monotonic()
        before = self._sdk_playout_until
        if self.deps.parcs_host is not None and self.deps.parcs_host.stopped:
            logger.warning("Optional voice cue skipped: stopped PARCS playback policy suppresses audio")
            return False
        if (
            not self._parcs_audio_ready(now)
            or not self._response_done_event.is_set()
            or not self._pending_responses.empty()
            or not self.output_queue.empty()
            or self._in_flight_tool_calls
            or now < before
        ):
            return False
        await self.say('Say only this short test cue: "I am ready. Pause briefly, then call my name."')
        while time.monotonic() - now < 3.0 and self._is_connected():
            if (
                self._sdk_playout_until > max(now, before)
                and self._response_done_event.is_set()
                and self.output_queue.empty()
                and time.monotonic() >= self._sdk_playout_until
            ):
                return True
            await asyncio.sleep(0.05)
        return False

    async def _send_startup_greeting_prompt(self) -> None:
        """Prompt the model to open the conversation once the session is ready."""
        if self._startup_greeting_sent or not self.connection or self.deps.parcs_host is not None:
            return

        greeting_prompt = get_session_greeting_prompt().strip()
        if not greeting_prompt:
            self._startup_greeting_sent = True
            return

        try:
            await self.connection.conversation.item.create(
                item={
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": greeting_prompt,
                        },
                    ],
                },
            )
            self._startup_greeting_sent = True
            self._mark_activity("startup_greeting_prompt")
            await self._safe_response_create()
            logger.info("Queued startup greeting prompt")
        except Exception as e:
            logger.warning("Failed to queue startup greeting prompt: %s", e)

    async def _response_sender_loop(self) -> None:
        """Dedicated worker that sends ``response.create()`` calls serially.

        This logic was designed to comply with the response.create() docstring specification for event ordering:
        https://github.com/openai/openai-python/blob/3e0c05b84a2056870abf3bd6a5e7849020209cc3/src/openai/resources/realtime/realtime.py#L649C1-L651C30

        For each queued request the worker:
        1. Waits until no response is active (_response_done_event).
        2. Sends response.create().
        3. Waits until the receiver observes response.created or a rejection.
        4. Waits for the response cycle to complete (response.done).
        5. If the server rejected with active_response, retries from step 1.
        """
        while self.connection:
            try:
                kwargs = await self._pending_responses.get()
            except asyncio.CancelledError:
                return

            # Parallel tool calls enqueue duplicate empty requests; coalesce to one.
            while not kwargs and not self._pending_responses.empty():
                try:
                    self._pending_responses.get_nowait()
                except asyncio.QueueEmpty:
                    break

            sent = False
            max_retries = 5
            attempts = 0
            while not sent and self.connection and attempts < max_retries:
                try:
                    await asyncio.wait_for(
                        self._response_done_event.wait(),
                        timeout=_RESPONSE_DONE_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    logger.debug("Timed out waiting for previous response to finish; forcing ahead")
                    self._response_done_event.set()

                if not self.connection:
                    break

                self._last_response_rejected = False
                self._response_started_or_rejected_event.clear()
                try:
                    await self.connection.response.create(**kwargs)
                except Exception as e:
                    logger.debug("_response_sender_loop: send failed: %s", e)
                    self._response_done_event.set()
                    break

                try:
                    await asyncio.wait_for(
                        self._response_started_or_rejected_event.wait(),
                        timeout=_RESPONSE_DONE_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    logger.debug("Timed out waiting for response.created or response rejection")

                # Check if the receiver loop observed an asynchronous rejection.
                if self._last_response_rejected:
                    attempts += 1
                    if attempts >= max_retries:
                        logger.debug("response.create rejected %d times; giving up", attempts)
                        break
                    logger.debug("response.create was rejected; retrying (%d/%d)", attempts, max_retries)
                    await asyncio.sleep(_RESPONSE_REJECTION_RETRY_DELAY)
                    continue

                try:
                    await asyncio.wait_for(
                        self._response_done_event.wait(),
                        timeout=_RESPONSE_DONE_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    logger.debug("Timed out waiting for response.done; assuming response completed")
                    self._response_done_event.set()
                    break

                sent = True

    async def _handle_tool_result(self, completed_tool: ToolNotification) -> None:
        """Process the result of a tool call."""
        if completed_tool.error is not None:
            logger.error(
                "Tool '%s' (id=%s) failed with error: %s",
                completed_tool.tool_name,
                completed_tool.id,
                completed_tool.error,
            )
            tool_result = {"error": completed_tool.error}
            tool_result_for_model = tool_result
        elif completed_tool.result is not None:
            tool_result = completed_tool.result
            tool_result_for_model = (
                self._sanitize_tool_result_for_model(completed_tool.tool_name, tool_result)
                if isinstance(tool_result, dict)
                else tool_result
            )
            logger.info(
                "Tool '%s' (id=%s) executed successfully.",
                completed_tool.tool_name,
                completed_tool.id,
            )
            logger.debug("Tool '%s' model-visible result: %s", completed_tool.tool_name, tool_result_for_model)
        else:
            logger.warning(
                "Tool '%s' (id=%s) returned no result and no error", completed_tool.tool_name, completed_tool.id
            )
            tool_result = {"error": "No result returned from tool execution"}
            tool_result_for_model = tool_result

        # Connection may have closed while tool was running
        if not self.connection:
            logger.warning(
                "Connection closed during tool '%s' (id=%s) execution; cannot send result back",
                completed_tool.tool_name,
                completed_tool.id,
            )
            return

        try:
            host = self.deps.parcs_host
            host_stopped = host is not None and host.stopped
            send_result_to_model = not completed_tool.is_idle_tool_call and not host_stopped
            if send_result_to_model:
                self._mark_activity("tool_result_ready")
            model_result_submitted = False
            if send_result_to_model and isinstance(completed_tool.id, str):
                if not await self._wait_for_response_done_before_tool_result():
                    send_result_to_model = False
                if not send_result_to_model:
                    logger.warning(
                        "Dropping realtime model result for tool '%s' (id=%s) because response.done was not observed",
                        completed_tool.tool_name,
                        completed_tool.id,
                    )
                elif not self.connection:
                    logger.warning(
                        "Connection closed before sending tool '%s' (id=%s) result back",
                        completed_tool.tool_name,
                        completed_tool.id,
                    )
                    return
                else:
                    await self.connection.conversation.item.create(
                        item={
                            "type": "function_call_output",
                            "call_id": completed_tool.id,
                            "output": json.dumps(tool_result_for_model),
                        },
                    )
                    model_result_submitted = True

            await self.output_queue.put(
                AdditionalOutputs(
                    {
                        "role": "assistant",
                        "content": json.dumps(tool_result_for_model),
                    },
                ),
            )

            if model_result_submitted and completed_tool.tool_name == "camera" and "b64_im" in tool_result:
                # use raw base64, don't json.dumps (which adds quotes)
                b64_im = tool_result["b64_im"]
                if not isinstance(b64_im, str):
                    logger.warning("Unexpected type for b64_im: %s", type(b64_im))
                    b64_im = str(b64_im)
                image_width = tool_result.get("image_width")
                image_height = tool_result.get("image_height")
                jpeg_bytes_value = tool_result.get("jpeg_bytes")
                jpeg_bytes = jpeg_bytes_value if isinstance(jpeg_bytes_value, int) else (len(b64_im) * 3) // 4
                await self.connection.conversation.item.create(
                    item={
                        "type": "message",
                        "role": "user",
                        "content": [
                            {
                                "type": "input_image",
                                "image_url": f"data:image/jpeg;base64,{b64_im}",
                            },
                        ],
                    },
                )
                if isinstance(image_width, int) and isinstance(image_height, int):
                    logger.info(
                        "Added camera image to conversation frame=%sx%s jpeg_bytes=%s",
                        image_width,
                        image_height,
                        jpeg_bytes,
                    )
                else:
                    logger.info(
                        "Added camera image to conversation jpeg_bytes=%s",
                        jpeg_bytes,
                    )

            if isinstance(completed_tool.id, str):
                self._in_flight_tool_calls.discard(completed_tool.id)

            tool = core_tools.get_tools().get(completed_tool.tool_name)
            # Always surface errors, skip the spoken follow-up for tools that opt out.
            if model_result_submitted and (completed_tool.error is not None or tool is None or tool.needs_response):
                self._tool_batch_needs_response = True

            # Parallel tool calls in one turn: respond once every result is in, not per tool.
            if self._tool_batch_needs_response and not self._in_flight_tool_calls:
                self._tool_batch_needs_response = False
                await self._safe_response_create()

        except ConnectionClosedError:
            logger.warning("Connection closed while sending tool result")
            self.connection = None
            self._response_done_event.set()

    async def _run_realtime_session(self) -> None:
        """Establish and manage a single realtime session."""
        tool_specs = get_tool_specs()
        if self.deps.parcs_host is not None:
            tool_specs = [tool for tool in tool_specs if tool["name"] not in HOST_MOTION_TOOLS]
        logger.info(
            "Tools to be used in conversation: %s",
            [tool["name"] for tool in tool_specs],
        )
        connect_kwargs: dict[str, Any] = {}
        if self._realtime_connect_query:
            connect_kwargs["extra_query"] = self._realtime_connect_query
        async with self.client.realtime.connect(**connect_kwargs) as conn:
            try:
                session_config = self._get_session_config(tool_specs)
                await conn.session.update(session=session_config)
                logger.info(
                    "Realtime session initialized with profile=%r voice=%r",
                    getattr(config, "REACHY_MINI_CUSTOM_PROFILE", None),
                    self.get_current_voice(),
                )
            except Exception:
                logger.exception("Realtime session.update failed; aborting startup")
                raise

            logger.info("Realtime session updated successfully")

            # Reset the partial-transcript accumulator for each new session
            self.input_transcript_chunks_by_item = InputTranscriptChunksByItem()

            # Manage events received from the realtime server.
            audio_clock = self._input_audio_clock = _InputAudioClock(self.SAMPLE_RATE)
            speech_item_id: str | None = None
            speech_start: float | None = None
            speech_window: tuple[float, float] | None = None
            self.connection = conn
            self._last_sdk_mic_client = None
            self._parcs_transcript_pending_until = 0.0
            try:
                self._connected_event.set()
            except Exception:
                pass

            people_context_task = asyncio.create_task(self._watch_person_context(), name="person-context")
            response_sender_task: asyncio.Task[None] | None = None
            try:
                # Start the background tool manager
                self.tool_manager.start_up(tool_callbacks=[self._handle_tool_result])

                # Start the response sender worker
                response_sender_task = asyncio.create_task(self._response_sender_loop(), name="response-sender")
                await self._send_startup_greeting_prompt()

                async for event in self.connection:
                    logger.debug("Realtime event: %s", event.type)
                    if event.type == "input_audio_buffer.speech_started":
                        speech_item_id = getattr(event, "item_id", None)
                        speech_start = audio_clock.at(getattr(event, "audio_start_ms", None))
                        speech_window = None
                        if os.getenv("REACHY_MINI_TRACE_VAD_INPUT") == "1":
                            logger.info(
                                "HF VAD start mono=%.6f audio_start_ms=%s",
                                time.monotonic(),
                                getattr(event, "audio_start_ms", None),
                            )
                        self._mark_activity("user_speech_started")
                        host = self.deps.parcs_host
                        people = self.deps.people
                        protected = False
                        clear_player = host is None
                        if host is not None:
                            self._parcs_transcript_pending_until = float("inf")
                            host.cancel_greeting(time.monotonic(), "unsent", unsent_only=True)
                            host.settle_playback(time.monotonic())
                            status = host.shadow_status()
                            protected = status["state"] not in {"off", "stopped"} and (
                                not self._response_done_event.is_set() or status["playback"] in {"queued", "submitted"}
                            )
                            host.user_started(time.monotonic(), interrupt_playback=False)
                            if protected:
                                self._parcs_protected_turns.append(event.item_id)
                            elif not self._response_done_event.is_set():
                                clear_player = True
                                self.interrupt_parcs_playback()
                                await self.stop_parcs_response()
                        if people is not None:
                            if not protected:
                                people.notify_response_interrupted()
                            people.begin_speech()
                        if not protected:
                            self._turn_user_done_at = None
                            self._turn_response_created_at = None
                            self._turn_first_audio_at = None
                            if clear_player and self._clear_queue:
                                self._clear_queue()
                        self.deps.movement_manager.set_listening(True)
                        logger.debug("User speech started")

                    if event.type == "input_audio_buffer.speech_stopped":
                        stopped_item_id = getattr(event, "item_id", None)
                        speech_end = audio_clock.at(getattr(event, "audio_end_ms", None), end=True)
                        if stopped_item_id is not None and stopped_item_id == speech_item_id:
                            if speech_start is not None and speech_end is not None and speech_start < speech_end:
                                speech_window = (speech_start, speech_end)
                            if os.getenv("REACHY_MINI_TRACE_VAD_INPUT") == "1":
                                logger.info("HF VAD DoA window item=%s aligned=%s", stopped_item_id, speech_window)
                        if os.getenv("REACHY_MINI_TRACE_VAD_INPUT") == "1":
                            logger.info(
                                "HF VAD stop mono=%.6f audio_end_ms=%s",
                                time.monotonic(),
                                getattr(event, "audio_end_ms", None),
                            )
                        self._mark_activity("user_speech_stopped")
                        if self.deps.parcs_host is not None:
                            self._parcs_transcript_pending_until = time.monotonic() + 4.0
                            self.deps.parcs_host.user_finished()
                        self.deps.movement_manager.set_listening(False)
                        if self.deps.people is not None:
                            self.deps.people.end_speech()
                        logger.debug("User speech stopped - server will auto-commit with VAD")

                    if event.type == "response.output_audio.done":
                        if self.deps.parcs_host is not None:
                            if event.response_id in self._parcs_interrupted_ids:
                                continue
                            await self.output_queue.put(AdditionalOutputs({"parcs_audio_boundary": True}))
                        # Prefer this over response.done: audio may still play after response.done.
                        self.deps.movement_manager.set_speaking(False)
                        if self.deps.people is not None:
                            self.deps.people.notify_assistant_audio_done()
                        logger.debug("response completed")

                    if event.type == "response.output_text.delta":
                        logger.debug("response text delta")

                    if event.type == "response.output_text.done":
                        logger.debug("response text done: %s", event.text)

                    if event.type == "response.created":
                        if self.deps.parcs_host is not None:
                            self._parcs_response_id = event.response.id
                        if self.deps.people is not None and event.response.id is not None:
                            self._response_memory_turns[event.response.id] = self.deps.people.turn_id
                            while len(self._response_memory_turns) > 32:
                                del self._response_memory_turns[next(iter(self._response_memory_turns))]
                        self._mark_activity("response_created")
                        self.deps.movement_manager.set_speaking(True)
                        if self.deps.people is not None:
                            self.deps.people.set_responding(True)
                        self._response_done_event.clear()
                        self._response_started_or_rejected_event.set()
                        if self._turn_user_done_at is not None and self._turn_response_created_at is None:
                            self._turn_response_created_at = time.perf_counter()
                            delta_ms = (self._turn_response_created_at - self._turn_user_done_at) * 1000
                            logger.info("Turn latency: response.created %.0f ms after user transcript", delta_ms)
                        logger.debug("Response created (active)")

                    if event.type == "response.done":
                        # Doesn't mean the audio is done playing
                        # Resume tracking for responses that emit no audio (text-only / tool-only).
                        self.deps.movement_manager.set_speaking(False)
                        self._response_done_event.set()
                        self._response_started_or_rejected_event.set()
                        logger.debug("Response done")

                    if event.type == "conversation.item.input_audio_transcription.delta":
                        self._mark_activity("user_transcription_delta")
                        logger.debug(f"User partial transcript: {event.delta}")

                        item_id = event.item_id
                        delta = event.delta or ""

                        input_transcript = self.input_transcript_chunks_by_item
                        self._record_partial_transcript_delta(input_transcript, item_id, delta)

                        current_partial = "".join(input_transcript.deltas)
                        sequence_counter = len(input_transcript.deltas) - 1
                        live_transcript.set_partial("user", current_partial)  # Dashboard: words as recognised.

                        await self._cancel_partial_transcript_task()

                        # Start new debounce timer with the last delta
                        self.partial_transcript_task = asyncio.create_task(
                            self._emit_debounced_partial(current_partial, item_id, sequence_counter)
                        )

                    # Handle completed transcription (user finished speaking)
                    if event.type == "conversation.item.input_audio_transcription.completed":
                        self._mark_activity("user_transcription_completed")
                        raw_transcript = event.transcript or ""
                        transcript = raw_transcript.strip()
                        logger.debug("User transcript: %s", raw_transcript)
                        live_transcript.finish("user", transcript)  # Everything heard, before PARCS filtering.
                        self.deps.movement_manager.set_listening(False)

                        await self._cancel_partial_transcript_task()

                        host = self.deps.parcs_host
                        self._parcs_transcript_pending_until = 0.0
                        item_id = getattr(event, "item_id", None)  # type: ignore[assignment]  # name reused from the delta branch; may be None here and every use below checks
                        if host is not None and item_id is not None:
                            if item_id in self._parcs_completed_turns:
                                continue
                            self._parcs_completed_turns.append(item_id)
                        # Wake recognition needs the original transcript, before the
                        # host drops the turn or strips the phrase for the reply.
                        if transcript and self.deps.people is not None:
                            if (
                                item_id is not None
                                and item_id == speech_item_id
                                and speech_window
                                and audio_clock.valid
                            ):
                                self.deps.people.observe_voice_attention(transcript, speech_window=speech_window)
                            elif item_id is not None and speech_item_id is not None and item_id != speech_item_id:
                                logger.debug(
                                    "Skipping wake direction for a final transcript superseded by another VAD item"
                                )
                            else:
                                self.deps.people.observe_voice_attention(transcript)
                            if os.getenv("REACHY_MINI_TRACE_VAD_INPUT") == "1":
                                logger.info(
                                    "HF ASR final before PARCS filtering mono=%.6f text=%r",
                                    time.monotonic(),
                                    transcript,
                                )
                        if host is not None and item_id in self._parcs_protected_turns:
                            self._parcs_protected_turns.remove(item_id)
                            remainder = _parcs_wake_remainder(transcript)
                            if remainder is None:
                                delay = (
                                    host.followup_delay(time.monotonic()) if is_topic_reference(transcript) else None
                                )
                                if delay is None:
                                    logger.debug("PARCS ignored overlapping speech without a wake phrase")
                                    continue
                                await asyncio.sleep(delay)
                                host.settle_playback(time.monotonic())
                                if host.followup_delay(time.monotonic()) != 0:
                                    continue
                            else:
                                self.interrupt_parcs_playback()
                                if self._clear_queue:
                                    self._clear_queue()
                                await self.stop_parcs_response()
                                if self.deps.people is not None:
                                    self.deps.people.notify_response_interrupted()
                                if not remainder:
                                    continue
                                transcript = remainder

                        if not transcript:
                            logger.debug("Ignoring empty user transcript")
                            continue

                        self._turn_user_done_at = time.perf_counter()
                        self._turn_response_created_at = None
                        self._turn_first_audio_at = None
                        self._in_flight_tool_calls.clear()
                        self._tool_batch_needs_response = False

                        if host is not None and self.deps.people is not None:
                            # The reply starts the playback veto before the camera thread can consume the wake.
                            while self.deps.people.wake_seek_pending() is True:
                                await asyncio.sleep(0.02)
                        if host is not None and host.question(transcript, time.monotonic()) is None:
                            continue
                        await self.output_queue.put(AdditionalOutputs({"role": "user", "content": transcript}))
                        self._emit_transcript("user", transcript, True)
                        if self.deps.people is not None:
                            self.deps.people.hear(transcript, observe_wake=False)
                            if host is None:
                                asyncio.create_task(self._refresh_people_instructions())
                        if host is not None and not host.stopped:
                            await self._refresh_people_instructions()
                            await self._safe_response_create()

                    if event.type == "response.output_audio_transcript.delta":
                        live_transcript.append_partial("assistant", getattr(event, "delta", "") or "")

                    # Handle assistant transcription
                    if event.type == "response.output_audio_transcript.done":
                        live_transcript.finish("assistant", event.transcript or "")
                        if self.deps.parcs_host is not None:
                            if event.response_id in self._parcs_interrupted_ids:
                                continue
                            self.deps.parcs_host.generated(event.transcript or "", time.monotonic())
                        self._mark_activity("assistant_transcript_done")
                        logger.debug(f"Assistant transcript: {event.transcript}")
                        await self.output_queue.put(
                            AdditionalOutputs({"role": "assistant", "content": event.transcript})
                        )
                        self._emit_transcript("assistant", event.transcript or "", True)

                    # Handle audio delta
                    if event.type == "response.output_audio.delta":
                        if self.deps.parcs_host is not None and (
                            self.deps.parcs_host.stopped or event.response_id in self._parcs_interrupted_ids
                        ):
                            continue
                        decoded_pcm_bytes = base64.b64decode(event.delta)
                        decoded_pcm = np.frombuffer(decoded_pcm_bytes, dtype=np.int16).reshape(1, -1)
                        self._mark_activity("assistant_audio_delta")
                        if self._turn_user_done_at is not None and self._turn_first_audio_at is None:
                            self._turn_first_audio_at = time.perf_counter()
                            delta_ms = (self._turn_first_audio_at - self._turn_user_done_at) * 1000
                            logger.info("Turn latency: first audio delta %.0f ms after user transcript", delta_ms)
                        await self.output_queue.put(
                            (
                                self.SAMPLE_RATE,
                                decoded_pcm,
                            ),
                        )
                    # ---- tool-calling plumbing ----
                    if event.type == "response.function_call_arguments.done":
                        if getattr(event, "response_id", None) in self._parcs_interrupted_ids:
                            continue
                        self._mark_activity("tool_call_received")
                        tool_name = getattr(event, "name", None)
                        args_json_str = getattr(event, "arguments", None)
                        call_id: str = str(getattr(event, "call_id", uuid.uuid4()))

                        logger.info(
                            "Tool call received — tool_name=%r, call_id=%s, args=%s",
                            tool_name,
                            call_id,
                            args_json_str,
                        )

                        if not isinstance(tool_name, str) or not isinstance(args_json_str, str):
                            logger.error(
                                "Invalid tool call: tool_name=%s (type=%s), args=%s (type=%s), call_id=%s",
                                tool_name,
                                type(tool_name).__name__,
                                args_json_str,
                                type(args_json_str).__name__,
                                call_id,
                            )
                            continue

                        if tool_name in {"remember", "forget"} and self.deps.people is not None:
                            try:
                                memory_args = json.loads(args_json_str)
                            except json.JSONDecodeError:
                                logger.warning("Memory tool received invalid JSON arguments")
                                memory_args = {}
                            if isinstance(memory_args, dict):
                                memory_args["_memory_turn"] = self._response_memory_turns.get(event.response_id, -1)
                                args_json_str = json.dumps(memory_args)
                        self._in_flight_tool_calls.add(call_id)
                        background_tool = await self.tool_manager.start_tool(
                            call_id=call_id,
                            tool_call_routine=ToolCallRoutine(
                                tool_name=tool_name,
                                args_json_str=args_json_str,
                                deps=self.deps,
                            ),
                            is_idle_tool_call=False,
                        )

                        await self.output_queue.put(
                            AdditionalOutputs(
                                {
                                    "role": "assistant",
                                    "content": f"🛠️ Used tool {tool_name} with args {args_json_str}. The tool is now running. Tool ID: {background_tool.tool_id}",
                                },
                            ),
                        )
                        logger.info(
                            "Started background tool: %s (id=%s, call_id=%s)",
                            tool_name,
                            background_tool.tool_id,
                            call_id,
                        )

                    # server error
                    if event.type == "error":
                        err = getattr(event, "error", None)
                        msg = getattr(err, "message", str(err) if err else "unknown error")
                        code = getattr(err, "code", "") or getattr(err, "type", "")

                        if code == "conversation_already_has_active_response":
                            # response.create was rejected.  The sender worker
                            # is waiting on _response_done_event; when the active
                            # response finishes it will wake up and see this flag.
                            self._last_response_rejected = True
                            self._response_started_or_rejected_event.set()
                            logger.debug("response.create rejected; worker will retry after active response finishes")
                        else:
                            self._response_started_or_rejected_event.set()
                            logger.error("Realtime error [%s]: %s (raw=%s)", code, msg, err)

                        if code == "input_audio_buffer_commit_empty":
                            self.deps.movement_manager.set_listening(False)

                        # Only show user-facing errors, not internal state errors.
                        if code not in (
                            "input_audio_buffer_commit_empty",
                            "conversation_already_has_active_response",
                        ):
                            await self.output_queue.put(
                                AdditionalOutputs({"role": "assistant", "content": f"[error] {msg}"})
                            )
            finally:
                people_context_task.cancel()
                if self.deps.parcs_host is not None:
                    self.deps.parcs_host.cancel_greeting(time.monotonic(), "realtime_disconnected")
                try:
                    await people_context_task
                except asyncio.CancelledError:
                    pass
                # Stop the response sender worker.
                if response_sender_task is not None:
                    response_sender_task.cancel()
                    try:
                        await response_sender_task
                    except asyncio.CancelledError:
                        pass

                # Stop background tool manager tasks (listener + cleanup) in all paths.
                await self.tool_manager.shutdown()

    # Microphone receive
    async def receive(self, frame: Tuple[int, NDArray[np.int16]]) -> None:
        """Receive audio frame from the microphone and send it to the realtime server.

        Handles both mono and stereo audio formats, converting to the expected
        mono format for the realtime API.

        Args:
            frame: A tuple containing (sample_rate, audio_data).

        """
        connection = self.connection
        if not connection:
            return

        sample_rate, audio_frame = frame
        if audio_frame.size == 0:
            return
        now = time.monotonic()
        trace = os.getenv("REACHY_MINI_TRACE_VAD_INPUT") == "1" and now >= getattr(self, "_vad_trace_after", 0)
        if trace:
            self._vad_trace_after = now + 1.0
            trace_shape, trace_dtype = audio_frame.shape, str(audio_frame.dtype)

        capture = self._pcm_capture
        capture_source = None
        if capture is not None and sample_rate == self.SAMPLE_RATE and capture.accepts(now):
            capture_source = (audio_frame.shape, str(audio_frame.dtype))

        # Normalize to contiguous mono Int16 (SDK float32 (N,2) or browser Int16 (1,N)/(N,)).
        audio_frame = np.asarray(audio_frame)
        trace_channels = None
        if audio_frame.ndim == 2:
            # channels-last convention
            if audio_frame.shape[1] > audio_frame.shape[0]:
                audio_frame = audio_frame.T
            if trace:
                normalized = audio_to_int16(audio_frame).astype(np.float32) / 32768
                trace_channels = np.sqrt(np.mean(normalized * normalized, axis=0)).tolist()
            # Multiple channels -> Mono channel; (N,1) also flatten via [:, 0]
            audio_frame = audio_frame[:, 0]

        audio_frame = audio_to_int16(audio_frame)
        audio_frame = np.ascontiguousarray(audio_frame.reshape(-1), dtype=np.int16)
        if audio_frame.size == 0:
            return

        if self.deps.people is not None:
            self.deps.people.receive_audio_frame(int(sample_rate), audio_frame)

        # Send to the realtime input buffer (guard against races during reconnect).
        audio_clock = self._input_audio_clock
        try:
            pcm_bytes = audio_frame.tobytes()
            audio_message = base64.b64encode(pcm_bytes).decode("utf-8")
            media = getattr(self.deps.reachy_mini, "media", None)
            audio_client = getattr(media, "audio", None)
            if audio_clock is not None:
                audio_clock.append(sample_rate, audio_frame.size, now)
            await connection.input_audio_buffer.append(audio=audio_message)
            if capture is not None and capture_source is not None:
                capture.append(
                    pcm_bytes,
                    PCMChunk(
                        now,
                        time.monotonic(),
                        audio_frame.size,
                        *capture_source,
                        id(audio_client),
                        id(connection),
                        audio_clock.samples if audio_clock is not None and audio_clock.valid else None,
                    ),
                )
            if trace:
                pcm = audio_frame.astype(np.float32) / 32768
                logger.info(
                    "HF VAD input append mono=%.6f rate=%d source_shape=%s source_dtype=%s "
                    "selection=channel_0_if_stereo channel_rms=%s pcm_samples=%d pcm_rms=%.5f pcm_peak=%.5f append_ms=%.1f",
                    now,
                    sample_rate,
                    trace_shape,
                    trace_dtype,
                    trace_channels,
                    pcm.size,
                    float(np.sqrt(np.mean(pcm * pcm))),
                    float(np.max(np.abs(pcm))),
                    (time.monotonic() - now) * 1000,
                )
            self._last_sdk_mic_client = audio_client
            self._last_sdk_mic_at = time.monotonic()
        except asyncio.CancelledError:
            if audio_clock is not None:
                audio_clock.valid = False
            raise
        except Exception as e:
            if audio_clock is not None:
                audio_clock.valid = False
            # Append failures were previously debug-only and hid silent STT outages.
            logger.warning("Dropping audio frame before HF append (%s)", e)
            return

    async def shutdown(self) -> None:
        """Shutdown the handler."""
        # Unblock the response sender worker so it can exit
        self._response_done_event.set()

        # Stop background tool manager tasks (listener + cleanup)
        await self.tool_manager.shutdown()

        await self._cancel_partial_transcript_task()

        if self.connection:
            try:
                await self.connection.close()
            except ConnectionClosedError as e:
                logger.debug(f"Connection already closed during shutdown: {e}")
            except Exception as e:
                logger.debug(f"connection.close() ignored: {e}")
            finally:
                self.connection = None

        # Clear any remaining items in the output queue
        while not self.output_queue.empty():
            try:
                self.output_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def get_available_voices(self) -> list[str]:
        """Return the available Hugging Face voices."""
        return get_available_voices()

    async def _build_realtime_client(self) -> AsyncOpenAI:
        """Build the Hugging Face OpenAI-compatible realtime client."""
        configured_bearer_token = (config.HF_TOKEN or "").strip()
        connection_selection = get_hf_connection_selection()
        direct_realtime_url = get_hf_direct_ws_url()
        if connection_selection.mode == HF_LOCAL_CONNECTION_MODE:
            if not direct_realtime_url:
                raise RuntimeError("HF_REALTIME_WS_URL must be set when HF_REALTIME_CONNECTION_MODE=local")
            client, connect_query = _build_openai_compatible_client_from_realtime_url(
                direct_realtime_url,
                configured_bearer_token,
            )
            self._realtime_connect_query = connect_query
            logger.info("Using direct Hugging Face realtime endpoint %s", direct_realtime_url)
            return client

        session_url = connection_selection.session_url
        if not session_url:
            raise RuntimeError("Built-in Hugging Face session proxy URL is unavailable")
        if direct_realtime_url:
            logger.info("HF_REALTIME_CONNECTION_MODE=deployed; ignoring HF_REALTIME_WS_URL.")

        bearer_token = configured_bearer_token or (get_token() or "").strip()
        allocator_headers = {"User-Agent": "reachy-mini-conversation-app"}
        if bearer_token:
            allocator_headers["X-Reachy-Mini-Authorization"] = f"Bearer {bearer_token}"
        allocator_payload: dict[str, str] = {}
        try:
            hardware_id = self.deps.reachy_mini.client.get_status(wait=False).hardware_id
        except (AssertionError, ConnectionError, TimeoutError) as e:
            logger.warning("Daemon status unavailable for realtime session allocation: %s", e)
        else:
            if hardware_id:
                allocator_payload["hardware_id"] = hardware_id

        async with httpx.AsyncClient(timeout=10.0) as http_client:
            response = await http_client.post(session_url, headers=allocator_headers, json=allocator_payload)
            response.raise_for_status()
            payload = response.json()

        connect_url = payload.get("connect_url")
        if not isinstance(connect_url, str) or not connect_url:
            raise RuntimeError(f"Session allocator response did not contain a valid connect_url: {payload!r}")

        parsed_connect_url = parse_hf_realtime_url(connect_url)
        if not parsed_connect_url.has_realtime_path:
            raise ValueError(f"Expected realtime connect URL ending with /realtime, got: {connect_url}")

        logger.info("Allocated realtime session %s", payload.get("session_id") or "<unknown>")
        client, connect_query = _build_openai_compatible_client_from_realtime_url(
            connect_url,
            bearer_token,
        )
        self._realtime_connect_query = connect_query
        return client
