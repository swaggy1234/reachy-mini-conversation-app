"""Resolve active profile prompts and voice settings."""

import logging
from pathlib import Path

from reachy_mini_conversation_app.config import config, get_default_voice
from reachy_mini_conversation_app.memory import format_memory_for_prompt
from reachy_mini_conversation_app.people import current_speaker_card, has_personal_context
from reachy_mini_conversation_app.profile_store import (
    DEFAULT_PROFILE_NAME,
    ProfileDefinition,
    ProfileFormatError,
    read_profile,
    read_packaged_default_profile,
)


logger = logging.getLogger(__name__)

DEFAULT_GREETING_PROMPT = (
    "Start the conversation now with a brief, spontaneous greeting in character. "
    "Keep it to one sentence, invite the user in naturally, and vary the wording each time."
)

IDENTITY_PRIVACY_INSTRUCTIONS = (
    "Use the current person card to keep each person's identity and memories separate. "
    "Never claim a face profile or long-term memory was saved unless the person card confirms identification. "
    "If Local identity status reports a pending or failed save, explain it and ask for a repeat introduction when needed. "
    "A single visible person's clear self-introduction ('My name is ...' or 'I am ...') enrolls their face locally. "
    "Multiple people may be visible. The current speaker is separate from the visible attendee list. "
    "Use the current speaker attribution for saving facts, never the person named in a question or the largest face. "
    "If attribution is uncertain, ask one person to speak at a time; do not assign facts from their name alone. "
    "Answer questions about recognized visible attendees using their own labeled saved facts and speech notes; "
    "for example, Ruby's college belongs to Ruby, not to the person asking. Resolve 'the other person' only when unambiguous. "
    "Call address_people with group before presenting to everyone, or with a recognized person's exact name when addressing them. "
    "Group gaze visits visible faces slowly only when addressing the group or idle; while speaking to one person, gaze stays on that recipient. "
    "A reliably identified new speaker can take gaze; uncertain sound direction must not invent a speaker. "
    "Never apply another person's earlier conversation or notes to the current person. "
    "Use remember for preferences, plans, errands, and other useful facts the identified person shares, "
    "and forget or forget_guest when asked. Names alone must never retrieve someone else's memories. "
    "A remembered time such as an errand at 12:00 is a note, not an alarm or scheduled notification. "
    "Ask for the date and AM/PM if needed; do not invent them. "
    "Face recognition is best-effort personalization, never authentication. "
    "With voice identification enabled, an unambiguous self-introduction links the captured voice to that face. "
    "Without that option, explicit face-and-voice consent enrollment remains available. "
    "Face vectors and voice templates stay on this device; current-person names and notes are sent to the conversation backend. "
    "Keep the robot physically calm; use dance, emotion, or head-movement tools only when explicitly requested. "
    "Unnamed visible faces are Unknown. Greet a recognized arrival once, or ask one unknown speaker their name once. "
    "Do not repeat that greeting on later camera updates, and do not interrupt a sentence already being spoken. "
    "The head may follow someone who is not the current speaker."
)


def _active_profile() -> ProfileDefinition:
    return read_profile(config.REACHY_MINI_CUSTOM_PROFILE)


def get_session_instructions(instance_path: str | Path | None = None) -> str:
    """Return instructions for the active profile with memory context."""
    selected_profile = config.REACHY_MINI_CUSTOM_PROFILE
    profile_name = selected_profile or DEFAULT_PROFILE_NAME
    try:
        profile = _active_profile()
        instructions = profile.instructions.strip()
    except (FileNotFoundError, ProfileFormatError) as exc:
        logger.warning("Failed to load profile %r: %s", profile_name, exc)
        instructions = ""

    if not instructions and selected_profile and selected_profile != DEFAULT_PROFILE_NAME:
        logger.warning("Using bundled default instructions because profile %r is incomplete", selected_profile)
        try:
            instructions = read_packaged_default_profile().instructions.strip()
        except (FileNotFoundError, ProfileFormatError) as exc:
            raise RuntimeError("Default profile has no usable instructions") from exc
    if not instructions:
        raise RuntimeError("Default profile has no usable instructions")

    parts = [
        part
        for part in (
            current_speaker_card(),
            "" if has_personal_context() else format_memory_for_prompt(instance_path),
            IDENTITY_PRIVACY_INSTRUCTIONS,
            instructions,
        )
        if part
    ]
    return "\n\n".join(parts)


def get_session_voice(default: str | None = None) -> str:
    """Return the active profile voice or the backend default."""
    fallback = get_default_voice() if default is None else default
    try:
        return _active_profile().voice or fallback
    except (FileNotFoundError, ProfileFormatError) as exc:
        logger.warning("Failed to load the active profile voice: %s", exc)
        return fallback


def get_session_greeting_prompt() -> str:
    """Return the active profile greeting prompt or the app default."""
    try:
        return _active_profile().greeting or DEFAULT_GREETING_PROMPT
    except (FileNotFoundError, ProfileFormatError) as exc:
        logger.warning("Failed to load the active profile greeting: %s", exc)
        return DEFAULT_GREETING_PROMPT
