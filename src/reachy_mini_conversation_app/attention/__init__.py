"""Attention helpers that feed MultipartyAttentionPolicy.

Canonical modules in this package:
- ``attention.speaker_evidence_adapter`` — classifies audio/visual observations
  into speaker evidence (DoA / sole-visible never count as verified).
- ``attention.doa_observation_service`` — process-local shared DoA poller /
  freshness cache (Phase A). Does not open camera/WebRTC or command motors.
- ``attention.doa_geometry`` — verified SDK angle convention + gaze proposal math.
- ``attention.voice_attention`` — wake-phrase × speech-interval DoA dry-run bridge
  (``REACHY_MINI_VOICE_ATTENTION=0`` by default; never commands motors).
- ``attention.doa_history`` — timestamped DoA ring buffer for delayed transcripts.
- Phase B mic: ``audio.browser_robot_audio`` (``REACHY_MINI_ROBOT_AUDIO=off``
  by default; same Face Insight WebRTC peer, no second SDK client).

``multiparty_attention.MultipartyAttentionPolicy`` remains at the top-level
module until a later approved migration (M2). This package does not command
motors and does not import MovementManager.
"""
