"""Attention helpers that feed MultipartyAttentionPolicy.

Canonical modules in this package:
- ``attention.speaker_evidence_adapter`` — classifies audio/visual observations
  into speaker evidence (DoA / sole-visible never count as verified).

``multiparty_attention.MultipartyAttentionPolicy`` remains at the top-level
module until a later approved migration (M2). This package does not command
motors and does not import MovementManager.
"""
