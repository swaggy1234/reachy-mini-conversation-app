"""Isolated multiparty crowd simulation (hardware-free).

Canonical modules in this package:
- ``simulation.crowd_sim`` — synthetic crowd scenarios and metrics for
  ``MultipartyAttentionPolicy`` via ``IsolatedAttentionAdapter``.

This package must never import MovementManager, PeopleGaze, camera pipelines,
or identity stores. It does not talk to physical motors. The optional
``scripts/crowd_sim_server.py`` UI on :8767 is the only process that loads it
for interactive review.
"""
