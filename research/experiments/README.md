# Experiments (non-production)

These directories are **research / validation only**. They must not write to the identity SQLite DB or become a second motor controller.

| Experiment | Default port | Relation to production |
|------------|-------------:|------------------------|
| `active_speaker/` | 8767 | DoA bridge / LR-ASD; **conflicts** with crowd sim on the same port |
| `insightface/` | (own app) | Isolated recognition UI |

Production Face Insight remains at **:8765** (`reachy_mini_conversation_app`).  
Isolated multiparty crowd simulator also uses **:8767** (`scripts/crowd_sim_server.py`) — run only one :8767 consumer at a time.

See `docs/CODEBASE_AUDIT.md` for the full map.
