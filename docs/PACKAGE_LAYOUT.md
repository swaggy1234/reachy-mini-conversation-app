# Package layout (M1)

Date: 2026-11-20  
Scope: first approved reorganization only — behavior-preserving.

## Packages added

| Package | Responsibility | Motors / hardware |
|---------|----------------|-------------------|
| `attention/` | Speaker-evidence classification for `MultipartyAttentionPolicy` | None — evidence only |
| `simulation/` | Isolated virtual-crowd scenarios and metrics | None — never imports MovementManager |

`multiparty_attention.MultipartyAttentionPolicy` remains a top-level module until **M2** (not started).

## Canonical imports

```python
from reachy_mini_conversation_app.attention.speaker_evidence_adapter import (
    SpeakerEvidenceAdapter,
    AudioObservation,
    VisualObservation,
    DoAFaceClaim,
    SpeakerFaceEvidence,
)

from reachy_mini_conversation_app.simulation.crowd_sim import (
    CrowdSimulator,
    run_all_scenarios,
    IsolatedAttentionAdapter,
)
```

## Compatibility shims (old paths)

These remain so callers do not break. They alias `sys.modules` to the canonical
module object (no duplicated mutable state):

| Old path | Canonical path |
|----------|----------------|
| `reachy_mini_conversation_app.speaker_evidence_adapter` | `attention.speaker_evidence_adapter` |
| `reachy_mini_conversation_app.multiparty_crowd_sim` | `simulation.crowd_sim` |

Callers still using old paths (intentionally unchanged in M1):

- `people.py` (dry-run wiring only; flag default `0`)
- `scripts/crowd_sim_server.py`
- `scripts/multiparty_dryrun_probe.py`
- `tests/test_speaker_evidence_adapter.py`
- `tests/test_multiparty_crowd_sim.py`

## Relation to MultipartyAttentionPolicy

```
sensors / sim claims
        │
        ▼
SpeakerEvidenceAdapter  ──►  SpeakerFaceEvidence / SpeakerEvidence
        │
        ▼
MultipartyAttentionPolicy  ──►  gaze / speaker / addressee decision
        │
        ▼
(when flag=0) dry-run log / overlay only
(when flag=1) preferred_person into MovementManager  [not enabled in cleanup]
```

Simulation uses `IsolatedAttentionAdapter` + the same `SpeakerEvidenceAdapter`
semantics. Synthetic tracks never enter production face tracking or the
identity database.

## Isolation guarantees

- `simulation.crowd_sim` must not import `PeopleGaze`, `MovementManager`,
  camera pipelines, or identity stores.
- Interactive UI: `scripts/crowd_sim_server.py` on `:8767` only.
- Production Face Insight `:8765` is untouched by this packaging step.
- `REACHY_MINI_MULTIPARTY_ATTENTION` defaults to off (`0`).

## Rollback

From the nested app repo on `checkpoint/cleanup-2026-11-20`:

```bash
git revert <m1-commit-sha>
```
