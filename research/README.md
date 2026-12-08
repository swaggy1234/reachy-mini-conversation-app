# Research: learning Reachy's gaze policy from its own rules

Behaviour cloning on the per-frame policy logs written by the app (`REACHY_MINI_POLICY_LOG=1`, on in
`./start.sh --follow-voice` and `--all-tracking`). Run everything here **independently of the live robot app**:
these scripts only read log files.

Setup: `uv venv research/.venv --python 3.12 && uv pip install -p research/.venv -r research/policy_training/requirements.txt`,
then run from `research/policy_training/` with `../.venv/bin/python`.

## Data

Logs: `~/reachy_policy_logs/policy-YYYYmmdd-HHMMSS.jsonl` (one row per camera frame; never committed). The six
behaviour classes are mapped from the rules' reasons in `train_policy.GROUPS`. The final evaluation used two
sessions recorded on 8 December 2026 and never used for training (`policy-20261208-153408`,
`policy-20261208-162416`, frozen to 42,312 frames; SHA-256 in `results/frozen_eval/SHA256SUMS`). The lab keeps the
raw logs locally; without them the scripts cannot be re-run, but every reported number is in `results/`.

## Pipeline and commands

| Step | Script | Output |
|---|---|---|
| First random-forest baseline (31 features, incl. the rules' own decisions) | `train_policy.py` | `results/metrics.json`, `agreement.png`, `confusion.png` |
| RF vs MLP, leakage checks | `compare_models.py` | `results/compare/` |
| Teacher-independent features (43), people memory v2 | `independent_features.py`, `eval_people_memory.py` | `results/people_memory.json` |
| RF / MLP / GRU, grouped 5-fold CV (60-s blocks, 10-s purge), held-out sessions | `social_policy_experiment.py --holdout <ids> --feature-version {1,2} --out results/social_v{1,2}` | `results/social_v*/`, models in `models/` (v1 in `models/v1/`) |
| Replay through the live shadow code, per-scenario agreement, calibration | `replay_validate.py --logs <dir> --models <dir> --sessions <ids> --calibrate <id> --out <dir>` | `replay_report.json`, frame caches |
| **Controlled v1 vs v2 on identical frozen frames (final result)** | `compare_frozen.py --v1 results/frozen_eval/v1 --v2 results/frozen_eval/v2` | `results/frozen_eval/comparison.json` |
| Limited GRU hybrid, pre-registered criteria | `hybrid_eval.py --replay results/frozen_eval/v{1,2}` | `results/frozen_eval/hybrid_v{1,2}/hybrid_report.json` |
| Richer targets (availability only, nothing trained) | `richer_targets.py` | `results/richer_targets/availability.json` |
| Live read-only shadow | `shadow_policy.py` (started automatically by the companion agent) | `shadow/<session>.jsonl`, `~/reachy_policy_logs/neural_status.json` |

To reproduce the final result from the raw logs: freeze the two sessions (`results/frozen_eval/logs/`, checksums
must match), run `replay_validate.py` once with `--models models/v1` and once with `--models models` into
`results/frozen_eval/v1` and `v2`, then `compare_frozen.py` and `hybrid_eval.py`. Replays take ~10 min per
version on a laptop at low priority.

## Final results (frozen)

Same 42,312 frames, v1 → v2: agreement with the rules RF 77.2% → 87.6%, MLP 75.4% → 85.6%, GRU 63.1% → 73.4%;
calibration error GRU 0.142 → 0.083, RF 0.099 → 0.083, MLP 0.106 → 0.132; behaviour switches per minute (rules
2.01) RF 3.7 → 8.5, MLP 4.5 → 6.2, GRU 3.3 → 4.3. Simulated arbiter (v2): would accept a learned label on 8.6% of
frames, 99.7% agreement, changes the executed behaviour on 0.03% of frames.

Limited GRU hybrid (one person and group turn-taking only; thresholds chosen on the first half of session
153408): v1 coverage 32.5%, agreement 50.1%, 108 false switches; v2 coverage 1.7%, agreement 75.6%, 18 false
switches. Both pass 3 of 6 criteria and **fail**; learned models stay in read-only shadow. Validation looked
perfect for v2 (81% coverage, 100% agreement) but did not hold later in the session.

Caveats: labels are the rule policy's own choices (imitation, not quality); data come from one lab and a few
people familiar with the system; 7 Bad Gaze corrections, none labelled.

`experiments/active_speaker/` is an earlier, separate prototype of visual active-speaker detection (LR-ASD, with
its own licence in `vendor/lrasd/LICENSE`); it is not used by the app.
