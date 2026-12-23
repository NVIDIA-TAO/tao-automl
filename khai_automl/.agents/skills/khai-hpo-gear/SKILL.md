---
name: khai-hpo-gear
description: Use when running or debugging the HPO gear's sequential hyperparameter search (the hpo workflow, the propose decision, the trial layout) - what each step does, what is decided, and what is not built yet.
---

# khai-hpo-gear

The HPO gear: sequential hyperparameter search over a bound model's declared search space (the
`hpo` workflow).

## What this package is

The gear's home is `khai_automl` (tao-automl): its declarations (`gear/gear.yaml`,
`gear/steps.yaml`, `gear/components.yaml`, `gear/workflows/hpo.yaml`) and its rules
(`gear/decisions/`). The rules run in the hpo image as `decide` Jobs; they are pure functions
that import only the standard library and `khai.core`. The image runs no training: a trial is
the workflow's own `train` and `evaluate` steps of the model's stack. The gear decides which
configuration each trial trains with.

## The `hpo` workflow

`gear/workflows/hpo.yaml`.

| Section | Steps |
|---|---|
| baseline | `evaluate` the start checkpoint on the proxy set |
| round, up to `trials` | `propose_trial` (this gear) → `train` of the start checkpoint with `tuning: hyperparameters` → `evaluate` on the proxy set → `keep_best` |
| final | the best checkpoint is the run's result |

Settings: `trials` (1–50, default 8), `space` (changes to the model's default search space),
`method` (`random`, `grid` or `bayesian`), `seed`, `default_first` (trial 1 trains the model's
defaults), `epochs` (fixed epochs per trial; omit for the model default), `max_failed_trials`
(failed trials tolerated before the run stops; `round_failures`).

## Steps of this gear

| Step | What it does | Laid out by | Component | Stops the rounds when |
|---|---|---|---|---|
| `propose_trial` | Asks the trial proposer for the round's configuration and gives it to the round's `train` step as `hyperparameters`. | the layout decision `hpo.propose_trial.layout` | `hpo.propose` | a proposal that fails (no valid configuration left) counts as a failed round under `round_failures` |

## The layout decision

`hpo.propose_trial.layout` (`gear/decisions/layout.py`) returns the step's `build` list and the
gear's run state (`hpo_space`, `trial_history`). When the state holds no space yet it resolves
the run's search space — the model's tunable ranges with the workflow's `space` changes — and
refuses, before any trial: a model with no configuration schema, an invalid space, a grid the
trials do not cover exactly, a workflow that fixes `epochs` while the space tunes them, and
method `bayesian` without a KPI objective. After round 1 it adds the round before to the
history: links to that round's proposal and evaluation, null when the step has no result.

## The trial proposer

`hpo.propose` (`gear/decisions/propose.py` over `sampler.py` and `bayesian.py`) is
deterministic: the same request always proposes the same values.

- Trial 1 with `default_first` returns the empty configuration (the model's defaults).
- `random` draws seeded by `(seed, trial, attempt)`, skipping configurations already in
  `history`, up to `sample_attempts`.
- `grid` returns the point of the trial's index in the cartesian product of the space, in sorted
  path order.
- `bayesian` fits a Gaussian process to the scored trials and proposes the candidate with the
  best expected improvement (the result carries `acquisition`); with fewer scored trials than
  `initial_trials` it proposes what `random` would.
- Every proposal is checked as a full trial config against the model's configuration, which
  arrives in the request (`configuration`: schema, defaults, tunable ranges). A request without
  one is checked against the space's own types and bounds.

## Search spaces

A model declares its tunable fields with `automl` markers (`Tunable` in
`khai.core.cv.config.tuning`) on its configuration; its image's describe document carries the
schema, the defaults and the tunable ranges. The gear's defaults (`gear.yaml` `defaults`) are
`grid_points`, `sample_attempts`, the `bayesian` settings and `budget_splits` (the share of a
stage's GPU budget for the search and the reserve; no rule reads it yet); a space may set its own
`grid_points` and `sample_attempts`. A site overrides one under `gears.hpo_gear.<key>` of its CV
defaults.

## Not built yet

| What | Behaviour |
|---|---|
| Multi-fidelity search (early stopping of trials) | not built; every trial trains to the end |
| Agent-decided proposals | not built; the proposer is a coded deterministic rule and never asks |
| Cross-field checks of a model's configuration | not run here; a proposal is checked against the configuration's JSON Schema only |
