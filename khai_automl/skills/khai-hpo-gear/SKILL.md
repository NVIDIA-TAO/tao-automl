# khai-hpo-gear

The HPO gear's rules package: the steps and the trial proposer of the `hpo` workflow —
sequential hyperparameter search over a bound model's declared search space.

## What this package is

The HPO gear's rules are khai's own: `khai.harness.cv.runner.gears.hpo_gear` in tao-khai (once
`khai_automl.gear`, the `khai.gears` entry point `hpo_gear`, which khai no longer reads). It runs
on the agent host and imports only `khai.core.cv` and `khai.harness.cv`. It starts no Jobs: a
trial is the workflow's own `train` and `evaluate` steps of the model stack; the gear decides
which configuration each trial trains with.

## The `hpo` workflow

One workflow, a configuration file in khai: `khai/core/cv/workflows/hpo_gear/hpo.yaml`.

| Section | Steps |
|---|---|
| baseline | `evaluate` the start checkpoint on the proxy set (harness) |
| round, up to `trials` | `propose_trial` (this package) → `train` of the start checkpoint with `tuning: hyperparameters` (harness) → `evaluate` on the proxy set → `keep_best` |
| final | the best checkpoint is the run's result |

Settings: `trials` (1–50, default 8), `space` (changes to the model's default search space),
`method` (`random` or `grid`), `seed`, `default_first` (trial 1 trains the model's defaults),
`epochs` (fixed epochs per trial; omit for the model default), `max_failed_trials` (failed
trials tolerated before the run stops; `round_failures`).

## Steps of this package

| Step | What it does | Runs | Component | Op | Stops the rounds when |
|---|---|---|---|---|---|
| `propose_trial` | Resolves the run's search space at build time (`prepare`), then per round asks the registered trial proposer for the next configuration and gives it to the round's `train` step as `hyperparameters`. | in-process | `hpo.propose` | none | a proposal that fails (no valid configuration left) counts as a failed round under `round_failures` |

## The trial proposer

`hpo.propose` is a deterministic in-process component (tao-khai
`khai/harness/cv/runner/gears/hpo_gear/decisions/propose.py` over `decisions/sampler.py`):

- Trial 1 with `default_first` returns the empty configuration (the model's defaults).
- `random` draws seeded by `(seed, trial, attempt)` — the same request always proposes the same
  values — skipping configurations already in `history`, host-validated up to
  `sample_attempts` (a declared model's values are checked as a full trial config through its
  `ExperimentConfig`; other models through the space's own types and bounds).
- `grid` enumerates the cartesian product of the space in sorted path order; `prepare` fails
  the build when the grid cannot fill the trials.

## Search spaces

A model declares its tunable fields with `automl` markers (`Tunable` in
`khai.core.cv.config.tuning`) on its `ExperimentConfig`; the manifest's `config_schema` carries
them. `prepare_propose_trial` reads that schema (`khai.core.cv.config.tuning.default_space`),
applies the workflow's `space` changes (`merge_space`) and rejects an invalid space, a grid
that cannot fill the trials, or a workflow that fixes `epochs` while the space tunes them —
all before any Job runs.

## Not built yet

| What | Behaviour |
|---|---|
| Guidance beyond `random`/`grid` (Bayesian, multi-fidelity) | not built; `method` accepts only the two |
| Agent-decided proposals | not built; the proposer is a coded deterministic component |
