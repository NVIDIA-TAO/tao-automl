# AGENTS.md — khai_automl (tao-automl)

## Repository responsibility

Own the AutoML part of the CV work: the `khai.gears` rules package `khai_automl.gear` — today the
HPO gear (the `hpo` workflow's steps and its deterministic trial proposer). Shared contracts live
in tao-core's `khai` (`khai.core.cv`, `khai.harness.cv`); the operation container in tao-core's
`khai.op`.

## The folder

| folder | runs where | may import | must not import | installed by | found through |
|---|---|---|---|---|---|
| `khai_automl.gear` | the agent host | `khai.core.cv`, `khai.harness.cv` | `ops`, `khai_runtime`, other gear packages, NumPy, PyTorch, PIL, SciPy, cv2 | `khai-automl` | `khai.gears` "hpo_gear" |

- The gear decides which configuration each trial trains with; a trial itself is the workflow's
  `train`/`evaluate` steps of the model stack — this package starts no Jobs and has no `ops/`,
  no stack entry point and no `docker/`.
- The workflow and step catalog files live in tao-core (`khai/core/cv/workflows/hpo_gear/hpo.yaml`,
  `khai/core/cv/workflows/steps/hpo_gear.yaml`): the loaders scan those folders and cannot read
  them from a declaration yet (phase-2 work).
- Keep imports free of I/O and optional GPU initialization.

## Commits and tests

Title `[KHAI-<id>][<Type>] <title>`, `git commit -s`, no `Co-Authored-By`; commit locally, never
push (this is a public clone). `make dev` builds the venv; `make test` runs the gear tests;
`make lint` runs lint-imports; `make wheels` builds the wheels.
