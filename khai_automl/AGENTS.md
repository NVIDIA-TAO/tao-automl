# AGENTS.md — khai_automl (tao-automl)

## Repository responsibility

Own the HPO gear (the `hpo` workflow): its declarations (`gear/gear.yaml`, `gear/steps.yaml`,
`gear/components.yaml`, `gear/workflows/`), its rules (`gear/decisions/`: the trial proposer
`hpo.propose` and the `propose_trial` layout `hpo.propose_trial.layout`), the `khai.stacks`
plug-in that registers them (`ops/plugin.py`), the hpo image (`docker/`) and the gear's skill
(`.agents/skills/khai-hpo-gear/`). Shared contracts live in tao-khai's `khai.core.cv`; the operation
container and the `decide` flow in tao-khai's `khai.op`. tao-khai names no gear.

## The folder

| path | runs where | may import | must not import | found through |
|---|---|---|---|---|
| `gear/decisions/` | the hpo image, in a `decide` Job | the standard library, `khai.core`, `khai_automl.gear` | `khai.harness`, `khai.op`, other gear packages, numeric libraries | `Registries.decisions` (filled by `ops/plugin.py`) |
| `ops/` | the hpo image | `khai.core`, `khai.op`, `khai_automl.gear` | `khai.harness`, other gear packages | entry point `khai.stacks` "hpo" |
| `gear/*.yaml`, `gear/workflows/` | data, carried in the describe document | - | - | `StackPlugin.gear_root` |
| `tests/` | the developer's machine | `khai.core`, `khai.op`, `khai_automl` | `khai.harness`, other gear packages | `make test` |

- A rule is pure: JSON in, JSON out, the same answer for the same input. It reads no file and
  loads no model: the bound model's configuration (schema, defaults, tunable ranges) arrives in
  the request. Neither rule asks a question (`Decision.point` is `None`).
- The image runs only `decide` Jobs. A trial is the workflow's `train` and `evaluate` steps, Jobs
  of the model's stack.
- A decision is declared in three places that must agree: `gear.yaml` names the component of a
  decision point (`hpo.propose`) and `steps.yaml` the component that lays out a step type
  (`layout: hpo.propose_trial.layout`; a layout is no decision point),
  `components.yaml` holds its request and result schemas, `gear/decisions/__init__.py` its
  function. `ops/plugin.py` joins them and fails when one is missing.
- The method names (`random`, `grid`, `bayesian`) are the gear's own: `gear/decisions/methods.py`.
  The search-space shape is tao-khai's (`khai.core.cv.config.tuning`).
- `gear/decisions/sampler.py` and `bayesian.py` were moved as they are from tao-khai. A change to
  what they return changes the golden proposals (`tests/gear/fixtures/golden_propose.json`):
  record them again only for an intended change, and say so in the commit.
- Keys the spec defines and tao-khai's checker does not know yet are listed in
  `tests/gear/test_declarations.py` (`REFUSED`); drop a key from the list when tao-khai learns it.
- Keep imports free of I/O. The plug-in reads the YAML files when it registers, not on import.

## Commits and tests

Title `[KHAI-<id>][<Type>] <title>`, `git commit -s`, no `Co-Authored-By`; commit locally, never
push (this is a public clone). `make dev` builds the venv — `khai` comes from the Makefile's `KHAI_SPEC` (editable
`$(TAO_KHAI)/khai` when its `pyproject.toml` is there, else `khai[op]@git+…tao-khai.git@$(KHAI_REF)`, `KHAI_REF ?= khai`; a wheel path or `KHAI_INDEX_URL` work too); `make test` runs the tests;
`make wheels` builds the wheels; `make image` builds the hpo image from the `dist/` wheels.

- The plug-in declares its khai API majors as `khai_api={"op": <khai.op.api major>, "core": <khai.core.cv.api major>}` on the `StackPlugin` in `ops/plugin.py`; `plugins.active()` refuses a plug-in that declares none or the wrong majors — bump the declaration with the API the plug-in builds against.
