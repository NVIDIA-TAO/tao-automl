# AGENTS.md — khai_automl (tao-automl)

## Repository responsibility

Own the AutoML part of the CV work's documentation: the HPO gear's skill
(`skills/khai-hpo-gear/`). The HPO gear's rules (the `hpo` workflow's steps and its deterministic
trial proposer) are khai's — tao-khai `khai/harness/cv/runner/gears/hpo_gear/` — and change there,
with their tests (`khai/tests/harness/cv/test_cv_gear_hpo_*.py`). Shared contracts live in
tao-core's `khai` (`khai.core.cv`, `khai.harness.cv`); the operation container in tao-core's
`khai.op`.

## The folder

- No code: the HPO gear has no ops (a trial is the workflow's `train`/`evaluate` steps of the
  model stack), so this package has no `ops/`, no stack entry point, no `docker/` and, since the
  rules moved to khai, no `gear/` and no `khai.gears` entry point.
- The workflow and step catalog files live in tao-core (`khai/core/cv/workflows/hpo_gear/hpo.yaml`,
  `khai/core/cv/workflows/steps/hpo_gear.yaml`).

## Commits and tests

Title `[KHAI-<id>][<Type>] <title>`, `git commit -s`, no `Co-Authored-By`; commit locally, never
push (this is a public clone). `make dev` builds the venv; `make test` runs the package guard;
`make wheels` builds the wheels.

## Licences

- Every `.py` and `.sh` file starts with the SPDX header (`# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.` and `# SPDX-License-Identifier: Apache-2.0`), after any shebang. Files with their own third-party or full-text licence header keep it.
- Add a third-party dependency only if it is under Apache-2.0, MIT or BSD; ask before adding one under any other licence.
