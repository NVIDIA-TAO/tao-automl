# khai-automl

The KHAI AutoML gear for TAO: today the **HPO gear** — sequential hyperparameter search.

The HPO gear's rules are khai's own: `khai.harness.cv.runner.gears.hpo_gear` in tao-khai provides
the `propose_trial` step of the `hpo` workflow and registers the deterministic `hpo.propose`
trial-proposer component: each round of the workflow proposes one configuration from the bound
model's declared search space (`automl` markers on its `ExperimentConfig`), trains the start
checkpoint with it through the model stack's `train` op, evaluates on the proxy set and keeps
the better checkpoint. Its tests are khai's (`khai/tests/harness/cv/test_cv_gear_hpo_*.py`).

This folder (both the project root and the import package `khai_automl`) now holds only the
gear's skill (`skills/khai-hpo-gear/`): the HPO gear has no ops, so no code is left here, and no
`khai.gears` entry point is published. TAO's own tree is untouched.

```bash
cd khai_automl
make dev      # venv + editable installs (needs the tao-core submodule: git submodule update --init tao-core)
make test     # the package guard
make wheels   # the khai-automl and khai wheels
```
