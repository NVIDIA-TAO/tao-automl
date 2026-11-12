# khai-automl

The KHAI AutoML gear for TAO: today the **HPO gear** — sequential hyperparameter search.

`khai_automl.gear` is a `khai.gears` rules package for the agent host. It provides the
`propose_trial` step of the `hpo` workflow and registers the deterministic `hpo.propose`
trial-proposer component: each round of the workflow proposes one configuration from the bound
model's declared search space (`automl` markers on its `ExperimentConfig`), trains the start
checkpoint with it through the model stack's `train` op, evaluates on the proxy set and keeps
the better checkpoint.

This folder is both the project root and the import package `khai_automl` (the same layout as
the other KHAI gear folders). It depends only on `khai` (tao-core) and imports only
`khai.core.cv` and `khai.harness.cv`. TAO's own tree is untouched.

```bash
cd khai_automl
make dev      # venv + editable installs (needs ../../tao-khai checked out)
make test     # the gear tests
make lint     # lint-imports
make wheels   # the khai-automl and khai wheels
```
