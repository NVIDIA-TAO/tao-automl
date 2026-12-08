# Verification

Install the package into a virtual environment before running checks; this
includes the private shared-core modules packaged from their canonical source.
Do not force `PYTHONPATH=src` ahead of an installed wheel.

## Actual-training acceptance

```bash
python -m pytest -q tests/functional
```

These three workflows use small data and real training. No GPU, model download
or live LLM credential is required. Linux Bubblewrap and the installed project
dependencies (including TAO SDK and scikit-learn) are required.

| Workflow | Model and objective | Feature coverage |
| --- | --- | --- |
| Classification | Minibatch logistic training, maximize accuracy | Two research generations, config-only and unexposed-capability recipes, isolated source patch, parallel micro/full Bayesian HPO, matched-seed confirmation, storage/submission interruption recovery, export and idempotent resume |
| Regression | Gradient-trained regression, minimize RMSE | Different trainer/config/evaluator, source-changing recipes, measured composition, micro/full HPO, confirmation, frozen final evaluation, export and resume |
| Conventional HPO | Random forests on bundled Iris data | SDK child-process execution, Bayesian recommendations, metric ingestion, persisted outputs and winner selection |

Only research responses are recorded. Training, checkpoint save/reload, metrics,
feasibility gates and optimizer calls are real. Each workflow produces a
`functional_report.json` in its pytest temporary directory. Improvement is not
fabricated or required to demonstrate correct orchestration.

## Compatibility and recovery

The repository also retains focused scheduler-recovery and upstream
resume-identity checks. Run the installed package's complete TAO suite with:

```bash
python -m pytest -q tests
```

To also verify training in a fresh isolated virtual environment with a downloaded
public scikit-learn package, set `TAO_AUTOML_RUN_NETWORK_E2E=1` for that command.
This optional check needs package-index access.

The independent package has its own checks:

```bash
python -m pytest -q packages/automl-core/tests
```

See [contributing](../CONTRIBUTING.md) for editable/wheel installation, lint,
license, secret scanning and DCO requirements.

These bounded checks do not certify live research quality, production GPU
performance, cluster administration or a production accuracy gain.
