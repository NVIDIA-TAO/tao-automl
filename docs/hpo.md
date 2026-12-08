# Hyperparameter optimization

[Documentation](README.md)

HPO searches an existing trainer-supported configuration space. It does not
generate trainer code. For new recipe discovery, use [Discovery Mode](discovery-mode.md).

## Run a local example

Install `'.[virtualenv]'` from the repository in a fresh virtual environment,
then run:

```bash
python examples/virtualenv_random_forest/run.py \
  --venv-path "$VIRTUAL_ENV" --work-dir /tmp/my-random-forest-search \
  --recommendations 4
```

This fits real random forests on scikit-learn's bundled Iris data, executes
through the TAO SDK and reports measured accuracy. No GPU or LLM is needed.
Use a new work directory. See the [example](../examples/virtualenv_random_forest/README.md).

## Connect your trainer

Use `AutoMLRunner` when TAO SDK should launch jobs for you. Supply a model action
directory with these files:

- `references/skill_info.yaml`: action, execution command, inputs and outputs;
- `references/spec_template_train.yaml`: base configuration;
- `schemas/train.schema.json`: parameter types, ranges and searchable fields.

A Python-script action can use a virtual environment; container actions can use
an SDK backend such as SLURM, Kubernetes, Lepton, Docker or Brev. A model-specific
action is integration metadata, not an LLM-generated shell command.
See [virtual-environment execution](virtualenv-execution.md) for an executable contract.

```python
from tao_automl.runner import AutoMLRunner
from tao_sdk.platforms.virtualenv import VirtualEnvSDK

sdk = VirtualEnvSDK(venv_path="/work/model-venv", work_dir="/work/jobs")
runner = AutoMLRunner(sdk=sdk, skill_dir="/work/model-action", poll_interval=1)
result = runner.run(
    automl_settings={
        "algorithm": "bayesian",
        "metric": "accuracy",
        "direction": "maximize",
        "automl_max_recommendations": 10,
        "run_baseline": False,
        "run_final_evaluation": False,
    },
    automl_hyperparameters=["model.n_estimators", "model.max_depth"],
    workspace_path="/work/search",
    gpu_count=0,
)
```

Replace paths and parameter names with your action's schema. Metric extraction
must return the declared objective; missing or nonfinite values are failures,
not invented scores.

## Choose an optimizer

| Family | Available engines | Important constraint |
| --- | --- | --- |
| Model-based | Bayesian, BFBO | Use a meaningful bounded search space |
| Multi-fidelity | Hyperband, BOHB, ASHA, DEHB, Hyperband-ES | Fidelity and checkpoint continuation must be valid for the trainer |
| Population-based | PBT | Checkpoints must be compatible across permitted mutations |
| LLM-assisted | LLM Brain, Hybrid, AutoResearch; optional range narrowing | Configure the LLM endpoint, credentials and call budget |

Discovery uses these engines internally; `discovery` is not a BrainFactory
algorithm. Explicit metric direction avoids reliance on metric-name conventions.

## Keep data and objectives explicit

Use training data for weight updates and validation for optimization. Keep final
test results out of HPO and checkpoint selection. Declare secondary metrics,
constraints or multi-objective settings when those are part of the comparison;
do not turn missing metrics into zero.

Use an external JSON search schema for arbitrary trainers. Searchable numeric
leaves use `minimum`/`maximum`; categorical leaves use `enum`.
`automl_enabled: true` selects schema-default fields when no explicit parameter
list is supplied. Base values and candidate types must satisfy the schema.

## Resume and inspect

Preserve the run's workspace, session identity, base configuration and optimizer
state. Pass `resume=True` to the Python API or runner for an existing run.
Invalid, missing or ambiguous state fails before a new job is launched.
See [resume compatibility](resume-compatibility.md).

```python
from tao_automl import query_status

status = query_status("/work/the-actual-run-directory")
print(status["progress"])
print(status["best"])
```

The runner may create a run-specific subdirectory; inspect the actual directory
returned by your run, not only its parent.

For orchestration you already own, use the [AutoML Python API](api.md) to request
recommendations and report results without delegating job launch.
