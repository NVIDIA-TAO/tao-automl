# Fitted CPU regression example

The functional training test copies the regression command-adapter fixture and
overlays these four source files. Its tiny invented CSV splits remain unchanged.
The base sources remain adapter assets; the actual acceptance run always applies
this fitted-training overlay. Run it with:

```bash
python -m pytest -q tests/functional/test_training.py::test_regression_training_end_to_end
```

This overlay applies full-batch momentum gradient descent to slope and intercept,
saves the fitted parameters and optimizer/scheduler state, measures each epoch,
and independently checks uninterrupted versus checkpoint-restored next updates.
Only training rows determine updates; exploration rows select the measured best
epoch. Explicit confirmation refits the unchanged full horizon using TRAIN only,
selects its endpoint, then the existing standalone evaluator measures the proper
confirmation split. Final evaluation never trains. The legacy fixture's selected
filename remains `metric_best.json`; its confirmation metadata truthfully states
`fixed_training_horizon`, not a validation-selected epoch.

The recorded research provider drives the genuine ResearchEngine, critic/planner,
compatible composition, recipe-local micro-HPO and existing Bayesian BrainFactory
full-HPO. No live provider, GPU, public dataset, or generalization claim is involved.
The loss source mutation changes both loss and its applied gradient; it is not an
evaluation-only score adjustment. CPU runtime and memory are measured, not GPU
estimates mislabeled as observations.
