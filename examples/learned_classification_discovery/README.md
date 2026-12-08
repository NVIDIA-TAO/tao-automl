# Learned classification, offline Discovery example

This example trains a binary logistic classifier using genuine minibatch
gradients and momentum. Accuracy is computed from the resulting checkpoint's
predictions. There are no scripted accuracy formulas, pretrained weights or
model downloads. The four small, fixed CSV splits are invented data, not a
benchmark.

Only the research engine is a recorded test double. It proposes two recipes in
generation zero (a public learning-rate change and existing momentum not exposed
in public HPO), then an isolated source patch in generation one. The latter adds
a trainable feature coordinate; it does not encode predictions or metric values.
The second wave refuses to run without the controller's committed measured
first-wave feedback. The proposals are pedagogical fixtures, not independently
discovered scientific contributions or live proposer/critic evidence.

The unchanged Discovery engine performs compiler authentication, real feasibility
gates, two micro-HPO trials per recipe, portfolio selection, two full Bayesian HPO
trials per selected recipe, and matched baseline/candidate confirmation at seeds
3 and 7. Its existing Bayesian optimizer is used; this example implements no
search engine. A candidate need not improve to pass the integration test. Failed
gates and inferior candidates remain in the workspace.

## Run

Use an environment with the project's existing dependencies installed and Linux
Bubblewrap available. No additional dependency or network access is needed:

```bash
python examples/learned_classification_discovery/demo.py --workspace /tmp/fresh-learned-classification
python -m pytest -q tests/functional/test_training.py::test_classification_training_end_to_end
```

The command requires a fresh workspace. It writes only there; the original
trainer and datasets are not patched. The test also verifies a completed
zero-work resume. This is a bounded CPU example: one declared CPU, zero
accelerators, 10-second logical trial deadline, at most two measured generations,
three proposed recipes, two micro and two full trials, a 0.5 CPU-hour application
envelope and 128 physical-command slots. The historic policy field named
`micro_hpo_gpu_hours_per_recipe` is 0.02; the stock controller explicitly uses
CPU-hours for this CPU-only problem. These are ceilings, not measured costs.

## Scientific boundaries

- Only training labels update weights. Exploration accuracy chooses checkpoints
  during exploration; immutable standalone evaluation checks the recorded best
  checkpoint observation.
- Confirmation uses the fixed final epoch and never consults exploration or
  confirmation labels while training. Candidates and the baseline use the same
  two seeds, split, full 12-epoch horizon and evaluator. Final-test evaluation is
  disabled; final-test data is excluded from research and training sandboxes.
- Checkpoints contain weights, momentum velocity and learning rate, manual
  scheduler horizon/cursor, epoch, update count, RNG state, config and checkpoint
  selection state. A fresh resumed continuation must exactly match uninterrupted
  training for all of these and every scientific learning-curve value. Only
  measured elapsed times and resource observations are excluded from replay
  equality. These checks execute in the required runtime feasibility harness.
- The trusted harness is source-pinned separately from recipe patch authority.
  It executes actual forward/loss/gradient/update, save/reload/resume, and reports
  the training-time checkpoint metric; the core performs independent evaluator
  parity. Source-changing recipes also execute a fixed operator-owned focused
  test. No LLM-authored shell command is run.

The older threshold/coefficient sources under `tests/fixtures/discovery` remain
adapter/example assets, not default training tests. The regression acceptance
run overlays them with a genuinely fitted trainer. This classification example
establishes real learning and offline orchestration; it does not establish live
research quality, a formal composition or a production benchmark. See
[`tests/README.md`](../../tests/README.md) for the functional training suite.
