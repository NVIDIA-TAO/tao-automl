# Discovery Mode

[Documentation](README.md)

Discovery Mode searches for **training recipes**, not just values in a fixed
parameter list. Supply a problem and a trainer contract; you do not need to name
the techniques to try.

The loop verifies a baseline, diagnoses failures, proposes hypotheses, critiques
them independently, builds isolated recipes, runs feasibility checks and
micro-HPO, and uses measured results to guide the next generation. Compatible
winners can be composed and tested. A diverse portfolio then goes to existing
AutoML optimizers for full HPO and confirmation.

Not every experiment has to answer an observed failure. Each proposal states
why it is worth running and registers a prediction; a share of every wave is
kept for experiments that explore, challenge an assumption or measure how the
system responds; the unchanged baseline is trained several times to measure
run-to-run noise; and a result that beats both the baseline and its own
prediction by more than that noise is recorded as a lead and followed up. See
[exploration](discovery/exploration.md).

Use `automl.mode: hpo` for a conventional parameter search.
Use `automl.mode: discovery` for this outer research workflow.

## Start with an executable example

Install the package as described in the [repository README](../README.md).
On Linux with Bubblewrap available:

```bash
python examples/learned_classification_discovery/demo.py \
  --workspace /tmp/my-discovery-example
```

The workspace must be new. This is real CPU training with recorded research
responses; it needs no GPU, LLM credentials or model download. See the
[example guide](../examples/learned_classification_discovery/README.md) for the
model, data, checkpoints and verification boundaries.

## Bring your trainer

Start from [the configuration templates](../examples/discovery/README.md).
They contain placeholders and are **not** a ready-to-run trainer integration.

Prepare these inputs:

| File | Required information |
| --- | --- |
| `problem.yaml` | Task, metric names/directions, data splits, evaluator semantics, baseline, constraints and validation policy |
| `trainer_adapter.yaml` | Pinned source, config/schema inspection, trusted argv templates, metric parsing, checkpoint/resume contract and mutable-field bindings |
| Base training config | A resolved configuration inside the declared source root |
| `budget.yaml` | Compute/LLM envelope, job count, concurrency and exploration reserve |
| `discovery.yaml` | Workflow, research provider, execution backend and discovery settings |
| Trusted feasibility harness | Source-pinned trainer-specific smoke, checkpoint/resume and evaluator-parity checks |

The adapter describes how to operate the trainer; it is not a catalog of
permitted techniques. Config fields still need operator-owned bindings.
Missing semantics, directions or splits remain unresolved and block execution.

A natural-language problem statement can be compiled into a draft contract.
Review unresolved facts before execution; the compiler cannot invent a comparison
protocol. See [problem and trainer contracts](discovery/contracts.md).

## Configure the workflow

The following is a workflow fragment. Populate the referenced files from the
templates and size all budgets for your trainer.

```yaml
automl:
  mode: discovery
  problem: problem.yaml
  trainer_adapter: trainer_adapter.yaml
  base_config: trainer-source/train.yaml
  budget: budget.yaml
  workspace: discovery-workspace
  platform: local
  policy: reviewed
  trial_timeout_seconds: 3600
  discovery:
    max_generations: 3
    proposals_per_generation: 8
    micro_hpo_trials: 4
    micro_hpo_gpu_hours_per_recipe: 1.0
    full_hpo_trials: 20
    max_portfolio_size: 6
    max_compositions: 4
    inner_optimizer: auto
    verify_baseline: true
    confirmation_enabled: true
    final_evaluation_enabled: true
```

These numbers are examples, not a recommendation for a particular model.
A proposal count is configurable, not fixed at two. Every recipe keeps its own
search space and optimizer state.

For live research, configure an OpenAI-compatible endpoint with structured
outputs. Keep credentials in the execution environment, not YAML or Git:

```bash
export AUTOML_LLM_ENDPOINT='https://your-approved-endpoint'
export AUTOML_LLM_MODEL='your-approved-model'
# Supply AUTOML_LLM_API_KEY through your secret manager or environment.
```

Local training is sandboxed. Nonlocal execution never falls back silently to
local GPUs. SLURM requires the SLURM SDK extra, pinned runtime/source identities,
the capability protocols required by the selected execution route, scheduler
credentials and an operator-owned resource contract. An arbitrary SDK release
or container tag is not sufficient. See [execution setup](discovery/execution.md).

## Plan, execute and inspect

```bash
python -m tao_automl run --config discovery.yaml --dry-run
python -m tao_automl run --config discovery.yaml --execute
python -m tao_automl status --workspace discovery-workspace --problem-id YOUR_PROBLEM_ID
python -m tao_automl inspect-proposals --workspace discovery-workspace --problem-id YOUR_PROBLEM_ID
python -m tao_automl inspect-recipes --workspace discovery-workspace --problem-id YOUR_PROBLEM_ID
python -m tao_automl inspect-generation --workspace discovery-workspace --problem-id YOUR_PROBLEM_ID --generation 0
```

A dry run reports the contract, unresolved facts, roles, evidence sources,
candidate allocation and worst-case resource envelope. It submits no training
jobs. Natural-language compilation can require a metered LLM call; see the
[planning reference](discovery/execution.md).

With `policy: reviewed`, accepted proposals wait for explicit approval before
compilation. `policy: autonomous` removes that review pause but preserves all
constraints, budgets, isolation and feasibility checks.
Use `python -m tao_automl run --help` for approval and provider options.

## What recipes can change

Progressive widening limits implementation authority:

| Level | Allowed mechanism |
| --- | --- |
| 0 | Parameters exposed by the trainer's public HPO schema |
| 1 | Existing, source-verified capabilities not exposed in that schema |
| 2 | Registered experimental plugins |
| 3 | Isolated generated source patches |
| 4 | Explicitly authorized external implementation integration |

Choose the maximum maturity in the problem contract. Higher levels do not
disable license review, dependency controls, immutable evaluator/split checks,
or deterministic gates. Each code-changing recipe has its own source directory.

Micro-HPO tunes parameters essential to each recipe rather than testing every
idea with baseline hyperparameters. Subsequent generations receive actual
metrics, slices, curves, costs and failures. Duplicate ideas need an explicit
evidence-driven difference. Compositions must pass the same checks and experiments.
See [recipes and HPO](discovery/recipes.md) and [research](discovery/research.md).

## Parallelism, budgets and recovery

GPUs **per trial** and the number of **concurrent recipes** are separate settings.
Parallel recipe execution is an explicit policy and remains bounded by the
global compute/job envelope. It does not merge incompatible models into one
conditional search space. See [budgets and concurrency](discovery/budgets.md).

```bash
python -m tao_automl resume --config discovery.yaml --execute --recover-submissions
```

Resume reconciles persisted jobs before submitting new ones, keeps completed
results, and uses authenticated latest-progress checkpoints for interrupted fits.
It does not reset spent budget or treat an uncertain job as absent. Autonomous
controller hosting, SLURM requeue and authorized infrastructure-failure recovery
are described in [operations](discovery/operations.md).

## Confirm and export

Exploration chooses recipes; confirmation compares finalists using the declared
seeds/folds and, when enabled, a matched baseline. Configure a
`confirmation_decision_policy` to distinguish `improved`, `regressed`,
`inconclusive` and `execution_failed`. Completing training alone does not prove a
gain. See [validation and confirmation](discovery/validation.md).

Final-test inputs and metrics are withheld until recipe/checkpoint selection is
frozen. If final evaluation is disabled, no test result is produced.

```bash
python -m tao_automl export-recipe \
  --workspace discovery-workspace --problem-id YOUR_PROBLEM_ID \
  --recipe-id YOUR_RECIPE_ID --destination exported-recipe
```

Export authenticates the recipe, selected checkpoint and success evidence.
Diagnostic export of an unsuccessful recipe is explicitly marked and is not a
successful model handoff. Retain the workspace for full evidence, costs and
negative results.

## Reference

[Contracts](discovery/contracts.md) · [Research](discovery/research.md) ·
[Exploration](discovery/exploration.md) ·
[Recipes](discovery/recipes.md) · [Execution](discovery/execution.md) ·
[Budgets](discovery/budgets.md) · [Validation](discovery/validation.md) ·
[Operations](discovery/operations.md)
