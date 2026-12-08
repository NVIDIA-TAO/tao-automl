# NVIDIA TAO AutoML

TAO AutoML automates model training experiments: search an existing configuration
space, or discover new training recipes and tune them with the same optimizers.

| Workflow | Use it when | What you supply |
| --- | --- | --- |
| **HPO** | You know which parameters to search | Trainer, base config, search space, objective and budget |
| **Discovery** | You know the problem, but not the techniques | Trainer/source, dataset and evaluator contracts, baseline evidence, problem statement and constraints |
| **Prompt optimization** | You want to improve prompts or inference settings | An evaluation action, task metric and separate training/validation/test data |

Discovery is an outer research loop, not another search algorithm. It inspects
evidence, proposes and independently critiques hypotheses, compiles isolated
recipes, runs feasibility checks and recipe-specific micro-HPO, learns from the
results, and promotes recipes to full HPO and matched-seed confirmation.

## Install from this branch

Python 3.10+ is required. Local Discovery execution additionally requires Linux
and Bubblewrap (`bwrap`). Install into a fresh environment:

```bash
git clone --branch feature/discovery-mode-20261208 https://github.com/NVIDIA-TAO/tao-automl.git
cd tao-automl
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m tao_automl --help
```

Install `'.[slurm]'`, `'.[virtualenv]'`, or `'.[autoprompter]'` instead when
using those integrations. Dependencies and SDK access must be available to pip.
The module CLI works without installing a separate TAO Client.

## Try real training without GPUs or LLM credentials

```bash
python examples/learned_classification_discovery/demo.py \
  --workspace /tmp/my-first-discovery
```

Use a new workspace. This example trains a small classifier, runs two research
generations, compiles configuration and source-changing recipes, performs
Bayesian micro/full HPO, and confirms finalists. Research responses are recorded;
training, metrics and checkpoints are real. It demonstrates orchestration, not
live LLM research quality or a production accuracy claim.

For conventional HPO, run the [random-forest example](examples/virtualenv_random_forest/README.md).
For live research with your own trainer, follow the [Discovery guide](docs/discovery-mode.md).

## Documentation

- [Documentation index](docs/README.md)
- [HPO: configure and run a search](docs/hpo.md)
- [Discovery: integrate a trainer and run the research loop](docs/discovery-mode.md)
- [Prompt optimization](docs/prompt-optimization.md)
- [Python API](docs/api.md)
- [Execution backends and SLURM prerequisites](docs/discovery/execution.md)
- [Status, resume and recovery](docs/discovery/operations.md)
- [Functional training verification](tests/README.md)
- [Contributing](CONTRIBUTING.md)

The repository also contains [`nvidia-automl-core`](packages/automl-core/README.md),
an independently installable, repository-neutral optimization package.
TAO's public APIs and the SDK-backed runner remain available.

## Safety and reproducibility

Declare metric directions and split purposes explicitly. Discovery keeps final
test information outside research and selection, requires trusted feasibility
checks before training, and accounts for reserved and consumed resources.
Generated changes live in isolated recipe sources, not your trainer checkout.
Resume retains source/config identities, checkpoints, unsuccessful experiments
and optimizer state; it does not silently start a different experiment.

A completed run is not automatically an improved model. Use the configured
confirmation decision and the exported recipe's evidence to interpret results.
