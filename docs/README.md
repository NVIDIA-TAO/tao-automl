# TAO AutoML documentation

Choose the workflow that matches your task:

| Task | Start here |
| --- | --- |
| Tune parameters of an existing trainer | [HPO guide](hpo.md) |
| Discover and implement training improvements | [Discovery guide](discovery-mode.md) |
| Optimize prompts or inference choices | [Prompt optimization](prompt-optimization.md) |
| Drive your own training loop | [Python API](api.md) |
| Run a Python trainer without a container | [Virtual-environment execution](virtualenv-execution.md) |
| Use the independent optimization package | [AutoML core](../packages/automl-core/README.md) |

## Discovery reference

Start with the [quickstart](discovery-mode.md); consult these pages while integrating
your trainer or operating a campaign.

| Topic | Contents |
| --- | --- |
| [Problem and trainer contracts](discovery/contracts.md) | Natural-language inputs, schemas, config bindings, checkpoints and data provenance |
| [Research and evidence](discovery/research.md) | Role-scoped research, evidence providers, hypotheses, critique and successive generations |
| [Exploration, predictions and unexpected results](discovery/exploration.md) | Research intents, registered predictions, the expectation ledger, capacity for exploratory experiments, and answering research through files |
| [Recipes and HPO](discovery/recipes.md) | Progressive widening, isolated code changes, gates, composition and inner optimizers |
| [Execution backends](discovery/execution.md) | Local sandboxing, SDK/SLURM capabilities, runtime and input projections |
| [Budgets and concurrency](discovery/budgets.md) | Compute envelopes, job caps, parallel recipes and resource accounting |
| [Validation](discovery/validation.md) | Split isolation, matched-seed comparisons, confidence intervals and frozen final evaluation |
| [Operations](discovery/operations.md) | Inspection, export, replay, controller hosting and interruption recovery |

## Development

- [Contributing and repository checks](../CONTRIBUTING.md)
- [Training and compatibility checks](../tests/README.md)
- [Conventional HPO resume compatibility](resume-compatibility.md)
- [Runnable classification example](../examples/learned_classification_discovery/README.md)
- [Discovery configuration templates](../examples/discovery/README.md)

These pages describe supported features and how to use them. Experiment diaries,
migration narratives and past benchmark reports are not part of the user guide.
