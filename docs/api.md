# Python API

[Documentation](README.md)

## Select the right interface

| Interface | Responsibility |
| --- | --- |
| `tao_automl.AutoML` | Produce recommendations, ingest results and persist an existing HPO engine |
| `tao_automl.runner.AutoMLRunner` | Launch model actions through a TAO SDK backend and feed measured results to HPO |
| `tao_automl.discovery.DiscoveryController` | Run problem-driven research, recipe compilation, screening, HPO and confirmation |
| `tao_automl.query_status` | Read conventional HPO state without a live runner |
| `tao_automl.GEPAutoPrompter` | Optimize prompts/action settings using task feedback |

Use the [Discovery CLI](discovery-mode.md) for normal campaign operation.
The [classification example](../examples/learned_classification_discovery/demo.py)
shows how to assemble a controller, command adapter, evidence and research provider
programmatically.

## AutoML

`AutoML` accepts `workspace`, `network`, `train_specs`, `settings`,
`automl_hyperparameters`, `custom_param_ranges`, `action`, `resume`,
`wandb_config` and `search_schema`. Provide a search schema for external
trainers without a built-in network schema.

The caller owns training and evaluation:

```python
from tao_automl import AutoML

search = AutoML(
    workspace="/work/search",
    network="my-trainer",
    train_specs=base_config,
    search_schema=trainer_schema,
    settings={
        "algorithm": "bayesian",
        "metric": "accuracy",
        "direction": "maximize",
        "automl_max_recommendations": 10,
    },
)

while not search.is_complete():
    recommendations = search.next_recommendation()
    for recommendation in recommendations:
        # Your integration materializes these parameter values and runs training.
        score = train_and_evaluate(recommendation.specs)
        search.report_result(recommendation.id, score, status="success")

best = search.get_best()
```

Here `base_config`, `trainer_schema` and `train_and_evaluate` are provided by
your integration. A scheduler-backed caller should wait for outstanding jobs
when no new recommendations are available, not busy-loop.
For promotion algorithms, honor `ResumeRecommendation` checkpoint/fidelity
metadata rather than launching each recommendation from scratch.

| Method | Result |
| --- | --- |
| `next_recommendation()` | A list of recommendations; may be empty while waiting |
| `report_result(id, value, best_epoch=None, status="success", feedback=None)` | Record a measured outcome |
| `is_complete()` | Whether the configured search is finished |
| `get_best()` | Selected recommendation or `None` |
| `get_progress()` | Completed/total counts and best-result summary |
| `get_history()` | Persisted recommendation history |

Failed experiments remain visible and must be reported as failures. They are not
valid GP observations. Resume the same workspace with `resume=True`; do not
repair missing optimizer files by inventing a new search under the old identity.

## Discovery extension points

- `ProblemSpec`, `TrainerAdapterSpec`, `ResearchProposal`, `ExperimentPlan`
  and `RecipeBundle` are strict typed contracts.
- `TrainerAdapter` defines trainer inspection and operation;
  `CommandTrainerAdapter` supplies declarative argv/config/metric integration.
- `EvidenceProvider` supplies bounded, provenance-bearing records.
- Typed research providers receive scoped evidence and return validated
  findings, hypotheses, critiques and plans—not arbitrary executable commands.
- Execution providers expose trusted dispatch and reconciliation;
  scheduler uncertainty must retain ownership and budget reservations.

See [contracts](discovery/contracts.md), [research](discovery/research.md) and
[execution](discovery/execution.md) for provider configuration and authority
boundaries. For exact versioned constructor fields, use the installed module's
docstrings and `help()`; a copied pseudocode signature is not a substitute for
the executable schema.
