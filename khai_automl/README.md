# khai-automl

The KHAI AutoML gear for TAO: the **HPO gear** — sequential hyperparameter search (the `hpo`
workflow). Each round proposes one configuration from the bound model's search space, trains
the start checkpoint with it, evaluates on the proxy set and keeps the better checkpoint.

The gear lives here. tao-khai (`khai`) names no gear: it reads this gear's declarations from the
hpo image's describe document and asks the image to decide.

```
khai_automl/
  gear/
    gear.yaml          the gear: what it works on, its workflow, defaults, state and decisions
    steps.yaml         its step type, propose_trial
    components.yaml    the components its steps call, with request and result JSON Schemas
    workflows/hpo.yaml its workflow
    decisions/         its rules, pure functions (JSON in, JSON out):
      sampler.py         random draws and grid points
      bayesian.py        the Gaussian-process ranking of candidates
      propose.py         hpo.propose: the next trial's hyperparameters
      layout.py          hpo.propose_trial.layout: the propose_trial step's build list
  ops/plugin.py        the khai.stacks plug-in "hpo": operation decide, the decisions, gear/
  .agents/skills/khai-hpo-gear the gear's guide text for the agents
  docker/Dockerfile    the hpo image: python-slim, khai[op] and khai-automl; CPU only
  tests/gear/          the rules, the declarations, the plug-in; the golden proposals
```

The hpo image runs only `decide` Jobs. A trial's training and evaluation are the workflow's
`train` and `evaluate` steps, Jobs of the model's stack.

The model's configuration (its schema, defaults and tunable ranges) arrives in each request; the
rules load no model and import only the standard library, `khai.core` and this package.

```bash
cd khai_automl
make dev      # venv + installs; khai comes from KHAI_SPEC (editable $(TAO_KHAI)/khai when
              #   present, else the git pin KHAI_REF, a wheel path, or KHAI_INDEX_URL)
make test     # the gear's tests
make wheels   # the khai-automl and khai wheels
make image    # the hpo image (khai-automl:dev) from the dist/ wheels
```

## The golden proposals

`tests/gear/fixtures/golden_propose.json` records what the proposer returned for 144 fixed
requests (methods `random`, `grid` and `bayesian`) before the rules moved here from tao-khai
(tao-khai `265267b`). `tests/gear/test_golden_propose.py` replays them.
`tests/gear/fixtures/generate_golden.py` wrote the file; its docstring says how to run it.

## Not yet in tao-khai

tao-khai's declaration checker does not know this key yet. The file carries it as the gear
plug-in spec defines it, and `tests/gear/test_declarations.py` records it:

| File | Keys |
|---|---|
| `components.yaml` | the whole file (`components` of the gear's entry) |

tao-khai knows the keys of `gear.yaml` (`addresses`, `state`, `workflow`, `defaults`, `result`,
`guide`), a step type's `layout` and an option's `schema` (carried; the layout's input schema
checks the value). Its engine sends the `propose_trial` layout as a decide Job while the graph is
built (input `{schema_version, step_id, options, state}`; `state` holds more than the rule
reads) and each trial's proposal as a decide Job of the run; no rule of the gear runs in tao-khai.
