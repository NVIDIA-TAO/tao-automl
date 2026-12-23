# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record what a trial proposer returns for fixed requests (``golden_propose.json``).

The golden file was recorded from the implementation the gear was moved from: tao-khai at commit
265267b, where the proposer takes the model by its id and reads its configuration through the
host's loader. ``test_golden_propose.py`` replays every recorded request on this package's
``propose`` and expects the recorded outcome. To record again, put that checkout on the path and
name its function:

    PYTHONPATH=<tao-khai at 265267b> python khai_automl/tests/gear/fixtures/generate_golden.py \
        --propose khai.harness.cv.runner.gears.hpo_gear.decisions.propose:propose \
        --source "tao-khai 265267b"

The function is loaded by name, so this file imports no implementation. Requests are written in
that implementation's call shape (``model`` is an id); the ``hpo-fixture`` model
(``../hpo_fixture_models``) is declared to its loader for the run.
"""

import argparse
import importlib
import json
import math
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from khai.core.cv.config import ConfigSpec, installed

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "golden_propose.json"
FIXTURE_MODELS = ConfigSpec(name="hpo-test", models="hpo_fixture_models")
DECLARED = "hpo-fixture"

Propose = Callable[[dict[str, Any]], dict[str, Any]]

SPACE = {
    "params": {
        "lr": {"low": 1e-6, "high": 1e-3, "scale": "log", "type": "number"},
        "epochs": {"low": 1, "high": 5, "step": 1, "type": "integer"},
        "opt": {"choices": ["a", "b"], "type": "string"},
    }
}
STEPPED = {
    "params": {
        "rungs": {"low": 0, "high": 14.4, "step": 4, "type": "number"},
        "count": {"low": 1, "high": 3, "type": "integer"},
        "opt": {"choices": ["a", "b", "c"], "type": "string"},
        "lr": {"low": 1e-5, "high": 1e-1, "scale": "log", "type": "number"},
    }
}
MIXED = {
    "params": {
        "x": {"choices": ["p", "q"], "type": "string"},
        "y": {"low": 0, "high": 4, "step": 2, "type": "integer"},
        "z": {"low": 1.0, "high": 2.0, "type": "number"},
    }
}
LOG_GRID = {
    "params": {
        "lr": {"low": 1e-5, "high": 1e-1, "scale": "log", "type": "number"},
        "n": {"low": 1, "high": 3, "type": "integer"},
        "flag": {"choices": [True, False], "type": "boolean"},
    }
}
PEAKED = {
    "params": {
        "x": {"low": 0.0, "high": 1.0, "type": "number"},
        "lr": {"low": 1e-5, "high": 1e-1, "scale": "log", "type": "number"},
    }
}
DISCRETE = {
    "params": {
        "s": {"choices": ["a", "b"], "type": "string"},
        "n": {"low": 1, "high": 2, "type": "integer"},
    }
}
DECLARED_SPACE = {
    "params": {
        "train.learning_rate": {"low": 1e-5, "high": 1e-2, "scale": "log", "type": "number"},
        "train.epochs": {"low": 1, "high": 10, "step": 1, "type": "integer"},
        "train.optimizer": {"choices": ["adamw", "sgd"], "type": "string"},
    }
}
DECLARED_PAIR = {
    "params": {
        "train.learning_rate": DECLARED_SPACE["params"]["train.learning_rate"],
        "train.optimizer": DECLARED_SPACE["params"]["train.optimizer"],
    }
}
UNTUNABLE = {"params": {"train.nope": {"low": 0.0, "high": 1.0, "type": "number"}}}
BROKEN_BASE = {"train": {"epochs": 0}}

BASE = {
    "schema_version": 1,
    "model": "unknown-model",
    "space": SPACE,
    "method": "random",
    "seed": 0,
    "trial": 2,
    "trials": 8,
    "default_first": True,
    "base_config": {},
    "grid_points": 3,
    "sample_attempts": 20,
    "history": [],
}
OBJECTIVE = {"metric": "score", "direction": "maximize"}
BAYESIAN = {
    "method": "bayesian",
    "trial": 3,
    "objective": OBJECTIVE,
    "bayesian": {"initial_trials": 2, "candidates": 128, "xi": 0.01},
}
EAGER = {"initial_trials": 1, "candidates": 64, "xi": 0.01}  # a model from the first scored trial
SITE_DEFAULT = {"initial_trials": 2, "candidates": 512, "xi": 0.01}  # what was ``Runner.hpo``
SCORED = [
    ({"lr": 1e-4, "epochs": 2, "opt": "a"}, 0.5),
    ({"lr": 5e-4, "epochs": 4, "opt": "b"}, 0.7),
    ({"lr": 2e-4, "epochs": 3, "opt": "a"}, 0.6),
]
DECLARED_SCORED = [
    ({"train.learning_rate": 1e-4, "train.epochs": 2, "train.optimizer": "adamw"}, 0.5),
    ({"train.learning_rate": 1e-3, "train.epochs": 6, "train.optimizer": "sgd"}, 0.8),
    ({"train.learning_rate": 5e-3, "train.epochs": 9, "train.optimizer": "sgd"}, 0.4),
]
DISCRETE_CONFIGS = [{"s": "a", "n": 1}, {"s": "a", "n": 2}, {"s": "b", "n": 1}, {"s": "b", "n": 2}]


def case(name: str, *layers: dict[str, Any], **changes: Any) -> dict[str, Any]:
    """One case: its name and the base request with ``layers``, then ``changes``, applied."""
    request = dict(BASE)
    for layer in (*layers, changes):
        request.update(layer)
    return {"name": name, "request": request}


def scored(hyperparameters: dict[str, Any], score: float) -> dict[str, Any]:
    """A finished trial's history record: its configuration and its metric."""
    return {"hyperparameters": hyperparameters, "evaluation": {"metrics": {"score": score}}}


def history_of(pairs: list[tuple[dict[str, Any], float]]) -> list[dict[str, Any]]:
    """History records for ``(hyperparameters, score)`` pairs."""
    return [scored(values, score) for values, score in pairs]


def peaked_score(values: dict[str, Any]) -> float:
    """A synthetic objective with one peak over ``PEAKED`` (``x`` 0.7, ``lr`` 1e-3)."""
    return -((values["x"] - 0.7) ** 2) - ((math.log10(values["lr"]) + 3) / 2) ** 2


def stepped_score(values: dict[str, Any]) -> float:
    """A synthetic objective over ``STEPPED``: every param moves the score."""
    bonus = {"a": 0.0, "b": 0.3, "c": 0.1}[values["opt"]]
    return bonus - abs(values["rungs"] - 8) / 8 - abs(values["count"] - 2) / 4 - abs(math.log10(values["lr"]) + 3) / 4


def random_cases(propose: Propose) -> Iterator[dict[str, Any]]:
    """Method ``random``: the default trial, later trials per seed, ladders, histories, a declared
    model and the failures.
    """
    yield case("random/default_first_trial", trial=1)
    yield case("random/no_default_first_trial_1", trial=1, default_first=False)
    for seed in (0, 1, 7):
        for trial in (2, 3, 4, 5):
            yield case(f"random/seed_{seed}_trial_{trial}", seed=seed, trial=trial)
    for trial in range(1, 7):
        yield case(f"random/stepped_trial_{trial}", space=STEPPED, seed=3, trial=trial, default_first=False)
    drawn = propose({**BASE})["hyperparameters"]
    repeat = [{"hyperparameters": drawn, "evaluation": None}]
    yield case("random/repeat_in_history", history=repeat)
    failed = [{"hyperparameters": None, "evaluation": None}, {"hyperparameters": {"lr": 0.01}, "evaluation": None}]
    yield case("random/failed_trials_in_history", history=failed)
    for trial in (2, 3):
        yield case(f"random/declared_model_trial_{trial}", model=DECLARED, space=DECLARED_SPACE, trial=trial,
                   base_config={"seed": 7})
    yield case("random/error_attempts_exhausted", history=repeat, sample_attempts=1)
    yield case("random/error_broken_base_config", model=DECLARED, space=DECLARED_PAIR, base_config=BROKEN_BASE,
               sample_attempts=5)
    yield case("random/error_untunable_path", model=DECLARED, space=UNTUNABLE, sample_attempts=3)


def grid_cases() -> Iterator[dict[str, Any]]:
    """Method ``grid``: whole grids (choices, ladders, linear and log points, rounded integers), a
    declared model and the trial past the grid.
    """
    yield case("grid/default_first_trial", method="grid", trial=1)
    for trial in range(2, 32):  # the 2 x 5 x 3 grid after the default trial
        yield case(f"grid/space_trial_{trial}", method="grid", trial=trial)
    yield case("grid/error_past_the_grid", method="grid", trial=32)
    for trial in range(1, 13):  # the 2 x 3 x 2 grid, no default trial
        yield case(f"grid/mixed_trial_{trial}", method="grid", space=MIXED, grid_points=2, trial=trial,
                   default_first=False)
    yield case("grid/error_mixed_past_the_grid", method="grid", space=MIXED, grid_points=2, trial=13,
               default_first=False)
    for trial in range(1, 25):  # 4 log points x 3 integers x 2 booleans
        yield case(f"grid/log_trial_{trial}", method="grid", space=LOG_GRID, grid_points=4, trial=trial,
                   default_first=False)
    for trial in (1, 2, 50, 108):  # of the 4 x 3 x 3 x 3 grid
        yield case(f"grid/stepped_trial_{trial}", method="grid", space=STEPPED, trial=trial, default_first=False)
    for trial in (2, 31, 61):  # of the 3 x 10 x 2 grid after the default trial
        yield case(f"grid/declared_model_trial_{trial}", method="grid", model=DECLARED, space=DECLARED_SPACE,
                   trial=trial)
    yield case("grid/error_untunable_path", method="grid", model=DECLARED, space=UNTUNABLE)


def sequential_cases(propose: Propose, run: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """``run["trials"]`` bayesian trials one after another: each request's history holds the
    proposals before it, scored by ``run["score"]``.
    """
    history: list[dict[str, Any]] = []
    for trial in range(1, run["trials"] + 1):
        changes = {**BAYESIAN, **run["changes"], "trial": trial, "trials": run["trials"],
                   "default_first": False, "history": list(history)}
        yield case(f"{run['name']}_trial_{trial}", changes)
        values = propose({**BASE, **changes})["hyperparameters"]
        history.append(scored(values, run["score"](values)))


def bayesian_history_cases() -> Iterator[dict[str, Any]]:
    """Method ``bayesian`` over fixed histories: too few scored trials, enough of them, a minimized
    metric, a failed trial and the candidate count that was the site default.
    """
    yield case("bayesian/default_first_trial", BAYESIAN, trial=1)
    yield case("bayesian/empty_history", BAYESIAN)
    yield case("bayesian/below_initial_trials", BAYESIAN, history=history_of(SCORED[:1]))
    for seed in (0, 1):
        yield case(f"bayesian/scored_history_seed_{seed}", BAYESIAN, seed=seed, history=history_of(SCORED))
    yield case("bayesian/site_default_candidates", BAYESIAN, bayesian=SITE_DEFAULT,
               history=history_of(SCORED))
    minimized = {**BAYESIAN, "objective": {"metric": "score", "direction": "minimize"}}
    yield case("bayesian/minimized_metric", minimized, history=history_of(SCORED))
    yield case("bayesian/no_direction", BAYESIAN, objective={"metric": "score"},
               history=history_of(SCORED))
    failed = {"hyperparameters": {"lr": 3e-4, "epochs": 5, "opt": "b"}, "evaluation": None}
    yield case("bayesian/failed_trial_in_history", BAYESIAN,
               history=[*history_of(SCORED), failed, {"hyperparameters": None, "evaluation": None}])
    unscored = {"hyperparameters": {"lr": 3e-4, "epochs": 5, "opt": "b"}, "evaluation": {"metrics": {"other": 1.0}}}
    yield case("bayesian/record_without_the_metric", BAYESIAN, history=[*history_of(SCORED), unscored])


def bayesian_model_cases() -> Iterator[dict[str, Any]]:
    """Method ``bayesian`` reading the model: the default trial as an observation, a declared
    model's defaults and proposals, a discrete space proposed out, and the failures.
    """
    eager = {**BAYESIAN, "bayesian": EAGER}
    default_record = [scored({}, 0.5)]
    yield case("bayesian/default_trial_observation", eager, space=PEAKED, history=default_record,
               base_config={"x": 0.4, "lr": 1e-3})
    yield case("bayesian/default_trial_without_paths", eager, space=PEAKED, history=default_record)
    yield case("bayesian/declared_default_trial", eager, model=DECLARED, space=DECLARED_PAIR,
               history=default_record)
    yield case("bayesian/declared_scored_history", BAYESIAN, model=DECLARED, space=DECLARED_SPACE,
               trial=4, history=history_of(DECLARED_SCORED))
    three = history_of([(config, 0.5 * index) for index, config in enumerate(DISCRETE_CONFIGS[:3])])
    yield case("bayesian/discrete_last_configuration", eager, space=DISCRETE, history=three)
    every = history_of([(config, 0.5) for config in DISCRETE_CONFIGS])
    yield case("bayesian/error_discrete_exhausted", eager, space=DISCRETE, history=every)
    yield case("bayesian/error_broken_base_config", BAYESIAN, model=DECLARED, space=DECLARED_PAIR,
               base_config=BROKEN_BASE, history=history_of(DECLARED_SCORED))
    yield case("bayesian/error_untunable_path", BAYESIAN, model=DECLARED, space=UNTUNABLE,
               sample_attempts=3)


def cases(propose: Propose) -> list[dict[str, Any]]:
    """Every case, in file order; the sequential runs ask ``propose`` for their histories."""
    stepped = {"name": "bayesian/sequential_stepped", "trials": 10, "score": stepped_score,
               "changes": {"space": STEPPED}}
    peaked = {"name": "bayesian/sequential_peaked", "trials": 12, "score": peaked_score,
              "changes": {"space": PEAKED, "seed": 2}}
    return [
        *random_cases(propose),
        *grid_cases(),
        *bayesian_history_cases(),
        *bayesian_model_cases(),
        *sequential_cases(propose, stepped),
        *sequential_cases(propose, peaked),
    ]


def outcome(propose: Propose, request: dict[str, Any]) -> dict[str, Any]:
    """What ``propose`` does with ``request``: ``{"result": proposal}``, or ``{"error": {"type",
    "message"}}`` for the ``ValueError`` a proposal fails with.
    """
    try:
        return {"result": propose(request)}
    except ValueError as error:
        return {"error": {"type": type(error).__name__, "message": str(error)}}


def loaded(name: str) -> Propose:
    """The function ``<module>:<function>`` names."""
    module, _, function = name.partition(":")
    if not function:
        raise SystemExit(f"--propose takes <module>:<function>, got {name!r}")
    return getattr(importlib.import_module(module), function)


def arguments() -> argparse.Namespace:
    """The command line: the function to record, a label for where it came from, the output."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--propose", required=True, help="<module>:<function> of the implementation to record")
    parser.add_argument("--source", required=True, help="where it came from, recorded in the file")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def main() -> None:
    """Record every case's outcome and write the golden file."""
    options = arguments()
    propose = loaded(options.propose)
    sys.path.insert(0, str(HERE.parent))  # where ``hpo_fixture_models`` is importable from
    with installed(FIXTURE_MODELS):
        recorded = [{**entry, "expected": outcome(propose, entry["request"])} for entry in cases(propose)]
    document = {"source": options.source, "propose": options.propose, "cases": recorded}
    options.output.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(f"{len(recorded)} cases -> {options.output}")


if __name__ == "__main__":
    main()
