# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The layout of the ``propose_trial`` step (component ``hpo.propose_trial.layout``), a pure rule:
from the step's options and the plan state it reads, the step's ``build`` list — one Job of the
trial proposer that gives the round's train step the ``hyperparameters`` slot — and the gear's
updated run state.

A ``build`` template cannot say this, so it is code: the run's search space is resolved from the
bound model's configuration and the workflow's ``space`` changes and checked before any trial; the
history holds one record per finished round, read from the steps that gave that round's proposal
and evaluation (``null`` when a step has no result); method ``bayesian`` adds the KPI's first
objective and its settings.

Input (``DecisionCall.input``): ``{"schema_version", "step_id", "options", "state"}``.

* ``step_id`` — the step's id in the graph (not read: the proposer's Job takes the step's id).
* ``options`` — the step's options after defaults: ``space``, ``method``, ``seed``,
  ``default_first``.
* ``state`` — the plan state; the engine passes more than the rule reads (the binding, slots,
  datasets, settings...), and the rule reads:

  ==================  =================================================================
  ``model``           the bound model's id (named in errors)
  ``configuration``   the bound model's configuration entry ``{schema, defaults, tunable}``
  ``round``           the round being laid out, from 1
  ``rounds``          the workflow's round count (the trials)
  ``kpi``             the run's KPI, or null
  ``steps``           every step of the workflow as ``{"step": type, "options": resolved options}``
  ``sources``         slot -> the step that last gave it (read: ``hyperparameters``,
                      ``evaluation``)
  ``defaults``        the gear's defaults (``gear.yaml`` ``defaults``; the engine adds the
                      site's resolved method defaults under ``methods``, not read here)
  ``trial_history``   the gear's state: the records of the rounds before the last one, null
                      before the first round sets it
  ``hpo_space``       the gear's state: the resolved search space, null before the first round
  ==================  =================================================================

Output (the ``decision``): ``{"schema_version", "build", "state"}``. ``state`` holds the gear's
two state names, to be stored before ``build`` is resolved: the request reads them back as
``{$state: hpo_space}`` and ``{$state: trial_history}``, so a history link's ``else: null`` is
passed whole. The other references are the engine's own: ``{$context: model}``,
``{$context: configuration}``, ``{$context: binding.config}`` (the run-context markers, resolved
in the image), ``{$state: round}``, ``{$state: rounds}``.
"""

from collections.abc import Mapping
from typing import Any

from khai.core.cv.api import space_error_code
from khai.core.cv.api import configuration_space, merge_configuration_space
from khai.core.cv.api import SCHEMA_VERSION
from khai.core.cv.api import fail
from khai.core.cv.api import objectives
from khai.core.cv.api import HyperparameterSpace
from khai.core.cv.api import ErrorCode

from khai_automl.gear.decisions import methods, propose
from khai_automl.gear.decisions.sampler import grid_size

COMPONENT = "hpo.propose_trial.layout"
HYPERPARAMETERS = "hyperparameters"  # the slot the step gives, and the proposal's field it reads
EVALUATION = "evaluation"  # the slot the round's evaluation gives
TUNED_STEP = "train"  # the step type the workflow hands the proposal to (option ``tuning``)
EPOCH_FIELDS = ("epochs", "num_epochs")  # the config fields a fixed ``epochs`` option overrides

Options = Mapping[str, Any]
State = Mapping[str, Any]


def _resolved_space(options: Options, state: State) -> dict[str, Any]:
    """The run's search space: the model's default space (its configuration's ``tunable`` ranges)
    with the workflow's ``space`` changes applied, every param's ``type`` filled.
    ``invalid_settings`` when the model declares no configuration schema or the space is invalid.
    """
    configuration = state.get("configuration") or {}
    if not configuration.get("schema"):
        fail(
            ErrorCode.INVALID_SETTINGS,
            f"The bound model {state['model']} declares no configuration schema to search",
            remediation="Run HPO with a model whose configuration carries a schema",
        )
    try:
        space = configuration_space(configuration)
        if options.get("space") is not None:
            changes = HyperparameterSpace.parse(options["space"], "space")
            space = merge_configuration_space(space, changes, configuration)
    except ValueError as error:
        fail(
            space_error_code(error),
            f"Invalid search space: {error}",
            remediation="Fix the workflow's space setting (paths, bounds and the model's own field types)",
        )
    return space.model_dump(mode="json", exclude_unset=True, exclude_none=True)


def _check_epochs(space: Mapping[str, Any], state: State) -> None:
    """``invalid_settings`` when the workflow fixes the epochs of a tuned train step while the
    space also searches them.
    """
    fixed = any(
        step["step"] == TUNED_STEP
        and step["options"].get("tuning") is not None
        and step["options"].get("epochs") is not None
        for step in state["steps"]
    )
    if fixed and any(path.rsplit(".", 1)[-1] in EPOCH_FIELDS for path in space["params"]):
        fail(
            ErrorCode.INVALID_SETTINGS,
            "The workflow fixes train epochs while the search space also tunes them",
            remediation="Drop the workflow's epochs setting or remove the epochs param from the space",
        )


def _grid_points(space: Mapping[str, Any], state: State) -> int:
    """The grid's points per ranged param: the space's own, else the gear's default."""
    return space.get("grid_points") or state["defaults"]["grid_points"]


def _check_grid(space: Mapping[str, Any], options: Options, state: State) -> None:
    """``invalid_settings`` unless the trials cover the grid exactly: fewer leave points untried,
    more have no point left.
    """
    points = grid_size(space, _grid_points(space, state))
    needed = state["rounds"] - (1 if options["default_first"] else 0)
    if points != needed:
        fail(
            ErrorCode.INVALID_SETTINGS,
            f"A grid of {points} configurations needs {points} trials to cover it;"
            f" the workflow proposes {needed}",
            remediation=(
                "Set the trials so every grid point runs once (the grid size, plus one"
                " for the default-first trial), or use method random"
            ),
        )


def _objective(state: State) -> dict[str, Any]:
    """What method ``bayesian`` optimizes: the metric and direction (``maximize`` when unset) of
    the KPI's first objective. ``invalid_settings`` when the run has none.
    """
    ranked = objectives(state.get("kpi"))
    if not ranked:
        fail(
            ErrorCode.INVALID_SETTINGS,
            "method bayesian needs a KPI objective to optimize",
            remediation="Give the run a KPI, or use method random",
        )
    direction = ranked[0].get("direction")
    return {"metric": ranked[0]["metric"], "direction": direction if direction is not None else "maximize"}


def _checked_space(options: Options, state: State) -> dict[str, Any]:
    """The run's search space, resolved and checked against the workflow before any trial."""
    space = _resolved_space(options, state)
    _check_epochs(space, state)
    if options["method"] == methods.Method.GRID:
        _check_grid(space, options, state)
    return space


def _null_link(step_id: str, path: list[str]) -> dict[str, Any]:
    """A link to ``path`` of a step's result that resolves to ``null`` when the step has none."""
    return {"$from": step_id, "path": path, "else": None}


def _previous_trial(state: State) -> dict[str, Any]:
    """The record of the round before this one: links to what its proposal and its evaluation
    returned. ``invalid_workflow`` when no earlier step gave one of the two slots.
    """
    sources = state["sources"]
    missing = [slot for slot in (HYPERPARAMETERS, EVALUATION) if slot not in sources]
    if missing:
        fail(
            ErrorCode.INVALID_WORKFLOW,
            f"Round {state['round']} has no earlier step that gave {', '.join(missing)}",
            remediation="Keep propose_trial and an evaluate step in every round of the workflow",
        )
    return {
        HYPERPARAMETERS: _null_link(sources[HYPERPARAMETERS], [HYPERPARAMETERS]),
        EVALUATION: _null_link(sources[EVALUATION], []),
    }


def _history(state: State) -> list[dict[str, Any]]:
    """The finished trials' records: the gear's ``trial_history`` plus, after round 1, the round
    before this one.
    """
    history = list(state.get("trial_history") or ())
    if state["round"] > 1:
        history.append(_previous_trial(state))
    return history


def _request(space: Mapping[str, Any], options: Options, state: State) -> dict[str, Any]:
    """The trial proposer's request for this round, the values the engine holds as references.
    ``invalid_settings`` when method ``bayesian`` has no KPI objective to optimize.
    """
    request = {
        "schema_version": SCHEMA_VERSION,
        "model": {"$context": "model"},
        "configuration": {"$context": "configuration"},
        "base_config": {"$context": "binding.config"},
        "space": {"$state": "hpo_space"},
        "history": {"$state": "trial_history"},
        "trial": {"$state": "round"},
        "trials": {"$state": "rounds"},
        "method": options["method"],
        "seed": options["seed"],
        "default_first": options["default_first"],
        "grid_points": _grid_points(space, state),
        "sample_attempts": space.get("sample_attempts") or state["defaults"]["sample_attempts"],
    }
    if options["method"] == methods.Method.BAYESIAN:
        request["objective"] = _objective(state)
        request["bayesian"] = dict(state["defaults"]["bayesian"])
    return request


def layout_propose_trial(request: Mapping[str, Any]) -> dict[str, Any]:
    """One round's ``propose_trial`` step: its ``build`` list and the gear's updated state. The
    space is resolved and checked when the state holds none yet (the first round laid out);
    ``invalid_settings`` / ``invalid_workflow`` name what the workflow must change.
    """
    options, state = request["options"], request["state"]
    if options["method"] not in methods.METHODS:
        fail(
            ErrorCode.INVALID_SETTINGS,
            f"Unknown method {options['method']!r}: the trial proposer has {', '.join(methods.METHODS)}",
        )
    space = state.get("hpo_space") or _checked_space(options, state)
    entry = {
        "component": propose.COMPONENT,
        "request": _request(space, options, state),
        "give": {HYPERPARAMETERS: [HYPERPARAMETERS]},
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "build": [entry],
        "state": {"hpo_space": space, "trial_history": _history(state)},
    }


def decide_layout(call: Any) -> dict[str, Any]:
    """``hpo.propose_trial.layout`` as a decision: the step's layout and what it holds. The
    call's ``answer`` and ``ask`` play no part: the rule never asks.
    """
    layout = layout_propose_trial(call.input)
    trials = len(layout["state"]["trial_history"])
    return {"decision": layout, "reason": f"one trial proposer Job over {trials} finished trials"}


__all__ = ["COMPONENT", "decide_layout", "layout_propose_trial"]
