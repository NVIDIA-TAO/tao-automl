# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The trial proposer (component ``hpo.propose``), a pure rule: the default trial first, then
``random`` re-draws (deduplicated, validated, up to ``sample_attempts``), the ``grid`` point of the
trial's index, or ``bayesian``'s expected-improvement candidate over the scored trials.

The bound model's configuration entry (``{"schema", "defaults", "tunable"}``, as its image's
describe document carries it) arrives in the request (``configuration``): a proposal is checked
as a full trial config against it. A request without one is checked against the space's own types
and bounds. The rule never asks: the same request always gives the same proposal.
"""

import math
from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import Any

from khai.core.cv.api import as_config, check_configuration_overrides
from khai.core.cv.api import SCHEMA_VERSION
from khai.core.cv.api import validate_json

from khai_automl.gear.decisions import methods
from khai_automl.gear.decisions.bayesian import ranked
from khai_automl.gear.decisions.sampler import (
    check_values,
    draw,
    grid_at,
    stream,
)

COMPONENT = "hpo.propose"
_CANDIDATE_STREAM = "bayesian"  # the label that seeds the candidate set; changing it changes every proposal

Request = Mapping[str, Any]
Attempt = tuple[int, dict[str, Any], dict[str, Any]]  # its number, its values, extra result fields


def _proposal(trial: int, values: Mapping[str, Any], attempts: int) -> dict[str, Any]:
    """The result of a sampled or grid configuration and how many attempts it took."""
    return {
        "schema_version": SCHEMA_VERSION,
        "trial": trial,
        "hyperparameters": values,
        "default": False,
        "attempts": attempts,
    }


def _default_proposal(trial: int) -> dict[str, Any]:
    """The result of the default-first trial: the model's own defaults, nothing changed."""
    return {**_proposal(trial, {}, 1), "default": True}


def _configuration(request: Request) -> Mapping[str, Any] | None:
    """The request's model configuration entry when it carries a schema, else ``None``."""
    configuration = request.get("configuration") or {}
    return configuration if configuration.get("schema") else None


def _merged(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """``base`` deep-merged with ``overrides`` (objects merge, other values are replaced)."""
    result = deepcopy(dict(base))
    for key, value in overrides.items():
        nested = isinstance(value, dict) and isinstance(result.get(key), dict)
        result[key] = _merged(result[key], value) if nested else deepcopy(value)
    return result


def _trial_config(request: Request, values: Mapping[str, Any]) -> dict[str, Any]:
    """One trial's full model config: the configuration's ``defaults`` under the request's
    ``base_config`` under the proposed ``values`` (flat dot path -> value). ``ValueError`` for a
    value outside the declared ``tunable`` fields or a config the ``schema`` refuses (the
    validator's own error, with the offending path).
    """
    configuration = request["configuration"]
    check_configuration_overrides(values, configuration)
    changes = _merged(request["base_config"], as_config(values))
    config = _merged(configuration.get("defaults", {}), changes)
    validate_json(config, configuration["schema"])
    return config


def _validate(request: Request, values: Mapping[str, Any]) -> None:
    """The proposal as a full config when the request carries the model's configuration;
    otherwise against the space's own types and bounds. ``ValueError`` when it is invalid.
    """
    if _configuration(request) is not None:
        _trial_config(request, values)
    else:
        check_values(request["space"], values)


def _validate_base(request: Request) -> None:
    """The request's ``base_config`` as a full config, checked once before sampling: a broken
    base fails the proposal with the validator's message instead of burning every attempt. Only
    a request that carries the model's configuration has a schema to check it against.
    """
    if _configuration(request) is not None:
        _trial_config(request, {})


def _key(values: Mapping[str, Any]) -> tuple:
    """A configuration as a hashable key."""
    return tuple(sorted(values.items()))


def _tried(request: Request) -> set[tuple]:
    """The configurations the finished trials already ran."""
    return {_key(record.get("hyperparameters") or {}) for record in request["history"]}


def _first_valid(request: Request, tried: set[tuple], attempts: Iterable[Attempt]) -> dict[str, Any]:
    """The proposal of the first attempt that was not tried before and validates. ``ValueError``
    when none does, raised from the last validation error (its message appended).
    """
    trial, last_error = request["trial"], None
    for number, values, extra in attempts:
        if _key(values) in tried:
            continue
        try:
            _validate(request, values)
        except ValueError as error:
            last_error = error
            continue
        return {**_proposal(trial, values, number), **extra}
    message = f"No valid proposal for trial {trial} in {request['sample_attempts']} attempts"
    if last_error is not None:
        raise ValueError(f"{message}: {last_error}") from last_error
    raise ValueError(message)


def _draws(request: Request, tried: set[tuple]) -> dict[str, Any]:
    """The first valid seeded draw, bounded by ``sample_attempts`` — method ``random``, and the
    ``bayesian`` method's fallback, so a bayesian run's first trials equal a random run's.
    """
    attempts = (
        (number, draw(request["space"], request["seed"], request["trial"], number), {})
        for number in range(1, request["sample_attempts"] + 1)
    )
    return _first_valid(request, tried, attempts)


def _random(request: Request) -> dict[str, Any]:
    """Method ``random``: seeded draws, deduplicated and validated."""
    _validate_base(request)
    return _draws(request, _tried(request))


def _grid(request: Request) -> dict[str, Any]:
    """Method ``grid``: the grid point of the trial's index (the default trial, when first, takes
    no point). ``ValueError`` for a trial past the grid or a point that does not validate.
    """
    trial = request["trial"]
    index = trial - 1 - (1 if request["default_first"] else 0)
    values = grid_at(request["space"], request["grid_points"], index)
    _validate(request, values)
    return _proposal(trial, values, 1)


def _at(config: Any, path: str) -> tuple[bool, Any]:
    """``(found, value)`` of dot ``path`` in a nested config."""
    node = config
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _default_point(request: Request, paths: list[str]) -> dict[str, Any] | None:
    """The values the default trial's ``{}`` stands for, read at ``paths`` of the trial's full
    default config (the configuration's defaults under ``base_config``, or ``base_config`` itself
    for a request without a configuration); ``None`` when a path is missing.
    """
    config = request["base_config"] if _configuration(request) is None else _trial_config(request, {})
    point = {}
    for path in paths:
        found, value = _at(config, path)
        if not found:
            return None
        point[path] = value
    return point


def _point(request: Request, record: Mapping[str, Any]) -> dict[str, Any] | None:
    """The record's configuration: its ``hyperparameters`` when they hold every space path, the
    default trial's values for ``{}``. ``None`` when a path is missing or the values fail
    ``check_values``.
    """
    space = request["space"]
    paths = sorted(space["params"])
    hyperparameters = record.get("hyperparameters")
    if hyperparameters:
        known = all(path in hyperparameters for path in paths)
        point = {path: hyperparameters[path] for path in paths} if known else None
    else:
        point = _default_point(request, paths)
    if point is None:
        return None
    try:
        check_values(space, point)
    except ValueError:
        return None
    return point


def _observations(request: Request) -> list[tuple[dict[str, Any], float]]:
    """The scored trials as ``(values, y)`` pairs for the model: a record counts when its
    ``evaluation`` holds a finite ``objective.metric`` and its point is known (``_point``);
    failed trials — null ``hyperparameters`` or ``evaluation`` — are never observations. ``y``
    is negated for a minimized metric.
    """
    metric = request["objective"]["metric"]
    minimize = (request["objective"].get("direction") or "maximize") == "minimize"
    observations = []
    for record in request["history"]:
        if record.get("hyperparameters") is None or record.get("evaluation") is None:
            continue
        metrics = record["evaluation"].get("metrics")
        value = metrics.get(metric) if isinstance(metrics, dict) else None
        if type(value) not in (int, float) or not math.isfinite(value):
            continue
        point = _point(request, record)
        if point is not None:
            observations.append((point, -value if minimize else value))
    return observations


def _ranked(request: Request) -> list[tuple[dict[str, Any], float]]:
    """The model's candidates in decreasing expected improvement; ``[]`` while the scored trials
    are fewer than ``initial_trials`` or no model could be fitted.
    """
    settings = request["bayesian"]
    observations = _observations(request)
    if len(observations) < settings["initial_trials"]:
        return []
    rng = stream(request["seed"], request["trial"], _CANDIDATE_STREAM)
    return ranked(request["space"], observations, rng, settings)


def _bayesian(request: Request) -> dict[str, Any]:
    """Method ``bayesian``: the best expected-improvement candidate of the Gaussian process over
    the scored trials, among the first ``sample_attempts`` of them; the random draw when the
    history cannot feed a model. ``ValueError`` for a request without ``objective`` or ``bayesian``.
    """
    if request.get("objective") is None or request.get("bayesian") is None:
        raise ValueError("method bayesian needs objective and bayesian")
    _validate_base(request)
    tried = _tried(request)
    candidates = _ranked(request)[: request["sample_attempts"]]
    if not candidates:
        return _draws(request, tried)
    attempts = (
        (number, values, {"acquisition": acquisition})
        for number, (values, acquisition) in enumerate(candidates, start=1)
    )
    return _first_valid(request, tried, attempts)


_PROPOSERS = {methods.Method.RANDOM: _random, methods.Method.GRID: _grid, methods.Method.BAYESIAN: _bayesian}


def propose(request: Request) -> dict[str, Any]:
    """One trial's proposal. ``ValueError`` for a method the gear does not have and when no valid
    configuration is left (a tolerated failed round under the workflow's ``round_failures``).
    """
    method = request["method"]
    if method not in _PROPOSERS:
        raise ValueError(f"Unknown method {method!r}: the trial proposer has {', '.join(methods.METHODS)}")
    if request["default_first"] and request["trial"] == 1:
        return _default_proposal(request["trial"])
    return _PROPOSERS[method](request)


def _reason(request: Request, proposal: Mapping[str, Any]) -> str:
    """Why this proposal: the default trial, the grid point, the model's candidate or the draw."""
    if proposal["default"]:
        return "the model's default configuration is the first trial"
    if request["method"] == methods.Method.GRID:
        return f"the grid point of trial {proposal['trial']}"
    if "acquisition" in proposal:
        return f"the best expected improvement over the scored trials, candidate {proposal['attempts']}"
    return f"random draw of seed {request['seed']}, attempt {proposal['attempts']}"


def decide_trial(call: Any) -> dict[str, Any]:
    """``hpo.propose`` as a decision: the trial's proposal and how it was made. The call's
    ``answer`` and ``ask`` play no part: the rule never asks.
    """
    proposal = propose(call.input)
    return {"decision": proposal, "reason": _reason(call.input, proposal)}


__all__ = ["COMPONENT", "decide_trial", "propose"]
