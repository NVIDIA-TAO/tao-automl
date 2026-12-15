# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional measured-configuration initialization for existing GP samplers."""

import copy
import json
import logging
import math
from collections.abc import Mapping

from tao_automl.utils.math_utils import get_option_weights, get_valid_options, get_valid_range

logger = logging.getLogger(__name__)


def copy_initial_point(point):
    """Validate and detach an optional scalar optimizer-domain configuration."""
    if point is None:
        return None
    if not isinstance(point, Mapping) or not point:
        raise ValueError("initial recommendation must be a non-empty mapping")
    if any(not isinstance(name, str) or not name for name in point):
        raise ValueError("initial recommendation names must be non-empty strings")
    if any(value is not None and not isinstance(value, (str, int, float, bool))
           for value in point.values()):
        raise ValueError("initial recommendation values must be optimizer-domain scalars")
    return json.loads(json.dumps(dict(point), allow_nan=False))


def validate_restored_initial_point(persisted, requested):
    """Refuse a changed initializer rather than silently altering a resumed search."""
    previous = copy_initial_point(persisted)
    current = copy_initial_point(requested)
    if json.dumps(previous, sort_keys=True) != json.dumps(current, sort_keys=True):
        raise ValueError("initial recommendation differs from persisted optimizer state")


def _coordinate(brain, parameter, value, parents):
    """The sampler coordinate of one value inside its declared domain.

    ``parents`` holds the values a dependent parameter's range is taken from.
    """
    name = parameter["parameter"]
    kind = parameter["value_type"]
    if kind in ("float", "int", "integer"):
        low, high = get_valid_range(parameter, parents, brain.custom_ranges)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or any(isinstance(bound, bool) or not isinstance(bound, (int, float))
                       or not math.isfinite(bound) for bound in (low, high))
                or not math.isfinite(value) or not low <= value <= high):
            raise ValueError(f"initial recommendation outside numeric domain: {name}")
        if kind != "float" and not float(value).is_integer():
            raise ValueError(f"initial recommendation is not integral: {name}")
        return 0.0 if high == low else (value - low) / (high - low)
    if kind in ("categorical", "ordered", "ordered_int"):
        choices = get_valid_options(parameter, brain.custom_ranges)
        matches = [index for index, item in enumerate(choices)
                   if json.dumps(item) == json.dumps(value)]
        if len(matches) != 1:
            raise ValueError(f"initial recommendation is not an exact category: {name}")
        weights = get_option_weights(parameter, brain.custom_ranges)
        if weights and len(weights) == len(choices):
            if any(not math.isfinite(weight) or weight < 0 for weight in weights) or sum(weights) <= 0:
                raise ValueError(f"invalid initial recommendation category weights: {name}")
            ordered = sorted(zip(choices, weights), key=lambda item: item[1], reverse=True)
            preceding = 0.0
            for choice, weight in ordered:
                if json.dumps(choice) == json.dumps(value):
                    if weight <= 0:
                        raise ValueError(f"initial recommendation has zero category weight: {name}")
                    return (preceding + weight / 2) / sum(weights)
                preceding += weight
        return (matches[0] + 0.5) / len(choices)
    raise ValueError(f"initial recommendation uses unsupported parameter type: {kind}")


def _coordinates(brain, point, *, exact):
    """Coordinates of every parameter; with ``exact`` the sampler must reproduce each value."""
    names = [parameter["parameter"] for parameter in brain.parameters]
    if set(point) != set(names):
        raise ValueError("initial recommendation must name exactly the search parameters")
    # The exact pass reads the parents the sampler's own decoding records as
    # it goes. Without decoding, a dependent parameter's range comes from the
    # stated value of its parent, whatever the order of declaration.
    parents = brain.parent_params if exact else {**brain.parent_params, **point}
    coordinates = []
    for parameter in brain.parameters:
        name = parameter["parameter"]
        value = point[name]
        kind = parameter["value_type"]
        coordinate = _coordinate(brain, parameter, value, parents)
        if exact:
            decoded = brain.generate_automl_param_rec_value(copy.deepcopy(parameter), coordinate)
            same = json.dumps(decoded) == json.dumps(value)
            if kind == "float" and isinstance(decoded, (int, float)) and not isinstance(decoded, bool):
                same = math.isclose(decoded, value, rel_tol=1e-12, abs_tol=1e-15)
            if not same:
                raise ValueError(f"initial recommendation cannot be represented by sampler: {name}")
        coordinates.append(min(1.0, max(0.0, float(coordinate))))
    return coordinates


def initial_design_point(brain, point):
    """Invert the existing sampler decoder and retain the exact requested values.

    No metric is imported. This point is a real first recommendation, charged
    and evaluated like any other trial. Unsupported or lossy domains fail before
    a recommendation is issued; the GP must never learn at a false coordinate.
    """
    if point is None:
        return None
    return _coordinates(brain, point, exact=True)


def starting_point(brain):
    """Coordinates of the brain's first trial, or None to let the sampler draw.

    The sampler never issues a value on a bound of a range and decodes a few
    values a hair away from where they were stated. A point it cannot
    reproduce for that reason alone is still issued exactly as stated, at the
    coordinate of each value in its declared range: the trial that runs is
    the one that was asked for, and the model of the search learns where it
    is. This holds for a point that must be issued (a configuration measured
    in an earlier phase, handed over to be measured again first) as well as
    for an optional one (``initial_recommendation_optional``: a configuration
    somebody stated).

    A point with no place in the domain at all (outside a range, not exactly
    one category, a kind without coordinates) is another matter. A required
    one fails the run before anything is issued, as it always did; an optional
    one is given up, and the sampler draws as it would have without it.
    """
    point = getattr(brain, "initial_recommendation", None)
    if point is None:
        return None
    try:
        return _coordinates(brain, point, exact=True)
    except ValueError as exc:
        reason = str(exc)
    try:
        coordinates = _coordinates(brain, point, exact=False)
    except ValueError as exc:
        if not getattr(brain, "initial_recommendation_optional", False):
            raise
        logger.warning("optional initial recommendation given up, the sampler draws instead: %s", exc)
        return None
    logger.info("initial recommendation issued as stated at its range coordinate (%s)", reason)
    return coordinates
