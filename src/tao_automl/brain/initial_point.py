# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional measured-configuration initialization for existing GP samplers."""

import copy
import json
import math
from collections.abc import Mapping

from tao_automl.utils.math_utils import get_option_weights, get_valid_options, get_valid_range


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


def initial_design_point(brain, point):
    """Invert the existing sampler decoder and retain the exact requested values.

    No metric is imported. This point is a real first recommendation, charged
    and evaluated like any other trial. Unsupported or lossy domains fail before
    a recommendation is issued; the GP must never learn at a false coordinate.
    """
    if point is None:
        return None
    names = [parameter["parameter"] for parameter in brain.parameters]
    if set(point) != set(names):
        raise ValueError("initial recommendation must name exactly the search parameters")
    coordinates = []
    for parameter in brain.parameters:
        name = parameter["parameter"]
        value = point[name]
        kind = parameter["value_type"]
        if kind in ("float", "int", "integer"):
            low, high = get_valid_range(parameter, brain.parent_params, brain.custom_ranges)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or any(isinstance(bound, bool) or not isinstance(bound, (int, float))
                           or not math.isfinite(bound) for bound in (low, high))
                    or not math.isfinite(value) or not low <= value <= high):
                raise ValueError(f"initial recommendation outside numeric domain: {name}")
            if kind != "float" and not float(value).is_integer():
                raise ValueError(f"initial recommendation is not integral: {name}")
            coordinate = 0.0 if high == low else (value - low) / (high - low)
        elif kind in ("categorical", "ordered", "ordered_int"):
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
                        coordinate = (preceding + weight / 2) / sum(weights)
                        break
                    preceding += weight
            else:
                coordinate = (matches[0] + 0.5) / len(choices)
        else:
            raise ValueError(f"initial recommendation uses unsupported parameter type: {kind}")
        decoded = brain.generate_automl_param_rec_value(copy.deepcopy(parameter), coordinate)
        same = json.dumps(decoded) == json.dumps(value)
        if kind == "float" and isinstance(decoded, (int, float)) and not isinstance(decoded, bool):
            same = math.isclose(decoded, value, rel_tol=1e-12, abs_tol=1e-15)
        if not same:
            raise ValueError(f"initial recommendation cannot be represented by sampler: {name}")
        coordinates.append(coordinate)
    return coordinates
