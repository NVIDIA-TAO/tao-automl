# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The trial sampler (pure, deterministic): ``random`` draws seeded by ``(seed, trial, attempt)``,
``grid``'s cartesian-product points and the shared helpers the ``bayesian`` proposer builds on
(``stream`` seeds a proposal stream, ``draw_config`` draws from a given ``random.Random``,
``snap_value`` puts a decoded coordinate back on its param), all in sorted path order and emitted
in each param's ``type``.
"""

import bisect
import hashlib
import math
import random
from typing import Any


def stream(seed: int, *parts) -> random.Random:
    """A deterministic ``random.Random`` for ``(seed, *parts)`` — the proposal streams pass
    ``(trial, attempt)``; other proposers pass their own labels.
    """
    key = hashlib.sha256(":".join(str(part) for part in (seed, *parts)).encode()).digest()[:8]
    return random.Random(int.from_bytes(key, "big"))


def _rng(seed: int, trial: int, attempt: int) -> random.Random:
    """The proposal's stream: same ``(seed, trial, attempt)`` always draws the same values."""
    return stream(seed, trial, attempt)


def _ladder(param: dict) -> list:
    """``param``'s drawable values when it is discrete: its step ladder (the largest ``low + i*step``
    not above ``high``) or every integer in its bounds; ``[]`` when it is continuous. Integer
    ladders are rounded and deduplicated like the grid's.
    """
    step = param.get("step")
    if step is not None:
        count = int((param["high"] - param["low"]) / step + 1e-9) + 1
        values = [param["low"] + i * step for i in range(count)]
    elif param["type"] == "integer":
        values = list(range(math.ceil(param["low"]), math.floor(param["high"]) + 1))
    else:
        return []
    if param["type"] == "integer":
        values = list(dict.fromkeys(int(round(v)) for v in values))
    return values


def _draw(param: dict, rng: random.Random) -> Any:
    """One random value of ``param``: an index on its ladder when it has one (every ladder value
    equally likely), else a uniform draw in its bounds.
    """
    if param.get("choices") is not None:
        return rng.choice(list(param["choices"]))
    ladder = _ladder(param)
    if ladder:
        return ladder[rng.randrange(len(ladder))]
    low, high = param["low"], param["high"]
    value = (math.exp(rng.uniform(math.log(low), math.log(high))) if param.get("scale") == "log"
             else rng.uniform(low, high))
    return int(round(value)) if param["type"] == "integer" else value


def draw_config(space: dict, rng: random.Random) -> dict:
    """One random configuration of ``space`` drawn from ``rng`` (paths in sorted order)."""
    return {path: _draw(space["params"][path], rng) for path in sorted(space["params"])}


def draw(space: dict, seed: int, trial: int, attempt: int) -> dict:
    """Attempt ``attempt``'s random proposal for ``trial`` (paths in sorted order)."""
    return draw_config(space, _rng(seed, trial, attempt))


def snap_value(param: dict, value: float) -> Any:
    """``value`` snapped onto ``param``: the nearest ladder value when it has one, integer
    rounding, clamped inside its bounds — the decode half of a perturbed encoded coordinate.
    """
    ladder = _ladder(param)
    if ladder:
        index = bisect.bisect_left(ladder, value)
        near = ladder[max(0, index - 1) : index + 1]
        return min(near, key=lambda option: (abs(option - value), option))
    low, high = param["low"], param["high"]
    snapped = min(max(value, low), high)
    return int(round(snapped)) if param["type"] == "integer" else snapped


def _grid_values(param: dict, grid_points: int) -> list:
    """``param``'s grid values: its choices; its step ladder; else ``grid_points`` linear or log
    points (integers rounded and deduplicated).
    """
    if param.get("choices") is not None:
        return list(param["choices"])
    low, high = param["low"], param["high"]
    if param.get("step") is not None:
        count = int((high - low) / param["step"] + 1e-9) + 1
        values = [low + i * param["step"] for i in range(count)]
    elif param.get("scale") == "log":
        start, stop = math.log(low), math.log(high)
        values = [
            math.exp(start + (stop - start) * i / (grid_points - 1)) for i in range(grid_points)
        ]
    else:
        values = [low + (high - low) * i / (grid_points - 1) for i in range(grid_points)]
    if param["type"] == "integer":
        values = [int(round(v)) for v in values]
        values = list(dict.fromkeys(values))
    return values


def grid_size(space: dict, grid_points: int) -> int:
    """How many configurations ``grid`` covers over ``space``."""
    size = 1
    for param in space["params"].values():
        size *= len(_grid_values(param, grid_points))
    return size


def grid_at(space: dict, grid_points: int, index: int) -> dict:
    """The ``index``-th configuration of ``grid``'s cartesian product (sorted path order, the
    last path varying fastest), computed by mixed radix instead of enumerating the product.
    """
    paths = sorted(space["params"])
    values = [_grid_values(space["params"][path], grid_points) for path in paths]
    product_size = math.prod(len(v) for v in values)
    if not 0 <= index < product_size:
        raise ValueError(f"Trial {index + 1} is outside the {product_size}-point grid")
    digits = []
    for options in reversed(values):
        digits.append(index % len(options))
        index //= len(options)
    digits.reverse()
    return {
        path: options[digit]
        for path, options, digit in zip(paths, values, digits)
    }


def check_values(space: dict, values: dict) -> None:
    """Reject a proposal whose values leave their param's type, choices or bounds (``ValueError``).
    Used when the model is not a built-in pydantic config."""
    for path, param in space["params"].items():
        value = values[path]
        if param["type"] == "integer" and type(value) is not int:
            raise ValueError(f"{path}: {value!r} is not an integer")
        if param["type"] == "number" and type(value) not in (int, float):
            raise ValueError(f"{path}: {value!r} is not a number")
        if param["type"] == "string" and type(value) is not str:
            raise ValueError(f"{path}: {value!r} is not a string")
        if param["type"] == "boolean" and type(value) is not bool:
            raise ValueError(f"{path}: {value!r} is not a boolean")
        if param.get("choices") is not None:
            if value not in param["choices"]:
                raise ValueError(f"{path}: {value!r} is not one of its choices")
        elif not param["low"] <= value <= param["high"]:
            raise ValueError(f"{path}: {value!r} is outside [{param['low']}, {param['high']}]")
