# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``bayesian`` trial proposer (pure Python: ``math``, ``random``, ``hashlib`` only — the gear's
rules import no NumPy/SciPy and must not start to).

A Gaussian process with a Matern 5/2 kernel over the space's parameters mapped to the unit cube
(choices one-hot or rank-coded, ranges linear or log), fit by log marginal likelihood (Cholesky),
scored on a seeded candidate set by expected improvement — half random draws of the space, half
neighbours of the best observations. Stateless: every call rebuilds the model from the request's
``history``. ``ranked`` returns ``[]`` when no model could be fitted and the caller falls back to
the random draw.
"""

import math
import random
from typing import Any

from khai_automl.gear.decisions.sampler import draw_config, snap_value

_SQRT5 = math.sqrt(5.0)
_LENGTH_SCALES = (0.1, 0.2, 0.4, 0.8, 1.6)
_NOISES = (1e-6, 1e-3, 1e-2, 1e-1)
_NEIGHBOUR_SCALES = (0.05, 0.2)
_BEST_OBSERVATIONS = 3
_SIGMA_FLOOR = 1e-12
_TWO_PI = 2.0 * math.pi


def _dims(param: dict) -> int:
    """The encoded dimensions of one param: a one-hot block per string/boolean choice, one
    dimension otherwise.
    """
    if param.get("choices") is not None and param["type"] in ("string", "boolean"):
        return len(param["choices"])
    return 1


def _encode_param(param: dict, value: Any) -> list[float]:
    """``value`` in ``param``'s encoded coordinates (the unit cube)."""
    choices = param.get("choices")
    if choices is not None:
        options = list(choices)
        if param["type"] in ("string", "boolean"):
            return [1.0 if value == option else 0.0 for option in options]
        count = len(options)
        index = options.index(value)
        return [index / (count - 1) if count > 1 else 0.5]
    low, high = param["low"], param["high"]
    if param.get("scale") == "log":
        return [(math.log(value) - math.log(low)) / (math.log(high) - math.log(low))]
    return [(value - low) / (high - low)]


def _decode_param(param: dict, coords: list[float]) -> Any:
    """The param's value at encoded ``coords``, snapped onto the param (ladder, bounds)."""
    choices = param.get("choices")
    if choices is not None:
        options = list(choices)
        if param["type"] in ("string", "boolean"):
            index = max(range(len(options)), key=lambda i: (coords[i], -i))
            return options[index]
        count = len(options)
        index = round(coords[0] * (count - 1))
        return options[min(max(index, 0), count - 1)]
    low, high = param["low"], param["high"]
    if param.get("scale") == "log":
        value = math.exp(math.log(low) + coords[0] * (math.log(high) - math.log(low)))
    else:
        value = low + coords[0] * (high - low)
    return snap_value(param, value)


def _encode(space: dict, values: dict) -> list[float]:
    """A configuration's encoded point: every param's block in sorted path order."""
    point = []
    for path in sorted(space["params"]):
        point.extend(_encode_param(space["params"][path], values[path]))
    return point


def _decode(space: dict, point: list[float]) -> dict:
    """A configuration's values at encoded ``point`` (sorted path order)."""
    values, offset = {}, 0
    for path in sorted(space["params"]):
        param = space["params"][path]
        width = _dims(param)
        values[path] = _decode_param(param, point[offset : offset + width])
        offset += width
    return values


def _kernel(a: list[float], b: list[float], lengths: list[float]) -> float:
    """The Matern 5/2 kernel between two encoded points (unit amplitude)."""
    r = math.sqrt(
        sum(((x - y) / length) ** 2 for x, y, length in zip(a, b, lengths))
    )
    return (1.0 + _SQRT5 * r + 5.0 / 3.0 * r * r) * math.exp(-_SQRT5 * r)


def _kernel_matrix(points: list[list[float]], lengths: list[float], noise: float) -> list[list[float]]:
    """The Gram matrix of ``points`` plus ``noise`` on the diagonal."""
    size = len(points)
    matrix = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i, size):
            value = _kernel(points[i], points[j], lengths)
            matrix[i][j] = matrix[j][i] = value
        matrix[i][i] += noise
    return matrix


def _cholesky(matrix: list[list[float]]) -> list[list[float]] | None:
    """The lower Cholesky factor of ``matrix``; ``None`` when it is not positive definite."""
    size = len(matrix)
    factor = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i + 1):
            total = matrix[i][j] - sum(
                factor[i][k] * factor[j][k] for k in range(j)
            )
            if i == j:
                if total <= 0.0:
                    return None
                factor[i][j] = math.sqrt(total)
            else:
                factor[i][j] = total / factor[j][j]
    return factor


def _solve(factor: list[list[float]], rhs: list[float]) -> list[float]:
    """``factor @ factor.T`` solved for ``rhs`` (``factor`` lower-triangular, positive diagonal)."""
    size = len(factor)
    forward = [0.0] * size
    for i in range(size):
        forward[i] = (
            rhs[i] - sum(factor[i][k] * forward[k] for k in range(i))
        ) / factor[i][i]
    back = [0.0] * size
    for i in range(size - 1, -1, -1):
        back[i] = (
            forward[i] - sum(factor[k][i] * back[k] for k in range(i + 1, size))
        ) / factor[i][i]
    return back


def _forward(factor: list[list[float]], rhs: list[float]) -> list[float]:
    """``factor`` times ``rhs`` solved for the lower-triangular factor only (``L v = rhs``)."""
    size = len(factor)
    out = [0.0] * size
    for i in range(size):
        out[i] = (
            rhs[i] - sum(factor[i][k] * out[k] for k in range(i))
        ) / factor[i][i]
    return out


def _log_marginal_likelihood(
    points: list[list[float]], values: list[float], lengths: list[float], noise: float
) -> float | None:
    """The GP's log marginal likelihood of standardized ``values``; ``None`` when the Cholesky
    fails.
    """
    factor = _cholesky(_kernel_matrix(points, lengths, noise))
    if factor is None:
        return None
    alpha = _solve(factor, values)
    logdet = 2.0 * sum(math.log(factor[i][i]) for i in range(len(factor)))
    fit = sum(y * a for y, a in zip(values, alpha))
    return -0.5 * fit - 0.5 * logdet - 0.5 * len(values) * math.log(_TWO_PI)


def _fit(points: list[list[float]], values: list[float]):
    """The fitted GP ``(factor, alpha, points, lengths)`` over standardized ``values``; ``None``
    when every length-scale/noise combination's Cholesky fails. Selection: isotropic length scale
    in ``_LENGTH_SCALES`` x noise in ``_NOISES`` by marginal likelihood (first best wins), then one
    coordinate pass trying each dimension's ``l * 0.5 / 2 / 4``.
    """
    size, dims = len(points), len(points[0])
    mean = sum(values) / size
    deviation = math.sqrt(sum((y - mean) ** 2 for y in values) / size)
    standardized = [(y - mean) / (deviation or 1.0) for y in values]
    best = None  # (likelihood, lengths, noise)
    for scale in _LENGTH_SCALES:
        for noise in _NOISES:
            lengths = [scale] * dims
            likelihood = _log_marginal_likelihood(points, standardized, lengths, noise)
            if likelihood is not None and (best is None or likelihood > best[0]):
                best = (likelihood, lengths, noise)
    if best is None:
        return None
    likelihood, lengths, noise = best
    for dim in range(dims):
        candidates = []
        for factor_ in (0.5, 2.0, 4.0):
            trial = list(lengths)
            trial[dim] = lengths[dim] * factor_
            trial_likelihood = _log_marginal_likelihood(
                points, standardized, trial, noise
            )
            if trial_likelihood is not None:
                candidates.append((trial_likelihood, trial))
        if candidates:
            top = max(candidates, key=lambda item: item[0])
            if top[0] > likelihood:
                likelihood, lengths = top
    factor = _cholesky(_kernel_matrix(points, lengths, noise))
    if factor is None:
        return None
    alpha = _solve(factor, standardized)
    return factor, alpha, points, lengths


def _posterior(model, point: list[float]) -> tuple[float, float]:
    """The GP's posterior ``(mean, standard deviation)`` at encoded ``point``."""
    factor, alpha, points, lengths = model
    kernels = [_kernel(observed, point, lengths) for observed in points]
    solved = _forward(factor, kernels)
    mean = sum(k * a for k, a in zip(kernels, alpha))
    variance = _kernel(point, point, lengths) - sum(v * v for v in solved)
    return mean, math.sqrt(max(variance, 0.0))


def _phi(z: float) -> float:
    """The standard normal density at ``z``."""
    return math.exp(-0.5 * z * z) / math.sqrt(_TWO_PI)


def _phi_cdf(z: float) -> float:
    """The standard normal cumulative at ``z`` (``math.erf``)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _expected_improvement(model, incumbent: float, xi: float, point: list[float]) -> float:
    """The expected improvement of ``point`` over ``incumbent`` (maximize form)."""
    mean, sigma = _posterior(model, point)
    if sigma <= _SIGMA_FLOOR:
        return 0.0
    improvement = mean - incumbent - xi
    z = improvement / sigma
    return improvement * _phi_cdf(z) + sigma * _phi(z)


def _perturb(space: dict, point: list[float], scale: float, rng: random.Random) -> list[float]:
    """A neighbour of encoded ``point``: a ranged param's coordinate gets a gaussian step clipped
    to ``[0, 1]``; a ``choices`` param keeps its value or is redrawn with probability ``scale``.
    """
    out, offset = [], 0
    for path in sorted(space["params"]):
        param = space["params"][path]
        width = _dims(param)
        coords = point[offset : offset + width]
        if param.get("choices") is not None:
            if rng.random() < scale:
                out.extend(_encode_param(param, rng.choice(list(param["choices"]))))
            else:
                out.extend(coords)
        else:
            out.extend(
                min(max(coord + rng.gauss(0.0, scale), 0.0), 1.0) for coord in coords
            )
        offset += width
    return out


def _candidates(
    space: dict,
    points: list[list[float]],
    values: list[float],
    rng: random.Random,
    settings: dict,
) -> list[dict]:
    """The distinct candidate configurations, in generation order: half uniform draws of the
    space, half neighbours of the ``_BEST_OBSERVATIONS`` best observations (perturbation scales
    alternating ``_NEIGHBOUR_SCALES``).
    """
    total = settings["candidates"]
    random_count = total // 2
    configs = [draw_config(space, rng) for _ in range(random_count)]
    best = sorted(range(len(values)), key=lambda i: -values[i])[:_BEST_OBSERVATIONS]
    for index in range(total - random_count):
        point = points[best[index % len(best)]]
        scale = _NEIGHBOUR_SCALES[index % len(_NEIGHBOUR_SCALES)]
        configs.append(_decode(space, _perturb(space, point, scale, rng)))
    seen, distinct = set(), []
    for config in configs:
        key = tuple(sorted(config.items()))
        if key not in seen:
            seen.add(key)
            distinct.append(config)
    return distinct


def ranked(
    space: dict, observations: list[tuple[dict, float]], rng: random.Random, settings: dict
) -> list[tuple[dict, float]]:
    """The distinct candidate configurations with their expected improvement, in decreasing EI
    (generation order breaks ties); ``[]`` when no model could be fitted. ``observations`` are
    ``(values, y)`` pairs — ``y`` already negated for a minimized metric.
    """
    if not observations:
        return []
    points = [_encode(space, values) for values, _ in observations]
    values = [y for _, y in observations]
    model = _fit(points, values)
    if model is None:
        return []
    incumbent = max(_posterior(model, point)[0] for point in points)
    scored = []
    for config in _candidates(space, points, values, rng, settings):
        ei = _expected_improvement(model, incumbent, settings["xi"], _encode(space, config))
        scored.append((config, ei))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


__all__ = ["ranked"]
