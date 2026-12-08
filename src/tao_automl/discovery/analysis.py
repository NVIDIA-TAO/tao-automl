# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Conservative analysis of measured, selection-safe screening observations.

HPO trial spread is not seed noise. Parameter effects require matched values of
the other parameters, fidelity, seed and split; replicate variance requires the
same parameters and fidelity. Missing replication is explicitly unknown.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
import math
import statistics
from typing import Any

from .schema import ConfirmationAggregation, ExperimentResult, ExperimentStatus, MetricDirection, canonical_hash


def aggregate_exploration_metrics(split_metrics, metric_specs, aggregation):
    """Aggregate complete declared validation observations, never impute them."""
    if not split_metrics:
        raise ValueError("exploration observations are empty")
    if len(split_metrics) > 1 and aggregation is None:
        raise ValueError("multiple exploration splits require explicit aggregation")
    metrics = {}
    for spec in metric_specs:
        if any(spec.name not in row for row in split_metrics.values()):
            raise ValueError(f"exploration split omitted required metric {spec.name!r}")
        values = [row[spec.name] for row in split_metrics.values()]
        if len(values) == 1 or aggregation == ConfirmationAggregation.ARITHMETIC_MEAN:
            metrics[spec.name] = statistics.mean(values)
        elif aggregation == ConfirmationAggregation.WORST_CASE:
            metrics[spec.name] = (min(values) if spec.direction == MetricDirection.MAXIMIZE else max(values))
        else:
            raise ValueError("unknown exploration aggregation")
    return metrics


def screening_statistics(
    results: Sequence[ExperimentResult], metric: str,
) -> tuple[Mapping[str, float], Mapping[str, float], str]:
    """Return matched conditional effects, replicate variance and limitations."""
    eligible = [
        result for result in results
        if result.faithful and result.status == ExperimentStatus.COMPLETED
        and not result.split_purpose.is_test and metric in result.metrics
        and result.trial_parameters
    ]
    sensitivity: dict[str, float] = {}
    parameters = sorted({name for row in eligible for name in row.trial_parameters})
    contrasts = 0
    overflowed = False
    for parameter in parameters:
        groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for row in eligible:
            if parameter not in row.trial_parameters:
                continue
            controls: dict[str, Any] = {
                "recipe_id": row.recipe_id,
                "parameters": {k: v for k, v in row.trial_parameters.items() if k != parameter},
                "fidelity": row.fidelity, "seed": row.seed,
                "split": row.split_name, "fold": row.fold,
            }
            groups[canonical_hash(controls)][canonical_hash(
                row.trial_parameters[parameter]
            )].append(float(row.metrics[metric]))
        effects = [
            max(means) - min(means)
            for values in groups.values() if len(values) > 1
            for means in [[statistics.mean(items) for items in values.values()]]
        ]
        if any(not math.isfinite(value) for value in effects):
            # Do not publish a biased subset after an unrepresentable contrast.
            overflowed = True
            effects = []
        if effects:
            contrasts += len(effects)
            sensitivity[f"{parameter}.{metric}.conditional_range_mean"] = statistics.mean(effects)
            sensitivity[f"{parameter}.{metric}.matched_contexts"] = float(len(effects))

    # Each seed/fold/split cell contributes once. Repeated evaluations of the
    # identical cell do not manufacture independent replication.
    groups = defaultdict(lambda: defaultdict(list))
    for row in eligible:
        key = canonical_hash({"recipe_id": row.recipe_id, "parameters": row.trial_parameters,
                              "fidelity": row.fidelity})
        cell = (row.seed, row.fold, row.split_name)
        groups[key][cell].append(float(row.metrics[metric]))
    replicated = [tuple(values[0] for values in cells.values())
                  for cells in groups.values() if len(cells) > 1
                  and all(len(set(values)) == 1 for values in cells.values())]
    variance: dict[str, float] = {}
    known_replicate_variance = False
    if replicated:
        degrees = sum(len(values) - 1 for values in replicated)
        try:
            pooled = math.fsum(statistics.variance(values) * ((len(values) - 1) / degrees)
                               for values in replicated)
        except OverflowError:
            pooled = math.inf
        if math.isfinite(pooled):
            known_replicate_variance = True
            variance = {
                f"{metric}.pooled_within_configuration_variance": pooled,
                f"{metric}.replicate_degrees_of_freedom": float(degrees),
                f"{metric}.replicated_configurations": float(len(replicated)),
            }
        else:
            overflowed = True
    try:
        split_variances = [
            statistics.variance([metrics[metric] for metrics in row.split_metrics.values()])
            for row in eligible if len(row.split_metrics) > 1
            and all(metric in values for values in row.split_metrics.values())
        ]
    except OverflowError:
        split_variances = [math.inf]
    if any(not math.isfinite(value) for value in split_variances):
        overflowed = True
        split_variances = []
    if split_variances:
        variance[f"{metric}.mean_within_trial_split_variance"] = statistics.mean(split_variances)
        variance[f"{metric}.multi_split_trials"] = float(len(split_variances))
    notes = (
        f"{contrasts} matched parameter contexts; effects are descriptive, not causal. "
        if contrasts else "Parameter sensitivity insufficient: no matched parameter contrasts. "
    ) + (
        "Seed/fold variance measures within-configuration replication, not HPO spread."
        if known_replicate_variance else
        "Seed/fold replicate variance unknown: no unambiguous independently seeded/folded repeated configuration."
    )
    if split_variances:
        notes += " Between-split variance is descriptive heterogeneity, not independent training noise."
    if overflowed:
        notes += " Some derived statistics are unknown because finite input magnitudes overflow floating-point analysis."
    return sensitivity, variance, notes
