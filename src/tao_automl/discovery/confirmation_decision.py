# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prospective, single-look scientific decisions from matched confirmation fits.

The resampling unit is a training seed, not an evaluator row. Intervals describe
seed variation on the frozen confirmation data, not population generalization.
Percentile bootstrap coverage is approximate, especially with few seeds.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence
from typing import Any

from .schema import (
    ExperimentResult, ExperimentStatus, MetricDirection, ProblemSpec,
    SplitPurpose, canonical_hash,
)


def confirmation_targets(problem: ProblemSpec) -> tuple[tuple[str, SplitPurpose, int | None], ...]:
    """Resolve only the prospectively declared split/fold coordinates."""
    policy = problem.validation_policy
    if policy.generate_confirmation_folds:
        return tuple(
            (name, SplitPurpose.CONFIRMATION_VALIDATION, fold)
            for name in policy.exploration_split_names
            for fold in range(policy.folds)
        )
    return tuple(
        (name, problem.dataset.split(name).purpose, problem.dataset.split(name).fold)
        for name in policy.confirmation_split_names
    )


def decide_confirmation(
    problem: ProblemSpec,
    results: Sequence[ExperimentResult],
    baseline_results: Sequence[ExperimentResult],
    *,
    protocol_constraints_satisfied: bool,
    minimum_improvement: float = 0.0,
) -> dict[str, Any]:
    """Classify a complete fixed seed set without imputing missing observations."""
    policy = problem.validation_policy.confirmation_decision_policy
    if policy is None:
        raise ValueError("a prospective confirmation decision policy is required")
    if type(protocol_constraints_satisfied) is not bool:
        raise ValueError("protocol constraint outcome must be boolean")
    if (isinstance(minimum_improvement, bool) or not isinstance(minimum_improvement, (float, int))
            or not math.isfinite(minimum_improvement) or minimum_improvement < 0):
        raise ValueError("minimum improvement must be finite and nonnegative")
    seeds = tuple(sorted(problem.validation_policy.finalist_seeds))
    targets = confirmation_targets(problem)
    if any(purpose != SplitPurpose.CONFIRMATION_VALIDATION for _, purpose, _ in targets):
        raise ValueError("confirmation decisions cannot consume exploration or final observations")
    expected = {(name, purpose, seed, fold) for name, purpose, fold in targets for seed in seeds}
    metrics = (problem.primary_metric, *problem.secondary_metrics)
    indexed = []
    errors = []
    for label, rows in (("candidate", results), ("baseline", baseline_results)):
        if any(row.split_purpose != SplitPurpose.CONFIRMATION_VALIDATION for row in rows):
            raise ValueError("confirmation decisions cannot consume exploration or final observations")
        by_key = {(row.split_name, row.split_purpose, row.seed, row.fold): row for row in rows}
        indexed.append(by_key)
        if len(rows) != len(expected) or set(by_key) != expected:
            errors.append(f"{label}: missing, duplicate or unexpected split/seed/fold observations")
        if len({row.recipe_id for row in rows}) != 1:
            errors.append(f"{label}: observations must belong to exactly one recipe")
        if any(row.status != ExperimentStatus.COMPLETED for row in rows):
            errors.append(f"{label}: incomplete execution")
        if any(metric.name not in row.metrics for row in rows for metric in metrics):
            errors.append(f"{label}: required metrics missing")
    threshold = max(float(policy.minimum_primary_improvement), float(minimum_improvement))
    report: dict[str, Any] = {
        "version": 1,
        "policy_hash": canonical_hash(policy),
        "problem_fingerprint": problem.canonical_fingerprint,
        "candidate_evidence_hash": canonical_hash(sorted(results, key=lambda row: row.experiment_id)),
        "baseline_evidence_hash": canonical_hash(sorted(baseline_results, key=lambda row: row.experiment_id)),
        "execution_completed": not errors,
        "protocol_constraints_satisfied": protocol_constraints_satisfied,
        "decision": "execution_failed" if errors else "inconclusive",
        "improvement_demonstrated": False,
        "minimum_primary_improvement": threshold,
        "seeds": list(seeds),
        "resampling_unit": "matched_training_seed_mean_across_declared_splits_and_folds",
        "interval_method": "percentile_bootstrap_bonferroni_across_metrics_and_recipe_family",
        "confidence_level": policy.confidence_level,
        "comparison_family_size": policy.comparison_family_size,
        "inconclusive_action": policy.inconclusive_action,
        "limitations": "Approximate seed-variation intervals on fixed data; no population or clean-data claim.",
        "metrics": {},
        "reasons": errors,
    }
    if errors:
        return report
    candidate, baseline = indexed
    tail = (1.0 - policy.confidence_level) / (2 * len(metrics) * policy.comparison_family_size)
    reports = report["metrics"]
    for metric in metrics:
        sign = 1 if metric.direction == MetricDirection.MAXIMIZE else -1
        deltas = [statistics.fmean(
            sign * (candidate[(name, purpose, seed, fold)].metrics[metric.name]
                    - baseline[(name, purpose, seed, fold)].metrics[metric.name])
            for name, purpose, fold in targets
        ) for seed in seeds]
        # Reuse the same deterministic seed-index draws for all metrics/recipes.
        rng = random.Random(int(canonical_hash({
            "problem": problem.canonical_fingerprint, "policy": report["policy_hash"],
        })[:16], 16))
        bootstrap = sorted(
            statistics.fmean(rng.choices(deltas, k=len(deltas)))
            for _ in range(policy.bootstrap_samples)
        )
        reports[metric.name] = {
            "direction": metric.direction.value,
            "paired_seed_improvements": dict(zip(map(str, seeds), deltas)),
            "mean_improvement": statistics.fmean(deltas),
            "ci_lower": bootstrap[math.floor(tail * (len(bootstrap) - 1))],
            "ci_upper": bootstrap[math.ceil((1 - tail) * (len(bootstrap) - 1))],
            "positive_seed_fraction": sum(value > 0 for value in deltas) / len(deltas),
        }
    primary = reports[problem.primary_metric.name]
    guardrails_pass = all(
        reports[name]["ci_lower"] >= -tolerance
        for name, tolerance in policy.secondary_max_regression.items()
    )
    regressed = primary["ci_upper"] < 0 or any(
        reports[name]["ci_upper"] < -tolerance
        for name, tolerance in policy.secondary_max_regression.items()
    )
    if not protocol_constraints_satisfied:
        report["reasons"].append("metric, objective or measured resource admission failed")
    if primary["ci_lower"] <= threshold:
        report["reasons"].append("primary improvement lower bound does not exceed the declared minimum")
    if primary["positive_seed_fraction"] < policy.minimum_positive_seed_fraction:
        report["reasons"].append("insufficient positively improving matched seeds")
    if not guardrails_pass:
        report["reasons"].append("secondary non-regression guardrail not established")
    if not report["reasons"]:
        report.update(decision="improved", improvement_demonstrated=True)
    elif regressed:
        report["decision"] = "regressed"
    return report
