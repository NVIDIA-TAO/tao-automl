# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, metric-faithful recipe portfolio promotion."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from tao_automl.discovery.schema import (
    DeploymentConstraints,
    ExperimentResult,
    HardwareLimits,
    MetricDirection,
    MetricSpec,
    ObjectivePolicy,
    ResourceProfile,
    SplitPurpose,
    StrictSchema,
    canonical_hash,
)


PORTFOLIO_DIVERSITY_METHOD = "surface-mechanism-jaccard-v2"


class PortfolioError(RuntimeError):
    """The promotion policy or its evidence is invalid."""


class MissingMetricError(PortfolioError):
    """A selection operation would require inventing a missing metric."""


class PortfolioLeakageError(PortfolioError):
    """A candidate contains final-test-derived information."""


@dataclass(frozen=True, slots=True)
class MetricConstraint:
    """A directional threshold: >= for maximize, <= for minimize."""

    metric: MetricSpec
    threshold: float

    def __post_init__(self) -> None:
        """Validate a finite directional threshold."""
        if isinstance(self.threshold, bool) or not isinstance(self.threshold, (int, float)):
            raise PortfolioError("constraint threshold must be numeric")
        if not math.isfinite(float(self.threshold)):
            raise PortfolioError("constraint threshold must be finite")

    def satisfied(self, value: float) -> bool:
        """Return whether a measured value satisfies this constraint."""
        if self.metric.direction == MetricDirection.MAXIMIZE:
            return value >= self.threshold
        return value <= self.threshold


@dataclass(frozen=True, slots=True)
class SelectionCandidate:
    """Aggregate screening evidence for one immutable recipe.

    ``split_purposes`` is mandatory and must reflect every result contributing
    to ``metrics``.  Selection rejects the entire candidate when any purpose is
    test/final-test; it never tries to subtract a possibly contaminated value.
    """

    recipe_id: str
    metrics: Mapping[str, float]
    resource_usage: ResourceProfile
    split_purposes: tuple[SplitPurpose, ...]
    changed_surfaces: tuple[str, ...]
    resource_provenance: Mapping[str, str] = field(default_factory=dict)
    mechanism_categories: tuple[str, ...] = ()
    compatibility_tags: tuple[str, ...] = ()
    faithful: bool = True
    confidence: float | None = None
    uncertainty: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate and freeze measured selection evidence."""
        if not self.recipe_id or not self.recipe_id.strip():
            raise PortfolioError("candidate recipe_id must be non-empty")
        if not self.metrics:
            raise MissingMetricError(f"candidate {self.recipe_id!r} has no measured metrics")
        normalized_metrics = {}
        for name, value in self.metrics.items():
            if not isinstance(name, str) or not name:
                raise PortfolioError("candidate metric names must be non-empty strings")
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise PortfolioError(
                    f"candidate {self.recipe_id!r} metric {name!r} must be finite"
                )
            normalized_metrics[name] = float(value)
        if not self.split_purposes:
            raise PortfolioLeakageError(
                f"candidate {self.recipe_id!r} does not declare metric split purposes"
            )
        if any(not isinstance(item, SplitPurpose) for item in self.split_purposes):
            raise PortfolioError("candidate split_purposes must contain SplitPurpose values")
        if self.confidence is not None and not 0 <= self.confidence <= 1:
            raise PortfolioError("candidate confidence must be between zero and one")
        if self.uncertainty is not None and (
            not math.isfinite(self.uncertainty) or self.uncertainty < 0
        ):
            raise PortfolioError("candidate uncertainty must be finite and non-negative")
        provenance = dict(self.resource_provenance)
        profile = self.resource_usage.to_dict()
        unknown = sorted(set(provenance) - set(profile))
        if unknown:
            raise PortfolioError(
                "candidate resource provenance names unknown fields: "
                + ", ".join(unknown)
            )
        if any(
            not isinstance(value, str) or not value.strip()
            for value in provenance.values()
        ):
            raise PortfolioError(
                "candidate resource provenance values must be non-empty strings"
            )
        object.__setattr__(self, "metrics", MappingProxyType(normalized_metrics))
        object.__setattr__(
            self, "resource_provenance", MappingProxyType(provenance)
        )
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @classmethod
    def from_experiment(
        cls,
        result: ExperimentResult,
        *,
        changed_surfaces: tuple[str, ...],
        mechanism_categories: tuple[str, ...] = (),
        compatibility_tags: tuple[str, ...] = (),
    ) -> "SelectionCandidate":
        """Build from a faithful aggregate/final micro-HPO result."""
        split_purpose = getattr(result, "split_purpose", None)
        if split_purpose is None:
            raise PortfolioLeakageError(
                "experiment result has no explicit split purpose; selection fails closed"
            )
        return cls(
            recipe_id=result.recipe_id,
            metrics=result.metrics,
            resource_usage=result.resource_usage,
            split_purposes=(split_purpose,),
            changed_surfaces=changed_surfaces,
            resource_provenance=result.resource_provenance,
            mechanism_categories=mechanism_categories,
            compatibility_tags=compatibility_tags,
            faithful=result.faithful,
        )


@dataclass(frozen=True, slots=True)
class PortfolioSelectionOptions(StrictSchema):
    """Typed, technique-independent quotas for the existing selection roles."""

    max_pareto_candidates: int = 2
    max_diverse_near_leaders: int = 2
    exploration_challengers: int = 1
    near_leader_fraction: float = 0.05
    cost_dimension: str = "gpu_hours"

    def __post_init__(self) -> None:
        """Reject ambiguous quotas, tolerances and nonnumeric resource identities."""
        for name in (
            "max_pareto_candidates", "max_diverse_near_leaders", "exploration_challengers",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        value = self.near_leader_fraction
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError("near_leader_fraction must be finite and between zero and one")
        object.__setattr__(self, "near_leader_fraction", float(value))
        if (not isinstance(self.cost_dimension, str)
                or self.cost_dimension not in ResourceProfile.__dataclass_fields__
                or self.cost_dimension == "accelerator_type"):
            raise ValueError("cost_dimension must name a numeric ResourceProfile field")


@dataclass(frozen=True, slots=True)
class PortfolioPolicy:
    """Deterministic scalar, constrained, lexicographic, or Pareto policy."""

    primary_metric: MetricSpec
    objective_policy: ObjectivePolicy = ObjectivePolicy.SCALAR
    objective_metrics: tuple[MetricSpec, ...] = ()
    scalar_weights: Mapping[str, float] = field(default_factory=dict)
    constraints: tuple[MetricConstraint, ...] = ()
    lexicographic_metrics: tuple[MetricSpec, ...] = ()
    baseline_metrics: Mapping[str, float] = field(default_factory=dict)
    minimum_improvement: float = 0.0
    max_size: int = 6
    max_pareto_candidates: int = 2
    max_diverse_near_leaders: int = 2
    exploration_challengers: int = 1
    near_leader_fraction: float = 0.05
    cost_dimension: str = "gpu_hours"
    require_faithful: bool = True
    deterministic_seed: int = 0
    hardware_limits: HardwareLimits = HardwareLimits()
    deployment_constraints: DeploymentConstraints = DeploymentConstraints()
    max_wall_time_seconds_per_run: float | None = None

    def __post_init__(self) -> None:
        """Validate objective definitions and freeze policy mappings."""
        if not isinstance(self.primary_metric, MetricSpec):
            raise PortfolioError("primary_metric must be a MetricSpec")
        if not isinstance(self.objective_policy, ObjectivePolicy):
            raise PortfolioError("objective_policy must be an ObjectivePolicy")
        objectives = self.objective_metrics or (self.primary_metric,)
        if any(not isinstance(metric, MetricSpec) for metric in objectives):
            raise PortfolioError("objective_metrics must contain MetricSpec values")
        names = [metric.name for metric in objectives]
        if self.primary_metric.name not in names:
            raise PortfolioError("objective_metrics must include the primary metric")
        if len(names) != len(set(names)):
            raise PortfolioError("objective metric names must be unique")
        lexicographic = self.lexicographic_metrics or objectives
        if self.objective_policy == ObjectivePolicy.LEXICOGRAPHIC and not lexicographic:
            raise PortfolioError("lexicographic selection requires ordered metrics")
        constraints = self.constraints
        if self.objective_policy == ObjectivePolicy.CONSTRAINED and not constraints:
            constraints = tuple(
                MetricConstraint(metric, metric.minimum_acceptable)
                for metric in objectives
                if metric.minimum_acceptable is not None
            )
        if self.objective_policy == ObjectivePolicy.CONSTRAINED and not constraints:
            raise PortfolioError("constrained selection requires at least one constraint")
        if isinstance(self.max_size, bool) or not isinstance(self.max_size, int) or self.max_size <= 0:
            raise PortfolioError("portfolio max_size must be a positive integer")
        try:
            PortfolioSelectionOptions(
                max_pareto_candidates=self.max_pareto_candidates,
                max_diverse_near_leaders=self.max_diverse_near_leaders,
                exploration_challengers=self.exploration_challengers,
                near_leader_fraction=self.near_leader_fraction,
                cost_dimension=self.cost_dimension,
            )
        except ValueError as exc:
            raise PortfolioError(str(exc)) from exc
        if self.minimum_improvement < 0 or not math.isfinite(self.minimum_improvement):
            raise PortfolioError("minimum_improvement must be finite and non-negative")
        if self.minimum_improvement and self.primary_metric.name not in self.baseline_metrics:
            raise MissingMetricError(
                "minimum improvement requires an explicit primary baseline metric"
            )
        weights = dict(self.scalar_weights)
        unknown_weights = set(weights) - set(names)
        if unknown_weights:
            raise PortfolioError(f"scalar weights name unknown objectives: {sorted(unknown_weights)}")
        for name in names:
            weights.setdefault(name, 1.0)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
            for value in weights.values()
        ):
            raise PortfolioError("scalar weights must be finite and positive")
        baseline = dict(self.baseline_metrics)
        for name, value in baseline.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise PortfolioError(f"baseline metric {name!r} must be finite")
        if not isinstance(self.hardware_limits, HardwareLimits):
            raise PortfolioError("hardware_limits must be HardwareLimits")
        if not isinstance(self.deployment_constraints, DeploymentConstraints):
            raise PortfolioError(
                "deployment_constraints must be DeploymentConstraints"
            )
        if self.max_wall_time_seconds_per_run is not None and (
            isinstance(self.max_wall_time_seconds_per_run, bool)
            or not isinstance(self.max_wall_time_seconds_per_run, (int, float))
            or not math.isfinite(float(self.max_wall_time_seconds_per_run))
            or self.max_wall_time_seconds_per_run < 0
        ):
            raise PortfolioError(
                "max_wall_time_seconds_per_run must be finite and non-negative"
            )
        object.__setattr__(self, "objective_metrics", tuple(objectives))
        object.__setattr__(self, "lexicographic_metrics", tuple(lexicographic))
        object.__setattr__(self, "constraints", tuple(constraints))
        object.__setattr__(self, "scalar_weights", MappingProxyType(weights))
        object.__setattr__(self, "baseline_metrics", MappingProxyType({
            name: float(value) for name, value in baseline.items()
        }))


@dataclass(frozen=True, slots=True)
class PromotedCandidate:
    """One selected recipe annotated with its deterministic portfolio roles."""

    recipe_id: str
    roles: tuple[str, ...]
    primary_metric_value: float
    scalar_score: float
    cost_adjusted_score: float | None


@dataclass(frozen=True, slots=True)
class PromotionDecision:
    """Complete deterministic portfolio selection result."""

    selected: tuple[PromotedCandidate, ...]
    rejected: Mapping[str, tuple[str, ...]]
    pareto_frontier_recipe_ids: tuple[str, ...]
    eligible_recipe_ids: tuple[str, ...]
    policy_hash: str
    content_hash: str

    @property
    def selected_recipe_ids(self) -> tuple[str, ...]:
        """Return selected identifiers in promotion order."""
        return tuple(item.recipe_id for item in self.selected)


class PortfolioSelector:
    """Apply one deterministic portfolio policy to measured recipe evidence."""

    def __init__(self, policy: PortfolioPolicy):
        self.policy = policy

    def select(self, candidates: Iterable[SelectionCandidate]) -> PromotionDecision:
        """Validate, rank, and deterministically promote measured candidates."""
        candidates_tuple = tuple(candidates)
        by_id: dict[str, SelectionCandidate] = {}
        rejected: dict[str, list[str]] = {}
        required_metrics = self._required_metric_names()
        for candidate in candidates_tuple:
            if candidate.recipe_id in by_id:
                raise PortfolioError(f"duplicate candidate recipe_id {candidate.recipe_id!r}")
            by_id[candidate.recipe_id] = candidate
            reasons = []
            if any(purpose.is_test for purpose in candidate.split_purposes):
                reasons.append("contains test/final-test-derived metrics")
            if self.policy.require_faithful and not candidate.faithful:
                reasons.append("has no sufficiently faithful screening run")
            reasons.extend(measured_resource_contract_violations(
                candidate.resource_usage,
                candidate.resource_provenance,
                hardware_limits=self.policy.hardware_limits,
                deployment_constraints=self.policy.deployment_constraints,
                max_wall_time_seconds_per_run=(
                    self.policy.max_wall_time_seconds_per_run
                ),
            ))
            missing = sorted(required_metrics - set(candidate.metrics))
            if missing:
                reasons.append(f"missing required measured metrics: {', '.join(missing)}")
            if not missing:
                for constraint in self.policy.constraints:
                    if not constraint.satisfied(candidate.metrics[constraint.metric.name]):
                        comparator = (">=" if constraint.metric.direction == MetricDirection.MAXIMIZE else "<=")
                        reasons.append(
                            f"constraint {constraint.metric.name} {comparator} "
                            f"{constraint.threshold:g} is not satisfied"
                        )
                baseline = self.policy.baseline_metrics.get(self.policy.primary_metric.name)
                if baseline is not None:
                    improvement = _improvement(
                        candidate.metrics[self.policy.primary_metric.name], baseline,
                        self.policy.primary_metric.direction,
                    )
                    if improvement + 1e-15 < self.policy.minimum_improvement:
                        reasons.append(
                            f"primary improvement {improvement:g} is below required "
                            f"{self.policy.minimum_improvement:g}"
                        )
            if reasons:
                rejected[candidate.recipe_id] = reasons

        eligible = tuple(
            by_id[recipe_id] for recipe_id in sorted(set(by_id) - set(rejected))
        )
        if not eligible:
            return self._decision((), rejected, (), ())

        scalar_scores = self._scalar_scores(eligible)
        primary_order = sorted(
            eligible,
            key=lambda item: (
                -_oriented(item.metrics[self.policy.primary_metric.name], self.policy.primary_metric.direction),
                item.recipe_id,
            ),
        )
        policy_order = self._policy_order(eligible, scalar_scores)
        pareto = self._pareto_frontier(eligible)
        roles: dict[str, list[str]] = {}
        selected_order: list[str] = []

        def add(candidate: SelectionCandidate, role: str) -> None:
            if candidate.recipe_id not in roles and len(selected_order) >= self.policy.max_size:
                return
            if candidate.recipe_id not in roles:
                selected_order.append(candidate.recipe_id)
                roles[candidate.recipe_id] = []
            if role not in roles[candidate.recipe_id]:
                roles[candidate.recipe_id].append(role)

        add(primary_order[0], "primary_metric_leader")
        add(policy_order[0], f"{self.policy.objective_policy.value}_objective_leader")
        if self.policy.constraints:
            add(primary_order[0], "constrained_objective_leader")

        cost_adjusted_scores = {
            item.recipe_id: self._cost_adjusted(item, scalar_scores[item.recipe_id])
            for item in eligible
        }
        cost_candidates = [
            item for item in eligible if cost_adjusted_scores[item.recipe_id] is not None
        ]
        if cost_candidates:
            cost_candidates.sort(key=lambda item: (
                -float(cost_adjusted_scores[item.recipe_id]), item.recipe_id,
            ))
            add(cost_candidates[0], "best_cost_adjusted")

        pareto_order = sorted(
            pareto,
            key=lambda item: (-scalar_scores[item.recipe_id], item.recipe_id),
        )
        for candidate in pareto_order[: self.policy.max_pareto_candidates]:
            add(candidate, "pareto_optimal")

        best_value = primary_order[0].metrics[self.policy.primary_metric.name]
        tolerance = max(abs(best_value), 1.0) * self.policy.near_leader_fraction
        near = [
            item for item in primary_order
            if _directional_gap(
                best_value, item.metrics[self.policy.primary_metric.name],
                self.policy.primary_metric.direction,
            ) <= tolerance + 1e-15
        ]
        diverse_added = 0
        while diverse_added < self.policy.max_diverse_near_leaders:
            remaining = [item for item in near if item.recipe_id not in roles]
            if not remaining or len(selected_order) >= self.policy.max_size:
                break
            remaining.sort(key=lambda item: (
                -self._diversity(item, (by_id[key] for key in selected_order)),
                -scalar_scores[item.recipe_id],
                item.recipe_id,
            ))
            add(remaining[0], "mechanistically_diverse_near_leader")
            diverse_added += 1

        challengers = [item for item in eligible if item.recipe_id not in roles]
        challengers.sort(key=lambda item: (
            -self._diversity(item, (by_id[key] for key in selected_order)),
            _seeded_order(self.policy.deterministic_seed, item.recipe_id),
            item.recipe_id,
        ))
        for candidate in challengers[: self.policy.exploration_challengers]:
            add(candidate, "bounded_exploration_challenger")

        promoted = tuple(PromotedCandidate(
            recipe_id=recipe_id,
            roles=tuple(roles[recipe_id]),
            primary_metric_value=by_id[recipe_id].metrics[self.policy.primary_metric.name],
            scalar_score=scalar_scores[recipe_id],
            cost_adjusted_score=cost_adjusted_scores[recipe_id],
        ) for recipe_id in selected_order)
        return self._decision(
            promoted, rejected, tuple(item.recipe_id for item in pareto),
            tuple(item.recipe_id for item in eligible),
        )

    # Explicit architecture-language alias.
    promote = select

    def rank(self, candidates: Iterable[SelectionCandidate]) -> tuple[str, ...]:
        """Return the policy order after applying the same eligibility rules.

        This is used after full HPO and confirmation, where the workflow needs
        a total deterministic invocation order rather than a second portfolio
        with leader/diversity roles.
        """
        candidates_tuple = tuple(candidates)
        decision = self.select(candidates_tuple)
        by_id = {item.recipe_id: item for item in candidates_tuple}
        eligible = tuple(by_id[item] for item in decision.eligible_recipe_ids)
        if not eligible:
            return ()
        scalar_scores = self._scalar_scores(eligible)
        return tuple(
            item.recipe_id for item in self._policy_order(eligible, scalar_scores)
        )

    def _required_metric_names(self) -> set[str]:
        names = {item.name for item in self.policy.objective_metrics}
        names.update(item.metric.name for item in self.policy.constraints)
        if self.policy.objective_policy == ObjectivePolicy.LEXICOGRAPHIC:
            names.update(item.name for item in self.policy.lexicographic_metrics)
        return names

    def _scalar_scores(
        self,
        candidates: tuple[SelectionCandidate, ...],
    ) -> dict[str, float]:
        """Normalize measured objectives before applying explicit weights."""
        normalized_by_metric: dict[str, dict[str, float]] = {}
        for metric in self.policy.objective_metrics:
            oriented = {
                item.recipe_id: _oriented(item.metrics[metric.name], metric.direction)
                for item in candidates
            }
            low, high = min(oriented.values()), max(oriented.values())
            if high == low:
                normalized_by_metric[metric.name] = {
                    recipe_id: 1.0 for recipe_id in oriented
                }
            else:
                normalized_by_metric[metric.name] = {
                    recipe_id: (value - low) / (high - low)
                    for recipe_id, value in oriented.items()
                }
        total_weight = sum(self.policy.scalar_weights.values())
        return {
            item.recipe_id: sum(
                self.policy.scalar_weights[metric.name]
                * normalized_by_metric[metric.name][item.recipe_id]
                for metric in self.policy.objective_metrics
            ) / total_weight
            for item in candidates
        }

    def _policy_order(
        self,
        candidates: tuple[SelectionCandidate, ...],
        scalar_scores: Mapping[str, float],
    ) -> list[SelectionCandidate]:
        if self.policy.objective_policy == ObjectivePolicy.LEXICOGRAPHIC:
            return sorted(candidates, key=lambda item: (
                tuple(
                    -_oriented(item.metrics[metric.name], metric.direction)
                    for metric in self.policy.lexicographic_metrics
                ),
                item.recipe_id,
            ))
        if self.policy.objective_policy == ObjectivePolicy.PARETO:
            frontier_ids = {item.recipe_id for item in self._pareto_frontier(candidates)}
            return sorted(candidates, key=lambda item: (
                item.recipe_id not in frontier_ids,
                -scalar_scores[item.recipe_id],
                item.recipe_id,
            ))
        # Scalar and constrained selection share a scalarized rank; constraints
        # have already been applied without altering measured values.
        return sorted(candidates, key=lambda item: (
            -scalar_scores[item.recipe_id], item.recipe_id,
        ))

    def _pareto_frontier(
        self,
        candidates: tuple[SelectionCandidate, ...],
    ) -> tuple[SelectionCandidate, ...]:
        frontier = []
        for candidate in candidates:
            dominated = False
            for challenger in candidates:
                if challenger.recipe_id == candidate.recipe_id:
                    continue
                no_worse = all(
                    _oriented(challenger.metrics[metric.name], metric.direction)
                    >= _oriented(candidate.metrics[metric.name], metric.direction)
                    for metric in self.policy.objective_metrics
                )
                strictly_better = any(
                    _oriented(challenger.metrics[metric.name], metric.direction)
                    > _oriented(candidate.metrics[metric.name], metric.direction)
                    for metric in self.policy.objective_metrics
                )
                if no_worse and strictly_better:
                    dominated = True
                    break
            if not dominated:
                frontier.append(candidate)
        return tuple(sorted(frontier, key=lambda item: item.recipe_id))

    def _cost_adjusted(
        self,
        candidate: SelectionCandidate,
        scalar_score: float,
    ) -> float | None:
        cost = getattr(candidate.resource_usage, self.policy.cost_dimension)
        if cost is None or self.policy.cost_dimension not in candidate.resource_provenance:
            return None
        cost_value = float(cost)
        if cost_value == 0:
            # A zero or unmeasured cost is not evidence of infinite
            # efficiency.  Exclude it from the cost-adjusted role while still
            # allowing the candidate to compete on measured objectives.
            return None
        return scalar_score / cost_value

    @staticmethod
    def _diversity(
        candidate: SelectionCandidate,
        selected: Iterable[SelectionCandidate],
    ) -> float:
        # Compatibility labels express coexistence/deployment contracts, not
        # scientific novelty. Their free-form spelling must not outweigh a
        # genuinely different changed surface or mechanism during promotion.
        candidate_features = (
            {f"surface:{item}" for item in candidate.changed_surfaces}
            | {f"mechanism:{item}" for item in candidate.mechanism_categories}
        )
        selected_tuple = tuple(selected)
        if not selected_tuple:
            return 1.0
        distances = []
        for existing in selected_tuple:
            existing_features = (
                {f"surface:{item}" for item in existing.changed_surfaces}
                | {f"mechanism:{item}" for item in existing.mechanism_categories}
            )
            union = candidate_features | existing_features
            similarity = len(candidate_features & existing_features) / len(union) if union else 1.0
            distances.append(1.0 - similarity)
        return min(distances)

    def _decision(
        self,
        selected: tuple[PromotedCandidate, ...],
        rejected: Mapping[str, list[str]],
        pareto_ids: tuple[str, ...],
        eligible_ids: tuple[str, ...],
    ) -> PromotionDecision:
        policy_payload = {
            "primary_metric": self.policy.primary_metric,
            "objective_policy": self.policy.objective_policy,
            "objective_metrics": self.policy.objective_metrics,
            "scalar_weights": self.policy.scalar_weights,
            "constraints": [
                {"metric": item.metric, "threshold": item.threshold}
                for item in self.policy.constraints
            ],
            "lexicographic_metrics": self.policy.lexicographic_metrics,
            "baseline_metrics": self.policy.baseline_metrics,
            "minimum_improvement": self.policy.minimum_improvement,
            "max_size": self.policy.max_size,
            "max_pareto_candidates": self.policy.max_pareto_candidates,
            "max_diverse_near_leaders": self.policy.max_diverse_near_leaders,
            "exploration_challengers": self.policy.exploration_challengers,
            "near_leader_fraction": self.policy.near_leader_fraction,
            "cost_dimension": self.policy.cost_dimension,
            "require_faithful": self.policy.require_faithful,
            "diversity_method": PORTFOLIO_DIVERSITY_METHOD,
            "deterministic_seed": self.policy.deterministic_seed,
            "hardware_limits": self.policy.hardware_limits,
            "deployment_constraints": self.policy.deployment_constraints,
            "max_wall_time_seconds_per_run": (
                self.policy.max_wall_time_seconds_per_run
            ),
        }
        policy_hash = canonical_hash(policy_payload)
        rejected_frozen = MappingProxyType({
            key: tuple(values) for key, values in sorted(rejected.items())
        })
        payload = {
            "selected": [
                {
                    "recipe_id": item.recipe_id,
                    "roles": item.roles,
                    "primary_metric_value": item.primary_metric_value,
                    "scalar_score": item.scalar_score,
                    "cost_adjusted_score": (
                        "infinity" if item.cost_adjusted_score == math.inf
                        else item.cost_adjusted_score
                    ),
                }
                for item in selected
            ],
            "rejected": rejected_frozen,
            "pareto_frontier_recipe_ids": pareto_ids,
            "eligible_recipe_ids": eligible_ids,
            "policy_hash": policy_hash,
        }
        return PromotionDecision(
            selected=selected,
            rejected=rejected_frozen,
            pareto_frontier_recipe_ids=pareto_ids,
            eligible_recipe_ids=eligible_ids,
            policy_hash=policy_hash,
            content_hash=canonical_hash(payload),
        )


def select_portfolio(
    candidates: Iterable[SelectionCandidate],
    policy: PortfolioPolicy,
) -> PromotionDecision:
    """Functional convenience wrapper around :class:`PortfolioSelector`."""
    return PortfolioSelector(policy).select(candidates)


def measured_resource_contract_violations(
    profile: ResourceProfile,
    provenance: Mapping[str, str],
    *,
    hardware_limits: HardwareLimits,
    deployment_constraints: DeploymentConstraints,
    max_wall_time_seconds_per_run: float | None,
) -> tuple[str, ...]:
    """Return deterministic, fail-closed violations for measured resources.

    A default value in :class:`ResourceProfile` is not treated as an
    observation.  Every configured cap therefore requires explicit provenance
    for the corresponding value before a result can affect selection.
    """
    values = profile.to_dict()
    evidence = set(provenance)
    violations: list[str] = []

    def observed(name: str) -> Any | None:
        value = values[name]
        if name not in evidence or value is None:
            violations.append(
                f"resource contract lacks measured {name} provenance"
            )
            return None
        return value

    def maximum(name: str, limit: int | float | None, label: str) -> None:
        if limit is None:
            return
        value = observed(name)
        if value is not None and value > limit:
            violations.append(
                f"measured {name} {value:g} exceeds {label} {limit:g}"
            )

    if hardware_limits.accelerator_type is not None:
        accelerator_type = observed("accelerator_type")
        if (
            accelerator_type is not None
            and _normalized_resource_identity(str(accelerator_type))
            != _normalized_resource_identity(hardware_limits.accelerator_type)
        ):
            violations.append(
                "measured accelerator_type "
                f"{accelerator_type!r} does not match hardware limit "
                f"{hardware_limits.accelerator_type!r}"
            )
    maximum(
        "accelerator_count", hardware_limits.accelerator_count,
        "hardware accelerator_count limit",
    )
    maximum(
        "peak_gpu_memory_bytes", hardware_limits.accelerator_memory_bytes,
        "hardware accelerator_memory_bytes limit",
    )
    maximum(
        "cpu_count", hardware_limits.cpu_count,
        "hardware cpu_count limit",
    )
    maximum(
        "peak_cpu_memory_bytes", hardware_limits.cpu_memory_bytes,
        "hardware cpu_memory_bytes limit",
    )
    maximum(
        "disk_bytes", hardware_limits.disk_bytes,
        "hardware disk_bytes limit",
    )
    maximum(
        "inference_latency_ms",
        deployment_constraints.max_inference_latency_ms,
        "deployment max_inference_latency_ms",
    )
    maximum(
        "inference_memory_bytes",
        deployment_constraints.max_inference_memory_bytes,
        "deployment max_inference_memory_bytes",
    )
    maximum(
        "checkpoint_bytes", deployment_constraints.max_checkpoint_bytes,
        "deployment max_checkpoint_bytes",
    )
    maximum(
        "wall_time_seconds", max_wall_time_seconds_per_run,
        "training max_wall_time_seconds_per_run",
    )
    return tuple(violations)


def _normalized_resource_identity(value: str) -> str:
    return " ".join(value.strip().casefold().replace("_", "-").split())


def _oriented(value: float, direction: MetricDirection) -> float:
    return value if direction == MetricDirection.MAXIMIZE else -value


def _improvement(value: float, baseline: float, direction: MetricDirection) -> float:
    return value - baseline if direction == MetricDirection.MAXIMIZE else baseline - value


def _directional_gap(best: float, value: float, direction: MetricDirection) -> float:
    return best - value if direction == MetricDirection.MAXIMIZE else value - best


def _seeded_order(seed: int, recipe_id: str) -> str:
    return hashlib.sha256(f"{seed}:{recipe_id}".encode("utf-8")).hexdigest()


__all__ = [
    "MetricConstraint", "MissingMetricError", "PortfolioError", "PortfolioLeakageError",
    "PortfolioPolicy", "PortfolioSelectionOptions", "PortfolioSelector", "PromotedCandidate", "PromotionDecision",
    "SelectionCandidate", "select_portfolio",
    "measured_resource_contract_violations",
]
