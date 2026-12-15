# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Persistent closed-loop orchestration for generic AutoML Discovery Mode.

The controller is deliberately an outer workflow.  It compiles and screens
recipe-local search spaces, then delegates their optimization to the existing
``AutoML`` implementation through :mod:`tao_automl.discovery.hpo_bridge`.
Language-model output never reaches a shell or scheduler directly.
"""

from __future__ import annotations

import datetime as dt
import contextlib
import copy
import json
import math
import re
import os
import random
import socket
import statistics
import threading
import uuid
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Protocol

from tao_automl.brain.llm_client import (
    LLMAttemptAuthorizationError,
    LLMAttemptContext,
    LLMAttemptOutcome,
    LLMAttemptReplay,
)

from .adapter import (
    AdapterError, TrainerAdapter, validate_discovery_search_authority,
    validate_problem_adapter_contract,
)
from .analysis import aggregate_exploration_metrics, screening_statistics
from . import slurm_admin_cancellation, slurm_host_deadline, slurm_node_failure
from . import compute_allowance, job_allowance, recipe_execution
from .budget import (
    BudgetAllocation,
    BudgetConcurrencyError,
    BudgetError,
    BudgetExceededError,
    BudgetManager,
    BudgetState,
)
from .compatibility import (
    CompatibilityGraph, CompositionCandidate, RecipeOperationFootprint,
    _violates_resource_contract, combine_resource_profiles,
)
from .compiler import RecipeCompiler
from .confirmation_decision import confirmation_targets, decide_confirmation
from .context_gate_evidence import resolve_cited_context_evidence, validate_problem_statement_evidence
from .dependency import DependencyResolutionError, authenticate_dependency_environment
from .evidence import (
    EvidenceError,
    EvidenceKind,
    EvidenceProvider,
    EvidenceQuery,
    EvidenceRecord,
    EvidenceRetrievalError,
    EvidenceView,
    evidence_provider_measured_query_cost,
    evidence_provider_query_cost_bound,
    filter_evidence,
    validate_evidence_provenance,
)
from .evidence_cache import SQLiteEvidenceQueryCache
from .evidence_retry import EvidenceRetryPolicy, bind_policy, execute_with_recovery, resolve_policy
from .execution import (
    LOGICAL_ATTEMPT_RECOVERY_PROTOCOL,
    ExecutionReconciliationReceipt,
)
from .gates import (
    ConfiguredDependencyChecker,
    FeasibilityGateRunner,
    FeasibilityReport,
    GateResult,
    GateStatus,
)
from .hpo_bridge import (
    ExistingAutoMLBridge,
    ExecutionControlPlaneError,
    FinalEvaluationAuthorization,
    HPOBridgeError,
    NoEligibleHPOTrialError,
    HPORunResult,
    InnerOptimizerContext,
    InnerOptimizerSelector,
    RetryableLLMControlPlaneError,
    RetryableTrialError,
    TrainerExecutionEnvelope,
    TrialExecutionContext,
    TrialEvaluator,
    TrialOutcome,
    authenticate_hpo_trial_checkpoints,
    attest_trial_outcome_checkpoints,
    command_phase_resource_evidence,
    materialize_recipe_recommendation,
    _mint_final_evaluation_authorization,
)
from .isolation import IsolationError, validate_discovery_workspace
from .recovery import is_never_allocated_deadline, is_never_allocated_failure
from .optimizer_policy import OptimizerPhasePolicy, ResearchOptimizationPolicy
from .protocol_upgrade import (
    ResearchProtocolUpgradeApproval,
    load_transition,
    parse_approval,
    plan_upgrade,
    register_upgrade,
)
from .portfolio import (
    PORTFOLIO_DIVERSITY_METHOD,
    MetricConstraint,
    PortfolioError,
    PortfolioPolicy,
    PortfolioSelectionOptions,
    PortfolioSelector,
    PromotionDecision,
    SelectionCandidate,
    measured_resource_contract_violations,
)
from .research import (
    DEFAULT_GENERATION_ALLOCATION,
    INVESTIGATION_ROLES,
    GenerationAllocation,
    GenerationCategory,
    InvestigationOutput,
    ParentRecipeEvidence,
    PromptAuditRecord,
    ResearchEngine,
    ResearchGeneration,
    ResearchRole,
    _is_evidence_driven_retry,
    _proposal_content_signature,
)
from .research_cache import SQLiteResearchCallCache
from .secure_io import atomic_write_text, ensure_directory_nofollow
from .expectations import (
    BaselineReference,
    baseline_reference,
    build_expectation_ledger,
    MINIMUM_REPLICATION_PAIRS,
    open_leads,
    replication_candidates,
)
from .schema import (
    CheckpointShapeEffect,
    ConfirmationAggregation,
    DependencyChange,
    ExpectationRecord,
    ExperimentPlan,
    ExperimentResult,
    ExperimentStatus,
    ImplementationKind,
    LearningCurvePoint,
    MaturityLevel,
    MetricDirection,
    ObjectivePolicy,
    ProblemSpec,
    ProposalStatus,
    RecipeBundle,
    ResearchEvidencePacket,
    ResearchProposal,
    ResourceProfile,
    SplitPurpose,
    StrictSchema,
    canonical_hash,
    canonical_json,
    effective_research_intent,
)
from .store import (
    ClaimDisposition,
    DiscoveryStore,
    StageClaim,
    StoreError,
    sanitize_persisted_diagnostic,
)
from .training_context import SelectedTrainingContext, build_selected_training_context


# Extra trainings of the unchanged baseline used to measure run-to-run noise.
# With the verified run this gives five baseline runs: enough for a noise
# estimate whose uncertainty does not swamp it, at the cost of four trainings.
DEFAULT_BASELINE_NOISE_REPLICATES = 4
# Share of a phase's trial cap kept by a recipe that is moved from a promotion
# optimizer to full-length trials.
DEFAULT_FULL_HORIZON_TRIAL_FRACTION = 0.25
# Screening results per generation that are trained again under the baseline
# repeats' seeds before any of them may count as a lead.
DEFAULT_LEAD_REPLICATION_LIMIT = 2
# A recipe's first screening trial is the configuration its author stated, so
# an experiment is measured as designed before its search range is explored.
DEFAULT_SCREENING_STARTS_AT_DESIGNED_POINT = True


class DiscoveryControllerError(RuntimeError):
    """The workflow cannot safely advance."""


class NoEligibleDiscoveryTrialError(DiscoveryControllerError, NoEligibleHPOTrialError):
    """Measured trials remain evidence even when none can be selected."""


class ReviewedProposalError(DiscoveryControllerError):
    """Reviewed execution has no approval for a proposed mutation."""


class LLMAttemptBudgetExceededError(
    BudgetExceededError, LLMAttemptAuthorizationError
):
    """A terminal policy denial for an unreserved physical LLM attempt."""


class TerminationReason(str, Enum):
    """Persisted reason why the outer discovery loop stopped."""

    TARGET_CONFIRMED = "target_improvement_confirmed"
    BUDGET_EXHAUSTED = "global_budget_exhausted"
    MAX_GENERATIONS = "maximum_generations_completed"
    NO_DISTINCT_HYPOTHESIS = "no_materially_distinct_valid_hypothesis"
    PLATEAU = "plateau_condition_reached"
    ALL_CONSTRAINT_VIOLATIONS = "all_surviving_candidates_violate_constraints"


class ExecutionPolicy(str, Enum):
    """Whether accepted proposals require explicit operator review."""

    AUTONOMOUS = "autonomous"
    REVIEWED = "reviewed"


@dataclass(frozen=True, slots=True)
class DiscoveryLoopConfig(StrictSchema):
    """Trusted workflow policy; technique names are intentionally absent."""

    max_generations: int = 3
    proposals_per_generation: int = 8
    micro_hpo_trials: int = 4
    micro_hpo_gpu_hours_per_recipe: float = 1.0
    full_hpo_trials: int = 20
    full_hpo_seed_from_screening: bool = field(
        default=False, metadata={"omit_false_for_compatibility": True},
    )
    max_portfolio_size: int = 6
    max_compositions: int = 4
    plateau_generations: int = 2
    plateau_tolerance: float = 0.0
    plateau_metric_tolerances: Mapping[str, float] = field(default_factory=dict, metadata={"omit_empty_for_compatibility": True})
    minimum_improvement: float = 0.0
    objective_policy: ObjectivePolicy = ObjectivePolicy.SCALAR
    scalar_objective_weights: Mapping[str, float] = field(default_factory=dict)
    objective_constraints: Mapping[str, float] = field(default_factory=dict)
    lexicographic_metric_names: tuple[str, ...] = ()
    execution_policy: ExecutionPolicy = ExecutionPolicy.AUTONOMOUS
    approved_proposal_ids: tuple[str, ...] = ()
    inner_optimizer: str = "auto"
    optimizer_race: tuple[str, ...] = ()
    verify_baseline: bool = True
    confirmation_enabled: bool = False
    final_evaluation_enabled: bool = False
    deterministic_seed: int = 0
    stage_lease_seconds: float = 300.0
    phase_estimates: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    generation_allocation: GenerationAllocation = DEFAULT_GENERATION_ALLOCATION
    portfolio_selection: PortfolioSelectionOptions | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True},
    )
    # Extra trainings of the unchanged baseline under other seeds, to measure
    # run-to-run noise. None selects DEFAULT_BASELINE_NOISE_REPLICATES when the
    # baseline is verified by training; 0 disables the measurement.
    baseline_noise_replicates: int | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True},
    )
    # Operator-declared run-to-run standard deviation of the primary metric,
    # used only when no replicate measurement exists.
    primary_metric_noise_standard_deviation: float | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True},
    )
    # Share of a phase's trial cap given to a recipe that must be judged at its
    # full horizon when the phase would otherwise use a promotion optimizer.
    # None selects DEFAULT_FULL_HORIZON_TRIAL_FRACTION.
    full_horizon_trial_fraction: float | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True},
    )
    # Most screening results per generation that are trained again under the
    # baseline repeats' seeds. None selects DEFAULT_LEAD_REPLICATION_LIMIT;
    # 0 disables replication, and leads then rest on a stricter single-run rule.
    lead_replication_limit: int | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True},
    )
    # Whether the first screening trial of a recipe is the configuration its
    # author stated (where the sampler can start at a given point), with the
    # later trials exploring. None selects
    # DEFAULT_SCREENING_STARTS_AT_DESIGNED_POINT; False keeps the sampler's own
    # first draw.
    screening_starts_at_designed_point: bool | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True},
    )

    def __post_init__(self) -> None:
        """Validate bounded loop, selection, and resource-accounting policy."""
        if self.screening_starts_at_designed_point is not None and not isinstance(
            self.screening_starts_at_designed_point, bool
        ):
            raise ValueError("screening_starts_at_designed_point must be boolean")
        if self.screening_starts_at_designed_point is DEFAULT_SCREENING_STARTS_AT_DESIGNED_POINT:
            # A default written out is the same configuration as one left out.
            object.__setattr__(self, "screening_starts_at_designed_point", None)
        if not isinstance(self.full_hpo_seed_from_screening, bool):
            raise ValueError("full_hpo_seed_from_screening must be boolean")
        if self.baseline_noise_replicates is not None and (
            isinstance(self.baseline_noise_replicates, bool)
            or not isinstance(self.baseline_noise_replicates, int)
            or self.baseline_noise_replicates < 0
        ):
            raise ValueError("baseline_noise_replicates must be a non-negative integer")
        if self.primary_metric_noise_standard_deviation is not None and (
            isinstance(self.primary_metric_noise_standard_deviation, bool)
            or not isinstance(self.primary_metric_noise_standard_deviation, (int, float))
            or not math.isfinite(float(self.primary_metric_noise_standard_deviation))
            or self.primary_metric_noise_standard_deviation <= 0
        ):
            raise ValueError(
                "primary_metric_noise_standard_deviation must be finite and positive"
            )
        if self.lead_replication_limit is not None and (
            isinstance(self.lead_replication_limit, bool)
            or not isinstance(self.lead_replication_limit, int)
            or self.lead_replication_limit < 0
        ):
            raise ValueError("lead_replication_limit must be a non-negative integer")
        # A default written out is the same configuration as one left out, and
        # must have the same identity.
        for name, default in (
            ("baseline_noise_replicates", DEFAULT_BASELINE_NOISE_REPLICATES),
            ("full_horizon_trial_fraction", DEFAULT_FULL_HORIZON_TRIAL_FRACTION),
            ("lead_replication_limit", DEFAULT_LEAD_REPLICATION_LIMIT),
        ):
            if getattr(self, name) == default and not isinstance(getattr(self, name), bool):
                object.__setattr__(self, name, None)
        if self.full_horizon_trial_fraction is not None and (
            isinstance(self.full_horizon_trial_fraction, bool)
            or not isinstance(self.full_horizon_trial_fraction, (int, float))
            or not 0 < float(self.full_horizon_trial_fraction) <= 1
        ):
            raise ValueError("full_horizon_trial_fraction must lie in (0, 1]")
        if self.portfolio_selection is not None:
            if type(self.portfolio_selection) is not PortfolioSelectionOptions:
                raise ValueError("portfolio_selection must be typed PortfolioSelectionOptions")
            if self.portfolio_selection == PortfolioSelectionOptions():
                # Explicit defaults have exactly the same historic serialized
                # config, run identity and research prompt policy as omission.
                object.__setattr__(self, "portfolio_selection", None)
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0
            for value in self.plateau_metric_tolerances.values()
        ):
            raise ValueError("plateau metric tolerances must be finite and non-negative")
        object.__setattr__(self, "plateau_metric_tolerances", MappingProxyType(
            dict(self.plateau_metric_tolerances)
        ))
        for name in (
            "max_generations", "proposals_per_generation", "micro_hpo_trials",
            "full_hpo_trials", "max_portfolio_size", "plateau_generations",
        ):
            if isinstance(getattr(self, name), bool) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_compositions < 0:
            raise ValueError("max_compositions must be non-negative")
        for name in (
            "micro_hpo_gpu_hours_per_recipe", "plateau_tolerance", "minimum_improvement",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if (
            isinstance(self.stage_lease_seconds, bool)
            or not math.isfinite(self.stage_lease_seconds)
            or self.stage_lease_seconds < 3
        ):
            raise ValueError("stage_lease_seconds must be finite and at least three seconds")
        if self.inner_optimizer != "auto" and self.optimizer_race:
            raise ValueError("choose one inner optimizer or an optimizer race, not both")
        if self.inner_optimizer == "auto":
            normalized_optimizer = "auto"
        else:
            try:
                normalized_optimizer = InnerOptimizerSelector.validate_explicit(
                    self.inner_optimizer
                )
            except HPOBridgeError as exc:
                raise ValueError(str(exc)) from exc
        object.__setattr__(self, "inner_optimizer", normalized_optimizer)
        normalized_race: list[str] = []
        for algorithm in self.optimizer_race:
            try:
                normalized_race.append(
                    InnerOptimizerSelector.validate_explicit(algorithm)
                )
            except HPOBridgeError as exc:
                raise ValueError(str(exc)) from exc
        if len(normalized_race) != len(set(normalized_race)):
            raise ValueError("optimizer_race algorithms must be unique")
        object.__setattr__(self, "optimizer_race", tuple(normalized_race))
        normalized: dict[str, Mapping[str, float]] = {}
        for phase, estimates in self.phase_estimates.items():
            if not phase or not isinstance(estimates, Mapping):
                raise ValueError("phase_estimates must map phase names to numeric mappings")
            values: dict[str, float] = {}
            for dimension, value in estimates.items():
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    or value < 0
                ):
                    raise ValueError(f"invalid phase estimate {phase}.{dimension}")
                values[str(dimension)] = float(value)
            normalized[str(phase)] = MappingProxyType(values)
        object.__setattr__(self, "phase_estimates", MappingProxyType(normalized))
        for field_name in ("scalar_objective_weights", "objective_constraints"):
            values = {}
            for metric_name, value in getattr(self, field_name).items():
                if (
                    not str(metric_name).strip()
                    or isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                ):
                    raise ValueError(f"{field_name} must map metric names to finite numbers")
                if field_name == "scalar_objective_weights" and value <= 0:
                    raise ValueError("scalar objective weights must be positive")
                values[str(metric_name)] = float(value)
            object.__setattr__(self, field_name, MappingProxyType(values))
        if len(self.lexicographic_metric_names) != len(set(self.lexicographic_metric_names)):
            raise ValueError("lexicographic metric names must be unique")

    def resolved_portfolio_selection(self) -> Mapping[str, Any]:
        """Resolve one common set of defaults for planning and actual selection."""
        return MappingProxyType((self.portfolio_selection or PortfolioSelectionOptions()).to_dict())

    def resolved_objective_policy(
        self, problem: ProblemSpec,
    ) -> Mapping[str, Any]:
        """Validate and render the complete deterministic selection policy."""
        if problem.primary_metric is None:
            raise DiscoveryControllerError(
                "objective policy requires a resolved primary metric"
            )
        metrics = (problem.primary_metric, *problem.secondary_metrics)
        metrics_by_name = {item.name: item for item in metrics}
        configured_names = (
            set(self.scalar_objective_weights)
            | set(self.objective_constraints)
            | set(self.lexicographic_metric_names)
        )
        unknown = configured_names - set(metrics_by_name)
        if unknown:
            raise DiscoveryControllerError(
                f"objective policy names unknown metrics: {sorted(unknown)}"
            )
        constraints = tuple(
            MetricConstraint(metrics_by_name[name], threshold)
            for name, threshold in self.objective_constraints.items()
        )
        lexicographic = tuple(
            metrics_by_name[name] for name in self.lexicographic_metric_names
        )
        try:
            policy = PortfolioPolicy(
                primary_metric=problem.primary_metric,
                objective_policy=self.objective_policy,
                objective_metrics=metrics,
                scalar_weights=self.scalar_objective_weights,
                constraints=constraints,
                lexicographic_metrics=lexicographic,
                # Baseline reproduction may populate these metrics only during
                # execution.  Structural dry-run validation therefore leaves
                # improvement enforcement to the later measured policy.
                baseline_metrics={},
                minimum_improvement=0.0,
                max_size=self.max_portfolio_size,
                **self.resolved_portfolio_selection(),
                deterministic_seed=self.deterministic_seed,
                hardware_limits=problem.hardware_limits,
                deployment_constraints=problem.deployment_constraints,
                max_wall_time_seconds_per_run=(
                    problem.training_constraints.max_wall_time_seconds_per_run
                ),
            )
        except PortfolioError as exc:
            raise DiscoveryControllerError(
                f"invalid objective policy: {exc}"
            ) from exc
        return MappingProxyType({
            "kind": policy.objective_policy.value,
            **({"portfolio_selection": dict(self.resolved_portfolio_selection())}
               if self.portfolio_selection is not None else {}),
            "objective_metrics": [
                {"name": item.name, "direction": item.direction.value}
                for item in policy.objective_metrics
            ],
            "scalar_weights": dict(policy.scalar_weights),
            "constraints": [
                {
                    "metric": item.metric.name,
                    "direction": item.metric.direction.value,
                    "threshold": float(item.threshold),
                }
                for item in policy.constraints
            ],
            "lexicographic_metric_names": [
                item.name for item in policy.lexicographic_metrics
            ],
            "minimum_improvement": float(self.minimum_improvement),
        })


@dataclass(frozen=True, slots=True)
class DiscoveryRunPlan(StrictSchema):
    """Side-effect-free rendering of a prospective Discovery run."""

    problem_fingerprint: str
    adapter_fingerprint: str
    unresolved_facts: tuple[Mapping[str, Any], ...]
    evidence_sources: tuple[Mapping[str, Any], ...]
    research_roles: tuple[str, ...]
    inner_optimizer: str
    optimizer_race: tuple[str, ...]
    objective_policy: Mapping[str, Any]
    candidate_budget_allocation: Mapping[str, Any]
    expected_recipe_dag: Mapping[str, tuple[str, ...]]
    maximum_resource_envelope: Mapping[str, Any]
    training_jobs_submitted: int = 0
    research_coverage_warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DiscoveryRunSummary(StrictSchema):
    """Durable terminal summary of one closed-loop Discovery run."""

    problem_id: str
    termination_reason: TerminationReason
    generations_completed: int
    proposal_ids: tuple[str, ...]
    viable_recipe_ids: tuple[str, ...]
    promoted_recipe_ids: tuple[str, ...]
    full_hpo_recipe_ids: tuple[str, ...]
    confirmed_recipe_ids: tuple[str, ...]
    final_evaluation_ids: tuple[str, ...]
    budget_usage: Mapping[str, Mapping[str, float]]
    state_path: str
    selection_manifest_hash: str | None = None
    budget_breaches: tuple[Mapping[str, Any], ...] = ()
    pending_hypothesis_ids: tuple[str, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True}
    )
    scientific_qualification: str | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True}
    )
    confirmation_decisions: Mapping[str, str] = field(
        default_factory=dict, metadata={"omit_empty_for_compatibility": True}
    )


class PhaseEvaluator(Protocol):
    """Evaluate a frozen recipe on an explicitly named non-selection/final phase."""

    def __call__(
        self,
        bundle: RecipeBundle,
        config: Mapping[str, Any],
        *,
        phase: str,
        split_name: str,
        split_purpose: SplitPurpose,
        seed: int,
        fold: int | None,
        fold_seed: int | None,
        fold_count: int | None,
        checkpoint: str | None,
        authorization: FinalEvaluationAuthorization | None = None,
        selected_training_context: SelectedTrainingContext | None = None,
    ) -> TrialOutcome:
        """Evaluate one exact recipe, split purpose, seed, fold, and checkpoint."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class _StageResult:
    payload: Mapping[str, Any]
    path: Path


class _StageLease:
    """Keep an owned SQLite stage lease live during long trainer operations."""

    def __init__(
        self,
        store: DiscoveryStore,
        claim: StageClaim,
        lease_seconds: float,
    ) -> None:
        self.store = store
        self.claim = claim
        self.lease_seconds = lease_seconds
        self._stop = threading.Event()
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None
        self._finished = False
        if claim.disposition in {
            ClaimDisposition.ACQUIRED, ClaimDisposition.ALREADY_OWNED,
        }:
            self._thread = threading.Thread(
                target=self._heartbeat,
                name=f"discovery-lease-{claim.stage}-{claim.scope_id}",
                daemon=True,
            )
            self._thread.start()

    @property
    def completed_before_claim(self) -> bool:
        return self.claim.disposition == ClaimDisposition.ALREADY_COMPLETED

    @property
    def owned(self) -> bool:
        return self.claim.disposition in {
            ClaimDisposition.ACQUIRED, ClaimDisposition.ALREADY_OWNED,
        }

    @property
    def completed_output_hash(self) -> str | None:
        if not self.completed_before_claim:
            return None
        if not self.claim.output_hash:
            raise DiscoveryControllerError(
                f"completed stage {self.claim.stage}/{self.claim.scope_id} "
                "has no durable output hash"
            )
        return self.claim.output_hash

    def _heartbeat(self) -> None:
        interval = min(60.0, max(1.0, self.lease_seconds / 3.0))
        while not self._stop.wait(interval):
            try:
                self.claim = self.store.heartbeat_stage(
                    self.claim, lease_seconds=self.lease_seconds
                )
            except Exception as exc:  # The foreground fails closed at completion.
                self._error = exc
                return

    def _stop_heartbeat(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._error is not None:
            from .recovery import DeferredControlStoreError
            if isinstance(self._error, DeferredControlStoreError):
                raise DeferredControlStoreError(
                    f"storage unavailable while maintaining stage lease for "
                    f"{self.claim.stage}/{self.claim.scope_id}; durable ownership "
                    "must be reacquired before continuing"
                ) from self._error
            raise DiscoveryControllerError(
                f"lost stage lease for {self.claim.stage}/{self.claim.scope_id}: {self._error}"
            ) from self._error

    def complete(self, output_hash: str) -> None:
        if not self.owned or self._finished:
            return
        self._stop_heartbeat()
        self.store.complete_stage(self.claim, output_hash=output_hash)
        self._finished = True

    def fail(self, exact_failure: str) -> None:
        if not self.owned or self._finished:
            return
        try:
            self._stop_heartbeat()
        finally:
            self.store.fail_stage(self.claim, exact_failure=exact_failure)
            self._finished = True


class _BudgetedTrialLifecycle:
    """Count each real trainer launch while a parent resource lease is live."""

    _LLM_RESPONSE_ARTIFACT = "llm_attempt_response"
    _LLM_ADOPTION_ARTIFACT = "llm_attempt_response_adoption"

    def __init__(
        self,
        controller: "DiscoveryController",
        *,
        phase: str,
        parent_allocation_id: str,
        run_namespace: str = "default",
        settlement_namespaces: Sequence[str] | None = None,
    ) -> None:
        self.controller = controller
        self.phase = phase
        self.parent_allocation_id = parent_allocation_id
        if not run_namespace or "/" in run_namespace:
            raise ValueError("trial run_namespace must be a non-empty path component")
        self.run_namespace = run_namespace
        self.settlement_namespaces = tuple(
            dict.fromkeys(settlement_namespaces or (run_namespace,))
        )
        if run_namespace not in self.settlement_namespaces:
            raise ValueError("run namespace must be included in settlement namespaces")
        self._delivered_response_receipts: set[str] = set()
        self._reconcile_interrupted_llm_attempts()

    def _identifier(self, bundle: RecipeBundle, rec_id: int) -> str:
        namespace = canonical_hash({
            "output_root": bundle.output_root,
            "phase": self.phase,
            "parent_allocation_id": self.parent_allocation_id,
            "run_namespace": self.run_namespace,
        })[:16]
        original = f"trial-{namespace}-{rec_id:06d}"
        continuation = self.controller.store.get_artifact(
            self.controller.problem.problem_id, "evaluation_continuation", original,
        )
        if continuation is not None:
            if (continuation.get("original_attempt_id") != original
                    or continuation.get("continuation_attempt_id") != original + "-evaluation"):
                raise DiscoveryControllerError("evaluation continuation budget binding changed")
            return continuation["continuation_attempt_id"]
        return original

    def before_trial(self, bundle: RecipeBundle, rec_id: int, faithful: bool) -> str:
        allocation_id = self._identifier(bundle, rec_id)
        continuation = (self.controller.store.get_artifact(
            self.controller.problem.problem_id, "evaluation_continuation", allocation_id.removesuffix("-evaluation"))
            if allocation_id.endswith("-evaluation") else None)
        parent = self.controller.budget.get(self.parent_allocation_id)
        self.controller._require_trainer_resource_estimate(
            parent.estimate,
            category=f"{self.phase}/{bundle.recipe_id}/trials/{self.run_namespace}",
        )
        zeros = {name: 0.0 for name in self.controller.budget.dimensions}
        allocation = self.controller.budget.propose(
            allocation_id,
            f"{self.phase}/{bundle.recipe_id}/trials/{self.run_namespace}",
            zeros,
            # A command-adapter trial submits training and standalone
            # evaluation separately. Account physical launches rather than
            # only the recommendation that caused them.
            job_count=(1 if continuation is not None and continuation.get("version") == 3
                       else self.controller._physical_command_count(self.phase)),
            exploration=self.phase == "micro_hpo",
            parent_id=self.parent_allocation_id,
            metadata={
                "recipe_id": bundle.recipe_id,
                "rec_id": rec_id,
                "faithful": faithful,
                "run_namespace": self.run_namespace,
            },
        )
        self.controller._persist_budget()
        if allocation.outcome is None:
            try:
                if allocation.state == BudgetState.PROPOSED:
                    allocation = self.controller.budget.reserve(allocation_id)
                    self.controller._persist_budget()
                if allocation.state == BudgetState.RESERVED:
                    allocation = self.controller.budget.submit(allocation_id)
                    self.controller._persist_budget()
                if allocation.state in {BudgetState.SUBMITTED, BudgetState.PENDING}:
                    self.controller.budget.mark_running(allocation_id)
                    self.controller._persist_budget()
            except BudgetExceededError:
                self.controller._release_unsubmitted_reservation(allocation_id)
                self.controller._persist_budget()
                raise
        return allocation_id

    def after_trial(
        self,
        bundle: RecipeBundle,
        rec_id: int,
        faithful: bool,
        outcome: TrialOutcome,
    ) -> None:
        allocation_id = self._identifier(bundle, rec_id)
        allocation = self.controller.budget.get(allocation_id)
        if allocation.outcome is None:
            zeros = {name: 0.0 for name in self.controller.budget.dimensions}
            state = BudgetState.COMPLETED if outcome.status == "success" else BudgetState.FAILED
            self.controller.budget.settle(allocation_id, zeros, outcome=state)
            self.controller._persist_budget()

    def _llm_attempt_receipts(self):
        return tuple(
            allocation
            for allocation in self.controller.budget.allocations()
            if allocation.parent_id == self.parent_allocation_id
            and allocation.metadata.get("kind") == "llm_physical_attempt"
        )

    def _llm_attempt_identifier(self, context: LLMAttemptContext) -> str:
        namespace = canonical_hash({
            "phase": self.phase,
            "parent_allocation_id": self.parent_allocation_id,
            "run_namespace": self.run_namespace,
            "attempt": {
                "logical_call_id": context.logical_call_id,
                "attempt_id": context.attempt_id,
                "attempt_number": context.attempt_number,
                "maximum_attempts": context.maximum_attempts,
                "maximum_request_tokens": context.maximum_request_tokens,
            },
        })[:24]
        return f"llm-attempt-{namespace}"

    def _llm_response_binding(self) -> dict[str, Any]:
        """Return the immutable problem/recipe/optimizer response boundary."""
        parent = self.controller.budget.get(self.parent_allocation_id)
        recipe_id = parent.metadata.get("recipe_id")
        if not isinstance(recipe_id, str) or not recipe_id:
            category_parts = parent.category_path.split("/", 1)
            if len(category_parts) != 2 or not category_parts[1]:
                raise DiscoveryControllerError(
                    "LLM parent allocation does not identify a recipe"
                )
            recipe_id = category_parts[1]
        parent_identity = canonical_hash({
            "allocation_id": parent.allocation_id,
            "category_path": parent.category_path,
            "estimate": dict(parent.estimate),
            "metadata": dict(parent.metadata),
        })
        return {
            "problem_id": self.controller.problem.problem_id,
            "problem_fingerprint": self.controller.problem.canonical_fingerprint,
            "recipe_id": recipe_id,
            "phase": self.phase,
            "algorithm": self.run_namespace,
            "parent_allocation_id": self.parent_allocation_id,
            "parent_allocation_identity": parent_identity,
        }

    @staticmethod
    def _valid_request_fingerprint(value: Any) -> bool:
        return (
            isinstance(value, str)
            and len(value) == 64
            and all(character in "0123456789abcdef" for character in value)
        )

    def _build_llm_response_receipt(
        self,
        context: LLMAttemptContext,
        outcome: LLMAttemptOutcome,
        allocation_id: str,
    ) -> dict[str, Any]:
        """Build a self-authenticating receipt without prompts or credentials."""
        # pylint: disable=too-many-boolean-expressions
        if not self._valid_request_fingerprint(context.request_fingerprint):
            raise DiscoveryControllerError(
                "LLM response has no valid request fingerprint"
            )
        if not isinstance(outcome.response_content, str):
            raise DiscoveryControllerError(
                "a successful LLM attempt must provide response content"
            )
        if (
            isinstance(outcome.prompt_tokens, bool)
            or not isinstance(outcome.prompt_tokens, int)
            or outcome.prompt_tokens < 0
            or isinstance(outcome.completion_tokens, bool)
            or not isinstance(outcome.completion_tokens, int)
            or outcome.completion_tokens < 0
            or not math.isfinite(outcome.latency_ms)
            or outcome.latency_ms < 0
        ):
            raise DiscoveryControllerError("LLM response usage is invalid")
        payload = {
            "version": 1,
            **self._llm_response_binding(),
            "attempt_allocation_id": allocation_id,
            "logical_call_id": context.logical_call_id,
            "attempt_id": context.attempt_id,
            "attempt_number": context.attempt_number,
            "maximum_attempts": context.maximum_attempts,
            "maximum_request_tokens": context.maximum_request_tokens,
            "request_fingerprint": context.request_fingerprint,
            "model": context.model,
            "response_content": outcome.response_content,
            "prompt_tokens": outcome.prompt_tokens,
            "completion_tokens": outcome.completion_tokens,
            "latency_ms": outcome.latency_ms,
        }
        payload["response_receipt_id"] = canonical_hash(payload)
        return payload

    def _validate_llm_response_receipt(
        self, raw: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Authenticate one durable response receipt and its exact boundary."""
        # pylint: disable=too-many-boolean-expressions
        required = {
            "version", "problem_id", "problem_fingerprint", "recipe_id",
            "phase", "algorithm", "parent_allocation_id",
            "parent_allocation_identity", "attempt_allocation_id",
            "logical_call_id", "attempt_id", "attempt_number",
            "maximum_attempts", "maximum_request_tokens",
            "request_fingerprint", "model",
            "response_content", "prompt_tokens", "completion_tokens",
            "latency_ms", "response_receipt_id",
        }
        payload = dict(raw)
        if set(payload) != required or payload.get("version") != 1:
            raise DiscoveryControllerError("LLM response receipt schema is invalid")
        receipt_id = payload.pop("response_receipt_id")
        if not isinstance(receipt_id, str) or canonical_hash(payload) != receipt_id:
            raise DiscoveryControllerError("LLM response receipt hash is invalid")
        payload["response_receipt_id"] = receipt_id
        if not self._valid_request_fingerprint(payload["request_fingerprint"]):
            raise DiscoveryControllerError(
                "LLM response receipt request fingerprint is invalid"
            )
        if (
            not isinstance(payload["response_content"], str)
            or isinstance(payload["prompt_tokens"], bool)
            or not isinstance(payload["prompt_tokens"], int)
            or payload["prompt_tokens"] < 0
            or isinstance(payload["completion_tokens"], bool)
            or not isinstance(payload["completion_tokens"], int)
            or payload["completion_tokens"] < 0
            or (
                payload["maximum_request_tokens"] is not None
                and (
                    isinstance(payload["maximum_request_tokens"], bool)
                    or not isinstance(payload["maximum_request_tokens"], int)
                    or payload["maximum_request_tokens"] <= 0
                )
            )
            or isinstance(payload["latency_ms"], bool)
            or not isinstance(payload["latency_ms"], (int, float))
            or not math.isfinite(payload["latency_ms"])
            or payload["latency_ms"] < 0
        ):
            raise DiscoveryControllerError("LLM response receipt values are invalid")
        return payload

    def _llm_response_receipts(self) -> tuple[dict[str, Any], ...]:
        binding = self._llm_response_binding()
        receipts = []
        for item in self.controller.store.list_artifacts(
            self.controller.problem.problem_id,
            self._LLM_RESPONSE_ARTIFACT,
        ):
            payload = self._validate_llm_response_receipt(item)
            if (
                payload["problem_id"] != self.controller.problem.problem_id
                or payload["problem_fingerprint"]
                != self.controller.problem.canonical_fingerprint
            ):
                raise DiscoveryControllerError(
                    "LLM response receipt problem identity is invalid"
                )
            if all(payload.get(key) == value for key, value in binding.items()):
                receipts.append(payload)
        return tuple(receipts)

    def _adopted_llm_response_ids(self) -> set[str]:
        adopted: set[str] = set()
        binding = self._llm_response_binding()
        for raw in self.controller.store.list_artifacts(
            self.controller.problem.problem_id,
            self._LLM_ADOPTION_ARTIFACT,
        ):
            payload = dict(raw)
            required = {
                "version", "state", "response_receipt_ids",
                "adoption_receipt_id", *binding.keys(),
            }
            if set(payload) != required or payload.get("version") != 1:
                raise DiscoveryControllerError(
                    "LLM response adoption receipt schema is invalid"
                )
            adoption_receipt_id = payload.pop("adoption_receipt_id")
            if (
                not isinstance(adoption_receipt_id, str)
                or canonical_hash(payload) != adoption_receipt_id
            ):
                raise DiscoveryControllerError(
                    "LLM response adoption receipt hash is invalid"
                )
            payload["adoption_receipt_id"] = adoption_receipt_id
            if payload.get("state") != "adopted":
                raise DiscoveryControllerError(
                    "LLM response adoption receipt has an invalid state"
                )
            if (
                payload.get("problem_id") != self.controller.problem.problem_id
                or payload.get("problem_fingerprint")
                != self.controller.problem.canonical_fingerprint
            ):
                raise DiscoveryControllerError(
                    "LLM response adoption receipt problem identity is invalid"
                )
            if any(payload.get(key) != value for key, value in binding.items()):
                continue
            response_receipt_ids = payload.get("response_receipt_ids")
            if (
                not isinstance(response_receipt_ids, list)
                or not response_receipt_ids
                or response_receipt_ids != sorted(set(response_receipt_ids))
                or not all(
                    isinstance(item, str) and item
                    for item in response_receipt_ids
                )
            ):
                raise DiscoveryControllerError(
                    "LLM response adoption receipt has invalid response identities"
                )
            adopted.update(response_receipt_ids)
        return adopted

    def _reconcile_interrupted_llm_attempts(self) -> None:
        """Close attempt receipts whose process ended before its post-hook."""
        changed = False
        zeros = {name: 0.0 for name in self.controller.budget.dimensions}
        response_attempts = {
            item["attempt_allocation_id"] for item in self._llm_response_receipts()
        }
        for allocation in self._llm_attempt_receipts():
            if (
                allocation.outcome is not None
                or allocation.metadata.get("run_namespace") != self.run_namespace
            ):
                continue
            if allocation.allocation_id in response_attempts:
                if allocation.accounting_state != BudgetState.RESERVED:
                    raise DiscoveryControllerError(
                        "a durable LLM response has no live attempt reservation"
                    )
                self.controller.budget.settle(
                    allocation.allocation_id,
                    zeros,
                    outcome=BudgetState.COMPLETED,
                    reason=(
                        "interrupted LLM attempt adopted its durable provider "
                        "response receipt"
                    ),
                )
            elif allocation.state in {BudgetState.PROPOSED, BudgetState.RESERVED}:
                self.controller.budget.cancel_unsubmitted(
                    allocation.allocation_id,
                    reason=(
                        "interrupted LLM attempt conservatively consumed its "
                        "reserved parent call slot before transport status was known"
                    ),
                )
            else:
                self.controller.budget.settle(
                    allocation.allocation_id,
                    zeros,
                    outcome=BudgetState.FAILED,
                    reason=(
                        "interrupted LLM attempt conservatively consumed its "
                        "reserved parent call slot before transport status was known"
                    ),
                )
            changed = True
        if changed:
            self.controller._persist_budget()

    def before_llm_attempt(self, context: LLMAttemptContext) -> None:
        """Claim one pre-reserved parent call slot before a physical request."""
        with self.controller._llm_attempt_lock:
            if self.controller._budget_breaches():
                raise LLMAttemptBudgetExceededError(
                    "a prior measured budget breach closed further LLM transport"
                )
            if not self._valid_request_fingerprint(context.request_fingerprint):
                raise DiscoveryControllerError(
                    "a physical LLM request has no valid request fingerprint"
                )
            parent = self.controller.budget.get(self.parent_allocation_id)
            if "llm_calls" not in parent.estimate:
                raise LLMAttemptBudgetExceededError(
                    "LLM-backed inner optimization requires an approved llm_calls "
                    "budget dimension"
                )
            consumed_slots = len(self._llm_attempt_receipts())
            reserved_slots = float(parent.estimate["llm_calls"])
            if consumed_slots + 1 > reserved_slots + 1e-12:
                raise LLMAttemptBudgetExceededError(
                    f"physical LLM attempt would exceed the parent reservation of "
                    f"{reserved_slots:g} llm_calls"
                )
            maximum_request_tokens = context.maximum_request_tokens
            if "llm_tokens" in parent.estimate:
                if (
                    isinstance(maximum_request_tokens, bool)
                    or not isinstance(maximum_request_tokens, int)
                    or maximum_request_tokens <= 0
                ):
                    raise LLMAttemptBudgetExceededError(
                        "LLM-backed inner optimization requires a positive "
                        "transport-level maximum_request_tokens contract"
                    )
                reserved_tokens = sum(
                    int(item.metadata.get("reserved_llm_tokens", 0))
                    for item in self._llm_attempt_receipts()
                )
                token_limit = float(parent.estimate["llm_tokens"])
                if reserved_tokens + maximum_request_tokens > token_limit + 1e-12:
                    raise LLMAttemptBudgetExceededError(
                        "physical LLM attempt would exceed the parent reservation of "
                        f"{token_limit:g} llm_tokens"
                    )
            allocation_id = self._llm_attempt_identifier(context)
            zeros = {name: 0.0 for name in self.controller.budget.dimensions}
            allocation = self.controller.budget.propose(
                allocation_id,
                f"{parent.category_path}/llm_attempts/{self.run_namespace}",
                zeros,
                job_count=0,
                exploration=parent.exploration,
                parent_id=self.parent_allocation_id,
                metadata={
                    "version": 1,
                    "kind": "llm_physical_attempt",
                    "run_namespace": self.run_namespace,
                    "logical_call_id": context.logical_call_id,
                    "attempt_id": context.attempt_id,
                    "attempt_number": context.attempt_number,
                    "maximum_attempts": context.maximum_attempts,
                    "maximum_request_tokens": context.maximum_request_tokens,
                    "model": context.model,
                    "request_fingerprint": context.request_fingerprint,
                    "reserved_llm_calls": 1,
                    "reserved_llm_tokens": (
                        context.maximum_request_tokens
                        if "llm_tokens" in parent.estimate
                        else 0
                    ),
                },
            )
            self.controller._persist_budget()
            if allocation.outcome is not None:
                raise LLMAttemptBudgetExceededError(
                    "an already reconciled LLM attempt identity cannot authorize "
                    "another physical request"
                )
            try:
                if allocation.state == BudgetState.PROPOSED:
                    allocation = self.controller.budget.reserve(allocation_id)
                    self.controller._persist_budget()
                if allocation.state == BudgetState.RESERVED:
                    allocation = self.controller.budget.submit(allocation_id)
                    self.controller._persist_budget()
                if allocation.state in {BudgetState.SUBMITTED, BudgetState.PENDING}:
                    self.controller.budget.mark_running(allocation_id)
                    self.controller._persist_budget()
            except BudgetExceededError as exc:
                self.controller._release_unsubmitted_reservation(allocation_id)
                self.controller._persist_budget()
                raise LLMAttemptBudgetExceededError(str(exc)) from exc

    def replay_llm_response(
        self, context: LLMAttemptContext
    ) -> LLMAttemptReplay | None:
        """Adopt one exact unconsumed response without another provider call."""
        with self.controller._llm_attempt_lock:
            if not self._valid_request_fingerprint(context.request_fingerprint):
                raise DiscoveryControllerError(
                    "LLM replay lookup has no valid request fingerprint"
                )
            adopted = self._adopted_llm_response_ids()
            candidates = [
                item for item in self._llm_response_receipts()
                if item["request_fingerprint"] == context.request_fingerprint
                and item["model"] == context.model
                and item["response_receipt_id"] not in adopted
                and item["response_receipt_id"]
                not in self._delivered_response_receipts
            ]
            if len(candidates) > 1:
                raise DiscoveryControllerError(
                    "multiple unadopted LLM responses match one request fingerprint"
                )
            if not candidates:
                return None
            receipt = candidates[0]
            attempt_allocations = {
                item.allocation_id: item for item in self._llm_attempt_receipts()
            }
            attempt = attempt_allocations.get(receipt["attempt_allocation_id"])
            attempt_identity = {
                "logical_call_id": receipt["logical_call_id"],
                "attempt_id": receipt["attempt_id"],
                "attempt_number": receipt["attempt_number"],
                "maximum_attempts": receipt["maximum_attempts"],
                "maximum_request_tokens": receipt["maximum_request_tokens"],
                "model": receipt["model"],
                "request_fingerprint": receipt["request_fingerprint"],
            }
            if attempt is None or any(
                attempt.metadata.get(key) != value
                for key, value in attempt_identity.items()
            ):
                raise DiscoveryControllerError(
                    "LLM response receipt has no matching physical-attempt ledger entry"
                )
            if receipt["maximum_request_tokens"] != context.maximum_request_tokens:
                raise DiscoveryControllerError(
                    "LLM response receipt token bound does not match the replay request"
                )
            receipt_id = receipt["response_receipt_id"]
            self._delivered_response_receipts.add(receipt_id)
            return LLMAttemptReplay(
                response_receipt_id=receipt_id,
                request_fingerprint=receipt["request_fingerprint"],
                model=receipt["model"],
                content=receipt["response_content"],
                prompt_tokens=receipt["prompt_tokens"],
                completion_tokens=receipt["completion_tokens"],
                latency_ms=float(receipt["latency_ms"]),
                maximum_request_tokens=receipt["maximum_request_tokens"],
            )

    def after_llm_attempt(
        self, context: LLMAttemptContext, outcome: LLMAttemptOutcome
    ) -> None:
        """Reconcile exactly one attempted request without exposing prompt data."""
        with self.controller._llm_attempt_lock:
            allocation_id = self._llm_attempt_identifier(context)
            allocation = self.controller.budget.get(allocation_id)
            expected = {
                "logical_call_id": context.logical_call_id,
                "attempt_id": context.attempt_id,
                "attempt_number": context.attempt_number,
                "maximum_attempts": context.maximum_attempts,
                "maximum_request_tokens": context.maximum_request_tokens,
                "model": context.model,
                "request_fingerprint": context.request_fingerprint,
            }
            if any(allocation.metadata.get(key) != value for key, value in expected.items()):
                raise DiscoveryControllerError(
                    "LLM attempt reconciliation identity disagrees with its reservation"
                )
            if outcome.succeeded:
                response_receipt = self._build_llm_response_receipt(
                    context, outcome, allocation_id
                )
                response_receipt_id = response_receipt["response_receipt_id"]
                self.controller.store.put_artifact(
                    self.controller.problem.problem_id,
                    self._LLM_RESPONSE_ARTIFACT,
                    response_receipt_id,
                    response_receipt,
                )
                self._delivered_response_receipts.add(response_receipt_id)
            if allocation.outcome is None:
                zeros = {name: 0.0 for name in self.controller.budget.dimensions}
                state = (
                    BudgetState.COMPLETED if outcome.succeeded else BudgetState.FAILED
                )
                reason = "physical LLM attempt reconciled"
                if outcome.error_type:
                    reason += f" after {outcome.error_type}"
                self.controller.budget.settle(
                    allocation_id, zeros, outcome=state, reason=reason
                )
                self.controller._persist_budget()
            if outcome.succeeded and "llm_tokens" in self.controller.budget.dimensions:
                maximum_tokens = context.maximum_request_tokens
                measured_tokens = outcome.prompt_tokens + outcome.completion_tokens
                if (
                    not isinstance(maximum_tokens, int)
                    or measured_tokens > maximum_tokens
                ):
                    parent = self.controller.budget.get(self.parent_allocation_id)
                    measured = dict(parent.estimate)
                    measured["llm_tokens"] = float(
                        self.controller._llm_token_usage(
                            self.parent_allocation_id
                        )
                    )
                    self.controller.store.put_operational_artifact(
                        self.controller.problem.problem_id,
                        "budget_overrun",
                        self.parent_allocation_id,
                        {
                            "allocation_id": self.parent_allocation_id,
                            "approved_reservation": dict(parent.estimate),
                            "reserved": dict(parent.estimate),
                            "approved_global_limits": {
                                item.name: float(item.limit)
                                for item in self.controller.budget.envelope.limits
                            },
                            "measured_actual": measured,
                            "excess_over_reservation": {
                                name: max(
                                    0.0,
                                    measured[name] - parent.estimate[name],
                                )
                                for name in self.controller.budget.dimensions
                            },
                            "outcome": "rejected_and_stopped",
                        },
                    )
                    raise LLMAttemptBudgetExceededError(
                        "provider-reported LLM usage exceeded its pre-authorized "
                        "transport token bound"
                    )

    def acknowledge_llm_responses(self) -> None:
        """Atomically mark responses adopted after AutoML state is durable."""
        with self.controller._llm_attempt_lock:
            if not self._delivered_response_receipts:
                return
            known = {
                item["response_receipt_id"] for item in self._llm_response_receipts()
            }
            response_receipt_ids = sorted(self._delivered_response_receipts)
            if any(item not in known for item in response_receipt_ids):
                raise DiscoveryControllerError(
                    "cannot acknowledge an unknown LLM response receipt"
                )
            payload = {
                "version": 1,
                **self._llm_response_binding(),
                "state": "adopted",
                "response_receipt_ids": response_receipt_ids,
            }
            payload["adoption_receipt_id"] = canonical_hash(payload)
            self.controller.store.put_artifact(
                self.controller.problem.problem_id,
                self._LLM_ADOPTION_ARTIFACT,
                payload["adoption_receipt_id"],
                payload,
            )

    def after_run(self, bundle: RecipeBundle, result: HPORunResult) -> None:
        self.controller._commit_hpo_engine_result(
            bundle,
            result,
            phase=self.phase,
            parent_allocation_id=self.parent_allocation_id,
            run_namespace=self.run_namespace,
            settlement_namespaces=self.settlement_namespaces,
        )


class _UnexpectedCachedHPOExecution(RuntimeError):
    """A purported completed HPO cache tried to launch physical work."""


class _NoLaunchTrialLifecycle:
    """Authenticate a completed HPO result while forbidding new trial work."""

    def before_trial(self, bundle: RecipeBundle, rec_id: int, faithful: bool) -> None:
        del bundle, rec_id, faithful
        raise _UnexpectedCachedHPOExecution(
            "completed HPO cache attempted to launch a physical trial"
        )

    def after_trial(
        self,
        bundle: RecipeBundle,
        rec_id: int,
        faithful: bool,
        outcome: TrialOutcome,
    ) -> None:
        del bundle, rec_id, faithful, outcome
        raise _UnexpectedCachedHPOExecution(
            "completed HPO cache unexpectedly reported a physical trial"
        )

    def after_run(self, bundle: RecipeBundle, result: HPORunResult) -> None:
        del bundle, result

    def before_llm_attempt(self, context: LLMAttemptContext) -> None:
        del context
        raise _UnexpectedCachedHPOExecution(
            "completed HPO cache attempted a physical LLM request"
        )

    def replay_llm_response(
        self, context: LLMAttemptContext
    ) -> LLMAttemptReplay | None:
        del context
        raise _UnexpectedCachedHPOExecution(
            "completed HPO cache attempted to replay an LLM response"
        )

    def after_llm_attempt(
        self, context: LLMAttemptContext, outcome: LLMAttemptOutcome
    ) -> None:
        del context, outcome
        raise _UnexpectedCachedHPOExecution(
            "completed HPO cache unexpectedly reconciled a physical LLM request"
        )

    def acknowledge_llm_responses(self) -> None:
        """No-op because an authenticated completed run cannot issue LLM work."""


class DiscoveryController:
    """Drive baseline -> research waves -> portfolio -> existing HPO -> freeze."""

    def __init__(
        self,
        problem: ProblemSpec,
        adapter: TrainerAdapter,
        research_engine: ResearchEngine,
        workspace_root: str | Path,
        *,
        evidence: Sequence[EvidenceRecord] = (),
        config: DiscoveryLoopConfig = DiscoveryLoopConfig(),
        store: DiscoveryStore | None = None,
        budget_manager: BudgetManager | None = None,
        gate_runner: FeasibilityGateRunner | None = None,
        trial_evaluator: TrialEvaluator | None = None,
        baseline_evaluator: TrialEvaluator | None = None,
        phase_evaluator: PhaseEvaluator | None = None,
        scheduler_managed_execution: bool = False,
        scheduler_reconciliation_hash: str | None = None,
        scheduler_reconciliation_receipt: Mapping[str, Any] | None = None,
        evidence_retry_policy: EvidenceRetryPolicy | Mapping[str, Any] | None = None,
        recipe_execution_policy: recipe_execution.RecipeExecutionPolicy | Mapping[str, Any] | None = None,
        job_allowance_policy: job_allowance.JobAllowancePolicy | Mapping[str, Any] | None = None,
        compute_allowance_policy: compute_allowance.ComputeAllowancePolicy | Mapping[str, Any] | None = None,
        execution_revision=None,
        evaluation_config_repairs=(),
        owner: str | None = None,
        confirmation_retry_policy=None,
    ) -> None:
        try:
            adapter.verify_source_revision()
        except AdapterError as exc:
            raise DiscoveryControllerError(
                f"trainer source revision authentication failed: {exc}"
            ) from exc
        try:
            scoped_workspace = validate_discovery_workspace(
                workspace_root, adapter=adapter, problem=problem
            )
        except IsolationError as exc:
            raise DiscoveryControllerError(
                f"unsafe Discovery controller workspace: {exc}"
            ) from exc
        try:
            validate_discovery_search_authority(adapter)
        except AdapterError as exc:
            raise DiscoveryControllerError(str(exc)) from exc
        declared_train = tuple(adapter.spec.train_command.argv)
        declared_evaluate = tuple(adapter.spec.evaluation_command.argv)
        if problem.training_command and problem.training_command != declared_train:
            raise DiscoveryControllerError(
                "problem training command disagrees with the trainer adapter"
            )
        if problem.evaluation_command and problem.evaluation_command != declared_evaluate:
            raise DiscoveryControllerError(
                "problem evaluation command disagrees with the trainer adapter"
            )
        if not problem.training_command or not problem.evaluation_command:
            problem = replace(
                problem,
                training_command=problem.training_command or declared_train,
                evaluation_command=problem.evaluation_command or declared_evaluate,
            )
        problem.assert_executable()
        if problem.engineering_reuse_approval is not None and config.final_evaluation_enabled:
            raise DiscoveryControllerError("engineering reuse cannot enable final evaluation")
        # A supplied runner contributes execution policy, not a second problem
        # authority. Bind a private copy to this controller's canonical contract;
        # shared runners otherwise retain stale budgets or unfilled commands in
        # exact context-evidence checks. Never mutate another controller's runner.
        if gate_runner is not None:
            if gate_runner.adapter.spec != adapter.spec:
                raise DiscoveryControllerError(
                    "feasibility runner adapter disagrees with the controller adapter"
                )
            gate_runner = copy.copy(gate_runner)
            gate_runner.problem = problem
            gate_runner.adapter = adapter
        validate_problem_statement_evidence(problem)
        unknown_tolerances = set(config.plateau_metric_tolerances) - {
            metric.name for metric in (problem.primary_metric, *problem.secondary_metrics)
        }
        if unknown_tolerances:
            raise DiscoveryControllerError("plateau tolerances name undeclared metrics")
        try:
            validate_problem_adapter_contract(problem, adapter)
        except AdapterError as exc:
            raise DiscoveryControllerError(
                f"problem/trainer adapter contract mismatch: {exc}"
            ) from exc
        # Inputs feed diagnosis before selection is sealed, including on resume.
        # Apply the execution boundary during construction so dry-run cannot
        # advertise an admissible plan with holdout or unknown-split results.
        filter_evidence(evidence, EvidenceView.PRE_FINAL)
        if adapter.spec.source_revision != problem.repository.revision:
            raise DiscoveryControllerError("problem and trainer adapter source revisions disagree")
        if Path(problem.repository.source_root).expanduser().resolve() != adapter.source_root:
            raise DiscoveryControllerError("problem and trainer adapter source roots disagree")
        if config.confirmation_enabled and phase_evaluator is None:
            raise DiscoveryControllerError("confirmation requires a trusted phase evaluator")
        decision_policy = problem.validation_policy.confirmation_decision_policy
        if decision_policy is not None:
            if not config.confirmation_enabled:
                raise DiscoveryControllerError("scientific confirmation policy requires confirmation execution")
            if config.max_portfolio_size > decision_policy.comparison_family_size:
                raise DiscoveryControllerError("confirmation family size must cover the entire finalist portfolio cap")
        confirmation_observations = len(problem.validation_policy.finalist_seeds) * (
            len(problem.validation_policy.exploration_split_names)
            * problem.validation_policy.folds
            if problem.validation_policy.generate_confirmation_folds
            else len(problem.validation_policy.confirmation_split_names)
        )
        if (
            config.confirmation_enabled
            and confirmation_observations > 1
            and problem.validation_policy.confirmation_aggregation is None
        ):
            raise DiscoveryControllerError(
                "multiple confirmation observations require an explicit "
                "validation_policy.confirmation_aggregation"
            )
        if problem.known_baseline is not None and tuple(
            problem.known_baseline.split_names
        ) != tuple(problem.validation_policy.exploration_split_names):
            raise DiscoveryControllerError(
                "known baseline split_names must exactly match the executable "
                "exploration comparison protocol"
            )
        if config.final_evaluation_enabled and problem.final_test_policy.disabled:
            raise DiscoveryControllerError("final evaluation is explicitly disabled by the problem policy")
        if config.final_evaluation_enabled and phase_evaluator is None:
            raise DiscoveryControllerError("final evaluation requires a trusted phase evaluator")
        if not isinstance(scheduler_managed_execution, bool):
            raise DiscoveryControllerError(
                "scheduler_managed_execution must be boolean"
            )
        if scheduler_reconciliation_hash is not None and (
            not isinstance(scheduler_reconciliation_hash, str)
            or len(scheduler_reconciliation_hash) != 64
            or any(character not in "0123456789abcdef" for character in scheduler_reconciliation_hash)
        ):
            raise DiscoveryControllerError(
                "scheduler_reconciliation_hash must be a lowercase SHA-256 digest"
            )
        if scheduler_reconciliation_hash is not None and not scheduler_managed_execution:
            raise DiscoveryControllerError(
                "local execution cannot carry scheduler reconciliation authority"
            )
        typed_reconciliation: ExecutionReconciliationReceipt | None = None
        if scheduler_reconciliation_receipt is not None:
            if not scheduler_managed_execution or scheduler_reconciliation_hash is None:
                raise DiscoveryControllerError(
                    "scheduler reconciliation receipt requires scheduler authority "
                    "and its authenticated hash"
                )
            try:
                typed_reconciliation = ExecutionReconciliationReceipt.from_dict(
                    scheduler_reconciliation_receipt
                )
            except (TypeError, ValueError) as exc:
                raise DiscoveryControllerError(
                    "scheduler reconciliation receipt is invalid"
                ) from exc
            if (
                typed_reconciliation.canonical_fingerprint
                != scheduler_reconciliation_hash
            ):
                raise DiscoveryControllerError(
                    "scheduler reconciliation receipt differs from its "
                    "authenticated hash"
                )
        self.problem = problem
        self.adapter = adapter
        from .confirmation_checkpoint import validate_confirmation_policy
        try:
            validate_confirmation_policy(adapter.spec.checkpoint_policy, problem)
        except ValueError as exc:
            raise DiscoveryControllerError(str(exc)) from exc
        if adapter.spec.checkpoint_policy.confirmation_final_seed is not None and not config.confirmation_enabled:
            raise DiscoveryControllerError("confirmation final seed requires confirmation execution to be enabled")
        self.research_engine = research_engine
        self.workspace_root = scoped_workspace
        ensure_directory_nofollow(self.workspace_root)
        self.evidence = tuple(evidence)
        self._run_input_evidence_hashes = tuple(
            item.content_hash for item in self.evidence
        )
        self.config = config
        self._screening_handoff_cache: dict[str, Mapping[str, Any] | None] = {}
        self._baseline_resolved_config_json: str | None = None
        self._baseline_resolved_config_lock = threading.Lock()
        self.store = store or DiscoveryStore(self.workspace_root / "discovery.sqlite3")
        self.recipe_execution_policy = recipe_execution.resolve_policy(
            self.store, problem.problem_id, recipe_execution_policy,
        )
        self.job_allowance_policy = job_allowance.resolve_policy(
            self.store, problem.problem_id, job_allowance_policy,
        )
        self.compute_allowance_policy = compute_allowance.resolve_policy(
            self.store, problem.problem_id, compute_allowance_policy,
        )
        self._budget_persistence_lock = threading.RLock()
        self.evidence_retry_policy = resolve_policy(self.store, problem.problem_id, evidence_retry_policy)
        self._research_call_cache: SQLiteResearchCallCache | None = None
        if isinstance(self.research_engine, ResearchEngine):
            if self.research_engine.call_cache is not None:
                raise DiscoveryControllerError(
                    "DiscoveryController requires authority over the durable "
                    "research call cache"
                )
            self._research_call_cache = SQLiteResearchCallCache(
                self.store,
                problem.problem_id,
                delegate_audit_sink=self.research_engine.audit_sink,
            )
            self.research_engine.configure_call_cache(self._research_call_cache)
            self.research_engine.audit_sink = self._research_call_cache
            self.research_engine.configure_evidence_query_cache(
                SQLiteEvidenceQueryCache(self.store, problem.problem_id)
            )
        if problem.global_compute_budget is None:  # assert_executable makes this defensive.
            raise DiscoveryControllerError("global compute budget is absent")
        self._uses_persisted_budget = budget_manager is None
        self.budget = budget_manager or self._restore_budget(problem.global_compute_budget)
        if budget_manager is not None and (
            self.recipe_execution_policy is not None or self.job_allowance_policy is not None
            or self.compute_allowance_policy is not None
        ):
            self.budget = self._budget_from_snapshot(
                problem.global_compute_budget, budget_manager.snapshot(),
            )
        self._llm_attempt_lock = threading.RLock()
        self._evidence_attempt_lock = threading.RLock()
        self._dynamic_evidence_projection_cache: Mapping[str, Any] | None = None
        if isinstance(self.research_engine, ResearchEngine):
            self.research_engine.attach_evidence_budget_executor(
                self._execute_budgeted_evidence_query
            )
        self.compiler = RecipeCompiler(self.workspace_root, adapter, problem)
        self.gate_runner = gate_runner or FeasibilityGateRunner(problem, adapter)
        self.bridge = ExistingAutoMLBridge(
            problem,
            self.workspace_root / "automl-state",
            deterministic_seed=config.deterministic_seed,
        )
        self.trial_evaluator = trial_evaluator
        self.baseline_evaluator = baseline_evaluator or trial_evaluator
        self.phase_evaluator = phase_evaluator
        self.execution_revision = execution_revision
        if execution_revision is not None:
            from .execution_revision import ExecutionRevisionRuntime
            if not isinstance(execution_revision, ExecutionRevisionRuntime):
                raise DiscoveryControllerError("execution revision requires a trusted typed runtime")
            if trial_evaluator is None or phase_evaluator is None:
                raise DiscoveryControllerError("execution revision requires trial and matched-confirmation evaluators")
            self.trial_evaluator, self.phase_evaluator = execution_revision.wrap(trial_evaluator, phase_evaluator)
            if execution_revision.policy.repair is not None:
                self.bridge.full_hpo_namespace = execution_revision.revision
                # Replay approval is known before the provider freezes origin
                # commands; using the containing policy hash there is circular.
                self.bridge.full_hpo_execution_namespace = execution_revision.policy.repair.canonical_fingerprint
        self.scheduler_managed_execution = scheduler_managed_execution
        self.scheduler_reconciliation_hash = scheduler_reconciliation_hash
        self.scheduler_reconciliation_receipt = typed_reconciliation
        self._verified_baseline_metrics: Mapping[str, float] = (
            problem.known_baseline.metrics if problem.known_baseline else MappingProxyType({})
        )
        # Trajectory of the verified baseline run; empty until it is measured.
        self._verified_baseline_curve: tuple[LearningCurvePoint, ...] = ()
        # Further trainings of the unchanged baseline under other seeds:
        # (seed, metrics, curve) per completed run, and why any are missing.
        self._baseline_noise_runs: tuple[
            tuple[int, Mapping[str, float], tuple[LearningCurvePoint, ...]], ...
        ] = ()
        self._baseline_noise_unavailable: str | None = None
        self._baseline_noise_failures: tuple[str, ...] = ()
        self.owner = owner or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
        self.state_root = self.workspace_root / "controller-state"
        ensure_directory_nofollow(self.state_root)
        self._protocol_upgrade_record: Mapping[str, Any] | None = None
        from .evaluation_config_repair import resolve as resolve_evaluation_repairs
        self.evaluation_config_repairs = resolve_evaluation_repairs(self, evaluation_config_repairs)
        from .confirmation_retry import ConfirmationRetryPolicy
        self.confirmation_retry_policy = (
            confirmation_retry_policy
            if confirmation_retry_policy is None or isinstance(confirmation_retry_policy, ConfirmationRetryPolicy)
            else ConfirmationRetryPolicy.from_dict(confirmation_retry_policy)
        )

    # ------------------------------------------------------------------ planning
    def plan(self) -> DiscoveryRunPlan:
        """Return a side-effect-free dry run.  It never invokes an LLM or trainer."""
        objective_policy = self.config.resolved_objective_policy(self.problem)
        roles = (
            "problem_compiler", "baseline_diagnostician", "data_and_label_diagnostician",
            "metric_and_loss_diagnostician", "model_and_architecture_researcher",
            "optimization_researcher", "task_specialist_researcher",
            "literature_and_evidence_researcher", "systems_and_deployment_researcher",
            "exploratory_researcher",
            "scientific_critic", "implementation_planner", "experiment_result_analyst",
            "next_generation_synthesizer",
        )
        nodes: dict[str, tuple[str, ...]] = {}
        for generation in range(self.config.max_generations):
            for index in range(self.config.proposals_per_generation):
                nodes[f"generation-{generation}:candidate-{index}"] = ()
        for index in range(self.config.max_compositions):
            nodes[f"composition:candidate-{index}"] = ("promoted-parent-a", "promoted-parent-b")
        # Show the canonical schedule and all feasible lineage projections.
        # Unknown future eligibility is not permission to invent parents.
        rounded_counts = self.config.generation_allocation.counts(
            self.config.proposals_per_generation, generation_number=1,
        )
        generation_schedule = {
            str(generation): {
                "nominal_counts": {
                    category.value: count for category, count in
                    self.config.generation_allocation.counts(
                        self.config.proposals_per_generation, generation_number=generation,
                    ).items()
                },
                "possible_eligible_counts": [
                    {category.value: count for category, count in counts.items()}
                    for counts in self.config.generation_allocation.lineage_count_scenarios(
                        self.config.proposals_per_generation, generation_number=generation,
                    )
                ],
            }
            for generation in range(1, self.config.max_generations)
        }
        coverage_warnings = [
            f"Configured next-generation category '{category.value}' has positive "
            f"share {self.config.generation_allocation.share(category):g} "
            "but no canonical slot within this finite campaign; more eligible "
            "generations eventually schedule it without increasing the per-wave cap."
            for category in GenerationCategory
            if self.config.max_generations > 1
            and category is not GenerationCategory.FOLLOW_UP_UNEXPECTED_RESULTS
            and self.config.generation_allocation.share(category) > 0
            and not any(row["nominal_counts"][category.value] for row in generation_schedule.values())
        ]
        if self.config.max_generations == 1:
            coverage_warnings.append(
                "max_generations=1 includes only the initial research wave; "
                "there is no later wave informed by this run's experiment results."
            )
        if not getattr(self.research_engine, "evidence_providers", ()):
            coverage_warnings.append(
                "No dynamic evidence provider is configured on the research engine; "
                "the literature_and_evidence_researcher role does not enable live "
                "search. Research can still use supplied evidence, including static "
                "literature when supplied."
            )
        elif not getattr(self.research_engine, "evidence_followup_rounds", 0):
            coverage_warnings.append(
                "Evidence providers are configured but evidence_followup_rounds=0; "
                "new questions raised by investigators cannot trigger same-wave "
                "retrieval. Unresolved scientific hypotheses are retained, not recipes."
            )
        if self.config.proposals_per_generation <= len(INVESTIGATION_ROLES):
            coverage_warnings.append(
                "This narrow initial wave allocates at most one executable proposal "
                "per investigator. Non-executable hypotheses can retain distinct "
                "mechanisms, but this is not exhaustive scientific coverage."
            )
        if self.problem.scientific_qualification is not None:
            coverage_warnings.append(
                "Engineering-only historical input reuse: screening, HPO and confirmation "
                "exercise the implementation but cannot establish a clean scientific "
                "improvement. Final evaluation and target-confirmed termination are disabled."
            )
        allocation = {
            "max_generations": self.config.max_generations,
            "proposals_per_generation": self.config.proposals_per_generation,
            "maximum_llm_response_attempts": (
                self._maximum_research_response_attempts()
            ),
            "micro_hpo_trials_per_viable_recipe": self.config.micro_hpo_trials,
            "full_hpo_trials_per_promoted_recipe": self.config.full_hpo_trials,
            "full_hpo_seed_from_screening": self.config.full_hpo_seed_from_screening,
            "screening_initialization_algorithms": ["bayesian", "bfbo"],
            "max_promoted_recipes": self.config.max_portfolio_size,
            "max_compositions": self.config.max_compositions,
            "generation_shares": self.config.generation_allocation.to_dict(),
            "next_generation_proposal_counts": {
                category.value: count for category, count in rounded_counts.items()
            },
            "generation_allocation_policy": "weighted-virtual-finish-v1",
            "generation_proposal_schedule": generation_schedule,
            "phase_estimates": {
                phase: dict(values) for phase, values in self.config.phase_estimates.items()
            },
            "confirmation_enabled": self.config.confirmation_enabled,
            "confirmation_decision_policy": (
                self.problem.validation_policy.confirmation_decision_policy.to_dict()
                if self.problem.validation_policy.confirmation_decision_policy is not None else None
            ),
            "final_evaluation_enabled": self.config.final_evaluation_enabled,
            "baseline_feasibility_enabled": self.config.verify_baseline,
            "evidence_followup_rounds": getattr(self.research_engine, "evidence_followup_rounds", 0),
            "hypotheses_per_role": getattr(self.research_engine, "hypotheses_per_role", 0),
            "hypothesis_policy": "Scientific hypotheses are non-executable until independently critiqued and resolved into gated recipes.",
        }
        envelope = self._dry_run_envelope()
        if self.job_allowance_policy is not None:
            allocation["job_allowance"] = self.job_allowance_policy.to_dict()
        if self.compute_allowance_policy is not None:
            allocation["compute_allowance"] = self.compute_allowance_policy.to_dict()
            envelope["original_limits"] = {
                item.name: item.limit for item in self.problem.global_compute_budget.limits
            }
        if self.recipe_execution_policy is not None:
            allocation["recipe_execution"] = self.recipe_execution_policy.to_dict()
            allocation["recipe_execution"]["trials_within_each_recipe"] = "sequential"
            envelope["max_concurrency"] = self.budget.envelope.max_concurrency
            envelope["maximum_simultaneous_accelerators"] = (
                self.recipe_execution_policy.max_concurrent_recipes
                * (self.problem.hardware_limits.accelerator_count or 0)
            )
        allocation["dynamic_evidence"] = envelope["dynamic_evidence"]
        capacity = envelope["micro_hpo_capacity"]
        allocation["micro_hpo_capacity"] = capacity
        composition_capacity = envelope["composition_capacity"]
        allocation["composition_capacity"] = composition_capacity
        if composition_capacity["enabled"] and not composition_capacity["base_profile_admissible"]:
            coverage_warnings.append(
                "The conservative two-parent base-profile composition exceeds or "
                "cannot verify the hardware/deployment/training-time contract. Inspect "
                "composition_capacity before promising a composed-recipe experiment. "
                "Review trusted estimates or explicitly provision a fresh approved "
                "contract; do not change a frozen run or bypass compatibility gates. "
                "Candidate-specific profiles and actual compatibility remain unresolved."
            )
        maximum = capacity["base_profile_maximum_trials"]
        if maximum is not None and maximum < self.config.micro_hpo_trials:
            coverage_warnings.append(
                f"Requested micro_hpo_trials={self.config.micro_hpo_trials}, but "
                f"the per-recipe compute cap admits at most {maximum} attempt(s) "
                "under the base-profile execution bound. Recipe resource deltas "
                "can reduce this further. One attempt is screening, not a "
                "multiple-configuration tuning demonstration; revise the approved "
                "recipe allowance or execution contract before starting a new run."
            )
        return DiscoveryRunPlan(
            problem_fingerprint=self.problem.canonical_fingerprint,
            adapter_fingerprint=self.adapter.spec.canonical_fingerprint,
            unresolved_facts=tuple(item.to_dict() for item in self.problem.unresolved_facts),
            evidence_sources=tuple({
                "record_id": item.record_id,
                "kind": item.kind.value,
                "title": item.provenance.source_title,
                "location": item.provenance.source_location,
            } for item in self.evidence),
            research_roles=roles,
            inner_optimizer=self.config.inner_optimizer,
            optimizer_race=self.config.optimizer_race,
            objective_policy=objective_policy,
            candidate_budget_allocation=allocation,
            expected_recipe_dag=nodes,
            maximum_resource_envelope=envelope,
            training_jobs_submitted=0,
            research_coverage_warnings=tuple(coverage_warnings),
        )

    def _dynamic_evidence_budget_projection(
        self, dimensions: Mapping[str, float],
    ) -> Mapping[str, Any]:
        """Resolve every worst-case role/generation connector reservation."""
        if self._dynamic_evidence_projection_cache is not None:
            return json.loads(canonical_json(
                self._dynamic_evidence_projection_cache
            ))
        if not isinstance(self.research_engine, ResearchEngine):
            projection = {
                "query_count": 0,
                "total_maximum_cost": {name: 0.0 for name in dimensions},
                "queries": [],
            }
            self._dynamic_evidence_projection_cache = projection
            return json.loads(canonical_json(projection))
        queries = self.research_engine.planned_evidence_queries(
            self.problem,
            max_generations=self.config.max_generations,
            proposals_per_generation=self.config.proposals_per_generation,
            allocation=self.config.generation_allocation,
        )
        entries = []
        totals = {name: 0.0 for name in dimensions}
        for query in queries:
            provider_bounds = {
                provider.provider_id: dict(evidence_provider_query_cost_bound(
                    provider, query, tuple(dimensions)
                ))
                for provider in self.research_engine.evidence_providers
            }
            maximum = {
                name: sum(
                    provider_bounds[provider.provider_id][name]
                    for provider in self.research_engine.evidence_providers
                )
                for name in dimensions
            }
            if self.evidence_retry_policy is not None:
                maximum = self.evidence_retry_policy.maximum_cost(maximum)
            for name, amount in maximum.items():
                totals[name] += amount
            entries.append({
                "query_fingerprint": canonical_hash(query),
                "slot_fingerprint": self._evidence_query_budget_slot(query),
                "consumer_role": query.consumer_role,
                "generation_number": query.generation_number,
                "provider_bounds": provider_bounds,
                "maximum_cost": maximum,
            })
        projection = {
            "query_count": len(entries),
            "total_maximum_cost": totals,
            "queries": entries,
        }
        if self.evidence_retry_policy is not None:
            projection["retry_policy"] = self.evidence_retry_policy.to_dict()
            projection["maximum_collection_attempts"] = len(entries) * self.evidence_retry_policy.max_attempts
        self._dynamic_evidence_projection_cache = projection
        return json.loads(canonical_json(projection))

    @staticmethod
    def _evidence_query_budget_slot(query: EvidenceQuery) -> str:
        """Identify one advertised query slot while excluding residual values."""
        return canonical_hash({
            "problem_fingerprint": query.problem_fingerprint,
            "view": query.view,
            "allowed_kinds": query.allowed_kinds,
            "selection_sealed": query.selection_sealed,
            "consumer_role": query.consumer_role,
            "generation_number": query.generation_number,
            "topics": query.topics,
            "generation_category": query.residual_context.get("generation_category"),
            "replenishment_round": query.residual_context.get("replenishment_round", 0),
            "evidence_followup_round": query.residual_context.get("evidence_followup_round", 0),
            "max_records": query.max_records,
            "max_total_bytes": query.max_total_bytes,
        })

    def _maximum_research_response_attempts(self) -> int:
        """Return the trusted per-role physical-attempt ceiling."""
        attempts = getattr(
            self.research_engine, "maximum_response_attempts", 1
        )
        if (
            isinstance(attempts, bool)
            or not isinstance(attempts, int)
            or not 1 <= attempts <= ResearchEngine.MAX_VALIDATION_RETRIES + 1
        ):
            raise DiscoveryControllerError(
                "research engine returned an invalid response-attempt bound"
            )
        return attempts

    def _logical_research_call_bound(
        self,
        generation_number: int,
        *,
        parent_recipes_available: bool | None = None,
        composition_candidates_available: bool | None = None,
    ) -> int:
        """Bound the built-in schedule without charging a separate problem compiler.

        Unknown dry-run lineage enumerates the same finite eligibility states
        as dispatch, including redistribution. It never assumes critic
        acceptance or skips a possible planner. Custom engines, including overriding subclasses,
        retain the legacy allowance because their dispatch is not known here.
        """
        if type(self.research_engine) is not ResearchEngine:
            # First wave: nine investigators, critic and planner, with one
            # spare. Later waves: analyst, five categories, critic and planner.
            legacy = 12 if generation_number == 0 else 8
            if isinstance(self.research_engine, ResearchEngine):
                # A subclass may inherit the new bounded expansion while its
                # base schedule remains unknown. Retain the legacy conservative
                # schedule, expanding it rather than under-advertising calls.
                return legacy * (1 + self.research_engine.replenishment_rounds) * (
                    1 + (self.research_engine.evidence_followup_rounds
                         if self.research_engine.evidence_providers else 0)
                )
            return legacy
        refills = self.research_engine.replenishment_rounds
        research_attempts = 1 + (
            self.research_engine.evidence_followup_rounds
            if self.research_engine.evidence_providers else 0
        )
        if generation_number == 0:
            return (len(INVESTIGATION_ROLES) * research_attempts + 2
                    + refills * (min(len(INVESTIGATION_ROLES), self.config.proposals_per_generation)
                                 * research_attempts + 2))
        scenarios = self.config.generation_allocation.lineage_count_scenarios(
            self.config.proposals_per_generation,
            generation_number=generation_number,
            parent_recipes_available=parent_recipes_available,
            composition_candidates_available=composition_candidates_available,
        )
        category_calls = max(sum(count > 0 for count in counts.values()) for counts in scenarios)
        # Analysis always runs. With no enabled feasible synthesis category,
        # an empty candidate set cannot cause critique or implementation calls.
        return 1 + (1 + refills) * (category_calls * research_attempts + (2 if category_calls else 0))

    def _dry_run_envelope(self) -> Mapping[str, Any]:
        dimensions = {item.name: float(item.limit) for item in self.budget.envelope.limits}
        base_profile_scenario = {name: 0.0 for name in dimensions}
        overrides = (
            self.problem.base_configuration
            if isinstance(self.problem.base_configuration, Mapping) else None
        )
        base_profile = self.adapter.estimate_resources(
            self.adapter.resolve_base_config(overrides)
        )
        combined_profile = combine_resource_profiles((base_profile, base_profile))
        resource_contract_admissible = not _violates_resource_contract(
            combined_profile, self.problem.hardware_limits,
            self.problem.deployment_constraints,
        )
        wall_time_limit = self.problem.training_constraints.max_wall_time_seconds_per_run
        training_wall_time_admissible = (
            wall_time_limit is None or combined_profile.wall_time_seconds <= wall_time_limit
        )
        composition_capacity = {
            "enabled": self.config.max_compositions > 0,
            "projected_parent_count": 2,
            "resource_aggregation": "conservative-additive-parent-profiles",
            "base_profile_combination": combined_profile.to_dict(),
            "hardware_limits": self.problem.hardware_limits.to_dict(),
            "deployment_constraints": self.problem.deployment_constraints.to_dict(),
            "max_wall_time_seconds_per_run": wall_time_limit,
            "resource_contract_admissible": resource_contract_admissible,
            "training_wall_time_admissible": training_wall_time_admissible,
            "base_profile_admissible": (
                resource_contract_admissible and training_wall_time_admissible
            ),
            "resource_deltas_unresolved": True,
            "qualification": (
                "Base-configuration scenario, not a measured combination or a "
                "guarantee of candidate eligibility. Config-dependent estimates, "
                "recipe deltas, parent selection and non-resource conflicts remain "
                "unknown. Uses the execution compatibility and training wall-time "
                "admission policies without changing limits."
            ),
        }
        # Share execution's normalized bound, including backend deadlines and
        # all train/evaluate commands. Requested trial counts are not capacity.
        capacity = {
            "requested_trials": self.config.micro_hpo_trials,
            "compute_hour_cap": self.config.micro_hpo_gpu_hours_per_recipe,
            "compute_basis": None,
            "base_profile_compute_hours_per_attempt": None,
            "base_profile_maximum_trials": None,
            "resource_deltas_unresolved": True,
            "qualification": (
                "Upper bound before recipe deltas, remaining global/category "
                "budgets, retries and optimizer termination; not a trial guarantee."
            ),
        }
        try:
            basis, bound = self._micro_hpo_compute_bound(
                base_profile, "micro_hpo",
                self._estimate(
                    "micro_hpo", profile=base_profile, multiplier=1.0,
                    execution_evaluator=self.trial_evaluator,
                ),
            )
        except DiscoveryControllerError as exc:
            # Planning can describe an unresolved cost, but execution still
            # requires a positive trusted bound. No fallback cost is invented.
            capacity["unresolved_reason"] = str(exc)
        else:
            capacity.update(
                compute_basis=basis,
                base_profile_compute_hours_per_attempt=bound,
                base_profile_maximum_trials=min(
                    self.config.micro_hpo_trials,
                    math.floor(
                        (self.config.micro_hpo_gpu_hours_per_recipe + 1e-15) / bound
                    ),
                ),
            )
        total_candidates = self.config.max_generations * self.config.proposals_per_generation
        composition_candidates = min(
            self.config.max_compositions,
            max(0, self.config.max_generations - 1) * self.config.proposals_per_generation,
        )
        ordinary_candidates = max(0, total_candidates - composition_candidates)
        logical_research_calls = sum(
            self._logical_research_call_bound(generation_number)
            for generation_number in range(self.config.max_generations)
        )
        research_calls = (
            logical_research_calls
            * self._maximum_research_response_attempts()
        )
        if self.problem.validation_policy.generate_confirmation_folds:
            confirmation_views = (
                len(self.problem.validation_policy.exploration_split_names)
                * self.problem.validation_policy.folds
            )
        else:
            confirmation_views = len(self.problem.validation_policy.confirmation_split_names)
        phase_counts = {
            "context_building": 1,
            "llm_research": research_calls,
            "static_checks": total_candidates + int(self.config.verify_baseline),
            "smoke_tests": total_candidates + int(self.config.verify_baseline),
            "micro_hpo": (
                ordinary_candidates * self.config.micro_hpo_trials
                + int(self.config.verify_baseline)
                + self._planned_baseline_noise_replicates()[0]
                # Each replicated screening result is trained once per baseline repeat.
                + self.config.max_generations * self._lead_replication_limit()
                * self._planned_baseline_noise_replicates()[0]
            ),
            "composition": composition_candidates * self.config.micro_hpo_trials,
            "full_hpo": (
                self.config.max_portfolio_size
                * self.config.full_hpo_trials
                * (len(tuple(dict.fromkeys(self.config.optimizer_race))) or 1)
            ),
            "confirmation": (
                (
                    self.config.max_portfolio_size
                    + int(
                        self.problem.validation_policy.matched_baseline_confirmation
                        or self.problem.target_improvement is not None
                        or self.config.minimum_improvement > 0
                    )
                )
                * len(self.problem.validation_policy.finalist_seeds)
                * confirmation_views
                if self.config.confirmation_enabled else 0
            ),
            "final_evaluation": (
                min(
                    self.problem.final_test_policy.max_evaluations,
                    self.config.max_portfolio_size
                    * len(self.problem.final_test_policy.split_names),
                )
                if self.config.final_evaluation_enabled else 0
            ),
        }
        for phase, count in phase_counts.items():
            profile = (
                base_profile
                if phase in {
                    "smoke_tests", "micro_hpo", "composition", "full_hpo",
                    "confirmation", "final_evaluation",
                }
                else None
            )
            estimate = self._estimate(
                phase,
                profile=profile,
                multiplier=float(count),
                generated_confirmation_fold=(
                    phase == "confirmation"
                    and self.problem.validation_policy.generate_confirmation_folds
                ),
            )
            for name, value in estimate.items():
                base_profile_scenario[name] += value
        dynamic_evidence = self._dynamic_evidence_budget_projection(dimensions)
        for name, value in dynamic_evidence["total_maximum_cost"].items():
            base_profile_scenario[name] += float(value)
        maximum_jobs = (
            self._static_gate_scheduler_job_count() * phase_counts["static_checks"]
            + self._physical_command_count("smoke_tests") * phase_counts["smoke_tests"]
            + self._physical_command_count("micro_hpo") * phase_counts["micro_hpo"]
            + self._physical_command_count("composition") * phase_counts["composition"]
            + self._physical_command_count("full_hpo") * phase_counts["full_hpo"]
            + self._physical_command_count(
                "confirmation",
                generated_confirmation_fold=(
                    self.problem.validation_policy.generate_confirmation_folds
                ),
            ) * phase_counts["confirmation"]
            + phase_counts["final_evaluation"]
        )
        return {
            "limits": dimensions,
            "category_limits": {
                path: dict(values)
                for path, values in self.problem.global_compute_budget.category_limits.items()
            },
            # The approved envelope is the only sound pre-research maximum:
            # future typed plans may increase a candidate's resources, but the
            # reservation state machine cannot commit beyond these limits.
            "worst_case": dict(dimensions),
            "base_profile_scenario": base_profile_scenario,
            "micro_hpo_capacity": capacity,
            "composition_capacity": composition_capacity,
            "dynamic_evidence": dynamic_evidence,
            "would_exceed": {
                name: base_profile_scenario[name] > dimensions[name]
                for name in dimensions
            },
            "unresolved_candidate_resource_deltas": True,
            "max_jobs": self.budget.envelope.max_jobs,
            "planned_maximum_jobs": maximum_jobs,
            "jobs_would_exceed": maximum_jobs > self.budget.envelope.max_jobs,
            "max_concurrency": self.problem.global_compute_budget.max_concurrency,
            "assumption": (
                "base_profile_scenario uses the adapter profile only; generated recipe "
                "deltas are unknown until trusted compilation and gates, so approved limits "
                "are reported as the fail-closed worst-case maximum"
            ),
        }

    # --------------------------------------------------------------- public run
    def plan_research_protocol_upgrade(
        self, old_protocol_fingerprint: str, reason: str,
        *, completed_generation_boundary: bool = False,
    ) -> ResearchProtocolUpgradeApproval:
        """Inspect exact approval fields without a provider call or state write."""
        return plan_upgrade(self, old_protocol_fingerprint, reason,
                            completed_generation_boundary=completed_generation_boundary)

    def execute(
        self, *, resume: bool = False,
        research_protocol_upgrade: ResearchProtocolUpgradeApproval | Mapping[str, Any] | None = None,
    ) -> DiscoveryRunSummary:
        """Execute under one run-level lease or idempotently return its result."""
        if research_protocol_upgrade is not None and not resume:
            raise DiscoveryControllerError("research protocol upgrade requires explicit resume")
        if research_protocol_upgrade is not None and self.store.get_problem(self.problem.problem_id) is None:
            raise DiscoveryControllerError("research protocol upgrade requires an existing campaign")
        self._validate_existing_baseline_attestation()
        self._validate_physical_execution_envelopes()
        self.store.put_problem(self.problem, self.adapter.spec)
        if research_protocol_upgrade is not None:
            approval = (
                research_protocol_upgrade
                if isinstance(research_protocol_upgrade, ResearchProtocolUpgradeApproval)
                else parse_approval(research_protocol_upgrade)
            )
            self._protocol_upgrade_record = register_upgrade(self, approval)
        else:
            self._protocol_upgrade_record = load_transition(self.store, self.problem.problem_id)
        if self._protocol_upgrade_record is not None and (
            not resume or canonical_hash(self._run_input_payload())
            != self._protocol_upgrade_record["approval"]["new_run_input_hash"]
        ):
            raise DiscoveryControllerError("approved protocol transition requires unchanged new-protocol resume inputs")
        run_scope = self._protocol_upgrade_record["run_scope_id"] if self._protocol_upgrade_record is not None else "controller"
        run_input = self._run_input_payload()
        from . import execution_revision_store
        revision_record = execution_revision_store.load(self.store, self.problem.problem_id)
        if self.execution_revision is not None:
            if not resume or research_protocol_upgrade is not None:
                raise DiscoveryControllerError("execution revision requires separate explicit campaign resume")
            revision_record = execution_revision_store.register(self, self.execution_revision, original_scope=run_scope)
            if self.execution_revision.policy.repair is not None:
                self.bridge.full_hpo_namespace = self.execution_revision.revision
                self.bridge.full_hpo_execution_namespace = self.execution_revision.policy.repair.canonical_fingerprint
            run_scope = revision_record["run_scope_id"]
            run_input = {"original": self.execution_revision.policy.run_input_hash,
                         "revision": self.execution_revision.revision}
        elif revision_record is not None:
            raise DiscoveryControllerError("resuming this campaign requires its approved execution revision runtime")
        run_lease = self._acquire_stage("discovery_run", run_scope, run_input)
        if run_lease.completed_before_claim:
            if any(self.store.get_artifact(self.problem.problem_id,
                                           "operator_evaluation_config_repair", canonical_hash(policy)) is None
                   for policy in self.evaluation_config_repairs):
                raise DiscoveryControllerError("evaluation repair cannot reopen a finalized workflow")
            if (self.compute_allowance_policy is not None and self.store.get_artifact(
                    self.problem.problem_id, "compute_allowance_policy", "operator") is None):
                raise DiscoveryControllerError("compute allowance cannot reopen a finalized workflow")
            if self.confirmation_retry_policy is not None:
                raise DiscoveryControllerError("confirmation retry cannot reopen a finalized workflow")
            return self._load_authenticated_run_summary(
                run_lease.completed_output_hash
            )
        if self._uses_persisted_budget:
            # A contender may have been constructed while another controller
            # still owned the run.  Refresh only after exclusive ownership so
            # takeover never reconciles a stale in-memory snapshot.
            self.budget = self._restore_budget(self.problem.global_compute_budget)
        if resume:
            recovered = self._recover_committed_run_summary()
            if recovered is not None:
                run_lease.complete(canonical_hash(recovered.to_dict()))
                return recovered
        try:
            from .evaluation_config_repair import bind as bind_evaluation_repairs
            bind_evaluation_repairs(self)
            from .confirmation_retry import bind_policy as bind_confirmation_retry
            bind_confirmation_retry(self)
            job_allowance.bind_policy(self)
            if self.compute_allowance_policy is not None:
                # Bind prior operational authority before the extended snapshot
                # can be published, including simultaneous first activation.
                recipe_execution.bind_policy(self, persist=False)
                compute_allowance.bind_policy(self)
            bind_policy(self)
            recipe_execution.bind_policy(self)
            if self.job_allowance_policy is not None or self.compute_allowance_policy is not None:
                self._persist_budget()
            if self.execution_revision is not None:
                self.execution_revision._authorized = True
            summary = self._execute_under_run_lease(resume=resume)
            run_lease.complete(canonical_hash(summary.to_dict()))
            return summary
        except BaseException as exc:
            run_lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        finally:
            if self.execution_revision is not None:
                self.execution_revision._authorized = False

    def _run_input_payload(self) -> Mapping[str, Any]:
        immutable_config = self.config.to_dict()
        # Reviewed approvals are operator authorizations acquired after ideas
        # exist; they are not part of the scientific/run identity.  Each is
        # persisted separately and bound to the immutable proposal hash.
        immutable_config.pop("approved_proposal_ids", None)
        return {
            "problem": self.problem.canonical_fingerprint,
            "adapter": self.adapter.spec.canonical_fingerprint,
            "config": immutable_config,
            "portfolio_diversity_method": PORTFOLIO_DIVERSITY_METHOD,
            "evidence": list(self._run_input_evidence_hashes),
            "evidence_provider_fingerprint": getattr(
                self.research_engine, "evidence_provider_fingerprint", None
            ),
            "research_provider_fingerprint": getattr(
                self.research_engine, "research_provider_fingerprint", None
            ),
            "research_protocol_fingerprint": getattr(
                self.research_engine, "research_protocol_fingerprint", None
            ),
            "feasibility_gate_configuration": (
                self.gate_runner.configuration_fingerprint
            ),
        }

    @staticmethod
    def _has_remaining_research_potential(
        generation: ResearchGeneration,
        proposals: Sequence[ResearchProposal],
    ) -> bool:
        """Distinguish an empty accepted set from exhausted research evidence.

        A novel rejected or unexamined hypothesis can motivate a bounded next
        generation, without becoming an accepted recipe.  Repeated mechanisms
        need the same explicit evidence-driven difference used by research
        deduplication.  Only earlier waves count as history, so replaying a
        persisted packet makes the same decision as its original execution.
        """
        if generation.has_unresolved_hypotheses:
            return True
        prior = tuple(
            proposal for proposal in proposals
            if proposal.generation_number < generation.generation_number
        )
        # Match research deduplication exactly: an existing content match takes
        # precedence, otherwise compare with the last prior semantic match.
        # Requiring a new citation relative to every older attempt would reject
        # a valid refinement of the most recent attempt; accepting any older
        # match could instead let stale evidence bypass the latest duplicate.
        prior_by_content = {_proposal_content_signature(item): item for item in prior}
        prior_by_semantic_hash = {item.semantic_hash: item for item in prior}
        for proposal in generation.rejected_proposals:
            previous = prior_by_content.get(_proposal_content_signature(proposal)) or (
                prior_by_semantic_hash.get(proposal.semantic_hash)
            )
            if previous is None or _is_evidence_driven_retry(proposal, previous):
                return True
        return False

    @staticmethod
    def _has_unpursued_unexpected_result(
        packet: ResearchEvidencePacket,
        proposals: Sequence[ResearchProposal],
    ) -> bool:
        """Return whether the packet's own generation produced a lead.

        A frontier that stopped moving is a reason to stop only when the last
        generation left nothing worth one more look. A lead (an improvement
        that was not predicted and that exceeds the baseline beyond measured
        noise) has had no chance to be followed up in the generation that
        produced it, so the plateau verdict waits for exactly one more
        generation. Older leads never hold it, whether or not anything pursued
        them, and the generation and budget limits still bound the campaign.
        The decision depends only on the persisted packet, so a replay decides
        exactly as the first execution did.
        """
        del proposals
        return bool(open_leads(packet.expectation_ledger, packet.generation_number))

    def _execute_under_run_lease(self, *, resume: bool) -> DiscoveryRunSummary:
        """Run the workflow after exclusive run ownership has been established."""
        self._reconcile_orphaned_local_allocations(resume=resume)
        self.store.reconcile_expired_claims()
        try:
            self._account_context_building()
        except BudgetExceededError as exc:
            return self._budget_exhausted_summary(
                stage="context_building", exact_failure=str(exc)
            )
        for record in self.evidence:
            self.store.put_evidence(self.problem.problem_id, record)
        self.adapter.verify_source_revision()
        if self.config.verify_baseline:
            try:
                baseline_outcome = self._verify_baseline(resume=resume)
            except BudgetExceededError as exc:
                return self._budget_exhausted_summary(
                    stage="baseline_verification", exact_failure=str(exc)
                )
            self._verified_baseline_metrics = baseline_outcome.metrics
            self._verified_baseline_curve = tuple(
                LearningCurvePoint.from_dict(point) for point in baseline_outcome.learning_curve
            )
            self._measure_baseline_noise()
            for baseline_record in (
                self._verified_baseline_evidence(baseline_outcome),
                self._verified_baseline_resource_scope_evidence(baseline_outcome),
                self._verified_baseline_phase_resource_evidence(baseline_outcome),
                *self._baseline_noise_evidence(),
            ):
                if all(item.record_id != baseline_record.record_id for item in self.evidence):
                    self.evidence = (*self.evidence, baseline_record)
                self.store.put_evidence(self.problem.problem_id, baseline_record)

        proposals: list[ResearchProposal] = list(self.store.list_proposals(self.problem.problem_id))
        bundles: dict[str, RecipeBundle] = {
            recipe.recipe_id: recipe for recipe in self.store.list_recipes(self.problem.problem_id)
        }
        results_by_recipe: dict[str, list[ExperimentResult]] = defaultdict(list)
        for result in self.store.list_experiments(
            self.problem.problem_id, phase="micro_hpo", for_selection=True
        ):
            results_by_recipe[result.recipe_id].append(result)

        prior_packet: ResearchEvidencePacket | None = None
        best_history: list[float] = self._load_best_history()
        termination: TerminationReason | None = None
        generations_completed = 0
        for generation_number in range(self.config.max_generations):
            # Status and rejection reason live in mutable ledger columns while
            # the proposal body is immutable.  Reload on every wave so a
            # restart, gate failure, or micro-HPO outcome is visible to both
            # the synthesizer and the independent critic instead of retaining
            # the originally proposed/accepted in-memory view.
            proposals = list(
                self.store.list_proposals(self.problem.problem_id)
            )
            persisted_packet = self._load_packet(generation_number)
            if persisted_packet is not None:
                raw_generation = self.store.get_artifact(
                    self.problem.problem_id,
                    "research_generation",
                    str(generation_number),
                )
                if raw_generation is None:
                    raise DiscoveryControllerError(
                        f"research evidence packet {generation_number} has no "
                        "immutable research-generation lineage"
                    )
                persisted_generation = ResearchGeneration.from_dict(raw_generation)
                if persisted_generation.generation_number != generation_number:
                    raise DiscoveryControllerError(
                        f"research generation {generation_number} has the wrong "
                        "immutable generation number"
                    )
                decision = self._select_generation_portfolio(
                    generation_number, bundles, results_by_recipe
                )
                best_history = self._finalize_generation(
                    generation_number,
                    persisted_packet,
                    decision,
                    bundles,
                    results_by_recipe,
                )
                prior_packet = persisted_packet
                generations_completed = generation_number + 1
                # A later durable packet proves this generation did not stop
                # the original run.  In particular, generation finalization
                # rebuilds the complete immutable best-history mirror; after
                # an interruption that history may already include later
                # generations.  Applying plateau (or empty-wave) termination
                # here would therefore stop replay early and under-report the
                # number of completed generations.
                if (
                    generation_number + 1 < self.config.max_generations
                    and self._load_packet(generation_number + 1) is not None
                ):
                    continue
                generation_proposals = persisted_generation.proposals
                viable_in_generation = len(
                    self._faithfully_screened_recipe_ids(
                        bundles,
                        results_by_recipe,
                        generation_number=generation_number,
                    )
                )
                if viable_in_generation == 0:
                    if not generation_proposals and not self._has_remaining_research_potential(
                        persisted_generation, proposals
                    ) and not self._pending_hypothesis_ids():
                        termination = TerminationReason.NO_DISTINCT_HYPOTHESIS
                        break
                    # Rejection feedback or failed implementation can support
                    # a distinct bounded follow-up.  Preserve that negative
                    # evidence without accepting or directly retrying it;
                    # absence of measurements is not proof of exhaustion.
                if self._plateaued(best_history) and not self._has_unpursued_unexpected_result(
                    persisted_packet, proposals
                ):
                    termination = TerminationReason.PLATEAU
                    break
                continue
            if generation_number > 0 and self.store.get_promotion_payload(
                self.problem.problem_id, "final-discovery-portfolio"
            ) is not None:
                self._unfinished_empty_portfolio_origin(generation_number)
            try:
                generation = self._run_research_generation(
                    generation_number,
                    prior_packet,
                    proposals,
                    resume=resume,
                    bundles=bundles,
                    results_by_recipe=results_by_recipe,
                )
            except BudgetExceededError as exc:
                return self._budget_exhausted_summary(
                    stage=f"llm_research/generation-{generation_number}",
                    exact_failure=str(exc),
                    generations_completed=generations_completed,
                    bundles=bundles,
                )
            proposals.extend((*generation.proposals, *generation.rejected_proposals))
            self._persist_generation_proposals(generation)
            self._record_review_approvals(generation.proposals)
            review_required = tuple(
                proposal.proposal_id
                for proposal in generation.proposals
                if not self._approved(proposal)
            )
            if review_required:
                raise ReviewedProposalError(
                    "review required before recipe compilation; add accepted IDs to "
                    f"approved_proposal_ids: {', '.join(review_required)}"
                )
            plans = {plan.proposal_id: plan for plan in generation.plans}
            permitted_parent_ids = self._strong_promoted_parent_ids(
                generation_number, bundles, results_by_recipe
            )
            authoritative_composition_candidates = (
                self._composition_candidates_for_generation(
                    generation_number, bundles, results_by_recipe
                )
            )
            composition_count = sum(
                bundle.implementation_kind == ImplementationKind.COMPOSITION_OF_RECIPES
                for bundle in bundles.values()
            )
            scheduled_proposals = []
            for proposal in generation.proposals:
                if (
                    proposal.implementation_kind == ImplementationKind.COMPOSITION_OF_RECIPES
                    and composition_count >= self.config.max_compositions
                ):
                    self.store.update_proposal_status(
                        self.problem.problem_id, proposal.proposal_id,
                        ProposalStatus.REJECTED,
                        rejection_reason="configured bounded-composition limit reached",
                    )
                    continue
                scheduled_proposals.append(proposal)
                if proposal.implementation_kind == ImplementationKind.COMPOSITION_OF_RECIPES:
                    composition_count += 1

            def prepare_and_screen(
                proposal, plans=plans, generation_number=generation_number,
                permitted_parent_ids=permitted_parent_ids,
                authoritative_composition_candidates=authoritative_composition_candidates,
            ):
                worker_resume = resume or self.recipe_execution_policy is not None
                plan = plans[proposal.proposal_id]
                try:
                    self._validate_parent_plan(
                        proposal,
                        plan,
                        bundles,
                        generation_number=generation_number,
                        permitted_parent_ids=permitted_parent_ids,
                    )
                    if proposal.implementation_kind == ImplementationKind.COMPOSITION_OF_RECIPES:
                        self._validate_composition_plan(
                            plan,
                            bundles,
                            authoritative_candidates=(
                                authoritative_composition_candidates
                            ),
                        )
                    bundle, report = self._compile_and_gate(
                        proposal,
                        plan,
                        resume=worker_resume,
                        parent_bundles={
                            recipe_id: bundles[recipe_id]
                            for recipe_id in plan.parent_recipe_ids
                        },
                    )
                except BudgetExceededError:
                    raise
                except (RetryableTrialError, ExecutionControlPlaneError):
                    # Backend uncertainty or a control-plane integrity failure
                    # is not evidence against this scientific proposal and may
                    # not authorize the next scheduler submission.
                    raise
                except StoreError as exc:
                    # An immutable-record conflict or corrupt durable state
                    # is not evidence against a recipe. Do not advance to a
                    # different candidate while its reservations remain live.
                    raise ExecutionControlPlaneError(
                        f"recipe preparation could not authenticate durable state: {exc}"
                    ) from exc
                except Exception as exc:
                    self.store.update_proposal_status(
                        self.problem.problem_id, proposal.proposal_id,
                        ProposalStatus.GATE_FAILED,
                        rejection_reason=f"{type(exc).__name__}: {exc}",
                    )
                    return None
                if not report.eligible:
                    self.store.update_proposal_status(
                        self.problem.problem_id, proposal.proposal_id,
                        ProposalStatus.GATE_FAILED,
                        rejection_reason="; ".join(report.exact_failure_reasons),
                    )
                    return bundle, ()
                if self.trial_evaluator is None:
                    raise DiscoveryControllerError(
                        "execute requires a trusted trial evaluator for recipe-specific micro-HPO"
                    )
                try:
                    hpo = self._micro_hpo(bundle, resume=worker_resume)
                except BudgetExceededError:
                    raise
                except (RetryableTrialError, ExecutionControlPlaneError):
                    # Preemption/timeouts retain an exact pending-trial
                    # journal.  Keep the compiled proposal viable and let an
                    # explicit resume re-enter that physical execution.
                    raise
                except Exception as exc:
                    self.store.update_proposal_status(
                        self.problem.problem_id, proposal.proposal_id,
                        ProposalStatus.EXPERIMENT_FAILED,
                        rejection_reason=f"micro-HPO failed: {type(exc).__name__}: {exc}",
                    )
                    return bundle, ()
                experiment_results = self._record_hpo_results(hpo, bundle, phase="micro_hpo")
                micro_hpo_failure = self._micro_hpo_viability_failure(
                    hpo, (*results_by_recipe.get(bundle.recipe_id, ()), *experiment_results)
                )
                if micro_hpo_failure is not None:
                    self.store.update_proposal_status(
                        self.problem.problem_id,
                        proposal.proposal_id,
                        ProposalStatus.EXPERIMENT_FAILED,
                        rejection_reason=micro_hpo_failure,
                    )
                    return bundle, experiment_results
                self.store.update_proposal_status(
                    self.problem.problem_id, proposal.proposal_id, ProposalStatus.SCREENED
                )
                return bundle, experiment_results

            try:
                for proposal, outcome, error in recipe_execution.ordered_wave(
                    scheduled_proposals, prepare_and_screen, workers=self._recipe_workers(),
                ):
                    if error is not None:
                        raise error
                    if outcome is not None:
                        bundle, experiment_results = outcome
                        bundles[bundle.recipe_id] = bundle
                        results_by_recipe[bundle.recipe_id].extend(experiment_results)
            except BudgetExceededError as exc:
                return self._budget_exhausted_summary(
                    stage=f"recipe_screening/generation-{generation_number}",
                    exact_failure=str(exc), generations_completed=generations_completed,
                    bundles=bundles,
                )
            try:
                self._replicate_lead_candidates(generation_number, bundles, results_by_recipe)
            except BudgetExceededError as exc:
                return self._budget_exhausted_summary(
                    stage=f"lead_replication/generation-{generation_number}",
                    exact_failure=str(exc), generations_completed=generations_completed,
                    bundles=bundles,
                )
            packet, decision = self._make_evidence_packet(
                generation_number, generation, bundles, results_by_recipe
            )
            try:
                best_history = self._finalize_generation(
                    generation_number,
                    packet,
                    decision,
                    bundles,
                    results_by_recipe,
                )
            except BudgetExceededError as exc:
                return self._budget_exhausted_summary(
                    stage=f"budget_reallocation/generation-{generation_number}",
                    exact_failure=str(exc),
                    generations_completed=generations_completed,
                    bundles=bundles,
                )
            prior_packet = packet
            generations_completed = generation_number + 1
            viable_in_generation = len(
                self._faithfully_screened_recipe_ids(
                    bundles,
                    results_by_recipe,
                    generation_number=generation_number,
                )
            )
            if viable_in_generation == 0:
                if not generation.proposals and not self._has_remaining_research_potential(
                    generation, proposals
                ) and not self._pending_hypothesis_ids():
                    termination = TerminationReason.NO_DISTINCT_HYPOTHESIS
                    break
                # The next generation receives exact rejection/implementation
                # failures through the already persisted evidence packet.
                # Normal generation, budget, and distinctness limits still
                # bound repair attempts; no failed recipe is retried here.
            if self._plateaued(best_history) and not self._has_unpursued_unexpected_result(
                packet, proposals
            ):
                termination = TerminationReason.PLATEAU
                break

        if termination is None:
            termination = TerminationReason.MAX_GENERATIONS

        decision = self._select_portfolio(bundles, results_by_recipe)
        self._record_final_discovery_portfolio(
            max(0, generations_completed - 1), decision,
        )
        promoted = decision.selected_recipe_ids
        if not promoted and decision.rejected:
            termination = TerminationReason.ALL_CONSTRAINT_VIOLATIONS
        for recipe_id in promoted:
            proposal = self.store.get_recipe_proposal(
                self.problem.problem_id, recipe_id
            )
            if proposal is not None and proposal.status == ProposalStatus.SCREENED:
                self.store.update_proposal_status(
                    self.problem.problem_id,
                    proposal.proposal_id,
                    ProposalStatus.PROMOTED,
                )
        self._retire_planned_family_allocations(
            reason="discovery portfolio frozen; recipe-local full-HPO allocations take over"
        )
        self.budget.release_exploration_reserve()
        self._persist_budget()
        full_results: dict[str, HPORunResult] = {}

        def optimize_recipe(recipe_id):
            bundle = bundles[recipe_id]
            try:
                result = self._full_hpo(bundle, resume=resume or self.recipe_execution_policy is not None)
                proposal = self.store.get_recipe_proposal(
                    self.problem.problem_id, recipe_id
                )
                if (
                    proposal is not None
                    and proposal.status == ProposalStatus.EXPERIMENT_FAILED
                ):
                    self.store.update_proposal_status(
                        self.problem.problem_id,
                        proposal.proposal_id,
                        ProposalStatus.PROMOTED,
                    )
            except BudgetExceededError:
                raise
            except (RetryableTrialError, ExecutionControlPlaneError):
                # A scheduler timeout, preemption, or uncertain launch retains
                # the pending engine journal and must be explicitly resumed.
                raise
            except Exception as exc:
                exact_failure = sanitize_persisted_diagnostic(
                    f"{type(exc).__name__}: {exc}"
                )
                failure_payload = {
                    "recipe_id": recipe_id,
                    "recipe_content_hash": bundle.content_hash,
                    "stage": "full_hpo",
                    "exact_failure": exact_failure,
                }
                if self._full_hpo_repair_target(bundle) is not None:
                    failure_payload["execution_revision"] = self.execution_revision.revision
                self.store.put_artifact(
                    self.problem.problem_id,
                    "full_hpo_failure",
                    f"{recipe_id}-{canonical_hash(failure_payload)[:16]}",
                    failure_payload,
                )
                proposal = self.store.get_recipe_proposal(
                    self.problem.problem_id, recipe_id
                )
                if proposal is not None:
                    self.store.update_proposal_status(
                        self.problem.problem_id,
                        proposal.proposal_id,
                        ProposalStatus.EXPERIMENT_FAILED,
                        rejection_reason=f"full HPO failed: {exact_failure}",
                    )
                return None
            return result

        try:
            for recipe_id, result, error in recipe_execution.ordered_wave(
                promoted, optimize_recipe, workers=self._recipe_workers(),
            ):
                if error is not None:
                    raise error
                if result is not None:
                    full_results[recipe_id] = result
        except BudgetExceededError as exc:
            return self._budget_exhausted_summary(
                stage="full_hpo", exact_failure=str(exc),
                generations_completed=generations_completed, bundles=bundles,
                promoted=promoted, full_results=full_results,
            )
        try:
            confirmed = (
                self._rank_confirmed(self._confirmation(full_results, bundles))
                if self.config.confirmation_enabled and full_results else ()
            )
        except BudgetExceededError as exc:
            return self._budget_exhausted_summary(
                stage="confirmation",
                exact_failure=str(exc),
                generations_completed=generations_completed,
                bundles=bundles,
                promoted=promoted,
                full_results=full_results,
            )
        selected_for_final = (
            confirmed
            if self.config.confirmation_enabled
            else self._rank_full_hpo(full_results)
        )
        manifest = {
            "problem_fingerprint": self.problem.canonical_fingerprint,
            "recipe_ids": selected_for_final,
            "full_hpo_state": {
                key: value.state_fingerprint for key, value in sorted(full_results.items())
            },
            "selected_checkpoints": {
                recipe_id: self._selected_checkpoint_identity(full_results[recipe_id])
                for recipe_id in selected_for_final
            },
            "confirmation_experiment_ids": tuple(
                item.experiment_id
                for recipe_id in selected_for_final
                for item in self.store.list_experiments(
                    self.problem.problem_id,
                    recipe_id=recipe_id,
                    phase="confirmation",
                    for_selection=True,
                )
            ),
        }
        manifest_hash = canonical_hash(manifest) if selected_for_final else None
        if manifest_hash is not None:
            self.store.put_artifact(
                self.problem.problem_id, "selection_manifest", "frozen", manifest
            )
            self.store.seal_selection(self.problem.problem_id, manifest_hash=manifest_hash)
        try:
            final_ids = (
                self._final_evaluation(selected_for_final, full_results, bundles)
                if self.config.final_evaluation_enabled and manifest_hash is not None else ()
            )
        except BudgetExceededError as exc:
            return self._budget_exhausted_summary(
                stage="final_evaluation",
                exact_failure=str(exc),
                generations_completed=generations_completed,
                bundles=bundles,
                promoted=promoted,
                full_results=full_results,
                confirmed=confirmed,
                selection_manifest_hash=manifest_hash,
            )
        if self._target_confirmed(confirmed):
            termination = TerminationReason.TARGET_CONFIRMED
        summary = DiscoveryRunSummary(
            problem_id=self.problem.problem_id,
            termination_reason=termination,
            generations_completed=generations_completed,
            proposal_ids=tuple(item.proposal_id for item in self.store.list_proposals(self.problem.problem_id)),
            viable_recipe_ids=self._faithfully_screened_recipe_ids(
                bundles, results_by_recipe
            ),
            promoted_recipe_ids=promoted,
            full_hpo_recipe_ids=tuple(full_results),
            confirmed_recipe_ids=confirmed,
            final_evaluation_ids=final_ids,
            budget_usage=self.budget.usage(),
            state_path=str(self.store.path),
            selection_manifest_hash=manifest_hash,
            budget_breaches=self._budget_breaches(),
            pending_hypothesis_ids=self._pending_hypothesis_ids(),
            scientific_qualification=self.problem.scientific_qualification,
            confirmation_decisions=self._confirmation_decisions(),
        )
        self.store.put_operational_artifact(
            self.problem.problem_id, "termination", self._termination_identity(), summary.to_dict()
        )
        self._write_json(self._run_summary_path(), summary.to_dict())
        self._persist_budget()
        return summary

    def _unfinished_empty_portfolio_origin(self, generation_number: int) -> int:
        """Authenticate re-entry after an old, premature empty-portfolio stop.

        Earlier controllers could freeze an empty promotion, release planned
        budget, and then fail while confirming a nonexistent finalist.  That
        record is historical evidence, never something to overwrite.  Only an
        unsealed, unfinished run with a finalized accepted-but-failed wave may
        continue beyond it.  All charged/released budget remains unchanged.
        """
        existing = self.store.get_promotion_payload(
            self.problem.problem_id, "final-discovery-portfolio"
        )
        empty = self._promotion_payload(self._select_portfolio({}, {}))
        status = self.store.status(self.problem.problem_id)
        finished_selection = (
            status["selection_sealed"]
            or self.store.get_artifact(
                self.problem.problem_id, "selection_manifest", "frozen"
            ) is not None
            or self.store.get_artifact(
                self.problem.problem_id, "termination", "final"
            ) is not None
            or (self.state_root / "run_summary.json").exists()
            or (self.state_root / "run_summary.json").is_symlink()
        )
        if existing is None or canonical_hash(existing) != canonical_hash(empty) or finished_selection:
            raise DiscoveryControllerError(
                "research cannot reopen a nonempty, sealed, or completed final portfolio"
            )
        for prior_number in reversed(range(generation_number)):
            packet = self._load_packet(prior_number)
            raw = self.store.get_artifact(
                self.problem.problem_id, "research_generation", str(prior_number)
            )
            manifest = self.store.get_artifact(
                self.problem.problem_id, "generation_finalization", str(prior_number)
            )
            if packet is None or raw is None or manifest is None:
                continue
            generation = ResearchGeneration.from_dict(raw)
            if (
                generation.generation_number != prior_number
                or not generation.proposals
                or any(
                    packet.proposal_statuses.get(proposal.proposal_id)
                    not in {ProposalStatus.GATE_FAILED, ProposalStatus.EXPERIMENT_FAILED}
                    for proposal in generation.proposals
                )
                or manifest.get("promotion_hash") != canonical_hash(existing)
            ):
                continue
            self._verify_generation_finalization(
                prior_number, packet.to_dict(), existing, manifest
            )
            return prior_number
        raise DiscoveryControllerError(
            "unfinished empty final portfolio lacks authenticated failed-generation lineage"
        )

    def _record_final_discovery_portfolio(
        self, generation_number: int, decision: PromotionDecision,
    ) -> None:
        """Append a final decision without rewriting premature legacy evidence."""
        promotion_id = "final-discovery-portfolio"
        payload = self._promotion_payload(decision)
        existing = self.store.get_promotion_payload(self.problem.problem_id, promotion_id)
        if existing is not None and canonical_hash(existing) != canonical_hash(payload):
            promotion_id = f"final-discovery-portfolio-generation-{generation_number}"
            receipt = self.store.get_artifact(
                self.problem.problem_id, "final_portfolio_supersession", promotion_id
            )
            if receipt is not None:
                # A later restart may already have sealed selection.  Verify
                # the committed append-only transition; never reopen it.
                replacement = self.store.get_promotion_payload(
                    self.problem.problem_id, promotion_id
                )
                prior_number = receipt.get("prior_generation_number")
                valid_prior_number = (
                    not isinstance(prior_number, bool)
                    and isinstance(prior_number, int)
                    and 0 <= prior_number < generation_number
                )
                if (
                    not valid_prior_number
                    or replacement is None
                    or canonical_hash(replacement) != canonical_hash(payload)
                    or dict(receipt) != self._portfolio_supersession_receipt(
                        existing, payload, prior_number, generation_number, promotion_id
                    )
                ):
                    raise DiscoveryControllerError(
                        "final portfolio supersession changed on authenticated replay"
                    )
                return
            prior_number = self._unfinished_empty_portfolio_origin(generation_number)
            self.store.record_promotion(
                self.problem.problem_id, promotion_id, generation_number, payload
            )
            self.store.put_artifact(
                self.problem.problem_id, "final_portfolio_supersession", promotion_id,
                self._portfolio_supersession_receipt(
                    existing, payload, prior_number, generation_number, promotion_id
                ),
            )
            return
        self.store.record_promotion(
            self.problem.problem_id, promotion_id, generation_number, payload
        )

    @staticmethod
    def _portfolio_supersession_receipt(
        existing: Mapping[str, Any], payload: Mapping[str, Any], prior_number: int,
        generation_number: int, promotion_id: str,
    ) -> Mapping[str, Any]:
        """Bind a legacy empty decision to its append-only replacement."""
        return {
            "prior_promotion_id": "final-discovery-portfolio",
            "prior_promotion_hash": canonical_hash(existing),
            "prior_generation_number": prior_number,
            "promotion_id": promotion_id,
            "promotion_hash": canonical_hash(payload),
            "generation_number": generation_number,
            "reason": "unfinished empty portfolio followed by bounded evidence-driven repair",
        }

    # --------------------------------------------------------------- core stages
    def _verify_baseline(self, *, resume: bool) -> TrialOutcome:
        self._validate_existing_baseline_attestation()
        path = self.state_root / "baseline.json"
        bundle = self._baseline_bundle()
        with self._baseline_resolved_config_lock:
            self._baseline_resolved_config_json = canonical_json(bundle.resolved_base_config)
        gate_report = self._gate_bundle(
            None, self._baseline_plan(), bundle, trusted_gate_evidence=(),
        )
        if not gate_report.eligible:
            raise DiscoveryControllerError(
                "baseline feasibility failed before metric verification or research: "
                + "; ".join(gate_report.exact_failure_reasons)
            )
        self._validate_baseline_gate_report(gate_report)
        receipt = self.store.get_artifact(self.problem.problem_id, "baseline_feasibility", "base")
        if receipt is None:
            self.store.put_artifact(
                self.problem.problem_id, "baseline_feasibility", "base",
                {
                    **self._baseline_gate_identity(),
                    "bundle_hash": bundle.content_hash,
                    "report": gate_report.to_dict(),
                },
            )
        elif receipt["bundle_hash"] != bundle.content_hash:
            raise DiscoveryControllerError("baseline feasibility source projection changed")
        input_identity = {
            "bundle_hash": bundle.content_hash,
            "problem": self.problem.canonical_fingerprint,
        }
        input_identity_hash = canonical_hash(input_identity)
        lease = self._acquire_stage(
            "baseline_verification", "base", input_identity,
        )
        try:
            cached = self._load_committed_baseline(path, lease)
        except Exception as exc:
            lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        if cached is not None:
            return cached
        try:
            recovered = self._recover_quarantined_baseline(
                bundle,
                path,
                lease,
                input_identity_hash=input_identity_hash,
            )
        except Exception as exc:
            lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        if recovered is not None:
            return recovered
        if lease.completed_before_claim:
            raise DiscoveryControllerError(
                "baseline stage is complete but its result is missing"
            )
        if self.baseline_evaluator is None:
            lease.fail("baseline verification requires a trusted evaluator")
            raise DiscoveryControllerError("baseline verification requires a trusted evaluator")
        allocation_id = self._next_allocation_id("baseline-verification")
        estimate = self._estimate(
            "micro_hpo",
            profile=bundle.resource_profile,
            execution_evaluator=self.baseline_evaluator,
        )
        estimate = self._evaluation_budget_estimate(allocation_id, estimate)
        try:
            checkpoint = (
                self.problem.known_baseline.checkpoint
                if self.problem.known_baseline is not None else None
            )
            self._begin_allocation(
                allocation_id,
                "micro_hpo/baseline",
                estimate,
                job_count=self._physical_command_count(
                    "baseline_verification", checkpoint_only=bool(checkpoint)
                ) if self._standalone_evaluation_debit(allocation_id) is None else 1,
            )
            direct = getattr(self.baseline_evaluator, "evaluate_checkpoint", None)
            phased = getattr(self.baseline_evaluator, "evaluate_for_phase", None)
            retry_context = self._baseline_nonallocation_context(bundle, allocation_id)
            if checkpoint:
                if not callable(direct):
                    raise DiscoveryControllerError(
                        "known baseline checkpoint requires an evaluator with "
                        "evaluate_checkpoint support"
                    )
                outcome = direct(
                    bundle,
                    bundle.resolved_base_config,
                    checkpoint,
                    phase="baseline_verification",
                    logical_attempt_id=allocation_id,
                )
            elif retry_context is not None:
                recommended = getattr(self.baseline_evaluator, "evaluate_recommendation", None)
                if not callable(recommended):
                    raise DiscoveryControllerError("baseline nonallocation retry requires an isolated execution context")
                outcome = recommended(bundle, bundle.resolved_base_config, retry_context)
            elif callable(phased):
                outcome = phased(
                    bundle,
                    bundle.resolved_base_config,
                    0,
                    True,
                    phase="baseline_verification",
                    logical_attempt_id=allocation_id,
                )
            else:
                outcome = self.baseline_evaluator(
                    bundle, bundle.resolved_base_config, 0, True
                )
            outcome = attest_trial_outcome_checkpoints(outcome)
        except (RetryableTrialError, ExecutionControlPlaneError) as exc:
            try:
                if not self.scheduler_managed_execution:
                    self._fail_allocation_if_started(allocation_id, estimate)
            finally:
                lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        except Exception as exc:
            try:
                self._fail_allocation_if_started(allocation_id, estimate)
            finally:
                lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        actual = self._actual_from_profile(
            outcome.resource_usage,
            estimate,
            resource_provenance=outcome.resource_provenance,
        )
        actual = self._evaluation_budget_actual(allocation_id, actual, outcome.resource_provenance)
        try:
            self.store.record_quarantined_observation(
                self.problem.problem_id,
                allocation_id,
                phase="baseline_verification",
                payload={
                    "problem_fingerprint": self.problem.canonical_fingerprint,
                    "recipe_id": bundle.recipe_id,
                    "recipe_content_hash": bundle.content_hash,
                    "allocation_id": allocation_id,
                    "input_identity_hash": input_identity_hash,
                    "outcome": self._trial_outcome_dict(outcome),
                    "accounted_resources": dict(actual),
                },
            )
            self._settle_quarantined_allocation(
                allocation_id, actual,
                BudgetState.COMPLETED if outcome.status == "success" else BudgetState.FAILED,
                expected_category_path="micro_hpo/baseline",
            )
        except Exception as exc:
            lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        return self._finalize_baseline_outcome(outcome, path=path, lease=lease)

    def _baseline_gate_identity(self) -> Mapping[str, Any]:
        return {
            "protocol_version": 1,
            "problem_fingerprint": self.problem.canonical_fingerprint,
            "adapter_fingerprint": self.adapter.spec.canonical_fingerprint,
            "plan_hash": canonical_hash(self._baseline_plan()),
            "feasibility_gate_configuration": self.gate_runner.configuration_fingerprint,
        }

    @staticmethod
    def _validate_baseline_gate_report(report: FeasibilityReport) -> None:
        required = {"checkpoint_save", "checkpoint_reload", "full_state_resume", "evaluator_parity"}
        passed = {
            result.name for result in report.results
            if result.required and result.status == GateStatus.PASSED
        }
        if not report.eligible or required - passed or report.recipe_id != "baseline":
            raise DiscoveryControllerError("baseline feasibility lacks required resume/parity passes")

    def _validate_existing_baseline_attestation(self) -> None:
        """Reject legacy or altered baseline acceptance before any state mutation."""
        if not self.config.verify_baseline:
            return
        baseline = self.store.get_artifact(self.problem.problem_id, "baseline_verification", "base")
        receipt = self.store.get_artifact(self.problem.problem_id, "baseline_feasibility", "base")
        if baseline is None and receipt is None:
            return
        if receipt is None:
            raise DiscoveryControllerError(
                "existing baseline has no authenticated baseline feasibility attestation; "
                "use a fresh workspace to prove baseline resume and evaluator parity"
            )
        expected = self._baseline_gate_identity()
        if set(receipt) != {*expected, "bundle_hash", "report"} or any(
            receipt.get(key) != value for key, value in expected.items()
        ):
            raise DiscoveryControllerError("baseline feasibility attestation identity changed")
        report = self._feasibility_report(receipt["report"])
        self._validate_baseline_gate_report(report)
        if report.bundle_hash != receipt["bundle_hash"]:
            raise DiscoveryControllerError("baseline feasibility bundle binding changed")
        # The report mirror is authenticated by its completed gate-stage hash
        # on active resume. The SQLite artifact above is the immutable commit
        # point used for read-only terminal/sealed resume validation.

    def _recover_quarantined_baseline(
        self,
        bundle: RecipeBundle,
        path: Path,
        lease: _StageLease,
        *,
        input_identity_hash: str,
    ) -> TrialOutcome | None:
        """Adopt one completed baseline observation without another job."""
        matching: list[Mapping[str, Any]] = []
        retryable = self._scheduler_retryable_logical_attempts()
        for record in self.store.list_quarantined_observations(
            self.problem.problem_id, phase="baseline_verification"
        ):
            payload = record["payload"]
            if payload.get("input_identity_hash") == input_identity_hash:
                allocation_id = payload.get("allocation_id")
                retry = retryable.get(allocation_id)
                if retry is not None and retry.get("only_queued_deadline_failures") is True:
                    self._retain_queued_baseline_failure(payload, bundle, retry)
                    continue
                matching.append(payload)
        if not matching:
            return None
        if len(matching) != 1:
            raise DiscoveryControllerError(
                "multiple quarantined baseline observations match one immutable input"
            )
        observation = matching[0]
        if (
            observation.get("problem_fingerprint")
            != self.problem.canonical_fingerprint
            or observation.get("recipe_id") != bundle.recipe_id
            or observation.get("recipe_content_hash") != bundle.content_hash
        ):
            raise DiscoveryControllerError(
                "quarantined baseline observation has a changed problem or recipe identity"
            )
        raw_outcome = observation.get("outcome")
        allocation_id = observation.get("allocation_id")
        actual = observation.get("accounted_resources")
        if (
            not isinstance(raw_outcome, Mapping)
            or not isinstance(allocation_id, str)
            or not isinstance(actual, Mapping)
        ):
            raise DiscoveryControllerError(
                "quarantined baseline observation lacks outcome or accounting identity"
            )
        outcome = attest_trial_outcome_checkpoints(
            self._trial_outcome(raw_outcome)
        )
        self._settle_quarantined_allocation(
            allocation_id,
            actual,
            BudgetState.COMPLETED if outcome.status == "success" else BudgetState.FAILED,
            expected_category_path="micro_hpo/baseline",
        )
        return self._finalize_baseline_outcome(outcome, path=path, lease=lease)

    def _retain_queued_baseline_failure(self, payload, bundle, retry) -> None:
        """Retain an old misclassified nonallocation without replaying it forever."""
        outcome = payload.get("outcome")
        actual = payload.get("accounted_resources")
        if (
            payload.get("problem_fingerprint") != self.problem.canonical_fingerprint
            or payload.get("recipe_id") != bundle.recipe_id
            or payload.get("recipe_content_hash") != bundle.content_hash
        ):
            raise DiscoveryControllerError("queued baseline retry contains scientific work or changed identity")
        if (
            not isinstance(outcome, Mapping)
        ):
            raise DiscoveryControllerError("queued baseline retry contains scientific work or changed identity")
        if (
            outcome.get("status") != "failure"
            or outcome.get("metrics")
            or outcome.get("slice_metrics")
            or outcome.get("learning_curve")
            or outcome.get("checkpoint_best") is not None
        ):
            raise DiscoveryControllerError("queued baseline retry contains scientific work or changed identity")
        if (
            outcome.get("checkpoint_latest") is not None
            or not isinstance(actual, Mapping)
            or any(type(value) not in (int, float) or value != 0 for value in actual.values())
        ):
            raise DiscoveryControllerError("queued baseline retry contains scientific work or changed identity")
        evidence = outcome.get("execution_evidence", {})
        if (not isinstance(evidence, Mapping)
                or retry["request_identities"] != (evidence.get("trusted_runner.training.request_identity"),)
                or retry["scheduler_resource_receipt_sha256"] != (
                    evidence.get("trusted_runner.training.resource_receipt_hash"),)):
            raise DiscoveryControllerError("queued baseline retry does not match its terminal job receipt")
        self._settle_quarantined_allocation(
            payload["allocation_id"], actual, BudgetState.FAILED,
            expected_category_path="micro_hpo/baseline",
        )
        self.store.put_artifact(
            self.problem.problem_id, "baseline_nonallocation_retry", payload["allocation_id"],
            {"reason": "authenticated_never_allocated_deadline", "observation_hash": canonical_hash(payload),
             "request_identities": retry["request_identities"],
             "scheduler_resource_receipt_sha256": retry["scheduler_resource_receipt_sha256"],
             "scientific_result": False, "original_failure_retained": True},
        )
        # The evaluator's immutable failed result also survives. A new stable
        # execution namespace avoids replaying or overwriting that cache.
        if self.store.get_artifact(self.problem.problem_id, "baseline_nonallocation_namespace", "base") is None:
            self.store.put_artifact(
                self.problem.problem_id, "baseline_nonallocation_namespace", "base",
                {"recipe_content_hash": bundle.content_hash,
                 "retired_observation_id": payload["allocation_id"],
                 "observation_hash": canonical_hash(payload)},
            )

    def _baseline_nonallocation_context(self, bundle, allocation_id):
        namespace = self.store.get_artifact(
            self.problem.problem_id, "baseline_nonallocation_namespace", "base",
        )
        if namespace is None:
            return None
        proof = self.store.get_artifact(
            self.problem.problem_id, "baseline_nonallocation_retry", namespace.get("retired_observation_id", ""),
        )
        if (
            set(namespace) != {"recipe_content_hash", "retired_observation_id", "observation_hash"}
            or namespace["recipe_content_hash"] != bundle.content_hash
            or not self._is_sha256(namespace["observation_hash"])
        ):
            raise DiscoveryControllerError("baseline retry namespace lacks its retained nonallocation proof")
        if (
            proof is None
            or proof.get("observation_hash") != namespace["observation_hash"]
            or proof.get("reason") != "authenticated_never_allocated_deadline"
        ):
            raise DiscoveryControllerError("baseline retry namespace lacks its retained nonallocation proof")
        return TrialExecutionContext(
            rec_id=0, execution_id="baseline_verification-recovery-" + namespace["observation_hash"][:24],
            phase="baseline_verification", faithful=True, checkpoint_window=0,
            logical_attempt_id=allocation_id,
        )

    def _finalize_baseline_outcome(
        self,
        outcome: TrialOutcome,
        *,
        path: Path,
        lease: _StageLease,
    ) -> TrialOutcome:
        """Validate and atomically publish an already-accounted baseline."""
        if outcome.status != "success":
            lease.fail(f"baseline evaluator failed: {outcome.failure_reason}")
            raise DiscoveryControllerError(f"baseline reproduction failed: {outcome.failure_reason}")
        primary = self.problem.primary_metric.name
        if primary not in outcome.metrics:
            lease.fail("baseline evaluator omitted the primary metric")
            raise DiscoveryControllerError("baseline evaluator omitted the primary metric")
        try:
            ExistingAutoMLBridge.validate_exploration_outcome(outcome, self.problem)
        except (ValueError, HPOBridgeError) as exc:
            lease.fail(str(exc))
            raise DiscoveryControllerError(str(exc)) from exc
        comparison: dict[str, Any] = {}
        tolerance_failures: list[str] = []
        if self.problem.known_baseline is not None:
            declared = self.problem.known_baseline
            missing = sorted(set(declared.metrics) - set(outcome.metrics))
            if missing:
                lease.fail(f"baseline evaluator omitted declared metrics: {missing}")
                raise DiscoveryControllerError(
                    f"baseline evaluator omitted declared baseline metrics: {missing}"
                )
            for name, expected in declared.metrics.items():
                observed = float(outcome.metrics[name])
                tolerance = declared.metric_tolerances.get(name)
                within = None if tolerance is None else abs(observed - expected) <= tolerance
                comparison[name] = {
                    "declared": expected,
                    "observed": observed,
                    "signed_delta": observed - expected,
                    "absolute_delta": abs(observed - expected),
                    "tolerance": tolerance,
                    "within_tolerance": within,
                }
                if within is False:
                    tolerance_failures.append(name)
        payload = {
            "outcome": self._trial_outcome_dict(outcome),
            "known_baseline": (
                self.problem.known_baseline.to_dict() if self.problem.known_baseline else None
            ),
            "comparison_protocol": self.problem.comparison_protocol,
            "metric_comparison": comparison,
            "comparison_adjudicated": bool(
                self.problem.known_baseline
                and self.problem.known_baseline.metric_tolerances
            ),
        }
        if tolerance_failures:
            failure_path = self.state_root / "baseline-mismatch.json"
            self._write_json(failure_path, payload)
            self.store.put_artifact(
                self.problem.problem_id, "baseline_verification_failure", "base", payload
            )
            reason = (
                "baseline reproduction exceeded declared metric tolerances: "
                + ", ".join(tolerance_failures)
            )
            lease.fail(reason)
            raise DiscoveryControllerError(reason)
        try:
            # SQLite is the commit point.  A crash before the mirror is
            # published is repaired from this immutable record on resume.
            self.store.put_artifact(
                self.problem.problem_id, "baseline_verification", "base", payload
            )
            self._write_json(path, payload)
            lease.complete(canonical_hash(payload))
        except Exception as exc:
            lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        return outcome

    def _load_committed_baseline(
        self, path: Path, lease: _StageLease
    ) -> TrialOutcome | None:
        """Authenticate or recover the baseline cache without trainer work."""
        committed = self.store.get_artifact(
            self.problem.problem_id, "baseline_verification", "base"
        )
        if committed is None:
            if path.exists() or path.is_symlink():
                raise DiscoveryControllerError(
                    "baseline result file has no immutable SQLite commit"
                )
            if lease.completed_before_claim:
                raise DiscoveryControllerError(
                    "baseline stage is complete but its immutable result is missing"
                )
            return None

        output_hash = canonical_hash(committed)
        if (
            lease.completed_output_hash is not None
            and lease.completed_output_hash != output_hash
        ):
            raise DiscoveryControllerError(
                "baseline immutable result disagrees with its completed-stage output hash"
            )
        if path.exists() or path.is_symlink():
            self._read_authenticated_json(
                path,
                expected_hash=output_hash,
                description="baseline result mirror",
            )
        else:
            self._write_json(path, committed)
        raw_outcome = committed.get("outcome")
        if not isinstance(raw_outcome, Mapping):
            raise DiscoveryControllerError(
                "baseline immutable result has no typed outcome"
            )
        outcome = attest_trial_outcome_checkpoints(
            self._trial_outcome(raw_outcome)
        )
        if outcome.status != "success":
            raise DiscoveryControllerError(
                "baseline immutable result is not a successful evaluation"
            )
        if self.problem.primary_metric.name not in outcome.metrics:
            raise DiscoveryControllerError(
                "baseline immutable result omitted the primary metric"
            )
        lease.complete(output_hash)
        return outcome

    def _verified_baseline_evidence(self, outcome: TrialOutcome) -> EvidenceRecord:
        """Expose the reproduced baseline to research without exposing final data."""
        def public_checkpoint_identity(
            path: str | None, identity: Mapping[str, Any] | None
        ) -> Mapping[str, Any]:
            # Research roles need checkpoint availability and immutable byte
            # identity, not an operator-local filesystem path.  Omitting the
            # path is both least privilege and avoids treating unrelated
            # workspace directory names as scientific split provenance.
            public: dict[str, Any] = {"available": path is not None}
            if identity is not None:
                for name in ("sha256", "size_bytes"):
                    if name in identity:
                        public[name] = identity[name]
            return public

        split_purposes = tuple(dict.fromkeys(
            self.problem.dataset.split(name).purpose
            for name in self.problem.validation_policy.exploration_split_names
        ))
        return EvidenceRecord(
            record_id=f"verified-baseline:{self.problem.problem_id}",
            kind=EvidenceKind.BASELINE_RESULT,
            title="Runtime-verified baseline behavior",
            location=f"discovery://{self.problem.problem_id}/baseline-verification",
            structured_finding={
                "metrics": dict(outcome.metrics),
                "slice_metrics": {
                    name: dict(values) for name, values in outcome.slice_metrics.items()
                },
                "learning_curve": [dict(point) for point in outcome.learning_curve],
                "resource_usage": outcome.resource_usage.to_dict(),
                "resource_provenance": dict(outcome.resource_provenance),
                "checkpoint_best": public_checkpoint_identity(
                    outcome.checkpoint_best, outcome.checkpoint_best_identity
                ),
                "checkpoint_latest": public_checkpoint_identity(
                    outcome.checkpoint_latest, outcome.checkpoint_latest_identity
                ),
            },
            relevance=(
                "Measured baseline behavior, slices, curve, resources, and separate best/latest "
                "checkpoint identities used to diagnose residual failures."
            ),
            revision_or_commit=self.adapter.source_revision,
            reuse_information="Runtime measurement; no external source code reused.",
            split_purposes=split_purposes,
            contains_holdout_data=False,
        )

    def _verified_baseline_resource_scope_evidence(self, outcome: TrialOutcome) -> EvidenceRecord:
        """Describe the requested baseline workload without guessing phase costs.

        This separate record leaves existing baseline records immutable on
        resume. It does not import the cost of producing a supplied checkpoint,
        split a combined fit/evaluation measurement, or manufacture deployment
        latency from an evaluator allocation.
        """
        checkpoint_only = bool(
            self.problem.known_baseline and self.problem.known_baseline.checkpoint
        )
        profile = outcome.resource_usage.to_dict()
        return EvidenceRecord(
            record_id=f"verified-baseline-resource-scope:{self.problem.problem_id}",
            kind=EvidenceKind.BASELINE_RESULT,
            title="Baseline verification workload and resource scope",
            location=f"discovery://{self.problem.problem_id}/baseline-resource-scope",
            structured_finding={
                "baseline_evidence_reference": f"verified-baseline:{self.problem.problem_id}",
                "requested_operation": (
                    "supplied_checkpoint_evaluation" if checkpoint_only
                    else "training_and_evaluation"
                ),
                "evaluation_split_names": list(
                    self.problem.validation_policy.exploration_split_names
                ),
                "resource_usage": {
                    name: profile[name] for name in outcome.resource_provenance
                    if name in profile
                },
                "resource_provenance": dict(outcome.resource_provenance),
                "interpretation": (
                    "Resources cover evaluation of the supplied checkpoint over the "
                    "declared exploration workload; the cost of training that checkpoint "
                    "is not measured by this operation. Use separately supported training "
                    "planning estimates, not these evaluation costs, for fitting."
                    if checkpoint_only else
                    "Resources cover the combined baseline fitting and exploration "
                    "evaluation workload. Do not invent a training/inference split "
                    "from aggregate totals."
                ),
                "deployment_latency_measured_by_this_record": False,
                "missing_resource_fields_are_unknown": True,
            },
            relevance=(
                "Distinguish declared planning estimates, evaluator workload measurements "
                "and deployment measurements before estimating candidate costs."
            ),
            revision_or_commit=self.adapter.source_revision,
            reuse_information="Controller invocation scope; no external source code reused.",
            split_purposes=tuple(dict.fromkeys(
                self.problem.dataset.split(name).purpose
                for name in self.problem.validation_policy.exploration_split_names
            )),
            contains_holdout_data=False,
        )

    def _verified_baseline_phase_resource_evidence(self, outcome: TrialOutcome) -> EvidenceRecord:
        """Keep command measurements, prior attempts and budget charges distinct."""
        identity = f"verified-baseline-phase-resources:{self.problem.problem_id}"
        outcome_hash = canonical_hash(self._trial_outcome_dict(outcome))
        for existing in self.store.list_evidence(self.problem.problem_id):
            if existing.record_id == identity:
                if existing.structured_finding.get("baseline_outcome_hash") != outcome_hash:
                    raise DiscoveryControllerError("baseline phase evidence has a different outcome")
                return existing
        phases = command_phase_resource_evidence(outcome.execution_evidence)
        retryable = self._scheduler_retryable_logical_attempts()
        attempts = []
        for allocation in self.budget.allocations():
            if allocation.category_path != "micro_hpo/baseline":
                continue
            receipt = retryable.get(allocation.allocation_id)
            attempts.append({
                "logical_attempt_id": allocation.allocation_id,
                "outcome": allocation.outcome.value if allocation.outcome else None,
                "budget_charges": dict(allocation.actual),
                "observed_attempt_resources": dict(receipt["resources"]) if receipt else None,
                "resource_receipt_hashes": list(receipt["scheduler_resource_receipt_sha256"]) if receipt else [],
            })
        return EvidenceRecord(
            record_id=identity,
            kind=EvidenceKind.BASELINE_RESULT,
            title="Baseline command-phase resources and attempt accounting",
            location=f"discovery://{self.problem.problem_id}/baseline-phase-resources",
            structured_finding={
                "baseline_outcome_hash": outcome_hash,
                "command_phases": phases,
                "baseline_attempts": attempts,
                "interpretation": (
                    "Command measurements cover only their named invocations. A resumed fitting "
                    "command may cover only the final segment. Prior attempt observations are "
                    "combined command workloads, not inferred training/evaluation splits. "
                    "Budget charges can conservatively exceed measured consumption and remain "
                    "charged; they are neither measurements nor available credit. Digest-only "
                    "legacy outcomes have no phase values. No deployment latency is inferred."
                ),
                "missing_resource_fields_are_unknown": True,
            },
            relevance="Support scoped phase cost planning without discarding interrupted work or inventing measurements.",
            revision_or_commit=self.adapter.source_revision,
            reuse_information="Trusted execution accounting; no external source code reused.",
            split_purposes=tuple(dict.fromkeys(
                self.problem.dataset.split(name).purpose
                for name in self.problem.validation_policy.exploration_split_names
            )),
        )

    def _persist_dynamic_evidence(self, record: EvidenceRecord) -> None:
        """Persist connector evidence before it becomes visible to a research role."""
        self.store.put_evidence(self.problem.problem_id, record)

    def _execute_budgeted_evidence_query(
        self,
        query: EvidenceQuery,
        providers: Sequence[EvidenceProvider],
        provider_fingerprint: str,
        operation: Callable[[str], tuple[EvidenceRecord, ...]],
    ) -> tuple[EvidenceRecord, ...]:
        """Apply optional durable transient recovery without changing scientific inputs."""
        with self._evidence_attempt_lock:
            if self.evidence_retry_policy is not None:
                return execute_with_recovery(self, query, providers, provider_fingerprint, operation)
            return self._execute_evidence_query_once(query, providers, provider_fingerprint, operation)

    def _execute_evidence_query_once(
        self,
        query: EvidenceQuery,
        providers: Sequence[EvidenceProvider],
        provider_fingerprint: str,
        operation: Callable[[str], tuple[EvidenceRecord, ...]],
    ) -> tuple[EvidenceRecord, ...]:
        """Reserve and receipt a cache-miss connector call before prompt use."""
        if query.problem_fingerprint != self.problem.canonical_fingerprint:
            raise DiscoveryControllerError(
                "dynamic evidence query does not match the controller problem"
            )
        expected_fingerprint = canonical_hash([
            {
                "provider_id": provider.provider_id,
                "provider_type": (
                    f"{type(provider).__module__}.{type(provider).__qualname__}"
                ),
                "configuration_fingerprint": provider.configuration_fingerprint,
                "cost_contract_fingerprint": provider.cost_contract_fingerprint,
            }
            for provider in providers
        ])
        if provider_fingerprint != expected_fingerprint:
            raise DiscoveryControllerError(
                "dynamic evidence provider fingerprint changed before retrieval"
            )
        if not callable(operation):
            raise TypeError("dynamic evidence operation must be callable")

        with self._evidence_attempt_lock:
            dimensions = self.budget.dimensions
            # Every provider must publish a complete upper bound before any
            # connector is allowed to run. Missing dimensions are never
            # inferred as free.
            provider_bounds = {
                provider.provider_id: dict(evidence_provider_query_cost_bound(
                    provider, query, dimensions
                ))
                for provider in providers
            }
            projection = self._dynamic_evidence_budget_projection({
                item.name: float(item.limit)
                for item in self.budget.envelope.limits
            })
            slot_id = self._evidence_query_budget_slot(query)
            slots = tuple(
                item for item in projection["queries"]
                if item.get("slot_fingerprint") == slot_id
            )
            if len(slots) != 1:
                raise EvidenceError(
                    "dynamic evidence query has no unique dry-run budget slot"
                )
            advertised_bounds = slots[0]["provider_bounds"]
            understated = {
                provider.provider_id: {
                    name: provider_bounds[provider.provider_id][name]
                    for name in dimensions
                    if provider_bounds[provider.provider_id][name]
                    > advertised_bounds[provider.provider_id][name] + 1e-12
                }
                for provider in providers
            }
            understated = {
                provider_id: values
                for provider_id, values in understated.items()
                if values
            }
            if understated:
                raise EvidenceError(
                    "dynamic evidence query cost exceeds its advertised dry-run "
                    "slot ceiling"
                )
            maximum = {
                name: sum(
                    provider_bounds[provider.provider_id][name]
                    for provider in providers
                )
                for name in dimensions
            }
            query_fingerprint = canonical_hash(query)
            identity = canonical_hash({
                "query_fingerprint": query_fingerprint,
                "provider_fingerprint": provider_fingerprint,
                "provider_bounds": provider_bounds,
            })
            allocation_id = self._next_allocation_id(
                f"evidence-query-{identity[:32]}"
            )
            category = (
                "context_building/dynamic_evidence/"
                f"generation-{query.generation_number}"
            )
            metadata = {
                "version": 1,
                "kind": "dynamic_evidence_query",
                "query_fingerprint": query_fingerprint,
                "provider_fingerprint": provider_fingerprint,
                "consumer_role": query.consumer_role,
                "generation_number": query.generation_number,
                "provider_bounds": provider_bounds,
            }
            self._begin_allocation(
                allocation_id,
                category,
                maximum,
                metadata=metadata,
            )
            self.store.put_artifact(
                self.problem.problem_id,
                "evidence_retrieval_attempt",
                allocation_id,
                {
                    **metadata,
                    "allocation_id": allocation_id,
                    "maximum_cost": maximum,
                    "state": "retrieval_authorized",
                },
            )

            try:
                records = operation(allocation_id)
            except Exception as exc:
                receipt = {
                    **metadata,
                    "allocation_id": allocation_id,
                    "maximum_cost": maximum,
                    "accounted_usage": maximum,
                    "accounting_basis": "conservative_maximum_after_failure",
                    "outcome": "failed",
                    "error_type": type(exc).__name__,
                    **({"retrieval_diagnostic": dict(exc.diagnostic)}
                       if isinstance(exc, EvidenceRetrievalError) else {}),
                }
                try:
                    self.store.put_artifact(
                        self.problem.problem_id,
                        "evidence_retrieval_usage",
                        allocation_id,
                        receipt,
                    )
                finally:
                    self._finish_allocation(
                        allocation_id, maximum, BudgetState.FAILED
                    )
                raise

            try:
                provider_usage: dict[str, dict[str, float]] = {}
                usage_basis: dict[str, str] = {}
                bound_violations: dict[str, dict[str, float]] = {}
                for provider in providers:
                    measured = evidence_provider_measured_query_cost(
                        provider, query, dimensions
                    )
                    if measured is None:
                        provider_usage[provider.provider_id] = dict(
                            provider_bounds[provider.provider_id]
                        )
                        usage_basis[provider.provider_id] = "conservative_maximum"
                    else:
                        provider_usage[provider.provider_id] = dict(measured)
                        usage_basis[provider.provider_id] = "provider_measured"
                        exceeded = {
                            name: float(measured[name])
                            for name in dimensions
                            if float(measured[name])
                            > provider_bounds[provider.provider_id][name] + 1e-12
                        }
                        if exceeded:
                            bound_violations[provider.provider_id] = exceeded
                actual = {
                    name: sum(
                        provider_usage[provider.provider_id][name]
                        for provider in providers
                    )
                    for name in dimensions
                }
            except Exception as exc:
                receipt = {
                    **metadata,
                    "allocation_id": allocation_id,
                    "maximum_cost": maximum,
                    "accounted_usage": maximum,
                    "accounting_basis": "conservative_maximum_invalid_measurement",
                    "record_content_hashes": sorted(
                        record.content_hash for record in records
                    ),
                    "outcome": "failed",
                    "error_type": type(exc).__name__,
                }
                try:
                    self.store.put_artifact(
                        self.problem.problem_id,
                        "evidence_retrieval_usage",
                        allocation_id,
                        receipt,
                    )
                finally:
                    self._finish_allocation(
                        allocation_id, maximum, BudgetState.FAILED
                    )
                raise

            receipt = {
                **metadata,
                "allocation_id": allocation_id,
                "maximum_cost": maximum,
                "provider_usage": provider_usage,
                "usage_basis": usage_basis,
                "accounted_usage": actual,
                "record_content_hashes": sorted(
                    record.content_hash for record in records
                ),
                "outcome": "failed" if bound_violations else "completed",
                "bound_violations": bound_violations,
            }
            self.store.put_artifact(
                self.problem.problem_id,
                "evidence_retrieval_usage",
                allocation_id,
                receipt,
            )
            if bound_violations:
                self._finish_allocation(
                    allocation_id, actual, BudgetState.FAILED
                )
                raise EvidenceError(
                    "dynamic evidence provider measured usage exceeded its "
                    "pre-authorized maximum_query_cost"
                )
            self._finish_allocation(
                allocation_id, actual, BudgetState.COMPLETED
            )
            return records

    def _run_research_generation(
        self,
        generation_number: int,
        prior_packet: ResearchEvidencePacket | None,
        proposals: Sequence[ResearchProposal],
        *,
        resume: bool,
        bundles: Mapping[str, RecipeBundle] | None = None,
        results_by_recipe: Mapping[str, Sequence[ExperimentResult]] | None = None,
    ) -> ResearchGeneration:
        attach_evidence_sink = getattr(
            self.research_engine, "attach_evidence_sink", None
        )
        if callable(attach_evidence_sink):
            attach_evidence_sink(self._persist_dynamic_evidence)
        register_persisted = getattr(
            self.research_engine, "register_persisted_evidence", None
        )
        if callable(register_persisted):
            register_persisted(
                self.problem.canonical_fingerprint,
                self.store.list_evidence(
                    self.problem.problem_id, for_selection=True
                ),
            )
        path = self._research_path(generation_number)
        prior_generation_proposals = tuple(
            item for item in proposals
            if item.generation_number < generation_number
        )
        prior_hypotheses = self._research_hypothesis_history(generation_number)
        composition_candidates = self._composition_candidates_for_generation(
            generation_number,
            bundles or {},
            results_by_recipe or {},
        )
        parent_recipe_evidence = self._parent_recipe_evidence_for_generation(
            generation_number,
            prior_packet,
            bundles or {},
            results_by_recipe or {},
        )
        optimization_policy = (
            self._research_optimization_policy()
            if isinstance(self.research_engine, ResearchEngine) else None
        )
        research_stage_input = {
            "problem": self.problem.canonical_fingerprint,
            "adapter": self.adapter.spec.canonical_fingerprint,
            "generation": generation_number,
            "prior_packet": canonical_hash(prior_packet) if prior_packet else None,
            "prior_proposals": [
                canonical_hash(item.to_dict())
                for item in prior_generation_proposals
            ],
            "allocation": self.config.generation_allocation.to_dict(),
            "proposal_limit": self.config.proposals_per_generation,
            "authoritative_composition_candidates": [
                candidate.content_hash for candidate in composition_candidates
            ],
            "authoritative_parent_recipes": [
                item.canonical_fingerprint for item in parent_recipe_evidence
            ],
            "evidence_provider_fingerprint": getattr(
                self.research_engine, "evidence_provider_fingerprint", None
            ),
            "research_provider_fingerprint": getattr(
                self.research_engine, "research_provider_fingerprint", None
            ),
            "research_protocol_fingerprint": getattr(
                self.research_engine, "research_protocol_fingerprint", None
            ),
        }
        if optimization_policy is not None and (
            self._protocol_upgrade_record is None
            or generation_number >= self._protocol_upgrade_record["next_generation"]
            or self._protocol_upgrade_record.get("version") == 2
        ):
            research_stage_input["optimization_policy"] = optimization_policy.canonical_fingerprint
        if prior_hypotheses:
            research_stage_input["prior_hypotheses"] = [
                item.canonical_fingerprint for item in prior_hypotheses
            ]
        stage_scope_id = str(generation_number)
        if self._protocol_upgrade_record is not None and generation_number >= self._protocol_upgrade_record["next_generation"]:
            research_stage_input["protocol_upgrade_transition_id"] = self._protocol_upgrade_record["transition_id"]
            stage_scope_id += self._protocol_upgrade_record["research_scope_suffix"]
        elif self._protocol_upgrade_record is not None:
            # Completed history keeps its original protocol/scope, even when a
            # caller explicitly reloads that generation rather than taking the
            # normal persisted-packet replay path in execute(). No new provider
            # invocation may be issued under this historical identity.
            research_stage_input["research_protocol_fingerprint"] = self._protocol_upgrade_record["approval"]["old_protocol_fingerprint"]
            original_scope = next(item for item in self._protocol_upgrade_record["completed_generation_scopes"]
                                  if item["generation"] == generation_number)
            if canonical_hash(research_stage_input) != original_scope["input_hash"]:
                raise DiscoveryControllerError("completed research generation differs from its original protocol scope")
        durable_research_scope = canonical_hash(research_stage_input)
        lease = self._acquire_stage(
            "research_generation",
            stage_scope_id,
            research_stage_input,
        )
        try:
            cached = self._load_committed_research_generation(
                generation_number, path, lease
            )
        except BaseException as exc:
            lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        if cached is not None:
            return cached
        logical_calls = self._logical_research_call_bound(
            generation_number,
            parent_recipes_available=bool(parent_recipe_evidence),
            composition_candidates_available=bool(composition_candidates),
        )
        try:
            cached_calls = (
                self._research_call_cache.validated_call_count(
                    durable_research_scope
                )
                if self._research_call_cache is not None
                else 0
            )
        except BaseException as exc:
            lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        if cached_calls > logical_calls:
            lease.fail(
                "durable research call cache exceeds the generation call bound"
            )
            raise DiscoveryControllerError(
                "durable research call cache exceeds the generation call bound"
            )
        response_attempts = self._maximum_research_response_attempts()
        remaining_calls = (
            self._research_call_cache.remaining_attempt_capacity(
                durable_research_scope,
                maximum_logical_calls=logical_calls,
                maximum_attempts_per_call=response_attempts,
            )
            if self._research_call_cache is not None
            else (logical_calls - cached_calls) * response_attempts
        )
        estimate = self._estimate(
            "llm_research",
            multiplier=float(remaining_calls),
        )
        allocation_id = self._next_allocation_id(
            f"llm-research-generation-{generation_number}"
        )
        audit_start = len(self.research_engine.audit_records)
        allocation_started = False
        try:
            self._begin_allocation(
                allocation_id, f"llm_research/generation-{generation_number}", estimate,
                metadata=(
                    {"research_attempt_protocol": 1, "research_scope": durable_research_scope}
                    if self._research_call_cache is not None
                    and isinstance(self.research_engine, ResearchEngine)
                    else None
                ),
            )
            allocation_started = True
            token_limit = (
                int(math.floor(estimate["llm_tokens"]))
                if "llm_tokens" in self.budget.dimensions
                else None
            )
            token_budget = getattr(self.research_engine, "enforce_token_budget", None)
            if token_limit is not None and not callable(token_budget):
                raise DiscoveryControllerError(
                    "llm_tokens budgeting requires a research engine with token preflight"
                )
            token_scope = (
                token_budget(
                    token_limit,
                    reservation_growth=lambda required: self._grow_research_token_reservation(
                        allocation_id, required,
                    ),
                )
                if isinstance(self.research_engine, ResearchEngine) and token_limit is not None
                else token_budget(token_limit)
                if callable(token_budget) and token_limit is not None
                else contextlib.nullcontext()
            )
            durable_scope_factory = getattr(
                self.research_engine,
                "durable_research_scope",
                None,
            )
            call_scope = (
                durable_scope_factory(
                    durable_research_scope, allocation_id=allocation_id,
                )
                if isinstance(self.research_engine, ResearchEngine)
                else durable_scope_factory(durable_research_scope)
                if callable(durable_scope_factory)
                else contextlib.nullcontext()
            )
            optimization_scope = (
                self.research_engine.optimization_policy_scope(optimization_policy)
                if optimization_policy is not None else contextlib.nullcontext()
            )
            with token_scope, call_scope, optimization_scope:
                if generation_number == 0:
                    result = self.research_engine.run_initial_generation(
                        self.problem, self.adapter.spec,
                        evidence=self.evidence,
                        prior_proposals=prior_generation_proposals,
                        generation_number=0,
                        proposal_count=self.config.proposals_per_generation,
                    )
                else:
                    if prior_packet is None:
                        raise DiscoveryControllerError(
                            "next generation has no prior evidence packet"
                        )
                    result = self.research_engine.run_next_generation(
                        self.problem, self.adapter.spec, prior_packet,
                        prior_proposals=prior_generation_proposals,
                        proposal_count=self.config.proposals_per_generation,
                        evidence=self.evidence,
                        allocation=self.config.generation_allocation,
                        composition_candidates=composition_candidates,
                        parent_recipe_evidence=parent_recipe_evidence,
                        **({"prior_hypotheses": prior_hypotheses}
                           if isinstance(self.research_engine, ResearchEngine) else {}),
                    )
            if len(result.proposals) > self.config.proposals_per_generation:
                raise DiscoveryControllerError(
                    f"research generation {generation_number} exceeded its configured "
                    f"proposal limit ({len(result.proposals)} > "
                    f"{self.config.proposals_per_generation})"
                )
        except BaseException as exc:
            try:
                # Every provider invocation appends a prompt audit from its
                # ``finally`` block, including invalid/error responses.  Settle
                # measured calls and release the unused upper-bound reservation
                # instead of charging every possible scheduled role call.
                if allocation_started:
                    audits = self.research_engine.audit_records[audit_start:]
                    self._persist_prompt_audits(audits)
                    actual = self._research_actual(
                        self.budget.get(allocation_id).estimate,
                        audits,
                    )
                    self._finish_allocation(
                        allocation_id, actual, BudgetState.FAILED
                    )
            finally:
                lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        actual_calls = len(result.audit_request_ids)
        measured_calls = len(self.research_engine.audit_records) - audit_start
        if actual_calls != measured_calls:
            try:
                self._finish_allocation(
                    allocation_id,
                    self._research_actual(
                        self.budget.get(allocation_id).estimate,
                        self.research_engine.audit_records[audit_start:],
                    ),
                    BudgetState.FAILED,
                )
            finally:
                lease.fail(
                    "research generation audit count disagrees with measured provider calls"
                )
            raise DiscoveryControllerError(
                "research generation audit count disagrees with measured provider calls"
            )
        audits = self.research_engine.audit_records[audit_start:]
        actual = self._research_actual(self.budget.get(allocation_id).estimate, audits)
        self._finish_allocation(allocation_id, actual, BudgetState.COMPLETED)
        payload = result.to_dict()
        try:
            self._persist_prompt_audits(self.research_engine.audit_records)
            self.store.record_research_generation(self.problem.problem_id, result)
            self._write_json(path, payload)
            lease.complete(canonical_hash(payload))
        except BaseException as exc:
            lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        return result

    def _grow_research_token_reservation(self, allocation_id: str, required_total: int) -> int:
        """Persist next-request authority without raising any approved cap."""
        if (isinstance(required_total, bool) or not isinstance(required_total, int)
                or required_total < 0):
            raise DiscoveryControllerError("research token reservation requires an integer total")
        if self._budget_breaches():
            raise BudgetExceededError("a prior measured budget breach closed research authorization")
        allocation = self.budget.get(allocation_id)
        requested = dict(allocation.estimate)
        requested["llm_tokens"] = max(requested["llm_tokens"], float(required_total))
        increased = self.budget.increase_reservation(allocation_id, requested)
        # Ordering is intentional: no attempt receipt or transport may occur
        # until SQLite and its recoverable local mirror contain the new bound.
        self._persist_budget()
        return int(math.floor(increased.estimate["llm_tokens"]))

    def _persist_prompt_audits(self, audits: Sequence[Any]) -> None:
        """Durably retain every completed provider attempt, including failures."""
        for audit in audits:
            self.store.put_artifact(
                self.problem.problem_id,
                "prompt_audit",
                audit.request_id,
                audit.to_dict(),
            )

    def _research_actual(
        self,
        reserved: Mapping[str, float],
        audits: Sequence[Any],
    ) -> dict[str, float]:
        """Reconcile exact provider usage, retaining reservation when unknown."""
        physical_filter = getattr(
            self.research_engine,
            "physical_audit_records",
            None,
        )
        physical_audits = (
            tuple(physical_filter(audits))
            if callable(physical_filter)
            else tuple(audits)
        )
        calls = len(physical_audits)
        actual = self._estimate("llm_research", multiplier=float(calls))
        if "llm_tokens" in self.budget.dimensions:
            usage_reader = getattr(
                self.research_engine, "bounded_audited_token_usage",
                self.research_engine.audited_token_usage,
            )
            measured_tokens = usage_reader(physical_audits)
            actual["llm_tokens"] = (
                float(reserved["llm_tokens"])
                if measured_tokens is None
                else float(measured_tokens)
            )
        if "llm_calls" in self.budget.dimensions:
            actual["llm_calls"] = float(calls)
        return actual

    def _load_committed_research_generation(
        self,
        generation_number: int,
        path: Path,
        lease: _StageLease,
    ) -> ResearchGeneration | None:
        """Authenticate or recover one LLM generation before any new call."""
        committed = self.store.get_artifact(
            self.problem.problem_id,
            "research_generation",
            str(generation_number),
        )
        if committed is None:
            if path.exists() or path.is_symlink():
                raise DiscoveryControllerError(
                    f"research generation {generation_number} file has no immutable "
                    "SQLite commit"
                )
            if lease.completed_before_claim:
                raise DiscoveryControllerError(
                    f"research generation {generation_number} is complete but its "
                    "immutable result is missing"
                )
            return None
        output_hash = canonical_hash(committed)
        if (
            lease.completed_output_hash is not None
            and lease.completed_output_hash != output_hash
        ):
            raise DiscoveryControllerError(
                f"research generation {generation_number} immutable result disagrees "
                "with its completed-stage output hash"
            )
        if path.exists() or path.is_symlink():
            self._read_authenticated_json(
                path,
                expected_hash=output_hash,
                description=f"research generation {generation_number} mirror",
            )
        else:
            self._write_json(path, committed)
        generation = ResearchGeneration.from_dict(committed)
        if generation.generation_number != generation_number:
            raise DiscoveryControllerError(
                f"research generation {generation_number} immutable result has the "
                "wrong generation number"
            )
        lease.complete(output_hash)
        return generation

    def _persist_generation_proposals(self, generation: ResearchGeneration) -> None:
        for proposal in generation.proposals:
            self.store.put_proposal(self.problem.problem_id, proposal)
        for proposal in generation.rejected_proposals:
            self.store.put_proposal(self.problem.problem_id, proposal)

    def _research_hypothesis_history(self, before_generation: int):
        """Use committed, selection-safe scientific records, not report mirrors.

        Resolutions only remove a pending item when a separately accepted
        executable proposal exists. Historical records remain immutable. A
        resolution is not a runtime-gate pass or evidence of metric benefit.
        """
        generations = []
        for number in range(before_generation):
            raw = self.store.get_artifact(
                self.problem.problem_id, "research_generation", str(number)
            )
            if raw is None:
                raise DiscoveryControllerError("hypothesis history lacks a committed generation")
            generation = ResearchGeneration.from_dict(raw)
            if generation.generation_number != number:
                raise DiscoveryControllerError("hypothesis history generation identity mismatch")
            generations.append(generation)
        resolved = {identifier for item in generations for identifier in item.resolved_hypothesis_ids}
        return tuple(
            record for item in generations for record in item.hypothesis_records
            if record.hypothesis.hypothesis_id not in resolved
        )

    def _pending_hypothesis_ids(self) -> tuple[str, ...]:
        """Report unresolved science separately from the executable recipe ledger."""
        return tuple(sorted({
            item["hypothesis"]["hypothesis_id"]
            for item in self.store.list_hypotheses(self.problem.problem_id)
            if item["disposition"] == "scientifically_supported_pending_resolution"
        }))

    def _compile_and_gate(
        self,
        proposal: ResearchProposal,
        plan: ExperimentPlan,
        *,
        resume: bool,
        parent_bundles: Mapping[str, RecipeBundle] | None = None,
    ) -> tuple[RecipeBundle, FeasibilityReport]:
        persisted_evidence = {
            item.record_id: item
            for item in self.store.list_evidence(
                self.problem.problem_id, for_selection=True
            )
        }
        gate_evidence = list(self.evidence)
        gate_evidence_ids = {item.record_id for item in gate_evidence}
        for record_id in proposal.evidence_references:
            record = persisted_evidence.get(record_id)
            if record is not None and record_id not in gate_evidence_ids:
                gate_evidence.append(record)
                gate_evidence_ids.add(record_id)
        context_evidence = resolve_cited_context_evidence(
            problem=self.problem, adapter_spec=self.adapter.spec, store=self.store,
            engine=self.research_engine, proposal=proposal,
            # Retrieval timestamps are deliberately outside evidence content
            # identity. Prefer the original durable representation when fresh
            # inspection returns identical content on resume. The resolver
            # still rejects differing semantic hashes for the same identity.
            evidence=(*persisted_evidence.values(), *gate_evidence),
        )
        if any(record.record_id not in persisted_evidence and record.record_id not in gate_evidence_ids
               for record in context_evidence):
            self.store.put_artifact(
                self.problem.problem_id, "cited_context_evidence", proposal.proposal_id,
                {
                    "version": 1, "proposal_fingerprint": canonical_hash(proposal.to_dict()),
                    "generation_number": proposal.generation_number,
                    "records": [record.to_dict() for record in context_evidence],
                },
            )
        for record in context_evidence:
            if record.record_id not in gate_evidence_ids:
                gate_evidence.append(record)
                gate_evidence_ids.add(record.record_id)
        trusted_gate_evidence = tuple(gate_evidence)
        bundle = self.compiler.compile(
            plan, proposal=proposal, parent_bundles=parent_bundles
        )
        self.store.put_recipe(
            self.problem.problem_id, bundle, proposal_id=proposal.proposal_id
        )
        # Authenticate the compiler-owned dependency manifest independently,
        # then evaluate unary tag/resource/deployment constraints without
        # requiring a derived recipe's parent DAG to be loaded a second time.
        self._dependency_manifest(bundle)
        unary_graph = CompatibilityGraph(
            hardware_limits=self.problem.hardware_limits,
            deployment_constraints=self.problem.deployment_constraints,
            available_tags=(
                tag
                for parent in (parent_bundles or {}).values()
                for tag in (
                    *parent.compatibility.compatibility_tags,
                    *parent.compatibility.deployment_properties,
                )
            ),
        )
        unary_conflicts = unary_graph.evaluate_recipe(bundle)
        if unary_conflicts:
            reasons = "; ".join(
                item.detail for item in unary_conflicts
            )
            raise DiscoveryControllerError(
                "recipe violates its unary compatibility contract: " + reasons
            )
        return bundle, self._gate_bundle(
            proposal, plan, bundle, trusted_gate_evidence=trusted_gate_evidence,
        )

    def _gate_bundle(
        self,
        proposal: ResearchProposal | None,
        plan: ExperimentPlan,
        bundle: RecipeBundle,
        *,
        trusted_gate_evidence: Sequence[EvidenceRecord],
    ) -> FeasibilityReport:
        """Budget, persist and recover the common recipe/baseline gate pipeline."""
        report_path = self.state_root / "gates" / f"{bundle.recipe_id}.json"
        gate_input_identity = {
            "proposal": proposal.content_hash if proposal is not None else None,
            "plan": canonical_hash(plan),
            "bundle": bundle.content_hash,
            "evidence": [item.content_hash for item in trusted_gate_evidence],
            "feasibility_gate_configuration": (
                self.gate_runner.configuration_fingerprint
            ),
        }
        from tao_automl.discovery.gate_retry import bind_input
        gate_input_identity = bind_input(
            self.store, self.problem.problem_id, bundle.recipe_id, gate_input_identity,
        )
        lease = self._acquire_stage(
            "feasibility_gates", bundle.recipe_id, gate_input_identity,
        )
        if lease.completed_before_claim:
            raw = self._read_authenticated_json(
                report_path,
                expected_hash=lease.completed_output_hash,
                description=f"gate report for {bundle.recipe_id}",
            )
            if raw.get("bundle_hash") != bundle.content_hash or "eligible" not in raw:
                raise DiscoveryControllerError(
                    f"authenticated gate report for {bundle.recipe_id} has changed identity"
                )
            return self._feasibility_report(raw)
        try:
            recovered = self._recover_quarantined_gate_report(
                proposal,
                plan,
                bundle,
                report_path,
                lease,
                input_identity_hash=canonical_hash(gate_input_identity),
            )
        except Exception as exc:
            lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        if recovered is not None:
            return recovered
        static_estimate = self._estimate("static_checks", gate_plan=plan)
        smoke_estimate = self._estimate(
            "smoke_tests", profile=bundle.resource_profile
        )
        static_allocation_id = self._next_allocation_id(
            f"static-gates-{bundle.recipe_id}"
        )
        smoke_allocation_id = self._next_allocation_id(
            f"smoke-gates-{bundle.recipe_id}"
        )
        completed_static_results = None
        try:
            recovered_static = self._recover_paid_static_phase(bundle, smoke_allocation_id)
        except Exception as exc:
            # Keep uncertain physical reservations fenced; do not manufacture
            # a new attempt or settle them from a contradictory phase record.
            lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        if recovered_static is not None:
            static_allocation_id, completed_static_results = recovered_static
        command_executor = self.gate_runner.command_executor
        logical_scope = getattr(command_executor, "logical_attempt", None)
        gate_command_count = (
            self._physical_command_count("static_checks", gate_plan=plan)
            + self._physical_command_count("smoke_tests")
        )
        gate_attempt_id = "gate-" + canonical_hash({
            "static_allocation_id": static_allocation_id,
            "smoke_allocation_id": smoke_allocation_id,
            "bundle_hash": bundle.content_hash,
        })[:32]
        gate_metadata = (
            {"scheduler_logical_attempt_id": gate_attempt_id}
            if callable(logical_scope) and gate_command_count
            else None
        )
        static_job_count = self._static_gate_scheduler_job_count(plan)
        smoke_job_count = self._physical_command_count("smoke_tests")
        sequential_phases = bool(static_job_count and smoke_job_count)
        static_phase_completed = False

        def complete_static_phase(results: tuple[GateResult, ...]) -> None:
            nonlocal static_phase_completed
            if static_phase_completed:
                raise DiscoveryControllerError("static gate phase completed twice")
            actual = self._gate_resource_actual(
                results, static_estimate,
                expected_command_count=self._physical_command_count(
                    "static_checks", gate_plan=plan,
                ),
            )
            outcome = (
                BudgetState.COMPLETED
                if all(item.passed or not item.required for item in results)
                else BudgetState.FAILED
            )
            # Persist exact results/receipt identities before releasing the
            # static concurrency slot. A later smoke timeout must not erase or
            # charge these already completed commands a second time.
            self.store.record_quarantined_observation(
                self.problem.problem_id, gate_attempt_id + "-static",
                phase="feasibility_static_phase",
                payload={
                    "problem_fingerprint": self.problem.canonical_fingerprint,
                    "bundle_hash": bundle.content_hash,
                    "static_allocation_id": static_allocation_id,
                    "smoke_allocation_id": smoke_allocation_id,
                    "results": [item.to_dict() for item in results],
                    "actual": dict(actual),
                    "outcome": outcome.value,
                },
            )
            self._settle_quarantined_allocation(
                static_allocation_id, actual, outcome,
                expected_category_path=f"static_checks/{bundle.recipe_id}",
                expected_metadata=gate_metadata,
            )
            if outcome == BudgetState.COMPLETED:
                self._begin_allocation(
                    smoke_allocation_id, f"smoke_tests/{bundle.recipe_id}",
                    smoke_estimate, job_count=smoke_job_count, metadata=gate_metadata,
                )
            static_phase_completed = True

        phase_options: dict[str, Any] = (
            {"on_static_complete": complete_static_phase} if sequential_phases else {}
        )
        if completed_static_results is not None:
            if not sequential_phases:
                raise DiscoveryControllerError("paid static recovery requires the original sequential gate policy")
            phase_options["completed_static_results"] = completed_static_results
        try:
            if sequential_phases:
                # Reserve both complete resource/job envelopes before external
                # work, without occupying the future smoke concurrency slot.
                self._begin_allocation(
                    smoke_allocation_id, f"smoke_tests/{bundle.recipe_id}",
                    smoke_estimate, job_count=smoke_job_count,
                    metadata=gate_metadata, reserve_only=True,
                )
            self._begin_allocation(
                static_allocation_id,
                f"static_checks/{bundle.recipe_id}",
                static_estimate,
                job_count=static_job_count,
                metadata=gate_metadata,
            )
            if not sequential_phases:
                self._begin_allocation(
                    smoke_allocation_id,
                    f"smoke_tests/{bundle.recipe_id}",
                    smoke_estimate,
                    job_count=smoke_job_count,
                    metadata=gate_metadata,
                )
            if callable(logical_scope) and gate_command_count:
                gate_time_limit = (
                    self.gate_runner.policy.command_timeout_seconds
                    * gate_command_count
                )
                with logical_scope(gate_attempt_id, gate_time_limit):
                    report = (
                        self.gate_runner.run(proposal, plan, bundle, trusted_gate_evidence, **phase_options)
                        if proposal is not None else self.gate_runner.run_baseline(plan, bundle, **phase_options)
                    )
            else:
                report = (
                    self.gate_runner.run(proposal, plan, bundle, trusted_gate_evidence, **phase_options)
                    if proposal is not None else self.gate_runner.run_baseline(plan, bundle, **phase_options)
                )
            if sequential_phases and not static_phase_completed:
                raise DiscoveryControllerError("gate runner omitted its static phase boundary")
        except (RetryableTrialError, ExecutionControlPlaneError) as exc:
            try:
                if not self.scheduler_managed_execution:
                    self._fail_allocation_if_started(
                        static_allocation_id, static_estimate
                    )
                    self._fail_allocation_if_started(
                        smoke_allocation_id, smoke_estimate
                    )
            finally:
                lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        except Exception as exc:
            try:
                self._fail_allocation_if_started(static_allocation_id, static_estimate)
                self._fail_allocation_if_started(smoke_allocation_id, smoke_estimate)
            finally:
                lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        runtime_names = {
            "one_batch_smoke_execution",
            "checkpoint_artifact_integrity",
            "resource_memory_preflight",
            "evaluation_metric_parsing",
            *(f"evaluation_metric_parsing.{name}" for name in
              self.problem.validation_policy.exploration_split_names[1:]),
            *self.gate_runner.policy.required_smoke_checks,
        }
        static_ok = all(
            result.passed or not result.required
            for result in report.results
            if result.name not in runtime_names
        )
        smoke_ok = all(
            result.passed or not result.required
            for result in report.results
            if result.name in runtime_names
        )
        smoke_unsubmitted = (
            sequential_phases and not static_ok
            and self.budget.get(smoke_allocation_id).state == BudgetState.RESERVED
        )
        if smoke_unsubmitted and any(
            result.status != GateStatus.SKIPPED or result.command_argv
            or result.execution_evidence or result.resource_provenance
            or result.resource_usage != ResourceProfile()
            for result in report.results if result.name in runtime_names
        ):
            raise DiscoveryControllerError("blocked smoke report claims work without submission authority")
        try:
            static_actual = self._gate_resource_actual(
                tuple(
                    result for result in report.results
                    if result.name not in runtime_names
                ),
                static_estimate,
                expected_command_count=self._physical_command_count(
                    "static_checks", gate_plan=plan
                ),
            )
            smoke_actual = self._gate_resource_actual(
                tuple(
                    result for result in report.results
                    if result.name in runtime_names
                ),
                smoke_estimate,
                expected_command_count=self._physical_command_count("smoke_tests"),
            )
            if smoke_unsubmitted:
                smoke_actual = {name: 0.0 for name in self.budget.dimensions}
            # Persist the completed command evidence before budget settlement.
            # A measured overrun is terminal for this attempt, but it must not
            # erase exact scientific failures or the resources already spent.
            payload = report.to_dict()
            payload["eligible"] = report.eligible
            payload["attempt"] = lease.claim.attempt
            payload["settlement_actual"] = {
                "static_checks": dict(static_actual),
                "smoke_tests": dict(smoke_actual),
            }
            self.store.record_quarantined_observation(
                self.problem.problem_id,
                gate_attempt_id,
                phase="feasibility_gates",
                payload={
                    "problem_fingerprint": self.problem.canonical_fingerprint,
                    "bundle_hash": bundle.content_hash,
                    "input_identity_hash": canonical_hash(gate_input_identity),
                    "report": payload,
                    "allocations": {
                        "static_checks": {
                            "allocation_id": static_allocation_id,
                            "actual": dict(static_actual),
                            "metadata": dict(gate_metadata or {}),
                            "outcome": (
                                BudgetState.COMPLETED.value
                                if static_ok else BudgetState.FAILED.value
                            ),
                        },
                        "smoke_tests": {
                            "allocation_id": smoke_allocation_id,
                            "actual": dict(smoke_actual),
                            "metadata": dict(gate_metadata or {}),
                            **({"unsubmitted": True} if smoke_unsubmitted else {}),
                            "outcome": (
                                BudgetState.COMPLETED.value
                                if smoke_ok else BudgetState.FAILED.value
                            ),
                        },
                    },
                },
            )
            self._write_json(report_path, payload)
            self._persist_gate_report_rows(
                bundle, report, attempt=lease.claim.attempt
            )
            self._settle_quarantined_allocation(
                static_allocation_id,
                static_actual,
                BudgetState.COMPLETED if static_ok else BudgetState.FAILED,
                expected_category_path=f"static_checks/{bundle.recipe_id}",
                expected_metadata=gate_metadata,
            )
            self._settle_quarantined_allocation(
                smoke_allocation_id,
                smoke_actual,
                BudgetState.COMPLETED if smoke_ok else BudgetState.FAILED,
                expected_category_path=f"smoke_tests/{bundle.recipe_id}",
                expected_metadata=gate_metadata,
                allow_unsubmitted=smoke_unsubmitted,
            )
        except Exception as exc:
            try:
                self._fail_allocation_if_started(
                    static_allocation_id, static_estimate
                )
                self._fail_allocation_if_started(
                    smoke_allocation_id, smoke_estimate
                )
            finally:
                lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        if report.eligible and proposal is not None:
            self.store.update_proposal_status(
                self.problem.problem_id, proposal.proposal_id, ProposalStatus.COMPILED
            )
        lease.complete(canonical_hash(payload))
        return report

    def _persist_gate_report_rows(
        self,
        bundle: RecipeBundle,
        report: FeasibilityReport,
        *,
        attempt: int,
        raw_report: Mapping[str, Any] | None = None,
    ) -> None:
        """Materialize one atomic gate observation into queryable rows."""
        if bundle.recipe_id == "baseline":
            # Baseline probes are not discovered recipes and have no proposal
            # foreign key. Retain complete gate outcomes as immutable artifacts.
            self.store.put_artifact(
                self.problem.problem_id, "baseline_gate_report", str(attempt),
                ({key: raw_report[key] for key in report.to_dict()}
                 if raw_report is not None else report.to_dict()),
            )
            return
        for result in report.results:
            consumed_resources = (
                result.resource_usage.to_dict()
                if result.resource_provenance
                else {"wall_time_seconds": result.duration_seconds}
            )
            self.store.record_gate_result(
                self.problem.problem_id,
                bundle.recipe_id,
                result.name,
                attempt=attempt,
                passed=result.passed,
                exact_failure=None if result.passed else result.reason,
                consumed_resources=consumed_resources,
                details={
                    **dict(result.details),
                    "resource_provenance": dict(result.resource_provenance),
                    "execution_evidence": dict(result.execution_evidence),
                },
            )

    def _recover_quarantined_gate_report(
        self,
        proposal: ResearchProposal | None,
        plan: ExperimentPlan,
        bundle: RecipeBundle,
        report_path: Path,
        lease: _StageLease,
        *,
        input_identity_hash: str,
    ) -> FeasibilityReport | None:
        """Adopt a completed gate wave without rerunning any gate command."""
        matching: list[Mapping[str, Any]] = []
        for record in self.store.list_quarantined_observations(
            self.problem.problem_id, phase="feasibility_gates"
        ):
            payload = record["payload"]
            if (
                payload.get("input_identity_hash") == input_identity_hash
                and payload.get("bundle_hash") == bundle.content_hash
            ):
                matching.append(record)
        if not matching:
            return None
        if len(matching) != 1:
            raise DiscoveryControllerError(
                "multiple quarantined gate observations match one immutable input"
            )
        record = matching[0]
        observation = record["payload"]
        if observation.get("problem_fingerprint") != self.problem.canonical_fingerprint:
            raise DiscoveryControllerError(
                "quarantined gate observation belongs to a different problem"
            )
        raw_report = observation.get("report")
        allocations = observation.get("allocations")
        if not isinstance(raw_report, Mapping) or not isinstance(allocations, Mapping):
            raise DiscoveryControllerError(
                "quarantined gate observation is incomplete"
            )
        report = self._feasibility_report(raw_report)
        if (
            report.recipe_id != bundle.recipe_id
            or report.bundle_hash != bundle.content_hash
        ):
            raise DiscoveryControllerError(
                "quarantined gate report has a changed recipe identity"
            )
        attempt = raw_report.get("attempt")
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt <= 0:
            raise DiscoveryControllerError(
                "quarantined gate report has no valid attempt identity"
            )
        expected_actual = raw_report.get("settlement_actual")
        if not isinstance(expected_actual, Mapping):
            raise DiscoveryControllerError(
                "quarantined gate report has no settlement evidence"
            )
        allocation_ids: dict[str, str] = {}
        for name in ("static_checks", "smoke_tests"):
            allocation = allocations.get(name)
            allocation_id = (
                allocation.get("allocation_id")
                if isinstance(allocation, Mapping) else None
            )
            if not isinstance(allocation_id, str) or not allocation_id:
                raise DiscoveryControllerError(
                    f"quarantined gate {name} allocation identity is invalid"
                )
            allocation_ids[name] = allocation_id
        expected_attempt_id = "gate-" + canonical_hash({
            "static_allocation_id": allocation_ids["static_checks"],
            "smoke_allocation_id": allocation_ids["smoke_tests"],
            "bundle_hash": bundle.content_hash,
        })[:32]
        if record.get("observation_id") != expected_attempt_id:
            raise DiscoveryControllerError(
                "quarantined gate observation identity is not bound to its allocations"
            )
        command_executor = self.gate_runner.command_executor
        logical_scope = getattr(command_executor, "logical_attempt", None)
        gate_command_count = (
            self._physical_command_count("static_checks", gate_plan=plan)
            + self._physical_command_count("smoke_tests")
        )
        expected_allocation_metadata = (
            {"scheduler_logical_attempt_id": expected_attempt_id}
            if callable(logical_scope) and gate_command_count
            else {}
        )
        self._write_json(report_path, raw_report)
        self._persist_gate_report_rows(bundle, report, attempt=attempt, raw_report=raw_report)
        for name in ("static_checks", "smoke_tests"):
            allocation = allocations.get(name)
            if not isinstance(allocation, Mapping):
                raise DiscoveryControllerError(
                    f"quarantined gate observation lacks {name} accounting"
                )
            if allocation.get("actual") != expected_actual.get(name):
                raise DiscoveryControllerError(
                    f"quarantined gate {name} accounting is inconsistent"
                )
            try:
                outcome = BudgetState(str(allocation.get("outcome")))
            except ValueError as exc:
                raise DiscoveryControllerError(
                    f"quarantined gate {name} outcome is invalid"
                ) from exc
            if outcome not in {BudgetState.COMPLETED, BudgetState.FAILED}:
                raise DiscoveryControllerError(
                    f"quarantined gate {name} outcome is not terminal"
                )
            allocation_metadata = allocation.get("metadata")
            if not isinstance(allocation_metadata, Mapping):
                raise DiscoveryControllerError(
                    f"quarantined gate {name} allocation metadata is invalid"
                )
            if dict(allocation_metadata) != expected_allocation_metadata:
                raise DiscoveryControllerError(
                    f"quarantined gate {name} allocation metadata is untrusted"
                )
            self._settle_quarantined_allocation(
                allocation_ids[name],
                allocation["actual"],
                outcome,
                expected_category_path=f"{name}/{bundle.recipe_id}",
                expected_metadata=expected_allocation_metadata,
                allow_unsubmitted=(name == "smoke_tests" and allocation.get("unsubmitted") is True),
            )
        if report.eligible and proposal is not None:
            self.store.update_proposal_status(
                self.problem.problem_id,
                proposal.proposal_id,
                ProposalStatus.COMPILED,
            )
        lease.complete(canonical_hash(raw_report))
        return report

    def _micro_hpo_compute_bound(
        self,
        profile: ResourceProfile,
        phase: str,
        per_trial_estimate: Mapping[str, float],
    ) -> tuple[str, float]:
        """Return the trusted normalized compute-hour bound for one attempt."""
        hard = self._hard_execution_estimate(
            phase, execution_evaluator=self.trial_evaluator
        )
        hardware = self.problem.hardware_limits
        if (hardware.accelerator_count or 0) > 0:
            basis = "gpu_hours"
            values = (
                hard.get(basis, 0.0),
                per_trial_estimate.get(basis, 0.0),
                profile.gpu_hours,
                self.config.phase_estimates.get(phase, {}).get(basis, 0.0),
            )
        elif (hardware.cpu_count or 0) > 0:
            basis = "cpu_hours"
            values = (
                hard.get(basis, 0.0),
                per_trial_estimate.get(basis, 0.0),
                profile.cpu_hours,
                self.config.phase_estimates.get(phase, {}).get(basis, 0.0),
            )
        else:
            basis = "wall_time_seconds"
            values = tuple(
                float(value) / 3600.0
                for value in (
                    hard.get(basis, 0.0),
                    per_trial_estimate.get(basis, 0.0),
                    profile.wall_time_seconds,
                    self.config.phase_estimates.get(phase, {}).get(basis, 0.0),
                )
            )
        bound = max(float(value) for value in values)
        if not math.isfinite(bound) or bound <= 0:
            raise DiscoveryControllerError(
                "micro-HPO requires a positive trusted GPU, CPU, or wall-time "
                "compute bound per attempt"
            )
        return basis, bound

    def _consumed_micro_hpo_compute_hours(
        self, category: str, basis: str
    ) -> float:
        """Conservatively total prior terminal work against one recipe cap."""
        consumed = 0.0
        for allocation in self.budget.allocations():
            if (
                allocation.parent_id is not None
                or allocation.category_path != category
                or allocation.outcome is None
            ):
                continue
            reserved = allocation.metadata.get(
                "normalized_compute_hours_reserved"
            )
            if (
                isinstance(reserved, bool)
                or not isinstance(reserved, (int, float))
                or not math.isfinite(float(reserved))
                or reserved < 0
            ):
                raise DiscoveryControllerError(
                    "terminal micro-HPO allocation lacks its normalized compute cap"
                )
            if basis in allocation.actual:
                actual = float(allocation.actual[basis])
                if basis == "wall_time_seconds":
                    actual /= 3600.0
                # Actual work, including a provider overrun, is irrevocably
                # consumed and must reduce every later attempt's recipe cap.
                consumed += actual
            else:
                consumed += float(reserved)
        return consumed

    def _micro_hpo(self, bundle: RecipeBundle, *, resume: bool) -> HPORunResult:
        try:
            authenticate_dependency_environment(bundle)
        except DependencyResolutionError as exc:
            raise DiscoveryControllerError(
                f"recipe dependency environment failed authentication: {exc}"
            ) from exc
        budget_phase = (
            "composition"
            if bundle.implementation_kind == ImplementationKind.COMPOSITION_OF_RECIPES
            else "micro_hpo"
        )
        per_trial_estimate = self._estimate(
            budget_phase,
            profile=bundle.resource_profile,
            execution_evaluator=self.trial_evaluator,
        )
        compute_basis, compute_hours_per_trial = self._micro_hpo_compute_bound(
            bundle.resource_profile, budget_phase, per_trial_estimate
        )
        initial_trial_limit = min(
            self.config.micro_hpo_trials,
            int(
                math.floor(
                    (
                        self.config.micro_hpo_gpu_hours_per_recipe
                        + 1e-15
                    )
                    / compute_hours_per_trial
                )
            ),
        )
        if initial_trial_limit < 1:
            raise DiscoveryControllerError(
                "one trusted micro-HPO attempt exceeds the configured per-recipe "
                "compute-hour cap"
            )
        initial_trial_limit = self._full_horizon_trial_limit(
            bundle,
            self._inner_optimizer_context(bundle, maximum_trials=initial_trial_limit),
            self.config.inner_optimizer,
            initial_trial_limit,
        )
        lease = self._acquire_stage(
            "micro_hpo", bundle.recipe_id,
            {
                "bundle": bundle.content_hash,
                "requested_trials": self.config.micro_hpo_trials,
                "maximum_trials": initial_trial_limit,
                "compute_hour_cap": self.config.micro_hpo_gpu_hours_per_recipe,
                "compute_basis": compute_basis,
                "trusted_compute_hours_per_trial": compute_hours_per_trial,
                "optimizer": self.config.inner_optimizer,
            },
        )
        optimizer_context = self._inner_optimizer_context(
            bundle, maximum_trials=initial_trial_limit
        )
        algorithm = self._selected_inner_optimizer(
            bundle, optimizer_context, self.config.inner_optimizer
        )
        parent_metadata_base = {
            "version": 1,
            "problem_fingerprint": self.problem.canonical_fingerprint,
            "recipe_id": bundle.recipe_id,
            "recipe_content_hash": bundle.content_hash,
            "run_kind": "micro_hpo",
            "algorithm": algorithm,
            "compute_basis": compute_basis,
            "trusted_compute_hours_per_trial": compute_hours_per_trial,
            "compute_hour_cap": self.config.micro_hpo_gpu_hours_per_recipe,
        }
        if resume or lease.completed_before_claim:
            try:
                cached = self._load_completed_micro_hpo(
                    bundle,
                    algorithm=algorithm,
                    optimizer_context=optimizer_context,
                    expected_output_hash=lease.completed_output_hash,
                    maximum_trials=initial_trial_limit,
                    trusted_compute_hours_per_trial=compute_hours_per_trial,
                )
                if cached is not None:
                    self.store.put_artifact(
                        self.problem.problem_id, "micro_hpo", bundle.recipe_id,
                        cached.to_dict(),
                    )
                    lease.complete(canonical_hash(cached.to_dict()))
                    return cached
            except Exception as exc:
                lease.fail(f"{type(exc).__name__}: {exc}")
                raise
        if lease.completed_before_claim:
            raise DiscoveryControllerError(
                f"micro-HPO stage for {bundle.recipe_id} is complete but its "
                "authenticated result cache is missing"
            )
        category = f"{budget_phase}/{bundle.recipe_id}"
        active_parents = [
            item for item in self.budget.allocations()
            if item.outcome is None
            and item.parent_id is None
            and item.category_path == category
        ]
        if len(active_parents) > 1:
            raise DiscoveryControllerError(
                "multiple active micro-HPO parent allocations exist for one recipe"
            )
        if active_parents:
            if not resume:
                raise DiscoveryControllerError(
                    "micro-HPO has an active parent allocation; use resume"
                )
            active = active_parents[0]
            if any(
                active.metadata.get(name) != value
                for name, value in parent_metadata_base.items()
            ):
                raise DiscoveryControllerError(
                    "active micro-HPO parent allocation has a changed identity"
                )
            trial_limit = active.metadata.get("maximum_trials")
            if (
                isinstance(trial_limit, bool)
                or not isinstance(trial_limit, int)
                or not 1 <= trial_limit <= initial_trial_limit
            ):
                raise DiscoveryControllerError(
                    "active micro-HPO parent has an invalid trusted trial limit"
                )
            allocation_id = active.allocation_id
            estimate = dict(active.estimate)
        else:
            consumed = self._consumed_micro_hpo_compute_hours(
                category, compute_basis
            )
            remaining = max(
                0.0,
                self.config.micro_hpo_gpu_hours_per_recipe - consumed,
            )
            trial_limit = min(
                initial_trial_limit,
                int(math.floor((remaining + 1e-15) / compute_hours_per_trial)),
            )
            if trial_limit < 1:
                raise DiscoveryControllerError(
                    "micro-HPO per-recipe compute-hour cap is exhausted"
                )
            estimate = {
                name: value * trial_limit
                for name, value in per_trial_estimate.items()
            }
            allocation_id = self._next_allocation_id(
                f"micro-hpo-{bundle.recipe_id}"
            )
        parent_metadata = {
            **parent_metadata_base,
            "maximum_trials": trial_limit,
            "normalized_compute_hours_reserved": (
                compute_hours_per_trial * trial_limit
            ),
        }
        try:
            if not active_parents:
                self._begin_allocation(
                    allocation_id,
                    category,
                    estimate,
                    job_count=0,
                    exploration=True,
                    metadata=parent_metadata,
                )
            result = self.bridge.run_micro_hpo(
                bundle, self.trial_evaluator,
                maximum_gpu_hours=compute_hours_per_trial * trial_limit,
                maximum_trials=trial_limit,
                algorithm=algorithm,
                faithful_trial_index=0,
                resume=resume,
                optimizer_context=replace(
                    optimizer_context, maximum_trials=trial_limit
                ),
                trial_lifecycle=_BudgetedTrialLifecycle(
                    self,
                    phase=budget_phase,
                    parent_allocation_id=allocation_id,
                    run_namespace=algorithm,
                ),
                trial_selector=self._select_hpo_trial,
                trusted_compute_hours_per_trial=compute_hours_per_trial,
                start_at_designed_point=self._screening_starts_at_designed_point(bundle),
            )
            actual = self._hpo_actual(
                result, estimate, parent_allocation_id=allocation_id
            )
            self._finish_allocation(allocation_id, actual, BudgetState.COMPLETED)
            self.store.put_artifact(
                self.problem.problem_id, "micro_hpo", bundle.recipe_id,
                result.to_dict(),
            )
            lease.complete(canonical_hash(result.to_dict()))
        except RetryableLLMControlPlaneError as exc:
            lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        except (RetryableTrialError, ExecutionControlPlaneError) as exc:
            try:
                if not self.scheduler_managed_execution:
                    self._fail_allocation_if_started(allocation_id, estimate)
            finally:
                lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        except Exception as exc:
            try:
                self._fail_allocation_if_started(allocation_id, estimate)
            finally:
                lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        return result

    def _full_hpo_parent_metadata(
        self,
        bundle: RecipeBundle,
        algorithms: Sequence[str],
        settlement_namespaces: Sequence[str],
    ) -> Mapping[str, Any]:
        """Bind one recipe-local reservation to its exact optimizer batch."""
        metadata = {
            "version": 1,
            "problem_fingerprint": self.problem.canonical_fingerprint,
            "recipe_id": bundle.recipe_id,
            "recipe_content_hash": bundle.content_hash,
            "run_kind": "full_hpo",
            "algorithms": list(algorithms),
            "settlement_namespaces": list(settlement_namespaces),
        }
        if self._full_hpo_repair_target(bundle) is not None:
            metadata["execution_revision"] = self.execution_revision.revision
        return metadata

    def _micro_hpo_viability_failure(
        self,
        hpo: HPORunResult,
        persisted_results: Sequence[ExperimentResult],
    ) -> str | None:
        """Explain a completed screen with no faithful successful evidence."""
        if hpo.run_kind != "micro_hpo" or not hpo.completed:
            raise DiscoveryControllerError(
                "micro-HPO returned without a terminal optimizer state"
            )
        faithful_count = sum(
            trial.get("status") == "success" and bool(trial.get("faithful"))
            for trial in hpo.trials
        )
        if hpo.sufficiently_faithful_runs != faithful_count:
            raise DiscoveryControllerError(
                "micro-HPO faithful-run summary disagrees with its persisted trials"
            )
        if self._faithful_successful_results(persisted_results):
            if hpo.best_rec_id is None:
                # Keep every measured trial in the evidence packet, but do
                # not turn an empty constrained winner into a viable recipe.
                try:
                    self._select_hpo_trial(tuple(
                        trial for trial in hpo.trials
                        if trial.get("status") == "success" and trial.get("faithful")
                    ))
                except NoEligibleHPOTrialError as exc:
                    return f"micro-HPO measured trials were ineligible: {exc}"
                raise DiscoveryControllerError(
                    "micro-HPO omitted a winner despite an eligible measured trial"
                )
            return None

        primary = self.problem.primary_metric.name
        failures: list[str] = []
        for trial in sorted(hpo.trials, key=lambda item: int(item.get("rec_id", -1))):
            trial_id = f"rec-{int(trial.get('rec_id', -1)):06d}"
            if trial.get("status") != "success":
                reason = trial.get("failure_reason")
                failures.append(
                    f"{trial_id}: {reason or 'failed without an exact reason'}"
                )
            elif not trial.get("faithful"):
                failures.append(f"{trial_id}: no sufficiently faithful run")
            elif primary not in trial.get("metrics", {}):
                failures.append(
                    f"{trial_id}: missing primary metric {primary!r}"
                )
        detail = "; ".join(failures) or "optimizer emitted no trials"
        return (
            "micro-HPO completed without a sufficiently faithful successful "
            f"primary-metric result: {detail}"
        )

    def _validate_full_hpo_parent(
        self,
        allocation: BudgetAllocation,
        bundle: RecipeBundle,
        algorithms: Sequence[str],
    ) -> tuple[str, ...]:
        """Authenticate a live parent allocation restored from durable budget state."""
        metadata = dict(allocation.metadata)
        expected_fields = {
            "version",
            "problem_fingerprint",
            "recipe_id",
            "recipe_content_hash",
            "run_kind",
            "algorithms",
            "settlement_namespaces",
        }
        expected = {
            "version": 1,
            "problem_fingerprint": self.problem.canonical_fingerprint,
            "recipe_id": bundle.recipe_id,
            "recipe_content_hash": bundle.content_hash,
            "run_kind": "full_hpo",
        }
        if self._full_hpo_repair_target(bundle) is not None:
            expected_fields.add("execution_revision")
            expected["execution_revision"] = self.execution_revision.revision
        changed = [
            name for name, value in expected.items() if metadata.get(name) != value
        ]
        if set(metadata) != expected_fields or changed:
            raise DiscoveryControllerError(
                "active full-HPO parent allocation has a changed identity"
            )
        declared_algorithms = metadata.get("algorithms")
        namespaces = metadata.get("settlement_namespaces")
        if (
            isinstance(declared_algorithms, (str, bytes))
            or not isinstance(declared_algorithms, Sequence)
            or tuple(declared_algorithms) != tuple(algorithms)
            or isinstance(namespaces, (str, bytes))
            or not isinstance(namespaces, Sequence)
        ):
            raise DiscoveryControllerError(
                "active full-HPO parent allocation changed its optimizer namespace"
            )
        normalized = tuple(namespaces)
        if (
            not normalized
            or any(
                not isinstance(item, str) or item not in algorithms
                for item in normalized
            )
            or len(set(normalized)) != len(normalized)
        ):
            raise DiscoveryControllerError(
                "active full-HPO parent allocation has invalid settlement namespaces"
            )
        if allocation.category_path != f"full_hpo/{bundle.recipe_id}":
            raise DiscoveryControllerError(
                "active full-HPO parent allocation changed its budget category"
            )
        return normalized

    def _active_full_hpo_parent(
        self,
        bundle: RecipeBundle,
        algorithms: Sequence[str],
    ) -> tuple[BudgetAllocation, tuple[str, ...]] | None:
        """Return the sole authenticated, unsettled reservation for this recipe."""
        category = f"full_hpo/{bundle.recipe_id}"
        matches = [
            item for item in self.budget.allocations()
            if item.outcome is None
            and item.parent_id is None
            and item.category_path == category
        ]
        if len(matches) > 1:
            raise DiscoveryControllerError(
                "multiple active full-HPO parent allocations exist for one recipe"
            )
        if not matches:
            return None
        allocation = matches[0]
        return allocation, self._validate_full_hpo_parent(
            allocation, bundle, algorithms
        )

    def _validate_full_hpo_failure_parent(
        self,
        failure: Mapping[str, Any],
        *,
        bundle: RecipeBundle,
        algorithm: str,
        allocation: BudgetAllocation,
        settlement_namespaces: Sequence[str],
    ) -> None:
        """Bind a terminal optimizer failure to the reservation it consumes."""
        expected = {
            "parent_allocation_id": allocation.allocation_id,
            "parent_allocation_identity": canonical_hash(dict(allocation.metadata)),
        }
        changed = [
            name for name, value in expected.items() if failure.get(name) != value
        ]
        failure_namespaces = failure.get("settlement_namespaces")
        if (
            isinstance(failure_namespaces, (str, bytes))
            or not isinstance(failure_namespaces, Sequence)
            or tuple(failure_namespaces) != tuple(settlement_namespaces)
        ):
            changed.append("settlement_namespaces")
        if failure.get("algorithm") != algorithm:
            changed.append("algorithm")
        if failure.get("recipe_content_hash") != bundle.content_hash:
            changed.append("recipe_content_hash")
        if changed:
            raise DiscoveryControllerError(
                "full-HPO optimizer failure parent identity changed: "
                + ", ".join(sorted(set(changed)))
            )

    def _settle_completed_full_hpo_parent(
        self,
        bundle: RecipeBundle,
        algorithms: Sequence[str],
        successes: Mapping[str, HPORunResult],
        failures: Mapping[str, Mapping[str, Any]],
    ) -> None:
        """Settle a crash-surviving race parent from authenticated terminal artifacts."""
        active = self._active_full_hpo_parent(bundle, algorithms)
        if active is None:
            return
        allocation, namespaces = active
        completed: list[HPORunResult] = []
        failed_count = 0
        for namespace in namespaces:
            if namespace in successes:
                artifact = self.store.get_artifact(
                    self.problem.problem_id,
                    "hpo_engine_result",
                    self._hpo_engine_artifact_id(
                        "full_hpo", bundle.recipe_id, namespace
                    ),
                )
                if artifact is None:
                    raise DiscoveryControllerError(
                        "active full-HPO parent lacks an authenticated engine result"
                    )
                authenticated = self._validate_hpo_engine_artifact(
                    artifact,
                    bundle=bundle,
                    run_kind="full_hpo",
                    algorithm=namespace,
                    parent_allocation_id=allocation.allocation_id,
                    settlement_namespaces=namespaces,
                )
                if canonical_hash(authenticated.to_dict()) != canonical_hash(
                    successes[namespace].to_dict()
                ):
                    raise DiscoveryControllerError(
                        "active full-HPO parent engine result changed during recovery"
                    )
                completed.append(authenticated)
                continue
            if namespace in failures:
                self._validate_full_hpo_failure_parent(
                    failures[namespace],
                    bundle=bundle,
                    algorithm=namespace,
                    allocation=allocation,
                    settlement_namespaces=namespaces,
                )
                failed_count += 1
                continue
            raise DiscoveryControllerError(
                "active full-HPO parent has a non-terminal optimizer namespace"
            )
        success_fraction = len(completed) / len(namespaces)
        successful_estimate = {
            name: float(value) * success_fraction
            for name, value in allocation.estimate.items()
        }
        actual = self._hpo_actual_many(
            tuple(completed),
            successful_estimate,
            parent_allocation_id=allocation.allocation_id,
        )
        if failed_count:
            failed_fraction = failed_count / len(namespaces)
            actual = {
                name: (
                    value
                    if name == "llm_calls"
                    else value + float(allocation.estimate[name]) * failed_fraction
                )
                for name, value in actual.items()
            }
        self._finish_allocation(
            allocation.allocation_id,
            actual,
            BudgetState.COMPLETED if completed else BudgetState.FAILED,
        )

    def _screening_starts_at_designed_point(self, bundle: RecipeBundle) -> bool:
        """Whether screening measures this recipe as configured before it explores.

        Not when the recipe, as configured, is the baseline that was already
        measured: a recipe that changes no source, uses only publicly
        searchable fields and leaves each at its baseline value has nothing
        new to measure at its stated point. The comparison is with the
        baseline's own compiled configuration, the form a recipe's has.
        """
        chosen = self.config.screening_starts_at_designed_point
        if not (DEFAULT_SCREENING_STARTS_AT_DESIGNED_POINT if chosen is None else chosen):
            return False
        if int(bundle.maturity_level) != int(MaturityLevel.DECLARED_PARAMETER) or bundle.parent_recipe_ids:
            return True
        with self._baseline_resolved_config_lock:
            # Recipes of a wave screen side by side; the baseline is compiled once.
            if self._baseline_resolved_config_json is None:
                self._baseline_resolved_config_json = canonical_json(
                    self._baseline_bundle().resolved_base_config
                )
            baseline = self._baseline_resolved_config_json
        return canonical_json(bundle.resolved_base_config) != baseline

    def _screening_handoff(self, bundle: RecipeBundle) -> Mapping[str, Any] | None:
        """Authenticate a faithful exploration initializer, without importing a metric."""
        if not self.config.full_hpo_seed_from_screening:
            return None
        algorithms = self._full_horizon_algorithms(
            bundle, self._full_hpo_optimizer_context(bundle), self.config.optimizer_race,
        ) if self.config.optimizer_race else (
            self._selected_inner_optimizer(
                bundle, self._full_hpo_optimizer_context(bundle), self.config.inner_optimizer,
            ),
        )
        if not any(algorithm in {"bayesian", "bfbo"} for algorithm in algorithms):
            return None
        if bundle.content_hash in self._screening_handoff_cache:
            return self._screening_handoff_cache[bundle.content_hash]
        raw = self.store.get_artifact(self.problem.problem_id, "micro_hpo", bundle.recipe_id)
        if raw is None:
            # Direct bridge/controller integrations can legitimately have no
            # prior screening run. Never invent an initializer in that case.
            return None
        digest = canonical_hash(raw)
        with self.store._connection() as connection:
            stage = connection.execute(
                "SELECT state, output_hash FROM stage_claims "
                "WHERE problem_id = ? AND stage = 'micro_hpo' AND scope_id = ?",
                (self.problem.problem_id, bundle.recipe_id),
            ).fetchone()
        if stage is None or stage["state"] != "completed" or stage["output_hash"] != digest:
            raise DiscoveryControllerError("screening initializer lacks its completed micro-HPO stage")
        result = self._load_authenticated_engine_result(
            bundle, run_kind="micro_hpo", algorithm=raw["algorithm"],
            expected_output_hash=digest,
        )
        if result is None:
            raise DiscoveryControllerError("screening initializer lacks its authenticated engine result")
        eligible = tuple(
            trial for trial in result.trials
            if trial.get("faithful") is True and trial.get("status") == "success"
        )
        trial = self._select_hpo_trial(eligible)
        recommendation = trial.get("recommendation")
        if not isinstance(recommendation, Mapping) or set(recommendation) != {
            parameter.name for parameter in bundle.recipe_search_space
        }:
            raise DiscoveryControllerError("screening initializer search parameters changed")
        configuration = materialize_recipe_recommendation(bundle, recommendation)
        if canonical_hash(configuration) != canonical_hash(trial.get("configuration")):
            raise DiscoveryControllerError("screening initializer differs from its measured configuration")
        handoff = {
            "policy": "faithful_screening_first_recommendation_v1",
            "recipe_id": bundle.recipe_id,
            "recipe_content_hash": bundle.content_hash,
            "source_run_kind": "micro_hpo",
            "source_result_hash": digest,
            "source_trial_hash": canonical_hash(trial),
            "source_execution_id": trial["execution_id"],
            "recommendation": dict(recommendation),
            "supported_algorithms": ["bayesian", "bfbo"],
            "metric_reused": False,
            "checkpoint_reused": False,
            "counts_toward_full_hpo_trial_limit": True,
        }
        self._screening_handoff_cache[bundle.content_hash] = handoff
        return handoff

    def _full_hpo_initialization_options(
        self, bundle: RecipeBundle, algorithm: str,
    ) -> Mapping[str, Any]:
        """Use only an explicitly supported existing optimizer initialization path."""
        repair = self._full_hpo_repair_target(bundle)
        if repair is not None:
            if algorithm != repair.algorithm:
                raise DiscoveryControllerError("execution repair cannot switch the original inner optimizer")
            return {"initial_recommendation": repair.recommendation}
        if algorithm not in {"bayesian", "bfbo"}:
            return {}
        handoff = self._screening_handoff(bundle)
        return {} if handoff is None else {"initial_recommendation": handoff["recommendation"]}

    def _full_hpo_repair_target(self, bundle):
        policy = self.execution_revision.policy if self.execution_revision is not None else None
        if policy is None or policy.repair is None:
            return None
        return next((target for target in policy.repair.targets if target.recipe_id == bundle.recipe_id), None)

    def _full_hpo_trial_limit(self, bundle):
        if self._full_hpo_repair_target(bundle) is not None:
            return 1
        return self._full_horizon_trial_limit(
            bundle,
            self._inner_optimizer_context(bundle, maximum_trials=self.config.full_hpo_trials),
            self.config.optimizer_race or self.config.inner_optimizer,
            self.config.full_hpo_trials,
        )

    def _full_hpo_identity(self, identity):
        """An explicit successor cannot overwrite an earlier completed stage/artifact."""
        if self.execution_revision is not None and self.execution_revision.policy.repair is not None:
            return identity + "@execution-revision-" + self.execution_revision.revision
        return identity

    def _full_hpo_stage_input(self, bundle: RecipeBundle) -> Mapping[str, Any]:
        """Bind full HPO and later selected-context checks to the same frozen handoff."""
        payload = {
            "bundle": bundle.content_hash,
            "trials": self._full_hpo_trial_limit(bundle),
            "optimizer": self.config.inner_optimizer,
            "optimizer_race": self.config.optimizer_race,
        }
        handoff = self._screening_handoff(bundle)
        if handoff is not None:
            payload["screening_handoff_hash"] = canonical_hash(handoff)
        repair = self._full_hpo_repair_target(bundle)
        if repair is not None:
            payload["execution_repair_hash"] = canonical_hash(repair)
        return payload

    def _full_hpo(self, bundle: RecipeBundle, *, resume: bool) -> HPORunResult:
        if self.trial_evaluator is None:
            raise DiscoveryControllerError("full HPO requires a trusted trial evaluator")
        try:
            authenticate_dependency_environment(bundle)
        except DependencyResolutionError as exc:
            raise DiscoveryControllerError(
                f"recipe dependency environment failed authentication: {exc}"
            ) from exc
        lease = self._acquire_stage(
            "full_hpo", self._full_hpo_identity(bundle.recipe_id),
            self._full_hpo_stage_input(bundle),
        )
        handoff = self._screening_handoff(bundle)
        if handoff is not None:
            self.store.put_artifact(
                self.problem.problem_id, "full_hpo_screening_handoff", bundle.recipe_id, handoff,
            )
        optimizer_context = self._full_hpo_optimizer_context(bundle)
        repair = self._full_hpo_repair_target(bundle)
        if repair is not None:
            algorithms = (repair.algorithm,)
        elif self.config.optimizer_race:
            algorithms = self._full_horizon_algorithms(bundle, optimizer_context, tuple(dict.fromkeys(
                self.bridge.selector.validate_explicit(item)
                for item in self.config.optimizer_race
            )))
        else:
            algorithms = (self._selected_inner_optimizer(
                bundle, optimizer_context, self.config.inner_optimizer
            ),)
        algorithm_leases: dict[str, _StageLease] = {}
        cached_by_algorithm: dict[str, HPORunResult] = {}
        failures_by_algorithm: dict[str, Mapping[str, Any]] = {}
        allocation_id: str | None = None
        estimate: Mapping[str, float] | None = None
        try:
            for algorithm in algorithms:
                algorithm_lease = self._acquire_stage(
                    "full_hpo_algorithm",
                    self._full_hpo_identity(f"{bundle.recipe_id}:{algorithm}"),
                    {
                        "bundle": bundle.content_hash,
                        "trials": self._full_hpo_trial_limit(bundle),
                        "algorithm": algorithm,
                    },
                )
                algorithm_leases[algorithm] = algorithm_lease
                if algorithm_lease.completed_before_claim:
                    if not resume and not lease.completed_before_claim:
                        raise DiscoveryControllerError(
                            f"full-HPO algorithm {algorithm} already completed; use resume"
                        )
                    failure = self._load_full_hpo_algorithm_failure(
                        bundle,
                        algorithm,
                        expected_output_hash=algorithm_lease.completed_output_hash,
                    )
                    if failure is not None:
                        failures_by_algorithm[algorithm] = failure
                        continue
                    cached = self._load_completed_full_hpo(
                        bundle,
                        algorithm=algorithm,
                        optimizer_context=optimizer_context,
                        expected_output_hash=algorithm_lease.completed_output_hash,
                    )
                    if cached is None:
                        raise DiscoveryControllerError(
                            f"full-HPO algorithm stage {algorithm} is complete but its "
                            "authenticated result cache is missing"
                        )
                    cached_by_algorithm[algorithm] = cached
                elif resume:
                    # A lifecycle-authenticated engine completion may precede
                    # publication of the file and stage completion.  Adopt
                    # only that immutable artifact; a bare file is rejected.
                    cached = self._load_completed_full_hpo(
                        bundle,
                        algorithm=algorithm,
                        optimizer_context=optimizer_context,
                        expected_output_hash=None,
                    )
                    if cached is not None:
                        algorithm_lease.complete(canonical_hash(cached.to_dict()))
                        cached_by_algorithm[algorithm] = cached

            missing_algorithms = tuple(
                algorithm for algorithm in algorithms
                if algorithm not in cached_by_algorithm
                and algorithm not in failures_by_algorithm
            )
            if not missing_algorithms:
                self._settle_completed_full_hpo_parent(
                    bundle,
                    algorithms,
                    cached_by_algorithm,
                    failures_by_algorithm,
                )
                if not cached_by_algorithm:
                    failures = "; ".join(
                        f"{algorithm}: {failure['exact_failure']}"
                        for algorithm, failure in sorted(failures_by_algorithm.items())
                    )
                    raise DiscoveryControllerError(
                        "every full-HPO optimizer failed terminally: " + failures
                    )
                race_results = tuple(
                    cached_by_algorithm[item]
                    for item in algorithms
                    if item in cached_by_algorithm
                )
                # These are authenticated completed measurements, even if no
                # optimizer satisfies the final promotion policy. Persist them
                # before selection; the experiment store deduplicates replay.
                for race_result in race_results:
                    self._record_hpo_results(race_result, bundle, phase="full_hpo")
                result = self._race_winner(race_results)
                self._require_eligible_full_hpo(
                    result, expected_recipe_id=bundle.recipe_id
                )
                completion_hash = self._full_hpo_completion_hash(
                    result, race_results, failures_by_algorithm.values()
                )
                if (
                    lease.completed_output_hash is not None
                    and completion_hash != lease.completed_output_hash
                ):
                    raise DiscoveryControllerError(
                        "completed optimizer-race payload disagrees with its durable "
                        "stage output hash"
                    )
                self._persist_full_hpo_result(
                    bundle, result, race_results, failures_by_algorithm.values()
                )
                lease.complete(completion_hash)
                return result
            if lease.completed_before_claim:
                raise DiscoveryControllerError(
                    f"full-HPO stage for {bundle.recipe_id} is complete but its "
                    "authenticated result cache is incomplete"
                )

            active_parent = self._active_full_hpo_parent(bundle, algorithms)
            if active_parent is not None:
                if not resume:
                    raise DiscoveryControllerError(
                        "full-HPO has an active parent allocation; use resume"
                    )
                allocation, settlement_namespaces = active_parent
                if any(item not in settlement_namespaces for item in missing_algorithms):
                    raise DiscoveryControllerError(
                        "active full-HPO parent does not cover every missing optimizer"
                    )
                allocation_id = allocation.allocation_id
                estimate = dict(allocation.estimate)
            else:
                settlement_namespaces = missing_algorithms
                estimate = self._estimate(
                    "full_hpo", profile=bundle.resource_profile,
                    multiplier=float(
                        self._full_hpo_trial_limit(bundle) * len(settlement_namespaces)
                    ),
                )
                allocation_id = self._next_allocation_id(
                    f"full-hpo-{bundle.recipe_id}"
                )
                parent_metadata = self._full_hpo_parent_metadata(
                    bundle, algorithms, settlement_namespaces
                )
                self._begin_allocation(
                    allocation_id,
                    f"full_hpo/{bundle.recipe_id}",
                    estimate,
                    job_count=0,
                    metadata=parent_metadata,
                )
            new_results: list[HPORunResult] = []
            for algorithm in missing_algorithms:
                try:
                    algorithm_result = self.bridge.run_full_hpo(
                        bundle, self.trial_evaluator,
                        maximum_trials=self._full_hpo_trial_limit(bundle),
                        algorithm=algorithm,
                        resume=resume,
                        optimizer_context=optimizer_context,
                        trial_lifecycle=_BudgetedTrialLifecycle(
                            self,
                            phase="full_hpo",
                            parent_allocation_id=allocation_id,
                            run_namespace=algorithm,
                            settlement_namespaces=settlement_namespaces,
                        ),
                        trial_selector=self._select_full_hpo_trial,
                        **self._full_hpo_initialization_options(bundle, algorithm),
                    )
                except (
                    BudgetExceededError,
                    RetryableTrialError,
                    ExecutionControlPlaneError,
                    RetryableLLMControlPlaneError,
                ):
                    raise
                except Exception as exc:
                    committed_engine = self.store.get_artifact(
                        self.problem.problem_id,
                        "hpo_engine_result",
                        self._hpo_engine_artifact_id(
                            "full_hpo", bundle.recipe_id, algorithm
                        ),
                    )
                    if committed_engine is not None:
                        # ``after_run`` durably records the completed engine
                        # and reconciles its budget before the bridge publishes
                        # the file cache.  An exception after that boundary is
                        # a controller/storage interruption, not evidence that
                        # the optimizer failed scientifically.  Propagate it so
                        # resume reconstructs the authenticated cache without a
                        # duplicate trial or a false negative ledger entry.
                        self._validate_hpo_engine_artifact(
                            committed_engine,
                            bundle=bundle,
                            run_kind="full_hpo",
                            algorithm=algorithm,
                        )
                        raise
                    failure = {
                        "recipe_id": bundle.recipe_id,
                        "recipe_content_hash": bundle.content_hash,
                        "algorithm": algorithm,
                        "stage": "full_hpo_algorithm",
                        "parent_allocation_id": allocation_id,
                        "parent_allocation_identity": canonical_hash(
                            dict(self.budget.get(allocation_id).metadata)
                        ),
                        "settlement_namespaces": list(settlement_namespaces),
                        "exact_failure": sanitize_persisted_diagnostic(
                            f"{type(exc).__name__}: {exc}"
                        ),
                    }
                    self.store.put_artifact(
                        self.problem.problem_id,
                        "full_hpo_algorithm_failure",
                        self._full_hpo_identity(f"{bundle.recipe_id}:{algorithm}"),
                        failure,
                    )
                    algorithm_leases[algorithm].complete(canonical_hash(failure))
                    failures_by_algorithm[algorithm] = failure
                    continue
                algorithm_leases[algorithm].complete(
                    canonical_hash(algorithm_result.to_dict())
                )
                new_results.append(algorithm_result)
            all_results = {**cached_by_algorithm, **{
                item.algorithm: item for item in new_results
            }}
            race_results = tuple(
                all_results[item] for item in algorithms if item in all_results
            )
            if not race_results:
                self._settle_completed_full_hpo_parent(
                    bundle,
                    algorithms,
                    all_results,
                    failures_by_algorithm,
                )
                failures = "; ".join(
                    f"{algorithm}: {failure['exact_failure']}"
                    for algorithm, failure in sorted(failures_by_algorithm.items())
                )
                raise DiscoveryControllerError(
                    "every full-HPO optimizer failed terminally: " + failures
                )
            # A failed race must not erase the measurements that explain its
            # rejection. This does not publish a winner or relax eligibility.
            for race_result in race_results:
                self._record_hpo_results(race_result, bundle, phase="full_hpo")
            result = self._race_winner(race_results)
            self._require_eligible_full_hpo(result, expected_recipe_id=bundle.recipe_id)
            self._settle_completed_full_hpo_parent(
                bundle,
                algorithms,
                all_results,
                failures_by_algorithm,
            )
            self._persist_full_hpo_result(
                bundle, result, race_results, failures_by_algorithm.values()
            )
            lease.complete(self._full_hpo_completion_hash(
                result, race_results, failures_by_algorithm.values()
            ))
            return result
        except RetryableLLMControlPlaneError as exc:
            for algorithm_lease in algorithm_leases.values():
                algorithm_lease.fail(f"{type(exc).__name__}: {exc}")
            lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        except (RetryableTrialError, ExecutionControlPlaneError) as exc:
            try:
                if (
                    not self.scheduler_managed_execution
                    and allocation_id is not None
                    and estimate is not None
                ):
                    self._fail_allocation_if_started(allocation_id, estimate)
            finally:
                for algorithm_lease in algorithm_leases.values():
                    algorithm_lease.fail(f"{type(exc).__name__}: {exc}")
                lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        except Exception as exc:
            try:
                if allocation_id is not None and estimate is not None:
                    self._fail_allocation_if_started(allocation_id, estimate)
            finally:
                for algorithm_lease in algorithm_leases.values():
                    algorithm_lease.fail(f"{type(exc).__name__}: {exc}")
                lease.fail(f"{type(exc).__name__}: {exc}")
            raise

    def _requires_full_horizon(self, bundle: RecipeBundle) -> bool:
        """Return whether the recipe must be judged only at its full horizon.

        An optimizer that ranks trials at a shortened horizon assumes that an
        early ranking predicts the final one. That assumption is known to fail
        for a recipe whose proposal registered a temporary loss before
        recovery, and it is untested for any recipe run to explore a mechanism
        or to challenge an assumption: nobody knows the shape of its
        trajectory, which is part of what the experiment measures. Both are
        therefore searched with full-length trials only. A recipe that
        addresses an observed failure and predicts no temporary loss keeps the
        configured optimizer.
        """
        # A recipe that searches the trainer's own fidelity parameter can only
        # be run by a promotion optimizer; it keeps the configured one.
        fidelity = getattr(getattr(self, "trial_evaluator", None), "fidelity_parameter", None)
        if fidelity is not None and any(
            parameter.name == fidelity for parameter in bundle.recipe_search_space
        ):
            return False
        # A refinement or composition inherits the need from its parents: the
        # mechanism whose trajectory is unknown is still inside it.
        pending, seen = [bundle.recipe_id], set()
        while pending and len(seen) < 64:
            recipe_id = pending.pop()
            if recipe_id in seen:
                continue
            seen.add(recipe_id)
            proposal = self.store.get_recipe_proposal(self.problem.problem_id, recipe_id)
            if proposal is None:
                continue
            if (effective_research_intent(proposal.research_intent).is_exploratory
                    or proposal.predicted_effect is not None
                    and proposal.predicted_effect.transient_degradation_expected):
                return True
            pending.extend(proposal.parent_recipe_ids)
        return False

    def _full_horizon_trial_limit(
        self,
        bundle: RecipeBundle,
        context: InnerOptimizerContext,
        configured: str | Sequence[str],
        trials: int,
    ) -> int:
        """Bound the cost of judging a recipe at its full horizon.

        A promotion optimizer spends most of its executions on shortened runs,
        so giving the same number of full-length runs would multiply the cost
        of the recipe. When the phase would have used a promotion optimizer
        and this recipe is moved to full-length trials, it receives a fraction
        of the phase's trial cap instead (never fewer than three trials, never
        more than the cap). Phases that already use full-length trials are
        unaffected.
        """
        if not self._requires_full_horizon(bundle):
            return trials
        selector = self.bridge.selector
        names = (configured,) if isinstance(configured, str) else tuple(configured)
        unforced = [
            selector.select(bundle.recipe_search_space, context) if name == "auto"
            else selector.validate_explicit(name)
            for name in names
        ]
        if any(name not in selector.PROMOTION_ALGORITHMS for name in unforced):
            # The phase, or one optimizer of its race, already runs full-length
            # trials; this recipe simply uses that one at its normal cap.
            return trials
        fraction = (
            DEFAULT_FULL_HORIZON_TRIAL_FRACTION
            if self.config.full_horizon_trial_fraction is None
            else float(self.config.full_horizon_trial_fraction)
        )
        return min(trials, max(3, math.ceil(fraction * trials)))

    def _full_horizon_algorithms(
        self, bundle: RecipeBundle, context: InnerOptimizerContext, algorithms: Sequence[str],
    ) -> tuple[str, ...]:
        """Remove shortened-horizon optimizers for a recipe that needs the full one."""
        if not self._requires_full_horizon(bundle):
            return tuple(algorithms)
        kept = tuple(
            item for item in algorithms
            if item not in self.bridge.selector.PROMOTION_ALGORITHMS
        )
        return kept or (self.bridge.selector.select(
            bundle.recipe_search_space, replace(context, meaningful_fidelity=False)
        ),)

    def _selected_inner_optimizer(
        self,
        bundle: RecipeBundle,
        context: InnerOptimizerContext,
        configured: str,
    ) -> str:
        if self._requires_full_horizon(bundle):
            # Applies to an explicit operator choice too: the alternative is to
            # discard the recipe on the interim loss it predicted.
            context = replace(context, meaningful_fidelity=False)
            if (configured != "auto" and self.bridge.selector.validate_explicit(configured)
                    in self.bridge.selector.PROMOTION_ALGORITHMS):
                configured = "auto"
        if configured == "auto":
            return self.bridge.selector.select(bundle.recipe_search_space, context)
        return self.bridge.selector.validate_explicit(configured)

    def _select_hpo_trial(
        self, trials: tuple[Mapping[str, Any], ...]
    ) -> Mapping[str, Any]:
        """Select one faithful trial under the configured Discovery objective.

        Existing optimizers remain responsible for generating trials.  This
        deterministic policy layer prevents their primary-only summaries from
        overriding Discovery's scalar, constrained, lexicographic, or Pareto
        contract.
        """
        candidates: list[SelectionCandidate] = []
        by_id: dict[str, Mapping[str, Any]] = {}
        for index, trial in enumerate(trials):
            metrics = trial.get("metrics")
            resources = trial.get("resource_usage")
            provenance = trial.get("resource_provenance")
            if not isinstance(metrics, Mapping):
                continue
            if not isinstance(resources, Mapping) or not isinstance(
                provenance, Mapping
            ):
                continue
            trial_id = (
                f"trial-{index:06d}-"
                f"{canonical_hash(trial)[:16]}"
            )
            by_id[trial_id] = trial
            candidates.append(SelectionCandidate(
                recipe_id=trial_id,
                metrics=metrics,
                resource_usage=ResourceProfile.from_dict(resources),
                resource_provenance=provenance,
                split_purposes=(SplitPurpose.EXPLORATION_VALIDATION,),
                changed_surfaces=(),
                faithful=bool(trial.get("faithful")),
            ))
        if not candidates:
            raise NoEligibleDiscoveryTrialError(
                "HPO produced no typed faithful trial candidates"
            )
        try:
            policy = self._portfolio_policy(
                # Select the best completed point within this recipe even when
                # every recipe-local trial trails the baseline. Those negative
                # measurements must be persisted for the outer promotion
                # policy, which owns improvement thresholds. Supplying the
                # baseline here would erase them as an execution failure.
                baseline_metrics={},
                # Improvement is a recipe-promotion criterion, not a reason
                # to erase all measured trials from an otherwise completed
                # optimizer run. The outer portfolio/ranking stage applies it
                # against the verified comparison baseline.
                minimum_improvement=0.0,
                max_size=1,
            )
            selector = PortfolioSelector(policy)
            ranked = selector.rank(candidates)
        except PortfolioError as exc:
            raise DiscoveryControllerError(
                f"HPO objective policy is not evaluable: {exc}"
            ) from exc
        if not ranked:
            rejected = selector.select(candidates).rejected
            reasons = sorted({reason for values in rejected.values() for reason in values})
            raise NoEligibleDiscoveryTrialError(
                "no faithful HPO trial satisfies the configured objective and constraints: "
                + "; ".join(reasons)[:4096]
            )
        return by_id[ranked[0]]

    def _select_full_hpo_trial(self, trials):
        """Retain old measurements without selecting them as revised runs."""
        if self.execution_revision is not None:
            runtime = self.execution_revision
            trials = tuple(trial for trial in trials if any(
                trial.get("execution_evidence", {}).get("logical_recipe_bundle_sha256") == route.original.content_hash
                and runtime.authenticate_trial(name, trial)
                for name, route in runtime.routes.items() if name != "baseline"))
        return self._select_hpo_trial(trials)

    def _completed_hpo_result_exists(
        self,
        bundle: RecipeBundle,
        *,
        run_kind: str,
        algorithm: str,
        expected_output_hash: str | None,
    ) -> bool:
        """Recognize only a terminal result at the exact existing-engine path."""
        path = (
            self.bridge.state_directory(bundle.recipe_id, run_kind, algorithm)
            / "discovery_hpo_result.json"
        )
        if path.is_symlink() or not path.is_file():
            return False
        if expected_output_hash is None:
            raise DiscoveryControllerError(
                f"persisted {run_kind} result for {algorithm} is not authenticated "
                "by a completed durable stage"
            )
        payload = self._read_authenticated_json(
            path,
            expected_hash=expected_output_hash,
            description=f"persisted {run_kind} result for {algorithm}",
        )
        expected = {
            "recipe_id": bundle.recipe_id,
            "algorithm": algorithm,
            "run_kind": run_kind,
            "completed": True,
        }
        changed = [name for name, value in expected.items() if payload.get(name) != value]
        if changed:
            raise DiscoveryControllerError(
                f"persisted {run_kind} result identity is incomplete or changed: "
                + ", ".join(changed)
            )
        return True

    def _hpo_engine_artifact_id(
        self, run_kind: str, recipe_id: str, algorithm: str
    ) -> str:
        identity = f"{run_kind}:{recipe_id}:{algorithm}"
        return self._full_hpo_identity(identity) if run_kind == "full_hpo" else identity

    def _commit_hpo_engine_result(
        self,
        bundle: RecipeBundle,
        result: HPORunResult,
        *,
        phase: str,
        parent_allocation_id: str,
        run_namespace: str,
        settlement_namespaces: Sequence[str],
    ) -> None:
        """Authenticate an engine result and settle its parent before publication."""
        expected_run_kind = "micro_hpo" if phase in {"micro_hpo", "composition"} else phase
        if (
            result.recipe_id != bundle.recipe_id
            or result.algorithm != run_namespace
            or result.run_kind != expected_run_kind
            or not result.completed
        ):
            raise DiscoveryControllerError(
                "HPO engine completion identity disagrees with its budget lifecycle"
            )
        namespaces = tuple(dict.fromkeys(settlement_namespaces))
        if not namespaces or run_namespace not in namespaces:
            raise DiscoveryControllerError(
                "HPO engine completion has an invalid settlement namespace set"
            )
        self._authenticate_selected_checkpoint_if_present(result)
        result_payload = result.to_dict()
        artifact = {
            "version": 1,
            "problem_fingerprint": self.problem.canonical_fingerprint,
            "recipe_id": bundle.recipe_id,
            "recipe_content_hash": bundle.content_hash,
            "run_kind": result.run_kind,
            "algorithm": result.algorithm,
            "phase": phase,
            "parent_allocation_id": parent_allocation_id,
            "settlement_namespaces": namespaces,
            "result_hash": canonical_hash(result_payload),
            "result": result_payload,
        }
        if result.run_kind == "full_hpo" and self._full_hpo_repair_target(bundle) is not None:
            artifact["execution_revision"] = self.execution_revision.revision
        self.store.put_artifact(
            self.problem.problem_id,
            "hpo_engine_result",
            self._hpo_engine_artifact_id(
                result.run_kind, bundle.recipe_id, result.algorithm
            ),
            artifact,
        )

        completed: list[HPORunResult] = []
        for namespace in namespaces:
            stored = self.store.get_artifact(
                self.problem.problem_id,
                "hpo_engine_result",
                self._hpo_engine_artifact_id(
                    result.run_kind, bundle.recipe_id, namespace
                ),
            )
            if stored is None:
                return
            completed.append(
                self._validate_hpo_engine_artifact(
                    stored,
                    bundle=bundle,
                    run_kind=result.run_kind,
                    algorithm=namespace,
                    parent_allocation_id=parent_allocation_id,
                    settlement_namespaces=namespaces,
                )
            )
        allocation = self.budget.get(parent_allocation_id)
        actual = self._hpo_actual_many(
            tuple(completed),
            allocation.estimate,
            parent_allocation_id=parent_allocation_id,
        )
        self._finish_allocation(
            parent_allocation_id, actual, BudgetState.COMPLETED
        )

    def _validate_hpo_engine_artifact(
        self,
        artifact: Mapping[str, Any],
        *,
        bundle: RecipeBundle,
        run_kind: str,
        algorithm: str,
        parent_allocation_id: str | None = None,
        settlement_namespaces: Sequence[str] | None = None,
    ) -> HPORunResult:
        expected = {
            "version": 1,
            "problem_fingerprint": self.problem.canonical_fingerprint,
            "recipe_id": bundle.recipe_id,
            "recipe_content_hash": bundle.content_hash,
            "run_kind": run_kind,
            "algorithm": algorithm,
        }
        if run_kind == "full_hpo" and self._full_hpo_repair_target(bundle) is not None:
            expected["execution_revision"] = self.execution_revision.revision
        if parent_allocation_id is not None:
            expected["parent_allocation_id"] = parent_allocation_id
        changed = [
            name for name, value in expected.items()
            if artifact.get(name) != value
        ]
        if changed:
            raise DiscoveryControllerError(
                "HPO engine result artifact identity changed: " + ", ".join(changed)
            )
        if settlement_namespaces is not None and tuple(
            artifact.get("settlement_namespaces", ())
        ) != tuple(settlement_namespaces):
            raise DiscoveryControllerError(
                "HPO engine result settlement namespace changed"
            )
        raw_result = artifact.get("result")
        if not isinstance(raw_result, Mapping):
            raise DiscoveryControllerError("HPO engine result artifact is malformed")
        result_hash = artifact.get("result_hash")
        if not isinstance(result_hash, str) or canonical_hash(raw_result) != result_hash:
            raise DiscoveryControllerError(
                "HPO engine result artifact content hash changed"
            )
        result = self._hpo_result_from_dict(raw_result)
        expected_workspace = str(
            self.bridge.state_directory(bundle.recipe_id, run_kind, algorithm)
        )
        if (
            result.recipe_id != bundle.recipe_id
            or result.algorithm != algorithm
            or result.run_kind != run_kind
            or result.workspace != expected_workspace
            or not result.completed
        ):
            raise DiscoveryControllerError(
                "HPO engine result artifact payload has a changed execution identity"
            )
        self._authenticate_selected_checkpoint_if_present(result)
        return result

    def _load_authenticated_engine_result(
        self,
        bundle: RecipeBundle,
        *,
        run_kind: str,
        algorithm: str,
        expected_output_hash: str | None,
    ) -> HPORunResult | None:
        artifact = self.store.get_artifact(
            self.problem.problem_id,
            "hpo_engine_result",
            self._hpo_engine_artifact_id(run_kind, bundle.recipe_id, algorithm),
        )
        if artifact is None:
            return None
        parent_allocation_id = artifact.get("parent_allocation_id")
        if isinstance(parent_allocation_id, str) and self.store.get_artifact(
            self.problem.problem_id, "budget_overrun", parent_allocation_id
        ) is not None:
            raise BudgetExceededError(
                f"authenticated {run_kind} engine result exceeded its approved budget"
            )
        result = self._validate_hpo_engine_artifact(
            artifact,
            bundle=bundle,
            run_kind=run_kind,
            algorithm=algorithm,
        )
        result_hash = canonical_hash(result.to_dict())
        if expected_output_hash is not None and result_hash != expected_output_hash:
            raise DiscoveryControllerError(
                f"completed {run_kind} stage disagrees with its engine-result artifact"
            )
        path = (
            self.bridge.state_directory(bundle.recipe_id, run_kind, algorithm)
            / "discovery_hpo_result.json"
        )
        if path.exists() or path.is_symlink():
            self._read_authenticated_json(
                path,
                expected_hash=result_hash,
                description=f"persisted {run_kind} result for {algorithm}",
            )
        else:
            self._write_json(path, result.to_dict())
        return result

    def _load_completed_micro_hpo(
        self,
        bundle: RecipeBundle,
        *,
        algorithm: str,
        optimizer_context: InnerOptimizerContext,
        expected_output_hash: str | None,
        maximum_trials: int,
        trusted_compute_hours_per_trial: float,
    ) -> HPORunResult | None:
        authenticated = self._load_authenticated_engine_result(
            bundle,
            run_kind="micro_hpo",
            algorithm=algorithm,
            expected_output_hash=expected_output_hash,
        )
        if authenticated is not None:
            return authenticated
        if not self._completed_hpo_result_exists(
            bundle,
            run_kind="micro_hpo",
            algorithm=algorithm,
            expected_output_hash=expected_output_hash,
        ):
            return None
        try:
            result = self.bridge.run_micro_hpo(
                bundle,
                self.trial_evaluator,
                maximum_gpu_hours=(
                    trusted_compute_hours_per_trial * maximum_trials
                ),
                maximum_trials=maximum_trials,
                algorithm=algorithm,
                faithful_trial_index=0,
                resume=True,
                optimizer_context=optimizer_context,
                trial_lifecycle=_NoLaunchTrialLifecycle(),
                trial_selector=self._select_hpo_trial,
                trusted_compute_hours_per_trial=(
                    trusted_compute_hours_per_trial
                ),
                start_at_designed_point=self._screening_starts_at_designed_point(bundle),
            )
        except _UnexpectedCachedHPOExecution as exc:
            raise DiscoveryControllerError(
                "completed micro-HPO result disagrees with optimizer state"
            ) from exc
        if canonical_hash(result.to_dict()) != expected_output_hash:
            raise DiscoveryControllerError(
                "completed micro-HPO result changed while it was being authenticated"
            )
        return result

    def _load_completed_full_hpo(
        self,
        bundle: RecipeBundle,
        *,
        algorithm: str,
        optimizer_context: InnerOptimizerContext,
        expected_output_hash: str | None,
    ) -> HPORunResult | None:
        authenticated = self._load_authenticated_engine_result(
            bundle,
            run_kind="full_hpo",
            algorithm=algorithm,
            expected_output_hash=expected_output_hash,
        )
        if authenticated is not None:
            return authenticated
        if not self._completed_hpo_result_exists(
            bundle,
            run_kind="full_hpo",
            algorithm=algorithm,
            expected_output_hash=expected_output_hash,
        ):
            return None
        try:
            result = self.bridge.run_full_hpo(
                bundle,
                self.trial_evaluator,
                maximum_trials=self._full_hpo_trial_limit(bundle),
                algorithm=algorithm,
                resume=True,
                optimizer_context=optimizer_context,
                trial_lifecycle=_NoLaunchTrialLifecycle(),
                trial_selector=self._select_full_hpo_trial,
                **self._full_hpo_initialization_options(bundle, algorithm),
            )
        except _UnexpectedCachedHPOExecution as exc:
            raise DiscoveryControllerError(
                "completed full-HPO result disagrees with optimizer state"
            ) from exc
        if canonical_hash(result.to_dict()) != expected_output_hash:
            raise DiscoveryControllerError(
                "completed full-HPO result changed while it was being authenticated"
            )
        return result

    def _load_full_hpo_algorithm_failure(
        self,
        bundle: RecipeBundle,
        algorithm: str,
        *,
        expected_output_hash: str,
    ) -> Mapping[str, Any] | None:
        """Authenticate one terminal optimizer failure retained by a race."""
        failure = self.store.get_artifact(
            self.problem.problem_id,
            "full_hpo_algorithm_failure",
            self._full_hpo_identity(f"{bundle.recipe_id}:{algorithm}"),
        )
        if failure is None:
            return None
        expected = {
            "recipe_id": bundle.recipe_id,
            "recipe_content_hash": bundle.content_hash,
            "algorithm": algorithm,
            "stage": "full_hpo_algorithm",
        }
        changed = [
            name for name, value in expected.items() if failure.get(name) != value
        ]
        exact_failure = failure.get("exact_failure")
        if changed or not isinstance(exact_failure, str) or not exact_failure.strip():
            raise DiscoveryControllerError(
                "persisted full-HPO optimizer failure has a changed identity"
            )
        if canonical_hash(failure) != expected_output_hash:
            raise DiscoveryControllerError(
                "completed full-HPO optimizer failure changed after persistence"
            )
        return failure

    def _persist_full_hpo_result(
        self,
        bundle: RecipeBundle,
        result: HPORunResult,
        race_results: Sequence[HPORunResult],
        algorithm_failures: Iterable[Mapping[str, Any]] = (),
    ) -> None:
        self._authenticate_selected_checkpoint_if_present(result)
        for race_result in race_results:
            self._authenticate_selected_checkpoint_if_present(race_result)
        payload = self._full_hpo_payload(
            result, race_results, algorithm_failures
        )
        self.store.put_artifact(
            self.problem.problem_id,
            "full_hpo",
            self._full_hpo_identity(bundle.recipe_id),
            payload,
        )
        for race_result in race_results:
            self._record_hpo_results(race_result, bundle, phase="full_hpo")

    @staticmethod
    def _full_hpo_payload(
        result: HPORunResult,
        race_results: Sequence[HPORunResult],
        algorithm_failures: Iterable[Mapping[str, Any]] = (),
    ) -> Mapping[str, Any]:
        payload = {
            "winner": result.to_dict(),
            "optimizer_race": [item.to_dict() for item in race_results],
        }
        failures = sorted(
            (dict(item) for item in algorithm_failures),
            key=lambda item: str(item.get("algorithm", "")),
        )
        if failures:
            payload["optimizer_failures"] = failures
        return payload

    @classmethod
    def _full_hpo_completion_hash(
        cls,
        result: HPORunResult,
        race_results: Sequence[HPORunResult],
        algorithm_failures: Iterable[Mapping[str, Any]] = (),
    ) -> str:
        return canonical_hash(
            cls._full_hpo_payload(result, race_results, algorithm_failures)
        )

    def _research_optimization_policy(self) -> ResearchOptimizationPolicy:
        """Report trusted configured policy, not admission for an unknown recipe."""
        spec = self.adapter.spec
        evaluator_path = getattr(self.trial_evaluator, "fidelity_parameter", None)
        declared_paths = spec.training_budget_config_paths
        if evaluator_path is not None and (
            not isinstance(evaluator_path, str) or evaluator_path not in declared_paths.values()
        ):
            raise DiscoveryControllerError("research optimizer fidelity path is not adapter-declared")
        return ResearchOptimizationPolicy(
            adapter_fingerprint=spec.canonical_fingerprint,
            micro_hpo=OptimizerPhasePolicy(self.config.inner_optimizer, self.config.micro_hpo_trials),
            full_hpo=OptimizerPhasePolicy(
                self.config.inner_optimizer, self.config.full_hpo_trials, self.config.optimizer_race,
            ),
            training_budget_config_paths=declared_paths,
            fidelity_parameter=evaluator_path,
            promotion_aware_evaluator=callable(getattr(self.trial_evaluator, "evaluate_recommendation", None)),
            checkpoint_save_reload_declared=bool(
                spec.capabilities.checkpoint_save_reload and spec.checkpoint_policy.supports_save_reload
            ),
            full_state_resume_declared=bool(
                spec.capabilities.full_state_resume and spec.checkpoint_policy.supports_full_state_resume
            ),
            resume_command_declared=bool(spec.checkpoint_policy.resume_argv),
            baseline_checkpoint_contract_verified=self._research_baseline_checkpoint_verified(),
        )

    def _research_baseline_checkpoint_verified(self) -> bool:
        """Read an exact completed baseline gate contract; never infer candidate compatibility."""
        if not self.config.verify_baseline:
            return False
        receipt = self.store.get_artifact(self.problem.problem_id, "baseline_feasibility", "base")
        if receipt is None:
            return False
        self._validate_existing_baseline_attestation()
        with self.store._connection() as connection:
            stage = connection.execute(
                "SELECT state, input_hash, output_hash FROM stage_claims "
                "WHERE problem_id = ? AND stage = 'feasibility_gates' AND scope_id = 'baseline'",
                (self.problem.problem_id,),
            ).fetchone()
        expected_input = canonical_hash({
            "proposal": None, "plan": canonical_hash(self._baseline_plan()),
            "bundle": receipt["bundle_hash"], "evidence": [],
            "feasibility_gate_configuration": self.gate_runner.configuration_fingerprint,
        })
        if stage is None or stage["state"] != "completed" or stage["input_hash"] != expected_input:
            raise DiscoveryControllerError("research baseline checkpoint facts lack their completed gate stage")
        raw = self._read_authenticated_json(
            self.state_root / "gates" / "baseline.json", expected_hash=stage["output_hash"],
            description="research baseline checkpoint gate report",
        )
        report = self._feasibility_report(raw)
        self._validate_baseline_gate_report(report)
        if canonical_hash(report.to_dict()) != canonical_hash(receipt["report"]):
            raise DiscoveryControllerError("research baseline checkpoint facts disagree with their attestation")
        spec = self.adapter.spec
        return bool(
            spec.capabilities.checkpoint_save_reload and spec.checkpoint_policy.supports_save_reload
            and spec.capabilities.full_state_resume and spec.checkpoint_policy.supports_full_state_resume
            and spec.checkpoint_policy.resume_argv
        )

    def _full_hpo_optimizer_context(
        self, bundle: RecipeBundle
    ) -> InnerOptimizerContext:
        return replace(self._inner_optimizer_context(
            bundle, maximum_trials=self._full_hpo_trial_limit(bundle)
        ), metric_noise=self._measured_optimizer_noise(bundle)
        )

    def _inner_optimizer_context(
        self,
        bundle: RecipeBundle,
        *,
        maximum_trials: int,
    ) -> InnerOptimizerContext:
        """Derive one trusted fidelity contract for micro- and full-HPO."""
        declared_paths = set(
            self.adapter.spec.training_budget_config_paths.values()
        )
        evaluator_path = getattr(self.trial_evaluator, "fidelity_parameter", None)
        promotion_aware = callable(
            getattr(self.trial_evaluator, "evaluate_recommendation", None)
        )
        full_state = bool(
            self.adapter.spec.capabilities.full_state_resume
            and bundle.checkpoint_policy.supports_full_state_resume
            and bundle.checkpoint_policy.resume_argv
        )
        meaningful_fidelity = bool(
            promotion_aware
            and isinstance(evaluator_path, str)
            and evaluator_path in declared_paths
            and full_state
        )
        return InnerOptimizerContext(
            meaningful_fidelity=meaningful_fidelity,
            checkpoint_shape_compatible=(
                full_state
                and bundle.checkpoint_shape_effect != CheckpointShapeEffect.UNKNOWN
            ),
            available_parallelism=self.problem.global_compute_budget.max_concurrency,
            maximum_trials=maximum_trials,
        )

    def _measured_optimizer_noise(self, bundle: RecipeBundle) -> float:
        """Use only within-configuration replicated screening noise, if known."""
        results = self.store.list_experiments(
            self.problem.problem_id, recipe_id=bundle.recipe_id,
            phase="micro_hpo", for_selection=True,
        )
        _, variance, _ = screening_statistics(results, self.problem.primary_metric.name)
        value = variance.get(
            f"{self.problem.primary_metric.name}.pooled_within_configuration_variance"
        )
        # Selector's zero means no measured high-noise evidence, not proof of
        # noiselessness; the research packet separately preserves unknownness.
        return math.sqrt(value) if value is not None else 0.0

    # ---------------------------------------------------------- analysis/selection
    def _make_evidence_packet(
        self,
        generation_number: int,
        generation: ResearchGeneration,
        bundles: Mapping[str, RecipeBundle],
        results_by_recipe: Mapping[str, Sequence[ExperimentResult]],
    ) -> tuple[ResearchEvidencePacket, PromotionDecision]:
        if generation.generation_number != generation_number:
            raise DiscoveryControllerError(
                "evidence packet generation does not match its research wave"
            )
        ledger_proposals = tuple(
            proposal
            for proposal in self.store.list_proposals(self.problem.problem_id)
            if proposal.generation_number <= generation_number
        )
        ledger_proposal_ids = {
            proposal.proposal_id for proposal in ledger_proposals
        }
        cumulative_bundles: dict[str, RecipeBundle] = {}
        for recipe_id, bundle in sorted(bundles.items()):
            proposal = self.store.get_recipe_proposal(
                self.problem.problem_id, recipe_id
            )
            if (
                proposal is not None
                and proposal.proposal_id in ledger_proposal_ids
            ):
                cumulative_bundles[recipe_id] = bundle
        stored_experiments = self.store.list_experiments(
            self.problem.problem_id, phase="micro_hpo", for_selection=True
        )
        cumulative_results_by_recipe: dict[str, list[ExperimentResult]] = (
            defaultdict(list)
        )
        for result in stored_experiments:
            if result.recipe_id in cumulative_bundles:
                cumulative_results_by_recipe[result.recipe_id].append(result)
        decision = self._select_portfolio(
            cumulative_bundles, cumulative_results_by_recipe
        )
        proposal_statuses = {
            proposal.proposal_id: proposal.status
            for proposal in ledger_proposals
        }
        implementation_statuses: dict[str, str] = {}
        exact_failures: dict[str, str] = {}
        for proposal in ledger_proposals:
            implementation_statuses[proposal.proposal_id] = (
                proposal.status.value
            )
            if proposal.rejection_reason:
                exact_failures[proposal.proposal_id] = (
                    proposal.rejection_reason
                )
        experiment_results = tuple(
            result for result in stored_experiments
            if result.recipe_id in cumulative_bundles
        )
        faithful_best: dict[str, ExperimentResult] = {}
        for recipe_id, results in cumulative_results_by_recipe.items():
            best = self._policy_best_result(results)
            if best is not None:
                faithful_best[recipe_id] = best
        overall = {
            recipe_id: dict(result.metrics)
            for recipe_id, result in faithful_best.items()
        }
        secondary = {
            recipe_id: {
                metric.name: overall[recipe_id][metric.name]
                for metric in self.problem.secondary_metrics
                if metric.name in overall[recipe_id]
            }
            for recipe_id in overall
        }
        slices = {
            recipe_id: {
                name: dict(values)
                for name, values in result.slice_metrics.items()
            }
            for recipe_id, result in faithful_best.items()
        }
        curves = {
            recipe_id: result.learning_curve
            for recipe_id, result in faithful_best.items()
        }
        analysis = {
            recipe_id: screening_statistics(results, self.problem.primary_metric.name)
            for recipe_id, results in cumulative_results_by_recipe.items()
            if results
        }
        resource_summaries = {
            recipe_id: self._packet_resource_summary(tuple(
                replace(result, **self._research_resource_projection(cumulative_bundles[recipe_id], result))
                for result in results
            ))
            for recipe_id, results in cumulative_results_by_recipe.items()
            if results
        }
        representative_policy = dict(self.config.resolved_objective_policy(self.problem))
        # Packet representatives use the full objective policy with the helper's
        # zero improvement floor; promotion may impose a stricter floor later.
        representative_policy["minimum_improvement"] = 0.0
        analysis_notes = {}
        for recipe_id, (_, _, statistical_note) in analysis.items():
            representative = faithful_best.get(recipe_id)
            representative_note = (
                " No faithful objective-policy-eligible representative is available."
                if representative is None else
                " Metrics, slices and curve represent experiment "
                f"{representative.experiment_id}; objective policy "
                f"{canonical_json(representative_policy)}. "
                "Scalar scores are normalized within this recipe's eligible trials; "
                "policy ties use stable input order then content hash. "
                "This is not necessarily the primary-metric minimum or maximum."
            )
            analysis_notes[recipe_id] = (
                statistical_note + representative_note + " " + resource_summaries[recipe_id][1]
                + " Where authenticated interrupted-training receipts exist, additive costs "
                "include those same-execution attempts via trial_cumulative_cost artifacts. "
                "Raw experiment rows, metrics and budget charges are not rewritten; costs "
                "do not include other fidelity windows or supplied-checkpoint production."
            )
        compatibility = self._record_compatibility(cumulative_bundles)
        remaining = tuple(dict.fromkeys(
            [*exact_failures.values(), *(
                f"Unverified proposal risk ({proposal.proposal_id}; "
                f"status={proposal.status.value}; not an observed outcome): {mode}"
                for proposal in ledger_proposals
                for mode in proposal.likely_failure_modes
                if proposal.status not in {
                    ProposalStatus.SCREENED, ProposalStatus.PROMOTED,
                }
            ), *(
                f"Unresolved research requirement ({requirement.kind.value}): {requirement.question}"
                for record in self._research_hypothesis_history(generation_number + 1)
                if record.has_unresolved_requirements
                for requirement in record.hypothesis.unresolved_requirements
            )]
        ))
        expectation_ledger = self._expectation_ledger(
            cumulative_bundles, faithful_best,
            trial_counts={
                recipe_id: len(self._faithful_successful_results(results))
                for recipe_id, results in cumulative_results_by_recipe.items()
            },
        )
        packet = ResearchEvidencePacket(
            generation_number=generation_number,
            expectation_ledger=expectation_ledger,
            proposal_ids=tuple(proposal_statuses),
            proposal_statuses=proposal_statuses,
            implementation_statuses=implementation_statuses,
            experiment_results=experiment_results,
            exact_failures=exact_failures,
            overall_metrics=overall,
            secondary_metrics=secondary,
            slice_metrics=slices,
            learning_curves=curves,
            recipe_hpo_sensitivity={key: value[0] for key, value in analysis.items()},
            seed_fold_variance={key: value[1] for key, value in analysis.items()},
            analysis_notes=analysis_notes,
            cost_evidence={key: value[0] for key, value in resource_summaries.items()},
            compatibility_findings=compatibility,
            remaining_failure_modes=remaining or ("no unresolved measured failure was reported",),
            pareto_frontier_recipe_ids=decision.pareto_frontier_recipe_ids,
            confidence=None,
            uncertainty=(
                "screening evidence only; confirmation seeds/folds have not yet run"
                if overall else "no viable experiment completed"
            ),
            evidence_record_ids=tuple(sorted(
                self.research_engine.selection_safe_evidence_ids(
                    self.problem,
                    self.store.list_evidence(
                        self.problem.problem_id, for_selection=True
                    ),
                )
                if callable(getattr(
                    self.research_engine, "selection_safe_evidence_ids", None
                ))
                else ()
            )),
        )
        return packet, decision

    def _planned_baseline_noise_replicates(self) -> tuple[int, str | None]:
        """Return how many extra baseline trainings will be run, or why none.

        The measurement needs a baseline that is verified by training (not an
        evaluated checkpoint), an evaluator that can be bound to another seed,
        and controller-managed execution.
        """
        requested = (
            DEFAULT_BASELINE_NOISE_REPLICATES
            if self.config.baseline_noise_replicates is None
            else self.config.baseline_noise_replicates
        )
        if requested == 0:
            return 0, "baseline_noise_replicates is 0"
        if not self.config.verify_baseline or self.baseline_evaluator is None:
            return 0, "the baseline is not verified by training in this campaign"
        if self.problem.known_baseline is not None and self.problem.known_baseline.checkpoint:
            return 0, "the baseline is an evaluated checkpoint; nothing is retrained"
        if not callable(getattr(self.baseline_evaluator, "with_seed", None)) or not callable(
            getattr(self.baseline_evaluator, "evaluate_for_phase", None)
        ):
            return 0, "the baseline evaluator cannot be bound to another seed"
        template = self.adapter.spec.train_command
        if not any("{seed}" in value for value in (
            *template.argv, template.cwd, *template.environment.values(),
        )):
            return 0, (
                "the training command does not take {seed}, so repeated trainings would be "
                "the same run; declare primary_metric_noise_standard_deviation instead"
            )
        if self.scheduler_managed_execution:
            return 0, (
                "repeated baseline trainings are not run under scheduler-managed execution; "
                "declare primary_metric_noise_standard_deviation instead"
            )
        return requested, None

    def _measure_baseline_noise(self) -> None:
        """Train the unchanged baseline again under other seeds.

        Each run is an ordinary accounted baseline training under its own
        stage lease and budget allocation, published as an immutable artifact
        so a resumed or replayed campaign reads the same numbers. A failed or
        unaffordable replicate is not fatal: the campaign continues with fewer
        runs, and with fewer than two baseline runs in total the noise is
        simply unmeasured and no result is treated as a lead.
        """
        planned, reason = self._planned_baseline_noise_replicates()
        self._baseline_noise_unavailable = reason
        if planned == 0:
            return
        bundle = self._baseline_bundle()
        primary = self.problem.primary_metric.name
        completed: list[tuple[int, Mapping[str, float], tuple[LearningCurvePoint, ...]]] = []
        failures: list[str] = []
        refused = False
        missing = [
            (index, self._baseline_seed() + index) for index in range(1, planned + 1)
            if self.store.get_artifact(
                self.problem.problem_id, "baseline_noise", f"seed-{self._baseline_seed() + index}"
            ) is None
        ]
        if self._recipe_workers() > 1 and len(missing) > 1:
            # Where recipes may train side by side, so may the repeats: each is
            # its own stage, allocation and output, and its record is published
            # once whatever the others do. With hour-long trainings a serial
            # loop would delay the first research request by that many hours.
            def repeat(item: tuple[int, int]) -> Mapping[str, Any]:
                return self._run_baseline_noise_replicate(bundle, item[0], item[1], f"seed-{item[1]}")

            for _item, _outcome, error in recipe_execution.ordered_wave(
                missing, repeat, workers=self._recipe_workers(),
            ):
                if error is not None:
                    raise error
        for index in range(1, planned + 1):
            seed = self._baseline_seed() + index
            scope = f"seed-{seed}"
            stored = self.store.get_artifact(self.problem.problem_id, "baseline_noise", scope)
            if stored is None:
                # Once the budget refused one repeat, the rest are recorded as
                # refused too, so a later resume never trains what this
                # execution did not: the evidence the roles saw stays as it was.
                stored = self._run_baseline_noise_replicate(bundle, index, seed, scope, skip=refused)
            if stored.get("status") != "success" or primary not in stored.get("metrics", {}):
                code = stored.get("failure_code") or "no_primary_metric"
                failures.append(f"seed {seed}: {code}")
                refused = refused or code == "budget_refused"
                continue
            completed.append((
                seed,
                MappingProxyType({key: float(value) for key, value in stored["metrics"].items()}),
                tuple(LearningCurvePoint.from_dict(point) for point in stored["learning_curve"]),
            ))
        self._baseline_noise_runs = tuple(completed)
        self._baseline_noise_failures = tuple(failures)
        if not completed:
            self._baseline_noise_unavailable = (
                "no repeated baseline training completed: " + "; ".join(failures)
            )

    def _baseline_seed(self) -> int:
        """Return the seed the verified baseline was actually trained under."""
        seed = getattr(self.baseline_evaluator, "seed", None)
        if isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0:
            return seed
        return self.config.deterministic_seed

    def _run_baseline_noise_replicate(
        self, bundle: RecipeBundle, index: int, seed: int, scope: str, *, skip: bool = False,
    ) -> Mapping[str, Any]:
        """Run and publish one repeated baseline training; never raises for trainer failures.

        Every outcome, including a budget refusal, is published once as the
        repeat's immutable record. Failures are recorded as a controller-owned
        code only: trainer text never enters a record that research roles read.
        """
        identity = {
            "bundle_hash": bundle.content_hash,
            "problem": self.problem.canonical_fingerprint,
            "seed": seed,
        }

        def unsuccessful(code: str) -> dict[str, Any]:
            return {
                "seed": seed, "status": "failed", "failure_code": code,
                "metrics": {}, "learning_curve": [], "input_identity": identity,
            }

        lease = self._acquire_stage("baseline_noise", scope, identity)
        if lease.completed_before_claim:
            return unsuccessful("stored_result_missing")

        def publish(payload: dict[str, Any]) -> dict[str, Any]:
            try:
                self.store.put_artifact(self.problem.problem_id, "baseline_noise", scope, payload)
                lease.complete(canonical_hash(payload))
            except Exception as exc:
                lease.fail(f"{type(exc).__name__}")
                raise
            return payload

        if skip:
            return publish(unsuccessful("budget_refused"))
        evaluator = self.baseline_evaluator.with_seed(seed)
        allocation_id = self._next_allocation_id(f"baseline-noise-{scope}")
        payload: dict[str, Any]
        try:
            estimate = self._estimate(
                "micro_hpo", profile=bundle.resource_profile, execution_evaluator=evaluator,
            )
            self._begin_allocation(
                allocation_id, "micro_hpo/baseline_noise", estimate,
                job_count=self._physical_command_count("baseline_verification"),
            )
        except BudgetExceededError:
            return publish(unsuccessful("budget_refused"))
        try:
            outcome = attest_trial_outcome_checkpoints(evaluator.evaluate_for_phase(
                bundle, bundle.resolved_base_config, index, True,
                phase="baseline_verification", logical_attempt_id=allocation_id,
            ))
            actual = self._actual_from_profile(
                outcome.resource_usage, estimate, resource_provenance=outcome.resource_provenance,
            )
            self._finish_allocation(
                allocation_id, actual,
                BudgetState.COMPLETED if outcome.status == "success" else BudgetState.FAILED,
            )
            payload = (
                {
                    "seed": seed, "status": "success",
                    "metrics": dict(outcome.metrics),
                    "learning_curve": [dict(point) for point in outcome.learning_curve],
                    "input_identity": identity,
                }
                if outcome.status == "success" else unsuccessful("training_failed")
            )
        except (RetryableTrialError, ExecutionControlPlaneError):
            self._fail_allocation_if_started(allocation_id, estimate)
            lease.fail("control plane interruption during a repeated baseline training")
            raise
        except BudgetExceededError:
            self._fail_allocation_if_started(allocation_id, estimate)
            return publish(unsuccessful("budget_refused"))
        except Exception:  # A trainer or evaluator failure costs one replicate only.
            self._fail_allocation_if_started(allocation_id, estimate)
            payload = unsuccessful("training_failed")
        return publish(payload)
        return payload

    def _baseline_reference(self) -> BaselineReference:
        """Summarize every training of the unchanged baseline for comparisons."""
        metric = self.problem.primary_metric
        runs = [(self._verified_baseline_metrics, self._verified_baseline_curve)]
        runs.extend((metrics, curve) for _, metrics, curve in self._baseline_noise_runs)
        seeds = [self._baseline_seed(), *(seed for seed, _, _ in self._baseline_noise_runs)]
        if len(runs) > 1:
            source = f"mean of {len(runs)} baseline trainings under seeds {seeds}"
        elif self.config.verify_baseline:
            source = "single baseline training verified in this campaign"
        else:
            source = "operator-declared baseline, not trained in this campaign"
        return baseline_reference(
            metric.name, metric.direction, runs,
            declared_noise_standard_deviation=self.config.primary_metric_noise_standard_deviation,
            source=source,
            # Only a baseline trained in this campaign has a seed to pair with.
            seeds=seeds if self.config.verify_baseline else None,
        )

    def _baseline_noise_evidence(self) -> tuple[EvidenceRecord, ...]:
        """Tell the research roles how much repeated baseline runs differ."""
        metric = self.problem.primary_metric
        reference = self._baseline_reference()
        if reference.value is None:
            return ()
        finding: dict[str, Any] = {
            "metric": metric.name,
            "direction": metric.direction.value,
            "baseline_reference_value": reference.value,
            "baseline_runs": reference.runs,
            "baseline_source": reference.source,
            "run_to_run_standard_deviation": reference.noise_standard_deviation,
            "noise_is_measured": reference.noise_is_measured,
            "smallest_difference_distinguishable_from_noise": reference.margin(),
            "basis": reference.basis(),
        }
        if self._baseline_noise_runs:
            finding["values_by_seed"] = {
                str(self._baseline_seed()): self._verified_baseline_metrics.get(metric.name),
                **{str(seed): metrics.get(metric.name) for seed, metrics, _ in self._baseline_noise_runs},
            }
        if self._baseline_noise_unavailable:
            finding["not_measured_because"] = self._baseline_noise_unavailable
        if self._baseline_noise_failures:
            finding["repeated_trainings_that_failed"] = list(self._baseline_noise_failures)
        split_purposes = tuple(dict.fromkeys(
            self.problem.dataset.split(name).purpose
            for name in self.problem.validation_policy.exploration_split_names
        ))
        return (EvidenceRecord(
            record_id=f"baseline-noise:{self.problem.problem_id}",
            kind=EvidenceKind.BASELINE_RESULT,
            title="Run-to-run variation of the unchanged baseline",
            location=f"discovery://{self.problem.problem_id}/baseline-noise",
            structured_finding=finding,
            relevance=(
                "How much the primary metric differs between repeated trainings of the unchanged "
                "baseline. A predicted or measured change smaller than this cannot be told from "
                "noise in a single screening run."
            ),
            revision_or_commit=self.adapter.source_revision,
            reuse_information="Runtime measurement; no external source code reused.",
            split_purposes=split_purposes,
        ),)

    def _expectation_ledger(
        self,
        bundles: Mapping[str, RecipeBundle],
        representatives: Mapping[str, ExperimentResult],
        *,
        trial_counts: Mapping[str, int],
        use_replications: bool = True,
    ) -> tuple[ExpectationRecord, ...]:
        """Compare each screened recipe with the prediction its proposal registered.

        The comparison uses the mean of every baseline training this campaign
        ran and the run-to-run noise measured across them (or declared by the
        operator). Nothing here selects, rejects or re-scores a recipe.
        """
        metric = self.problem.primary_metric
        proposals_by_recipe: dict[str, ResearchProposal] = {}
        for recipe_id in bundles:
            proposal = self.store.get_recipe_proposal(self.problem.problem_id, recipe_id)
            if proposal is not None:
                proposals_by_recipe[recipe_id] = proposal
        # A campaign whose proposals predate typed predictions has nothing to
        # compare; its packets stay exactly as they were.
        if not any(item.predicted_effect is not None for item in proposals_by_recipe.values()):
            return ()
        stored = (
            {recipe_id: self._stored_lead_replication(recipe_id) for recipe_id in proposals_by_recipe}
            if use_replications else {}
        )
        return build_expectation_ledger(
            metric=metric.name,
            direction=metric.direction,
            reference=self._baseline_reference(),
            proposals_by_recipe=proposals_by_recipe,
            representatives=representatives,
            trial_counts=trial_counts,
            replications={
                recipe_id: values for recipe_id, (values, _) in stored.items() if values
            },
            replication_attempts={
                recipe_id: planned for recipe_id, (_, planned) in stored.items() if planned
            },
        )

    def _lead_replication_limit(self) -> int:
        """Return how many screening results per generation may be trained again."""
        if self._planned_baseline_noise_replicates()[0] < MINIMUM_REPLICATION_PAIRS:
            # Too few baseline repeats to pair with; nothing is planned or run.
            return 0
        if not callable(getattr(self.trial_evaluator, "with_seed", None)) or not callable(
            getattr(self.trial_evaluator, "evaluate_for_phase", None)
        ):
            return 0
        return (
            DEFAULT_LEAD_REPLICATION_LIMIT if self.config.lead_replication_limit is None
            else self.config.lead_replication_limit
        )

    @staticmethod
    def _lead_replication_scope(recipe_id: str, seed: int) -> str:
        return f"{recipe_id}-seed-{seed}"

    def _lead_replication_plan(self, generation_number: int) -> Mapping[str, Any] | None:
        return self.store.get_artifact(
            self.problem.problem_id, "lead_replication_plan", f"generation-{generation_number}",
        )

    def _stored_lead_replication(self, recipe_id: str) -> tuple[dict[int, float], int]:
        """Read the fresh runs of one recipe's replicated configuration.

        Returns the usable values by seed and the number of planned runs. The
        values count only when every planned run has a stored record, so a
        campaign interrupted in the middle of a replication never judges a
        result on part of it; it finishes the plan on resume.
        """
        proposal = self.store.get_recipe_proposal(self.problem.problem_id, recipe_id)
        plan = None if proposal is None else self._lead_replication_plan(proposal.generation_number)
        entry = next(
            (item for item in (plan or {}).get("candidates", ()) if item["recipe_id"] == recipe_id),
            None,
        )
        if entry is None:
            return {}, 0
        metric = self.problem.primary_metric.name
        values: dict[int, float] = {}
        for seed in entry["seeds"]:
            stored = self.store.get_artifact(
                self.problem.problem_id, "lead_replication",
                self._lead_replication_scope(recipe_id, seed),
            )
            if stored is None:
                return {}, len(entry["seeds"])
            if (stored.get("status") == "success"
                    and stored.get("configuration_hash") == entry["configuration_hash"]
                    and metric in stored.get("metrics", {})):
                values[int(seed)] = float(stored["metrics"][metric])
        return values, len(entry["seeds"])

    def _representative_configuration(
        self, bundle: RecipeBundle, representative: ExperimentResult,
    ) -> Mapping[str, Any] | None:
        """Return the exact configuration of the screening run that represents a recipe."""
        raw = self.store.get_artifact(self.problem.problem_id, "micro_hpo", bundle.recipe_id)
        if raw is None or "algorithm" not in raw:
            return None
        result = self._load_authenticated_engine_result(
            bundle, run_kind="micro_hpo", algorithm=raw["algorithm"],
            expected_output_hash=canonical_hash(raw),
        )
        if result is None:
            return None
        metric = self.problem.primary_metric.name
        for trial in result.trials:
            identity = (
                f"micro_hpo-{bundle.recipe_id}-{result.algorithm}-"
                f"{trial.get('execution_id') or ('rec-' + str(int(trial['rec_id'])).zfill(6))}"
            )
            if (identity == representative.experiment_id and trial.get("status") == "success"
                    and trial.get("metrics", {}).get(metric) == representative.metrics.get(metric)
                    and isinstance(trial.get("configuration"), Mapping)):
                return trial["configuration"]
        return None

    def _replicate_lead_candidates(
        self,
        generation_number: int,
        bundles: Mapping[str, RecipeBundle],
        results_by_recipe: Mapping[str, Sequence[ExperimentResult]],
    ) -> None:
        """Train the most promising unexpected results of this generation again.

        A screening result is the best of several tuned runs under one seed.
        Before it may reserve follow-up experiments, the configuration that
        produced it is trained under every seed of the baseline repeats, and
        the ledger then judges the paired differences.

        What is replicated is decided once per generation, from the screening
        results alone, and stored before the first training. A resumed
        campaign follows that stored plan: it never chooses again, never
        replicates more than the plan, and judges a result only when its whole
        plan has run. Each run is an ordinary accounted training stored once,
        and a failed or unaffordable run is recorded as such. The last
        generation is not replicated, because nothing could follow it up.
        """
        limit = self._lead_replication_limit()
        if limit == 0 or generation_number >= self.config.max_generations - 1:
            return
        screening_seed = getattr(self.trial_evaluator, "seed", None)
        seeds = [seed for seed, _, _ in self._baseline_noise_runs if seed != screening_seed]
        if len(seeds) < MINIMUM_REPLICATION_PAIRS:
            return
        plan = self._lead_replication_plan(generation_number)
        if plan is None:
            representatives: dict[str, ExperimentResult] = {}
            for recipe_id, results in results_by_recipe.items():
                if recipe_id in bundles:
                    best = self._policy_best_result(results)
                    if best is not None:
                        representatives[recipe_id] = best
            ledger = self._expectation_ledger(
                bundles, representatives,
                trial_counts={
                    recipe_id: len(self._faithful_successful_results(results))
                    for recipe_id, results in results_by_recipe.items()
                },
                use_replications=False,
            )
            candidates = []
            for record in replication_candidates(ledger, generation_number, limit):
                try:
                    configuration = self._representative_configuration(
                        bundles[record.recipe_id], representatives[record.recipe_id])
                except DiscoveryControllerError:
                    configuration = None
                if configuration is not None:
                    candidates.append({
                        "recipe_id": record.recipe_id,
                        "representative_experiment_id": representatives[record.recipe_id].experiment_id,
                        "configuration_hash": canonical_hash(configuration),
                        "configuration": configuration,
                        "seeds": list(seeds),
                    })
            plan = {"generation_number": generation_number, "candidates": candidates}
            self.store.put_artifact(
                self.problem.problem_id, "lead_replication_plan",
                f"generation-{generation_number}", plan,
            )
        pending = []
        for index, entry in enumerate(plan["candidates"]):
            bundle = bundles.get(entry["recipe_id"])
            if bundle is None:
                continue
            for offset, seed in enumerate(entry["seeds"]):
                scope = self._lead_replication_scope(entry["recipe_id"], seed)
                if self.store.get_artifact(self.problem.problem_id, "lead_replication", scope) is None:
                    pending.append((
                        bundle, entry, int(seed), scope,
                        900_000 + generation_number * 1_000 + index * 20 + offset,
                    ))
        if self._recipe_workers() > 1 and len(pending) > 1:
            # Each run is its own stage, allocation and output; a refusal by
            # the budget is recorded for that run alone.
            def replicate(job: tuple[Any, ...]) -> bool:
                return self._run_lead_replication(job[0], job[1], job[2], job[3], rec_id=job[4])

            for _job, _refused, error in recipe_execution.ordered_wave(
                pending, replicate, workers=self._recipe_workers(),
            ):
                if error is not None:
                    raise error
            return
        refused = False
        for bundle, entry, seed, scope, rec_id in pending:
            refused = self._run_lead_replication(
                bundle, entry, seed, scope, rec_id=rec_id, skip=refused,
            ) or refused

    def _run_lead_replication(
        self,
        bundle: RecipeBundle,
        entry: Mapping[str, Any],
        seed: int,
        scope: str,
        *,
        rec_id: int,
        skip: bool = False,
    ) -> bool:
        """Run and publish one fresh training of a planned configuration.

        Returns True when the budget refused it; the remaining runs of the
        plan are then recorded as refused without training. Every outcome is
        published once, as a controller-owned status with no trainer text.
        """
        identity = {
            "bundle_hash": bundle.content_hash,
            "representative_experiment_id": entry["representative_experiment_id"],
            "configuration_hash": entry["configuration_hash"],
            "seed": seed,
        }
        lease = self._acquire_stage("lead_replication", scope, identity)
        if lease.completed_before_claim:
            return False

        def publish(status: str, metrics: Mapping[str, float]) -> None:
            payload = {**identity, "status": status, "metrics": dict(metrics)}
            try:
                self.store.put_artifact(self.problem.problem_id, "lead_replication", scope, payload)
                lease.complete(canonical_hash(payload))
            except Exception as exc:
                lease.fail(f"{type(exc).__name__}")
                raise

        if skip:
            publish("budget_refused", {})
            return True
        evaluator = self.trial_evaluator.with_seed(seed)
        allocation_id = self._next_allocation_id(f"lead-replication-{scope}")
        budget_phase = (
            "composition"
            if bundle.implementation_kind == ImplementationKind.COMPOSITION_OF_RECIPES
            else "micro_hpo"
        )
        try:
            estimate = self._estimate(
                budget_phase, profile=bundle.resource_profile, execution_evaluator=evaluator,
            )
            self._begin_allocation(
                allocation_id, f"{budget_phase}/lead_replication", estimate,
                job_count=self._physical_command_count("micro_hpo"),
            )
        except BudgetExceededError:
            publish("budget_refused", {})
            return True
        try:
            outcome = attest_trial_outcome_checkpoints(evaluator.evaluate_for_phase(
                bundle, entry["configuration"], rec_id, True,
                phase="micro_hpo", logical_attempt_id=allocation_id,
            ))
            actual = self._actual_from_profile(
                outcome.resource_usage, estimate, resource_provenance=outcome.resource_provenance,
            )
            self._finish_allocation(
                allocation_id, actual,
                BudgetState.COMPLETED if outcome.status == "success" else BudgetState.FAILED,
            )
        except (RetryableTrialError, ExecutionControlPlaneError):
            self._fail_allocation_if_started(allocation_id, estimate)
            lease.fail("control plane interruption during a lead replication")
            raise
        except BudgetExceededError:
            self._fail_allocation_if_started(allocation_id, estimate)
            publish("budget_refused", {})
            return True
        except Exception:  # A trainer failure costs this one run only.
            self._fail_allocation_if_started(allocation_id, estimate)
            publish("failed", {})
            return False
        if outcome.status == "success":
            publish("success", outcome.metrics)
        else:
            publish("failed", {})
        return False

    def _research_resource_projection(
        self, bundle: RecipeBundle, result: ExperimentResult,
    ) -> dict[str, Any]:
        """Use complete same-execution fit costs without mutating paid experiment records."""
        original = {"resource_usage": result.resource_usage,
                    "resource_provenance": result.resource_provenance}
        provider = getattr(self.trial_evaluator, "interrupted_training_cost_evidence", None)
        if not callable(provider) or result.status != ExperimentStatus.COMPLETED:
            return original
        binding = {"version": 1, "recipe_content_hash": bundle.content_hash,
                   "experiment_hash": canonical_hash(result.to_dict())}
        stored = self.store.get_artifact(
            self.problem.problem_id, "trial_cumulative_cost", result.experiment_id)
        if stored is not None:
            if any(stored.get(key) != value for key, value in binding.items()):
                raise DiscoveryControllerError("cumulative trial cost binding changed")
            return {"resource_usage": ResourceProfile.from_dict(stored["resource_usage"]),
                    "resource_provenance": stored["resource_provenance"]}
        matches = []
        for artifact in self.store.list_artifacts(self.problem.problem_id, "hpo_engine_result"):
            if artifact.get("recipe_id") != bundle.recipe_id:
                continue
            run_kind, algorithm = artifact.get("run_kind"), artifact.get("algorithm")
            engine = artifact.get("result")
            if not isinstance(engine, Mapping) or canonical_hash(engine) != artifact.get("result_hash"):
                raise DiscoveryControllerError("cumulative trial cost engine result changed")
            if (artifact.get("recipe_content_hash") != bundle.content_hash
                    or artifact.get("problem_fingerprint") != self.problem.canonical_fingerprint
                    or run_kind not in {"micro_hpo", "full_hpo"}
                    or not isinstance(algorithm, str) or not engine.get("completed")):
                raise DiscoveryControllerError("cumulative trial cost engine binding changed")
            parts = [bundle.recipe_id, run_kind]
            revision = artifact.get("execution_revision")
            if revision is not None:
                if (run_kind != "full_hpo" or not self._is_sha256(revision)
                        or self.budget.get(artifact["parent_allocation_id"]).metadata.get("execution_revision") != revision):
                    raise DiscoveryControllerError("cumulative trial cost repair authority changed")
                parts.extend(("execution-revisions", revision))
            expected_workspace = str(self.bridge.workspace_root.joinpath(*parts, algorithm))
            if engine.get("workspace") != expected_workspace:
                raise DiscoveryControllerError("cumulative trial cost workspace changed")
            for trial in engine.get("trials", ()):
                execution = trial.get("execution_id") or ("rec-" + str(int(trial["rec_id"])).zfill(6))
                if f"{run_kind}-{bundle.recipe_id}-{algorithm}-{execution}" == result.experiment_id:
                    matches.append((expected_workspace, trial, artifact["result_hash"]))
        if len(matches) != 1:
            raise DiscoveryControllerError("completed command trial lacks one exact cost-evidence origin")
        workspace, trial, engine_hash = matches[0]
        if (canonical_hash(trial["resource_usage"]) != canonical_hash(result.resource_usage.to_dict())
                or canonical_hash(trial.get("resource_provenance", {})) != canonical_hash(result.resource_provenance)):
            raise DiscoveryControllerError("experiment resource scope differs from its engine result")
        projection = provider(bundle, workspace, trial)
        if projection is None:
            return original
        record = {**binding, "engine_result_hash": engine_hash, **projection}
        profile = ResourceProfile.from_dict(record["resource_usage"])
        self.store.put_artifact(
            self.problem.problem_id, "trial_cumulative_cost", result.experiment_id, record)
        return {"resource_usage": profile, "resource_provenance": record["resource_provenance"]}

    def _select_portfolio(
        self,
        bundles: Mapping[str, RecipeBundle],
        results_by_recipe: Mapping[str, Sequence[ExperimentResult]],
    ) -> PromotionDecision:
        candidates = []
        for recipe_id, results in sorted(results_by_recipe.items()):
            if not results or recipe_id not in bundles:
                continue
            best = self._policy_best_result(
                results, minimum_improvement=self.config.minimum_improvement
            )
            if best is None:
                # Preserve an explicit deterministic rejection record.  The
                # outer selector applies the same policy and records why this
                # representative cannot be promoted.
                faithful = self._faithful_successful_results(results)
                if not faithful:
                    continue
                best = self._primary_best_result(faithful)
            bundle = bundles[recipe_id]
            resource_projection = self._research_resource_projection(bundle, best)
            proposal = self.store.get_recipe_proposal(
                self.problem.problem_id, recipe_id
            )
            candidates.append(SelectionCandidate(
                recipe_id=best.recipe_id,
                metrics=best.metrics,
                resource_usage=resource_projection["resource_usage"],
                split_purposes=tuple(dict.fromkeys(item.split_purpose for item in results)),
                changed_surfaces=bundle.compatibility.changed_surfaces,
                resource_provenance=resource_projection["resource_provenance"],
                mechanism_categories=(
                    (proposal.mechanism_category,) if proposal is not None else ()
                ),
                compatibility_tags=bundle.compatibility.compatibility_tags,
                faithful=True,
            ))
        policy = self._portfolio_policy(
            baseline_metrics=self._verified_baseline_metrics,
            minimum_improvement=self.config.minimum_improvement,
            max_size=self.config.max_portfolio_size,
        )
        return PortfolioSelector(policy).select(candidates)

    def _portfolio_policy(
        self,
        *,
        baseline_metrics: Mapping[str, float],
        minimum_improvement: float,
        max_size: int,
    ) -> PortfolioPolicy:
        """Build the one typed objective policy reused at every selection stage."""
        metrics = (self.problem.primary_metric, *self.problem.secondary_metrics)
        metrics_by_name = {item.name: item for item in metrics}
        configured_names = (
            set(self.config.scalar_objective_weights)
            | set(self.config.objective_constraints)
            | set(self.config.lexicographic_metric_names)
        )
        unknown = configured_names - set(metrics_by_name)
        if unknown:
            raise DiscoveryControllerError(
                f"objective policy names unknown metrics: {sorted(unknown)}"
            )
        constraints = tuple(
            MetricConstraint(metrics_by_name[name], threshold)
            for name, threshold in self.config.objective_constraints.items()
        )
        lexicographic = tuple(
            metrics_by_name[name] for name in self.config.lexicographic_metric_names
        )
        return PortfolioPolicy(
            primary_metric=self.problem.primary_metric,
            objective_policy=self.config.objective_policy,
            objective_metrics=metrics,
            scalar_weights=self.config.scalar_objective_weights,
            constraints=constraints,
            lexicographic_metrics=lexicographic,
            baseline_metrics=baseline_metrics,
            minimum_improvement=minimum_improvement,
            max_size=max_size,
            **self.config.resolved_portfolio_selection(),
            deterministic_seed=self.config.deterministic_seed,
            hardware_limits=self.problem.hardware_limits,
            deployment_constraints=self.problem.deployment_constraints,
            max_wall_time_seconds_per_run=(
                self.problem.training_constraints.max_wall_time_seconds_per_run
            ),
        )

    def _select_generation_portfolio(
        self,
        generation_number: int,
        bundles: Mapping[str, RecipeBundle],
        results_by_recipe: Mapping[str, Sequence[ExperimentResult]],
    ) -> PromotionDecision:
        """Reconstruct the portfolio visible at one historical generation."""
        visible_bundles: dict[str, RecipeBundle] = {}
        visible_results: dict[str, Sequence[ExperimentResult]] = {}
        for recipe_id, bundle in sorted(bundles.items()):
            proposal = self.store.get_recipe_proposal(
                self.problem.problem_id, recipe_id
            )
            if proposal is None or proposal.generation_number > generation_number:
                continue
            visible_bundles[recipe_id] = bundle
            if recipe_id in results_by_recipe:
                visible_results[recipe_id] = results_by_recipe[recipe_id]
        return self._select_portfolio(visible_bundles, visible_results)

    def _record_compatibility(self, bundles: Mapping[str, RecipeBundle]) -> tuple[str, ...]:
        graph = self._compatibility_graph(bundles)
        findings = []
        for decision in graph.edges():
            self.store.record_compatibility(
                self.problem.problem_id, decision.left_recipe_id, decision.right_recipe_id,
                compatible=decision.compatible, findings=decision.reasons,
                details={
                    "content_hash": decision.content_hash,
                    "search_overlap_evidence": decision.search_overlap_evidence,
                    "config_overlap_evidence": decision.config_overlap_evidence,
                },
            )
            findings.append(
                f"{decision.left_recipe_id}+{decision.right_recipe_id}: "
                + ("compatible" if decision.compatible else "; ".join(decision.reasons))
            )
        return tuple(findings)

    def _strong_promoted_parent_ids(
        self,
        generation_number: int,
        bundles: Mapping[str, RecipeBundle],
        results_by_recipe: Mapping[str, Sequence[ExperimentResult]],
    ) -> frozenset[str]:
        """Return prior-generation, faithfully screened, strong promotions.

        Recomputing from immutable experiments makes restart behavior
        independent of an LLM's claims about its parents.  Every returned
        parent is both deterministically portfolio-promoted and backed by a
        sufficiently faithful successful run; merely being compiled or gate
        eligible is insufficient.
        """
        prior_bundles: dict[str, RecipeBundle] = {}
        prior_results: dict[str, Sequence[ExperimentResult]] = {}
        for recipe_id, bundle in sorted(bundles.items()):
            proposal = self.store.get_recipe_proposal(
                self.problem.problem_id, recipe_id
            )
            if (
                proposal is None
                or proposal.generation_number >= generation_number
                or proposal.status not in {ProposalStatus.SCREENED, ProposalStatus.PROMOTED}
            ):
                continue
            faithful = self._faithful_successful_results(
                results_by_recipe.get(recipe_id, ())
            )
            if not faithful:
                continue
            prior_bundles[recipe_id] = bundle
            prior_results[recipe_id] = results_by_recipe[recipe_id]
        if not prior_bundles:
            return frozenset()
        decision = self._select_portfolio(prior_bundles, prior_results)
        return frozenset(decision.selected_recipe_ids)

    def _composition_candidates_for_generation(
        self,
        generation_number: int,
        bundles: Mapping[str, RecipeBundle],
        results_by_recipe: Mapping[str, Sequence[ExperimentResult]],
    ) -> tuple[CompositionCandidate, ...]:
        """Return the bounded graph-authorized parent sets for one LLM wave."""
        if generation_number <= 0:
            return ()
        requested = self.config.generation_allocation.counts(
            self.config.proposals_per_generation, generation_number=generation_number,
        )[GenerationCategory.COMPOSE_COMPLEMENTARY_WINNERS]
        existing_compositions = sum(
            bundle.implementation_kind == ImplementationKind.COMPOSITION_OF_RECIPES
            for bundle in bundles.values()
        )
        candidate_limit = min(
            requested,
            max(0, self.config.max_compositions - existing_compositions),
        )
        if generation_number <= 0 or candidate_limit == 0:
            return ()
        strong_ids = self._strong_promoted_parent_ids(
            generation_number, bundles, results_by_recipe
        )
        if len(strong_ids) < 2:
            return ()
        graph_bundles = self._composition_ancestor_closure(strong_ids, bundles)
        graph = self._compatibility_graph(graph_bundles)
        if any(parent not in graph.operation_footprints
               for bundle in graph_bundles.values() for parent in bundle.parent_recipe_ids):
            raise DiscoveryControllerError("composition ancestry lacks compiler-authenticated operation footprints")
        # Enumerate the same finite pair space before the final call cap. A
        # repeated lexicographic pair must not starve an unseen strong parent.
        candidates = graph.composition_candidates(
            tuple(sorted(strong_ids)),
            max_candidates=len(strong_ids) * (len(strong_ids) - 1) // 2,
            max_parents=2,
            require_complementary_surfaces=True,
        )
        seen_parent_sets = {
            frozenset(proposal.parent_recipe_ids)
            for proposal in self.store.list_proposals(self.problem.problem_id)
            if proposal.generation_number < generation_number
            and proposal.implementation_kind == ImplementationKind.COMPOSITION_OF_RECIPES
        }
        abstained_hashes = self._prior_composition_abstention_hashes(generation_number)
        footprints = dict(graph.operation_footprints)
        eligible = [item for item in candidates if item.content_hash not in abstained_hashes
                    and not self._composition_is_contained(item, graph_bundles, footprints)]
        # Stable sorting preserves the graph's order within each group. Seen
        # pairs remain a bounded repair route, subject to the engine's existing
        # explicit-difference/new-evidence checks and independent critic.
        eligible.sort(key=lambda item: frozenset(item.parent_recipe_ids) in seen_parent_sets)
        return tuple(eligible[:candidate_limit])

    def _composition_ancestor_closure(
        self, strong_ids: Iterable[str], bundles: Mapping[str, RecipeBundle],
    ) -> dict[str, RecipeBundle]:
        """Include required ancestry for graph validation, never for promotion.

        A weak ancestor can remain essential to a strong child's authenticated
        DAG. Resolve only that finite closure; the graph still rejects missing
        parents and cycles, and candidates still use only the original strong
        IDs. The compiler-backed graph authenticates every ancestor below.
        """
        closure: dict[str, RecipeBundle] = {}
        pending = list(sorted(strong_ids))
        while pending:
            recipe_id = pending.pop()
            if recipe_id in closure:
                continue
            bundle = bundles.get(recipe_id)
            if bundle is None:
                bundle = self.store.get_recipe(self.problem.problem_id, recipe_id)
            if bundle is None or bundle.recipe_id != recipe_id:
                raise DiscoveryControllerError("composition ancestry has missing or mismatched recipe: " + recipe_id)
            closure[recipe_id] = bundle
            pending.extend(bundle.parent_recipe_ids)
        return closure

    def _composition_is_contained(
        self,
        candidate: CompositionCandidate,
        bundles: Mapping[str, RecipeBundle],
        footprints: dict[str, RecipeOperationFootprint],
    ) -> bool:
        """Prove an exact ancestor's behavior already occurs in its descendant.

        This call-local map comes only from the compiler-backed graph above.
        Missing proof keeps the candidate; changed authenticated bytes fail in
        the compiler. Independent pairs and differing search records are never
        suppressed. Ordered subsequences retain operation order/multiplicity.
        """
        if len(candidate.parent_recipe_ids) != 2:
            return False

        def footprint(recipe_id: str) -> RecipeOperationFootprint | None:
            if recipe_id not in footprints:
                bundle = bundles.get(recipe_id)
                if bundle is None or not bundle.experiment_plan_hash or not {
                    "source_surface_bindings.json", "config_field_bindings.json",
                } <= set(bundle.compiler_control_hashes):
                    return None
                footprints[recipe_id] = self.compiler.compatibility_footprint(bundle)
            return footprints[recipe_id]

        def is_ancestor(ancestor: str, descendant: str) -> bool:
            pending, visited = [descendant], set()
            while pending:
                recipe_id = pending.pop()
                if recipe_id in visited:
                    continue
                visited.add(recipe_id)
                proof = footprint(recipe_id)
                if proof is None:
                    continue
                if ancestor in proof.parent_recipe_ids:
                    return True
                pending.extend(proof.parent_recipe_ids)
            return False

        def subsequence(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
            remaining = iter(right)
            return all(any(item == other for other in remaining) for item in left)

        left, right = candidate.parent_recipe_ids
        for ancestor, descendant in ((left, right), (right, left)):
            parent, child = footprint(ancestor), footprint(descendant)
            if parent is None or child is None or not parent.composition_record_hashes:
                continue
            parent_records, child_records = dict(parent.composition_record_hashes), dict(child.composition_record_hashes)
            if (parent_records.keys() == child_records.keys()
                    and all(subsequence(items, child_records[name]) for name, items in parent_records.items())
                    and is_ancestor(ancestor, descendant)):
                return True
        return False

    def _prior_composition_abstention_hashes(self, generation_number: int) -> frozenset[str]:
        """Authenticate exact prior abstentions before suppressing unchanged choices."""
        # Every independent identity must agree before a prior refusal can route research.
        # pylint: disable=too-many-boolean-expressions
        excluded: set[str] = set()
        for raw in self.store.list_artifacts(self.problem.problem_id, "research_generation"):
            generation = ResearchGeneration.from_dict(raw)
            if generation.generation_number >= generation_number:
                continue
            for record in generation.composition_abstentions:
                raw_audit = self.store.get_artifact(self.problem.problem_id, "prompt_audit", record.request_id)
                archive = self.store.get_artifact(
                    self.problem.problem_id, SQLiteResearchCallCache.STRUCTURAL_RESPONSE_ARTIFACT, record.request_id,
                )
                if raw_audit is None or archive is None:
                    raise DiscoveryControllerError("composition abstention lacks its original audit and safe response")
                audit = PromptAuditRecord.from_dict(raw_audit)
                output = InvestigationOutput.from_dict(ResearchEngine._decode_payload(archive["response_payload"]))
                context = json.loads(audit.exact_context_json)
                if (
                    audit.request_id != record.request_id
                    or audit.role != ResearchRole.NEXT_GENERATION_SYNTHESIZER
                    or audit.generation_number != generation.generation_number
                    or audit.validation_error is not None
                    or audit.parsed_response_sha256 != record.parsed_response_sha256
                    or output.canonical_fingerprint != record.parsed_response_sha256
                    or output.role != audit.role or output.generation_number != audit.generation_number
                    or output.composition_abstention != record.abstention or output.proposals
                    or canonical_hash(archive.get("prompt_audit")) != canonical_hash(raw_audit)
                    or canonical_hash(archive["response_payload"]) != audit.response_sha256
                    or context.get("generation_category") != GenerationCategory.COMPOSE_COMPLEMENTARY_WINNERS.value
                ):
                    raise DiscoveryControllerError("composition abstention differs from its validated original call")
                candidates = ResearchEngine._validate_composition_candidates(tuple(
                    # Retain exact canonical numeric representation (10 versus
                    # 10.0), while the constructor validates all resource fields.
                    CompositionCandidate(**{**item, "combined_resource_profile": ResourceProfile(
                        **item["combined_resource_profile"]
                    )}) for item in context.get("authoritative_composition_candidates", ())
                ))
                references = set(record.abstention.evidence_references)
                packet = context.get("research_evidence_packet", {})
                prior_references = {
                    context.get("research_evidence_packet_reference_id"),
                    *packet.get("proposal_ids", ()), *packet.get("evidence_record_ids", ()),
                    *(item["finding_id"] for item in context.get("result_analysis", {}).get("findings", ())),
                }
                if (set(record.abstention.candidate_content_hashes) != {item.content_hash for item in candidates}
                        or not references.issubset(context.get("context_reference_ids", ()))
                        or not references.intersection(prior_references)):
                    raise DiscoveryControllerError("composition abstention lacks exact candidate and prior-evidence context")
                excluded.update(record.abstention.candidate_content_hashes)
        return frozenset(excluded)

    def _parent_recipe_evidence_for_generation(
        self,
        generation_number: int,
        prior_packet: ResearchEvidencePacket | None,
        bundles: Mapping[str, RecipeBundle],
        results_by_recipe: Mapping[str, Sequence[ExperimentResult]],
    ) -> tuple[ParentRecipeEvidence, ...]:
        """Resolve strong recipe IDs to exact persisted proposal/plan behavior."""
        if generation_number <= 0:
            return ()
        if prior_packet is None:
            raise DiscoveryControllerError(
                "next-generation parent evidence requires the prior evidence packet"
            )
        strong_ids = self._strong_promoted_parent_ids(
            generation_number, bundles, results_by_recipe
        )
        records: list[ParentRecipeEvidence] = []
        for recipe_id in sorted(strong_ids):
            bundle = bundles.get(recipe_id)
            proposal = self.store.get_recipe_proposal(
                self.problem.problem_id, recipe_id
            )
            if bundle is None or proposal is None:
                raise DiscoveryControllerError(
                    f"strong parent recipe {recipe_id!r} lost its durable lineage"
                )
            raw_generation = self.store.get_artifact(
                self.problem.problem_id,
                "research_generation",
                str(proposal.generation_number),
            )
            if raw_generation is None:
                raise DiscoveryControllerError(
                    f"strong parent recipe {recipe_id!r} has no research generation"
                )
            generation = ResearchGeneration.from_dict(raw_generation)
            matching_plans = tuple(
                plan for plan in generation.plans
                if plan.proposal_id == proposal.proposal_id
            )
            if len(matching_plans) != 1:
                raise DiscoveryControllerError(
                    f"strong parent recipe {recipe_id!r} has ambiguous plan lineage"
                )
            metrics = prior_packet.overall_metrics.get(recipe_id)
            faithful = self._faithful_successful_results(
                results_by_recipe.get(recipe_id, ())
            )
            if metrics is None or not faithful:
                raise DiscoveryControllerError(
                    f"strong parent recipe {recipe_id!r} lacks faithful packet evidence"
                )
            records.append(ParentRecipeEvidence(
                recipe_id=recipe_id,
                recipe_content_hash=bundle.content_hash,
                proposal=proposal,
                experiment_plan=matching_plans[0],
                measured_metrics=metrics,
                faithful_experiment_ids=tuple(sorted(
                    result.experiment_id for result in faithful
                )),
                resource_profile=bundle.resource_profile,
            ))
        return tuple(records)

    def _validate_composition_plan(
        self,
        plan: ExperimentPlan,
        bundles: Mapping[str, RecipeBundle],
        *,
        authoritative_candidates: Sequence[CompositionCandidate],
    ) -> None:
        if len(plan.parent_recipe_ids) < 2:
            raise DiscoveryControllerError("composition plans require at least two recipe parents")
        authorized_parent_sets = {
            frozenset(candidate.parent_recipe_ids)
            for candidate in authoritative_candidates
        }
        if frozenset(plan.parent_recipe_ids) not in authorized_parent_sets:
            raise DiscoveryControllerError(
                "composition parent set is not an authoritative deterministic "
                "compatibility candidate"
            )
        proposals = {
            recipe_id: self.store.get_recipe_proposal(
                self.problem.problem_id, recipe_id
            )
            for recipe_id in plan.parent_recipe_ids
        }
        if any(proposal is None for proposal in proposals.values()):
            raise DiscoveryControllerError(
                "composition parents must retain an authenticated proposal lineage"
            )
        mechanisms = {
            proposal.mechanism_category.strip().casefold()
            for proposal in proposals.values()
            if proposal is not None
        }
        surfaces = {
            tuple(sorted(set(bundles[recipe_id].compatibility.changed_surfaces)))
            for recipe_id in plan.parent_recipe_ids
        }
        if len(mechanisms) == 1 and len(surfaces) == 1:
            raise DiscoveryControllerError(
                "composition parents are not mechanistically or behaviorally complementary"
            )
        graph = self._compatibility_graph(bundles)
        if not graph.compatible(plan.parent_recipe_ids):
            reasons = [
                reason for left_index, left in enumerate(plan.parent_recipe_ids)
                for right in plan.parent_recipe_ids[left_index + 1:]
                for reason in graph.decision(left, right).reasons
            ]
            raise DiscoveryControllerError("incompatible composition: " + "; ".join(reasons))

    def _validate_parent_plan(
        self,
        proposal: ResearchProposal,
        plan: ExperimentPlan,
        bundles: Mapping[str, RecipeBundle],
        *,
        generation_number: int,
        permitted_parent_ids: Iterable[str],
    ) -> None:
        """Authenticate parent lineage for every derived recipe kind.

        Refinement labels are no more trustworthy than composition labels.
        Any parent-bearing proposal must resolve only to prior-generation
        recipes with a faithful screening result that the deterministic
        portfolio selector still considers strong enough to promote.
        """
        if proposal.parent_recipe_ids != plan.parent_recipe_ids:
            raise DiscoveryControllerError(
                "proposal and experiment plan parent_recipe_ids disagree"
            )
        parent_ids = plan.parent_recipe_ids
        if not parent_ids:
            return
        if len(set(parent_ids)) != len(parent_ids):
            raise DiscoveryControllerError(
                "derived recipe plans require distinct recipe parents"
            )
        missing = sorted(set(parent_ids) - set(bundles))
        if missing:
            raise DiscoveryControllerError(
                "derived recipe plans name unknown recipe parents: "
                + ", ".join(missing)
            )
        permitted = frozenset(permitted_parent_ids)
        weak = sorted(set(parent_ids) - permitted)
        if weak:
            raise DiscoveryControllerError(
                "recipe parents must be faithfully screened deterministic strong "
                "promoted prior-generation recipes; ineligible parents: "
                + ", ".join(weak)
            )
        parent_proposals = {
            recipe_id: self.store.get_recipe_proposal(
                self.problem.problem_id, recipe_id
            )
            for recipe_id in parent_ids
        }
        if any(item is None for item in parent_proposals.values()):
            raise DiscoveryControllerError(
                "recipe parents must retain an authenticated proposal lineage"
            )
        nonprior = sorted(
            recipe_id
            for recipe_id, parent_proposal in parent_proposals.items()
            if (
                parent_proposal is not None
                and parent_proposal.generation_number >= generation_number
            )
        )
        if nonprior:
            raise DiscoveryControllerError(
                "recipe parents must come from a prior research generation; "
                "ineligible parents: " + ", ".join(nonprior)
            )

    def _compatibility_graph(
        self, bundles: Mapping[str, RecipeBundle]
    ) -> CompatibilityGraph:
        manifests = {
            recipe_id: self._dependency_manifest(bundle)
            for recipe_id, bundle in sorted(bundles.items())
        }
        return CompatibilityGraph(
            bundles.values(),
            hardware_limits=self.problem.hardware_limits,
            deployment_constraints=self.problem.deployment_constraints,
            dependency_manifests=manifests,
            operation_footprints={
                recipe_id: self.compiler.compatibility_footprint(bundle)
                for recipe_id, bundle in sorted(bundles.items())
                if bundle.experiment_plan_hash and {
                    "source_surface_bindings.json", "config_field_bindings.json",
                } <= set(bundle.compiler_control_hashes)
            },
        )

    @staticmethod
    def _dependency_manifest(bundle: RecipeBundle) -> Mapping[str, str]:
        """Load and authenticate a compiler-owned dependency manifest."""
        recipe_root = Path(bundle.output_root).expanduser().resolve().parent
        path = recipe_root / "dependency_changes.json"
        if path.is_symlink() or not path.is_file():
            raise DiscoveryControllerError(
                f"recipe {bundle.recipe_id!r} has no immutable dependency manifest"
            )
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DiscoveryControllerError(
                f"recipe {bundle.recipe_id!r} dependency manifest is unreadable: {exc}"
            ) from exc
        if not isinstance(payload, list):
            raise DiscoveryControllerError(
                f"recipe {bundle.recipe_id!r} dependency manifest must be an array"
            )
        try:
            changes = tuple(DependencyChange.from_dict(item) for item in payload)
        except (TypeError, ValueError) as exc:
            raise DiscoveryControllerError(
                f"recipe {bundle.recipe_id!r} dependency manifest is malformed: {exc}"
            ) from exc
        identity = canonical_hash(changes)
        if identity != bundle.dependency_identity or (
            bundle.compatibility.dependency_identity
            and bundle.compatibility.dependency_identity != identity
        ):
            raise DiscoveryControllerError(
                f"recipe {bundle.recipe_id!r} dependency manifest identity changed"
            )
        manifest: dict[str, str] = {}
        for change in changes:
            name = change.name.casefold()
            if name in manifest:
                raise DiscoveryControllerError(
                    f"recipe {bundle.recipe_id!r} dependency manifest repeats {name!r}"
                )
            manifest[name] = canonical_json({
                "action": change.action.value,
                "version_constraint": change.version_constraint,
                "revision": change.revision,
                "source_location": change.source_location,
            })
        return MappingProxyType(manifest)

    # --------------------------------------------------------- confirmation/final
    def _selected_training_context(
        self, bundle: RecipeBundle, hpo: HPORunResult, *, phase: str,
    ) -> SelectedTrainingContext | None:
        """Bind operator-requested metadata to completed pre-confirmation evidence."""
        if phase != "confirmation":
            return None
        if (not bundle.checkpoint_policy.selected_training_metadata_fields
                and not self.adapter.spec.checkpoint_policy.selected_training_metadata_fields):
            return None
        if bundle.checkpoint_policy != self.adapter.spec.checkpoint_policy:
            raise DiscoveryControllerError("selected training context policy differs from the operator adapter")
        if getattr(self.phase_evaluator, "supports_selected_training_context", False) is not True:
            raise DiscoveryControllerError("phase evaluator does not support the required selected training context")
        if not callable(getattr(self.phase_evaluator, "request_identity", None)):
            raise DiscoveryControllerError("selected training context requires a phase request identity")
        if not self.store.verify_audit_chain():
            raise DiscoveryControllerError("selected training context audit chain is invalid")
        if bundle.recipe_id == "baseline":
            if canonical_hash(hpo.best_config) != canonical_hash(bundle.resolved_base_config):
                raise DiscoveryControllerError("baseline selected training context configuration changed")
            self._validate_existing_baseline_attestation()
            origin, scope = "baseline_verification", "base"
            record = self.store.get_artifact(self.problem.problem_id, origin, scope)
            if not isinstance(record, Mapping) or not isinstance(record.get("outcome"), Mapping):
                raise DiscoveryControllerError("baseline selected training context has no observed immutable outcome")
            trial = record["outcome"]
            if trial.get("status") != "success":
                raise DiscoveryControllerError("baseline selected training context requires a successful observation")
            checkpoint_root = Path(bundle.output_root)
            expected_input = canonical_hash({"bundle_hash": bundle.content_hash,
                                             "problem": self.problem.canonical_fingerprint})
        else:
            origin, scope = "full_hpo", self._full_hpo_identity(bundle.recipe_id)
            record = self.store.get_artifact(self.problem.problem_id, origin, scope)
            if (self.store.get_recipe(self.problem.problem_id, bundle.recipe_id) != bundle
                    or not isinstance(record, Mapping)
                    or canonical_hash(record.get("winner")) != canonical_hash(hpo.to_dict())):
                raise DiscoveryControllerError("selected training context differs from the stored full-HPO winner")
            trial = self._require_eligible_full_hpo(hpo, expected_recipe_id=bundle.recipe_id)
            checkpoint_root = self.bridge.state_directory(bundle.recipe_id, "full_hpo", hpo.algorithm)
            expected_input = canonical_hash(self._full_hpo_stage_input(bundle))
        with self.store._connection() as connection:
            stage = connection.execute(
                "SELECT state, output_hash, input_hash FROM stage_claims "
                "WHERE problem_id = ? AND stage = ? AND scope_id = ?",
                (self.problem.problem_id, origin, scope),
            ).fetchone()
        if (stage is None or stage["state"] != "completed" or stage["output_hash"] != canonical_hash(record)
                or stage["input_hash"] != expected_input):
            raise DiscoveryControllerError("selected training context lacks its exact completed origin stage")
        context = build_selected_training_context(
            bundle, hpo.best_config, self.problem, origin=origin, source_record_hash=canonical_hash(record),
            source_stage_hash=stage["output_hash"], trial=trial, checkpoint_root=checkpoint_root,
        )
        if origin == "full_hpo":
            artifact = self.store.get_artifact(
                self.problem.problem_id, "hpo_engine_result",
                self._hpo_engine_artifact_id("full_hpo", bundle.recipe_id, hpo.algorithm),
            )
            if artifact is None:
                raise DiscoveryControllerError("selected training context has no authenticated HPO engine result")
            allocation_id = artifact.get("parent_allocation_id")
            if isinstance(allocation_id, str) and self.store.get_artifact(
                self.problem.problem_id, "budget_overrun", allocation_id,
            ) is not None:
                raise BudgetExceededError("selected training context HPO exceeded its approved budget")
            authenticated = self._validate_hpo_engine_artifact(
                artifact, bundle=bundle, run_kind="full_hpo", algorithm=hpo.algorithm,
            )
            if canonical_hash(authenticated.to_dict()) != canonical_hash(hpo.to_dict()):
                raise DiscoveryControllerError("selected training context engine result changed")
        return context

    def _phase_input_identity(
        self,
        bundle: RecipeBundle,
        hpo: HPORunResult,
        *,
        phase: str,
        split_name: str,
        split_purpose: SplitPurpose,
        seed: int,
        fold: int | None,
        checkpoint: str | None,
        selected_training_context: SelectedTrainingContext | None = None,
    ) -> Mapping[str, Any]:
        """Bind a phase lease/cache to every selection-relevant input."""
        fold_seed, fold_count = self._fold_generation_parameters(fold)
        if selected_training_context is None:
            selected_training_context = self._selected_training_context(bundle, hpo, phase=phase)
        selected_kwargs = (
            {"selected_training_context": selected_training_context} if selected_training_context is not None else {}
        )
        request = {
            "problem_fingerprint": self.problem.canonical_fingerprint,
            "recipe_id": bundle.recipe_id,
            "recipe_content_hash": bundle.content_hash,
            "base_source_revision": bundle.base_source_revision,
            "source_patch_plugin_hash": bundle.source_patch_plugin_hash,
            "configuration_hash": canonical_hash(hpo.best_config),
            "dataset_fingerprint": bundle.dataset_contract.fingerprint,
            "evaluator_fingerprint": bundle.evaluator_contract.fingerprint,
            "phase": phase,
            "split_name": split_name,
            "split_purpose": split_purpose.value,
            "seed": seed,
            "fold": fold,
            "fold_seed": fold_seed,
            "fold_count": fold_count,
            "checkpoint": (
                self._selected_checkpoint_identity(hpo) if checkpoint is not None else None
            ),
        }
        identity_builder = getattr(self.phase_evaluator, "request_identity", None)
        if selected_training_context is not None:
            request["selected_training_context"] = selected_training_context.canonical_fingerprint
        if callable(identity_builder):
            trusted = identity_builder(
                bundle, hpo.best_config,
                phase=phase, split_name=split_name,
                split_purpose=split_purpose, seed=seed, fold=fold,
                fold_seed=fold_seed, fold_count=fold_count,
                checkpoint=checkpoint,
                **selected_kwargs,
            )
            if not isinstance(trusted, Mapping):
                raise DiscoveryControllerError(
                    "phase evaluator request_identity must return a mapping"
                )
            request["trusted_evaluator_request"] = dict(trusted)
        return {
            "request": request,
            "full_hpo_state_fingerprint": hpo.state_fingerprint,
            "full_hpo_best_rec_id": hpo.best_rec_id,
        }

    def _validate_phase_result_identity(
        self,
        result: ExperimentResult,
        *,
        experiment_id: str,
        recipe_id: str,
        split_name: str,
        split_purpose: SplitPurpose,
        seed: int,
        fold: int | None,
    ) -> None:
        expected = {
            "experiment_id": experiment_id,
            "recipe_id": recipe_id,
            "split_name": split_name,
            "split_purpose": split_purpose,
            "seed": seed,
            "fold": fold,
        }
        changed = [
            name for name, value in expected.items()
            if getattr(result, name) != value
        ]
        if changed or not result.faithful:
            detail = ", ".join(changed) if changed else "faithful"
            raise DiscoveryControllerError(
                f"cached phase result identity changed: {detail}"
            )

    def _validated_local_phase_cache(
        self,
        bundle: RecipeBundle,
        hpo: HPORunResult,
        *,
        phase: str,
        split_name: str,
        split_purpose: SplitPurpose,
        seed: int,
        fold: int | None,
        checkpoint: str | None,
        authorization: FinalEvaluationAuthorization | None,
        selected_training_context: SelectedTrainingContext | None = None,
    ) -> TrialOutcome | None:
        loader = getattr(self.phase_evaluator, "load_cached_result", None)
        if not callable(loader):
            return None
        outcome = loader(
            bundle, hpo.best_config,
            phase=phase, split_name=split_name,
            split_purpose=split_purpose, seed=seed, fold=fold,
            fold_seed=self._fold_generation_parameters(fold)[0],
            fold_count=self._fold_generation_parameters(fold)[1],
            checkpoint=checkpoint,
            authorization=authorization,
            **({"selected_training_context": selected_training_context}
               if selected_training_context is not None else {}),
        )
        if outcome is not None and not isinstance(outcome, TrialOutcome):
            raise DiscoveryControllerError(
                "phase evaluator load_cached_result returned an invalid outcome"
            )
        return outcome

    def _evaluate_phase_target(
        self,
        bundle: RecipeBundle,
        hpo: HPORunResult,
        *,
        phase: str,
        result_phase: str,
        split_name: str,
        split_purpose: SplitPurpose,
        seed: int,
        fold: int | None,
        checkpoint: str | None,
    ) -> ExperimentResult:
        """Execute or recover one idempotent confirmation/final invocation."""
        if phase == "final_evaluation":
            self._require_final_evaluation_permission()
        if self.phase_evaluator is None:
            raise DiscoveryControllerError("phase evaluation requires a trusted evaluator")
        selection_authority: tuple[str, str] | None = None
        if phase == "final_evaluation":
            # Fail before even constructing an evaluator request identity when
            # no durable post-selection authority exists.
            selection_authority = self._validated_final_selection(bundle, hpo)
        id_phase = "final" if phase == "final_evaluation" else phase
        experiment_id = self._phase_experiment_id(
            id_phase, bundle.recipe_id, split_name, seed, fold
        )
        selected_training_context = self._selected_training_context(bundle, hpo, phase=phase)
        input_identity = self._phase_input_identity(
            bundle, hpo, phase=phase, split_name=split_name,
            split_purpose=split_purpose, seed=seed, fold=fold,
            checkpoint=checkpoint,
            selected_training_context=selected_training_context,
        )
        if phase == "confirmation":
            # Operator reopen of an interrupted fit moves the scope to a new
            # experiment/stage identity; the failed row and claim stay intact.
            from .confirmation_retry import apply as apply_confirmation_retry
            experiment_id = apply_confirmation_retry(
                self, bundle, hpo, result_phase=result_phase, split_name=split_name,
                split_purpose=split_purpose, seed=seed, fold=fold, input_identity=input_identity,
                selected_training_context=selected_training_context,
            )
        lease = self._acquire_stage(phase, experiment_id, input_identity)
        authorization: FinalEvaluationAuthorization | None = None
        if phase == "final_evaluation":
            try:
                # Re-read after claiming: the capability binds both the immutable
                # selection seal and this specific live execution lease.
                selection_authority = self._validated_final_selection(bundle, hpo)
                if lease.owned:
                    manifest_hash, checkpoint_sha256 = selection_authority
                    if not lease.claim.token:
                        raise DiscoveryControllerError(
                            "owned final-evaluation stage has no claim token"
                        )
                    authorization = _mint_final_evaluation_authorization(
                        problem_fingerprint=self.problem.canonical_fingerprint,
                        selection_manifest_hash=manifest_hash,
                        recipe_id=bundle.recipe_id,
                        recipe_content_hash=bundle.content_hash,
                        checkpoint_sha256=checkpoint_sha256,
                        stage_claim_token=lease.claim.token,
                    )
            except Exception as exc:
                lease.fail(f"{type(exc).__name__}: {exc}")
                raise
        existing = {
            item.experiment_id: item
            for item in self.store.list_experiments(
                self.problem.problem_id,
                recipe_id=bundle.recipe_id,
                phase=result_phase,
                for_selection=phase != "final_evaluation",
            )
        }.get(experiment_id)
        if existing is not None:
            self._validate_phase_result_identity(
                existing, experiment_id=experiment_id,
                recipe_id=bundle.recipe_id, split_name=split_name,
                split_purpose=split_purpose, seed=seed, fold=fold,
            )
            existing_hash = canonical_hash(existing)
            if (
                lease.completed_output_hash is not None
                and lease.completed_output_hash != existing_hash
            ):
                raise DiscoveryControllerError(
                    f"completed {phase} result disagrees with its durable stage "
                    "output hash"
                )
            # A completed or previously attempted lease cryptographically binds
            # this immutable experiment ID to the same phase inputs. A legacy
            # result encountered on the first-ever lease must be revalidated by
            # the evaluator's own identity-bound local cache.
            if (
                lease.completed_before_claim
                or lease.claim.attempt > 1
                or lease.claim.disposition == ClaimDisposition.ALREADY_OWNED
            ):
                if lease.owned:
                    lease.complete(existing_hash)
                return existing
            try:
                cached = self._validated_local_phase_cache(
                    bundle, hpo, phase=phase, split_name=split_name,
                    split_purpose=split_purpose, seed=seed, fold=fold,
                    checkpoint=checkpoint,
                    authorization=authorization,
                    selected_training_context=selected_training_context,
                )
                if cached is None:
                    raise DiscoveryControllerError(
                        "stored phase result predates an authenticated input identity"
                    )
                rebuilt = self._phase_result(
                    bundle.recipe_id, cached, id_phase, split_name,
                    split_purpose, seed, fold,
                )
                if canonical_hash(rebuilt) != canonical_hash(existing):
                    raise DiscoveryControllerError(
                        "stored phase result differs from the authenticated local result"
                    )
                lease.complete(canonical_hash(existing))
                return existing
            except Exception as exc:
                lease.fail(f"{type(exc).__name__}: {exc}")
                raise
        try:
            recovered = self._recover_quarantined_phase_result(
                bundle,
                lease,
                phase=phase,
                result_phase=result_phase,
                experiment_id=experiment_id,
                input_identity_hash=canonical_hash(input_identity),
                split_name=split_name,
                split_purpose=split_purpose,
                seed=seed,
                fold=fold,
            )
        except Exception as exc:
            lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        if recovered is not None:
            return recovered
        if lease.completed_before_claim:
            raise DiscoveryControllerError(
                f"phase stage {phase}/{experiment_id} is complete but its result is missing"
            )

        # If an earlier controller died after atomically persisting the local
        # result but before inserting it into SQLite, recover it without a
        # second job. The abandoned allocation is charged by restart
        # reconciliation, so this path is both conservative and idempotent.
        if (
            lease.claim.attempt > 1
            or lease.claim.disposition == ClaimDisposition.ALREADY_OWNED
        ):
            try:
                cached = self._validated_local_phase_cache(
                    bundle, hpo, phase=phase, split_name=split_name,
                    split_purpose=split_purpose, seed=seed, fold=fold,
                    checkpoint=checkpoint,
                    authorization=authorization,
                    selected_training_context=selected_training_context,
                )
                if cached is not None:
                    result = self._phase_result(
                        bundle.recipe_id, cached, id_phase, split_name,
                        split_purpose, seed, fold,
                    )
                    self.store.record_experiment(
                        self.problem.problem_id, result, phase=result_phase
                    )
                    lease.complete(canonical_hash(result))
                    return result
            except Exception as exc:
                lease.fail(f"{type(exc).__name__}: {exc}")
                raise

        generated_confirmation_fold = bool(
            phase == "confirmation"
            and fold is not None
            and self.problem.validation_policy.generate_confirmation_folds
        )
        estimate = self._estimate(
            phase,
            profile=bundle.resource_profile,
            generated_confirmation_fold=generated_confirmation_fold,
        )
        allocation_base = (
            f"final-{bundle.recipe_id}-{split_name}"
            if phase == "final_evaluation"
            else f"confirmation-{bundle.recipe_id}-{split_name}-{fold}-{seed}"
        )
        allocation_id = self._next_allocation_id(allocation_base)
        estimate = self._evaluation_budget_estimate(allocation_id, estimate)
        try:
            self._begin_allocation(
                allocation_id,
                f"{phase}/{bundle.recipe_id}",
                estimate,
                job_count=self._physical_command_count(
                    phase,
                    generated_confirmation_fold=generated_confirmation_fold,
                ) if self._standalone_evaluation_debit(allocation_id) is None else 1,
            )
            try:
                outcome = self.phase_evaluator(
                    bundle, hpo.best_config,
                    phase=phase, split_name=split_name,
                    split_purpose=split_purpose, seed=seed, fold=fold,
                    fold_seed=self._fold_generation_parameters(fold)[0],
                    fold_count=self._fold_generation_parameters(fold)[1],
                    checkpoint=checkpoint,
                    authorization=authorization,
                    logical_attempt_id=allocation_id,
                    **({"selected_training_context": selected_training_context}
                       if selected_training_context is not None else {}),
                )
            except (RetryableTrialError, ExecutionControlPlaneError):
                raise
            except Exception as exc:
                outcome = TrialOutcome(
                    metrics={}, status="failure",
                    failure_reason=f"{type(exc).__name__}: {exc}",
                )
            result = self._phase_result(
                bundle.recipe_id, outcome, id_phase, split_name,
                split_purpose, seed, fold,
            )
            actual = self._actual_from_profile(
                outcome.resource_usage,
                estimate,
                resource_provenance=outcome.resource_provenance,
            )
            actual = self._evaluation_budget_actual(allocation_id, actual, outcome.resource_provenance)
            self.store.record_quarantined_observation(
                self.problem.problem_id,
                allocation_id,
                phase=phase,
                payload={
                    "problem_fingerprint": self.problem.canonical_fingerprint,
                    "recipe_id": bundle.recipe_id,
                    "recipe_content_hash": bundle.content_hash,
                    "allocation_id": allocation_id,
                    "input_identity_hash": canonical_hash(input_identity),
                    "experiment_result": result.to_dict(),
                    "accounted_resources": dict(actual),
                },
                contains_final_test=phase == "final_evaluation",
            )
            self._settle_quarantined_allocation(
                allocation_id,
                actual,
                (
                    BudgetState.COMPLETED
                    if result.status == ExperimentStatus.COMPLETED
                    else BudgetState.FAILED
                ),
                expected_category_path=f"{phase}/{bundle.recipe_id}",
            )
            self.store.record_experiment(
                self.problem.problem_id, result, phase=result_phase
            )
            lease.complete(canonical_hash(result))
            return result
        except (RetryableTrialError, ExecutionControlPlaneError) as exc:
            try:
                if not self.scheduler_managed_execution:
                    self._fail_allocation_if_started(allocation_id, estimate)
            finally:
                lease.fail(f"{type(exc).__name__}: {exc}")
            raise
        except Exception as exc:
            try:
                self._fail_allocation_if_started(allocation_id, estimate)
            finally:
                lease.fail(f"{type(exc).__name__}: {exc}")
            raise

    def _recover_quarantined_phase_result(
        self,
        bundle: RecipeBundle,
        lease: _StageLease,
        *,
        phase: str,
        result_phase: str,
        experiment_id: str,
        input_identity_hash: str,
        split_name: str,
        split_purpose: SplitPurpose,
        seed: int,
        fold: int | None,
    ) -> ExperimentResult | None:
        """Adopt one atomic evaluator observation without another invocation."""
        matching = []
        for record in self.store.list_quarantined_observations(
            self.problem.problem_id,
            phase=phase,
            include_final_test=phase == "final_evaluation",
        ):
            payload = record["payload"]
            result_payload = payload.get("experiment_result")
            if (
                payload.get("input_identity_hash") == input_identity_hash
                and isinstance(result_payload, Mapping)
                and result_payload.get("experiment_id") == experiment_id
            ):
                matching.append(payload)
        if not matching:
            return None
        if len(matching) != 1:
            raise DiscoveryControllerError(
                "multiple quarantined phase observations match one immutable input"
            )
        observation = matching[0]
        if (
            observation.get("problem_fingerprint")
            != self.problem.canonical_fingerprint
            or observation.get("recipe_id") != bundle.recipe_id
            or observation.get("recipe_content_hash") != bundle.content_hash
        ):
            raise DiscoveryControllerError(
                "quarantined phase observation has a changed problem or recipe identity"
            )
        result_payload = observation["experiment_result"]
        result = ExperimentResult.from_dict(result_payload)
        self._validate_phase_result_identity(
            result,
            experiment_id=experiment_id,
            recipe_id=bundle.recipe_id,
            split_name=split_name,
            split_purpose=split_purpose,
            seed=seed,
            fold=fold,
        )
        allocation_id = observation.get("allocation_id")
        actual = observation.get("accounted_resources")
        if not isinstance(allocation_id, str) or not isinstance(actual, Mapping):
            raise DiscoveryControllerError(
                "quarantined phase observation lacks accounting identity"
            )
        outcome = (
            BudgetState.COMPLETED
            if result.status == ExperimentStatus.COMPLETED
            else BudgetState.FAILED
        )
        self._settle_quarantined_allocation(
            allocation_id,
            actual,
            outcome,
            expected_category_path=f"{phase}/{bundle.recipe_id}",
        )
        self.store.record_experiment(
            self.problem.problem_id, result, phase=result_phase
        )
        lease.complete(canonical_hash(result))
        return result

    def _confirmation(
        self,
        full_results: Mapping[str, HPORunResult],
        bundles: Mapping[str, RecipeBundle],
    ) -> tuple[str, ...]:
        if not full_results or self.phase_evaluator is None:
            return ()
        for recipe_id, hpo in full_results.items():
            self._require_eligible_full_hpo(hpo, expected_recipe_id=recipe_id)
            # Validate every persisted HPO winner before even measuring the
            # confirmation baseline, so altered bytes cannot consume another
            # trainer invocation or influence the selection protocol.
            self._authenticate_selected_checkpoint_if_present(hpo)
        needs_baseline = (
            self.problem.validation_policy.matched_baseline_confirmation
            or self.problem.target_improvement is not None
            or self.config.minimum_improvement > 0
        )
        baseline_results: tuple[ExperimentResult, ...] = ()

        def measure_recipe(recipe_id):
            if recipe_id is None:
                return self._confirmation_baseline()
            hpo = full_results[recipe_id]
            return self._serial_confirmation_scopes(
                recipe_id,
                lambda split_name, split_purpose, fold, seed: self._evaluate_phase_target(
                    bundles[recipe_id], hpo,
                    phase="confirmation", result_phase="confirmation",
                    split_name=split_name, split_purpose=split_purpose,
                    seed=seed, fold=fold, checkpoint=None,
                ),
            )

        # Fits are independent; only their scientific comparison depends on
        # the matched baseline. Reuse the explicitly authorized recipe wave,
        # keeping seeds serial within each recipe, all existing stage IDs,
        # budget admissions, and scheduler retry/resume receipts unchanged.
        # Ordered outcomes place the baseline before any decision, even when
        # a candidate's physical jobs finish first. With one worker this is
        # the original baseline-then-recipes execution order.
        work = ((None,) if needs_baseline else ()) + tuple(full_results)
        confirmed: list[str] = []
        for recipe_id, recipe_results, error in recipe_execution.ordered_wave(
            work, measure_recipe, workers=self._recipe_workers(),
        ):
            if error is not None:
                raise error
            if recipe_id is None:
                baseline_results = recipe_results
                continue
            successful = all(
                result.status == ExperimentStatus.COMPLETED for result in recipe_results
            )
            summary = self._confirmation_summary(
                recipe_results, baseline_results=baseline_results
            )
            successful &= self._confirmation_meets_policy(
                recipe_results, baseline_results=baseline_results
            )
            if self.problem.validation_policy.confirmation_decision_policy is not None:
                decision = decide_confirmation(
                    self.problem, recipe_results, baseline_results,
                    protocol_constraints_satisfied=bool(successful),
                    minimum_improvement=self.config.minimum_improvement,
                )
                self.store.put_artifact(
                    self.problem.problem_id, "confirmation_decision", recipe_id, decision,
                )
                summary = {**summary, "scientific_decision": decision}
                successful &= decision["improvement_demonstrated"]
            if successful:
                confirmed.append(recipe_id)
                self.store.record_final_confirmation(
                    self.problem.problem_id, f"confirmation-{recipe_id}", recipe_id,
                    {"recipe_id": recipe_id, "confirmed": True, **summary},
                )
            else:
                self.store.put_artifact(
                    self.problem.problem_id, "confirmation_rejection", recipe_id,
                    {"recipe_id": recipe_id, "confirmed": False, **summary},
                )
        return tuple(confirmed)

    def _confirmation_decisions(self) -> Mapping[str, str]:
        """Expose scientific outcomes without changing legacy terminal identities."""
        if self.problem.validation_policy.confirmation_decision_policy is None:
            return {}
        return {
            recipe.recipe_id: record["decision"]
            for recipe in self.store.list_recipes(self.problem.problem_id)
            if (record := self.store.get_artifact(
                self.problem.problem_id, "confirmation_decision", recipe.recipe_id
            )) is not None
        }

    def _confirmation_baseline(self) -> tuple[ExperimentResult, ...]:
        """Measure the base recipe on the exact finalist split/seed/fold protocol."""
        bundle = self._baseline_bundle()
        # Confirmation observations carry the stable public ``baseline``
        # recipe identity and experiments enforce a recipe foreign key.  The
        # baseline bundle is synthesized by the controller (not by research),
        # so register it idempotently before the first result can be committed.
        self.store.put_recipe(self.problem.problem_id, bundle)
        hpo = HPORunResult(
            recipe_id=bundle.recipe_id,
            algorithm="same-protocol-baseline",
            workspace=str(Path(bundle.output_root) / "confirmation-baseline"),
            run_kind="confirmation_baseline",
            trials=(),
            best_metrics={},
            best_config=bundle.resolved_base_config,
            best_rec_id=None,
            completed=True,
            sufficiently_faithful_runs=0,
            state_fingerprint=canonical_hash({
                "recipe_id": bundle.recipe_id,
                "recipe_content_hash": bundle.content_hash,
                "configuration": bundle.resolved_base_config,
                "confirmation_targets": self._confirmation_targets(),
                "finalist_seeds": self.problem.validation_policy.finalist_seeds,
            }),
        )
        results = self._serial_confirmation_scopes(
            bundle.recipe_id,
            lambda split_name, split_purpose, fold, seed: self._evaluate_phase_target(
                bundle,
                hpo,
                phase="confirmation",
                result_phase="confirmation_baseline",
                split_name=split_name,
                split_purpose=split_purpose,
                seed=seed,
                fold=fold,
                checkpoint=None,
            ),
        )
        if not results or any(
            item.status != ExperimentStatus.COMPLETED for item in results
        ):
            raise DiscoveryControllerError(
                "same-protocol confirmation baseline did not complete"
            )
        return tuple(results)

    def _serial_confirmation_scopes(self, recipe_id, evaluate) -> tuple[ExperimentResult, ...]:
        """Evaluate one recipe's confirmation scopes serially, in protocol order.

        Operator-reopened scopes are driven after every other scope so a live
        job from an earlier incarnation settles before the reopen submits.
        Returned results always keep the protocol's split/seed order.
        """
        from .confirmation_retry import scheduling_order

        scopes = [
            (split_name, split_purpose, fold, seed)
            for split_name, split_purpose, fold in self._confirmation_targets()
            for seed in self.problem.validation_policy.finalist_seeds
        ]
        order = scheduling_order(self.store, self.problem.problem_id, [
            self._phase_experiment_id("confirmation", recipe_id, split_name, seed, fold)
            for split_name, _, fold, seed in scopes
        ])
        results: list[ExperimentResult | None] = [None] * len(scopes)
        for index in order:
            results[index] = evaluate(*scopes[index])
        return tuple(results)

    def _confirmation_targets(self) -> tuple[tuple[str, SplitPurpose, int | None], ...]:
        return confirmation_targets(self.problem)

    def _fold_generation_parameters(
        self, fold: int | None
    ) -> tuple[int | None, int | None]:
        policy = self.problem.validation_policy
        if fold is None or not policy.generate_confirmation_folds:
            return None, None
        if not 0 <= fold < policy.folds:
            raise DiscoveryControllerError(
                f"generated confirmation fold {fold} is outside [0, {policy.folds})"
            )
        return policy.deterministic_fold_seed, policy.folds

    def _rank_confirmed(self, recipe_ids: Sequence[str]) -> tuple[str, ...]:
        """Rank finalists under the same typed objective used for promotion."""
        allowed_targets = set(self._confirmation_targets())
        candidates: list[SelectionCandidate] = []
        for recipe_id in dict.fromkeys(recipe_ids):
            results = self.store.list_experiments(
                self.problem.problem_id,
                recipe_id=recipe_id,
                phase="confirmation",
                for_selection=True,
            )
            selected = tuple(
                item for item in results
                if item.status == ExperimentStatus.COMPLETED
                and (item.split_name, item.split_purpose, item.fold) in allowed_targets
            )
            if not selected:
                raise DiscoveryControllerError(
                    f"confirmed recipe {recipe_id!r} has no confirmation primary metric"
                )
            for item in selected:
                violations = self._measured_resource_contract_violations(
                    item.resource_usage, item.resource_provenance
                )
                if violations:
                    raise DiscoveryControllerError(
                        f"confirmed recipe {recipe_id!r} violates resource contract: "
                        + "; ".join(violations)
                    )
            representative = selected[0]
            candidates.append(SelectionCandidate(
                recipe_id=recipe_id,
                metrics=self._aggregate_confirmation_metrics(selected),
                resource_usage=representative.resource_usage,
                resource_provenance=representative.resource_provenance,
                split_purposes=tuple(dict.fromkeys(
                    item.split_purpose for item in selected
                )),
                changed_surfaces=(),
                faithful=True,
            ))
        policy = self._portfolio_policy(
            baseline_metrics={}, minimum_improvement=0.0,
            max_size=max(1, len(candidates)),
        )
        return PortfolioSelector(policy).rank(candidates)

    def _rank_full_hpo(
        self, results: Mapping[str, HPORunResult]
    ) -> tuple[str, ...]:
        """Deterministically rank faithful full-HPO winners before sealing.

        Confirmation evidence takes precedence when that phase is enabled.
        Without confirmation, final-test invocation order must still follow
        measured full-HPO quality instead of portfolio insertion order.
        """
        candidates: list[SelectionCandidate] = []
        for recipe_id, result in results.items():
            trial = self._require_eligible_full_hpo(
                result, expected_recipe_id=recipe_id
            )
            candidates.append(SelectionCandidate(
                recipe_id=recipe_id,
                metrics=trial["metrics"],
                resource_usage=ResourceProfile.from_dict(trial["resource_usage"]),
                resource_provenance=trial["resource_provenance"],
                split_purposes=(SplitPurpose.EXPLORATION_VALIDATION,),
                changed_surfaces=(),
                faithful=True,
            ))
        policy = self._portfolio_policy(
            baseline_metrics=self._verified_baseline_metrics,
            minimum_improvement=self.config.minimum_improvement,
            max_size=max(1, len(candidates)),
        )
        return PortfolioSelector(policy).rank(candidates)

    def _aggregate_confirmation_values(
        self, values: Sequence[float], metric: Any
    ) -> float:
        if not values:
            raise DiscoveryControllerError("cannot aggregate an empty confirmation metric")
        if len(values) == 1:
            return float(values[0])
        aggregation = self.problem.validation_policy.confirmation_aggregation
        if aggregation is None:
            raise DiscoveryControllerError(
                "multiple confirmation observations have no explicit aggregation policy"
            )
        if aggregation == ConfirmationAggregation.ARITHMETIC_MEAN:
            return statistics.fmean(values)
        if aggregation == ConfirmationAggregation.WORST_CASE:
            return (
                min(values)
                if metric.direction == MetricDirection.MAXIMIZE
                else max(values)
            )
        raise DiscoveryControllerError(
            f"unsupported confirmation aggregation: {aggregation}"
        )

    def _aggregate_confirmation_metrics(
        self, results: Sequence[ExperimentResult]
    ) -> Mapping[str, float]:
        aggregated = {}
        for spec in (self.problem.primary_metric, *self.problem.secondary_metrics):
            values = [
                float(item.metrics[spec.name]) for item in results
                if spec.name in item.metrics
            ]
            if len(values) != len(results):
                raise DiscoveryControllerError(
                    f"confirmation results omit required metric {spec.name!r}"
                )
            aggregated[spec.name] = self._aggregate_confirmation_values(values, spec)
        return MappingProxyType(aggregated)

    def _confirmation_summary(
        self,
        results: Sequence[ExperimentResult],
        *,
        baseline_results: Sequence[ExperimentResult] = (),
    ) -> Mapping[str, Any]:
        metrics: dict[str, Mapping[str, float]] = {}
        for spec in (self.problem.primary_metric, *self.problem.secondary_metrics):
            values = [
                item.metrics[spec.name] for item in results
                if item.status == ExperimentStatus.COMPLETED and spec.name in item.metrics
            ]
            if not values:
                continue
            record: dict[str, float] = {
                "aggregate": self._aggregate_confirmation_values(values, spec),
                "mean": statistics.fmean(values),
                "minimum": min(values),
                "maximum": max(values),
                "population_stddev": statistics.pstdev(values),
            }
            samples = self.problem.validation_policy.bootstrap_samples
            if samples and len(values) > 1:
                seed_material = canonical_hash({
                    "problem": self.problem.canonical_fingerprint,
                    "metric": spec.name,
                    "fold_seed": self.problem.validation_policy.deterministic_fold_seed,
                })
                rng = random.Random(int(seed_material[:16], 16))
                means = sorted(
                    statistics.fmean(rng.choices(values, k=len(values)))
                    for _ in range(samples)
                )
                lower = max(0, math.floor(0.025 * (samples - 1)))
                upper = min(samples - 1, math.ceil(0.975 * (samples - 1)))
                record["bootstrap_95_ci_lower"] = means[lower]
                record["bootstrap_95_ci_upper"] = means[upper]
            metrics[spec.name] = record
        resource_constraint_failures = {
            item.experiment_id: violations
            for item in results
            if (
                violations := self._measured_resource_contract_violations(
                    item.resource_usage, item.resource_provenance
                )
            )
        }
        paired_improvement = self._paired_confirmation_improvement(
            results, baseline_results
        ) if baseline_results else None
        return {
            "metrics": metrics,
            "runs": len(results),
            "resource_constraint_failures": resource_constraint_failures,
            "fold_generation_seed": (
                self.problem.validation_policy.deterministic_fold_seed
                if self.problem.validation_policy.generate_confirmation_folds else None
            ),
            "aggregation_policy": (
                self.problem.validation_policy.confirmation_aggregation.value
                if self.problem.validation_policy.confirmation_aggregation is not None
                else "single_observation"
            ),
            "paired_primary_improvement": paired_improvement,
        }

    def _confirmation_meets_policy(
        self,
        results: Sequence[ExperimentResult],
        *,
        baseline_results: Sequence[ExperimentResult] = (),
    ) -> bool:
        if not results or any(item.status != ExperimentStatus.COMPLETED for item in results):
            return False
        if (self.problem.validation_policy.matched_baseline_confirmation
                and not self._matched_confirmation_baseline_complete(results, baseline_results)):
            return False
        if any(
            self._measured_resource_contract_violations(
                item.resource_usage, item.resource_provenance
            )
            for item in results
        ):
            return False
        metrics = (self.problem.primary_metric, *self.problem.secondary_metrics)
        for spec in metrics:
            values = [item.metrics.get(spec.name) for item in results]
            if any(value is None for value in values):
                return False
            aggregate = self._aggregate_confirmation_values(
                [float(value) for value in values if value is not None], spec
            )
            if spec.minimum_acceptable is not None:
                if spec.direction == MetricDirection.MAXIMIZE and aggregate < spec.minimum_acceptable:
                    return False
                if spec.direction == MetricDirection.MINIMIZE and aggregate > spec.minimum_acceptable:
                    return False
        aggregate_metrics = self._aggregate_confirmation_metrics(results)
        metric_by_name = {
            item.name: item
            for item in (self.problem.primary_metric, *self.problem.secondary_metrics)
        }
        for name, threshold in self.config.objective_constraints.items():
            spec = metric_by_name.get(name)
            if spec is None or name not in aggregate_metrics:
                return False
            if spec.direction == MetricDirection.MAXIMIZE and aggregate_metrics[name] < threshold:
                return False
            if spec.direction == MetricDirection.MINIMIZE and aggregate_metrics[name] > threshold:
                return False
        if self.config.minimum_improvement:
            if not baseline_results:
                return False
            improvement = self._paired_confirmation_improvement(
                results, baseline_results
            )
            if improvement is None or improvement < self.config.minimum_improvement:
                return False
        return True

    def _matched_confirmation_baseline_complete(
        self,
        results: Sequence[ExperimentResult],
        baseline_results: Sequence[ExperimentResult],
    ) -> bool:
        """Require complete same-protocol observations without inventing an uplift threshold."""
        expected = {
            (name, purpose, seed, fold)
            for name, purpose, fold in self._confirmation_targets()
            for seed in self.problem.validation_policy.finalist_seeds
        }
        for rows in (results, baseline_results):
            actual = {(item.split_name, item.split_purpose, item.seed, item.fold) for item in rows}
            if len(rows) != len(expected) or actual != expected:
                return False
        metrics = (self.problem.primary_metric, *self.problem.secondary_metrics)
        return all(
            item.status == ExperimentStatus.COMPLETED
            and all(metric.name in item.metrics for metric in metrics)
            and not self._measured_resource_contract_violations(
                item.resource_usage, item.resource_provenance
            )
            for item in baseline_results
        )

    def _paired_confirmation_improvement(
        self,
        results: Sequence[ExperimentResult],
        baseline_results: Sequence[ExperimentResult],
    ) -> float | None:
        """Compare candidate and baseline only on identical split/seed/fold keys."""
        primary = self.problem.primary_metric

        def result_key(item: ExperimentResult) -> tuple[Any, ...]:
            return (item.split_name, item.split_purpose, item.seed, item.fold)

        candidate = {result_key(item): item for item in results}
        baseline = {result_key(item): item for item in baseline_results}
        if not candidate or set(candidate) != set(baseline):
            return None
        deltas = []
        for identity in sorted(candidate, key=str):
            left = candidate[identity].metrics.get(primary.name)
            right = baseline[identity].metrics.get(primary.name)
            if left is None or right is None:
                return None
            deltas.append(
                float(left) - float(right)
                if primary.direction == MetricDirection.MAXIMIZE
                else float(right) - float(left)
            )
        aggregation = self.problem.validation_policy.confirmation_aggregation
        if len(deltas) == 1:
            return deltas[0]
        if aggregation == ConfirmationAggregation.ARITHMETIC_MEAN:
            return statistics.fmean(deltas)
        if aggregation == ConfirmationAggregation.WORST_CASE:
            return min(deltas)
        return None

    def _final_evaluation(
        self,
        recipe_ids: Sequence[str],
        full_results: Mapping[str, HPORunResult],
        bundles: Mapping[str, RecipeBundle],
    ) -> tuple[str, ...]:
        self._require_final_evaluation_permission()
        if self.phase_evaluator is None or not recipe_ids:
            return ()
        for recipe_id in recipe_ids:
            if recipe_id not in full_results:
                raise DiscoveryControllerError(
                    f"final evaluation has no full-HPO result for {recipe_id!r}"
                )
            self._require_eligible_full_hpo(
                full_results[recipe_id], expected_recipe_id=recipe_id
            )
        # ``max_evaluations`` bounds actual holdout invocations, not recipes.
        # Flatten first so a multi-split final policy cannot multiply the cap.
        targets = tuple(
            (recipe_id, split_name)
            for recipe_id in recipe_ids
            for split_name in self.problem.final_test_policy.split_names
        )[: self.problem.final_test_policy.max_evaluations]
        experiment_ids = []
        for recipe_id, split_name in targets:
            split = self.problem.dataset.split(split_name)
            result = self._evaluate_phase_target(
                bundles[recipe_id], full_results[recipe_id],
                phase="final_evaluation", result_phase="final_evaluation",
                split_name=split_name, split_purpose=split.purpose,
                seed=self.config.deterministic_seed, fold=split.fold,
                checkpoint=self._selected_checkpoint(full_results[recipe_id]),
            )
            if result.status != ExperimentStatus.COMPLETED:
                raise DiscoveryControllerError(
                    "final evaluator did not produce a valid completed result: "
                    + (result.failure_reason or "unknown evaluator failure")
                )
            experiment_ids.append(result.experiment_id)
        return tuple(experiment_ids)

    def _require_final_evaluation_permission(self) -> None:
        """Refuse direct or resumed final requests before reading selected artifacts."""
        policy = self.problem.final_test_policy
        if not self.config.final_evaluation_enabled or policy is None or policy.disabled:
            raise DiscoveryControllerError("final evaluation is not enabled by both immutable policies")

    def _validated_final_selection(
        self, bundle: RecipeBundle, hpo: HPORunResult
    ) -> tuple[str, str]:
        """Revalidate the durable seal and exact selected checkpoint identity."""
        self._require_final_evaluation_permission()
        status = self.store.status(self.problem.problem_id)
        manifest_hash = status.get("selection_manifest_hash")
        if not status.get("selection_sealed") or not isinstance(manifest_hash, str):
            raise DiscoveryControllerError(
                "final evaluation requires a durable selection seal"
            )
        manifest = self.store.get_artifact(
            self.problem.problem_id, "selection_manifest", "frozen"
        )
        if manifest is None or canonical_hash(manifest) != manifest_hash:
            raise DiscoveryControllerError(
                "selection manifest is missing or disagrees with the durable seal"
            )
        if manifest.get("problem_fingerprint") != self.problem.canonical_fingerprint:
            raise DiscoveryControllerError(
                "selection manifest belongs to a different problem contract"
            )
        recipe_ids = manifest.get("recipe_ids")
        if not isinstance(recipe_ids, (list, tuple)) or bundle.recipe_id not in recipe_ids:
            raise DiscoveryControllerError(
                "recipe was not selected by the frozen selection manifest"
            )
        full_hpo_state = manifest.get("full_hpo_state")
        if (
            not isinstance(full_hpo_state, Mapping)
            or full_hpo_state.get(bundle.recipe_id) != hpo.state_fingerprint
        ):
            raise DiscoveryControllerError(
                "full-HPO state disagrees with the frozen selection manifest"
            )
        checkpoints = manifest.get("selected_checkpoints")
        selected = (
            checkpoints.get(bundle.recipe_id)
            if isinstance(checkpoints, Mapping) else None
        )
        current = self._selected_checkpoint_identity(hpo)
        if not isinstance(selected, Mapping) or canonical_hash(selected) != canonical_hash(current):
            raise DiscoveryControllerError(
                "selected checkpoint identity disagrees with the frozen manifest"
            )
        checkpoint_sha256 = current.get("artifact_sha256")
        if not isinstance(checkpoint_sha256, str) or not checkpoint_sha256:
            raise DiscoveryControllerError(
                "frozen selected checkpoint has no content digest"
            )
        return manifest_hash, checkpoint_sha256

    # ----------------------------------------------------------- budget helpers
    def _budget_exhausted_summary(
        self,
        *,
        stage: str,
        exact_failure: str,
        generations_completed: int = 0,
        bundles: Mapping[str, RecipeBundle] | None = None,
        promoted: Sequence[str] = (),
        full_results: Mapping[str, HPORunResult] | None = None,
        confirmed: Sequence[str] = (),
        selection_manifest_hash: str | None = None,
    ) -> DiscoveryRunSummary:
        """Persist a terminal, idempotent budget stop instead of crashing."""
        if not exact_failure.strip():
            exact_failure = "approved global budget could not reserve the requested stage"
        exact_failure = sanitize_persisted_diagnostic(exact_failure)
        bundles = bundles or {}
        full_results = full_results or {}
        self._persist_budget()
        summary = DiscoveryRunSummary(
            problem_id=self.problem.problem_id,
            termination_reason=TerminationReason.BUDGET_EXHAUSTED,
            generations_completed=generations_completed,
            proposal_ids=tuple(
                item.proposal_id
                for item in self.store.list_proposals(self.problem.problem_id)
            ),
            viable_recipe_ids=self._faithfully_screened_recipe_ids(bundles),
            promoted_recipe_ids=tuple(promoted),
            full_hpo_recipe_ids=tuple(full_results),
            confirmed_recipe_ids=tuple(confirmed),
            final_evaluation_ids=(),
            budget_usage=self.budget.usage(),
            state_path=str(self.store.path),
            selection_manifest_hash=selection_manifest_hash,
            budget_breaches=self._budget_breaches(),
            pending_hypothesis_ids=self._pending_hypothesis_ids(),
            scientific_qualification=self.problem.scientific_qualification,
            confirmation_decisions=self._confirmation_decisions(),
        )
        termination_payload = {
            **summary.to_dict(),
            "budget_exhausted_stage": stage,
            "exact_failure": exact_failure,
            "budget_snapshot_hash": self.budget.snapshot()["content_hash"],
        }
        self.store.put_operational_artifact(
            self.problem.problem_id,
            "budget_exhaustion",
            self._termination_identity(),
            termination_payload,
        )
        self.store.put_operational_artifact(
            self.problem.problem_id, "termination", self._termination_identity(), summary.to_dict()
        )
        self._write_json(self._run_summary_path(), summary.to_dict())
        return summary

    def _apply_generation_budget_reallocation(
        self,
        generation_number: int,
        decision: PromotionDecision,
        bundles: Mapping[str, RecipeBundle],
    ) -> None:
        """Turn each metric decision into durable future-work allocations.

        These allocations remain unsubmitted: they expose the next full-HPO
        envelope and let the controller deterministically stop dominated
        families.  Actual HPO retires the plan and creates a separately
        charged execution allocation, so planned and consumed work cannot be
        double-counted.
        """
        artifact_id = f"generation-{generation_number}"
        existing = self.store.get_artifact(
            self.problem.problem_id, "budget_reallocation", artifact_id
        )
        if existing is not None:
            if (
                existing.get("decision_hash") != decision.content_hash
                or tuple(existing.get("selected_recipe_ids", ()))
                != decision.selected_recipe_ids
                or tuple(existing.get("eligible_recipe_ids", ()))
                != decision.eligible_recipe_ids
            ):
                raise DiscoveryControllerError(
                    f"generation {generation_number} budget reallocation changed on replay"
                )
            return

        prefix = "full_hpo/planned/"
        current_prefix = f"{prefix}generation-{generation_number}/"
        # Redirect prior-generation capacity before describing the new wave.
        prior_categories = sorted({
            item.category_path
            for item in self.budget.allocations()
            if item.outcome is None
            and item.category_path.startswith(prefix)
            and not item.category_path.startswith(current_prefix)
        })
        for category in prior_categories:
            self.budget.stop_unsubmitted_family(
                category,
                reason=(
                    f"generation {generation_number} evidence superseded the prior "
                    "future-work allocation"
                ),
            )

        selected = set(decision.selected_recipe_ids)
        planned_ids: list[str] = []
        stopped_ids: list[str] = []
        algorithm_count = len(tuple(dict.fromkeys(self.config.optimizer_race))) or 1
        for recipe_id in sorted(decision.eligible_recipe_ids):
            if recipe_id not in bundles:
                raise DiscoveryControllerError(
                    f"promotion decision names unknown recipe {recipe_id!r}"
                )
            estimate = self._estimate(
                "full_hpo",
                profile=bundles[recipe_id].resource_profile,
                multiplier=float(self.config.full_hpo_trials * algorithm_count),
            )
            allocation_id = f"planned-family-{generation_number}-{recipe_id}"
            category = f"{current_prefix}{recipe_id}"
            self.budget.propose(
                allocation_id,
                category,
                estimate,
                job_count=(
                    self.config.full_hpo_trials
                    * algorithm_count
                    * self._physical_command_count("full_hpo")
                ),
                metadata={
                    "generation_number": generation_number,
                    "recipe_id": recipe_id,
                    "decision_hash": decision.content_hash,
                    "selected": recipe_id in selected,
                },
            )
            planned_ids.append(allocation_id)
            if recipe_id not in selected:
                self.budget.stop_unsubmitted_family(
                    category,
                    reason=(
                        f"generation {generation_number} evidence did not select this "
                        "recipe family for future full HPO"
                    ),
                )
                stopped_ids.append(allocation_id)
        self._persist_budget()
        self.store.put_artifact(
            self.problem.problem_id,
            "budget_reallocation",
            artifact_id,
            {
                "generation_number": generation_number,
                "decision_hash": decision.content_hash,
                "selected_recipe_ids": decision.selected_recipe_ids,
                "eligible_recipe_ids": decision.eligible_recipe_ids,
                "planned_allocation_ids": tuple(planned_ids),
                "stopped_allocation_ids": tuple(sorted(stopped_ids)),
                "superseded_category_paths": tuple(prior_categories),
            },
        )

    def _finalize_generation(
        self,
        generation_number: int,
        packet: ResearchEvidencePacket,
        decision: PromotionDecision,
        bundles: Mapping[str, RecipeBundle],
        results_by_recipe: Mapping[str, Sequence[ExperimentResult]],
    ) -> list[float]:
        """Commit a generation as a replayable set of immutable facts.

        SQLite rows and files cannot share one transaction.  The stage lease
        therefore acts as a tiny write-ahead protocol: every constituent is
        immutable and idempotent, and a final manifest authenticates all of
        them before the stage is marked complete.  A crash at any earlier
        boundary simply replays the same writes after lease expiry.
        """
        if packet.generation_number != generation_number:
            raise DiscoveryControllerError(
                "generation finalization packet number does not match its scope"
            )
        packet_payload = packet.to_dict()
        promotion_payload = self._promotion_payload(decision)
        stage_input = {
            "generation_number": generation_number,
            "packet_hash": canonical_hash(packet_payload),
            "decision_hash": decision.content_hash,
            "promotion_hash": canonical_hash(promotion_payload),
        }
        lease = self._acquire_stage(
            "generation_finalization", str(generation_number), stage_input
        )
        manifest_path = self._generation_finalization_path(generation_number)
        if lease.completed_before_claim:
            manifest = self._read_authenticated_json(
                manifest_path,
                expected_hash=lease.completed_output_hash,
                description=f"generation {generation_number} finalization manifest",
            )
            self._verify_generation_finalization(
                generation_number,
                packet_payload,
                promotion_payload,
                manifest,
            )
            return self._rebuild_best_history()

        try:
            # Commit the prompt packet first.  Its SQLite copy lets a takeover
            # find and finish a generation even if the process died before the
            # mirrored file was renamed into place.
            self.store.record_generation(self.problem.problem_id, packet)
            self._write_json_immutable(self._packet_path(generation_number), packet_payload)

            self.store.record_promotion(
                self.problem.problem_id,
                f"generation-{generation_number}",
                generation_number,
                promotion_payload,
            )

            best_value = (
                self._best_primary(decision.selected_recipe_ids, results_by_recipe)
                if decision.selected_recipe_ids else None
            )
            best_entry = {
                "generation_number": generation_number,
                "decision_hash": decision.content_hash,
                "primary_metric": self.problem.primary_metric.name,
                "direction": self.problem.primary_metric.direction.value,
                "value": best_value,
                "objective_frontier": self._objective_frontier(
                    item.metrics for item in packet.experiment_results
                    if item.faithful and item.status == ExperimentStatus.COMPLETED
                ),
            }
            self._write_json_immutable(
                self._best_history_entry_path(generation_number), best_entry
            )

            self._apply_generation_budget_reallocation(
                generation_number, decision, bundles
            )
            # Re-persist after every idempotent reallocation path so the
            # manifest always names an SQLite-authenticated budget snapshot.
            self._persist_budget()
            budget_snapshot = self.budget.snapshot()
            budget_snapshot_id = canonical_hash(budget_snapshot)[:20]
            budget_snapshot_payload = self.store.get_budget_snapshot(
                self.problem.problem_id, budget_snapshot_id
            )
            if budget_snapshot_payload is None:
                raise DiscoveryControllerError(
                    "generation budget snapshot was not durably persisted"
                )
            reallocation = self.store.get_artifact(
                self.problem.problem_id,
                "budget_reallocation",
                f"generation-{generation_number}",
            )
            if reallocation is None:
                raise DiscoveryControllerError(
                    "generation budget reallocation was not durably persisted"
                )

            manifest = {
                "version": 1,
                "generation_number": generation_number,
                "packet_hash": canonical_hash(packet_payload),
                "promotion_hash": canonical_hash(promotion_payload),
                "decision_hash": decision.content_hash,
                "best_history_entry_hash": canonical_hash(best_entry),
                "budget_reallocation_hash": canonical_hash(reallocation),
                "budget_snapshot_id": budget_snapshot_id,
                "budget_snapshot_hash": canonical_hash(budget_snapshot_payload),
            }
            self._write_json_immutable(manifest_path, manifest)
            self.store.put_artifact(
                self.problem.problem_id,
                "generation_finalization",
                str(generation_number),
                manifest,
            )
            self._verify_generation_finalization(
                generation_number,
                packet_payload,
                promotion_payload,
                manifest,
            )
            lease.complete(canonical_hash(manifest))
            return self._rebuild_best_history()
        except BaseException as exc:
            lease.fail(f"{type(exc).__name__}: {exc}")
            raise

    def _verify_generation_finalization(
        self,
        generation_number: int,
        packet_payload: Mapping[str, Any],
        promotion_payload: Mapping[str, Any],
        manifest: Mapping[str, Any],
    ) -> None:
        """Verify every constituent named by a completed finalization."""
        expected_scalars = {
            "version": 1,
            "generation_number": generation_number,
            "packet_hash": canonical_hash(packet_payload),
            "promotion_hash": canonical_hash(promotion_payload),
            "decision_hash": promotion_payload.get("content_hash"),
        }
        changed = [
            name for name, value in expected_scalars.items()
            if manifest.get(name) != value
        ]
        if changed:
            raise DiscoveryControllerError(
                "generation finalization manifest identity changed: "
                + ", ".join(changed)
            )

        stored_packet = self.store.get_generation_payload(
            self.problem.problem_id, generation_number
        )
        if stored_packet is None or canonical_hash(stored_packet) != manifest.get("packet_hash"):
            raise DiscoveryControllerError(
                "generation prompt packet disagrees with its finalization manifest"
            )
        file_packet = self._read_json_object(
            self._packet_path(generation_number),
            description=f"generation {generation_number} prompt packet",
        )
        if canonical_hash(file_packet) != manifest.get("packet_hash"):
            raise DiscoveryControllerError(
                "generation prompt packet file disagrees with its finalization manifest"
            )

        stored_promotion = self.store.get_promotion_payload(
            self.problem.problem_id, f"generation-{generation_number}"
        )
        if (
            stored_promotion is None
            or canonical_hash(stored_promotion) != manifest.get("promotion_hash")
        ):
            raise DiscoveryControllerError(
                "generation promotion disagrees with its finalization manifest"
            )

        best_entry = self._read_json_object(
            self._best_history_entry_path(generation_number),
            description=f"generation {generation_number} best-history entry",
        )
        if canonical_hash(best_entry) != manifest.get("best_history_entry_hash"):
            raise DiscoveryControllerError(
                "generation best-history entry disagrees with its finalization manifest"
            )

        reallocation = self.store.get_artifact(
            self.problem.problem_id,
            "budget_reallocation",
            f"generation-{generation_number}",
        )
        if (
            reallocation is None
            or canonical_hash(reallocation) != manifest.get("budget_reallocation_hash")
        ):
            raise DiscoveryControllerError(
                "generation budget reallocation disagrees with its finalization manifest"
            )
        snapshot_id = manifest.get("budget_snapshot_id")
        if not isinstance(snapshot_id, str) or not snapshot_id:
            raise DiscoveryControllerError(
                "generation finalization manifest has no budget snapshot identity"
            )
        snapshot = self.store.get_budget_snapshot(
            self.problem.problem_id, snapshot_id
        )
        if (
            snapshot is None
            or canonical_hash(snapshot) != manifest.get("budget_snapshot_hash")
        ):
            raise DiscoveryControllerError(
                "generation budget snapshot disagrees with its finalization manifest"
            )
        stored_manifest = self.store.get_artifact(
            self.problem.problem_id,
            "generation_finalization",
            str(generation_number),
        )
        if stored_manifest is None or canonical_hash(stored_manifest) != canonical_hash(manifest):
            raise DiscoveryControllerError(
                "generation finalization file disagrees with its immutable store record"
            )

    def _retire_planned_family_allocations(self, *, reason: str) -> None:
        categories = sorted({
            item.category_path
            for item in self.budget.allocations()
            if item.outcome is None
            and item.category_path.startswith("full_hpo/planned/")
        })
        for category in categories:
            self.budget.stop_unsubmitted_family(category, reason=reason)
        if categories:
            self._persist_budget()

    def _acquire_stage(
        self, stage: str, scope_id: str, input_payload: Mapping[str, Any]
    ) -> _StageLease:
        claim = self.store.claim_stage(
            self.problem.problem_id, stage, scope_id, self.owner,
            input_hash=canonical_hash(input_payload),
            lease_seconds=self.config.stage_lease_seconds,
        )
        if claim.disposition == ClaimDisposition.BUSY:
            raise DiscoveryControllerError(
                f"stage {stage}/{scope_id} is leased by another live controller"
            )
        return _StageLease(self.store, claim, self.config.stage_lease_seconds)

    def _physical_command_count(
        self,
        phase: str,
        *,
        checkpoint_only: bool = False,
        gate_plan: ExperimentPlan | None = None,
        generated_confirmation_fold: bool = False,
    ) -> int:
        """Return the maximum command/job submissions in one logical attempt."""
        if (phase == "full_hpo" and self.execution_revision is not None
                and self.execution_revision.policy.repair is not None
                and self.execution_revision.policy.repair.evaluation_only):
            return len(self.problem.validation_policy.exploration_split_names)
        if checkpoint_only and phase == "baseline_verification":
            return len(self.problem.validation_policy.exploration_split_names)
        if checkpoint_only or phase == "final_evaluation":
            return 1
        if phase == "static_checks":
            policy = self.gate_runner.policy
            count = sum(
                (
                    len(policy.formatting_commands),
                    len(policy.static_analysis_commands),
                    len(policy.focused_test_commands),
                )
            )
            # The configured dependency checker is one additional bounded
            # command. During planning the proposal is unknown, so retain its
            # worst-case slot; compilation can use the exact typed plan.
            has_configured_dependency_command = isinstance(
                self.gate_runner.dependency_checker, ConfiguredDependencyChecker
            )
            if has_configured_dependency_command and (
                gate_plan is None or bool(gate_plan.dependency_changes)
            ):
                count += 1
            return count
        if phase == "smoke_tests":
            if not self.gate_runner.policy.run_runtime:
                return 0
            return 1 + int(self.gate_runner.policy.run_evaluation_parser) * len(
                self.problem.validation_policy.exploration_split_names
            )
        if phase in {
            "baseline_verification",
            "micro_hpo",
            "composition",
            "full_hpo",
            "confirmation",
        }:
            # Baseline/trial/confirmation use train + standalone evaluation.
            # Generated confirmation additionally runs one hash-pinned trusted
            # partitioner after reservation and before either consumer.
            return (2 if phase == "confirmation" else 1 + len(
                self.problem.validation_policy.exploration_split_names
            )) + int(
                phase == "confirmation" and generated_confirmation_fold
            )
        raise DiscoveryControllerError(
            f"no physical command-count contract for phase {phase!r}"
        )

    def _gate_executor_capability(self, name: str) -> bool:
        """Return one exact command-backend accounting capability."""
        value = getattr(self.gate_runner.command_executor, name, False)
        if type(value) is not bool:
            raise DiscoveryControllerError(
                f"gate command executor capability {name!r} must be boolean"
            )
        return value

    def _static_gate_scheduler_job_count(
        self, gate_plan: ExperimentPlan | None = None,
    ) -> int:
        """Count static gate commands only when a scheduler submits them."""
        if not self._gate_executor_capability("commands_consume_scheduler_jobs"):
            return 0
        return self._physical_command_count("static_checks", gate_plan=gate_plan)

    @staticmethod
    def _evaluator_execution_envelope(
        evaluator: Any,
        *,
        role: str,
    ) -> TrainerExecutionEnvelope:
        envelope = getattr(evaluator, "execution_envelope", None)
        if not isinstance(envelope, TrainerExecutionEnvelope):
            raise DiscoveryControllerError(
                f"{role} must expose a typed TrainerExecutionEnvelope"
            )
        return envelope

    def _validate_physical_execution_envelopes(self) -> None:
        """Fail before execution when physical work lacks a trusted hard cap."""
        required: list[tuple[str, Any]] = []
        if self.trial_evaluator is not None:
            required.append(("trial evaluator", self.trial_evaluator))
        if self.config.verify_baseline and self.baseline_evaluator is not None:
            required.append(("baseline evaluator", self.baseline_evaluator))
        if (
            self.config.confirmation_enabled or self.config.final_evaluation_enabled
        ) and self.phase_evaluator is not None:
            required.append(("phase evaluator", self.phase_evaluator))
        for role, evaluator in required:
            envelope = self._evaluator_execution_envelope(evaluator, role=role)
            if not envelope.operator_authored:
                raise DiscoveryControllerError(
                    f"{role} has only an implicit timeout; execute requires an "
                    "operator-authored finite trial execution envelope"
                )
            wall_limit = (
                self.problem.training_constraints.max_wall_time_seconds_per_run
            )
            if (
                wall_limit is not None
                and envelope.total_wall_time_seconds > wall_limit
            ):
                raise DiscoveryControllerError(
                    f"{role} execution envelope "
                    f"{envelope.total_wall_time_seconds:g}s exceeds training "
                    "max_wall_time_seconds_per_run "
                    f"{wall_limit:g}s"
                )

        dimensions = set(self.budget.dimensions)
        hardware = self.problem.hardware_limits
        if required and "gpu_hours" in dimensions and hardware.accelerator_count is None:
            raise DiscoveryControllerError(
                "gpu_hours accounting requires an operator-declared "
                "hardware.accelerator_count"
            )
        if required and "cpu_hours" in dimensions and hardware.cpu_count is None:
            raise DiscoveryControllerError(
                "cpu_hours accounting requires an operator-declared hardware.cpu_count"
            )

    def _phase_execution_evaluator(self, phase: str) -> Any | None:
        if phase in {"micro_hpo", "composition", "full_hpo"}:
            return self.trial_evaluator
        if phase in {"confirmation", "final_evaluation"}:
            return self.phase_evaluator
        return None

    def _hard_execution_estimate(
        self,
        phase: str,
        *,
        execution_evaluator: Any | None = None,
        gate_plan: ExperimentPlan | None = None,
        generated_confirmation_fold: bool = False,
    ) -> Mapping[str, float]:
        """Derive a conservative per-attempt cost from wall time and hardware."""
        if phase in {"static_checks", "smoke_tests"}:
            command_count = self._physical_command_count(
                phase, gate_plan=gate_plan
            )
            baseline_seconds = (
                float(self.gate_runner.policy.command_timeout_seconds)
                * command_count
            )
            if not baseline_seconds:
                return MappingProxyType({})
            upper_bound = getattr(
                self.gate_runner.command_executor,
                "resource_upper_bound_seconds",
                None,
            )
            if (
                self._gate_executor_capability("commands_consume_scheduler_jobs")
                and not callable(upper_bound)
            ):
                raise DiscoveryControllerError(
                    "scheduler-backed feasibility execution must expose a "
                    "resource_upper_bound_seconds contract"
                )
            seconds = (
                upper_bound(
                    time_limit_seconds=(
                        self.gate_runner.policy.command_timeout_seconds
                    ),
                    command_count=command_count,
                )
                if callable(upper_bound)
                else baseline_seconds
            )
            seconds = self._validate_resource_upper_bound(
                seconds,
                baseline_seconds=baseline_seconds,
                role="feasibility command executor",
            )
            hardware = self.problem.hardware_limits
            hard = {"wall_time_seconds": seconds}
            # Runtime smoke exercises the trainer's declared accelerator
            # envelope. Static commands also reserve accelerator time when a
            # remote command backend obtains accelerator-bearing scheduler
            # allocations for every feasibility command.
            if (
                (
                    phase == "smoke_tests"
                    or (
                        phase == "static_checks"
                        and self._gate_executor_capability(
                            "commands_reserve_accelerators"
                        )
                    )
                )
                and hardware.accelerator_count is not None
            ):
                hard["gpu_hours"] = (
                    seconds * hardware.accelerator_count / 3600.0
                )
            if hardware.cpu_count is not None:
                hard["cpu_hours"] = seconds * hardware.cpu_count / 3600.0
            return MappingProxyType(hard)
        evaluator = (
            execution_evaluator
            if execution_evaluator is not None
            else self._phase_execution_evaluator(phase)
        )
        envelope = getattr(evaluator, "execution_envelope", None)
        if not isinstance(envelope, TrainerExecutionEnvelope):
            return MappingProxyType({})
        baseline_seconds = envelope.total_wall_time_seconds
        upper_bound = getattr(evaluator, "resource_upper_bound_seconds", None)
        seconds = (
            upper_bound(command_count=self._physical_command_count(
                phase,
                generated_confirmation_fold=generated_confirmation_fold,
            ))
            if callable(upper_bound)
            else baseline_seconds
        )
        seconds = self._validate_resource_upper_bound(
            seconds,
            baseline_seconds=baseline_seconds,
            role=f"{phase} evaluator",
        )
        hardware = self.problem.hardware_limits
        hard = {"wall_time_seconds": seconds}
        if hardware.accelerator_count is not None:
            hard["gpu_hours"] = seconds * hardware.accelerator_count / 3600.0
        if hardware.cpu_count is not None:
            hard["cpu_hours"] = seconds * hardware.cpu_count / 3600.0
        return MappingProxyType(hard)

    @staticmethod
    def _validate_resource_upper_bound(
        value: Any,
        *,
        baseline_seconds: float,
        role: str,
    ) -> float:
        """Reject unbounded or under-reserved execution-provider estimates."""
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < float(baseline_seconds)
        ):
            raise DiscoveryControllerError(
                f"{role} returned an invalid resource upper bound"
            )
        return float(value)

    def _estimate(
        self,
        phase: str,
        *,
        profile: ResourceProfile | None = None,
        multiplier: float = 1.0,
        execution_evaluator: Any | None = None,
        gate_plan: ExperimentPlan | None = None,
        generated_confirmation_fold: bool = False,
    ) -> dict[str, float]:
        configured = self.config.phase_estimates.get(phase, {})
        hard_execution = self._hard_execution_estimate(
            phase,
            execution_evaluator=execution_evaluator,
            gate_plan=gate_plan,
            generated_confirmation_fold=generated_confirmation_fold,
        )
        result: dict[str, float] = {}
        has_profile = profile is not None
        profile = profile or ResourceProfile()
        for dimension in self.budget.dimensions:
            if dimension in configured:
                value = configured[dimension]
                if has_profile and dimension in ResourceProfile.__dataclass_fields__:
                    profiled = getattr(profile, dimension)
                    if isinstance(profiled, (int, float)) and not isinstance(profiled, bool):
                        # Operator phase values may reserve extra headroom, but
                        # cannot erase a trusted adapter/compiled-recipe cost.
                        value = max(float(value), float(profiled))
            elif dimension in ResourceProfile.__dataclass_fields__:
                raw = getattr(profile, dimension)
                value = 0.0 if raw is None else float(raw)
            elif dimension == "llm_calls" and phase == "llm_research":
                value = 1.0
            else:
                raise DiscoveryControllerError(
                    f"no fail-closed estimate for budget dimension {dimension!r} in phase {phase!r}"
                )
            value = max(float(value), float(hard_execution.get(dimension, 0.0)))
            result[dimension] = float(value) * multiplier
        return result

    def _account_context_building(self) -> None:
        """Idempotently reserve and consume the trusted context-build estimate."""
        allocation_id = "context-building"
        estimate = self._estimate("context_building")
        self._begin_allocation(allocation_id, "context_building", estimate)
        self._finish_allocation(allocation_id, estimate, BudgetState.COMPLETED)

    def _begin_allocation(
        self,
        allocation_id: str,
        category: str,
        estimate: Mapping[str, float],
        *,
        job_count: int = 0,
        exploration: bool = False,
        metadata: Mapping[str, Any] | None = None,
        reserve_only: bool = False,
    ) -> None:
        recipe_execution.check_controller_handoff()
        if job_count:
            self._require_trainer_resource_estimate(estimate, category=category)
        if self._budget_breaches():
            raise BudgetExceededError(
                "a prior measured budget breach permanently closed this discovery run"
            )
        allocation = self.budget.propose(
            allocation_id,
            category,
            estimate,
            job_count=job_count,
            exploration=exploration,
            metadata=metadata,
        )
        self._persist_budget()
        if allocation.outcome is not None:
            return
        try:
            allocation = self.budget.reserve(allocation_id)
            self._persist_budget()
            if reserve_only:
                return
            allocation = self.budget.submit(allocation_id)
            self._persist_budget()
            self.budget.mark_running(allocation_id)
            self._persist_budget()
        except BudgetConcurrencyError as exc:
            self._release_unsubmitted_reservation(allocation_id)
            self._persist_budget()
            raise ExecutionControlPlaneError(
                "active work must be reconciled before another submission: " + str(exc)
            ) from exc
        except BudgetExceededError:
            self._release_unsubmitted_reservation(allocation_id)
            self._persist_budget()
            raise

    def _require_trainer_resource_estimate(
        self,
        estimate: Mapping[str, float],
        *,
        category: str,
    ) -> None:
        """Reject physical work whose tracked resource reservation is unknown."""
        consumed_dimensions = {
            "gpu_hours", "cpu_hours", "wall_time_seconds",
            "peak_gpu_memory_bytes", "peak_cpu_memory_bytes",
            "checkpoint_bytes", "inference_latency_ms",
            "inference_memory_bytes", "disk_bytes",
        }
        time_dimensions = {"gpu_hours", "cpu_hours", "wall_time_seconds"}
        tracked_time = time_dimensions.intersection(self.budget.dimensions)
        if not tracked_time or not any(
            float(estimate.get(name, 0.0)) > 0 for name in tracked_time
        ):
            raise DiscoveryControllerError(
                f"physical work in {category!r} requires a positive fail-closed "
                "gpu_hours, cpu_hours, or wall_time_seconds reservation"
            )
        missing = []
        for name in self.budget.dimensions:
            if name not in consumed_dimensions:
                continue
            value = float(estimate.get(name, 0.0))
            if value > 0:
                continue
            if (
                name in {"gpu_hours", "peak_gpu_memory_bytes"}
                and self.problem.hardware_limits.accelerator_count == 0
            ):
                continue
            missing.append(name)
        if missing:
            raise DiscoveryControllerError(
                f"physical work in {category!r} has no positive fail-closed "
                f"estimate for tracked resource dimension(s): {sorted(missing)}"
            )

    def _release_unsubmitted_reservation(self, allocation_id: str) -> None:
        """Release one allocation only when no scheduler launch occurred."""
        try:
            allocation = self.budget.get(allocation_id)
        except KeyError:
            return
        if allocation.outcome is not None:
            return
        if allocation.state in {BudgetState.PROPOSED, BudgetState.RESERVED}:
            self.budget.cancel_unsubmitted(
                allocation_id,
                reason="budget rejection released work before submission",
            )

    def _next_allocation_id(self, base: str) -> str:
        """Return a stable ID, allocating a charged retry after terminal work."""
        matches = [
            item for item in self.budget.allocations()
            if item.allocation_id == base or item.allocation_id.startswith(base + "-retry-")
        ]
        if not matches:
            return base
        originals = [item for item in matches if item.allocation_id == base or not item.allocation_id.endswith("-evaluation")]
        for original in sorted(originals, key=lambda item: item.allocation_id, reverse=True):
            debit = self.store.get_artifact(
                self.problem.problem_id, "evaluation_continuation_budget", original.allocation_id)
            if debit is not None:
                continued = original.allocation_id + "-evaluation"
                self._standalone_evaluation_debit(continued)
                return continued
        active = [item for item in matches if item.outcome is None]
        if active:
            return sorted(active, key=lambda item: item.allocation_id)[-1].allocation_id
        return f"{base}-retry-{len(matches)}"

    @staticmethod
    def _is_sha256(value: Any) -> bool:
        """Return whether ``value`` is one canonical lowercase SHA-256 digest."""
        return (
            isinstance(value, str)
            and len(value) == 64
            and all(character in "0123456789abcdef" for character in value)
        )

    def _recover_paid_static_phase(
        self, bundle: RecipeBundle, smoke_allocation_id: str,
    ) -> tuple[str, tuple[GateResult, ...]] | None:
        """Keep a paid static phase paired with its still-live smoke reservation.

        Advancing just the completed static allocation ID would change the shared
        attempt identity beneath a pending/running smoke job. Join the retained
        phase to its original allocations and authenticated scheduler receipts.
        """
        try:
            smoke = self.budget.get(smoke_allocation_id)
        except KeyError:
            return None
        logical_id = smoke.metadata.get("scheduler_logical_attempt_id")
        if smoke.outcome is not None or not logical_id:
            return None
        record = self.store.get_quarantined_observation(
            self.problem.problem_id, logical_id + "-static",
        )
        if record is None:
            return None
        value = record["payload"]
        if (record["phase"] != "feasibility_static_phase"
                or value.get("bundle_hash") != bundle.content_hash
                or value.get("smoke_allocation_id") != smoke_allocation_id):
            raise DiscoveryControllerError("paid static phase differs from its active recipe/reservation")
        static = self.budget.get(value["static_allocation_id"])
        if static.outcome is None:
            return None
        paid = self._settled_static_gate_receipts(logical_id)
        receipt = self.scheduler_reconciliation_receipt
        if not paid or receipt is None:
            raise DiscoveryControllerError("paid static recovery requires authenticated scheduler reconciliation")
        jobs = receipt.observed_state.get("jobs", ())
        for request_id, digest in paid.items():
            matching = [job for job in jobs if isinstance(job, Mapping)
                        and job.get("request_identity") == request_id]
            if (len(matching) != 1
                    or matching[0].get("logical_attempt_id") != logical_id
                    or matching[0].get("scheduler_resource_receipt_sha256") != digest
                    or matching[0].get("state") not in {"Complete", "Error", "Canceled", "Timeout", "Preempted"}):
                raise DiscoveryControllerError("paid static command differs from its terminal scheduler receipt")
        results = tuple(GateResult(**{
            **item, "status": GateStatus(item["status"]),
            "command_argv": tuple(item.get("command_argv", ())),
            "resource_usage": ResourceProfile.from_dict(item.get("resource_usage", {})),
        }) for item in value["results"])
        return static.allocation_id, results

    def _settled_static_gate_receipts(self, logical_id: str) -> Mapping[str, str]:
        """Identify paid static commands by durable phase and exact receipt joins.

        Never subtract anonymous resource totals from a scheduler census. The
        phase's allocation, immutable observation and each physical receipt
        must agree before already-consumed work can be excluded from recovery.
        """
        observations = [
            row for row in self.store.list_quarantined_observations(
                self.problem.problem_id, phase="feasibility_static_phase",
            )
            if row["observation_id"] == logical_id + "-static"
        ]
        if not observations:
            return {}
        if len(observations) != 1:
            raise DiscoveryControllerError("ambiguous completed static gate evidence")
        value = observations[0]["payload"]
        try:
            static = self.budget.get(value["static_allocation_id"])
            smoke = self.budget.get(value["smoke_allocation_id"])
        except (KeyError, TypeError) as exc:
            raise DiscoveryControllerError("static gate evidence lacks its allocations") from exc
        if static.outcome is None:
            # A crash between evidence persistence and settlement leaves both
            # reservations active; their complete census still applies.
            return {}
        identity = "gate-" + canonical_hash({
            "static_allocation_id": static.allocation_id,
            "smoke_allocation_id": smoke.allocation_id,
            "bundle_hash": value.get("bundle_hash"),
        })[:32]
        recipe = static.category_path.removeprefix("static_checks/")
        # Review the complete allocation binding as one fail-closed boundary.
        if (
            identity != logical_id  # pylint: disable=too-many-boolean-expressions
            or value.get("problem_fingerprint") != self.problem.canonical_fingerprint
            or static.category_path != "static_checks/" + recipe
            or smoke.category_path != "smoke_tests/" + recipe
            or static.parent_id is not None or smoke.parent_id is not None
            or dict(static.metadata) != {"scheduler_logical_attempt_id": logical_id}
            or dict(smoke.metadata) != dict(static.metadata)
            or static.outcome not in {BudgetState.COMPLETED, BudgetState.FAILED}
            or value.get("outcome") != static.outcome.value
            or value.get("actual") != dict(static.actual)
        ):
            raise DiscoveryControllerError("completed static gate accounting changed")
        results = value.get("results")
        if not isinstance(results, (list, tuple)):
            raise DiscoveryControllerError("static gate evidence lacks command results")
        paid: dict[str, str] = {}
        for result in results:
            if not isinstance(result, Mapping):
                raise DiscoveryControllerError("invalid static gate result")
            evidence = result.get("execution_evidence", {})
            if not (result.get("command_argv") or result.get("resource_provenance") or evidence):
                continue
            if not isinstance(evidence, Mapping):
                raise DiscoveryControllerError("invalid static command receipt evidence")
            request_id = evidence.get("request_identity")
            digest = evidence.get("resource_receipt_hash")
            if (not self._is_sha256(request_id) or not self._is_sha256(digest)
                    or request_id in paid):
                raise DiscoveryControllerError("static command lacks a unique authenticated receipt")
            paid[request_id] = digest
        if len(paid) != static.job_count:
            raise DiscoveryControllerError("completed static physical census is incomplete")
        return MappingProxyType(paid)

    def _scheduler_retryable_logical_attempts(
        self,
        *,
        accounting_only_logical_ids: frozenset[str] = frozenset(),
    ) -> Mapping[str, Mapping[str, Any]]:
        """Authenticate retryable logical attempts and their exact resource use.

        A train/evaluate logical attempt may span multiple scheduler jobs.  A
        retry is therefore authorized only after every terminal job carrying
        that logical identity has a hash-bound resource receipt; accounting is
        summed across the complete attempt, including jobs that completed
        before a later command timed out or was preempted.

        The optional IDs extend accounting coverage to completed sibling
        trials. They are not retry authority; only terminal-budget settlement
        uses this argument, after independently identifying a retryable root.
        """
        # pylint: disable=too-many-boolean-expressions
        receipt = self.scheduler_reconciliation_receipt
        if receipt is None:
            return MappingProxyType({})
        recovery = receipt.observed_state.get("logical_attempt_recovery")
        if recovery is None:
            # Third-party scheduler providers are not required to implement
            # the optional logical-attempt recovery extension.
            return MappingProxyType({})
        if not isinstance(recovery, Mapping) or set(recovery) != {
            "protocol", "attempts",
        }:
            raise DiscoveryControllerError(
                "scheduler logical-attempt recovery receipt has an invalid schema"
            )
        if recovery["protocol"] != LOGICAL_ATTEMPT_RECOVERY_PROTOCOL:
            raise DiscoveryControllerError(
                "scheduler logical-attempt recovery protocol is unsupported"
            )
        attempts = recovery["attempts"]
        if isinstance(attempts, (str, bytes)) or not isinstance(attempts, Sequence):
            raise DiscoveryControllerError(
                "scheduler logical-attempt recovery entries are invalid"
            )
        if not attempts and not accounting_only_logical_ids:
            return MappingProxyType({})
        jobs = receipt.observed_state.get("jobs")
        if isinstance(jobs, (str, bytes)) or not isinstance(jobs, Sequence):
            raise DiscoveryControllerError(
                "scheduler logical-attempt recovery lacks exact job receipts"
            )
        jobs_by_request: dict[str, Mapping[str, Any]] = {}
        for job in jobs:
            if not isinstance(job, Mapping):
                raise DiscoveryControllerError(
                    "scheduler reconciliation contains an invalid job receipt"
                )
            request_identity = job.get("request_identity")
            if (
                not self._is_sha256(request_identity)
                or request_identity in jobs_by_request
            ):
                raise DiscoveryControllerError(
                    "scheduler reconciliation job identity is invalid or duplicated"
                )
            jobs_by_request[request_identity] = job

        retryable: set[str] = set()
        seen_requests: set[str] = set()
        for raw in attempts:
            if not isinstance(raw, Mapping) or set(raw) != {
                "logical_attempt_id", "request_identity", "scheduler_state",
                "scheduler_resource_receipt_sha256", "terminal_at_epoch",
            }:
                raise DiscoveryControllerError(
                    "scheduler logical-attempt recovery entry has an invalid schema"
                )
            logical_id = raw["logical_attempt_id"]
            request_id = raw["request_identity"]
            state = raw["scheduler_state"]
            resource_digest = raw["scheduler_resource_receipt_sha256"]
            terminal_at = raw["terminal_at_epoch"]
            if (
                not isinstance(logical_id, str)
                or not logical_id
                or any(
                    character not in
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
                    for character in logical_id
                )
                or not self._is_sha256(request_id)
                or request_id in seen_requests
                or state not in {"Canceled", "Preempted", "Timeout", "NeverSubmitted", "Complete", "Error"}
                or not self._is_sha256(resource_digest)
                or isinstance(terminal_at, bool)
                or not isinstance(terminal_at, (int, float))
                or not math.isfinite(float(terminal_at))
                or terminal_at < 0
            ):
                raise DiscoveryControllerError(
                    "scheduler logical-attempt recovery entry is invalid"
                )
            job = jobs_by_request.get(request_id)
            if (
                job is None
                or job.get("logical_attempt_id") != logical_id
                or job.get("state") != state
                or (
                    state in {"Canceled", "Timeout"}
                    and job.get("timed_out") is not True
                    and not slurm_admin_cancellation.from_job(job)
                )
                or job.get("scheduler_resource_receipt_sha256") != resource_digest
                or job.get("terminal_at_epoch") != terminal_at
            ):
                raise DiscoveryControllerError(
                    "scheduler logical-attempt recovery entry does not match its job"
                )
            seen_requests.add(request_id)
            if (state == "Error" and not slurm_host_deadline.from_job(job)
                    and not slurm_node_failure.startup_from_job(job)
                    and not slurm_node_failure.training_from_job(job) and not is_never_allocated_failure(
                job.get("scheduler_resource_receipt"), sdk_job_id=job.get("sdk_job_id"),
                cpu_count=job.get("requested_cpu_count"), gpu_count=job.get("requested_accelerator_count"),
                created_at_epoch=job.get("created_at_epoch"), deadline_epoch=job.get("deadline_epoch"),
            )):
                raise DiscoveryControllerError("scheduler error has no authenticated recoverable cause")
            if state == "Complete":
                continuation = job.get("evaluation_continuation")
                continuation_fields = {"version", "original_attempt_id", "continuation_attempt_id",
                                       "request_identity", "resource_receipt_sha256", "original_deadline_epoch",
                                       "retired_epoch", "consumed_seconds", "execution_budget_seconds"}
                if isinstance(continuation, Mapping):
                    if continuation.get("version") == 2:
                        continuation_fields.add("unsubmitted_evaluation")
                    elif continuation.get("version") == 3:
                        continuation_fields.add("interrupted_evaluation")
                if (not isinstance(continuation, Mapping)
                        or set(continuation) != continuation_fields
                        or type(continuation["version"]) is not int or continuation["version"] not in {1, 2, 3}
                        or continuation["original_attempt_id"] != logical_id
                        or continuation["continuation_attempt_id"] != logical_id + "-evaluation"
                        or continuation["request_identity"] != request_id
                        or continuation["resource_receipt_sha256"] != resource_digest
                        or continuation["original_deadline_epoch"] != job.get("deadline_epoch")
                        or any(type(continuation[key]) not in (int, float) or not math.isfinite(continuation[key])
                               for key in ("original_deadline_epoch", "retired_epoch", "consumed_seconds", "execution_budget_seconds"))
                        or (continuation["version"] != 3
                            and continuation["retired_epoch"] < continuation["original_deadline_epoch"])
                        or not 0 < continuation["consumed_seconds"] < continuation["execution_budget_seconds"]
                        or job.get("returncode") != 0):
                    raise DiscoveryControllerError("completed-training continuation proof is invalid")
            retryable.add(logical_id)

        retryable.update(accounting_only_logical_ids)
        terminal_states = {
            "Complete", "Error", "Canceled", "Preempted", "Timeout", "NeverSubmitted",
        }
        summaries: dict[str, Mapping[str, Any]] = {}
        for logical_id in sorted(retryable):
            settled_static = self._settled_static_gate_receipts(logical_id)
            matched_static: set[str] = set()
            matching_jobs = [
                job for job in jobs
                if isinstance(job, Mapping)
                and job.get("logical_attempt_id") == logical_id
            ]
            if not matching_jobs:
                raise DiscoveryControllerError(
                    "scheduler logical attempt has no matching job receipts"
                )
            continuations = [job["evaluation_continuation"] for job in matching_jobs if "evaluation_continuation" in job]
            continuation = continuations[0] if len(continuations) == 1 else None
            if continuations:
                if len(continuations) != 1:
                    raise DiscoveryControllerError("evaluation continuation has duplicate training proofs")
                retired = continuation.get("unsubmitted_evaluation")
                if len(matching_jobs) != (2 if retired is not None or continuation["version"] == 3 else 1):
                    raise DiscoveryControllerError("evaluation continuation contains additional original commands")
                if continuation["version"] == 2:
                    if (not isinstance(retired, Mapping)
                            or set(retired) != {"request_identity", "resource_receipt_sha256"}
                            or any(not self._is_sha256(value) for value in retired.values())):
                        raise DiscoveryControllerError("unsubmitted evaluation proof is invalid")
                    other = [job for job in matching_jobs if job["request_identity"] != continuation["request_identity"]]
                    if (len(other) != 1 or other[0].get("state") != "NeverSubmitted"
                            or other[0].get("request_identity") != retired["request_identity"]
                            or other[0].get("scheduler_resource_receipt_sha256") != retired["resource_receipt_sha256"]
                            or other[0].get("deadline_epoch") != continuation["original_deadline_epoch"]
                            or any(other[0].get("scheduler_resource_receipt", {}).get("accounting", {}).get(key) != 0
                                   for key in ("accounted_seconds", "accounted_gpu_seconds", "accounted_cpu_seconds"))):
                        raise DiscoveryControllerError("unsubmitted evaluation does not match its zero-allocation receipt")
                if continuation["version"] == 3:
                    self._validate_interrupted_evaluation_continuation(continuation, matching_jobs)
            totals = {
                "wall_time_seconds": 0.0,
                "gpu_hours": 0.0,
                "cpu_hours": 0.0,
            }
            request_ids: list[str] = []
            resource_digests: list[str] = []
            scheduler_states: list[str] = []
            for job in matching_jobs:
                state = job.get("state")
                request_id = job.get("request_identity")
                resource_digest = job.get("scheduler_resource_receipt_sha256")
                resource_receipt = job.get("scheduler_resource_receipt")
                if (
                    state not in terminal_states
                    or not self._is_sha256(request_id)
                    or not self._is_sha256(resource_digest)
                    or not isinstance(resource_receipt, Mapping)
                    or canonical_hash(resource_receipt) != resource_digest
                    or resource_receipt.get("scheduler_state") != state
                ):
                    raise DiscoveryControllerError(
                        "scheduler logical attempt has unauthenticated resource evidence"
                    )
                accounting = resource_receipt.get("accounting")
                required_accounting = {
                    "basis", "accounted_seconds",
                    "requested_accelerator_count", "accounted_gpu_seconds",
                    "requested_cpu_count", "accounted_cpu_seconds",
                }
                if not isinstance(accounting, Mapping) or set(accounting) != required_accounting:
                    raise DiscoveryControllerError(
                        "scheduler logical attempt resource accounting schema is invalid"
                    )
                seconds = accounting["accounted_seconds"]
                gpu_seconds = accounting["accounted_gpu_seconds"]
                cpu_seconds = accounting["accounted_cpu_seconds"]
                accelerator_count = accounting["requested_accelerator_count"]
                cpu_count = accounting["requested_cpu_count"]
                numeric_seconds = (seconds, gpu_seconds, cpu_seconds)
                invalid_seconds = any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                    or float(value) < 0
                    for value in numeric_seconds
                )
                hardware = self.problem.hardware_limits
                invalid_counts = (
                    isinstance(accelerator_count, bool)
                    or not isinstance(accelerator_count, int)
                    or accelerator_count < 0
                    or (accelerator_count == 0 and hardware.accelerator_count != 0)
                    or isinstance(cpu_count, bool)
                    or not isinstance(cpu_count, int)
                    or cpu_count < 0
                    or (accelerator_count == 0 and cpu_count == 0)
                    or (hardware.cpu_count is not None and cpu_count <= 0)
                )
                if (
                    invalid_seconds
                    or invalid_counts
                    or not isinstance(accounting["basis"], str)
                    or not accounting["basis"]
                    or job.get("requested_accelerator_count") != accelerator_count
                    or job.get("requested_cpu_count") != cpu_count
                    or (
                        hardware.accelerator_count is not None
                        and accelerator_count > hardware.accelerator_count
                    )
                    or (
                        hardware.cpu_count is not None
                        and cpu_count != hardware.cpu_count
                    )
                    or not math.isclose(
                        float(gpu_seconds), float(seconds) * accelerator_count,
                    )
                    or not math.isclose(
                        float(cpu_seconds), float(seconds) * cpu_count,
                    )
                ):
                    raise DiscoveryControllerError(
                        "scheduler logical attempt resource accounting values are invalid"
                    )
                if request_id in settled_static:
                    if settled_static[request_id] != resource_digest:
                        raise DiscoveryControllerError("settled static scheduler receipt changed")
                    matched_static.add(request_id)
                else:
                    totals["wall_time_seconds"] += float(seconds)
                    totals["gpu_hours"] += float(gpu_seconds) / 3600.0
                    totals["cpu_hours"] += float(cpu_seconds) / 3600.0
                request_ids.append(request_id)
                resource_digests.append(resource_digest)
                scheduler_states.append(state)
            if matched_static != set(settled_static):
                raise DiscoveryControllerError("scheduler census omits a settled static command")
            summaries[logical_id] = MappingProxyType({
                "resources": MappingProxyType(totals),
                "request_identities": tuple(sorted(request_ids)),
                "scheduler_resource_receipt_sha256": tuple(
                    sorted(resource_digests)
                ),
                "scheduler_states": tuple(sorted(scheduler_states)),
                "only_retryable_nonallocation_failures": bool(matching_jobs) and all(
                    is_never_allocated_failure(
                        job.get("scheduler_resource_receipt"), sdk_job_id=job.get("sdk_job_id"),
                        cpu_count=job.get("requested_cpu_count"), gpu_count=job.get("requested_accelerator_count"),
                        created_at_epoch=job.get("created_at_epoch"), deadline_epoch=job.get("deadline_epoch"),
                    ) for job in matching_jobs
                ),
                "only_queued_deadline_failures": bool(matching_jobs) and all(
                    is_never_allocated_deadline(
                        job.get("scheduler_resource_receipt"), sdk_job_id=job.get("sdk_job_id"),
                        cpu_count=job.get("requested_cpu_count"), gpu_count=job.get("requested_accelerator_count"),
                        created_at_epoch=job.get("created_at_epoch"), deadline_epoch=job.get("deadline_epoch"),
                    ) for job in matching_jobs
                ),
                **({"evaluation_continuation": continuation} if continuation else {}),
            })
        return MappingProxyType(summaries)

    def _validate_interrupted_evaluation_continuation(self, proof, jobs):
        """Join prior dispatch authority and both exact terminal job receipts."""
        # pylint: disable=too-many-boolean-expressions
        from . import slurm_node_failure
        from .evaluation_config_repair import from_job as repaired_evaluation
        interrupted = proof.get("interrupted_evaluation")
        if (not isinstance(interrupted, Mapping) or set(interrupted) != {
                "request_identity", "resource_receipt_sha256", "scheduler_state",
                "dispatch_authority", "dispatch_authority_sha256"}):
            raise DiscoveryControllerError("interrupted evaluator continuation proof is invalid")
        authority = interrupted["dispatch_authority"]
        if (not isinstance(authority, Mapping) or set(authority) != {
                "version", "logical_attempt_id", "training_request_identity",
                "training_resource_receipt_sha256", "evaluation_request_identity", "evaluation_identity"}
                or type(authority["version"]) is not int or authority["version"] != 1
                or canonical_hash(authority) != interrupted["dispatch_authority_sha256"]
                or authority["logical_attempt_id"] != proof["original_attempt_id"]
                or authority["training_request_identity"] != proof["request_identity"]
                or authority["training_resource_receipt_sha256"] != proof["resource_receipt_sha256"]
                or authority["evaluation_request_identity"] != interrupted["request_identity"]
                or not self._is_sha256(authority["evaluation_identity"])):
            raise DiscoveryControllerError("evaluation continuation lacks authenticated pre-submission intent")
        evaluated = [job for job in jobs if job["request_identity"] == interrupted["request_identity"]]
        trained = [job for job in jobs if job["request_identity"] == proof["request_identity"]]
        if (len(evaluated) != 1 or len(trained) != 1
                or (evaluated[0].get("state") not in {"Timeout", "Preempted"}
                    and not slurm_host_deadline.from_job(evaluated[0])
                    and not slurm_node_failure.from_job(evaluated[0])
                    and not slurm_admin_cancellation.from_job(evaluated[0])
                    and not repaired_evaluation(self, evaluated[0], settled_continuation=proof))
                or evaluated[0]["state"] != interrupted["scheduler_state"]
                or evaluated[0].get("scheduler_resource_receipt_sha256") != interrupted["resource_receipt_sha256"]
                or evaluated[0].get("deadline_epoch") != proof["original_deadline_epoch"]
                or evaluated[0].get("returncode") in {None, 0}
                or evaluated[0]["created_at_epoch"] < trained[0]["terminal_at_epoch"]
                or proof["retired_epoch"] < evaluated[0]["terminal_at_epoch"]
                or (evaluated[0]["state"] == "Timeout" and evaluated[0].get("timed_out") is not True)):
            raise DiscoveryControllerError("interrupted evaluation differs from its terminal command")

    def _retire_standalone_evaluation_budget(self, allocation, continuation, summary):
        """Pay the original commands once; retain only the unused original cap."""
        # pylint: disable=too-many-boolean-expressions
        if (continuation["version"] != 3 or allocation.parent_id is not None
                or not (allocation.category_path == "micro_hpo/baseline"
                        or allocation.category_path.startswith("confirmation/"))
                or allocation.metadata
                or any(item.parent_id == allocation.allocation_id for item in self.budget.allocations())
                or not math.isclose(summary["resources"]["wall_time_seconds"], continuation["consumed_seconds"])):
            raise DiscoveryControllerError("standalone evaluation continuation lacks its original reservation")
        # Unknown positive dimensions cannot authorize release or continuation.
        # A zero LLM reservation is not transformed into a measured LLM cost.
        if any(value > 0 and name not in summary["resources"] for name, value in allocation.estimate.items()):
            raise DiscoveryControllerError("evaluation continuation cannot debit an unmeasured budget dimension")
        actual = {name: summary["resources"].get(name, 0.0) for name in self.budget.dimensions}
        if any(actual[name] > allocation.estimate[name] for name in actual):
            raise DiscoveryControllerError("evaluation continuation has already exceeded its original reservation")
        remaining = {name: allocation.estimate[name] - actual[name] for name in actual}
        self._require_trainer_resource_estimate(remaining, category=allocation.category_path)
        debit = {"version": 1, "original_attempt_id": allocation.allocation_id,
                 "continuation_attempt_id": continuation["continuation_attempt_id"],
                 "proof_hash": canonical_hash(continuation), "category_path": allocation.category_path,
                 "original_estimate": dict(allocation.estimate), "paid": actual, "remaining": remaining}
        self.store.put_artifact(self.problem.problem_id, "evaluation_continuation", allocation.allocation_id, continuation)
        self.store.put_artifact(self.problem.problem_id, "evaluation_continuation_budget", allocation.allocation_id, debit)
        self.budget.settle(allocation.allocation_id, actual, outcome=BudgetState.FAILED,
                           reason="completed fit and interrupted evaluation paid once; remaining cap retained for evaluator retry")
        self._persist_budget()

    def _standalone_evaluation_debit(self, allocation_id):
        """Authenticate the original paid costs without inferring a budget credit."""
        # pylint: disable=too-many-boolean-expressions
        if not allocation_id.endswith("-evaluation"):
            return None
        original = allocation_id.removesuffix("-evaluation")
        debit = self.store.get_artifact(self.problem.problem_id, "evaluation_continuation_budget", original)
        proof = self.store.get_artifact(self.problem.problem_id, "evaluation_continuation", original)
        if debit is None and proof is None:
            # A valid user split can itself be named "evaluation". A suffix
            # alone is neither retry authority nor a reason to reject it.
            return None
        if debit is None or proof is None:
            raise DiscoveryControllerError("standalone evaluation lacks its original paid budget proof")
        old = self.budget.get(original)
        if (debit.get("version") != 1 or debit.get("original_attempt_id") != original
                or debit.get("continuation_attempt_id") != allocation_id
                or debit.get("proof_hash") != canonical_hash(proof)
                or debit.get("category_path") != old.category_path
                or debit.get("original_estimate") != dict(old.estimate)
                or old.outcome != BudgetState.FAILED or debit.get("paid") != dict(old.actual)
                or debit.get("remaining") != {name: old.estimate[name] - old.actual[name] for name in old.estimate}):
            raise DiscoveryControllerError("standalone evaluation debit differs from its settled original allocation")
        return debit

    def _evaluation_budget_estimate(self, allocation_id, estimate):
        """Replace only a proven standalone retry cap with its unused remainder."""
        debit = self._standalone_evaluation_debit(allocation_id)
        if debit is None:
            return estimate
        if dict(estimate) != debit["original_estimate"]:
            raise DiscoveryControllerError("evaluation continuation changed its original resource estimate")
        return debit["remaining"]

    def _evaluation_budget_actual(self, allocation_id, actual, provenance):
        """Separate total scientific cost from new physical resource consumption."""
        debit = self._standalone_evaluation_debit(allocation_id)
        if debit is None:
            return actual
        if any(actual[name] < debit["paid"][name]
               or (debit["paid"][name] > 0 and name not in provenance) for name in actual):
            raise DiscoveryControllerError("evaluation outcome omitted already-paid physical command costs")
        return {name: actual[name] - debit["paid"][name] for name in actual}

    def _settle_proven_nonallocation(
        self, allocation: BudgetAllocation, logical_ids: set[str],
        retryable: Mapping[str, Mapping[str, Any]],
    ) -> bool:
        """Release measured zero compute only for a standalone, unused attempt.

        A parent may cover completed trials or local work absent from this
        terminal-attempt census. Never infer a refund for such a tree. Job
        submissions and dimensions without scheduler evidence stay charged.
        """
        if (
            logical_ids != {allocation.allocation_id}
            or allocation.parent_id is not None
            or not (
                allocation.category_path == "micro_hpo/baseline"
                or allocation.category_path.startswith(("confirmation/", "final_evaluation/"))
            )
            or allocation.state not in {
                BudgetState.SUBMITTED, BudgetState.PENDING, BudgetState.RUNNING,
            }
            or any(item.parent_id == allocation.allocation_id for item in self.budget.allocations())
        ):
            return False
        proof = retryable[allocation.allocation_id]
        if (
            proof.get("only_retryable_nonallocation_failures") is not True
            or any(proof["resources"].values())
        ):
            return False
        actual = {
            name: 0.0 if name in proof["resources"] else amount
            for name, amount in allocation.estimate.items()
        }
        self.store.put_operational_artifact(
            self.problem.problem_id, "scheduler_nonallocation_settlement", allocation.allocation_id,
            {
                "version": 1,
                "allocation_id": allocation.allocation_id,
                "category_path": allocation.category_path,
                "request_identities": proof["request_identities"],
                "scheduler_resource_receipt_sha256": proof["scheduler_resource_receipt_sha256"],
                "reserved": dict(allocation.estimate),
                "actual": actual,
                "retained_budget_job_count": allocation.job_count,
                "reason": "complete scheduler census proves retryable failure without allocation",
            },
        )
        self.budget.settle(
            allocation.allocation_id, actual, outcome=BudgetState.FAILED,
            reason="authenticated nonallocation failure; zero compute, submitted jobs retained",
        )
        return True

    def _reconcile_terminal_scheduler_attempts(self) -> None:
        """Charge terminal preemptions/timeouts before authorizing fresh work."""
        retryable = dict(self._scheduler_retryable_logical_attempts())
        if not retryable:
            return
        active = {
            item.allocation_id: item
            for item in self.budget.allocations()
            if item.outcome is None
        }
        for logical_id, summary in list(retryable.items()):
            continuation = summary.get("evaluation_continuation")
            if continuation is None:
                continue
            allocation = active.get(logical_id)
            if allocation is not None:
                if allocation.parent_id is None:
                    self._retire_standalone_evaluation_budget(allocation, continuation, summary)
                    active.pop(logical_id)
                    retryable.pop(logical_id)
                    continue
                parent = active.get(allocation.parent_id)
                if (parent is None or allocation.metadata.get("rec_id") is None
                        or not allocation.category_path.startswith(("micro_hpo/", "composition/", "full_hpo/"))
                        or any(float(value) != 0 for value in allocation.estimate.values())
                        or not math.isclose(summary["resources"]["wall_time_seconds"], continuation["consumed_seconds"])):
                    raise DiscoveryControllerError("evaluation continuation lacks its original live HPO reservation")
                # The parent retains the whole recipe resource reservation.
                # Final trial settlement counts original training once. Only
                # the physical-job lease changes; no resource refund or new
                # parent estimate is invented here.
                self.store.put_artifact(self.problem.problem_id, "evaluation_continuation", logical_id, continuation)
                self.budget.settle(logical_id, {name: 0.0 for name in self.budget.dimensions},
                                   outcome=BudgetState.COMPLETED,
                                   reason="completed training retained; evaluation requires a fresh logical job lease")
                self._persist_budget()
                active.pop(logical_id)
            elif self.store.get_artifact(
                self.problem.problem_id, "evaluation_continuation", logical_id,
            ) != continuation:
                raise DiscoveryControllerError(
                    "completed-training continuation has no matching settled HPO lease"
                )
            retryable.pop(logical_id)
        logical_roots: dict[str, set[str]] = {}
        for logical_id in sorted(retryable):
            matching_allocations = [
                allocation
                for allocation in active.values()
                if allocation.allocation_id == logical_id
                or allocation.metadata.get("scheduler_logical_attempt_id")
                == logical_id
            ]
            if not matching_allocations:
                # The controller may already have reconciled this terminal
                # attempt before it stopped. The immutable scheduler receipt
                # remains useful evidence but cannot authorize a second charge.
                continue
            roots: set[str] = set()
            for allocation in matching_allocations:
                root = allocation
                visited = {root.allocation_id}
                while root.parent_id is not None:
                    if root.parent_id not in active:
                        raise DiscoveryControllerError(
                            "scheduler attempt has an active allocation beneath a "
                            "terminal or missing parent"
                        )
                    if root.parent_id in visited:
                        raise DiscoveryControllerError(
                            "scheduler attempt allocation lineage contains a cycle"
                        )
                    visited.add(root.parent_id)
                    root = active[root.parent_id]
                roots.add(root.allocation_id)
            logical_roots[logical_id] = roots

        # A gate attempt can span separate static and smoke reservations, while
        # several physical trial attempts can share one HPO parent.  Build
        # connected components so neither shape is double-counted.
        root_parent = {
            root: root for roots in logical_roots.values() for root in roots
        }

        def find(root: str) -> str:
            while root_parent[root] != root:
                root_parent[root] = root_parent[root_parent[root]]
                root = root_parent[root]
            return root

        def union(left: str, right: str) -> None:
            left_root = find(left)
            right_root = find(right)
            if left_root != right_root:
                root_parent[max(left_root, right_root)] = min(left_root, right_root)

        for roots in logical_roots.values():
            ordered = sorted(roots)
            for root in ordered[1:]:
                union(ordered[0], root)

        component_roots: dict[str, set[str]] = defaultdict(set)
        component_logicals: dict[str, set[str]] = defaultdict(set)
        for root in root_parent:
            component_roots[find(root)].add(root)
        for logical_id, roots in logical_roots.items():
            if roots:
                component_logicals[find(min(roots))].add(logical_id)

        changed = False
        for component in sorted(component_roots):
            roots = component_roots[component]
            logical_ids = component_logicals[component]
            approved = {name: 0.0 for name in self.budget.dimensions}
            measured = {name: 0.0 for name in self.budget.dimensions}
            for root in roots:
                allocation = self.budget.get(root)
                for name in self.budget.dimensions:
                    approved[name] += float(allocation.estimate[name])
            for logical_id in logical_ids:
                resources = retryable[logical_id]["resources"]
                for name in measured:
                    if name in resources:
                        measured[name] += float(resources[name])
            coverage = None
            if len(roots) == 1:
                coverage = self._complete_terminal_budget_coverage(
                    self.budget.get(next(iter(roots))), logical_ids, retryable,
                )
                if coverage is not None:
                    # Include completed siblings, not merely the failed trial,
                    # in the same existing fail-closed overrun decision.
                    measured = {
                        name: coverage["resources"].get(name, 0.0)
                        for name in self.budget.dimensions
                    }
            exceeded = {
                name: measured[name]
                for name in measured
                if measured[name] > approved[name] + (
                    0.0 if coverage is not None else max(1e-12, abs(approved[name]) * 1e-9)
                )
            }
            if exceeded:
                request_ids = coverage["request_identities"] if coverage is not None else sorted({
                    request_id
                    for logical_id in logical_ids
                    for request_id in retryable[logical_id]["request_identities"]
                })
                artifact_id = "scheduler-recovery-" + canonical_hash({
                    "logical_attempt_ids": sorted(logical_ids),
                    "request_identities": request_ids,
                })[:24]
                self.store.put_operational_artifact(
                    self.problem.problem_id,
                    "budget_overrun",
                    artifact_id,
                    {
                        "version": 1,
                        "allocation_id": artifact_id,
                        "allocation_ids": sorted(roots),
                        "logical_attempt_ids": sorted(logical_ids),
                        "request_identities": request_ids,
                        "scheduler_reconciliation_sha256": (
                            self.scheduler_reconciliation_hash
                        ),
                        "recovery_protocol": LOGICAL_ATTEMPT_RECOVERY_PROTOCOL,
                        "approved_reservation": approved,
                        "reserved": approved,
                        "approved_global_limits": {
                            item.name: float(item.limit)
                            for item in self.budget.envelope.limits
                        },
                        "measured_actual": measured,
                        "excess_over_reservation": {
                            name: max(0.0, measured[name] - approved[name])
                            for name in measured
                        },
                        "outcome": "rejected_and_stopped",
                        "cause": "authenticated_scheduler_restart_overrun",
                        **({"terminal_coverage": coverage} if coverage is not None else {}),
                    },
                )
                for root in sorted(roots):
                    self._settle_allocation_tree(
                        root,
                        reason=(
                            "authenticated scheduler reconciliation exceeded the "
                            "approved reservation; retry is prohibited"
                        ),
                    )
                self._persist_budget()
                raise BudgetExceededError(
                    "authenticated scheduler usage exceeded the approved reservation"
                )
            for root in sorted(roots):
                allocation = self.budget.get(root)
                if allocation.outcome is None:
                    if coverage is not None:
                        self._settle_complete_terminal_usage(allocation, coverage)
                        changed = True
                        continue
                    if self._settle_proven_nonallocation(allocation, logical_ids, retryable):
                        changed = True
                        continue
                    self._settle_allocation_tree(
                        root,
                        reason=(
                            "authenticated scheduler reconciliation confirmed a "
                            "terminal preemption or timeout; a checkpoint-bound "
                            "retry requires a fresh reservation"
                        ),
                    )
                    changed = True
        if changed:
            self._persist_budget()

    def _complete_terminal_budget_coverage(self, allocation, logical_ids, retryable):
        """Prove a standalone attempt or flat HPO tree's entire physical cost.

        A failed trial alone cannot release a parent's unused reservation:
        completed sibling trials must be included too. Nonzero child resource
        allocations, LLM children, nested trees and ambiguous cancelled leases
        deliberately retain the existing conservative fallback.
        """
        if (allocation.parent_id is not None or allocation.outcome is not None
                or allocation.state not in {
                    BudgetState.SUBMITTED, BudgetState.PENDING, BudgetState.RUNNING,
                }):
            return None
        if allocation.category_path.startswith("smoke_tests/"):
            return self._complete_terminal_smoke_gate_coverage(allocation, logical_ids, retryable)
        all_allocations = self.budget.allocations()
        children = [item for item in all_allocations if item.parent_id == allocation.allocation_id]
        standalone = (
            allocation.category_path == "micro_hpo/baseline"
            or allocation.category_path.startswith(("confirmation/", "final_evaluation/"))
        )
        if standalone:
            if children or logical_ids != {allocation.allocation_id} or allocation.metadata:
                return None
            covered = {allocation.allocation_id: retryable[allocation.allocation_id]}
            if not 0 < len(covered[allocation.allocation_id]["request_identities"]) <= allocation.job_count:
                return None
        else:
            if (allocation.job_count or not children
                    or not allocation.category_path.startswith(("micro_hpo/", "composition/", "full_hpo/"))):
                return None
            child_ids = {item.allocation_id for item in children}
            if (not logical_ids.issubset(child_ids)
                    or any(item.parent_id in child_ids for item in all_allocations)):
                return None
            jobs = self.scheduler_reconciliation_receipt.observed_state["jobs"]
            submitted = set()
            for child in children:
                if (child.job_count <= 0
                        or set(child.metadata) != {"recipe_id", "rec_id", "faithful", "run_namespace"}
                        or child.metadata["recipe_id"] != allocation.metadata.get("recipe_id")
                        or any(child.estimate.values()) or any(child.actual.values())):
                    return None
                matching = [job for job in jobs if job.get("logical_attempt_id") == child.allocation_id]
                if child.state in {BudgetState.PROPOSED, BudgetState.RESERVED}:
                    if matching or child.outcome is not None:
                        return None
                    continue
                if (child.state not in {
                        BudgetState.SUBMITTED, BudgetState.PENDING, BudgetState.RUNNING,
                        BudgetState.COMPLETED, BudgetState.FAILED,
                } or not matching or len(matching) > child.job_count):
                    return None
                if any(job.get("state") not in {
                        "Complete", "Error", "Canceled", "Preempted", "Timeout", "NeverSubmitted",
                } for job in matching):
                    raise ExecutionControlPlaneError(
                        "cannot settle an interrupted HPO parent while a sibling job is nonterminal"
                    )
                submitted.add(child.allocation_id)
            if not logical_ids.issubset(submitted):
                return None
            summaries = self._scheduler_retryable_logical_attempts(
                accounting_only_logical_ids=frozenset(submitted),
            )
            covered = {name: summaries[name] for name in sorted(submitted)}
        request_ids = [item for proof in covered.values() for item in proof["request_identities"]]
        if len(request_ids) != len(set(request_ids)):
            raise DiscoveryControllerError("terminal budget coverage duplicates a physical request")
        jobs_by_request = {
            job["request_identity"]: job
            for job in self.scheduler_reconciliation_receipt.observed_state["jobs"]
        }
        return {
            "logical_attempt_ids": sorted(covered),
            "child_allocation_ids": sorted(item.allocation_id for item in children),
            "request_identities": sorted(request_ids),
            "scheduler_resource_receipt_sha256": sorted(
                value for proof in covered.values() for value in proof["scheduler_resource_receipt_sha256"]
            ),
            "command_receipts": [
                {"request_identity": request_id,
                 "resource_receipt_sha256": jobs_by_request[request_id]["scheduler_resource_receipt_sha256"],
                 "resources": {
                     "gpu_hours": jobs_by_request[request_id]["scheduler_resource_receipt"]["accounting"]["accounted_gpu_seconds"] / 3600.0,
                     "cpu_hours": jobs_by_request[request_id]["scheduler_resource_receipt"]["accounting"]["accounted_cpu_seconds"] / 3600.0,
                     "wall_time_seconds": jobs_by_request[request_id]["scheduler_resource_receipt"]["accounting"]["accounted_seconds"],
                 }}
                for request_id in sorted(request_ids)
            ],
            "resources": {
                name: sum(proof["resources"][name] for proof in covered.values())
                for name in ("wall_time_seconds", "gpu_hours", "cpu_hours")
            },
        }

    def _complete_terminal_smoke_gate_coverage(self, allocation, logical_ids, retryable):
        """Account a terminal runtime/evaluation gate without repaying its static phase.

        All commands share a logical attempt, but the completed static phase
        has its own paid reservation. Its durable receipt join must authenticate
        before excluding it. Incomplete, nested or unbound gates retain the
        conservative fallback; this never changes a past terminal charge or
        grants command replay, a new deadline, or scientific acceptance.
        """
        logical_id = allocation.metadata.get("scheduler_logical_attempt_id")
        if (logical_ids != {logical_id}
                or set(allocation.metadata) != {"scheduler_logical_attempt_id"}
                or allocation.job_count <= 0
                or any(item.parent_id == allocation.allocation_id for item in self.budget.allocations())):
            return None
        record = self.store.get_quarantined_observation(
            self.problem.problem_id, logical_id + "-static",
        )
        if record is None:
            return None
        if (record["phase"] != "feasibility_static_phase"
                or record["payload"].get("smoke_allocation_id") != allocation.allocation_id):
            raise DiscoveryControllerError("terminal gate coverage differs from its paid static phase")
        # This revalidates the bundle/allocation identity, recorded payment,
        # complete static command count, and every static receipt hash.
        paid_static = self._settled_static_gate_receipts(logical_id)
        summary = retryable[logical_id]
        jobs = [job for job in self.scheduler_reconciliation_receipt.observed_state["jobs"]
                if job.get("logical_attempt_id") == logical_id]
        by_request = {job["request_identity"]: job for job in jobs}
        if (len(by_request) != len(jobs)
                or set(by_request) != set(summary["request_identities"])
                or not set(paid_static).issubset(by_request)):
            raise DiscoveryControllerError("terminal gate coverage has an incomplete physical census")
        for request_id, digest in paid_static.items():
            if by_request[request_id]["scheduler_resource_receipt_sha256"] != digest:
                raise DiscoveryControllerError("terminal gate coverage changed a paid static receipt")
        remaining = sorted(set(by_request) - set(paid_static))
        if not 0 < len(remaining) <= allocation.job_count:
            raise DiscoveryControllerError("terminal gate command count exceeds its original reservation")
        commands = []
        for request_id in remaining:
            job = by_request[request_id]
            receipt = job["scheduler_resource_receipt"]
            if (job["state"] not in {"Complete", "Error", "Canceled", "Preempted", "Timeout", "NeverSubmitted"}
                    or canonical_hash(receipt) != job["scheduler_resource_receipt_sha256"]
                    or receipt.get("scheduler_state") != job["state"]):
                raise DiscoveryControllerError("terminal gate command lacks its authenticated terminal receipt")
            accounting = receipt["accounting"]
            commands.append({
                "request_identity": request_id,
                "resource_receipt_sha256": job["scheduler_resource_receipt_sha256"],
                "resources": {
                    "gpu_hours": accounting["accounted_gpu_seconds"] / 3600.0,
                    "cpu_hours": accounting["accounted_cpu_seconds"] / 3600.0,
                    "wall_time_seconds": accounting["accounted_seconds"],
                },
            })
        resources = {name: math.fsum(item["resources"][name] for item in commands)
                     for name in ("wall_time_seconds", "gpu_hours", "cpu_hours")}
        if any(not math.isclose(value, summary["resources"][name], rel_tol=1e-12, abs_tol=1e-12)
               for name, value in resources.items()):
            raise DiscoveryControllerError("terminal gate cost differs from its complete reconciled census")
        return {
            "logical_attempt_ids": [logical_id], "child_allocation_ids": [],
            "request_identities": remaining,
            "scheduler_resource_receipt_sha256": sorted(item["resource_receipt_sha256"] for item in commands),
            "command_receipts": commands, "resources": resources,
            "excluded_paid_static_receipts": dict(paid_static),
        }

    def _settle_complete_terminal_usage(self, allocation, coverage):
        """Settle a live reservation once; never amend a past terminal charge."""
        actual = {
            name: coverage["resources"].get(name, amount)
            for name, amount in allocation.estimate.items()
        }
        reason = "complete authenticated terminal census; unused reservation released, submitted jobs retained"
        self.store.put_operational_artifact(
            self.problem.problem_id, "scheduler_terminal_usage_settlement", allocation.allocation_id,
            {
                "version": 2, "allocation_id": allocation.allocation_id,
                "category_path": allocation.category_path, **coverage,
                "reserved": dict(allocation.estimate), "actual": actual,
                "retained_budget_job_count": allocation.job_count,
                "reason": reason,
            },
        )
        for child_id in coverage["child_allocation_ids"]:
            self._settle_allocation_tree(child_id, reason=reason)
        self.budget.settle(allocation.allocation_id, actual, outcome=BudgetState.FAILED, reason=reason)

    def _reconcile_orphaned_local_allocations(self, *, resume: bool) -> None:
        """Reconcile interrupted local work while preserving scheduler-owned work."""
        active = [item for item in self.budget.allocations() if item.outcome is None]
        if not active:
            return
        if not resume:
            raise DiscoveryControllerError(
                "workspace has unreconciled active budget allocations; use resume"
            )
        active_ids = {item.allocation_id for item in active}
        roots = [
            item for item in active
            if item.parent_id is None or item.parent_id not in active_ids
        ]
        if self.scheduler_managed_execution:
            if self.scheduler_reconciliation_hash is None:
                raise DiscoveryControllerError(
                    "scheduler resume has active allocations but no authenticated "
                    "backend reconciliation receipt"
                )
            self._reconcile_terminal_scheduler_attempts()
            active = [
                item for item in self.budget.allocations()
                if item.outcome is None
            ]
            active_ids = {item.allocation_id for item in active}
            roots = [
                item for item in active
                if item.parent_id is None or item.parent_id not in active_ids
            ]
            # Trial and phase evaluators synchronously wait on a scheduler job,
            # but that job survives a controller process.  Their durable runner
            # adopts the same request/job on re-entry and the normal lifecycle
            # settles these allocations from its terminal result.  Charging
            # them here would both double-spend the envelope and force a
            # duplicate submission.  Control-plane stages do not have such an
            # external authority and retain conservative local reconciliation.
            scheduler_categories = (
                "micro_hpo/",
                "composition/",
                "full_hpo/",
                "confirmation/",
                "final_evaluation/",
            )
            roots = [
                item for item in roots
                if not item.category_path.startswith(scheduler_categories)
                and not item.metadata.get("scheduler_logical_attempt_id")
            ]
        for allocation in sorted(roots, key=lambda item: item.allocation_id):
            if self._reconcile_interrupted_research_generation(allocation):
                continue
            if self._reconcile_interrupted_evidence_query(allocation):
                continue
            # This bridge launches synchronous local work. After controller
            # restart there is no scheduler authority that can prove lower
            # usage, so consume the entire reservation and charge any retry
            # under a fresh allocation ID.
            self._settle_allocation_tree(
                allocation.allocation_id,
                reason=(
                    "controller restart conservatively reconciled interrupted "
                    "control-plane work"
                ),
            )
        self._persist_budget()

    def _reconcile_interrupted_research_generation(self, allocation: BudgetAllocation) -> bool:
        """Release only provably unissued roles from an interrupted LLM wave."""
        if (
            not allocation.category_path.startswith("llm_research/generation-")
            or allocation.metadata.get("research_attempt_protocol") != 1
            or self._research_call_cache is None
        ):
            return False
        scope = allocation.metadata.get("research_scope")
        if not isinstance(scope, str) or re.fullmatch(r"[0-9a-f]{64}", scope) is None:
            raise DiscoveryControllerError("research allocation has invalid scope authority")
        usage = self._research_call_cache.allocation_usage(scope, allocation.allocation_id)
        if usage is None:
            return False
        actual = self._estimate("llm_research", multiplier=float(usage["llm_calls"]))
        for name in ("llm_calls", "llm_tokens"):
            if name in self.budget.dimensions:
                actual[name] = float(usage[name])
        self._finish_allocation(allocation.allocation_id, actual, BudgetState.FAILED)
        return True

    def _reconcile_interrupted_evidence_query(
        self, allocation: BudgetAllocation,
    ) -> bool:
        """Authenticate and conservatively settle an interrupted query attempt."""
        if allocation.metadata.get("kind") != "dynamic_evidence_query":
            return False
        attempt = self.store.get_artifact(
            self.problem.problem_id,
            "evidence_retrieval_attempt",
            allocation.allocation_id,
        )
        if attempt is None:
            raise DiscoveryControllerError(
                "interrupted dynamic evidence allocation has no attempt receipt"
            )
        expected = {
            "allocation_id": allocation.allocation_id,
            "query_fingerprint": allocation.metadata.get("query_fingerprint"),
            "provider_fingerprint": allocation.metadata.get("provider_fingerprint"),
            "maximum_cost": dict(allocation.estimate),
        }
        if any(attempt.get(key) != value for key, value in expected.items()):
            raise DiscoveryControllerError(
                "interrupted dynamic evidence attempt receipt changed identity"
            )
        usage = self.store.get_artifact(
            self.problem.problem_id,
            "evidence_retrieval_usage",
            allocation.allocation_id,
        )
        if usage is None:
            cache_matches = tuple(
                item for item in self.store.list_artifacts(
                    self.problem.problem_id, "evidence_query_result"
                )
                if item.get("retrieval_allocation_id")
                == allocation.allocation_id
            )
            if len(cache_matches) > 1:
                raise DiscoveryControllerError(
                    "interrupted evidence allocation has multiple query snapshots"
                )
            record_hashes: list[str] = []
            adopted = bool(cache_matches)
            if adopted:
                cache_payload = cache_matches[0]
                if (
                    cache_payload.get("version")
                    != SQLiteEvidenceQueryCache.VERSION
                    or cache_payload.get("query_fingerprint")
                    != expected["query_fingerprint"]
                    or cache_payload.get("provider_fingerprint")
                    != expected["provider_fingerprint"]
                    or not isinstance(cache_payload.get("records"), list)
                ):
                    raise DiscoveryControllerError(
                        "interrupted evidence query snapshot changed identity"
                    )
                try:
                    cached_records = tuple(
                        EvidenceRecord.from_dict(
                            item,
                            path=f"evidence_query.records[{index}]",
                        )
                        for index, item in enumerate(cache_payload["records"])
                    )
                    validate_evidence_provenance(cached_records)
                except (TypeError, ValueError, EvidenceError) as exc:
                    raise DiscoveryControllerError(
                        "interrupted evidence query snapshot is invalid"
                    ) from exc
                record_hashes = sorted(
                    record.content_hash for record in cached_records
                )
            # A complete immutable query snapshot proves transport returned
            # valid records. Adopt it while conservatively consuming the full
            # pre-authorized maximum. Without a snapshot, retain the same cost
            # but mark the interrupted attempt failed.
            usage = {
                **dict(allocation.metadata),
                "allocation_id": allocation.allocation_id,
                "maximum_cost": dict(allocation.estimate),
                "accounted_usage": dict(allocation.estimate),
                "accounting_basis": (
                    "conservative_maximum_adopted_after_controller_restart"
                    if adopted
                    else "conservative_maximum_after_controller_restart"
                ),
                "record_content_hashes": record_hashes,
                "outcome": "adopted" if adopted else "failed",
                "error_type": None if adopted else "ControllerInterrupted",
            }
            self.store.put_artifact(
                self.problem.problem_id,
                "evidence_retrieval_usage",
                allocation.allocation_id,
                usage,
            )
        if any(usage.get(key) != value for key, value in expected.items()):
            raise DiscoveryControllerError(
                "interrupted dynamic evidence usage receipt changed identity"
            )
        actual_raw = usage.get("accounted_usage")
        if not isinstance(actual_raw, Mapping) or set(actual_raw) != set(
            self.budget.dimensions
        ):
            raise DiscoveryControllerError(
                "interrupted dynamic evidence usage has invalid dimensions"
            )
        actual = {
            name: float(actual_raw[name]) for name in self.budget.dimensions
        }
        if any(
            not math.isfinite(value) or value < 0 for value in actual.values()
        ):
            raise DiscoveryControllerError(
                "interrupted dynamic evidence usage has invalid amounts"
            )
        raw_outcome = usage.get("outcome")
        if raw_outcome not in {"completed", "adopted", "failed"}:
            raise DiscoveryControllerError(
                "interrupted dynamic evidence usage has invalid outcome"
            )
        self._finish_allocation(
            allocation.allocation_id,
            actual,
            (
                BudgetState.COMPLETED
                if raw_outcome in {"completed", "adopted"}
                else BudgetState.FAILED
            ),
        )
        return True

    def _settle_allocation_tree(self, allocation_id: str, *, reason: str) -> None:
        """Terminalize descendants before their parent, preserving snapshots."""
        children = sorted(
            (
                item for item in self.budget.allocations()
                if item.parent_id == allocation_id and item.outcome is None
            ),
            key=lambda item: item.allocation_id,
        )
        for child in children:
            self._settle_allocation_tree(child.allocation_id, reason=reason)
        allocation = self.budget.get(allocation_id)
        if allocation.outcome is not None:
            return
        if allocation.state in {BudgetState.PROPOSED, BudgetState.RESERVED}:
            self.budget.cancel_unsubmitted(allocation_id, reason=reason)
            return
        if allocation.accounting_state == BudgetState.RESERVED:
            self.budget.settle(
                allocation_id,
                allocation.estimate,
                outcome=BudgetState.FAILED,
                reason=reason,
            )

    def _finish_allocation(
        self,
        allocation_id: str,
        actual: Mapping[str, float],
        outcome: BudgetState,
    ) -> None:
        allocation = self.budget.get(allocation_id)
        if allocation.outcome is not None:
            return
        exceeded = {
            name: actual[name] for name in self.budget.dimensions
            if actual[name] > allocation.estimate[name]
        }
        if exceeded:
            requested = {
                name: max(actual[name], allocation.estimate[name])
                for name in self.budget.dimensions
            }
            try:
                self.budget.increase_reservation(allocation_id, requested)
            except BudgetExceededError:
                # The measured overrun is retained verbatim, but it is never
                # silently charged as a successful in-envelope experiment.
                # Conservatively consume the whole approved reservation and
                # stop before another job can be submitted.
                self.budget.settle(
                    allocation_id,
                    allocation.estimate,
                    outcome=BudgetState.FAILED,
                    reason="measured usage exceeded the approved remaining envelope",
                )
                self._persist_budget()
                self.store.put_operational_artifact(
                    self.problem.problem_id,
                    "budget_overrun",
                    allocation_id,
                    {
                        "allocation_id": allocation_id,
                        "approved_reservation": dict(allocation.estimate),
                        "reserved": dict(allocation.estimate),
                        "approved_global_limits": {
                            item.name: float(item.limit)
                            for item in self.budget.envelope.limits
                        },
                        "measured_actual": dict(actual),
                        "excess_over_reservation": {
                            name: max(0.0, actual[name] - allocation.estimate[name])
                            for name in self.budget.dimensions
                        },
                        "outcome": "rejected_and_stopped",
                    },
                )
                raise
        self.budget.settle(allocation_id, actual, outcome=outcome)
        self._persist_budget()

    def _settle_quarantined_allocation(
        self,
        allocation_id: str,
        actual: Mapping[str, float],
        outcome: BudgetState,
        *,
        expected_category_path: str,
        expected_metadata: Mapping[str, Any] | None = None,
        allow_unsubmitted: bool = False,
    ) -> None:
        """Settle or conservatively adopt accounting for completed work."""
        if set(actual) != set(self.budget.dimensions):
            raise DiscoveryControllerError(
                "quarantined accounting dimensions differ from the budget contract"
            )
        normalized = {
            name: float(value) for name, value in actual.items()
        }
        if any(not math.isfinite(value) or value < 0 for value in normalized.values()):
            raise DiscoveryControllerError(
                "quarantined accounting contains a non-finite or negative value"
            )
        allocation = self.budget.get(allocation_id)
        if allocation.category_path != expected_category_path:
            self._record_accounting_integrity_failure(
                allocation,
                normalized,
                expected_category_path=expected_category_path,
                expected_outcome=outcome,
                reason="allocation category differs from quarantined observation",
            )
            raise DiscoveryControllerError(
                "quarantined observation names an allocation in a different category"
            )
        expected_metadata = dict(expected_metadata or {})
        if dict(allocation.metadata) != expected_metadata:
            self._record_accounting_integrity_failure(
                allocation,
                normalized,
                expected_category_path=expected_category_path,
                expected_outcome=outcome,
                reason="allocation metadata differs from quarantined observation",
            )
            raise DiscoveryControllerError(
                "quarantined observation allocation metadata changed"
            )
        if allow_unsubmitted:
            invalid_state = (
                allocation.state not in {BudgetState.RESERVED, BudgetState.FAILED}
                or (allocation.outcome is not None and any(allocation.actual.values()))
            )
            if (not expected_category_path.startswith("smoke_tests/")
                    or any(normalized.values()) or outcome != BudgetState.FAILED
                    or invalid_state):
                raise DiscoveryControllerError("unsubmitted smoke settlement has conflicting execution/accounting")
            self._finish_allocation(allocation_id, normalized, outcome)
            return
        if allocation.outcome is None:
            if allocation.state not in {
                BudgetState.SUBMITTED,
                BudgetState.PENDING,
                BudgetState.RUNNING,
            }:
                raise DiscoveryControllerError(
                    "quarantined completed work has no execution-capable allocation"
                )
            self._finish_allocation(allocation_id, normalized, outcome)
            return
        exceeded = {
            name: normalized[name]
            for name in self.budget.dimensions
            if normalized[name] > allocation.estimate[name]
        }
        if not exceeded:
            if allocation.outcome not in {
                BudgetState.COMPLETED, BudgetState.FAILED,
            } or any(
                float(allocation.actual.get(name, -1.0)) < normalized[name]
                for name in self.budget.dimensions
            ):
                self._record_accounting_integrity_failure(
                    allocation,
                    normalized,
                    expected_category_path=expected_category_path,
                    expected_outcome=outcome,
                    reason=(
                        "terminal allocation was cancelled, rejected, or charged "
                        "below the completed observation"
                    ),
                )
                raise DiscoveryControllerError(
                    "quarantined completed work lacks fully charged terminal accounting"
                )
            return
        existing = self.store.get_artifact(
            self.problem.problem_id, "budget_overrun", allocation_id
        )
        if existing is None:
            self.store.put_operational_artifact(
                self.problem.problem_id,
                "budget_overrun",
                allocation_id,
                {
                    "allocation_id": allocation_id,
                    "approved_reservation": dict(allocation.estimate),
                    "reserved": dict(allocation.estimate),
                    "approved_global_limits": {
                        item.name: float(item.limit)
                        for item in self.budget.envelope.limits
                    },
                    "measured_actual": normalized,
                    "excess_over_reservation": {
                        name: max(
                            0.0,
                            normalized[name] - allocation.estimate[name],
                        )
                        for name in self.budget.dimensions
                    },
                    "outcome": "rejected_and_stopped",
                },
            )
        raise BudgetExceededError(
            "quarantined completed work exceeded its approved reservation"
        )

    def _record_accounting_integrity_failure(
        self,
        allocation: BudgetAllocation,
        observed: Mapping[str, float],
        *,
        expected_category_path: str,
        expected_outcome: BudgetState,
        reason: str,
    ) -> None:
        """Persist a non-selection-bearing explanation before failing closed."""
        self.store.put_operational_artifact(
            self.problem.problem_id,
            "accounting_integrity_failure",
            allocation.allocation_id,
            {
                "allocation_id": allocation.allocation_id,
                "reason": reason,
                "expected_category_path": expected_category_path,
                "stored_category_path": allocation.category_path,
                "expected_outcome": expected_outcome.value,
                "stored_outcome": (
                    allocation.outcome.value if allocation.outcome else None
                ),
                "stored_state": allocation.state.value,
                "stored_metadata": dict(allocation.metadata),
                "stored_actual": dict(allocation.actual),
                "observed_actual": dict(observed),
            },
        )

    def _budget_breaches(self) -> tuple[Mapping[str, Any], ...]:
        """Expose the separate exact-observation ledger without weakening caps."""
        return self.store.list_artifacts(
            self.problem.problem_id, "budget_overrun"
        )

    def _fail_allocation_if_started(
        self, allocation_id: str, estimate: Mapping[str, float]
    ) -> None:
        del estimate
        try:
            allocation = self.budget.get(allocation_id)
        except KeyError:
            return
        if allocation.outcome is None:
            self._settle_allocation_tree(
                allocation_id,
                reason="workflow stage failed; reserved usage conservatively charged",
            )
            self._persist_budget()

    def _recipe_workers(self) -> int:
        """Keep per-trial resources separate from concurrent recipe capacity."""
        return self.recipe_execution_policy.max_concurrent_recipes if self.recipe_execution_policy else 1

    def _budget_from_snapshot(self, envelope, payload, *, historical=False) -> BudgetManager:
        """Restore independent operational authority without resetting charges."""
        return compute_allowance.restore_budget(
            envelope, payload, self.recipe_execution_policy,
            self.store.get_artifact(self.problem.problem_id, "recipe_execution_policy", "operator"),
            self.job_allowance_policy,
            self.store.get_artifact(self.problem.problem_id, "job_allowance_policy", "operator"),
            self.compute_allowance_policy,
            self.store.get_artifact(self.problem.problem_id, "compute_allowance_policy", "operator"),
            historical=historical,
        )

    def _effective_budget_envelope(self):
        """Compose explicit allowances without changing the ProblemSpec identity."""
        return compute_allowance.effective_envelope(
            self.problem.global_compute_budget, self.recipe_execution_policy,
            self.job_allowance_policy, self.compute_allowance_policy,
        )

    def _restore_budget(self, envelope) -> BudgetManager:
        path = self.workspace_root / "controller-state" / "budget.json"

        def restore(payload, *, historical=False):
            return self._budget_from_snapshot(envelope, payload, historical=historical)

        committed = self.store.get_latest_budget_snapshot(self.problem.problem_id)
        if committed is not None:
            manager = restore(committed)
            if path.exists() or path.is_symlink():
                file_payload = self._read_json_object(
                    path, description="budget snapshot mirror"
                )
                if canonical_hash(file_payload) != canonical_hash(committed):
                    # SQLite is committed before its JSON mirror.  A process
                    # death in that narrow interval can therefore leave the
                    # mirror one or more *authenticated* snapshots behind.
                    # Repair only when the exact stale payload is already in
                    # the immutable SQLite ledger; a merely self-rehashed or
                    # otherwise forged mirror remains a hard failure.
                    try:
                        restore(file_payload, historical=True)
                    except (BudgetError, ValueError) as exc:
                        raise DiscoveryControllerError(
                            "budget snapshot mirror is not a valid prior snapshot"
                        ) from exc
                    stale_id = canonical_hash(file_payload)[:20]
                    stale_committed = self.store.get_budget_snapshot(
                        self.problem.problem_id, stale_id
                    )
                    if (
                        stale_committed is None
                        or canonical_hash(stale_committed)
                        != canonical_hash(file_payload)
                    ):
                        raise DiscoveryControllerError(
                            "budget snapshot mirror disagrees with the authoritative "
                            "immutable SQLite snapshot"
                        )
                    self._write_json(path, committed)
            else:
                self._write_json(path, committed)
            return manager
        if path.exists() or path.is_symlink():
            payload = self._read_json_object(
                path, description="legacy budget snapshot"
            )
            return restore(payload)
        return BudgetManager(self._effective_budget_envelope())

    def _persist_budget(self) -> None:
        with self._budget_persistence_lock:
            snapshot = self.budget.snapshot()
            identifier = canonical_hash(snapshot)[:20]
            self.store.put_budget_snapshot(self.problem.problem_id, identifier, snapshot)
            self._write_json(self.state_root / "budget.json", snapshot)

    # -------------------------------------------------------------- data helpers
    def _baseline_plan(self) -> ExperimentPlan:
        return ExperimentPlan(
            plan_id="baseline-source-projection",
            proposal_id="baseline-verification",
            base_source_revision=self.adapter.source_revision,
            maturity_level=MaturityLevel.DECLARED_PARAMETER,
            implementation_kind=ImplementationKind.CONFIG_ONLY,
            configuration_mutations=(),
            source_patch_operations=(),
            new_source_files=(),
            dependency_changes=(),
            test_additions=(),
            training_intention="Reproduce the immutable base trainer contract.",
            evaluation_intention="Evaluate only on the authorized phase split.",
            recipe_search_space=(),
            expected_resource_changes=ResourceProfile(),
            changed_surfaces=("configuration",),
            checkpoint_shape_effect=CheckpointShapeEffect.PRESERVES,
        )

    def _baseline_bundle(self) -> RecipeBundle:
        # Baseline execution obeys the same source/data boundary as every
        # discovered recipe.  In particular, never point a baseline command at
        # the user's original checkout where relative holdouts remain readable.
        plan = self._baseline_plan()
        projected = self.compiler.compile(plan, _baseline_projection=True)
        # ``baseline`` is a stable public/store identity used by historical
        # runs.  The source projection remains the compiler-addressed bundle;
        # only the controller-facing recipe label is normalized.
        return replace(projected, recipe_id="baseline", content_hash="")

    def _record_hpo_results(
        self, hpo: HPORunResult, bundle: RecipeBundle, *, phase: str
    ) -> tuple[ExperimentResult, ...]:
        split_name = self.problem.validation_policy.exploration_split_names[0]
        split = self.problem.dataset.split(split_name)
        results = []
        for trial in hpo.trials:
            status = (
                ExperimentStatus.COMPLETED
                if trial["status"] == "success" else ExperimentStatus.FAILED
            )
            curves = tuple(
                LearningCurvePoint.from_dict(point)
                for point in trial.get("learning_curve", ())
            )
            split_metrics = trial.get("split_metrics", {})
            if len(self.problem.validation_policy.exploration_split_names) > 1 and status == ExperimentStatus.COMPLETED:
                if set(split_metrics) != set(self.problem.validation_policy.exploration_split_names):
                    raise DiscoveryControllerError("completed trial lacks every declared exploration split")
                expected = aggregate_exploration_metrics(
                    split_metrics, (self.problem.primary_metric, *self.problem.secondary_metrics),
                    self.problem.validation_policy.exploration_aggregation,
                )
                if any(trial["metrics"].get(name) != value for name, value in expected.items()):
                    raise DiscoveryControllerError("trial metrics disagree with declared exploration aggregation")
            result = ExperimentResult(
                experiment_id=(
                    f"{phase}-{bundle.recipe_id}-{hpo.algorithm}-"
                    f"{trial.get('execution_id') or ('rec-' + str(int(trial['rec_id'])).zfill(6))}"
                ),
                recipe_id=bundle.recipe_id,
                status=status,
                split_name=split_name,
                split_purpose=split.purpose,
                metrics=trial["metrics"],
                split_metrics=split_metrics,
                resource_usage=ResourceProfile.from_dict(trial["resource_usage"]),
                seed=self.config.deterministic_seed,
                trial_parameters={
                    parameter.name: self._parameter_value(
                        trial.get("configuration", {}), parameter.name
                    )
                    for parameter in bundle.recipe_search_space
                    if self._parameter_exists(trial.get("configuration", {}), parameter.name)
                },
                fidelity=trial.get("fidelity", {}),
                slice_metrics=trial.get("slice_metrics", {}),
                learning_curve=curves,
                resource_provenance=trial.get("resource_provenance", {}),
                checkpoint_best=trial.get("checkpoint_best"),
                checkpoint_latest=trial.get("checkpoint_latest"),
                failure_reason=(
                    sanitize_persisted_diagnostic(trial["failure_reason"])
                    if isinstance(trial.get("failure_reason"), str) else None
                ),
                faithful=bool(trial.get("faithful")),
                started_at=dt.datetime.fromisoformat(trial["started_at"]),
                completed_at=dt.datetime.fromisoformat(trial["completed_at"]),
            )
            if self.store.record_experiment(self.problem.problem_id, result, phase=phase):
                results.append(result)
        return tuple(results)

    @staticmethod
    def _selected_trial(hpo: HPORunResult) -> Mapping[str, Any]:
        if hpo.best_rec_id is None:
            raise DiscoveryControllerError("HPO winner has no selected recommendation ID")
        matches = [
            trial for trial in hpo.trials
            if int(trial["rec_id"]) == hpo.best_rec_id and trial.get("status") == "success"
        ]
        faithful = [trial for trial in matches if trial.get("faithful")]
        if not faithful:
            raise DiscoveryControllerError(
                "HPO winner has no sufficiently faithful successful persisted trial"
            )
        return max(
            faithful,
            key=lambda trial: (
                int(trial.get("checkpoint_window", 0)),
                str(trial.get("completed_at", "")),
                str(trial.get("execution_id", "")),
            ),
        )

    def _selected_checkpoint(self, hpo: HPORunResult) -> str:
        if self.adapter.spec.checkpoint_policy.confirmation_final_seed is not None:
            return str(self._selected_checkpoint_identity(hpo)["checkpoint_best"])
        checkpoint = self._require_eligible_full_hpo(hpo).get("checkpoint_best")
        if not checkpoint:
            raise DiscoveryControllerError(
                "selected HPO trial has no metric-best checkpoint for frozen evaluation"
            )
        return str(checkpoint)

    def _authenticate_selected_checkpoint_if_present(
        self, hpo: HPORunResult,
    ) -> Mapping[str, Any] | None:
        """Revalidate a winner's bytes without requiring a checkpoint-only phase."""
        if hpo.best_rec_id is None:
            return None
        trial = self._selected_trial(hpo)
        if trial.get("checkpoint_best") is None:
            return None
        try:
            identities = authenticate_hpo_trial_checkpoints(trial)
        except (OSError, ValueError, HPOBridgeError) as exc:
            raise DiscoveryControllerError(
                "selected checkpoint identity disagrees with its persisted "
                f"training-completion attestation: {exc}"
            ) from exc
        if identities.get("best") is None:
            raise DiscoveryControllerError(
                "selected HPO trial has no metric-best checkpoint content attestation"
            )
        return identities

    def _selected_checkpoint_identity(self, hpo: HPORunResult) -> Mapping[str, Any]:
        if self.adapter.spec.checkpoint_policy.confirmation_final_seed is not None:
            return self._confirmed_checkpoint_identity(hpo)
        trial = self._require_eligible_full_hpo(hpo)
        checkpoint = trial.get("checkpoint_best")
        if not checkpoint:
            raise DiscoveryControllerError(
                "selected HPO trial has no metric-best checkpoint content to authenticate"
            )
        identities = self._authenticate_selected_checkpoint_if_present(hpo)
        if identities is None:  # Defensive: the non-empty path above requires it.
            raise DiscoveryControllerError(
                "selected HPO trial has no metric-best checkpoint content attestation"
            )
        selected = identities["best"]
        assert selected is not None
        artifact_sha256 = selected["sha256"]
        artifact_bytes = selected["size_bytes"]
        return {
            "best_rec_id": hpo.best_rec_id,
            "checkpoint_best": checkpoint,
            "checkpoint_latest": trial.get("checkpoint_latest"),
            "checkpoint_best_identity": dict(selected),
            "checkpoint_latest_identity": (
                dict(identities["latest"])
                if identities.get("latest") is not None else None
            ),
            "artifact_sha256": artifact_sha256,
            "artifact_bytes": artifact_bytes,
            "identity_hash": canonical_hash({
                "recipe_id": hpo.recipe_id,
                "algorithm": hpo.algorithm,
                "best_rec_id": hpo.best_rec_id,
                "checkpoint_best": checkpoint,
                "checkpoint_latest": trial.get("checkpoint_latest"),
                "checkpoint_best_identity": dict(selected),
                "checkpoint_latest_identity": (
                    dict(identities["latest"])
                    if identities.get("latest") is not None else None
                ),
                "artifact_sha256": artifact_sha256,
                "artifact_bytes": artifact_bytes,
            }),
        }

    def _confirmed_checkpoint_identity(self, hpo: HPORunResult) -> Mapping[str, Any]:
        """Select the predeclared seed only after authenticating its successful terminal confirmation."""
        self._require_eligible_full_hpo(hpo, expected_recipe_id=hpo.recipe_id)
        bundle = self.store.get_recipe(self.problem.problem_id, hpo.recipe_id)
        if bundle is None or bundle.checkpoint_policy != self.adapter.spec.checkpoint_policy:
            raise DiscoveryControllerError("confirmation selection requires the unchanged compiled operator policy")
        seed = bundle.checkpoint_policy.confirmation_final_seed
        targets = self._confirmation_targets()
        if seed is None or len(targets) != 1:
            raise DiscoveryControllerError("confirmation selection requires one predeclared seed/split target")
        split_name, split_purpose, fold = targets[0]
        context = self._selected_training_context(bundle, hpo, phase="confirmation")
        outcome = self._validated_local_phase_cache(
            bundle, hpo, phase="confirmation", split_name=split_name, split_purpose=split_purpose,
            seed=seed, fold=fold, checkpoint=None, authorization=None, selected_training_context=context,
        )
        if outcome is None:
            raise DiscoveryControllerError("predeclared confirmation seed has no authenticated successful terminal save")
        if (outcome.status != "success" or outcome.checkpoint_best is None
                or outcome.checkpoint_latest is not None or outcome.checkpoint_latest_identity is not None
                or outcome.execution_evidence.get("checkpoint_selection_role") != "confirmation_selected"):
            raise DiscoveryControllerError("predeclared confirmation seed has no authenticated successful terminal save")
        result = self._phase_result(bundle.recipe_id, outcome, "confirmation", split_name, split_purpose, seed, fold)
        stored = next((item for item in self.store.list_experiments(
            self.problem.problem_id, recipe_id=bundle.recipe_id, phase="confirmation", for_selection=True,
        ) if item.experiment_id == result.experiment_id), None)
        if (result.status != ExperimentStatus.COMPLETED or stored is None
                or canonical_hash(stored) != canonical_hash(result)):
            raise DiscoveryControllerError("selected confirmation result differs from its authenticated phase outcome")
        payload = {
            "selection_method": "fixed_selected_update", "checkpoint_selection_role": "confirmation_selected",
            "recipe_content_hash": bundle.content_hash, "confirmation_seed": seed,
            "confirmation_experiment_id": result.experiment_id,
            "confirmation_experiment_sha256": canonical_hash(result),
            "selected_training_context_sha256": context.canonical_fingerprint,
            "checkpoint_best": outcome.checkpoint_best, "checkpoint_latest": None,
            "checkpoint_best_identity": dict(outcome.checkpoint_best_identity), "checkpoint_latest_identity": None,
            "artifact_sha256": outcome.checkpoint_best_identity["sha256"],
            "artifact_bytes": outcome.checkpoint_best_identity["size_bytes"],
        }
        return {**payload, "identity_hash": canonical_hash(payload)}

    def _phase_result(
        self,
        recipe_id: str,
        outcome: TrialOutcome,
        phase: str,
        split_name: str,
        split_purpose: SplitPurpose,
        seed: int,
        fold: int | None,
    ) -> ExperimentResult:
        required_metrics = (
            self.problem.primary_metric,
            *self.problem.secondary_metrics,
        )
        missing_metrics = sorted(
            spec.name for spec in required_metrics if spec.name not in outcome.metrics
        )
        completed = outcome.status == "success" and not missing_metrics
        failure_reason = outcome.failure_reason
        if outcome.status == "success" and missing_metrics:
            failure_reason = (
                "phase evaluator omitted required metrics: "
                + ", ".join(missing_metrics)
            )
        experiment_id = self._phase_experiment_id(phase, recipe_id, split_name, seed, fold)
        if phase == "confirmation":
            from .confirmation_retry import effective_experiment_id
            experiment_id = effective_experiment_id(self.store, self.problem.problem_id, experiment_id)
        return ExperimentResult(
            experiment_id=experiment_id,
            recipe_id=recipe_id,
            status=(
                ExperimentStatus.COMPLETED if completed else ExperimentStatus.FAILED
            ),
            split_name=split_name,
            split_purpose=split_purpose,
            metrics=outcome.metrics,
            split_metrics=outcome.split_metrics,
            resource_usage=outcome.resource_usage,
            seed=seed,
            fold=fold,
            slice_metrics=outcome.slice_metrics,
            learning_curve=tuple(
                LearningCurvePoint.from_dict(point)
                for point in outcome.learning_curve
            ),
            resource_provenance=outcome.resource_provenance,
            checkpoint_best=outcome.checkpoint_best,
            checkpoint_latest=outcome.checkpoint_latest,
            failure_reason=failure_reason,
            faithful=True,
        )

    @staticmethod
    def _phase_experiment_id(
        phase: str, recipe_id: str, split_name: str, seed: int, fold: int | None
    ) -> str:
        fold_token = "none" if fold is None else str(fold)
        return f"{phase}-{recipe_id}-{split_name}-{seed}-{fold_token}"

    def _policy_best_result(
        self,
        results: Sequence[ExperimentResult],
        *,
        minimum_improvement: float = 0.0,
    ) -> ExperimentResult | None:
        """Return a recipe's best faithful run under the full objective policy."""
        candidates: list[SelectionCandidate] = []
        by_id: dict[str, ExperimentResult] = {}
        for index, item in enumerate(self._faithful_successful_results(results)):
            proposal = self.store.get_recipe_proposal(
                self.problem.problem_id, item.recipe_id
            )
            bundle = self.store.get_recipe(
                self.problem.problem_id, item.recipe_id
            )
            candidate_id = (
                f"experiment-{index:06d}-{canonical_hash(item.to_dict())[:16]}"
            )
            by_id[candidate_id] = item
            candidates.append(SelectionCandidate(
                recipe_id=candidate_id,
                metrics=item.metrics,
                resource_usage=item.resource_usage,
                resource_provenance=item.resource_provenance,
                split_purposes=(item.split_purpose,),
                changed_surfaces=(
                    bundle.compatibility.changed_surfaces
                    if bundle is not None else ()
                ),
                mechanism_categories=(
                    (proposal.mechanism_category,) if proposal is not None else ()
                ),
                compatibility_tags=(
                    bundle.compatibility.compatibility_tags
                    if bundle is not None else ()
                ),
                faithful=True,
            ))
        if not candidates:
            return None
        policy = self._portfolio_policy(
            # A recipe-local representative must retain weak and negative
            # measurements. Baseline admission belongs to portfolio promotion,
            # not to deciding which observed trial represents this recipe.
            baseline_metrics=(self._verified_baseline_metrics if minimum_improvement > 0 else {}),
            minimum_improvement=minimum_improvement,
            max_size=1,
        )
        ranked = PortfolioSelector(policy).rank(candidates)
        return by_id[ranked[0]] if ranked else None

    def _primary_best_result(
        self, results: Sequence[ExperimentResult]
    ) -> ExperimentResult:
        """Choose a stable diagnostic representative without granting eligibility."""
        primary = self.problem.primary_metric
        measured = [item for item in results if primary.name in item.metrics]
        if not measured:
            raise DiscoveryControllerError(
                "recipe has no successful result with its primary metric"
            )
        return sorted(
            measured,
            key=lambda item: (
                -(
                    float(item.metrics[primary.name])
                    if primary.direction == MetricDirection.MAXIMIZE
                    else -float(item.metrics[primary.name])
                ),
                item.experiment_id,
            ),
        )[0]

    def _best_result(self, results: Sequence[ExperimentResult]) -> ExperimentResult:
        """Compatibility wrapper for callers requiring one policy-valid result."""
        result = self._policy_best_result(results)
        if result is None:
            raise DiscoveryControllerError(
                "recipe has no faithful result satisfying the objective policy"
            )
        return result

    def _faithful_successful_results(
        self, results: Sequence[ExperimentResult]
    ) -> tuple[ExperimentResult, ...]:
        primary = self.problem.primary_metric.name
        return tuple(
            item for item in results
            if item.faithful
            and item.status == ExperimentStatus.COMPLETED
            and primary in item.metrics
        )

    def _faithfully_screened_recipe_ids(
        self,
        bundles: Mapping[str, RecipeBundle],
        results_by_recipe: Mapping[str, Sequence[ExperimentResult]] | None = None,
        *,
        generation_number: int | None = None,
    ) -> tuple[str, ...]:
        """Return recipes backed by a successful, faithful micro-HPO result.

        Compilation only proves that a bundle could be materialized. A recipe
        becomes viable only after its gates pass and screening persists at
        least one faithful success containing the immutable primary metric.
        When no in-memory result index is available (for example while
        constructing a budget-exhaustion summary), rebuild it from the durable
        selection-safe micro-HPO ledger.
        """
        if results_by_recipe is None:
            durable_results: dict[str, list[ExperimentResult]] = defaultdict(list)
            for result in self.store.list_experiments(
                self.problem.problem_id,
                phase="micro_hpo",
                for_selection=True,
            ):
                durable_results[result.recipe_id].append(result)
            results_by_recipe = durable_results

        viable: list[str] = []
        for recipe_id in sorted(bundles):
            if generation_number is not None:
                proposal = self.store.get_recipe_proposal(
                    self.problem.problem_id, recipe_id
                )
                if (
                    proposal is None
                    or proposal.generation_number != generation_number
                ):
                    continue
            if self._faithful_successful_results(
                results_by_recipe.get(recipe_id, ())
            ):
                viable.append(recipe_id)
        return tuple(viable)

    def _best_primary(
        self,
        recipe_ids: Sequence[str],
        results_by_recipe: Mapping[str, Sequence[ExperimentResult]],
    ) -> float:
        values = [
            self._best_result(
                self._faithful_successful_results(results_by_recipe[recipe_id])
            ).metrics[self.problem.primary_metric.name]
            for recipe_id in recipe_ids
        ]
        return max(values) if self.problem.primary_metric.direction == MetricDirection.MAXIMIZE else min(values)

    def _metric_sensitivity(self, results: Sequence[ExperimentResult]) -> Mapping[str, float]:
        return screening_statistics(results, self.problem.primary_metric.name)[0]

    @staticmethod
    def _parameter_value(config: Mapping[str, Any], path: str) -> Any:
        value = config
        for part in path.split("."):
            value = value[part]
        return value

    @classmethod
    def _parameter_exists(cls, config: Mapping[str, Any], path: str) -> bool:
        try:
            cls._parameter_value(config, path)
            return True
        except (KeyError, TypeError):
            return False

    @staticmethod
    def _sum_resources(profiles: Iterable[ResourceProfile]) -> ResourceProfile:
        result = ResourceProfile()
        for profile in profiles:
            result = result.plus(profile)
        return result

    @classmethod
    def _packet_resource_summary(
        cls, results: Sequence[ExperimentResult],
    ) -> tuple[ResourceProfile, str]:
        """Describe trial costs without conflating sequential device capacity.

        Only this research-facing summary changes: additive ledger accounting
        and incremental recipe requirements retain ResourceProfile.plus.
        Missing or overlapping intervals cannot establish sequential execution.
        """
        combined = cls._sum_resources(result.resource_usage for result in results)
        intervals = []
        for result in results:
            start, end = result.started_at, result.completed_at
            if (start is None or end is None
                    or start.utcoffset() is None or end.utcoffset() is None
                    or end <= start):
                break
            intervals.append((start, end))
        intervals.sort()
        sequential = len(results) == 1 or (
            bool(results) and len(intervals) == len(results)
            and all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:]))
        )
        capacities = {}
        for name in ("cpu_count", "accelerator_count"):
            values = [getattr(result.resource_usage, name) for result in results]
            capacities[name] = (
                None if not values or any(value is None for value in values)
                else max(values) if sequential else sum(values)
            )
        note = (
            "Cost evidence sums CPU/GPU hours and per-trial wall times, not campaign elapsed time. "
            "CPU/accelerator counts are "
            + ("maximum per-trial capacity for one trial or recorded non-overlapping intervals. "
               if sequential else
               "conservative summed capacity because sequential execution is not established; "
               "this is not measured concurrent usage. ")
            + "Any missing capacity remains unknown. Memory, checkpoint size and inference "
            "latency retain maxima, throughput the slowest available rate, and disk bytes a sum; "
            "these summaries neither authorize hardware nor settle the budget."
        )
        return replace(combined, **capacities), note

    def _gate_resource_actual(
        self,
        results: Sequence[GateResult],
        estimate: Mapping[str, float],
        *,
        expected_command_count: int,
    ) -> dict[str, float]:
        """Aggregate trusted gate-command receipts or retain the hard bound."""
        command_results = tuple(
            result
            for result in results
            if result.command_argv
            or result.resource_provenance
            or result.execution_evidence
        )
        if len(command_results) > expected_command_count:
            raise DiscoveryControllerError(
                "feasibility report contains more physical command receipts "
                "than its trusted gate plan"
            )
        observations: dict[str, list[Any]] = {}
        for result in command_results:
            payload = result.resource_usage.to_dict()
            for name in result.resource_provenance:
                observations.setdefault(name, []).append(payload[name])

        cumulative = {
            "gpu_hours", "cpu_hours", "wall_time_seconds",
            "inference_latency_ms",
        }
        maximum = {
            "peak_gpu_memory_bytes", "peak_cpu_memory_bytes",
            "checkpoint_bytes", "inference_memory_bytes",
            "accelerator_count", "cpu_count", "disk_bytes",
        }
        minimum = {"throughput_per_second"}
        identity = {"accelerator_type"}
        values = ResourceProfile().to_dict()
        for name, observed in observations.items():
            present = [value for value in observed if value is not None]
            if name in cumulative:
                values[name] = sum(float(value) for value in present)
            elif name in maximum:
                values[name] = max(present, default=None)
            elif name in minimum:
                values[name] = min(present, default=None)
            elif name in identity:
                distinct = set(present)
                if len(distinct) > 1:
                    raise DiscoveryControllerError(
                        f"gate command receipts disagree on {name}"
                    )
                values[name] = next(iter(distinct), None)
            else:
                raise DiscoveryControllerError(
                    f"gate accounting has no merge rule for resource {name!r}"
                )
        complete_provenance = {
            name
            for name in ResourceProfile.__dataclass_fields__
            if len(command_results) == expected_command_count
            and command_results
            and all(name in result.resource_provenance for result in command_results)
        }
        return self._actual_from_profile(
            ResourceProfile(**values),
            estimate,
            measured_dimensions=complete_provenance,
        )

    def _hpo_actual(
        self,
        result: HPORunResult,
        estimate: Mapping[str, float],
        *,
        parent_allocation_id: str | None = None,
    ) -> dict[str, float]:
        return self._actual_from_trials(
            result.trials,
            estimate,
            parent_allocation_id=parent_allocation_id,
        )

    def _hpo_actual_many(
        self,
        results: Sequence[HPORunResult],
        estimate: Mapping[str, float],
        *,
        parent_allocation_id: str | None = None,
    ) -> dict[str, float]:
        return self._actual_from_trials(
            tuple(trial for result in results for trial in result.trials),
            estimate,
            parent_allocation_id=parent_allocation_id,
        )

    def _actual_from_trials(
        self,
        trials: Sequence[Mapping[str, Any]],
        estimate: Mapping[str, float],
        *,
        parent_allocation_id: str | None = None,
    ) -> dict[str, float]:
        """Settle measured fields and retain reservation for any evidence gap."""
        totals = self._sum_resources(
            ResourceProfile.from_dict(trial["resource_usage"])
            for trial in trials
        )
        complete_provenance = {
            name
            for name in ResourceProfile.__dataclass_fields__
            if trials and all(
                name in trial.get("resource_provenance", {}) for trial in trials
            )
        }
        actual = self._actual_from_profile(
            totals,
            estimate,
            measured_dimensions=complete_provenance,
        )
        if parent_allocation_id is not None:
            actual = self._exclude_settled_hpo_commands(
                trials, actual, complete_provenance, parent_allocation_id,
            )
        if parent_allocation_id is not None and "llm_calls" in actual:
            actual["llm_calls"] = float(
                self._llm_attempt_count(parent_allocation_id)
            )
        if parent_allocation_id is not None and "llm_tokens" in actual:
            actual["llm_tokens"] = float(
                self._llm_token_usage(parent_allocation_id)
            )
        return actual

    def _exclude_settled_hpo_commands(
        self,
        trials: Sequence[Mapping[str, Any]],
        actual: Mapping[str, float],
        measured: set[str],
        parent_id: str,
    ) -> dict[str, float]:
        """Keep cumulative search results without billing proven prior work twice.

        Only v2 terminal-census settlements contain per-command measured costs.
        Older/conservative charges are not rewritten or treated as this proof.
        Missing command projections retain the original conservative accounting.
        """
        parent = self.budget.get(parent_id)
        charged = {}
        for proof in self.store.list_artifacts(self.problem.problem_id, "scheduler_terminal_usage_settlement"):
            if (proof.get("version") != 2 or proof.get("allocation_id") == parent_id
                    or proof.get("category_path") != parent.category_path):
                continue
            previous = self.budget.get(proof["allocation_id"])
            if previous.outcome is None:
                continue  # Receipt publication can precede durable settlement.
            if (previous.outcome != BudgetState.FAILED or previous.category_path != parent.category_path
                    or dict(previous.actual) != proof["actual"]):
                raise DiscoveryControllerError("prior HPO command settlement disagrees with durable accounting")
            for command in proof["command_receipts"]:
                request_id = command["request_identity"]
                if request_id in charged:
                    raise DiscoveryControllerError("a physical command has multiple prior HPO settlement receipts")
                charged[request_id] = (previous.allocation_id, command)
        if not charged:
            return dict(actual)
        dimensions = {"gpu_hours", "cpu_hours", "wall_time_seconds"} & set(actual) & set(measured)
        deductions = {name: 0.0 for name in dimensions}
        matched = []
        seen = set()
        for trial in trials:
            evidence = trial.get("execution_evidence", {})
            phases = command_phase_resource_evidence(evidence)
            covered = []
            for phase in phases:
                prefix = "trusted_runner." + phase["command_label"] + "."
                request_id = evidence.get(prefix + "request_identity")
                if request_id not in charged:
                    continue
                allocation_id, command = charged[request_id]
                if evidence.get(prefix + "resource_receipt_hash") != command["resource_receipt_sha256"]:
                    raise DiscoveryControllerError("prior HPO command receipt identity changed")
                if request_id in seen:
                    raise DiscoveryControllerError("HPO results repeat an already accounted physical command")
                seen.add(request_id)
                for name in dimensions & set(phase["resource_usage"]):
                    if phase["resource_usage"][name] != command["resources"][name]:
                        raise DiscoveryControllerError("prior HPO command resources differ from their terminal census")
                covered.append(phase)
                matched.append({"request_identity": request_id, "prior_allocation_id": allocation_id,
                                "resource_receipt_sha256": command["resource_receipt_sha256"]})
            for name in dimensions:
                # Deduct only from an exactly scoped, completely measured sum.
                # A legacy/mixed-scope trial must not turn unknown cost into zero.
                if (phases and all(name in phase["resource_usage"] for phase in phases)
                        and math.isclose(sum(phase["resource_usage"][name] for phase in phases),
                                         trial["resource_usage"][name], rel_tol=1e-12, abs_tol=1e-12)):
                    deductions[name] += sum(phase["resource_usage"][name] for phase in covered)
        if not any(deductions.values()):
            return dict(actual)
        if any(deductions[name] > actual[name] for name in deductions):
            raise DiscoveryControllerError("prior HPO command costs exceed the measured cumulative result")
        adjusted = {name: amount - deductions.get(name, 0.0) for name, amount in actual.items()}
        self.store.put_operational_artifact(
            self.problem.problem_id, "hpo_prior_usage_exclusion", parent_id,
            {"version": 1, "allocation_id": parent_id,
             "cumulative_actual": {name: actual[name] for name in deductions},
             "previously_charged": deductions,
             "current_actual": {name: adjusted[name] for name in deductions},
             "command_receipts": sorted(matched, key=lambda item: item["request_identity"]),
             "previous_charges_changed": False},
        )
        return adjusted

    def _llm_attempt_count(self, parent_allocation_id: str) -> int:
        """Count durable physical-attempt receipts under one HPO reservation."""
        attempts = [
            allocation
            for allocation in self.budget.allocations()
            if allocation.parent_id == parent_allocation_id
            and allocation.metadata.get("kind") == "llm_physical_attempt"
        ]
        malformed = [
            allocation.allocation_id
            for allocation in attempts
            if allocation.metadata.get("reserved_llm_calls") != 1
            or allocation.outcome is None
            or any(allocation.estimate.values())
            or (
                "llm_tokens" in self.budget.dimensions
                and (
                    isinstance(
                        allocation.metadata.get("reserved_llm_tokens"), bool
                    )
                    or not isinstance(
                        allocation.metadata.get("reserved_llm_tokens"), int
                    )
                    or allocation.metadata.get("reserved_llm_tokens", 0) <= 0
                )
            )
        ]
        if malformed:
            raise DiscoveryControllerError(
                "LLM attempt receipt is incomplete or malformed: "
                + ", ".join(sorted(malformed))
            )
        return len(attempts)

    def _llm_token_usage(self, parent_allocation_id: str) -> int:
        """Authenticate exact LLM tokens or retain each request reservation."""
        attempts = {
            allocation.allocation_id: allocation
            for allocation in self.budget.allocations()
            if allocation.parent_id == parent_allocation_id
            and allocation.metadata.get("kind") == "llm_physical_attempt"
        }
        responses: dict[str, Mapping[str, Any]] = {}
        for raw in self.store.list_artifacts(
            self.problem.problem_id, _BudgetedTrialLifecycle._LLM_RESPONSE_ARTIFACT
        ):
            payload = dict(raw)
            receipt_id = payload.pop("response_receipt_id", None)
            if (
                not isinstance(receipt_id, str)
                or canonical_hash(payload) != receipt_id
            ):
                raise DiscoveryControllerError(
                    "LLM response token receipt failed authentication"
                )
            payload["response_receipt_id"] = receipt_id
            if payload.get("parent_allocation_id") != parent_allocation_id:
                continue
            attempt_id = payload.get("attempt_allocation_id")
            if not isinstance(attempt_id, str) or attempt_id in responses:
                raise DiscoveryControllerError(
                    "LLM response token receipts are duplicated or malformed"
                )
            responses[attempt_id] = payload
        total = 0
        for allocation_id, allocation in attempts.items():
            reserved = allocation.metadata.get("reserved_llm_tokens")
            if (
                isinstance(reserved, bool)
                or not isinstance(reserved, int)
                or reserved <= 0
                or allocation.outcome is None
            ):
                raise DiscoveryControllerError(
                    "LLM attempt has no authenticated token reservation"
                )
            response = responses.pop(allocation_id, None)
            if response is None:
                total += reserved
                continue
            prompt = response.get("prompt_tokens")
            completion = response.get("completion_tokens")
            invalid_prompt = (
                isinstance(prompt, bool)
                or not isinstance(prompt, int)
                or prompt < 0
            )
            invalid_completion = (
                isinstance(completion, bool)
                or not isinstance(completion, int)
                or completion < 0
            )
            if (
                invalid_prompt
                or invalid_completion
                or response.get("maximum_request_tokens") != reserved
            ):
                raise DiscoveryControllerError(
                    "LLM response token usage is malformed"
                )
            measured = prompt + completion
            total += measured if measured > 0 else reserved
        if responses:
            raise DiscoveryControllerError(
                "LLM response token receipt has no matching attempt reservation"
            )
        return total

    def _actual_from_profile(
        self,
        profile: ResourceProfile,
        estimate: Mapping[str, float],
        *,
        resource_provenance: Mapping[str, str] | None = None,
        measured_dimensions: set[str] | None = None,
    ) -> dict[str, float]:
        if measured_dimensions is None:
            measured_dimensions = set(resource_provenance or {})
        actual = {}
        for name in self.budget.dimensions:
            if name in ResourceProfile.__dataclass_fields__:
                value = getattr(profile, name)
                measured = 0.0 if value is None else float(value)
                # A zero-valued default is not measurement evidence. If even
                # one physical trial omitted this field, retain at least the
                # approved reservation rather than releasing unobserved cost.
                actual[name] = (
                    measured
                    if name in measured_dimensions
                    else max(measured, float(estimate[name]))
                )
            else:
                # Non-resource dimensions (for example LLM calls) are exactly
                # accounted from the trusted reservation rather than inferred.
                actual[name] = float(estimate[name])
        return actual

    def _race_winner(self, results: Sequence[HPORunResult]) -> HPORunResult:
        candidates: list[SelectionCandidate] = []
        by_candidate_id: dict[str, HPORunResult] = {}
        rejected: list[str] = []
        for index, item in enumerate(results):
            try:
                trial = self._require_eligible_full_hpo(item)
            except DiscoveryControllerError as exc:
                rejected.append(f"{item.algorithm}: {exc}")
                continue
            candidate_id = f"optimizer-{index:04d}-{item.algorithm}"
            by_candidate_id[candidate_id] = item
            candidates.append(SelectionCandidate(
                recipe_id=candidate_id,
                metrics=trial["metrics"],
                resource_usage=ResourceProfile.from_dict(trial["resource_usage"]),
                resource_provenance=trial["resource_provenance"],
                split_purposes=(SplitPurpose.EXPLORATION_VALIDATION,),
                changed_surfaces=(),
                faithful=True,
            ))
        if not candidates:
            detail = "; ".join(rejected) or "no optimizer reported an eligible trial"
            raise DiscoveryControllerError(
                f"inner optimizer race produced no eligible full-HPO result: {detail}"
            )
        policy = self._portfolio_policy(
            baseline_metrics=self._verified_baseline_metrics,
            minimum_improvement=self.config.minimum_improvement,
            max_size=1,
        )
        ranked = PortfolioSelector(policy).rank(candidates)
        if not ranked:
            raise DiscoveryControllerError(
                "inner optimizer race has no candidate satisfying the configured "
                "objective and constraints"
            )
        return by_candidate_id[ranked[0]]

    def _require_eligible_full_hpo(
        self,
        result: HPORunResult,
        *,
        expected_recipe_id: str | None = None,
    ) -> Mapping[str, Any]:
        """Reject partial or low-fidelity searches before downstream selection."""
        if result.run_kind != "full_hpo":
            raise DiscoveryControllerError(
                f"expected a full-HPO result, received {result.run_kind!r}"
            )
        if expected_recipe_id is not None and result.recipe_id != expected_recipe_id:
            raise DiscoveryControllerError(
                "full-HPO result belongs to a different recipe: "
                f"{result.recipe_id!r} != {expected_recipe_id!r}"
            )
        if not result.completed:
            raise DiscoveryControllerError("full HPO did not reach its terminal optimizer state")
        faithful_count = sum(
            bool(trial.get("faithful")) and trial.get("status") == "success"
            for trial in result.trials
        )
        if faithful_count < 1:
            raise DiscoveryControllerError(
                "full HPO has no sufficiently faithful successful execution"
            )
        if result.sufficiently_faithful_runs != faithful_count:
            raise DiscoveryControllerError(
                "full-HPO faithful-run summary disagrees with its persisted trials"
            )
        trial = self._selected_trial(result)
        if (self.execution_revision is not None
                and not self.execution_revision.authenticate_trial(result.recipe_id, trial)):
            raise DiscoveryControllerError("selected full-HPO trial lacks the active execution revision")
        metrics = trial.get("metrics")
        required_metrics = tuple(
            item.name
            for item in (self.problem.primary_metric, *self.problem.secondary_metrics)
        )
        if not isinstance(metrics, Mapping):
            raise DiscoveryControllerError(
                "selected faithful full-HPO trial lacks a metric mapping"
            )
        for name in required_metrics:
            value = metrics.get(name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise DiscoveryControllerError(
                    "selected faithful full-HPO trial lacks finite required "
                    f"metric {name!r}"
                )
            summary_value = result.best_metrics.get(name)
            if (
                isinstance(summary_value, bool)
                or not isinstance(summary_value, (int, float))
                or not math.isfinite(float(summary_value))
                or float(summary_value) != float(value)
            ):
                raise DiscoveryControllerError(
                    "full-HPO winner summary disagrees with the selected trial's "
                    f"required metric {name!r}"
                )
        configuration = trial.get("configuration")
        if not isinstance(configuration, Mapping) or (
            canonical_hash(configuration) != canonical_hash(result.best_config)
        ):
            raise DiscoveryControllerError(
                "full-HPO best configuration disagrees with the selected trial"
            )
        resource_usage = trial.get("resource_usage")
        resource_provenance = trial.get("resource_provenance")
        if not isinstance(resource_usage, Mapping) or not isinstance(
            resource_provenance, Mapping
        ):
            raise DiscoveryControllerError(
                "selected faithful full-HPO trial lacks typed resource evidence"
            )
        try:
            profile = ResourceProfile.from_dict(resource_usage)
        except (TypeError, ValueError) as exc:
            raise DiscoveryControllerError(
                f"selected faithful full-HPO trial has invalid resources: {exc}"
            ) from exc
        violations = self._measured_resource_contract_violations(
            profile, resource_provenance
        )
        if violations:
            raise DiscoveryControllerError(
                "selected faithful full-HPO trial violates resource contract: "
                + "; ".join(violations)
            )
        selected_again = self._select_hpo_trial((trial,))
        if canonical_hash(selected_again) != canonical_hash(trial):
            raise DiscoveryControllerError(
                "selected full-HPO trial disagrees with the configured objective policy"
            )
        return trial

    def _measured_resource_contract_violations(
        self,
        profile: ResourceProfile,
        provenance: Mapping[str, str],
    ) -> tuple[str, ...]:
        """Validate one measured run against every operator resource cap."""
        return measured_resource_contract_violations(
            profile,
            provenance,
            hardware_limits=self.problem.hardware_limits,
            deployment_constraints=self.problem.deployment_constraints,
            max_wall_time_seconds_per_run=(
                self.problem.training_constraints.max_wall_time_seconds_per_run
            ),
        )

    def _target_confirmed(self, confirmed: Sequence[str]) -> bool:
        if not confirmed or self.problem.target_improvement is None:
            return False
        results = self.store.list_experiments(
            self.problem.problem_id, phase="confirmation", for_selection=True
        )
        if not results:
            return False
        baseline_results = self.store.list_experiments(
            self.problem.problem_id,
            recipe_id="baseline",
            phase="confirmation_baseline",
            for_selection=True,
        )
        if not baseline_results:
            return False
        for recipe_id in confirmed:
            candidate_results = [
                item
                for item in results
                if item.recipe_id == recipe_id
                and item.status == ExperimentStatus.COMPLETED
            ]
            if not candidate_results:
                continue
            improvement = self._paired_confirmation_improvement(
                candidate_results, baseline_results
            )
            if (
                improvement is not None
                and improvement >= self.problem.target_improvement
            ):
                return True
        return False

    def _plateaued(self, history: Sequence[float]) -> bool:
        needed = self.config.plateau_generations + 1
        paths = sorted(self.state_root.glob("best-history-generation-*.json"))
        if len(paths) >= needed:
            entries = [self._read_json_object(path, description="plateau objective history")
                       for path in paths[-needed:]]
            for path, entry in zip(paths[-needed:], entries):
                generation = int(entry["generation_number"])
                manifest = self.store.get_artifact(
                    self.problem.problem_id, "generation_finalization", str(generation)
                )
                if manifest is None or canonical_hash(entry) != manifest.get("best_history_entry_hash"):
                    raise DiscoveryControllerError("plateau history lacks authenticated finalization")
            if all("objective_frontier" in entry for entry in entries):
                frontiers = [entry["objective_frontier"] for entry in entries]
                if not all(frontiers):
                    return False
                return all(self._frontiers_equivalent(frontiers[0], frontier)
                           for frontier in frontiers[1:])
        # Old scalar history cannot attest vector stagnation after upgrade.
        if self.problem.secondary_metrics or self.config.objective_constraints:
            return False
        if len(history) < needed:
            return False
        recent = history[-needed:]
        oriented = recent if self.problem.primary_metric.direction == MetricDirection.MAXIMIZE else [-x for x in recent]
        return max(oriented) - min(oriented) <= self.config.plateau_tolerance

    def _objective_frontier(self, metrics: Iterable[Mapping[str, float]]) -> list[dict[str, float]]:
        """Retain all nondominated objective/constraint vectors, not one winner."""
        specs = (self.problem.primary_metric, *self.problem.secondary_metrics)
        vectors = {
            canonical_hash({spec.name: float(row[spec.name]) for spec in specs}):
            {spec.name: float(row[spec.name]) for spec in specs}
            for row in metrics if all(spec.name in row for spec in specs)
        }

        def oriented(row):
            return tuple(row[spec.name] * (1 if spec.direction == MetricDirection.MAXIMIZE else -1)
                         for spec in specs)
        return [row for key, row in sorted(vectors.items()) if not any(
            all(a >= b for a, b in zip(oriented(other), oriented(row)))
            and any(a > b for a, b in zip(oriented(other), oriented(row)))
            for other_key, other in vectors.items() if other_key != key
        )]

    def _frontiers_equivalent(self, left, right) -> bool:
        specs = (self.problem.primary_metric, *self.problem.secondary_metrics)

        def close(a, b):
            if not all(abs(a[spec.name] - b[spec.name]) <=
                       self.config.plateau_metric_tolerances.get(spec.name, self.config.plateau_tolerance)
                       for spec in specs):
                return False
            # Crossing a hard constraint is progress even inside tolerance.
            return all(
                ((a[name] >= bound) == (b[name] >= bound)
                 if next(spec for spec in specs if spec.name == name).direction == MetricDirection.MAXIMIZE
                 else (a[name] <= bound) == (b[name] <= bound))
                for name, bound in self.config.objective_constraints.items()
            )
        return (all(any(close(a, b) for b in right) for a in left)
                and all(any(close(a, b) for a in left) for b in right))

    def _approved(self, proposal: ResearchProposal) -> bool:
        if self.config.execution_policy == ExecutionPolicy.AUTONOMOUS:
            return True
        approval = self.store.get_artifact(
            self.problem.problem_id, "proposal_approval", proposal.proposal_id
        )
        if approval is None:
            return False
        expected = {
            "version": 1,
            "problem_fingerprint": self.problem.canonical_fingerprint,
            "proposal_id": proposal.proposal_id,
            "proposal_content_hash": proposal.content_hash,
            "decision": "approved",
        }
        if dict(approval) != expected:
            raise DiscoveryControllerError(
                f"review approval for {proposal.proposal_id!r} has changed identity"
            )
        return True

    def _record_review_approvals(
        self, proposals: Sequence[ResearchProposal]
    ) -> None:
        """Persist configured reviewed approvals as proposal-bound receipts."""
        if self.config.execution_policy != ExecutionPolicy.REVIEWED:
            return
        configured = set(self.config.approved_proposal_ids)
        for proposal in proposals:
            if proposal.proposal_id not in configured:
                continue
            self.store.put_artifact(
                self.problem.problem_id,
                "proposal_approval",
                proposal.proposal_id,
                {
                    "version": 1,
                    "problem_fingerprint": self.problem.canonical_fingerprint,
                    "proposal_id": proposal.proposal_id,
                    "proposal_content_hash": proposal.content_hash,
                    "decision": "approved",
                },
            )

    def _stored_proposal(self, proposal_id: str) -> ResearchProposal:
        for proposal in self.store.list_proposals(self.problem.problem_id):
            if proposal.proposal_id == proposal_id:
                return proposal
        raise KeyError(proposal_id)

    def _proposal_for_recipe(self, recipe_id: str) -> str | None:
        # The immutable recipe/proposal association is available through the
        # audit ledger; this compact lookup avoids exposing SQL from callers.
        for event in self.store.audit_events():
            if event.entity_kind == "recipe" and event.entity_id == recipe_id:
                break
        for proposal in self.store.list_proposals(self.problem.problem_id):
            committed = self.store.get_artifact(
                self.problem.problem_id,
                "research_generation",
                str(proposal.generation_number),
            )
            if committed is not None:
                generation = ResearchGeneration.from_dict(committed)
                for plan in generation.plans:
                    if plan.proposal_id == proposal.proposal_id:
                        if f"recipe-{canonical_hash(plan)[:20]}" == recipe_id:
                            return proposal.proposal_id
        return None

    @staticmethod
    def _promotion_payload(decision: PromotionDecision) -> Mapping[str, Any]:
        return {
            "selected": [
                {
                    "recipe_id": item.recipe_id,
                    "roles": item.roles,
                    "primary_metric_value": item.primary_metric_value,
                    "scalar_score": item.scalar_score,
                    "cost_adjusted_score": item.cost_adjusted_score,
                }
                for item in decision.selected
            ],
            "rejected": dict(decision.rejected),
            "pareto_frontier_recipe_ids": decision.pareto_frontier_recipe_ids,
            "eligible_recipe_ids": decision.eligible_recipe_ids,
            "policy_hash": decision.policy_hash,
            "content_hash": decision.content_hash,
        }

    def _load_latest_packet(self) -> ResearchEvidencePacket | None:
        paths = sorted(self.state_root.glob("evidence-packet-*.json"))
        if not paths:
            return None
        return ResearchEvidencePacket.from_dict(json.loads(paths[-1].read_text(encoding="utf-8")))

    def _load_packet(self, generation: int) -> ResearchEvidencePacket | None:
        """Load a packet from either durable side of an interrupted commit."""
        stored = self.store.get_generation_payload(
            self.problem.problem_id, generation
        )
        path = self._packet_path(generation)
        file_payload: Mapping[str, Any] | None = None
        if path.exists():
            file_payload = self._read_json_object(
                path, description=f"generation {generation} prompt packet"
            )
        if stored is None and file_payload is None:
            return None
        if stored is None:
            raise DiscoveryControllerError(
                f"generation {generation} packet file has no immutable SQLite commit"
            )
        if stored is not None and file_payload is not None:
            if canonical_hash(stored) != canonical_hash(file_payload):
                raise DiscoveryControllerError(
                    f"generation {generation} packet file disagrees with SQLite"
                )
        payload = stored
        if file_payload is None:
            self._write_json(path, stored)
        packet = ResearchEvidencePacket.from_dict(payload)
        if packet.generation_number != generation:
            raise DiscoveryControllerError(
                f"generation {generation} packet has the wrong generation number"
            )
        return packet

    def _termination_identity(self):
        """An evaluation-only successor cannot overwrite a prior terminal report."""
        if (self.execution_revision is not None and self.execution_revision.policy.repair is not None
                and self.execution_revision.policy.repair.evaluation_only):
            return "final@execution-revision-" + self.execution_revision.revision
        return "final"

    def _run_summary_path(self):
        identity = self._termination_identity()
        return self.state_root / ("run_summary.json" if identity == "final" else identity + ".json")

    def _load_authenticated_run_summary(
        self, expected_hash: str | None
    ) -> DiscoveryRunSummary:
        raw = self._read_authenticated_json(
            self._run_summary_path(),
            expected_hash=expected_hash,
            description="completed discovery run summary",
        )
        return self._validate_run_summary(raw)

    def _recover_committed_run_summary(self) -> DiscoveryRunSummary | None:
        """Recover a summary committed to SQLite before run-lease completion."""
        path = self._run_summary_path()
        committed = self.store.get_artifact(
            self.problem.problem_id, "termination", self._termination_identity()
        )
        if not path.exists() and committed is None:
            return None
        if committed is not None and not path.exists():
            summary = self._validate_run_summary(committed)
            self._write_json(path, summary.to_dict())
            return summary
        if path.is_symlink() or not path.is_file():
            raise DiscoveryControllerError(
                "committed discovery run summary is missing or is a symlink"
            )
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DiscoveryControllerError(
                f"committed discovery run summary is unreadable: {exc}"
            ) from exc
        if not isinstance(raw, Mapping):
            raise DiscoveryControllerError("committed discovery run summary must be an object")
        if committed is None:
            # A file write without the preceding immutable SQLite commit is
            # not authoritative; the owned controller will reconstruct it.
            return None
        if canonical_hash(raw) != canonical_hash(committed):
            raise DiscoveryControllerError(
                "run summary disagrees with its immutable termination record"
            )
        return self._validate_run_summary(raw)

    def _validate_run_summary(
        self, raw: Mapping[str, Any]
    ) -> DiscoveryRunSummary:
        summary = DiscoveryRunSummary.from_dict(raw)
        if summary.problem_id != self.problem.problem_id:
            raise DiscoveryControllerError("completed run summary belongs to another problem")
        persisted = self.store.get_problem(self.problem.problem_id)
        if (
            persisted is None
            or persisted.canonical_fingerprint != self.problem.canonical_fingerprint
        ):
            raise DiscoveryControllerError(
                "completed state does not match the requested problem"
            )
        self.adapter.verify_source_revision()
        return summary

    def _load_best_history(self) -> list[float]:
        return self._rebuild_best_history(write_mirror=False)

    def _rebuild_best_history(self, *, write_mirror: bool = True) -> list[float]:
        entries: list[Mapping[str, Any]] = []
        for path in sorted(self.state_root.glob("best-history-generation-*.json")):
            entries.append(
                self._read_json_object(path, description="generation best-history entry")
            )
        numbers = [item.get("generation_number") for item in entries]
        if numbers != list(range(len(numbers))):
            raise DiscoveryControllerError(
                "generation best-history entries are missing, duplicated, or out of order"
            )
        values = [float(item["value"]) for item in entries if item.get("value") is not None]
        payload = {
            "entries": entries,
            "values": values,
        }
        if write_mirror:
            self._write_json(self.state_root / "best_history.json", payload)
        else:
            path = self.state_root / "best_history.json"
            if path.exists():
                mirror = self._read_json_object(path, description="best-history mirror")
                # Older workspaces contained only ``values``.  They are still
                # readable until the next finalization rewrites the mirror.
                if "entries" in mirror and canonical_hash(mirror) != canonical_hash(payload):
                    raise DiscoveryControllerError(
                        "best-history mirror disagrees with immutable generation entries"
                    )
                if "entries" not in mirror and entries:
                    legacy = [float(item) for item in mirror.get("values", ())]
                    if legacy != values:
                        raise DiscoveryControllerError(
                            "legacy best-history mirror disagrees with generation entries"
                        )
                if not entries and "values" in mirror:
                    values = [float(item) for item in mirror["values"]]
        return values

    def _research_path(self, generation: int) -> Path:
        return self.state_root / f"research-generation-{generation:04d}.json"

    def _packet_path(self, generation: int) -> Path:
        return self.state_root / f"evidence-packet-{generation:04d}.json"

    def _best_history_entry_path(self, generation: int) -> Path:
        return self.state_root / f"best-history-generation-{generation:04d}.json"

    def _generation_finalization_path(self, generation: int) -> Path:
        return self.state_root / f"generation-finalization-{generation:04d}.json"

    @staticmethod
    def _read_json_object(path: Path, *, description: str) -> Mapping[str, Any]:
        if path.is_symlink() or not path.is_file():
            raise DiscoveryControllerError(f"{description} is missing or is a symlink")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DiscoveryControllerError(f"{description} is unreadable: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise DiscoveryControllerError(f"{description} must be a JSON object")
        return payload

    @staticmethod
    def _read_authenticated_json(
        path: Path,
        *,
        expected_hash: str | None,
        description: str,
    ) -> Mapping[str, Any]:
        if not expected_hash:
            raise DiscoveryControllerError(
                f"{description} has no completed-stage output hash"
            )
        if path.is_symlink() or not path.is_file():
            raise DiscoveryControllerError(f"{description} is missing or is a symlink")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DiscoveryControllerError(f"{description} is unreadable: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise DiscoveryControllerError(f"{description} must be a JSON object")
        actual_hash = canonical_hash(payload)
        if actual_hash != expected_hash:
            raise DiscoveryControllerError(
                f"{description} content hash mismatch: expected {expected_hash}, "
                f"found {actual_hash}"
            )
        return payload

    @staticmethod
    def _write_json(path: Path, payload: Any) -> None:
        try:
            atomic_write_text(
                path,
                json.dumps(
                    json.loads(canonical_json(payload)), indent=2, sort_keys=True
                )
                + "\n",
            )
        except OSError as exc:
            raise DiscoveryControllerError(
                f"could not safely publish controller JSON: {path}"
            ) from exc

    @classmethod
    def _write_json_immutable(cls, path: Path, payload: Any) -> None:
        """Write once, accepting an exact replay and rejecting divergence."""
        if path.exists() or path.is_symlink():
            existing = cls._read_json_object(path, description=f"immutable file {path}")
            if canonical_hash(existing) != canonical_hash(payload):
                raise DiscoveryControllerError(
                    f"immutable file {path} was replayed with different content"
                )
            return
        cls._write_json(path, payload)

    @staticmethod
    def _trial_outcome_dict(outcome: TrialOutcome) -> Mapping[str, Any]:
        return {
            "metrics": dict(outcome.metrics), "status": outcome.status,
            **({"split_metrics": {key: dict(value) for key, value in outcome.split_metrics.items()}}
               if outcome.split_metrics else {}),
            "failure_reason": outcome.failure_reason,
            "resource_usage": outcome.resource_usage.to_dict(),
            "checkpoint_best": outcome.checkpoint_best,
            "checkpoint_latest": outcome.checkpoint_latest,
            "checkpoint_best_identity": (
                dict(outcome.checkpoint_best_identity)
                if outcome.checkpoint_best_identity is not None else None
            ),
            "checkpoint_latest_identity": (
                dict(outcome.checkpoint_latest_identity)
                if outcome.checkpoint_latest_identity is not None else None
            ),
            "slice_metrics": {key: dict(value) for key, value in outcome.slice_metrics.items()},
            "learning_curve": [dict(item) for item in outcome.learning_curve],
            "resource_provenance": dict(outcome.resource_provenance),
            "execution_evidence": dict(outcome.execution_evidence),
        }

    @staticmethod
    def _trial_outcome(raw: Mapping[str, Any]) -> TrialOutcome:
        return TrialOutcome(
            metrics=raw["metrics"], status=raw["status"],
            split_metrics=raw.get("split_metrics", {}),
            failure_reason=raw.get("failure_reason"),
            resource_usage=ResourceProfile.from_dict(raw["resource_usage"]),
            checkpoint_best=raw.get("checkpoint_best"),
            checkpoint_latest=raw.get("checkpoint_latest"),
            checkpoint_best_identity=raw.get("checkpoint_best_identity"),
            checkpoint_latest_identity=raw.get("checkpoint_latest_identity"),
            slice_metrics=raw.get("slice_metrics", {}),
            learning_curve=tuple(raw.get("learning_curve", ())),
            resource_provenance=raw.get("resource_provenance", {}),
            execution_evidence=raw.get("execution_evidence", {}),
        )

    @staticmethod
    def _hpo_result_from_dict(raw: Mapping[str, Any]) -> HPORunResult:
        expected = {
            "recipe_id", "algorithm", "workspace", "run_kind", "trials",
            "best_metrics", "best_config", "best_rec_id", "completed",
            "sufficiently_faithful_runs", "state_fingerprint",
        }
        if set(raw) != expected:
            raise DiscoveryControllerError(
                "HPO engine result has missing or unknown fields"
            )
        trials = raw["trials"]
        if not isinstance(trials, (list, tuple)) or not all(
            isinstance(item, Mapping) for item in trials
        ):
            raise DiscoveryControllerError("HPO engine result trials are malformed")
        return HPORunResult(
            recipe_id=str(raw["recipe_id"]),
            algorithm=str(raw["algorithm"]),
            workspace=str(raw["workspace"]),
            run_kind=str(raw["run_kind"]),
            trials=tuple(dict(item) for item in trials),
            best_metrics=dict(raw["best_metrics"]),
            best_config=dict(raw["best_config"]),
            best_rec_id=(
                None if raw["best_rec_id"] is None else int(raw["best_rec_id"])
            ),
            completed=bool(raw["completed"]),
            sufficiently_faithful_runs=int(raw["sufficiently_faithful_runs"]),
            state_fingerprint=str(raw["state_fingerprint"]),
        )

    @staticmethod
    def _feasibility_report(raw: Mapping[str, Any]) -> FeasibilityReport:
        return FeasibilityReport(
            recipe_id=str(raw["recipe_id"]),
            bundle_hash=str(raw["bundle_hash"]),
            started_at=str(raw["started_at"]),
            completed_at=str(raw["completed_at"]),
            results=tuple(GateResult(
                name=str(item["name"]), status=GateStatus(item["status"]),
                required=bool(item["required"]), reason=str(item["reason"]),
                duration_seconds=float(item.get("duration_seconds", 0.0)),
                command_argv=tuple(item.get("command_argv", ())),
                stdout_tail=str(item.get("stdout_tail", "")),
                stderr_tail=str(item.get("stderr_tail", "")),
                details=dict(item.get("details", {})),
                resource_usage=ResourceProfile.from_dict(
                    item.get("resource_usage", {})
                ),
                resource_provenance=dict(
                    item.get("resource_provenance", {})
                ),
                execution_evidence=dict(item.get("execution_evidence", {})),
            ) for item in raw["results"]),
        )


# Descriptive public aliases used by docs and downstream integrations.
ClosedLoopDiscoveryController = DiscoveryController


__all__ = [
    "ClosedLoopDiscoveryController", "DiscoveryController", "DiscoveryControllerError",
    "DiscoveryLoopConfig", "DiscoveryRunPlan", "DiscoveryRunSummary", "ExecutionPolicy",
    "PhaseEvaluator", "ReviewedProposalError", "TerminationReason",
]
