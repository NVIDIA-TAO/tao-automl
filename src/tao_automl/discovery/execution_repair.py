# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact, operator-approved repair targets for a successor execution revision.

This module neither launches jobs nor edits optimizer history. A repair must
identify a real failed or withdrawn recommendation, its signed journal, and its
terminal accounting. Successful observations cannot be relabelled as failures.
"""
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Mapping

from .schema import RecipeBundle, StrictSchema, SchemaValidationError, canonical_hash, _freeze
from .evaluation_config_repair import TrainingCoordinateProjection
from .store import StoreError


def _digest(value, label):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise SchemaValidationError(f"execution repair requires an exact {label} digest")


@dataclass(frozen=True, slots=True)
class CompletedFitRecovery(StrictSchema):
    """Exact retained successful fit whose standalone evaluation failed."""

    runtime_bundle: RecipeBundle
    input_identity_hash: str
    configuration_hash: str
    checkpoint_identity_sha256: str
    checkpoint_metadata_sha256: str
    training_request_identity: str
    training_resource_receipt_sha256: str
    projections: tuple[TrainingCoordinateProjection, ...] = ()

    def __post_init__(self):
        """Validate completed-fit identities and bounded coordinate projections."""
        for name in ("input_identity_hash", "configuration_hash", "checkpoint_identity_sha256",
                     "checkpoint_metadata_sha256", "training_request_identity",
                     "training_resource_receipt_sha256"):
            _digest(getattr(self, name), name)
        if (len(self.projections) > 2
                or len({item.budget for item in self.projections}) != len(self.projections)):
            raise SchemaValidationError("completed-fit recovery requires unique bounded coordinates")


@dataclass(frozen=True, slots=True)
class HPORepairTarget(StrictSchema):
    """One existing recommendation, not permission to generate a replacement."""

    recipe_id: str
    algorithm: str
    execution_id: str
    observation_kind: str
    predecessor_journal_hash: str
    observation_hash: str
    terminal_request_id: str
    terminal_accounting_hash: str
    recommendation: Mapping[str, Any]
    completed_fit: CompletedFitRecovery | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True})

    def __post_init__(self):
        """Require one exact failed recommendation and its retained evidence."""
        for name in ("recipe_id", "algorithm", "execution_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", value) is None:
                raise SchemaValidationError(f"execution repair requires a portable {name}")
        if self.observation_kind not in {"failed_trial", "retired_pending"}:
            raise SchemaValidationError("execution repair requires failed or retired-pending evidence")
        for name in ("predecessor_journal_hash", "observation_hash", "terminal_request_id",
                     "terminal_accounting_hash"):
            _digest(getattr(self, name), name)
        if not isinstance(self.recommendation, Mapping) or not 1 <= len(self.recommendation) <= 256:
            raise SchemaValidationError("execution repair requires a bounded exact recommendation")
        canonical_hash(self.recommendation)
        object.__setattr__(self, "recommendation", _freeze(self.recommendation))
        if self.completed_fit is not None and self.observation_kind != "failed_trial":
            raise SchemaValidationError("completed-fit recovery requires an exact failed evaluation trial")


@dataclass(frozen=True, slots=True)
class ExecutionRepairApproval(StrictSchema):
    """Finite successor authority, bound to the preceding execution contract."""

    predecessor_revision: str
    targets: tuple[HPORepairTarget, ...]
    version: int = 1

    def __post_init__(self):
        """Validate finite repair authority without changing scientific scope."""
        if type(self.version) is not int or self.version != 1:
            raise SchemaValidationError("execution repair approval requires version 1")
        _digest(self.predecessor_revision, "predecessor revision")
        if not 1 <= len(self.targets) <= 63:
            raise SchemaValidationError("execution repair requires one to 63 exact targets")
        if len({target.recipe_id for target in self.targets}) != len(self.targets):
            raise SchemaValidationError("execution repair permits one bounded retry per recipe")
        # These engines already expose an exact initial-recommendation API.
        # Do not silently imitate that API for an unsupported inner optimizer.
        if any(target.algorithm not in {"bayesian", "bfbo"} for target in self.targets):
            raise SchemaValidationError("execution repair currently requires Bayesian/BFBO initialization")
        if any(target.completed_fit is not None for target in self.targets) and not self.evaluation_only:
            raise SchemaValidationError("evaluation-only repair must cover every target; do not mix new training")

    @property
    def evaluation_only(self):
        """Report whether every repair reuses an already completed training fit."""
        return bool(self.targets) and all(target.completed_fit is not None for target in self.targets)


def authenticate_target(controller, bundle, target, *, journal_path: Path,
                        predecessor_revision: str, maximum_trials: int):
    """Read and authenticate original evidence without rewriting its journal.

    The caller derives the predecessor directory from the authenticated revision
    chain, not from an operator-provided filesystem path. Budget settlement and
    new-source gate verification are separate, mandatory registration checks.
    """
    # Controller/bridge integration, never an LLM or generated-recipe interface.
    # pylint: disable=protected-access
    from .hpo_bridge import build_external_search_schema

    if not isinstance(target, HPORepairTarget) or target.recipe_id != bundle.recipe_id:
        raise StoreError("execution repair target belongs to another recipe")
    bridge = controller.bridge
    payload = bridge._read_state_json(journal_path, description="execution repair predecessor journal")
    if canonical_hash(payload) != target.predecessor_journal_hash:
        raise StoreError("execution repair predecessor journal changed")
    identity = payload.get("identity")
    expected = {
        "problem_fingerprint": controller.problem.canonical_fingerprint,
        "recipe_id": bundle.recipe_id,
        "recipe_content_hash": bundle.content_hash,
        "workspace": str(journal_path.parent.resolve()),
        "run_kind": "full_hpo",
        "algorithm": target.algorithm,
        "maximum_trials": maximum_trials,
        "deterministic_seed": controller.config.deterministic_seed,
        "search_schema_hash": canonical_hash(build_external_search_schema(bundle)),
    }
    if not isinstance(identity, Mapping) or any(identity.get(k) != v for k, v in expected.items()):
        raise StoreError("execution repair predecessor optimizer identity changed")
    journal = bridge._load_trial_journal(journal_path, bundle=bundle, identity=identity)
    if journal is None or journal["issued_queue"]:
        raise StoreError("execution repair requires a retained journal without unaccounted queued recommendations")
    if canonical_hash(journal) != canonical_hash({k: v for k, v in payload.items() if k != "authenticator"}):
        raise StoreError("execution repair predecessor changed during authentication")
    if target.observation_kind == "failed_trial":
        matches = [trial for trial in journal["trials"] if trial.get("execution_id") == target.execution_id]
        if len(matches) != 1:
            raise StoreError("execution repair lacks one exact failed recommendation")
        observation = matches[0]
        evidence = observation.get("execution_evidence", {})
        command_role = "evaluation" if target.completed_fit is not None else "training"
        from .completed_fit_recovery import completed_command_receipt
        terminal = completed_command_receipt(evidence, command_role)
        if (observation.get("status") != "failure" or observation.get("metrics")
                or evidence.get("operator_execution_revision_sha256") != predecessor_revision
                or terminal != (target.terminal_request_id, target.terminal_accounting_hash)):
            raise StoreError("execution repair cannot replace successful, measured, or unrelated work")
        logical_attempt_id = None
    else:
        observation = journal.get("pending")
        if not isinstance(observation, Mapping) or observation.get("context", {}).get("execution_id") != target.execution_id:
            raise StoreError("execution repair lacks its exact withdrawn pending recommendation")
        logical_attempt_id = observation["context"].get("logical_attempt_id")
        if not isinstance(logical_attempt_id, str) or not logical_attempt_id:
            raise StoreError("execution repair pending recommendation lacks its dispatch identity")
    if (canonical_hash(observation) != target.observation_hash
            or canonical_hash(observation.get("recommendation")) != canonical_hash(target.recommendation)):
        raise StoreError("execution repair changed the original recommendation or observation")
    receipt = controller.scheduler_reconciliation_receipt
    if receipt is None or controller.scheduler_reconciliation_hash != receipt.canonical_fingerprint:
        raise StoreError("execution repair requires complete native terminal reconciliation")
    jobs = [job for job in receipt.observed_state.get("jobs", ())
            if job.get("request_identity") == target.terminal_request_id]
    if (len(jobs) != 1 or jobs[0].get("state") not in {"Error", "Canceled", "Timeout", "Preempted"}
            or jobs[0].get("scheduler_resource_receipt_sha256") != target.terminal_accounting_hash
            or (logical_attempt_id is not None and jobs[0].get("logical_attempt_id") != logical_attempt_id)):
        raise StoreError("execution repair lacks its exact terminal scheduler accounting")
    if target.observation_kind == "retired_pending":
        resource_receipt = jobs[0].get("scheduler_resource_receipt", {})
        census, accounting = resource_receipt.get("sdk_receipt", {}), resource_receipt.get("accounting", {})
        if (
            jobs[0].get("state") != "Canceled"
            or canonical_hash(resource_receipt) != target.terminal_accounting_hash
        ):
            raise StoreError("withdrawn pending repair requires exact never-allocated terminal accounting")
        if (
            census.get("allocation_outcome") != "never_allocated"
            or census.get("never_allocated_attested") is not True
            or census.get("execution_observed") is not False
            or any(accounting.get(key) != 0 for key in (
                "accounted_seconds", "accounted_cpu_seconds", "accounted_gpu_seconds"))
        ):
            raise StoreError("withdrawn pending repair requires exact never-allocated terminal accounting")
    if target.completed_fit is not None:
        from dataclasses import replace
        from .completed_fit_recovery import authenticate_fit
        fit = target.completed_fit
        route = controller.execution_revision.routes[target.recipe_id]
        original = replace(bundle, output_root=str(journal_path.parent / "trial-outputs"), content_hash="")
        expected, effective = route.materialize(original, observation["configuration"], predecessor_revision)
        if expected != fit.runtime_bundle or canonical_hash(effective) != fit.configuration_hash:
            raise StoreError("completed fit differs from its original recommendation/source/output namespace")
        trained = [job for job in receipt.observed_state.get("jobs", ())
                   if job.get("request_identity") == fit.training_request_identity]
        if (len(trained) != 1 or trained[0].get("state") != "Complete"
                or trained[0].get("scheduler_resource_receipt_sha256") != fit.training_resource_receipt_sha256
                or evidence.get("trusted_runner.training.request_identity") != fit.training_request_identity
                or evidence.get("trusted_runner.training.resource_receipt_hash") != fit.training_resource_receipt_sha256):
            raise StoreError("completed fit lacks authenticated successful native training accounting")
        evaluator = controller.execution_revision.evaluators[target.recipe_id][0]
        authenticate_fit(evaluator, target, effective)
    return {
        "target": target.to_dict(), "predecessor_revision": predecessor_revision,
        "journal_identity_hash": canonical_hash(identity),
        "scheduler_reconciliation_hash": receipt.canonical_fingerprint,
        "historical_trial_count": len(journal["trials"]),
        "historical_observations_unchanged": True,
    }


def settle_retired_repair_budget(controller, bundle, target, *, run_claim,
                                 journal_path, predecessor_revision, maximum_trials):
    """Settle an explicitly withdrawn recommendation, never a live job.

    Unlike a checkpoint import, this operation needs no trainer-specific
    continuation object. Its authority is the signed recommendation, exact
    never-allocated command receipt and complete sibling cost census. It never
    grants replay of the cancelled command or changes its deadline.
    """
    # pylint: disable=protected-access
    from .budget import BudgetExceededError, BudgetState

    pid = controller.problem.problem_id
    if (
        not controller.scheduler_managed_execution
        or not controller._uses_persisted_budget
    ):
        raise StoreError("repair settlement requires an owned workflow and an exact pending withdrawal")
    if (
        run_claim.problem_id != pid
        or run_claim.stage != "discovery_run"
        or run_claim.owner != controller.owner
        or not run_claim.acquired
    ):
        raise StoreError("repair settlement requires an owned workflow and an exact pending withdrawal")
    if (
        target.observation_kind != "retired_pending"
    ):
        raise StoreError("repair settlement requires an owned workflow and an exact pending withdrawal")
    controller.store.heartbeat_stage(run_claim, lease_seconds=controller.config.stage_lease_seconds)
    evidence = authenticate_target(controller, bundle, target, journal_path=journal_path,
                                   predecessor_revision=predecessor_revision, maximum_trials=maximum_trials)
    job, = [item for item in controller.scheduler_reconciliation_receipt.observed_state["jobs"]
            if item.get("request_identity") == target.terminal_request_id]
    logical_id = job["logical_attempt_id"]
    child = controller.budget.get(logical_id)
    if (child.parent_id is None or any(child.estimate.values()) or any(child.actual.values())
            or not child.category_path.startswith("full_hpo/")
            or child.metadata.get("recipe_id") != bundle.recipe_id):
        raise StoreError("repair withdrawal lacks its exact original full-HPO job lease")
    parent = controller.budget.get(child.parent_id)
    kind = "operator_repair_pending_retirement"
    binding = {"version": 1, "target": target.to_dict(), "predecessor_revision": predecessor_revision,
               "allocation_id": logical_id, "parent_allocation_id": parent.allocation_id}
    prior = controller.store.get_artifact(pid, kind, logical_id)
    if prior is not None and any(prior.get(key) != value for key, value in binding.items()):
        raise StoreError("repair withdrawal changed its accounting authority")
    if parent.outcome is not None:
        settlement = controller.store.get_artifact(pid, "scheduler_terminal_usage_settlement", parent.allocation_id)
        if (
            prior is None
            or settlement is None
            or parent.outcome != BudgetState.FAILED
            or child.outcome != BudgetState.FAILED
        ):
            raise StoreError("repair withdrawal has no exact completed settlement")
        if (
            any(settlement.get(key) != value for key, value in prior["coverage"].items())
            or dict(parent.actual) != settlement["actual"]
        ):
            raise StoreError("repair withdrawal has no exact completed settlement")
        return prior
    summaries = controller._scheduler_retryable_logical_attempts(accounting_only_logical_ids=frozenset({logical_id}))
    coverage = controller._complete_terminal_budget_coverage(parent, {logical_id}, summaries)
    if coverage is None:
        raise StoreError("repair withdrawal lacks complete sibling cost coverage")
    if any(coverage["resources"].get(name, 0.0) > amount for name, amount in parent.estimate.items()):
        raise BudgetExceededError("repair withdrawal exceeded its original compute allowance")
    record = {**binding, "coverage": coverage, "evidence": evidence}
    if prior is not None:
        if prior["coverage"] != coverage:
            raise StoreError("repair withdrawal terminal costs changed")
        record = prior
    controller.store.put_operational_artifact(pid, kind, logical_id, record)
    submitted = controller.budget.snapshot()["submitted_jobs"]
    controller._settle_complete_terminal_usage(parent, coverage)
    if controller.budget.snapshot()["submitted_jobs"] != submitted:
        raise StoreError("repair withdrawal changed submitted-job accounting")
    controller._persist_budget()
    return record
