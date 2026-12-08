# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator-approved, durable recovery of transient evidence transport failures."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass

from .budget import BudgetState
from .evidence import EvidenceError, EvidenceRetrievalError
from .schema import SchemaValidationError, StrictSchema, canonical_hash


@dataclass(frozen=True, slots=True)
class EvidenceRetryPolicy(StrictSchema):
    """Bound collection attempts, including historical and connector-internal work.

    ``max_attempts`` counts complete collections, not individual HTTP requests.
    Each collection retains the provider's independently bounded internal retries.
    The explicit CPU count accounts for controller allocation during backoff.
    """

    max_attempts: int
    backoff_seconds: float
    controller_cpu_count: int
    version: int = 1

    def __post_init__(self):
        """Reject nonfinite, ambiguous or unbounded operator policies."""
        if type(self.version) is not int or self.version != 1:
            raise SchemaValidationError("evidence retry policy requires version 1")
        if type(self.max_attempts) is not int or not 2 <= self.max_attempts <= 5:
            raise SchemaValidationError("evidence max_attempts must be an integer in 2..5")
        if (type(self.controller_cpu_count) is not int
                or not 1 <= self.controller_cpu_count <= 1024):
            raise SchemaValidationError("evidence retry requires an explicit positive controller CPU count")
        if (isinstance(self.backoff_seconds, bool)
                or not isinstance(self.backoff_seconds, (int, float))
                or not math.isfinite(self.backoff_seconds)
                or not 0 < self.backoff_seconds <= 60):
            raise SchemaValidationError("evidence backoff_seconds must be finite in (0, 60]")
        object.__setattr__(self, "backoff_seconds", float(self.backoff_seconds))

    def delay(self, failures: int) -> float:
        """Return exponential backoff with a finite five-minute ceiling."""
        return min(self.backoff_seconds * 2 ** (failures - 1), 300.0)

    def wait_cost(self, dimensions, seconds: float) -> dict[str, float]:
        """Account for reserved controller CPU time without inventing GPU work."""
        if "cpu_hours" not in dimensions:
            raise EvidenceError("evidence retry backoff requires a cpu_hours budget")
        cost = {name: 0.0 for name in dimensions}
        cost["cpu_hours"] = seconds * self.controller_cpu_count / 3600.0
        if "wall_time_seconds" in cost:
            cost["wall_time_seconds"] = seconds
        return cost

    def maximum_cost(self, per_attempt: Mapping[str, float]) -> dict[str, float]:
        """Expose all collections and delays in the public dry-run envelope."""
        wait = self.wait_cost(per_attempt, sum(self.delay(i) for i in range(1, self.max_attempts)))
        return {name: value * self.max_attempts + wait[name] for name, value in per_attempt.items()}


def transient_retrieval(diagnostic) -> bool:
    """Allow only closed-vocabulary timeout/transport and selected HTTP failures."""
    if not isinstance(diagnostic, Mapping):
        return False
    if set(diagnostic) - {"category", "attempts", "http_status"}:
        return False
    if "attempts" in diagnostic and (
        type(diagnostic["attempts"]) is not int or not 1 <= diagnostic["attempts"] <= 32
    ):
        return False
    status = diagnostic.get("http_status")
    if status is not None and type(status) is not int:
        return False
    # A contradictory authentication/client response must not gain a timeout retry.
    if status is not None and status not in {408, 429, 500, 502, 503, 504}:
        return False
    return diagnostic.get("category") in {"timeout", "transport_error"} or (
        diagnostic.get("category") == "http_status" and status is not None
    )


def resolve_policy(store, problem_id, requested):
    """Load an immutable operator authorization; omission cannot reset its cap."""
    if requested is not None and not isinstance(requested, EvidenceRetryPolicy):
        requested = EvidenceRetryPolicy.from_dict(requested)
    stored = store.get_artifact(problem_id, "evidence_retry_policy", "operator")
    if stored is None:
        return requested
    if set(stored) != {"policy", "run_input_hash"}:
        raise EvidenceError("stored evidence retry authorization is malformed")
    policy = EvidenceRetryPolicy.from_dict(stored["policy"])
    if requested is not None and requested != policy:
        raise EvidenceError("evidence retry policy cannot change or reset on resume")
    return policy


def bind_policy(controller):
    """Authorize recovery under the existing exclusive lease and scientific identity."""
    policy = controller.evidence_retry_policy
    if policy is None:
        return
    policy.wait_cost(controller.budget.dimensions, 0.0)
    run_hash = canonical_hash(controller._run_input_payload())
    stored = controller.store.get_artifact(
        controller.problem.problem_id, "evidence_retry_policy", "operator",
    )
    if stored is not None and stored.get("run_input_hash") != run_hash:
        # A signed protocol transition preserves the old authorization as part
        # of its authenticated ledger prefix. Do not overwrite that row or
        # silently grant a different retry cap under the new research identity.
        from .protocol_upgrade import load_transition  # pylint: disable=import-outside-toplevel
        transition = load_transition(controller.store, controller.problem.problem_id)
        approval = transition["approval"] if transition is not None else {}
        if (stored != {"policy": policy.to_dict(), "run_input_hash": approval.get("old_run_input_hash")}
                or run_hash != approval.get("new_run_input_hash")):
            raise EvidenceError("evidence retry authorization requires its exact signed protocol transition")
        return
    controller.store.put_artifact(
        controller.problem.problem_id, "evidence_retry_policy", "operator",
        {"policy": policy.to_dict(), "run_input_hash": run_hash},
    )


def prior_failures(controller, query, provider_fingerprint):
    """Authenticate all historical attempts and charges before another collection."""
    identity = {"query_fingerprint": canonical_hash(query), "provider_fingerprint": provider_fingerprint}
    failures = []
    for attempt in controller.store.list_artifacts(controller.problem.problem_id, "evidence_retrieval_attempt"):
        if any(attempt.get(key) != value for key, value in identity.items()):
            continue
        allocation_id = attempt["allocation_id"]
        usage = controller.store.get_artifact(
            controller.problem.problem_id, "evidence_retrieval_usage", allocation_id,
        )
        allocation = controller.budget.get(allocation_id)
        if usage is None:
            raise EvidenceError("evidence retry requires a settled usage receipt")
        expected = {**identity, "allocation_id": allocation_id, "maximum_cost": dict(allocation.estimate)}
        if (any(usage.get(key) != value or attempt.get(key) != value for key, value in expected.items())
                or any(allocation.metadata.get(key) != value for key, value in identity.items())
                or allocation.outcome != BudgetState.FAILED
                or usage.get("outcome") != "failed"
                or usage.get("accounted_usage") != dict(allocation.actual)):
            raise EvidenceError("evidence retry requires an authenticated, settled failed attempt")
        if (usage.get("error_type") != "EvidenceRetrievalError"
                or not transient_retrieval(usage.get("retrieval_diagnostic"))):
            raise EvidenceError("prior evidence failure is not eligible for transient recovery")
        failures.append(allocation_id)
    if len(failures) >= controller.evidence_retry_policy.max_attempts:
        raise EvidenceError("evidence retrieval attempt limit exhausted; restart does not reset it")
    return tuple(sorted(failures))


def wait_before_retry(controller, query, provider_fingerprint, failures):
    """Persist a bounded wait independently of research and trainer stage identity."""
    if not failures:
        return
    policy = controller.evidence_retry_policy
    seconds = policy.delay(len(failures))
    identity = {
        "query_fingerprint": canonical_hash(query), "provider_fingerprint": provider_fingerprint,
        "policy_hash": canonical_hash(policy), "failed_allocation_ids": list(failures),
        "delay_seconds": seconds,
    }
    wait_id = "evidence-backoff-" + canonical_hash(identity)[:32]
    pid = controller.problem.problem_id
    waiting = controller.store.get_artifact(pid, "evidence_retry_wait", wait_id)
    if waiting is None:
        waiting = {**identity, "not_before": time.time() + seconds}
        controller.store.put_artifact(pid, "evidence_retry_wait", wait_id, waiting)
    if (set(waiting) != set(identity) | {"not_before"}
            or any(waiting[key] != value for key, value in identity.items())
            or isinstance(waiting["not_before"], bool)
            or not isinstance(waiting["not_before"], (float, int))
            or not math.isfinite(waiting["not_before"])):
        raise EvidenceError("evidence retry waiting state changed identity")
    remaining = max(0.0, waiting["not_before"] - time.time())
    if remaining > seconds + 1:
        raise EvidenceError("evidence retry clock moved backwards; recovery requires reconciliation")
    cost = policy.wait_cost(controller.budget.dimensions, seconds)
    controller._begin_allocation(
        wait_id, "context_building/dynamic_evidence_backoff", cost,
        metadata={"kind": "evidence_retry_wait", **identity},
    )
    # An interrupted wait is conservatively charged on ordinary reconciliation;
    # its original wall-clock deadline, not a new full delay, survives restart.
    end = time.monotonic() + remaining
    while (remaining := end - time.monotonic()) > 0:
        time.sleep(min(remaining, 1.0))
    controller._finish_allocation(wait_id, cost, BudgetState.COMPLETED)
    controller.store.put_artifact(pid, "evidence_retry_ready", wait_id, {
        "waiting_state_hash": canonical_hash(waiting), "allocation_id": wait_id,
    })


def execute_with_recovery(controller, query, providers, provider_fingerprint, operation):
    """Retry only receipt-backed transient failures, never failed scientific evidence."""
    while True:
        failures = prior_failures(controller, query, provider_fingerprint)
        wait_before_retry(controller, query, provider_fingerprint, failures)
        try:
            return controller._execute_evidence_query_once(query, providers, provider_fingerprint, operation)
        except EvidenceRetrievalError as exc:
            if not transient_retrieval(exc.diagnostic):
                raise
            # The next pass independently authenticates settlement, counts all
            # historical attempts, and reserves the wait and next collection.
