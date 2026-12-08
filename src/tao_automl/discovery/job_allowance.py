# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit command-count authority without resetting scientific or cost state."""

from __future__ import annotations

from dataclasses import dataclass, replace
import re

from . import recipe_execution
from .budget import BudgetManager
from .schema import SchemaValidationError, StrictSchema, canonical_hash


@dataclass(frozen=True, slots=True)
class JobAllowancePolicy(StrictSchema):
    """Authorize one finite increase, not extra compute or new scientific work."""

    previous_max_jobs: int
    max_jobs: int
    reason: str
    version: int = 1

    def __post_init__(self):
        """Reject ambiguous counts, empty reasons and non-increasing policies."""
        if type(self.version) is not int or self.version != 1:
            raise SchemaValidationError("job allowance policy requires version 1")
        if (type(self.previous_max_jobs) is not int or type(self.max_jobs) is not int
                or not 1 <= self.previous_max_jobs < self.max_jobs <= 1_000_000):
            raise SchemaValidationError("job allowance requires 1 <= previous_max_jobs < max_jobs <= 1000000")
        if (not isinstance(self.reason, str) or not self.reason.strip()
                or len(self.reason) > 1024 or any(ord(char) < 32 for char in self.reason)):
            raise SchemaValidationError("job allowance requires a nonempty single-line operator reason")


_FIELDS = {
    "policy", "run_input_hash", "original_envelope_hash", "prior_envelope_hash",
    "effective_envelope_hash", "prior_budget_hash",
}


def _record_shape(record):
    if set(record) != _FIELDS:
        raise ValueError("stored job allowance authorization is malformed")
    for name in _FIELDS - {"policy"}:
        value = record[name]
        if name == "prior_budget_hash" and value is None:
            continue
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            raise ValueError("stored job allowance authorization has an invalid binding")


def resolve_policy(store, problem_id, requested):
    """Restore immutable authority; omitting a flag cannot reset its allowance."""
    if requested is not None and not isinstance(requested, JobAllowancePolicy):
        requested = JobAllowancePolicy.from_dict(requested)
    record = store.get_artifact(problem_id, "job_allowance_policy", "operator")
    if record is None:
        return requested
    _record_shape(record)
    policy = JobAllowancePolicy.from_dict(record["policy"])
    if requested is not None and requested != policy:
        raise ValueError("job allowance policy cannot change or reset on resume")
    return policy


def effective_envelope(envelope, recipe_policy, policy):
    """Preserve all dimensions and the independently authorized concurrency."""
    prior = recipe_execution.effective_envelope(envelope, recipe_policy)
    if policy is None:
        return prior
    if policy.previous_max_jobs != envelope.max_jobs:
        raise ValueError("job allowance does not name the original command-count limit")
    return replace(prior, max_jobs=policy.max_jobs)


def _binding(envelope, recipe_policy, policy):
    prior = recipe_execution.effective_envelope(envelope, recipe_policy)
    effective = effective_envelope(envelope, recipe_policy, policy)
    return {
        "policy": policy.to_dict(),
        "original_envelope_hash": envelope.canonical_fingerprint,
        "prior_envelope_hash": prior.canonical_fingerprint,
        "effective_envelope_hash": effective.canonical_fingerprint,
    }


def restore_budget(envelope, snapshot, recipe_policy, recipe_authorization,
                   policy, authorization=None, *, historical=False):
    """Validate before conversion, retaining every allocation and charge.

    Historical snapshots are used only to authenticate a stale JSON mirror
    against the immutable SQLite ledger; they do not receive new authority.
    """
    prior = recipe_execution.effective_envelope(envelope, recipe_policy)
    if historical:
        for historical_envelope in (envelope, prior):
            if snapshot["envelope_fingerprint"] == historical_envelope.canonical_fingerprint:
                return BudgetManager.from_snapshot(historical_envelope, snapshot)
    if policy is None:
        if authorization is not None:
            raise ValueError("job allowance authorization lacks its policy")
        return recipe_execution.restore_budget(envelope, snapshot, recipe_policy, recipe_authorization)
    effective = effective_envelope(envelope, recipe_policy, policy)
    if authorization is not None:
        _record_shape(authorization)
        if any(authorization[key] != value for key, value in _binding(envelope, recipe_policy, policy).items()):
            raise ValueError("job allowance authorization changed its envelope or policy")
    if snapshot["envelope_fingerprint"] == effective.canonical_fingerprint:
        if authorization is None:
            raise ValueError("extended job allowance lacks persisted operator authorization")
        return BudgetManager.from_snapshot(effective, snapshot)
    original = recipe_execution.restore_budget(envelope, snapshot, recipe_policy, recipe_authorization)
    if authorization is not None and snapshot["content_hash"] != authorization["prior_budget_hash"]:
        raise ValueError("job allowance transition does not match its original snapshot")
    payload = dict(original.snapshot())
    payload.pop("content_hash")
    payload["envelope_fingerprint"] = effective.canonical_fingerprint
    payload["content_hash"] = canonical_hash(payload)
    return BudgetManager.from_snapshot(effective, payload)


def bind_policy(controller):
    """Record approval under the workflow lease, before any new budget snapshot."""
    policy = controller.job_allowance_policy
    if policy is None:
        return
    store, pid = controller.store, controller.problem.problem_id
    binding = {
        **_binding(controller.problem.global_compute_budget, controller.recipe_execution_policy, policy),
        "run_input_hash": canonical_hash(controller._run_input_payload()),
    }
    if controller.budget.envelope != controller._effective_budget_envelope():
        raise ValueError("job allowance manager differs from its approved envelope")
    record = store.get_artifact(pid, "job_allowance_policy", "operator")
    if record is not None:
        _record_shape(record)
        if any(record[key] != value for key, value in binding.items()):
            raise ValueError("job allowance authorization changed scientific or budget identity")
        return
    previous = store.get_latest_budget_snapshot(pid)
    store.put_artifact(pid, "job_allowance_policy", "operator", {
        **binding, "prior_budget_hash": previous["content_hash"] if previous else None,
    })
