# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit compute authority for an existing run, without forgiving spending."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math
import re
from types import MappingProxyType

from . import job_allowance
from .budget import BudgetManager
from .schema import SchemaValidationError, StrictSchema, canonical_hash


@dataclass(frozen=True, slots=True)
class ComputeAllowancePolicy(StrictSchema):
    """Approve one finite increase to cumulative compute, not scientific scope."""

    previous_limits: Mapping[str, float]
    limits: Mapping[str, float]
    reason: str
    version: int = 1

    def __post_init__(self):
        """Require finite increases to matching existing compute dimensions."""
        if type(self.version) is not int or self.version != 1:
            raise SchemaValidationError("compute allowance policy requires version 1")
        allowed = {"cpu_hours", "gpu_hours", "wall_time_seconds"}
        if (not isinstance(self.previous_limits, Mapping) or not isinstance(self.limits, Mapping)
                or not self.limits or set(self.previous_limits) != set(self.limits)
                or not set(self.limits) <= allowed):
            raise SchemaValidationError("compute allowance requires matching existing CPU/GPU/wall-time dimensions")
        for name, current in self.previous_limits.items():
            new = self.limits[name]
            if (
                isinstance(current, bool)
                or isinstance(new, bool)
                or not isinstance(current, (int, float))
                or not isinstance(new, (int, float))
            ):
                raise SchemaValidationError("compute allowance limits must be finite, nonnegative and strictly increasing")
            if (
                not math.isfinite(current)
                or not math.isfinite(new)
                or not 0 <= current < new
            ):
                raise SchemaValidationError("compute allowance limits must be finite, nonnegative and strictly increasing")
        if (not isinstance(self.reason, str) or not self.reason.strip()
                or len(self.reason) > 1024 or any(ord(char) < 32 for char in self.reason)):
            raise SchemaValidationError("compute allowance requires a nonempty single-line operator reason")
        for field in ("previous_limits", "limits"):
            object.__setattr__(self, field, MappingProxyType({
                name: float(value) for name, value in getattr(self, field).items()
            }))


_FIELDS = {
    "policy", "run_input_hash", "original_envelope_hash", "prior_envelope_hash",
    "effective_envelope_hash", "prior_budget_hash", "prior_authorizations_hash",
}


def _record_shape(record):
    if not isinstance(record, Mapping) or set(record) != _FIELDS:
        raise ValueError("stored compute allowance authorization is malformed")
    for name in _FIELDS - {"policy"}:
        if not isinstance(record[name], str) or re.fullmatch(r"[0-9a-f]{64}", record[name]) is None:
            raise ValueError("stored compute allowance authorization has an invalid binding")


def resolve_policy(store, problem_id, requested):
    """Omission restores authority; a modified file cannot replace an approval."""
    if requested is not None and not isinstance(requested, ComputeAllowancePolicy):
        requested = ComputeAllowancePolicy.from_dict(requested)
    record = store.get_artifact(problem_id, "compute_allowance_policy", "operator")
    if record is None:
        if requested is not None and store.get_latest_budget_snapshot(problem_id) is None:
            raise ValueError("compute allowance requires an existing persisted run; set the original budget for a new run")
        return requested
    _record_shape(record)
    policy = ComputeAllowancePolicy.from_dict(record["policy"])
    if requested is not None and requested != policy:
        raise ValueError("compute allowance policy cannot change or reset on resume")
    if store.get_latest_budget_snapshot(problem_id) is None:
        raise ValueError("compute allowance authorization has lost its persisted budget")
    return policy


def effective_envelope(envelope, recipe_policy, job_policy, policy):
    """Retain units, category limits, exploration reserve and independent caps."""
    prior = job_allowance.effective_envelope(envelope, recipe_policy, job_policy)
    if policy is None:
        return prior
    current = {item.name: item.limit for item in prior.limits}
    if any(name not in current or current[name] != value for name, value in policy.previous_limits.items()):
        raise ValueError("compute allowance does not name the original compute limits")
    return replace(prior, limits=tuple(
        replace(item, limit=policy.limits[item.name]) if item.name in policy.limits else item
        for item in prior.limits
    ))


def _binding(envelope, recipe_policy, job_policy, policy, recipe_authorization, job_authorization):
    return {
        "policy": policy.to_dict(),
        "original_envelope_hash": envelope.canonical_fingerprint,
        "prior_envelope_hash": job_allowance.effective_envelope(envelope, recipe_policy, job_policy).canonical_fingerprint,
        "effective_envelope_hash": effective_envelope(envelope, recipe_policy, job_policy, policy).canonical_fingerprint,
        "prior_authorizations_hash": canonical_hash({
            "recipe_execution": recipe_authorization, "job_allowance": job_authorization,
        }),
    }


def restore_budget(envelope, snapshot, recipe_policy, recipe_authorization,
                   job_policy, job_authorization, policy, authorization=None, *, historical=False):
    """Authenticate before conversion; retain every allocation and transition."""
    if policy is None:
        if authorization is not None:
            raise ValueError("compute allowance authorization lacks its policy")
        return job_allowance.restore_budget(envelope, snapshot, recipe_policy, recipe_authorization,
                                            job_policy, job_authorization, historical=historical)
    effective = effective_envelope(envelope, recipe_policy, job_policy, policy)
    if authorization is not None:
        _record_shape(authorization)
        binding = _binding(envelope, recipe_policy, job_policy, policy, recipe_authorization, job_authorization)
        if any(authorization[key] != value for key, value in binding.items()):
            raise ValueError("compute allowance authorization changed its policy, envelope or prior authority")
    if snapshot["envelope_fingerprint"] == effective.canonical_fingerprint:
        if authorization is None:
            raise ValueError("extended compute budget lacks persisted operator authorization")
        return BudgetManager.from_snapshot(effective, snapshot)
    prior = job_allowance.restore_budget(envelope, snapshot, recipe_policy, recipe_authorization,
                                         job_policy, job_authorization, historical=historical)
    if historical:
        return prior
    payload = dict(prior.snapshot())
    if authorization is not None and payload["content_hash"] != authorization["prior_budget_hash"]:
        raise ValueError("compute allowance transition does not match its original snapshot")
    payload.pop("content_hash")
    payload["envelope_fingerprint"] = effective.canonical_fingerprint
    payload["content_hash"] = canonical_hash(payload)
    return BudgetManager.from_snapshot(effective, payload)


def bind_policy(controller):
    """Publish the approval under the workflow lease before expanded spending."""
    policy = controller.compute_allowance_policy
    if policy is None:
        return
    store, pid = controller.store, controller.problem.problem_id
    envelope = controller.problem.global_compute_budget
    recipe_auth = store.get_artifact(pid, "recipe_execution_policy", "operator")
    job_auth = store.get_artifact(pid, "job_allowance_policy", "operator")
    binding = {
        **_binding(envelope, controller.recipe_execution_policy, controller.job_allowance_policy,
                   policy, recipe_auth, job_auth),
        "run_input_hash": canonical_hash(controller._run_input_payload()),
    }
    if controller.budget.envelope.canonical_fingerprint != binding["effective_envelope_hash"]:
        raise ValueError("compute allowance manager differs from its approved envelope")
    record = store.get_artifact(pid, "compute_allowance_policy", "operator")
    if record is not None:
        _record_shape(record)
        if any(record[key] != value for key, value in binding.items()):
            raise ValueError("compute allowance authorization changed scientific or budget identity")
        return
    previous = store.get_latest_budget_snapshot(pid)
    if previous is None:
        raise ValueError("compute allowance requires an existing persisted budget")
    prior = job_allowance.restore_budget(envelope, previous, controller.recipe_execution_policy,
                                         recipe_auth, controller.job_allowance_policy, job_auth)
    store.put_artifact(pid, "compute_allowance_policy", "operator", {
        **binding, "prior_budget_hash": prior.snapshot()["content_hash"],
    })
