# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator-authorized recipe parallelism without changing scientific inputs."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import ContextVar
from dataclasses import dataclass, replace

from .budget import BudgetExceededError, BudgetManager
from .schema import StrictSchema, canonical_hash


@dataclass(frozen=True, slots=True)
class RecipeExecutionPolicy(StrictSchema):
    """Authorize concurrent independent recipes, not larger individual trials."""

    max_concurrent_recipes: int
    version: int = 1

    def __post_init__(self):
        """Require a finite explicit operator concurrency authorization."""
        if type(self.version) is not int or self.version != 1:
            raise ValueError("recipe execution policy requires version 1")
        if (type(self.max_concurrent_recipes) is not int
                or not 1 <= self.max_concurrent_recipes <= 64):
            raise ValueError("max_concurrent_recipes must be an integer in 1..64")


def resolve_policy(store, problem_id, requested):
    """Restore an immutable policy; omission cannot turn parallel execution off."""
    if requested is not None and not isinstance(requested, RecipeExecutionPolicy):
        requested = RecipeExecutionPolicy.from_dict(requested)
    stored = store.get_artifact(problem_id, "recipe_execution_policy", "operator")
    if stored is None:
        return requested
    policy = RecipeExecutionPolicy.from_dict(stored["policy"])
    if requested is not None and requested != policy:
        raise ValueError("recipe execution policy cannot change on resume")
    return policy


def effective_envelope(envelope, policy):
    """Change only the explicitly authorized simultaneous-job ceiling."""
    if policy is None:
        return envelope
    return replace(envelope, max_concurrency=max(
        envelope.max_concurrency, policy.max_concurrent_recipes,
    ))


def restore_budget(envelope, snapshot, policy, authorization=None):
    """Retain every original charge and reservation across a policy activation."""
    effective = effective_envelope(envelope, policy)
    if snapshot["envelope_fingerprint"] == effective.canonical_fingerprint:
        if effective != envelope and authorization is None:
            raise ValueError("parallel budget lacks persisted operator authorization")
        return BudgetManager.from_snapshot(effective, snapshot)
    original = BudgetManager.from_snapshot(envelope, snapshot)
    if authorization is not None and snapshot["content_hash"] != authorization["prior_budget_hash"]:
        raise ValueError("parallel budget transition does not match its original snapshot")
    payload = dict(original.snapshot())
    payload.pop("content_hash")
    payload["envelope_fingerprint"] = effective.canonical_fingerprint
    payload["content_hash"] = canonical_hash(payload)
    return BudgetManager.from_snapshot(effective, payload)


def bind_policy(controller, *, persist=True):
    """Commit the authorization under the sole controller lease, before dispatch."""
    policy = controller.recipe_execution_policy
    if policy is None:
        return
    store, pid = controller.store, controller.problem.problem_id
    original = controller.problem.global_compute_budget
    binding = {
        "policy": policy.to_dict(),
        "run_input_hash": canonical_hash(controller._run_input_payload()),
        "original_envelope_hash": original.canonical_fingerprint,
        "effective_envelope_hash": effective_envelope(original, policy).canonical_fingerprint,
    }
    stored = store.get_artifact(pid, "recipe_execution_policy", "operator")
    if stored is not None:
        if set(stored) != set(binding) | {"prior_budget_hash"} or any(
            stored[key] != value for key, value in binding.items()
        ):
            raise ValueError("recipe execution authorization changed scientific or budget identity")
    else:
        previous = store.get_latest_budget_snapshot(pid)
        store.put_artifact(pid, "recipe_execution_policy", "operator", {
            **binding, "prior_budget_hash": previous["content_hash"] if previous else None,
        })
    if persist:
        controller._persist_budget()


_HANDOFF_EVENT: ContextVar[threading.Event | None] = ContextVar("discovery_wave_handoff", default=None)


def check_controller_handoff():
    """Detach observation on a peer's recoverable failure, never cancel its job."""
    event = _HANDOFF_EVENT.get()
    if event is not None and event.is_set():
        from .hpo_bridge import RetryableTrialError
        raise RetryableTrialError("parallel recipe controller handoff requested; live workers retained")


def ordered_wave(items, operation, *, workers):
    """Run a bounded wave; join existing work and return outcomes in input order.

    No worker shares optimizer state, and no queued work starts after a failed
    batch. Caller-owned exception classification remains unchanged. A host
    rollover leaves scheduler workers to the ordinary durable resume protocol.
    """
    items = tuple(items)
    if workers == 1:
        for item in items:
            yield item, operation(item), None
        return
    for start in range(0, len(items), workers):
        batch = items[start:start + workers]
        from .hpo_bridge import ExecutionControlPlaneError, RetryableTrialError
        handoff = threading.Event()
        control_error = None

        def execute(item, wave_handoff=handoff):
            token = _HANDOFF_EVENT.set(wave_handoff)
            try:
                check_controller_handoff()
                return operation(item)
            finally:
                _HANDOFF_EVENT.reset(token)

        with ThreadPoolExecutor(max_workers=len(batch), thread_name_prefix="discovery-recipe") as executor:
            futures = {executor.submit(execute, item): index for index, item in enumerate(batch)}
            outcomes = [None] * len(batch)
            for future in as_completed(futures):
                index = futures[future]
                item = batch[index]
                try:
                    outcomes[index] = (item, future.result(), None)
                except Exception as exc:  # Preserve exact failures for controller classification.
                    outcomes[index] = (item, None, exc)
                    if isinstance(exc, (ExecutionControlPlaneError, RetryableTrialError)) and control_error is None:
                        control_error = exc
                        # Scheduler observers cooperate at polling/submission
                        # boundaries. They leave live allocations and receipts
                        # intact so the supervisor can resume the entire wave.
                        handoff.set()
        if control_error is not None:
            # Completed siblings already have durable stage/trial receipts.
            # Never seal a budget-exhausted summary over an unresolved worker.
            raise control_error
        # An occupied reservation is not exhausted compute. After sibling work
        # settles, retry admission once through the same authenticated caches.
        # Never retry uncertainty/integrity failures or an all-denied batch.
        if any(error is None for _, _, error in outcomes):
            for index, (item, _, error) in enumerate(outcomes):
                if isinstance(error, BudgetExceededError):
                    try:
                        outcomes[index] = (item, operation(item), None)
                    except Exception as exc:
                        outcomes[index] = (item, None, exc)
        yield from outcomes
        if any(error is not None for _, _, error in outcomes):
            return


_OPTIMIZER_LOCK = threading.RLock()


class IsolatedOptimizer:
    """Protect legacy module-global RNGs during short optimizer operations only.

    Trainer execution never holds this lock. Each recipe retains the existing
    optimizer's exact persisted random stream, including across controller resume.
    """

    def __init__(self, factory, **kwargs):
        from tao_automl.brain.base import AutoMLAlgorithmBase
        self._rng = AutoMLAlgorithmBase
        with _OPTIMIZER_LOCK:
            caller_state = self._rng.capture_rng_state()
            try:
                self._optimizer = factory(**kwargs)
                self._state = self._rng.capture_rng_state()
            finally:
                self._rng.restore_rng_state(caller_state)

    def __getattr__(self, name):
        """Delegate optimizer operations while restoring their private RNG state."""
        value = getattr(self._optimizer, name)
        if not callable(value):
            return value

        def invoke(*args, **kwargs):
            with _OPTIMIZER_LOCK:
                caller_state = self._rng.capture_rng_state()
                try:
                    self._rng.restore_rng_state(self._state)
                    return value(*args, **kwargs)
                finally:
                    self._state = self._rng.capture_rng_state()
                    self._rng.restore_rng_state(caller_state)
        return invoke
