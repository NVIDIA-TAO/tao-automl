# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed hierarchical accounting for Discovery Mode resources."""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

from tao_automl.discovery.schema import BudgetEnvelope, ResourceProfile, canonical_hash, canonical_json


class BudgetError(RuntimeError):
    """Base class for budget accounting failures."""


class BudgetExceededError(BudgetError):
    """A reservation would exceed an approved resource or job envelope."""


class BudgetConcurrencyError(BudgetExceededError):
    """Active work occupies a slot; this is not cumulative budget exhaustion."""


class BudgetTransitionError(BudgetError):
    """An allocation attempted an invalid or unsafe lifecycle transition."""


class BudgetDimensionError(BudgetError):
    """A cost is missing a dimension or uses an unapproved dimension."""


class BudgetState(str, Enum):
    """Every state required by the hierarchical accounting contract."""

    PROPOSED = "proposed"
    RESERVED = "reserved"
    SUBMITTED = "submitted"
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    CONSUMED = "consumed"
    RELEASED = "released"


_ACTIVE_STATES = {BudgetState.SUBMITTED, BudgetState.PENDING, BudgetState.RUNNING}
_TERMINAL_STATES = {BudgetState.COMPLETED, BudgetState.FAILED, BudgetState.CANCELLED}


@dataclass(frozen=True, slots=True)
class BudgetTransition:
    """One ordered state transition in the durable budget ledger."""

    sequence: int
    allocation_id: str
    from_state: BudgetState | None
    to_state: BudgetState
    reason: str


@dataclass(frozen=True, slots=True)
class BudgetAllocation:
    """Read-only snapshot of one hierarchical allocation."""

    allocation_id: str
    category_path: str
    estimate: Mapping[str, float]
    actual: Mapping[str, float]
    released: Mapping[str, float]
    state: BudgetState
    accounting_state: BudgetState
    job_count: int
    exploration: bool
    parent_id: str | None
    outcome: BudgetState | None
    metadata: Mapping[str, Any]


@dataclass(slots=True)
class _Allocation:
    allocation_id: str
    category_path: str
    estimate: dict[str, float]
    state: BudgetState
    accounting_state: BudgetState
    job_count: int
    exploration: bool
    parent_id: str | None
    metadata: dict[str, Any]
    actual: dict[str, float] = field(default_factory=dict)
    released: dict[str, float] = field(default_factory=dict)
    outcome: BudgetState | None = None

    def frozen(self) -> BudgetAllocation:
        return BudgetAllocation(
            allocation_id=self.allocation_id,
            category_path=self.category_path,
            estimate=MappingProxyType(dict(self.estimate)),
            actual=MappingProxyType(dict(self.actual)),
            released=MappingProxyType(dict(self.released)),
            state=self.state,
            accounting_state=self.accounting_state,
            job_count=self.job_count,
            exploration=self.exploration,
            parent_id=self.parent_id,
            outcome=self.outcome,
            metadata=MappingProxyType(dict(self.metadata)),
        )


class BudgetManager:
    """Reserve-before-submit accounting over all discovery workflow phases.

    ``BudgetEnvelope.limits`` is authoritative.  A caller must report every
    declared dimension for each proposal, even when its value is zero.  This
    avoids treating unknown GPU, token, storage, or wall-time cost as free.

    Optional category pools apply to a path and every descendant path, e.g.
    ``micro_hpo`` covers ``micro_hpo/generation-2``.  Both the pool and global
    envelope are checked atomically under the manager lock. Public callers
    declare these pools on ``BudgetEnvelope``. The constructor keyword remains
    for compatibility with earlier programmatic callers; when the envelope
    declares pools, that keyword must describe the exact same limits. Legacy
    constructor-only pools are not adopted from a snapshot because a resumed
    run must recover its approval from the typed envelope itself.
    """

    STANDARD_PHASES = (
        "context_building",
        "llm_research",
        "static_checks",
        "smoke_tests",
        "micro_hpo",
        "composition",
        "full_hpo",
        "confirmation",
        "final_evaluation",
    )

    def __init__(
        self,
        envelope: BudgetEnvelope,
        *,
        category_limits: Mapping[str, Mapping[str, float]] | None = None,
    ):
        self.envelope = envelope
        self._limits = {item.name: float(item.limit) for item in envelope.limits}
        self._units = {item.name: item.unit for item in envelope.limits}
        self._allocations: dict[str, _Allocation] = {}
        self._category_limits: dict[str, dict[str, float]] = {}
        self._transitions: list[BudgetTransition] = []
        self._submitted_jobs = 0
        self._exploration_reserve_released = False
        self._lock = threading.RLock()
        declared_category_limits = {
            path: dict(limits)
            for path, limits in envelope.category_limits.items()
        }
        selected_category_limits = (
            declared_category_limits
            if category_limits is None
            else category_limits
        )
        if not isinstance(selected_category_limits, Mapping):
            raise BudgetError("category limits must be an object")
        for path, limits in selected_category_limits.items():
            self.configure_category(path, limits)
        if (
            category_limits is not None
            and declared_category_limits
            and self._category_limits != declared_category_limits
        ):
            raise BudgetError(
                "explicit category limits disagree with the approved BudgetEnvelope"
            )

    @property
    def dimensions(self) -> tuple[str, ...]:
        """Return approved budget dimensions in deterministic order."""
        return tuple(sorted(self._limits))

    def configure_category(self, category_path: str, limits: Mapping[str, float]) -> None:
        """Set an idempotent sub-envelope for a workflow category."""
        path = self._normalize_path(category_path)
        if not isinstance(limits, Mapping):
            raise BudgetDimensionError("category limits must be an object")
        normalized = self._normalize_partial(limits, f"category {path!r}")
        if not normalized:
            raise BudgetDimensionError("a category limit must constrain at least one dimension")
        approved = {
            approved_path: dict(values)
            for approved_path, values in self.envelope.category_limits.items()
        }
        if approved and (path not in approved or normalized != approved[path]):
            raise BudgetError(
                "category limits disagree with the approved BudgetEnvelope"
            )
        for name, value in normalized.items():
            if value > self._limits[name]:
                raise BudgetExceededError(
                    f"category {path!r} limit for {name} exceeds the global envelope"
                )
        with self._lock:
            if path in self._category_limits and self._category_limits[path] != normalized:
                raise BudgetTransitionError(f"category {path!r} is already configured")
            self._category_limits[path] = normalized

    def propose(
        self,
        allocation_id: str,
        category_path: str,
        estimate: Mapping[str, float] | ResourceProfile,
        *,
        job_count: int = 0,
        exploration: bool = False,
        parent_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> BudgetAllocation:
        """Record estimated work without reserving or submitting it."""
        if not allocation_id or not allocation_id.strip():
            raise ValueError("allocation_id must be non-empty")
        if isinstance(job_count, bool) or not isinstance(job_count, int) or job_count < 0:
            raise ValueError("job_count must be a non-negative integer")
        path = self._normalize_path(category_path)
        amounts = self._normalize_complete(estimate, f"allocation {allocation_id!r}")
        normalized_metadata = dict(metadata or {})
        # Validate at proposal time so persistence cannot fail after resources
        # have already been reserved or submitted.
        canonical_hash(normalized_metadata)
        with self._lock:
            existing = self._allocations.get(allocation_id)
            if existing:
                expected = {
                    "category_path": path,
                    "estimate": amounts,
                    "job_count": job_count,
                    "exploration": bool(exploration),
                    "parent_id": parent_id,
                    "metadata": normalized_metadata,
                }
                actual = {
                    "category_path": existing.category_path,
                    "estimate": existing.estimate,
                    "job_count": existing.job_count,
                    "exploration": existing.exploration,
                    "parent_id": existing.parent_id,
                    "metadata": existing.metadata,
                }
                if expected != actual:
                    raise BudgetTransitionError(
                        f"allocation {allocation_id!r} was reproposed with different content"
                    )
                return existing.frozen()
            if parent_id:
                parent = self._allocations.get(parent_id)
                if parent is None:
                    raise BudgetTransitionError(f"unknown parent allocation {parent_id!r}")
                if parent.outcome is not None:
                    raise BudgetTransitionError(
                        f"parent allocation {parent_id!r} is already terminal"
                    )
                if not self._is_descendant(path, parent.category_path):
                    raise BudgetTransitionError(
                        f"child category {path!r} must descend from {parent.category_path!r}"
                    )
            allocation = _Allocation(
                allocation_id=allocation_id,
                category_path=path,
                estimate=amounts,
                state=BudgetState.PROPOSED,
                accounting_state=BudgetState.PROPOSED,
                job_count=job_count,
                exploration=bool(exploration),
                parent_id=parent_id,
                metadata=normalized_metadata,
            )
            self._allocations[allocation_id] = allocation
            self._record_transition(allocation, None, BudgetState.PROPOSED, "proposal recorded")
            return allocation.frozen()

    def can_reserve(self, allocation_id: str) -> tuple[bool, str | None]:
        """Check whether an allocation fits every applicable envelope."""
        with self._lock:
            allocation = self._require(allocation_id)
            if allocation.state == BudgetState.RESERVED:
                return True, None
            if allocation.state != BudgetState.PROPOSED:
                return False, f"allocation is already {allocation.state.value}"
            try:
                self._check_reservation(allocation, allocation.estimate)
                self._check_job_reservation(allocation)
                self._check_parent_reservation(allocation)
            except BudgetError as exc:
                return False, str(exc)
            return True, None

    def reserve(self, allocation_id: str) -> BudgetAllocation:
        """Atomically reserve an approved allocation's full estimate."""
        with self._lock:
            allocation = self._require(allocation_id)
            if (
                allocation.accounting_state == BudgetState.RESERVED
                and allocation.state in {
                    BudgetState.RESERVED,
                    BudgetState.SUBMITTED,
                    BudgetState.PENDING,
                    BudgetState.RUNNING,
                }
            ):
                return allocation.frozen()
            if allocation.state != BudgetState.PROPOSED:
                raise BudgetTransitionError(
                    f"only proposed allocations can be reserved, got {allocation.state.value}"
                )
            self._check_reservation(allocation, allocation.estimate)
            self._check_job_reservation(allocation)
            self._check_parent_reservation(allocation)
            self._transition(allocation, BudgetState.RESERVED, "approved envelope reserved")
            allocation.accounting_state = BudgetState.RESERVED
            return allocation.frozen()

    def increase_reservation(
        self,
        allocation_id: str,
        new_estimate: Mapping[str, float] | ResourceProfile,
    ) -> BudgetAllocation:
        """Increase a live reservation before an overrun is consumed."""
        amounts = self._normalize_complete(new_estimate, f"allocation {allocation_id!r}")
        with self._lock:
            allocation = self._require(allocation_id)
            if allocation.accounting_state != BudgetState.RESERVED:
                raise BudgetTransitionError("only live reservations can be increased")
            if any(amounts[name] < allocation.estimate[name] for name in self._limits):
                raise BudgetTransitionError("increase_reservation cannot reduce a reservation")
            incremental = {
                name: amounts[name] - allocation.estimate[name] for name in self._limits
            }
            self._check_reservation(allocation, incremental, exclude_self=False)
            allocation.estimate = amounts
            self._record_transition(
                allocation, allocation.state, allocation.state, "reservation increased",
            )
            return allocation.frozen()

    def submit(self, allocation_id: str) -> BudgetAllocation:
        """Mark reserved sequential work submitted while enforcing both caps.

        ``job_count`` is the cumulative number of physical commands in this
        logical allocation. Commands within one allocation execute serially,
        so its peak concurrency is one slot whenever ``job_count`` is nonzero.
        """
        with self._lock:
            allocation = self._require(allocation_id)
            if allocation.state in {
                BudgetState.SUBMITTED,
                BudgetState.PENDING,
                BudgetState.RUNNING,
            }:
                return allocation.frozen()
            if allocation.state != BudgetState.RESERVED:
                raise BudgetTransitionError("submission requires a prior reservation")
            if self._submitted_jobs + allocation.job_count > self.envelope.max_jobs:
                raise BudgetExceededError(
                    f"submission would exceed max_jobs={self.envelope.max_jobs}"
                )
            if self._active_jobs() + self._concurrency_slots(allocation) > (
                self.envelope.max_concurrency
            ):
                raise BudgetConcurrencyError(
                    f"submission would exceed max_concurrency={self.envelope.max_concurrency}"
                )
            self._submitted_jobs += allocation.job_count
            self._transition(allocation, BudgetState.SUBMITTED, "work submitted")
            return allocation.frozen()

    def mark_pending(self, allocation_id: str) -> BudgetAllocation:
        """Record scheduler acceptance of a submitted allocation."""
        return self._advance(
            allocation_id, {BudgetState.SUBMITTED}, BudgetState.PENDING, "scheduler reports pending",
        )

    def mark_running(self, allocation_id: str) -> BudgetAllocation:
        """Record that a submitted or pending allocation is running."""
        return self._advance(
            allocation_id,
            {BudgetState.SUBMITTED, BudgetState.PENDING},
            BudgetState.RUNNING,
            "scheduler reports running",
        )

    def _advance(
        self,
        allocation_id: str,
        allowed: set[BudgetState],
        target: BudgetState,
        reason: str,
    ) -> BudgetAllocation:
        with self._lock:
            allocation = self._require(allocation_id)
            if allocation.state == target:
                return allocation.frozen()
            if allocation.state not in allowed:
                raise BudgetTransitionError(
                    f"cannot transition {allocation.state.value} to {target.value}"
                )
            self._transition(allocation, target, reason)
            return allocation.frozen()

    def settle(
        self,
        allocation_id: str,
        actual: Mapping[str, float] | ResourceProfile,
        *,
        outcome: BudgetState = BudgetState.COMPLETED,
        reason: str = "usage reconciled",
    ) -> BudgetAllocation:
        """Consume measured usage and release the unused reservation atomically."""
        if outcome not in _TERMINAL_STATES:
            raise BudgetTransitionError("settlement outcome must be completed, failed, or cancelled")
        amounts = self._normalize_complete(actual, f"actual usage {allocation_id!r}")
        with self._lock:
            allocation = self._require(allocation_id)
            if allocation.outcome is not None:
                if allocation.outcome != outcome or allocation.actual != amounts:
                    raise BudgetTransitionError(
                        f"allocation {allocation_id!r} was already reconciled differently"
                    )
                return allocation.frozen()
            if allocation.accounting_state != BudgetState.RESERVED:
                raise BudgetTransitionError("usage can only settle against a live reservation")
            live_children = sorted(
                item.allocation_id
                for item in self._allocations.values()
                if item.parent_id == allocation_id and item.outcome is None
            )
            if live_children:
                raise BudgetTransitionError(
                    f"cannot settle parent allocation {allocation_id!r} while it has "
                    "nonterminal children: " + ", ".join(live_children)
                )
            if any(amounts[name] > allocation.estimate[name] for name in self._limits):
                exceeded = [
                    name for name in self._limits if amounts[name] > allocation.estimate[name]
                ]
                raise BudgetExceededError(
                    "actual usage exceeded its reservation for " + ", ".join(exceeded)
                )
            allocation.actual = amounts
            allocation.released = {
                name: allocation.estimate[name] - amounts[name] for name in self._limits
            }
            allocation.outcome = outcome
            allocation.accounting_state = (
                BudgetState.CONSUMED
                if any(value > 0 for value in amounts.values())
                else BudgetState.RELEASED
            )
            self._transition(allocation, outcome, reason)
            # Accounting transitions are separately visible without erasing the
            # scheduler outcome stored in ``state``.
            self._record_transition(
                allocation, outcome, allocation.accounting_state,
                "reservation consumed and remainder released",
            )
            return allocation.frozen()

    def release(self, allocation_id: str, *, reason: str = "reservation released") -> BudgetAllocation:
        """Cancel a reservation and release its complete estimate."""
        zeros = {name: 0.0 for name in self._limits}
        return self.settle(
            allocation_id, zeros, outcome=BudgetState.CANCELLED, reason=reason,
        )

    def cancel_unsubmitted(
        self,
        allocation_id: str,
        *,
        reason: str = "unsubmitted allocation cancelled",
    ) -> BudgetAllocation:
        """Cancel one proposed/reserved allocation without touching siblings."""
        with self._lock:
            allocation = self._require(allocation_id)
            if allocation.outcome is not None:
                return allocation.frozen()
            if allocation.state == BudgetState.RESERVED:
                return self.release(allocation_id, reason=reason)
            if allocation.state != BudgetState.PROPOSED:
                raise BudgetTransitionError(
                    "only proposed or reserved unsubmitted allocations can be cancelled"
                )
            allocation.actual = {name: 0.0 for name in self._limits}
            allocation.released = dict(allocation.estimate)
            allocation.outcome = BudgetState.CANCELLED
            allocation.accounting_state = BudgetState.RELEASED
            self._transition(allocation, BudgetState.CANCELLED, reason)
            return allocation.frozen()

    def reconcile(
        self,
        allocation_id: str,
        scheduler_state: str | BudgetState,
        *,
        actual: Mapping[str, float] | ResourceProfile | None = None,
        reason: str = "scheduler reconciliation",
    ) -> BudgetAllocation:
        """Idempotently reconcile recovery state after timeout or controller restart."""
        state = BudgetState(scheduler_state)
        if state == BudgetState.PENDING:
            return self.mark_pending(allocation_id)
        if state == BudgetState.RUNNING:
            return self.mark_running(allocation_id)
        if state in _TERMINAL_STATES:
            if actual is None:
                raise BudgetTransitionError("terminal reconciliation requires measured usage")
            return self.settle(allocation_id, actual, outcome=state, reason=reason)
        raise BudgetTransitionError(f"cannot reconcile external state {state.value!r}")

    def release_exploration_reserve(self) -> None:
        """Allow non-exploration phases to use a deliberately retained reserve."""
        with self._lock:
            self._exploration_reserve_released = True

    def get(self, allocation_id: str) -> BudgetAllocation:
        """Return one immutable allocation snapshot."""
        with self._lock:
            return self._require(allocation_id).frozen()

    def allocations(self) -> tuple[BudgetAllocation, ...]:
        """Return all allocations in deterministic identifier order."""
        with self._lock:
            return tuple(self._allocations[key].frozen() for key in sorted(self._allocations))

    def transitions(self) -> tuple[BudgetTransition, ...]:
        """Return the complete ordered transition history."""
        with self._lock:
            return tuple(self._transitions)

    def stop_unsubmitted_family(
        self,
        category_path: str,
        *,
        reason: str = "dominated recipe family stopped",
    ) -> tuple[str, ...]:
        """Release a dominated family's work that has not reached a scheduler."""
        path = self._normalize_path(category_path)
        stopped = []
        with self._lock:
            for key in sorted(self._allocations):
                allocation = self._allocations[key]
                if not self._is_at_or_below(allocation.category_path, path):
                    continue
                if allocation.state == BudgetState.PROPOSED:
                    allocation.outcome = BudgetState.CANCELLED
                    allocation.accounting_state = BudgetState.RELEASED
                    allocation.actual = {name: 0.0 for name in self._limits}
                    allocation.released = dict(allocation.estimate)
                    self._transition(allocation, BudgetState.CANCELLED, reason)
                    stopped.append(key)
                elif allocation.state == BudgetState.RESERVED:
                    self.release(key, reason=reason)
                    stopped.append(key)
        return tuple(stopped)

    def usage(self, *, category_path: str | None = None) -> Mapping[str, Mapping[str, float]]:
        """Summarize proposed, reserved, consumed, released, and remaining budget."""
        path = self._normalize_path(category_path) if category_path else None
        with self._lock:
            relevant = [
                allocation for allocation in self._allocations.values()
                if path is None or self._is_at_or_below(allocation.category_path, path)
            ]
            proposed = self._sum(
                item.estimate for item in relevant if item.accounting_state == BudgetState.PROPOSED
            )
            reserved = self._sum(
                item.estimate for item in relevant if item.accounting_state == BudgetState.RESERVED
            )
            consumed = self._sum(
                item.actual for item in relevant if item.accounting_state == BudgetState.CONSUMED
            )
            released = self._sum(item.released for item in relevant if item.released)
            committed = {
                name: reserved[name] + consumed[name] for name in self._limits
            }
            remaining = {
                name: self._limits[name] - committed[name] for name in self._limits
            }
        return MappingProxyType({
            "proposed": MappingProxyType(proposed),
            "reserved": MappingProxyType(reserved),
            "consumed": MappingProxyType(consumed),
            "released": MappingProxyType(released),
            "committed": MappingProxyType(committed),
            "remaining": MappingProxyType(remaining),
        })

    def worst_case_envelope(self) -> Mapping[str, Any]:
        """Return the dry-run maximum if every current proposal were reserved."""
        with self._lock:
            usage = self.usage()
            worst_case = {
                name: usage["committed"][name] + usage["proposed"][name]
                for name in self._limits
            }
            unsubmitted_jobs = sum(
                item.job_count for item in self._allocations.values()
                if item.state in {BudgetState.PROPOSED, BudgetState.RESERVED}
            )
            unsubmitted_concurrency = sum(
                self._concurrency_slots(item)
                for item in self._allocations.values()
                if item.state in {BudgetState.PROPOSED, BudgetState.RESERVED}
            )
            active_jobs = self._active_jobs()
            worst_case_submitted_jobs = self._submitted_jobs + unsubmitted_jobs
            worst_case_active_jobs = active_jobs + unsubmitted_concurrency
            category_would_exceed = {
                path: {
                    name: (
                        self._committed(path)[name]
                        + sum(
                            item.estimate[name]
                            for item in self._allocations.values()
                            if item.accounting_state == BudgetState.PROPOSED
                            and self._is_at_or_below(item.category_path, path)
                        )
                        > cap + 1e-12
                    )
                    for name, cap in pool.items()
                }
                for path, pool in self._category_limits.items()
            }
        return MappingProxyType({
            "limits": MappingProxyType(dict(self._limits)),
            "units": MappingProxyType(dict(self._units)),
            "worst_case": MappingProxyType(worst_case),
            "would_exceed": MappingProxyType({
                name: worst_case[name] > self._limits[name] for name in self._limits
            }),
            "submitted_jobs": self._submitted_jobs,
            "unsubmitted_jobs": unsubmitted_jobs,
            # Compatibility key: this now includes both proposed and reserved
            # work because either can still consume a future submission slot.
            "proposed_jobs": unsubmitted_jobs,
            "active_jobs": active_jobs,
            "worst_case_submitted_jobs": worst_case_submitted_jobs,
            "worst_case_active_jobs": worst_case_active_jobs,
            "max_jobs": self.envelope.max_jobs,
            "max_concurrency": self.envelope.max_concurrency,
            "jobs_would_exceed": worst_case_submitted_jobs > self.envelope.max_jobs,
            "concurrency_would_exceed": (
                worst_case_active_jobs > self.envelope.max_concurrency
            ),
            "category_would_exceed": MappingProxyType({
                path: MappingProxyType(values)
                for path, values in category_would_exceed.items()
            }),
            "category_limits": MappingProxyType({
                path: MappingProxyType(dict(values))
                for path, values in self._category_limits.items()
            }),
            "exploration_reserve_fraction": self.envelope.exploration_reserve_fraction,
            "exploration_reserve_released": self._exploration_reserve_released,
        })

    def snapshot(self) -> Mapping[str, Any]:
        """Return canonical-JSON-compatible state suitable for ``DiscoveryStore``."""
        with self._lock:
            payload = {
                "version": 1,
                "envelope_fingerprint": self.envelope.canonical_fingerprint,
                "submitted_jobs": self._submitted_jobs,
                "exploration_reserve_released": self._exploration_reserve_released,
                "category_limits": self._category_limits,
                "allocations": [
                    {
                        "allocation_id": item.allocation_id,
                        "category_path": item.category_path,
                        "estimate": item.estimate,
                        "actual": item.actual,
                        "released": item.released,
                        "state": item.state.value,
                        "accounting_state": item.accounting_state.value,
                        "job_count": item.job_count,
                        "exploration": item.exploration,
                        "parent_id": item.parent_id,
                        "outcome": item.outcome.value if item.outcome else None,
                        "metadata": item.metadata,
                    }
                    for item in sorted(self._allocations.values(), key=lambda value: value.allocation_id)
                ],
                "transitions": [
                    {
                        "sequence": item.sequence,
                        "allocation_id": item.allocation_id,
                        "from_state": item.from_state.value if item.from_state else None,
                        "to_state": item.to_state.value,
                        "reason": item.reason,
                    }
                    for item in self._transitions
                ],
            }
            # Detach nested mutable accounting mappings while holding the lock.
            # A parallel reservation must not change a returned snapshot between
            # hashing it and publishing it to the durable ledger.
            payload = json.loads(canonical_json(payload))
            payload["content_hash"] = canonical_hash(payload)
            return MappingProxyType(payload)

    @classmethod
    def from_snapshot(
        cls,
        envelope: BudgetEnvelope,
        snapshot: Mapping[str, Any],
    ) -> "BudgetManager":
        """Restore and fully validate one canonical budget snapshot."""
        if not isinstance(snapshot, Mapping):
            raise BudgetError("budget snapshot must be an object")
        payload = dict(snapshot)
        _require_exact_keys(payload, {
            "version", "envelope_fingerprint", "submitted_jobs",
            "exploration_reserve_released", "category_limits", "allocations",
            "transitions", "content_hash",
        }, "budget snapshot")
        content_hash = payload.pop("content_hash", None)
        if not content_hash or canonical_hash(payload) != content_hash:
            raise BudgetError("budget snapshot content hash is missing or invalid")
        if payload.get("version") != 1:
            raise BudgetError("unsupported budget snapshot version")
        if payload.get("envelope_fingerprint") != envelope.canonical_fingerprint:
            raise BudgetError("budget snapshot belongs to a different global envelope")
        submitted_jobs = payload["submitted_jobs"]
        if (
            isinstance(submitted_jobs, bool)
            or not isinstance(submitted_jobs, int)
            or submitted_jobs < 0
        ):
            raise BudgetError("budget snapshot submitted_jobs must be a non-negative integer")
        if not isinstance(payload["exploration_reserve_released"], bool):
            raise BudgetError("budget snapshot exploration reserve flag must be boolean")
        if not isinstance(payload["category_limits"], Mapping):
            raise BudgetError("budget snapshot category_limits must be an object")
        if (
            isinstance(payload["allocations"], (str, bytes))
            or not isinstance(payload["allocations"], Sequence)
        ):
            raise BudgetError("budget snapshot allocations must be an array")
        if (
            isinstance(payload["transitions"], (str, bytes))
            or not isinstance(payload["transitions"], Sequence)
        ):
            raise BudgetError("budget snapshot transitions must be an array")
        manager = cls(envelope, category_limits=payload.get("category_limits", {}))
        approved_category_limits = {
            path: dict(values)
            for path, values in envelope.category_limits.items()
        }
        if manager._category_limits != approved_category_limits:
            raise BudgetError(
                "budget snapshot category limits disagree with the approved "
                "BudgetEnvelope"
            )
        with manager._lock:
            manager._submitted_jobs = submitted_jobs
            manager._exploration_reserve_released = payload[
                "exploration_reserve_released"
            ]
            for raw in payload["allocations"]:
                if not isinstance(raw, Mapping):
                    raise BudgetError("budget snapshot allocation must be an object")
                _require_exact_keys(raw, {
                    "allocation_id", "category_path", "estimate", "actual", "released",
                    "state", "accounting_state", "job_count", "exploration", "parent_id",
                    "outcome", "metadata",
                }, "budget snapshot allocation")
                allocation_id = raw["allocation_id"]
                if not isinstance(allocation_id, str) or not allocation_id.strip():
                    raise BudgetError("snapshot allocation_id must be a non-empty string")
                if allocation_id in manager._allocations:
                    raise BudgetError(f"duplicate snapshot allocation {allocation_id!r}")
                job_count = raw["job_count"]
                if (
                    isinstance(job_count, bool)
                    or not isinstance(job_count, int)
                    or job_count < 0
                ):
                    raise BudgetError("snapshot job_count must be a non-negative integer")
                if not isinstance(raw["exploration"], bool):
                    raise BudgetError("snapshot exploration flag must be boolean")
                parent_id = raw.get("parent_id")
                if parent_id is not None and (
                    not isinstance(parent_id, str) or not parent_id.strip()
                ):
                    raise BudgetError("snapshot parent_id must be null or a non-empty string")
                if not isinstance(raw["metadata"], Mapping):
                    raise BudgetError("snapshot allocation metadata must be an object")
                allocation = _Allocation(
                    allocation_id=allocation_id,
                    category_path=manager._normalize_path(raw["category_path"]),
                    estimate=manager._normalize_complete(raw["estimate"], "snapshot estimate"),
                    actual=(
                        manager._normalize_complete(raw["actual"], "snapshot actual")
                        if raw["actual"] else {}
                    ),
                    released=(
                        manager._normalize_complete(raw["released"], "snapshot released")
                        if raw["released"] else {}
                    ),
                    state=BudgetState(raw["state"]),
                    accounting_state=BudgetState(raw["accounting_state"]),
                    job_count=job_count,
                    exploration=raw["exploration"],
                    parent_id=parent_id,
                    outcome=BudgetState(raw["outcome"]) if raw.get("outcome") else None,
                    metadata=dict(raw.get("metadata", {})),
                )
                manager._allocations[allocation.allocation_id] = allocation
            transitions = []
            for raw in payload["transitions"]:
                if not isinstance(raw, Mapping):
                    raise BudgetError("budget snapshot transition must be an object")
                _require_exact_keys(raw, {
                    "sequence", "allocation_id", "from_state", "to_state", "reason",
                }, "budget snapshot transition")
                sequence = raw["sequence"]
                if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence <= 0:
                    raise BudgetError("snapshot transition sequence must be a positive integer")
                if not isinstance(raw["allocation_id"], str):
                    raise BudgetError("snapshot transition allocation_id must be a string")
                if not isinstance(raw["reason"], str) or not raw["reason"].strip():
                    raise BudgetError("snapshot transition reason must be a non-empty string")
                transitions.append(BudgetTransition(
                    sequence=sequence, allocation_id=raw["allocation_id"],
                    from_state=BudgetState(raw["from_state"]) if raw.get("from_state") else None,
                    to_state=BudgetState(raw["to_state"]), reason=raw["reason"],
                ))
            manager._transitions = transitions
            manager._validate_restored_state()
        return manager

    def _check_reservation(
        self,
        allocation: _Allocation,
        amounts: Mapping[str, float],
        *,
        exclude_self: bool = True,
    ) -> None:
        del exclude_self  # incremental callers already pass only the increment
        committed = self._committed()
        for name, amount in amounts.items():
            if committed[name] + amount > self._limits[name] + 1e-12:
                raise BudgetExceededError(
                    f"reservation for {name} would exceed "
                    f"{self._limits[name]:g} {self._units[name]}"
                )
            global_cap = self._limits[name]
            comparison_value = committed[name] + amount
            if not allocation.exploration and not self._exploration_reserve_released:
                global_cap *= 1.0 - self.envelope.exploration_reserve_fraction
                non_exploration_committed = {dimension: 0.0 for dimension in self._limits}
                for item in self._allocations.values():
                    if item.exploration:
                        continue
                    source = (
                        item.estimate if item.accounting_state == BudgetState.RESERVED
                        else item.actual if item.accounting_state == BudgetState.CONSUMED
                        else None
                    )
                    if source:
                        for dimension in non_exploration_committed:
                            non_exploration_committed[dimension] += source[dimension]
                comparison_value = non_exploration_committed[name] + amount
            if comparison_value > global_cap + 1e-12:
                reserve_note = (
                    " while retaining the exploration reserve"
                    if global_cap != self._limits[name] else ""
                )
                raise BudgetExceededError(
                    f"reservation for {name} would exceed {global_cap:g} {self._units[name]}"
                    + reserve_note
                )
        for path, pool in self._category_limits.items():
            if not self._is_at_or_below(allocation.category_path, path):
                continue
            pool_committed = self._committed(path)
            for name, cap in pool.items():
                if pool_committed[name] + amounts[name] > cap + 1e-12:
                    raise BudgetExceededError(
                        f"reservation would exceed category {path!r} limit for {name}"
                    )

    def _check_job_reservation(self, allocation: _Allocation) -> None:
        committed_jobs = self._submitted_jobs + sum(
            item.job_count for item in self._allocations.values()
            if item.state == BudgetState.RESERVED
        )
        if committed_jobs + allocation.job_count > self.envelope.max_jobs:
            raise BudgetExceededError(
                f"reservation would exceed max_jobs={self.envelope.max_jobs}"
            )

    def _check_parent_reservation(self, allocation: _Allocation) -> None:
        if allocation.parent_id is None:
            return
        parent = self._allocations[allocation.parent_id]
        if parent.accounting_state != BudgetState.RESERVED or parent.outcome is not None:
            raise BudgetTransitionError(
                f"child allocation {allocation.allocation_id!r} requires a live parent reservation"
            )

    def _committed(self, category_path: str | None = None) -> dict[str, float]:
        relevant = (
            item for item in self._allocations.values()
            if category_path is None or self._is_at_or_below(item.category_path, category_path)
        )
        total = {name: 0.0 for name in self._limits}
        for allocation in relevant:
            amounts: Mapping[str, float] | None = None
            if allocation.accounting_state == BudgetState.RESERVED:
                amounts = allocation.estimate
            elif allocation.accounting_state == BudgetState.CONSUMED:
                amounts = allocation.actual
            if amounts:
                for name in total:
                    total[name] += amounts[name]
        return total

    def _active_jobs(self) -> int:
        return sum(
            self._concurrency_slots(item)
            for item in self._allocations.values()
            if item.state in _ACTIVE_STATES
        )

    @staticmethod
    def _concurrency_slots(allocation: _Allocation) -> int:
        """Return peak slots for a serial logical command sequence."""
        return int(allocation.job_count > 0)

    def _sum(self, values: Sequence[Mapping[str, float]] | Any) -> dict[str, float]:
        result = {name: 0.0 for name in self._limits}
        for amounts in values:
            for name in result:
                result[name] += amounts[name]
        return result

    def _normalize_complete(
        self,
        value: Mapping[str, float] | ResourceProfile,
        context: str,
    ) -> dict[str, float]:
        if isinstance(value, ResourceProfile):
            raw = value.to_dict()
            unsupported = set(self._limits) - set(raw)
            if unsupported:
                raise BudgetDimensionError(
                    f"{context} needs explicit values for {sorted(unsupported)}"
                )
            raw = {name: raw[name] for name in self._limits}
        else:
            raw = dict(value)
        missing = set(self._limits) - set(raw)
        unknown = set(raw) - set(self._limits)
        if missing or unknown:
            details = []
            if missing:
                details.append(f"missing {sorted(missing)}")
            if unknown:
                details.append(f"unapproved {sorted(unknown)}")
            raise BudgetDimensionError(f"{context} has " + " and ".join(details))
        return self._normalize_partial(raw, context)

    def _normalize_partial(self, value: Mapping[str, float], context: str) -> dict[str, float]:
        result = {}
        for name, amount in value.items():
            if name not in self._limits:
                raise BudgetDimensionError(f"{context} uses unapproved dimension {name!r}")
            if isinstance(amount, bool) or not isinstance(amount, (int, float)):
                raise BudgetDimensionError(f"{context} dimension {name!r} must be numeric")
            number = float(amount)
            if not math.isfinite(number) or number < 0:
                raise BudgetDimensionError(
                    f"{context} dimension {name!r} must be finite and non-negative"
                )
            result[name] = number
        return result

    @staticmethod
    def _normalize_path(value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("category path must be a string")
        pieces = value.strip("/").split("/")
        if not pieces or any(not piece or piece in {".", ".."} for piece in pieces):
            raise ValueError("category path must contain normalized non-empty components")
        return "/".join(pieces)

    @staticmethod
    def _is_at_or_below(candidate: str, ancestor: str) -> bool:
        return candidate == ancestor or candidate.startswith(ancestor + "/")

    @staticmethod
    def _is_descendant(candidate: str, ancestor: str) -> bool:
        return candidate.startswith(ancestor + "/")

    def _require(self, allocation_id: str) -> _Allocation:
        try:
            return self._allocations[allocation_id]
        except KeyError:
            raise KeyError(f"unknown budget allocation {allocation_id!r}") from None

    def _transition(self, allocation: _Allocation, target: BudgetState, reason: str) -> None:
        previous = allocation.state
        allocation.state = target
        self._record_transition(allocation, previous, target, reason)

    def _record_transition(
        self,
        allocation: _Allocation,
        previous: BudgetState | None,
        target: BudgetState,
        reason: str,
    ) -> None:
        self._transitions.append(BudgetTransition(
            sequence=len(self._transitions) + 1,
            allocation_id=allocation.allocation_id,
            from_state=previous,
            to_state=target,
            reason=reason,
        ))

    def _validate_restored_state(self) -> None:
        terminal_states = {
            BudgetState.COMPLETED, BudgetState.FAILED, BudgetState.CANCELLED,
        }
        live_states = {
            BudgetState.RESERVED, BudgetState.SUBMITTED,
            BudgetState.PENDING, BudgetState.RUNNING,
        }
        for allocation in self._allocations.values():
            canonical_hash(allocation.metadata)
            if allocation.parent_id is not None:
                parent = self._allocations.get(allocation.parent_id)
                if parent is None:
                    raise BudgetError(
                        f"restored allocation {allocation.allocation_id!r} has an unknown parent"
                    )
                if not self._is_descendant(
                    allocation.category_path, parent.category_path
                ):
                    raise BudgetError(
                        f"restored allocation {allocation.allocation_id!r} is outside its parent category"
                    )
                if allocation.outcome is None and parent.outcome is not None:
                    raise BudgetError(
                        f"nonterminal child {allocation.allocation_id!r} has a terminal parent"
                    )
                if allocation.state in live_states and parent.accounting_state != BudgetState.RESERVED:
                    raise BudgetError(
                        f"live child {allocation.allocation_id!r} has no live parent reservation"
                    )

            if allocation.state == BudgetState.PROPOSED:
                valid = (
                    allocation.accounting_state == BudgetState.PROPOSED
                    and allocation.outcome is None
                    and not allocation.actual
                    and not allocation.released
                )
            elif allocation.state in live_states:
                valid = (
                    allocation.accounting_state == BudgetState.RESERVED
                    and allocation.outcome is None
                    and not allocation.actual
                    and not allocation.released
                )
            elif allocation.state in terminal_states:
                valid = (
                    allocation.accounting_state in {
                        BudgetState.CONSUMED, BudgetState.RELEASED,
                    }
                    and allocation.outcome == allocation.state
                    and set(allocation.actual) == set(self._limits)
                    and set(allocation.released) == set(self._limits)
                )
                if valid:
                    valid = all(
                        abs(
                            allocation.actual[name]
                            + allocation.released[name]
                            - allocation.estimate[name]
                        ) <= 1e-12
                        for name in self._limits
                    )
                if valid and allocation.accounting_state == BudgetState.RELEASED:
                    valid = not any(allocation.actual.values())
                if valid and allocation.accounting_state == BudgetState.CONSUMED:
                    valid = any(value > 0 for value in allocation.actual.values())
            else:
                valid = False
            if not valid:
                raise BudgetError(
                    f"restored allocation {allocation.allocation_id!r} has inconsistent lifecycle accounting"
                )

        committed = self._committed()
        for name, value in committed.items():
            if value > self._limits[name] + 1e-12:
                raise BudgetExceededError("restored state exceeds the global envelope")
        if not self._exploration_reserve_released:
            for name in self._limits:
                non_exploration = 0.0
                for allocation in self._allocations.values():
                    if allocation.exploration:
                        continue
                    if allocation.accounting_state == BudgetState.RESERVED:
                        non_exploration += allocation.estimate[name]
                    elif allocation.accounting_state == BudgetState.CONSUMED:
                        non_exploration += allocation.actual[name]
                cap = self._limits[name] * (1.0 - self.envelope.exploration_reserve_fraction)
                if non_exploration > cap + 1e-12:
                    raise BudgetExceededError(
                        "restored state spends the retained exploration reserve"
                    )
        for path, pool in self._category_limits.items():
            category_committed = self._committed(path)
            if any(category_committed[name] > cap + 1e-12 for name, cap in pool.items()):
                raise BudgetExceededError(
                    f"restored state exceeds category {path!r} envelope"
                )
        if self._submitted_jobs > self.envelope.max_jobs:
            raise BudgetExceededError("restored state exceeds the global job cap")
        reserved_jobs = sum(
            item.job_count for item in self._allocations.values()
            if item.state == BudgetState.RESERVED
        )
        if self._submitted_jobs + reserved_jobs > self.envelope.max_jobs:
            raise BudgetExceededError("restored reservations exceed the global job cap")
        if self._active_jobs() > self.envelope.max_concurrency:
            raise BudgetExceededError("restored state exceeds the concurrency cap")

        if [item.sequence for item in self._transitions] != list(
            range(1, len(self._transitions) + 1)
        ):
            raise BudgetError("budget snapshot transition sequence is not contiguous")
        first_by_allocation: dict[str, BudgetTransition] = {}
        submission_counts: dict[str, int] = {
            allocation_id: 0 for allocation_id in self._allocations
        }
        for transition in self._transitions:
            if transition.allocation_id not in self._allocations:
                raise BudgetError("budget snapshot transition references an unknown allocation")
            first_by_allocation.setdefault(transition.allocation_id, transition)
            if transition.to_state == BudgetState.SUBMITTED:
                submission_counts[transition.allocation_id] += 1
        if set(first_by_allocation) != set(self._allocations):
            raise BudgetError("budget snapshot omits an allocation lifecycle")
        if any(
            transition.from_state is not None
            or transition.to_state != BudgetState.PROPOSED
            for transition in first_by_allocation.values()
        ):
            raise BudgetError("budget snapshot allocation lifecycle does not begin at proposed")
        if any(count > 1 for count in submission_counts.values()):
            raise BudgetError("budget snapshot allocation was submitted more than once")
        recorded_submitted_jobs = sum(
            self._allocations[allocation_id].job_count
            for allocation_id, count in submission_counts.items() if count == 1
        )
        if recorded_submitted_jobs != self._submitted_jobs:
            raise BudgetError("budget snapshot submitted job count disagrees with its ledger")

        transitions_by_allocation: dict[str, list[BudgetTransition]] = {
            allocation_id: [] for allocation_id in self._allocations
        }
        for transition in self._transitions:
            transitions_by_allocation[transition.allocation_id].append(transition)
        for allocation_id, transitions in transitions_by_allocation.items():
            self._validate_restored_transition_history(
                self._allocations[allocation_id], transitions
            )

    @staticmethod
    def _validate_restored_transition_history(
        allocation: _Allocation,
        transitions: Sequence[BudgetTransition],
    ) -> None:
        """Replay one lifecycle instead of trusting its final snapshot fields.

        The transition log has two related state machines.  Scheduler/lifecycle
        transitions end at ``completed``, ``failed``, or ``cancelled``.  A
        settlement then records a final accounting transition from that outcome
        to ``consumed`` or ``released`` without replacing the scheduler state.
        Proposed work cancelled before reservation is the one deliberate short
        form: it moves directly to ``cancelled`` with released accounting.
        """
        if not transitions:
            raise BudgetError(
                f"budget snapshot allocation {allocation.allocation_id!r} has no lifecycle"
            )
        first = transitions[0]
        if first.from_state is not None or first.to_state != BudgetState.PROPOSED:
            raise BudgetError(
                "budget snapshot allocation lifecycle does not begin at proposed"
            )

        lifecycle = BudgetState.PROPOSED
        accounting = BudgetState.PROPOSED
        outcome: BudgetState | None = None
        accounting_transition_seen = False
        live_states = {
            BudgetState.RESERVED,
            BudgetState.SUBMITTED,
            BudgetState.PENDING,
            BudgetState.RUNNING,
        }
        terminal_states = {
            BudgetState.COMPLETED,
            BudgetState.FAILED,
            BudgetState.CANCELLED,
        }

        for transition in transitions[1:]:
            if accounting_transition_seen:
                raise BudgetError(
                    f"budget snapshot allocation {allocation.allocation_id!r} "
                    "continues after terminal accounting"
                )
            if transition.from_state != lifecycle:
                raise BudgetError(
                    f"budget snapshot allocation {allocation.allocation_id!r} "
                    "has a discontinuous transition history"
                )
            target = transition.to_state
            if target == lifecycle and lifecycle in live_states:
                # ``increase_reservation`` records an auditable self-transition.
                continue
            if lifecycle == BudgetState.PROPOSED and target == BudgetState.RESERVED:
                lifecycle = target
                accounting = BudgetState.RESERVED
                continue
            if lifecycle == BudgetState.RESERVED and target == BudgetState.SUBMITTED:
                lifecycle = target
                continue
            if lifecycle == BudgetState.SUBMITTED and target in {
                BudgetState.PENDING,
                BudgetState.RUNNING,
            }:
                lifecycle = target
                continue
            if lifecycle == BudgetState.PENDING and target == BudgetState.RUNNING:
                lifecycle = target
                continue
            if lifecycle == BudgetState.PROPOSED and target == BudgetState.CANCELLED:
                lifecycle = target
                accounting = BudgetState.RELEASED
                outcome = target
                continue
            if lifecycle in live_states and target in terminal_states:
                lifecycle = target
                outcome = target
                continue
            if (
                outcome is not None
                and lifecycle == outcome
                and target in {BudgetState.CONSUMED, BudgetState.RELEASED}
            ):
                accounting = target
                accounting_transition_seen = True
                continue
            raise BudgetError(
                f"budget snapshot allocation {allocation.allocation_id!r} "
                f"has an invalid {lifecycle.value} to {target.value} transition"
            )

        if (
            lifecycle != allocation.state
            or accounting != allocation.accounting_state
            or outcome != allocation.outcome
        ):
            raise BudgetError(
                f"budget snapshot allocation {allocation.allocation_id!r} "
                "final fields disagree with its transition history"
            )


def _require_exact_keys(value: Mapping[str, Any], expected: set[str], context: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        details = []
        if missing:
            details.append(f"missing {missing}")
        if unknown:
            details.append(f"unknown {unknown}")
        raise BudgetError(f"{context} has " + " and ".join(details))


# Short alias for call sites that describe the enclosing hierarchy explicitly.
HierarchicalBudgetManager = BudgetManager


__all__ = [
    "BudgetAllocation", "BudgetConcurrencyError", "BudgetDimensionError", "BudgetError", "BudgetExceededError",
    "BudgetManager", "BudgetState", "BudgetTransition", "BudgetTransitionError",
    "HierarchicalBudgetManager",
]
