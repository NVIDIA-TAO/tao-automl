# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Narrow, explicit recovery signals between execution and controller hosting."""

from collections.abc import Mapping
import errno
import json
import sqlite3

from tao_automl.discovery.hpo_bridge import RetryableTrialError


DEFERRED_SUBMISSION_EXIT_CODE = 75
DEFERRED_EVALUATION_EXIT_CODE = 76


class DeferredControlStoreError(RetryableTrialError):
    """Storage is unavailable; stop dispatch and reacquire durable state on resume.

    This is not permission to bypass a lease, reset a database, discard results,
    or replace a worker. The supervisor's original deadline and retry limits
    still apply. Corruption, ownership and contract failures are not retryable.
    """


def defer_control_store_failure(error):
    """Classify OS/SQLite storage codes, never arbitrary error-message text."""
    code = getattr(error, "sqlite_errorcode", None)
    database_unavailable = (
        isinstance(error, sqlite3.OperationalError) and type(code) is int
        and (code & 255) in {sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_FULL, sqlite3.SQLITE_IOERR}
        and code not in {getattr(sqlite3, "SQLITE_IOERR_DATA", 8202),
                         getattr(sqlite3, "SQLITE_IOERR_CORRUPTFS", 8458)}
    )
    quota_unavailable = isinstance(error, OSError) and error.errno in {errno.EDQUOT, errno.ENOSPC}
    if database_unavailable or quota_unavailable:
        raise DeferredControlStoreError(
            "durable control-store storage is unavailable; dispatch is stopped. "
            "Resume must reopen the existing store, reconcile workers and reacquire leases."
        ) from error


class DeferredEvaluationError(RetryableTrialError):
    """Completed training is retained; resume must reserve a distinct evaluation attempt."""


class DeferredSubmissionError(RetryableTrialError):
    """The authenticated SDK proved that sbatch was never attempted.

    The public CLI may be resumed with --recover-submissions. This does not
    authorize replacement of a running, uncertain, or completed allocation.
    """


class DeferredSubmissionReconciliationError(RetryableTrialError):
    """Reconcile an uncertain submission using its original request identity.

    Unlike DeferredSubmissionError, this does not prove non-submission. Hosting
    may retry the existing authenticated SDK request only, under its original
    deadline, reservation, submission lock and bounded recovery allowance. An
    uncertain launch never authorizes a replacement allocation or a new key.
    """


class DeferredObservationError(RetryableTrialError):
    """Re-observe an authenticated submitted job; never submit a replacement.

    Its original reservation and deadline remain authoritative. Public resume
    must verify the same backend and reconcile that exact job before execution.
    No terminal state, zero cost, or cancellation is inferred from missing status.
    """


class DeferredBackendIdentityError(RetryableTrialError):
    """Retry a read-only identity lookup without authenticating the backend.

    No scheduler operation may proceed until a later lookup succeeds and both
    configured and persisted identities match. Hosting retry limits still apply;
    a missing API or an observed identity mismatch is not this outcome.
    """


class DeferredTerminalObservationError(RetryableTrialError):
    """Retry terminal accounting/readback, without granting execution authority.

    The original request, reservation and terminal-observation fence remain.
    No new worker or metric is authorized until complete accounting and output
    authentication succeed. Definitively invalid evidence is not this outcome.
    """


class NeverAllocatedError(RetryableTrialError):
    """Authenticated terminal nonallocation permits a new budgeted attempt only."""

    def __init__(self, message, *, logical_attempt_id, result):
        """Retain the exact logical attempt and authenticated terminal result."""
        super().__init__(message)
        self.logical_attempt_id = logical_attempt_id
        self.result = result


class QueuedDeadlineError(NeverAllocatedError):
    """A complete scheduler census proves DEADLINE without any allocation.

    The old submitted job and its deadline stay terminal and immutable. Resume
    must obtain a fresh logical-attempt reservation within the existing global
    job, compute and hosting limits; this is not permission to extend a job.
    """


class NeverAllocatedInfrastructureError(NeverAllocatedError):
    """Complete v6 census proves NODE_FAIL/BOOT_FAIL before any allocation."""


class TerminalInterruptionError(RetryableTrialError):
    """A timeout/preemption has complete authenticated terminal accounting.

    Output collection and terminal validation precede this signal. The public
    resume path must reconcile the consumed allocation and authenticate any
    latest-progress checkpoint before another budgeted attempt. This does not
    include ambiguous jobs, user cancellation, or ordinary training failures.
    """

    def __init__(self, message, *, scheduler_state, logical_attempt_id, result):
        """Validate the recoverable terminal state and retain its evidence."""
        host_deadline = (scheduler_state == "Error"
                         and result.execution_evidence.get("interruption_kind") == "HostDeadline"
                         and result.execution_evidence.get("host_terminal_receipt_hash")
                         and result.returncode == 124)
        node_failure = (scheduler_state == "Error"
                        and result.execution_evidence.get("interruption_kind") in {
                            "EvaluationNodeFailure", "StartupNodeFailure", "TrainingNodeFailure"}
                        and result.execution_evidence.get("node_failure_recovery_sha256")
                        == result.execution_evidence.get("resource_receipt_hash")
                        and result.execution_evidence.get("resource_receipt_hash")
                        and result.returncode != 0)
        admin_cancel = (scheduler_state == "Canceled"
                        and result.execution_evidence.get("interruption_kind") == "AdministrativeCancellation"
                        and result.execution_evidence.get("administrative_cancellation_receipt_sha256")
                        == result.execution_evidence.get("resource_receipt_hash")
                        and result.execution_evidence.get("resource_receipt_hash")
                        and result.returncode == 130)
        if ((scheduler_state not in {"Timeout", "Preempted"} and not host_deadline and not node_failure
                and not admin_cancel) or not logical_attempt_id):
            raise ValueError("terminal interruption requires an exact scheduler attempt")
        super().__init__(message)
        self.scheduler_state = scheduler_state
        self.interruption_kind = ("HostDeadline" if host_deadline else
                                  result.execution_evidence["interruption_kind"] if node_failure or admin_cancel
                                  else scheduler_state)
        self.logical_attempt_id = logical_attempt_id
        self.result = result


class CheckpointContinuationError(RetryableTrialError):
    """An interrupted training command has a sealed, compatible progress snapshot.

    Only this higher-level signal authorizes automatic controller resume. A
    low-level terminal interruption alone does not establish safe continuation.
    """


def is_never_allocated_failure(receipt, *, sdk_job_id, cpu_count, gpu_count,
                               created_at_epoch, deadline_epoch):
    """Classify an explicit v5/v6 receipt, independently revalidating its census.

    Callers must first authenticate the ledger/reconciliation binding. A zero
    charge, exception string or scheduler status alone cannot authorize retry.
    """
    from tao_automl.discovery import slurm_terminal_census_v5, slurm_terminal_census_v6
    from tao_automl.discovery.schema import canonical_json

    if not isinstance(receipt, Mapping) or receipt.get("scheduler_state") != "Error":
        return False
    census = next((module for module in (slurm_terminal_census_v5, slurm_terminal_census_v6)
                   if receipt.get("receipt_kind") == module.RECEIPT_KIND), None)
    if census is None:
        return False
    raw = receipt.get("sdk_receipt")
    if not isinstance(raw, Mapping) or raw.get("allocation_outcome") != "never_allocated":
        return False
    # Reconciliation receipts recursively freeze mappings and lists. Restore
    # their canonical JSON representation before the strict wire-schema check;
    # a shallow dict() leaves nested proxies/tuples and rejects valid evidence.
    # This neither changes the authenticated contents nor relaxes the census.
    raw = json.loads(canonical_json(raw))
    if "memory_enforcement" in raw:
        # Memory policy is an authenticated wrapper around the exact v5 schema,
        # not a new census field. Recompute it before validating the projection.
        from tao_automl.discovery.remote_bootstrap import memory_observation
        declared = raw.pop("memory_enforcement")
        if (not isinstance(declared, Mapping)
                or type(declared.get("requested_bytes")) is not int
                or declared["requested_bytes"] <= 0
                or canonical_json(declared) != canonical_json(
                    memory_observation(raw, declared["requested_bytes"]))):
            raise ValueError("nonallocation memory evidence differs from its census")
    seconds = census.validate_receipt(
        raw, sdk_job_id=sdk_job_id, cpu_count=cpu_count, gpu_count=gpu_count,
        created_at_epoch=created_at_epoch, deadline_epoch=deadline_epoch, state="Error",
    )
    accounting = receipt.get("accounting")
    if (seconds != 0 or not isinstance(accounting, Mapping)
            or any(type(accounting.get(key)) not in (int, float) or accounting[key] != 0
                   for key in ("accounted_seconds", "accounted_cpu_seconds", "accounted_gpu_seconds"))):
        raise ValueError("nonallocation requires complete zero-allocation accounting")
    return True


def is_never_allocated_deadline(receipt, *, sdk_job_id, cpu_count, gpu_count,
                                created_at_epoch, deadline_epoch):
    """Retain the narrow historical DEADLINE classification for legacy recovery."""
    return (is_never_allocated_failure(
        receipt, sdk_job_id=sdk_job_id, cpu_count=cpu_count, gpu_count=gpu_count,
        created_at_epoch=created_at_epoch, deadline_epoch=deadline_epoch,
    ) and receipt["sdk_receipt"]["raw"]["records"][0]["State"] == "DEADLINE")
