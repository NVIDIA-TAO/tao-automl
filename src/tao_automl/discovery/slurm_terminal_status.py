# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reconcile an unconsumed SDK terminal cache against a validated complete census.

The SDK and its JobStore sources are authenticated by SlurmCommandRunner before
this compatibility boundary is used. No scheduler write, job retry, accounting
release or change to an already published terminal result is authorized here.
"""

from __future__ import annotations

from .schema import canonical_hash


def _unchanged_fields(value):
    return {key: item for key, item in value.items() if key not in {"status", "updated_at"}}


def reconcile_terminal_cache(runner, connection, sdk, row, observed, census, deadline):
    """Correct only a stale terminal label, retaining an authenticated audit trail.

    The caller must first independently validate the entire census, including the
    original request/backend, full allocation inventory, clocks and resource bounds.
    A scheduler status string or root-only sacct row is never sufficient evidence.
    """
    actual = census["terminal_cause"]
    if actual == observed:
        return observed
    from tao_sdk.job_store import JobStore
    from tao_sdk.platforms.slurm.sdk import SlurmSDK

    terminal = {"Complete", "Error", "Canceled", "Timeout", "Preempted"}
    if (
        observed not in terminal
        or actual not in terminal
    ):
        raise ValueError("terminal-cache correction requires the authenticated scoped census SDK")
    if (
        type(sdk) is not SlurmSDK
        or sdk._scoped_state is not True
        or type(sdk._store) is not JobStore
    ):
        raise ValueError("terminal-cache correction requires the authenticated scoped census SDK")
    if (
        census.get("complete_step_inventory") is not True
        or census.get("history_query", {}).get("duplicates") is not True
    ):
        raise ValueError("terminal-cache correction requires the authenticated scoped census SDK")
    current = runner._row(connection, row["request_id"])
    if (current["state"] != "AccountingUncertain"
            or any(current[key] is not None for key in (
                "resource_receipt_json", "resource_receipt_digest", "attestation_digest",
                "terminal_at_epoch", "returncode"))):
        raise ValueError("published terminal evidence cannot be relabelled")
    store = sdk._store
    with store.operation_deadline(deadline), store.authenticated_submission_lock(row["request_id"], deadline):
        before = store.get_job(row["sdk_job_id"])
        authenticated, identity, backend = sdk._allocation_accounting_identity(before, row["sdk_job_id"])
        if (
            before["status"] not in {observed, actual}
            or authenticated["request_key"] != row["request_id"]
            or authenticated["contract_hash"] != row["contract_digest"]
            or authenticated["capability_sha256"] != row["capability_digest"]
        ):
            raise ValueError("terminal cache has changed identity or already collected output")
        if (
            authenticated["deadline_epoch_seconds"] != row["deadline_epoch"]
            or identity["slurm_job_id"] != census["slurm_job_id"]
            or backend != census["backend_identity"]
        ):
            raise ValueError("terminal cache has changed identity or already collected output")
        if (
            store.get_execution_transfer(row["request_id"], "collect_receipt") is not None
        ):
            raise ValueError("terminal cache has changed identity or already collected output")
        intent = {
            "version": 1, "request_identity": row["request_id"], "sdk_job_id": row["sdk_job_id"],
            "observed_status": observed, "census_status": actual,
            "allocation_receipt": census,
            "scheduler_writes": 0, "budget_changes": 0,
        }
        audit_id = row["request_id"] + ":" + canonical_hash(intent)
        runner._transfer_state(connection, audit_id, intent, kind="terminal-status-correction")
        if before["status"] != actual and not store.compare_and_set_job_status(
                row["sdk_job_id"], (observed,), actual):
            raise ValueError("terminal cache changed concurrently; observation must be retried")
        after = store.get_job(row["sdk_job_id"])
        if after["status"] != actual or _unchanged_fields(before) != _unchanged_fields(after):
            raise ValueError("terminal cache correction changed more than its status label")
        runner._transfer_state(connection, audit_id, {
            "intent_hash": canonical_hash(intent), "status": actual,
        }, kind="terminal-status-correction-applied")
    return actual
