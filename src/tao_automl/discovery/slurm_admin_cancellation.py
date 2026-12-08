# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Classify an authenticated administrator cancellation of an allocated job.

Cluster maintenance ends running allocations as root, which SLURM accounts as
``CANCELLED by 0``. That is distinct from the campaign account cancelling its
own work (``CANCELLED by <uid>``) and from controller-requested cancellation,
which the HMAC-protected ledger counts in ``cancel_attempts``. Like preemption,
it is a scheduler-owned end of an allocation the controller never asked to
stop, so interrupted work may continue from an authenticated latest-progress
checkpoint. Callers authenticate the receipt (row HMAC / receipt digest) and
still require a sealed compatible checkpoint before any continuation.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from .schema import canonical_hash, canonical_json

KIND = "AdministrativeCancellation"
ADMIN_STATE = "CANCELLED by 0"
RETURNCODE = 130


def from_receipt(receipt: Any, *, cancel_attempts: Any) -> bool:
    """True only for a complete allocated census whose root was cancelled by uid 0."""
    if type(cancel_attempts) is not int or cancel_attempts != 0 or not isinstance(receipt, Mapping):
        return False
    # Reconciliation receipts are frozen (mappings/tuples); classify plain JSON.
    receipt = json.loads(canonical_json(receipt))
    raw = receipt.get("sdk_receipt")
    if (
        receipt.get("scheduler_state") != "Canceled"
        or not isinstance(raw, Mapping)
    ):
        return False
    if (
        raw.get("allocation_outcome") != "allocated"
        or raw.get("terminal_cause") != "Canceled"
        or raw.get("complete_step_inventory") is not True
        or raw.get("execution_observed") is not True
    ):
        return False
    table = raw.get("raw")
    records = table.get("records") if isinstance(table, Mapping) else None
    if not isinstance(records, list):
        return False
    root = [row for row in records if isinstance(row, Mapping) and row.get("JobIDRaw") == raw.get("slurm_job_id")]
    return (len(root) == 1 and root[0].get("State") == ADMIN_STATE
            and isinstance(root[0].get("ElapsedRaw"), str) and root[0]["ElapsedRaw"].isdigit()
            and int(root[0]["ElapsedRaw"]) > 0)


def from_row(row: Mapping[str, Any]) -> bool:
    """Classify an HMAC-verified terminal ledger row."""
    if row["state"] != "Canceled" or row["resource_receipt_json"] is None:
        return False
    return from_receipt(json.loads(row["resource_receipt_json"]), cancel_attempts=row["cancel_attempts"])


def from_job(job: Mapping[str, Any]) -> bool:
    """Classify a job inside authenticated reconciliation."""
    receipt = job.get("scheduler_resource_receipt")
    return (job.get("state") == "Canceled" and job.get("returncode") == RETURNCODE
            and isinstance(receipt, Mapping)
            and canonical_hash(receipt) == job.get("scheduler_resource_receipt_sha256")
            and from_receipt(receipt, cancel_attempts=job.get("cancel_attempts")))
