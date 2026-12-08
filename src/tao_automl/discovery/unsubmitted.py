# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Proof-based retirement of a terminal SDK request that never crossed sbatch.

This is not a scheduler accounting fallback. A nonempty launch fence, any
allocation identity, changed contract or nonterminal SDK status refuses it.
"""

import json
from collections.abc import Mapping

from tao_automl.discovery.schema import canonical_hash

RECEIPT_KIND = "authenticated-never-submitted-v1"
BASIS = "durable-prelaunch-fence-proves-no-allocation"


def snapshot(entry, row):
    """Extract only the durable execution identity; never retain command secrets."""
    if not isinstance(entry, Mapping):
        raise ValueError("SDK request is missing")
    specs = entry.get("specs")
    if isinstance(specs, str):
        specs = json.loads(specs)
    if not isinstance(specs, Mapping):
        raise ValueError("SDK request specs are missing")
    value = {"job_id": entry.get("job_id"), "backend_type": entry.get("backend_type"),
             "status": entry.get("status"), "runtime": specs.get("_slurm_runtime"),
             "execution": specs.get("_tao_authenticated_execution")}
    validate_snapshot(value, row)
    return value


def validate_snapshot(value, row):
    """Authenticate absence of every possible physical launch generation."""
    if (not isinstance(value, Mapping) or set(value) != {
            "job_id", "backend_type", "status", "runtime", "execution"}
            or value["job_id"] != row["sdk_job_id"] or value["backend_type"] != "slurm"
            or value["status"] not in {"Error", "Canceled"}):
        raise ValueError("retirement requires a terminal owned SDK request")
    runtime, execution = value["runtime"], value["execution"]
    if (
        not isinstance(runtime, Mapping)
        or not isinstance(execution, Mapping)
    ):
        raise ValueError("durable state does not prove sbatch was never attempted")
    if (
        runtime.get("submission_attempted") is not False
        or runtime.get("launch_uncertain") is not False
    ):
        raise ValueError("durable state does not prove sbatch was never attempted")
    if (
        runtime.get("slurm_job_id") != ""
        or runtime.get("pre_launch_slurm_job_id") != ""
        or runtime.get("launch_token") != ""
        or runtime.get("failed_slurm_job_ids") != []
    ):
        raise ValueError("durable state does not prove sbatch was never attempted")
    if (
        type(runtime.get("retry_count")) is not int
        or runtime["retry_count"] != 0
        or runtime.get("job_name") != "tao-job-" + row["sdk_job_id"]
        or row["backend_job_id"] is not None
    ):
        raise ValueError("durable state does not prove sbatch was never attempted")
    for name, column in (
        ("request_key", "request_id"), ("contract_hash", "contract_digest"),
        ("capability_sha256", "capability_digest"),
        ("deadline_epoch_seconds", "deadline_epoch"), ("time_limit_seconds", "time_limit_seconds"),
    ):
        if execution.get(name) != row[column]:
            raise ValueError("unsubmitted SDK request differs from authenticated command")


def receipt(row, sdk_snapshot, *, cpu_count, reason):
    """Produce explicit zero-allocation evidence, not a fabricated sacct record."""
    validate_snapshot(sdk_snapshot, row)
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 1024:
        raise ValueError("bounded operator retirement reason required")
    return {"receipt_kind": RECEIPT_KIND, "scheduler_state": "NeverSubmitted",
            "sdk_snapshot": sdk_snapshot, "operator_reason": reason,
            "accounting": {"basis": BASIS, "accounted_seconds": 0.0,
                           "requested_accelerator_count": int(row["gpu_count"]) * int(row["num_nodes"]),
                           "accounted_gpu_seconds": 0.0, "requested_cpu_count": cpu_count,
                           "accounted_cpu_seconds": 0.0}}


def validate_receipt(value, row, *, cpu_count):
    """Validate the signed retirement against all original request bounds."""
    expected = receipt(row, value.get("sdk_snapshot"), cpu_count=cpu_count,
                       reason=value.get("operator_reason"))
    if (row["state"] != "NeverSubmitted" or row["returncode"] != 75
            or row["terminal_at_epoch"] is None or value != expected
            or canonical_hash(value) != row["resource_receipt_digest"]):
        raise ValueError("invalid authenticated unsubmitted retirement receipt")
