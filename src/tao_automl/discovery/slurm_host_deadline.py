# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate a protected host deadline independently of physical SLURM status."""
from collections.abc import Mapping
import hashlib
import json
import math
import re

from .schema import canonical_hash, canonical_json

FEATURE = "authenticated-host-deadline-v1"


def validate(value, *, request_identity, sdk_job_id, slurm_job_id, contract_hash,
             scheduler_state, time_limit_seconds=None):
    """Return true only for an admitted workload stopped by its elapsed host timer.

    The caller must obtain this from the source-pinned SDK and protect it in the
    controller ledger. Hashes alone are not signatures or recovery authority.
    Legacy/missing evidence never upgrades an ordinary scheduler Error.
    """
    if value is None:
        return False
    fields = {"version", "kind", "request_identity", "sdk_job_id", "slurm_job_id",
              "terminal_status", "execution_contract_sha256", "terminal_sha256",
              "terminal", "receipt_sha256"}
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ValueError("invalid protected host terminal receipt")
    if (
        type(value["version"]) is not int
        or value["version"] != 1
        or value["kind"] != "authenticated-host-terminal-v1"
    ):
        raise ValueError("protected host terminal binding differs")
    if (
        value["request_identity"] != request_identity
        or value["sdk_job_id"] != sdk_job_id
        or value["slurm_job_id"] != slurm_job_id
        or value["terminal_status"] != scheduler_state
        or value["execution_contract_sha256"] != contract_hash
    ):
        raise ValueError("protected host terminal binding differs")
    if (
        value["receipt_sha256"] != canonical_hash({k: v for k, v in value.items() if k != "receipt_sha256"})
    ):
        raise ValueError("protected host terminal binding differs")
    terminal = value["terminal"]
    terminal_fields = {"version", "request_identity", "contract_sha256", "job_id", "interruption",
                       "completed", "returncode", "error", "cleanup_error", "admission_sha256",
                       "host_origin", "owned_self_cgroup", "elapsed_milliseconds"}
    if not isinstance(terminal, Mapping) or set(terminal) != terminal_fields:
        raise ValueError("invalid protected host terminal record")
    # Typed reconciliation deeply freezes mappings and sequences. Restore their
    # JSON representation before reproducing the host's ASCII wire encoding;
    # a shallow dict leaves nested mappingproxy values that json.dumps rejects.
    raw = json.dumps(json.loads(canonical_json(terminal)), sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode()
    if (
        hashlib.sha256(raw).hexdigest() != value["terminal_sha256"]
        or type(terminal["version"]) is not int
        or terminal["version"] != 4
    ):
        raise ValueError("protected host terminal content differs")
    if (
        terminal["request_identity"] != request_identity
        or terminal["job_id"] != slurm_job_id
        or terminal["contract_sha256"] != contract_hash
    ):
        raise ValueError("protected host terminal content differs")
    cause = terminal["interruption"]
    if cause is None:
        return False
    if not isinstance(cause, Mapping) or set(cause) != {"kind", "signal", "limit_seconds", "elapsed_seconds"}:
        raise ValueError("invalid owned host interruption")
    limit, elapsed = cause["limit_seconds"], cause["elapsed_seconds"]
    if (
        cause["kind"] != "owned-runtime-deadline"
        or type(cause["signal"]) is not int
        or cause["signal"] != 14
    ):
        raise ValueError("owned host timer did not establish a bounded deadline")
    if (
        any(type(n) not in (int, float) or not math.isfinite(n) for n in (limit, elapsed))
        or not 0 < limit <= elapsed
        or (time_limit_seconds is not None and limit > time_limit_seconds)
    ):
        raise ValueError("owned host timer did not establish a bounded deadline")
    error = terminal["error"]
    # An alarm during bootstrap, failed cleanup, or missing admission is not
    # authenticated partial training. Retain it as a normal failure.
    return (scheduler_state == "Error" and terminal["completed"] is False
            and terminal["cleanup_error"] is None and isinstance(error, Mapping)
            and error.get("type") == "HostDeadlineExceeded" and error.get("stage") == "inner_workload"
            and isinstance(terminal["admission_sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", terminal["admission_sha256"]) is not None
            and type(terminal["returncode"]) is int and terminal["returncode"] != 0
            and type(terminal["elapsed_milliseconds"]) is int
            and terminal["elapsed_milliseconds"] >= int(elapsed * 1000))


def prelaunch_failure(value, *, request_identity, sdk_job_id, slurm_job_id, contract_hash):
    """Prove the pinned host failed before Popen or application admission.

    A missing numeric scheduler step alone is not proof of nonexecution. The
    protected host record must positively identify the pre-launch stage. This
    does not imply zero allocation cost or permit an ordinary application retry.
    """
    if value is None or value.get("terminal_status") not in {"Error", "Canceled"}:
        return False
    validate(value, request_identity=request_identity, sdk_job_id=sdk_job_id,
             slurm_job_id=slurm_job_id, contract_hash=contract_hash,
             scheduler_state=value["terminal_status"])
    terminal = value["terminal"]
    error = terminal["error"]
    return (terminal["completed"] is False and terminal["interruption"] is None
            and terminal["cleanup_error"] is None and terminal["returncode"] is None
            and terminal["admission_sha256"] is None and terminal["host_origin"] is None
            and isinstance(error, Mapping) and error.get("stage") == "host_preflight"
            and isinstance(error.get("type"), str) and bool(error["type"])
            and type(terminal["elapsed_milliseconds"]) is int
            and terminal["elapsed_milliseconds"] >= 0)


def from_job(job):
    """Validate a cause already carried by authenticated scheduler reconciliation."""
    receipt = job.get("scheduler_resource_receipt") or {}
    matched = validate(job.get("host_terminal"), request_identity=job.get("request_identity"),
                       sdk_job_id=job.get("sdk_job_id"), slurm_job_id=receipt.get("sdk_receipt", {}).get("slurm_job_id"),
                       contract_hash=job.get("contract_sha256"), scheduler_state=job.get("state"))
    memory = receipt.get("sdk_receipt", {}).get("memory_enforcement")
    # A proven violation is refused; unobservable usage (None) is not proof.
    if memory is not None:
        within = memory.get("within_limit", False)
        if within is not True and within is not None:
            return False
    if matched and (job.get("timed_out") is not True or job.get("returncode") != 124
                    or not isinstance(job.get("remote_attestation_sha256"), str)
                    or re.fullmatch(r"[0-9a-f]{64}", job["remote_attestation_sha256"]) is None):
        raise ValueError("host deadline lacks authenticated terminal output collection")
    return matched
