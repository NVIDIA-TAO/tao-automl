# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure validation of an explicitly selected portable allocation duplicate census.

The declared profile and exact full-history query define the required writers.
A unique observed DBIndex is a census result, never an invented restart count.
Legacy root-only and numeric-restart receipts are not upgraded by this module.
"""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timezone
from typing import Any, Mapping

from tao_automl.discovery.execution import ExecutionBackendError

PROTOCOL = "authenticated-complete-allocation-census-v3"
PROFILE = "single-node-single-srun-duplicate-census-v3"
FEATURE = "complete-allocation-duplicate-census-v3"
BASIS = "authenticated_complete_allocation_duplicate_census"
RECEIPT_KIND = "authenticated-scheduler-resource-census-v3"
FIELDS = (
    "JobIDRaw", "JobName", "User", "Account", "Partition", "State",
    "ExitCode", "ElapsedRaw", "AllocTRES", "Start", "End", "Submit", "DBIndex",
    "NNodes", "MaxRSS", "MaxVMSize",
)
RECEIPT_FIELDS = frozenset({
    "provenance", "slurm_job_id", "terminal_cause", "elapsed_seconds",
    "allocated_gpus", "allocated_cpus", "peak_memory_bytes", "raw",
    "sdk_job_id", "backend_identity", "authenticated_execution",
    "requested_cpus", "cpu_allocation_attested", "root_elapsed_seconds",
    "whole_allocation_seconds", "allocation_start_epoch_seconds",
    "allocation_end_epoch_seconds", "expected_step_ids", "complete_step_inventory",
    "accounting_profile", "submission_window", "history_query",
})
_CAUSES = {
    "COMPLETED": "Complete", "FAILED": "Error", "CANCELLED": "Canceled",
    "REVOKED": "Error", "TIMEOUT": "Timeout", "PREEMPTED": "Preempted",
    "BOOT_FAIL": "Error", "DEADLINE": "Error", "OUT_OF_MEMORY": "Error", "NODE_FAIL": "Error",
}


def _refuse() -> None:
    raise ExecutionBackendError(
        "complete allocation accounting is missing, legacy, or inconsistent; "
        "retain the reservation and do not submit another command"
    )


def _timestamp(value: str) -> int:
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}", value) is None:
        _refuse()
    try:
        instant = datetime.strptime(value, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
        result = int(instant.timestamp())
    except (ValueError, OverflowError) as exc:
        raise ExecutionBackendError("complete allocation timestamp is invalid") from exc
    if result < 0:
        _refuse()
    return result


def _state(value: str) -> str:
    match = re.fullmatch(r"([A-Z_]+)(?: by [0-9]{1,20})?", value)
    state = match[1] if match else ""
    if state not in _CAUSES or " by " in value and state != "CANCELLED":
        _refuse()
    return state


def _allocation(value: str, *, root: bool, cpus: int, gpus: int) -> None:
    values = {}
    for item in value.split(","):
        if item.count("=") != 1:
            _refuse()
        key, amount = item.split("=")
        if re.fullmatch(r"[A-Za-z0-9_/:.-]{1,128}", key) is None or key in values or not amount or len(amount) > 128:
            _refuse()
        values[key] = amount
    if root and ("cpu" not in values or not {"gres/gpu", "gpu"}.intersection(values)):
        _refuse()
    for key, limit in (("cpu", cpus), ("gres/gpu", gpus), ("gpu", gpus)):
        if key in values:
            if re.fullmatch(r"0|[1-9][0-9]{0,19}", values[key]) is None:
                _refuse()
            number = int(values[key])
            if number > limit or root and number != limit:
                _refuse()


def validate_receipt(raw: Any, *, sdk_job_id: str, cpu_count: int, gpu_count: int,
                     created_at_epoch: float, deadline_epoch: float,
                     state: str | None = None, backend_digest: str | None = None,
                     _node_failure_cleanup: bool = False,
                     _node_failure_prelaunch: bool = False,
                     _administrative_prelaunch: bool = False) -> float:
    """Recompute complete inventory/interval; caller separately verifies row HMAC.

    SDK capability provenance authenticates the explicit no-requeue launcher,
    supported-site preflight and original stored request window. This independent consumer checks the measurement and
    never relies on a boolean completeness claim or root elapsed alone.
    """
    # pylint: disable=too-many-boolean-expressions,too-many-locals,too-many-branches
    if not isinstance(raw, Mapping) or set(raw) != RECEIPT_FIELDS:
        _refuse()
    numeric = raw["slurm_job_id"]
    if type(numeric) is not str or re.fullmatch(r"[1-9][0-9]{0,19}", numeric) is None:
        _refuse()
    if _node_failure_prelaunch and not _node_failure_cleanup or _administrative_prelaunch and not _node_failure_prelaunch:
        _refuse()
    # Only the separately authenticated host-preflight recovery consumer may
    # select the two infrastructure writers. Never invent a missing .0 record.
    suffixes = (".batch", ".extern") if _node_failure_prelaunch else (".batch", ".extern", ".0")
    expected = [numeric + suffix for suffix in suffixes]
    if (raw["provenance"] != "slurm-sacct-allocation-census-v3" or raw["accounting_profile"] != PROFILE
            or raw["sdk_job_id"] != sdk_job_id or raw["authenticated_execution"] is not True
            or raw["cpu_allocation_attested"] is not True or raw["complete_step_inventory"] is not True
            or raw["expected_step_ids"] != expected or raw["terminal_cause"] not in set(_CAUSES.values())
            or state is not None and raw["terminal_cause"] != state
            or type(raw["backend_identity"]) is not str or not raw["backend_identity"]
            or backend_digest is not None and hashlib.sha256(raw["backend_identity"].encode()).hexdigest() != backend_digest
            or any(type(raw[key]) is not int or raw[key] != expected_value for key, expected_value in (
                ("allocated_gpus", gpu_count), ("allocated_cpus", cpu_count), ("requested_cpus", cpu_count)))
            or raw["peak_memory_bytes"] is not None
            and (type(raw["peak_memory_bytes"]) is not int or raw["peak_memory_bytes"] < 0)):
        _refuse()
    times = ("elapsed_seconds", "whole_allocation_seconds", "root_elapsed_seconds",
             "allocation_start_epoch_seconds", "allocation_end_epoch_seconds")
    if any(type(raw[key]) is not int or raw[key] < 0 for key in times):
        _refuse()
    window, history = raw["submission_window"], raw["history_query"]
    if (type(window) is not dict or set(window) != {"started_at_epoch_seconds", "deadline_epoch_seconds"}
            or any(type(value) not in (int, float) or not math.isfinite(value) or not 0 < value < 2**53
                   for value in (*window.values(), created_at_epoch, deadline_epoch))
            or window["started_at_epoch_seconds"] < created_at_epoch - 1
            or window["deadline_epoch_seconds"] != deadline_epoch
            or not window["started_at_epoch_seconds"] < deadline_epoch
            or type(history) is not dict or set(history) != {"duplicates", "starttime", "state_filters"}
            or history["duplicates"] is not True or history["starttime"] != "1970-01-01T00:00:00"
            or type(history["state_filters"]) is not list or history["state_filters"]):
        _refuse()
    table = raw["raw"]
    if (type(table) is not dict or set(table) != {"fields", "records"}
            or table["fields"] != list(FIELDS) or type(table["records"]) is not list
            or len(table["records"]) != 1 + len(expected)):
        _refuse()
    rows, intervals = {}, {}
    for record in table["records"]:
        if (type(record) is not dict or set(record) != set(FIELDS)
                or any(type(value) is not str or len(value) > 4096
                       or any(ord(char) < 32 or ord(char) == 127 for char in value) for value in record.values())):
            _refuse()
        identity = record["JobIDRaw"]
        # Only the separately authorized node-failure recovery consumer enables
        # this. Unknown cleanup exit codes are retained, never changed to 0:0.
        unknown_cleanup = (_node_failure_cleanup and identity in (numeric + ".batch", numeric + ".extern")
                           and record["ExitCode"] == ""
                           and re.fullmatch(r"CANCELLED(?: by [0-9]{1,20})?", record["State"]) is not None)
        if (identity not in [numeric, *expected] or identity in rows or record["NNodes"] != "1"
                or re.fullmatch(r"[1-9][0-9]{0,19}", record["DBIndex"]) is None
                or not unknown_cleanup and re.fullmatch(r"(0|[1-9][0-9]{0,2}):(0|[1-9][0-9]{0,2})", record["ExitCode"]) is None
                or re.fullmatch(r"0|[1-9][0-9]{0,19}", record["ElapsedRaw"]) is None):
            _refuse()
        state_name = _state(record["State"])
        if not unknown_cleanup:
            exit_code, signal = (int(value) for value in record["ExitCode"].split(":"))
            if exit_code > 255 or signal > 64 or state_name == "COMPLETED" and record["ExitCode"] != "0:0":
                _refuse()
        _allocation(record["AllocTRES"], root=identity == numeric, cpus=cpu_count, gpus=gpu_count)
        start, end = _timestamp(record["Start"]), _timestamp(record["End"])
        if end < start or end - start != int(record["ElapsedRaw"]):
            _refuse()
        rows[identity], intervals[identity] = record, (start, end)
    root = rows[numeric]
    # A node whose prolog fails is drained and its job cancelled by root before
    # any job step is created. Only the controller's separately authenticated
    # node-failure consumer selects this; it is still a pre-launch node failure.
    administrative = _administrative_prelaunch and root["State"] == "CANCELLED by 0"
    if _administrative_prelaunch and not administrative:
        _refuse()
    if _node_failure_cleanup and not administrative and root["State"] not in {"NODE_FAIL", "BOOT_FAIL"}:
        _refuse()
    if (root["JobName"] != "tao-job-" + sdk_job_id
            or any(re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", root[key]) is None
                   for key in ("JobName", "User", "Account", "Partition"))
            or ("Error" if administrative else _CAUSES[_state(root["State"])]) != raw["terminal_cause"]):
        _refuse()
    submitted = _timestamp(root["Submit"])
    if (not math.floor(window["started_at_epoch_seconds"]) <= submitted <= math.floor(deadline_epoch)
            or submitted > intervals[numeric][0]):
        _refuse()
    for identity in expected:
        step = rows[identity]
        if (step["DBIndex"] != root["DBIndex"]
                or not submitted <= _timestamp(step["Submit"]) <= intervals[identity][0]):
            _refuse()
        if (step["Account"] != root["Account"]
                or step["User"] not in ("", root["User"])
                or step["Partition"] not in ("", root["Partition"])):
            _refuse()
    start = min(item[0] for item in intervals.values())
    end = max(item[1] for item in intervals.values())
    if (raw["allocation_start_epoch_seconds"] != start or raw["allocation_end_epoch_seconds"] != end
            or raw["whole_allocation_seconds"] != end - start or raw["elapsed_seconds"] != end - start
            or raw["root_elapsed_seconds"] != int(root["ElapsedRaw"])):
        _refuse()
    return float(end - start)
