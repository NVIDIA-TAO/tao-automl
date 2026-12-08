# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent consumer for explicitly selected terminal-census-v6 receipts.

This prospective profile adds root-only NODE_FAIL/BOOT_FAIL nonallocation.
Allocated failures and legacy profiles retain their existing strict semantics.
The caller still authenticates the original command, SDK sources and row HMAC.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Mapping

from tao_automl.discovery import slurm_accounting_census as allocated

PROTOCOL = "authenticated-terminal-allocation-census-v6"
PROFILE = "single-node-single-srun-terminal-census-v6"
FEATURE = "complete-terminal-allocation-census-v6"
BASIS = "authenticated_terminal_allocation_duplicate_census"
RECEIPT_KIND = "authenticated-scheduler-terminal-census-v6"
FIELDS = (*allocated.FIELDS, "AllocCPUS", "NodeList")
EXTRA_FIELDS = frozenset({"allocation_outcome", "requested_gpus", "never_allocated_attested", "execution_observed"})
RECEIPT_FIELDS = allocated.RECEIPT_FIELDS | EXTRA_FIELDS


def validate_receipt(raw: Any, *, sdk_job_id: str, cpu_count: int, gpu_count: int,
                     created_at_epoch: float, deadline_epoch: float,
                     state: str | None = None, backend_digest: str | None = None,
                     _node_failure_cleanup: bool = False,
                     _node_failure_prelaunch: bool = False,
                     _administrative_prelaunch: bool = False) -> float:
    """Recompute observed allocation or strictly proved nonallocation independently."""
    # pylint: disable=too-many-boolean-expressions,too-many-locals,too-many-branches,too-many-statements
    refuse = allocated._refuse  # pylint: disable=protected-access
    if _node_failure_prelaunch and not _node_failure_cleanup:
        refuse()
    allocated_rows = 3 if _node_failure_prelaunch else 4
    if (not isinstance(raw, Mapping) or set(raw) != RECEIPT_FIELDS
            or type(cpu_count) is not int or cpu_count <= 0
            or type(gpu_count) is not int or gpu_count <= 0
            or raw["provenance"] != "slurm-sacct-terminal-census-v6"
            or raw["accounting_profile"] != PROFILE or raw["sdk_job_id"] != sdk_job_id
            or raw["authenticated_execution"] is not True
            or type(raw["requested_cpus"]) is not int or raw["requested_cpus"] != cpu_count
            or type(raw["requested_gpus"]) is not int or raw["requested_gpus"] != gpu_count
            or type(raw["backend_identity"]) is not str or not raw["backend_identity"]
            or backend_digest is not None
            and hashlib.sha256(raw["backend_identity"].encode()).hexdigest() != backend_digest):
        refuse()
    table = raw["raw"]
    if (type(table) is not dict or set(table) != {"fields", "records"}
            or table["fields"] != list(FIELDS) or type(table["records"]) is not list
            or len(table["records"]) not in (1, allocated_rows)):
        refuse()
    for row in table["records"]:
        if (type(row) is not dict or set(row) != set(FIELDS)
                or any(type(value) is not str or len(value) > 4096
                       or any(ord(char) < 32 or ord(char) == 127 for char in value) for value in row.values())):
            refuse()
    if raw["allocation_outcome"] == "allocated":
        if (raw["never_allocated_attested"] is not False or raw["execution_observed"] is not True
                or len(table["records"]) != allocated_rows):
            refuse()
        projection = {key: value for key, value in raw.items() if key not in EXTRA_FIELDS}
        projection.update(provenance="slurm-sacct-allocation-census-v3", accounting_profile=allocated.PROFILE,
                          raw={"fields": list(allocated.FIELDS), "records": [
                              {key: row[key] for key in allocated.FIELDS} for row in table["records"]]})
        seconds = allocated.validate_receipt(
            projection, sdk_job_id=sdk_job_id, cpu_count=cpu_count, gpu_count=gpu_count,
            created_at_epoch=created_at_epoch, deadline_epoch=deadline_epoch,
            state=state, backend_digest=backend_digest, _node_failure_cleanup=_node_failure_cleanup,
            _node_failure_prelaunch=_node_failure_prelaunch,
            _administrative_prelaunch=_administrative_prelaunch)
        root = next(row for row in table["records"] if row["JobIDRaw"] == raw["slurm_job_id"])
        if (root["AllocCPUS"] != str(cpu_count)
                or re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", root["NodeList"]) is None):
            refuse()
        for row in table["records"]:
            if (re.fullmatch(r"0|[1-9][0-9]{0,19}", row["AllocCPUS"]) is None
                    or int(row["AllocCPUS"]) > cpu_count or row["NodeList"] not in ("", root["NodeList"])):
                refuse()
        return seconds
    if _node_failure_cleanup:
        refuse()
    root = table["records"][0]
    cause = "Error" if root["State"] in ("DEADLINE", "NODE_FAIL", "BOOT_FAIL") else "Canceled"
    if (raw["allocation_outcome"] != "never_allocated" or len(table["records"]) != 1
            or raw["never_allocated_attested"] is not True or raw["execution_observed"] is not False
            or raw["cpu_allocation_attested"] is not False or raw["complete_step_inventory"] is not True
            or raw["expected_step_ids"] != [] or raw["terminal_cause"] != cause
            or state is not None and state != cause or raw["peak_memory_bytes"] is not None
            or raw["allocation_start_epoch_seconds"] is not None
            or raw["allocation_end_epoch_seconds"] is not None
            or any(type(raw[key]) is not int or raw[key] != 0 for key in (
                "elapsed_seconds", "whole_allocation_seconds", "root_elapsed_seconds",
                "allocated_cpus", "allocated_gpus"))):
        refuse()
    numeric = raw["slurm_job_id"]
    if type(numeric) is not str or re.fullmatch(r"[1-9][0-9]{0,19}", numeric) is None:
        refuse()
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
        refuse()
    root = table["records"][0]
    if (root["JobIDRaw"] != numeric or root["JobName"] != "tao-job-" + sdk_job_id
            or any(re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", root[key]) is None
                   for key in ("JobName", "User", "Account", "Partition"))
            or re.fullmatch(r"[1-9][0-9]{0,19}", root["DBIndex"]) is None
            or not ((re.fullmatch(r"CANCELLED(?: by [0-9]{1,20})?", root["State"]) is not None
                     and root["ExitCode"] == "0:0")
                    or (root["State"] in ("DEADLINE", "NODE_FAIL", "BOOT_FAIL") and root["ExitCode"] in ("0:0", "1:0")))
            or root["NNodes"] not in ("0", "1")
            or root["AllocCPUS"] != "0" or root["AllocTRES"] != "" or root["ElapsedRaw"] != "0"
            or root["Start"] not in ("", "Unknown", "None")
            or root["NodeList"] not in ("", "None assigned", "(null)")
            or root["MaxRSS"] != "" or root["MaxVMSize"] != ""):
        refuse()
    submitted = allocated._timestamp(root["Submit"])  # pylint: disable=protected-access
    ended = allocated._timestamp(root["End"])  # pylint: disable=protected-access
    if (not math.floor(window["started_at_epoch_seconds"]) <= submitted <= math.floor(deadline_epoch)
            or ended < submitted):
        refuse()
    return 0.0
