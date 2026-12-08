# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit recovery of an allocated node failure with complete resource clocks.

This is controller-owned evidence, NOT an upgraded SDK/v6 receipt. The original
SDK and submission contract stay pinned. Only cancelled batch/extern cleanup
exit codes may be unknown; cost, identity, inventory and quiescence may not.
Failed outputs never become scientific results. Evaluation continuation still
requires prior dispatch authority, completed training and unused original budget.
"""
from collections.abc import Mapping
import hashlib
import json
import math
import re
import shlex
import time

from . import slurm_accounting_census as census
from . import slurm_terminal_census_v6 as source
from .execution import ExecutionBackendError
from .recovery import DeferredTerminalObservationError
from .schema import canonical_hash, canonical_json

PROVENANCE = "controller-slurm-node-failure-census-v1"
PROFILE = "authorized-allocated-node-failure-recovery-v1"
RECEIPT_KIND = "authenticated-node-failure-recovery-v1"
BASIS = "authenticated_node_failure_complete_allocation"
_DOMAIN = "node-failure-recovery"


_TRAINING_DOMAIN = "training-node-failure-recovery"
_EVALUATION_FIELDS = frozenset({"version", "max_evaluation_retries", "reason"})
MAX_TRAINING_CONTINUATIONS = 255  # below the 256-record continuation lineage bound
HOST_PRELAUNCH = "prelaunch_host_terminal"
ADMIN_PRELAUNCH = "prelaunch_administrative_cancellation"
ADMIN_STATE = "CANCELLED by 0"


def administrative_prelaunch(slurm_job_id):
    """Evidence that root ended the allocation before any job step existed.

    A failed node prolog drains the node and SLURM cancels the job as root
    (``CANCELLED by 0``) before the batch script launches the application.
    slurmctld records a step before ``srun`` starts it, so a complete,
    quiesced census with only the batch/extern writers proves no model action
    ran. The controller never requested this cancellation (cancel_attempts=0).
    """
    return {"version": 1, "slurm_job_id": slurm_job_id, "root_state": ADMIN_STATE,
            "controller_cancel_attempts": 0, "app_step_absent": True}


def _prelaunch_kind(authority):
    """Which single pre-launch proof a recovery authority carries, if any."""
    kinds = [key for key in (HOST_PRELAUNCH, ADMIN_PRELAUNCH) if isinstance(authority, Mapping) and key in authority]
    if len(kinds) > 1:
        raise ExecutionBackendError("node-failure recovery carries conflicting pre-launch proofs")
    return kinds[0] if kinds else None


def policy(value):
    """Validate a finite operational authorization, without changing budgets.

    The original three-field schema authorizes evaluation recovery only. The
    optional ``max_training_continuations`` additionally consents to a finite
    number of latest-progress training continuations after allocated failure.
    """
    training = type(value) is dict and "max_training_continuations" in value
    if training and (type(value["max_training_continuations"]) is not int
                     or not 1 <= value["max_training_continuations"] <= MAX_TRAINING_CONTINUATIONS):
        raise ExecutionBackendError(
            f"node-failure training consent requires 1..{MAX_TRAINING_CONTINUATIONS} continuations")
    if (
        type(value) is not dict
        or set(value) != _EVALUATION_FIELDS | ({"max_training_continuations"} if training else set())
    ):
        raise ExecutionBackendError("node-failure recovery requires version 1, one evaluation retry and an operator reason")
    if (
        type(value["version"]) is not int
        or value["version"] != 1
        or type(value["max_evaluation_retries"]) is not int
        or value["max_evaluation_retries"] != 1
    ):
        raise ExecutionBackendError("node-failure recovery requires version 1, one evaluation retry and an operator reason")
    if (
        type(value["reason"]) is not str
        or not 1 <= len(value["reason"].strip()) <= 1024
        or any(ord(char) < 32 or ord(char) == 127 for char in value["reason"])
    ):
        raise ExecutionBackendError("node-failure recovery requires version 1, one evaluation retry and an operator reason")
    return dict(value)


def configure(runner, value):
    """Append immutable, HMAC-protected consent; no SDK or scheduler mutation."""
    if runner.options.accounting_module is not source:
        raise ExecutionBackendError("node-failure recovery currently requires the original explicit terminal-census-v6 profile")
    value = policy(value)
    # Receipts embed and revalidate only the evaluation policy, so it keeps
    # its original immutable three-field record. Training consent is a
    # separate immutable record; an existing evaluation consent is reused.
    evaluation = {key: value[key] for key in _EVALUATION_FIELDS}
    connection = runner._connect()
    try:
        runner._transfer_state(connection, runner.options_fingerprint,
                               {"policy": evaluation, "options_fingerprint": runner.options_fingerprint}, kind=_DOMAIN)
        if "max_training_continuations" in value:
            runner._transfer_state(connection, runner.options_fingerprint, {
                "version": 1, "max_training_continuations": value["max_training_continuations"],
                "reason": value["reason"], "options_fingerprint": runner.options_fingerprint,
            }, kind=_TRAINING_DOMAIN)
    finally:
        connection.close()


def training_limit(runner, connection):
    """Return the operator's finite training continuation bound, or None."""
    consent = runner._transfer_state(connection, runner.options_fingerprint, kind=_TRAINING_DOMAIN)
    if consent is None or runner._transfer_state(connection, runner.options_fingerprint, kind=_DOMAIN) is None:
        return None
    limit = consent.get("max_training_continuations")
    if (set(consent) != {"version", "max_training_continuations", "reason", "options_fingerprint"}
            or consent["version"] != 1 or consent["options_fingerprint"] != runner.options_fingerprint
            or type(limit) is not int or not 1 <= limit <= MAX_TRAINING_CONTINUATIONS):
        raise ExecutionBackendError("training node-failure consent is invalid")
    return limit


def _digest(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def validate_receipt(raw, *, sdk_job_id, cpu_count, gpu_count, created_at_epoch,
                     deadline_epoch, state=None, backend_digest=None):
    """Independently validate all resource facts and the distinct recovery scope."""
    if (
        not isinstance(raw, Mapping)
        or set(raw) != source.RECEIPT_FIELDS | {"recovery"}
    ):
        raise ExecutionBackendError("invalid node-failure recovery census")
    if (
        raw["provenance"] != PROVENANCE
        or raw["accounting_profile"] != PROFILE
        or raw["terminal_cause"] != "Error"
        or state not in (None, "Error")
    ):
        raise ExecutionBackendError("invalid node-failure recovery census")
    authority = raw["recovery"]
    authority_fields = {
        "policy", "options_fingerprint", "source_accounting_profile", "request_identity",
        "contract_sha256", "capability_sha256", "queue_observations", "owner"}
    kind = _prelaunch_kind(authority)
    prelaunch = kind is not None
    if (type(authority) is not dict or set(authority) != authority_fields | ({kind} if prelaunch else set())
            or authority["source_accounting_profile"] != source.PROFILE
            or any(not _digest(authority[key]) for key in (
                "options_fingerprint", "request_identity", "contract_sha256", "capability_sha256"))):
        raise ExecutionBackendError("node-failure recovery lacks original command authority")
    if type(authority["policy"]) is not dict or set(authority["policy"]) != _EVALUATION_FIELDS:
        raise ExecutionBackendError("node-failure receipt must embed only the evaluation recovery policy")
    policy(authority["policy"])
    administrative = kind == ADMIN_PRELAUNCH
    if administrative:
        records = raw["raw"]["records"] if isinstance(raw.get("raw"), Mapping) else None
        numeric = raw["slurm_job_id"]
        if (authority[ADMIN_PRELAUNCH] != administrative_prelaunch(numeric) or type(records) is not list
                or sorted(item.get("JobIDRaw") for item in records if isinstance(item, Mapping)) != sorted(
                    [numeric, numeric + ".batch", numeric + ".extern"])
                or next(item for item in records if item["JobIDRaw"] == numeric)["State"] != ADMIN_STATE):
            raise ExecutionBackendError("administrative pre-launch cancellation evidence differs from its census")
    elif prelaunch:
        from .slurm_host_deadline import prelaunch_failure
        if not prelaunch_failure(authority[HOST_PRELAUNCH],
                                 request_identity=authority["request_identity"], sdk_job_id=sdk_job_id,
                                 slurm_job_id=raw["slurm_job_id"], contract_hash=authority["contract_sha256"]):
            raise ExecutionBackendError("node-failure recovery lacks protected pre-launch evidence")
    observations = authority["queue_observations"]
    if type(observations) is not list or len(observations) != 2:
        raise ExecutionBackendError("node-failure recovery lacks a quiescence bracket")
    for item in observations:
        if (
            type(item) is not dict
            or set(item) != {"job_name", "observed_epoch", "returncode", "stdout"}
            or item["job_name"] != "tao-job-" + sdk_job_id
        ):
            raise ExecutionBackendError("node-failure allocation is not proved absent from the live queue")
        if (
            type(item["observed_epoch"]) not in (int, float)
            or not math.isfinite(item["observed_epoch"])
            or item["observed_epoch"] < raw["allocation_end_epoch_seconds"]
        ):
            raise ExecutionBackendError("node-failure allocation is not proved absent from the live queue")
        if (
            type(item["returncode"]) is not int
            or item["returncode"] != 0
            or item["stdout"] != ""
        ):
            raise ExecutionBackendError("node-failure allocation is not proved absent from the live queue")
    if observations[1]["observed_epoch"] < observations[0]["observed_epoch"]:
        raise ExecutionBackendError("node-failure queue observation clocks regressed")
    projection = {key: value for key, value in raw.items() if key != "recovery"}
    projection.update(provenance="slurm-sacct-terminal-census-v6", accounting_profile=source.PROFILE)
    seconds = source.validate_receipt(
        projection, sdk_job_id=sdk_job_id, cpu_count=cpu_count, gpu_count=gpu_count,
        created_at_epoch=created_at_epoch, deadline_epoch=deadline_epoch,
        state="Error", backend_digest=backend_digest, _node_failure_cleanup=True,
        _node_failure_prelaunch=prelaunch, _administrative_prelaunch=administrative)
    root = next(row for row in raw["raw"]["records"] if row["JobIDRaw"] == raw["slurm_job_id"])
    if authority["owner"] != {key: root[key] for key in ("User", "Account", "Partition")}:
        raise ExecutionBackendError("node-failure scheduler ownership differs")
    return seconds


def _assemble(records, *, identity, user, backend, auth, submitted_window, row, consent, observations,
              prelaunch_host_terminal=None, prelaunch_administrative=None):
    """Build a distinct receipt from unmodified raw scheduler records."""
    numeric = identity["slurm_job_id"]
    roots = [item for item in records if item["JobIDRaw"] == numeric]
    causes = {ADMIN_STATE} if prelaunch_administrative is not None else {"NODE_FAIL", "BOOT_FAIL"}
    if len(records) == 1 or len(roots) != 1 or roots[0]["State"] not in causes:
        return None
    root = roots[0]
    if (root["JobName"] != identity["job_name"] or root["User"] != user
            or root["Account"] != identity["account"] or root["Partition"] != identity["partition"]):
        raise ExecutionBackendError("node-failure census changed original scheduler ownership")
    starts = [census._timestamp(item["Start"]) for item in records]
    ends = [census._timestamp(item["End"]) for item in records]
    start, end = min(starts), max(ends)
    return {
        "provenance": PROVENANCE, "accounting_profile": PROFILE,
        "slurm_job_id": numeric, "sdk_job_id": row["sdk_job_id"], "terminal_cause": "Error",
        "elapsed_seconds": end - start, "whole_allocation_seconds": end - start,
        "root_elapsed_seconds": int(root["ElapsedRaw"]),
        "allocation_start_epoch_seconds": start, "allocation_end_epoch_seconds": end,
        "allocated_gpus": auth["gpu_count"], "allocated_cpus": auth["cpu_count"],
        "requested_gpus": auth["gpu_count"], "requested_cpus": auth["cpu_count"],
        "peak_memory_bytes": None, "backend_identity": backend, "authenticated_execution": True,
        "cpu_allocation_attested": True, "complete_step_inventory": True,
        "expected_step_ids": [numeric + suffix for suffix in (
            (".batch", ".extern") if prelaunch_host_terminal is not None or prelaunch_administrative is not None
            else (".batch", ".extern", ".0"))],
        "allocation_outcome": "allocated", "never_allocated_attested": False, "execution_observed": True,
        "raw": {"fields": list(source.FIELDS), "records": records},
        "submission_window": submitted_window,
        "history_query": {"duplicates": True, "starttime": "1970-01-01T00:00:00", "state_filters": []},
        "recovery": {
            **consent, "source_accounting_profile": auth["accounting_profile"],
            "request_identity": row["request_id"], "contract_sha256": row["contract_digest"],
            "capability_sha256": row["capability_digest"], "queue_observations": observations,
            "owner": {"User": user, "Account": identity["account"], "Partition": identity["partition"]},
            **({HOST_PRELAUNCH: prelaunch_host_terminal} if prelaunch_host_terminal is not None else {}),
            **({ADMIN_PRELAUNCH: prelaunch_administrative} if prelaunch_administrative is not None else {}),
        },
    }


def _recovery_records(output):
    """Tokenize the additional recovery-only inventory without upgrading the SDK.

    The pinned SDK intentionally accepts only one/four writers. Three writers
    are not a v6 receipt: they still need the separate protected host proof and
    complete recovery validation below. All other inventories use its parser.
    """
    if type(output) is not str or len(output.encode("utf-8")) > 65536:
        raise ExecutionBackendError("bounded node-failure census required")
    lines = output.splitlines()
    if len(lines) != 3:
        from tao_sdk.platforms.slurm import terminal_census_v6
        return terminal_census_v6.records_from_output(output)
    rows = []
    for line in lines:
        cells = line.split("|")
        if len(cells) == len(source.FIELDS) + 1 and cells[-1] == "":
            cells = cells[:-1]
        if len(cells) != len(source.FIELDS) or any(
                len(cell) > 4096 or any(ord(char) < 32 or ord(char) == 127 for char in cell) for cell in cells):
            raise ExecutionBackendError("invalid node-failure census columns")
        rows.append(dict(zip(source.FIELDS, cells)))
    return rows


def observe(runner, connection, sdk, row, deadline):
    """Read only through the original authenticated SDK transport; no adoption."""
    consent = runner._transfer_state(connection, runner.options_fingerprint, kind=_DOMAIN)
    if consent is None:
        return None
    if runner.options.accounting_module is not source:
        raise ExecutionBackendError("node-failure recovery cannot reinterpret a different source profile")
    from tao_sdk.job_store import JobStore
    from tao_sdk.platforms.slurm.sdk import SlurmSDK
    from tao_sdk.platforms.slurm import allocation_accounting as sdk_accounting
    if type(sdk) is not SlurmSDK or sdk._scoped_state is not True or type(sdk._store) is not JobStore:
        raise ExecutionBackendError("node-failure recovery requires the authenticated scoped SDK")
    with sdk._store.operation_deadline(deadline):
        entry = sdk._store.get_job(row["sdk_job_id"])
        auth, identity, backend = sdk._allocation_accounting_identity(entry, row["sdk_job_id"])
        window = sdk._allocation_submission_window(entry, auth)
        if (
            auth["request_key"] != row["request_id"]
            or auth["contract_hash"] != row["contract_digest"]
            or auth["capability_sha256"] != row["capability_digest"]
        ):
            raise ExecutionBackendError("node-failure recovery original SDK binding differs")
        if (
            auth["deadline_epoch_seconds"] != row["deadline_epoch"]
            or auth["accounting_profile"] != source.PROFILE
            or auth["cpu_count"] != runner.hardware_contract["cpu_count"]
            or auth["gpu_count"] != row["gpu_count"]
        ):
            raise ExecutionBackendError("node-failure recovery original SDK binding differs")
        if (
            row["num_nodes"] != 1
            or not sdk._backend_identity_matches(row["sdk_job_id"], entry=entry, deadline_epoch_seconds=deadline)
        ):
            raise ExecutionBackendError("node-failure recovery original SDK binding differs")
        handler = sdk._handler
        metadata = handler._jobs.get(row["sdk_job_id"])
        if (sdk_accounting.runtime_identity(metadata, row["sdk_job_id"], identity["job_name"]) != identity
                or not handler._select_recorded_hostname(metadata, row["sdk_job_id"])):
            raise ExecutionBackendError("node-failure recovery transport identity differs")

        def query(command):
            if time.time() >= deadline:
                raise TimeoutError("node-failure observation deadline elapsed")
            result = handler._ssh("/bin/bash -c " + shlex.quote(command), check=False,
                                  timeout=30, deadline_epoch_seconds=deadline)
            if result.returncode != 0 or len(result.stdout.encode("utf-8")) > 65536:
                raise TimeoutError("bounded node-failure observation unavailable")
            return result.stdout

        def absent():
            result = query("set -o pipefail; env LC_ALL=C squeue --noheader --name="
                           + shlex.quote(identity["job_name"]) + " --format='%i|%j|%T' 2>/dev/null | head -c 65537")
            if result.strip():
                raise TimeoutError("node-failure job remains in the live queue")
            return {"job_name": identity["job_name"], "observed_epoch": time.time(), "returncode": 0, "stdout": result}

        before = absent()
        widths = {"JobIDRaw": 64, "JobName": 128, "User": 128, "Account": 128, "Partition": 128,
                  "State": 64, "AllocTRES": 4096, "Start": 32, "End": 32, "Submit": 32, "NodeList": 4096}
        columns = ",".join(name + ("%" + str(widths[name]) if name in widths else "") for name in source.FIELDS)
        output = query("set -o pipefail; env TZ=UTC LC_ALL=C SLURM_TIME_FORMAT=%Y-%m-%dT%H:%M:%S "
                       "sacct --noheader --parsable2 --duplicates --starttime=1970-01-01T00:00:00 --jobs="
                       + shlex.quote(identity["slurm_job_id"]) + " --format=" + shlex.quote(columns)
                       + " 2>/dev/null | head -c 65537")
        records = _recovery_records(output)
        after = absent()
        after_entry = sdk._store.get_job(row["sdk_job_id"])
        if (sdk._allocation_accounting_identity(after_entry, row["sdk_job_id"]) != (auth, identity, backend)
                or sdk._allocation_submission_window(after_entry, auth) != window
                or sdk_accounting.runtime_identity(handler._jobs.get(row["sdk_job_id"]), row["sdk_job_id"], identity["job_name"]) != identity):
            raise ExecutionBackendError("node-failure identity changed during observation")
        prelaunch = administrative = None
        numeric = identity["slurm_job_id"]
        roots = [item for item in records if item["JobIDRaw"] == numeric]
        writers = {item["JobIDRaw"] for item in records}
        has_administrative_root = len(roots) == 1 and roots[0]["State"] == ADMIN_STATE
        if (has_administrative_root and len(records) == 3
                and writers == {numeric, numeric + ".batch", numeric + ".extern"}
                and type(row["cancel_attempts"]) is int and row["cancel_attempts"] == 0):
            administrative = administrative_prelaunch(numeric)
        elif len(roots) == 1 and roots[0]["State"] in {"NODE_FAIL", "BOOT_FAIL"} and len(records) not in (1, 4):
            if len(records) != 3 or {item["JobIDRaw"] for item in records} != {
                    numeric, numeric + ".batch", numeric + ".extern"}:
                raise DeferredTerminalObservationError("node-failure census writers remain incomplete; observation only")
            stage = runner._transfer_state(connection, row["request_id"])
            method = getattr(sdk, "get_execution_terminal", None)
            if stage is None or not callable(method):
                raise ExecutionBackendError("pre-launch node failure lacks protected host observation support")
            prelaunch = method(stage["request"], deadline_epoch_seconds=deadline)
            from .slurm_host_deadline import prelaunch_failure
            if not prelaunch_failure(prelaunch, request_identity=row["request_id"], sdk_job_id=row["sdk_job_id"],
                                     slurm_job_id=numeric, contract_hash=row["contract_digest"]):
                raise DeferredTerminalObservationError("missing training step lacks pre-launch proof; observation only")
        result = _assemble(records, identity=identity, user=handler.login_user, backend=backend,
                           auth=auth, submitted_window=window, row=row, consent=consent,
                           observations=[before, after], prelaunch_host_terminal=prelaunch,
                           prelaunch_administrative=administrative)
        if result is None:
            return None
        validate_receipt(result, sdk_job_id=row["sdk_job_id"], cpu_count=auth["cpu_count"], gpu_count=auth["gpu_count"],
                         created_at_epoch=row["created_at_epoch"], deadline_epoch=row["deadline_epoch"],
                         backend_digest=hashlib.sha256(backend.encode()).hexdigest())
        if runner.options.memory_bytes_per_node is not None:
            from .remote_bootstrap import memory_observation
            result["memory_enforcement"] = memory_observation(result, runner.options.memory_bytes_per_node)
        return result


def from_job(job):
    """Classify only a revalidated failure inside authenticated reconciliation."""
    receipt = job.get("scheduler_resource_receipt") or {}
    if receipt.get("receipt_kind") != RECEIPT_KIND:
        return False
    raw = json.loads(canonical_json(receipt["sdk_receipt"]))
    if "memory_enforcement" in raw:
        from .remote_bootstrap import memory_observation
        memory = raw.pop("memory_enforcement")
        if memory != memory_observation(raw, memory["requested_bytes"]) or (
                memory["within_limit"] is not True
                and not (memory["within_limit"] is None and _prelaunch_kind(raw.get("recovery")) is not None)):
            return False
    authority = raw["recovery"]
    if (
        job.get("state") != "Error"
        or job.get("returncode") in (None, 0)
    ):
        raise ExecutionBackendError("node-failure continuation changed command identity")
    if (
        authority["request_identity"] != job.get("request_identity")
        or authority["contract_sha256"] != job.get("contract_sha256")
        or authority["capability_sha256"] != job.get("sdk_capability_sha256")
    ):
        raise ExecutionBackendError("node-failure continuation changed command identity")
    if (
        canonical_hash(receipt) != job.get("scheduler_resource_receipt_sha256")
    ):
        raise ExecutionBackendError("node-failure continuation changed command identity")
    seconds = validate_receipt(raw, sdk_job_id=job["sdk_job_id"], cpu_count=job["requested_cpu_count"],
                               gpu_count=job["requested_accelerator_count"], created_at_epoch=job["created_at_epoch"],
                               deadline_epoch=job["deadline_epoch"], state="Error")
    if receipt["scheduler_state"] != "Error" or receipt["accounting"] != {
            "basis": BASIS, "accounted_seconds": seconds,
            "requested_accelerator_count": job["requested_accelerator_count"],
            "accounted_gpu_seconds": seconds * job["requested_accelerator_count"],
            "requested_cpu_count": job["requested_cpu_count"], "accounted_cpu_seconds": seconds * job["requested_cpu_count"]}:
        raise ExecutionBackendError("node-failure resource charge differs")
    return True


def training_from_job(job):
    """Require the same complete charged allocation as evaluation recovery.

    Unlike startup recovery, the application may have run, so the caller must
    still authenticate latest-progress output before any continuation.
    """
    raw = (job.get("scheduler_resource_receipt") or {}).get("sdk_receipt", {})
    return _prelaunch_kind(raw.get("recovery", {})) is None and from_job(job)


def startup_from_job(job):
    """Require a fully validated charged allocation plus positive no-app evidence."""
    raw = (job.get("scheduler_resource_receipt") or {}).get("sdk_receipt", {})
    return _prelaunch_kind(raw.get("recovery", {})) is not None and from_job(job)
