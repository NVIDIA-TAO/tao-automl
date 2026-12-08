# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One bounded evaluation continuation after authenticated completed training.

Execution intent is journaled before submission. These receipts do not reserve
resources: the controller separately retains or replaces the original lease.
"""
import math
import re

from tao_automl.discovery.schema import canonical_hash


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def register_evaluation(runner, connection, request, row, created, authority):
    """Bind one exact evaluator dispatch before its first submission attempt."""
    from tao_automl.discovery.slurm_execution import ExecutionBackendError

    if (not isinstance(authority, dict) or set(authority) != {"training_evidence", "evaluation_identity"}
            or not _digest(authority["evaluation_identity"])):
        raise ExecutionBackendError("evaluation recovery requires exact controller-owned intent")
    attempt_id = request.logical_attempt_id
    if attempt_id.endswith("-evaluation"):
        # One continuation only. Its frozen debit already authenticates the
        # original training; this does not grant another retry on failure.
        continuation = runner._evaluation_continuation(connection, attempt_id)
        if (continuation is None or continuation["request_identity"] !=
                authority["training_evidence"].get("request_identity")
                or continuation["resource_receipt_sha256"] !=
                authority["training_evidence"].get("resource_receipt_hash")):
            raise ExecutionBackendError("continued evaluation differs from its completed training")
        return
    evidence = authority["training_evidence"]
    rows = runner._rows(connection, "SELECT * FROM command_runs WHERE logical_attempt_id = ?", (attempt_id,))
    training = [item for item in rows if item["request_id"] != row["request_id"]]
    if (len(training) != 1 or training[0]["request_id"] != evidence.get("request_identity")
            or training[0]["resource_receipt_digest"] != evidence.get("resource_receipt_hash")
            or training[0]["deadline_epoch"] != row["deadline_epoch"]):
        raise ExecutionBackendError("evaluation intent lacks its unique authenticated completed fit")
    runner._queue_consumption(training[0])
    record = {"version": 1, "logical_attempt_id": attempt_id,
              "training_request_identity": training[0]["request_id"],
              "training_resource_receipt_sha256": training[0]["resource_receipt_digest"],
              "evaluation_request_identity": row["request_id"],
              "evaluation_identity": authority["evaluation_identity"]}
    old = runner._transfer_state(connection, row["request_id"], kind="evaluation-dispatch-authority")
    if old is None and not created:
        raise ExecutionBackendError("existing evaluation has no pre-submission recovery authority")
    runner._transfer_state(connection, row["request_id"], record, kind="evaluation-dispatch-authority")


def interrupted_evaluation_census(runner, connection, attempt_id):
    """Require exactly a completed fit and one allocated timeout/preemption."""
    # Validate the entire receipt join as one fail-closed boundary.
    # pylint: disable=too-many-boolean-expressions
    from tao_automl.discovery.slurm_execution import ExecutionBackendError
    from tao_automl.discovery.evaluation_config_repair import from_row as evaluation_repair

    rows = runner._rows(connection, "SELECT * FROM command_runs WHERE logical_attempt_id = ?", (attempt_id,))
    training = [row for row in rows if row["state"] == "Complete" and row["returncode"] == 0]
    interrupted = [row for row in rows if row["state"] in {"Timeout", "Preempted"}
                   or (row["state"] == "Error" and (runner._host_deadline(connection, row)
                                                    or runner._node_failed_evaluation(connection, row)
                                                    or evaluation_repair(runner, connection, row)))]
    if len(rows) != 2 or len(training) != 1 or len(interrupted) != 1:
        raise ExecutionBackendError("evaluation continuation requires a complete two-command terminal census")
    trained, evaluated = training[0], interrupted[0]
    trained_seconds = runner._queue_consumption(trained)
    resources, _, _ = runner._trusted_command_accounting(evaluated)
    runner._require_within_resource_bound(evaluated)
    authority = runner._transfer_state(connection, evaluated["request_id"], kind="evaluation-dispatch-authority")
    if (not isinstance(authority, dict)
            or authority.get("version") != 1 or authority.get("logical_attempt_id") != attempt_id
            or authority.get("training_request_identity") != trained["request_id"]
            or authority.get("training_resource_receipt_sha256") != trained["resource_receipt_digest"]
            or authority.get("evaluation_request_identity") != evaluated["request_id"]
            or not _digest(authority.get("evaluation_identity"))
            or evaluated["deadline_epoch"] != trained["deadline_epoch"]
            or evaluated["created_at_epoch"] < trained["terminal_at_epoch"]
            or evaluated["terminal_at_epoch"] is None or evaluated["returncode"] == 0
            or (evaluated["state"] == "Timeout" and not evaluated["timed_out"])):
        raise ExecutionBackendError("interrupted evaluation lacks exact prior dispatch authority")
    interrupted_proof = {
        "request_identity": evaluated["request_id"],
        "resource_receipt_sha256": evaluated["resource_receipt_digest"],
        "scheduler_state": evaluated["state"],
        "dispatch_authority": authority,
        "dispatch_authority_sha256": canonical_hash(authority),
    }
    return trained, evaluated, interrupted_proof, math.fsum((trained_seconds, resources.wall_time_seconds))


def interrupted_continuation(runner, connection, record):
    """Revalidate the immutable retirement against both authenticated commands."""
    # pylint: disable=too-many-boolean-expressions
    from tao_automl.discovery.slurm_execution import ExecutionBackendError

    original = record["original_attempt_id"]
    trained, evaluated, proof, consumed = interrupted_evaluation_census(runner, connection, original)
    if (record.get("version") != 3 or record.get("continuation_attempt_id") != original + "-evaluation"
            or record.get("request_identity") != trained["request_id"]
            or record.get("resource_receipt_sha256") != trained["resource_receipt_digest"]
            or record.get("original_deadline_epoch") != trained["deadline_epoch"]
            or record.get("interrupted_evaluation") != proof
            or record.get("consumed_seconds") != consumed
            or record["retired_epoch"] < evaluated["terminal_at_epoch"]
            or not 0 < consumed < record["execution_budget_seconds"]):
        raise ExecutionBackendError("interrupted-evaluation retirement differs from terminal evidence")
    return record


def retire_interrupted_evaluation(runner, attempt_id, training_evidence, evaluation_evidence, execution_budget_seconds):
    """Seal one remaining-compute continuation; never renew a submitted command."""
    # pylint: disable=too-many-boolean-expressions
    from tao_automl.discovery.slurm_execution import ExecutionBackendError

    if not runner.options.controller_queue_wait_seconds or attempt_id.endswith("-evaluation"):
        raise ExecutionBackendError("interrupted evaluation has no further bounded continuation")
    connection = runner._connect()
    try:
        trained, evaluated, proof, consumed = interrupted_evaluation_census(runner, connection, attempt_id)
        caps = connection.execute("SELECT key FROM metadata WHERE key GLOB ?",
                                  ("queued-command-budget:" + attempt_id + ":*",)).fetchall()
        records = [runner._transfer_state(connection, item["key"].removeprefix("queued-command-budget:"),
                                          kind="queued-command-budget") for item in caps]
        if (len(records) != 2 or {item["effective_request_id"] for item in records} !=
                {trained["request_id"], evaluated["request_id"]}
                or any(item["shared_execution_budget_seconds"] != execution_budget_seconds for item in records)
                or training_evidence.get("request_identity") != trained["request_id"]
                or training_evidence.get("resource_receipt_hash") != trained["resource_receipt_digest"]
                or evaluation_evidence.get("request_identity") != evaluated["request_id"]
                or evaluation_evidence.get("resource_receipt_hash") != evaluated["resource_receipt_digest"]
                or not 0 < consumed < execution_budget_seconds):
            raise ExecutionBackendError("evaluation continuation lacks exact remaining compute and terminal receipts")
        old = runner._transfer_state(connection, attempt_id, kind="completed-training-retirement")
        record = {"version": 3, "original_attempt_id": attempt_id,
                  "continuation_attempt_id": attempt_id + "-evaluation",
                  "request_identity": trained["request_id"],
                  "resource_receipt_sha256": trained["resource_receipt_digest"],
                  "original_deadline_epoch": trained["deadline_epoch"],
                  "retired_epoch": old["retired_epoch"] if old else runner._wall_time(),
                  "consumed_seconds": consumed, "execution_budget_seconds": execution_budget_seconds,
                  "interrupted_evaluation": proof}
        interrupted_continuation(runner, connection, record)
        runner._transfer_state(connection, attempt_id, record, kind="completed-training-retirement")
    finally:
        connection.close()


def recover_evaluation_retirements(runner, connection):
    """Recover a controller death before sealing without executing any command.

    Pre-submission authority survives that death. Terminal accounting must already
    be complete; the evaluator still reauthenticates its checkpoint and seals the
    original output before it can use the new physical namespace.
    """
    if not runner.options.controller_queue_wait_seconds:
        return
    from tao_automl.discovery.evaluation_config_repair import from_row as evaluation_repair
    rows = runner._rows(connection, "SELECT * FROM command_runs ORDER BY request_id")
    for row in rows:
        attempt_id = row["logical_attempt_id"]
        if not attempt_id or attempt_id.endswith("-evaluation"):
            continue
        if row["state"] not in {"Timeout", "Preempted"}:
            if row["state"] != "Error":
                continue
            if not (runner._host_deadline(connection, row)
                    or runner._node_failed_evaluation(connection, row)
                    or evaluation_repair(runner, connection, row)):
                continue
        if row["terminal_at_epoch"] is None or row["resource_receipt_digest"] is None:
            continue
        authority = runner._transfer_state(connection, row["request_id"], kind="evaluation-dispatch-authority")
        if authority is None or runner._transfer_state(connection, attempt_id, kind="completed-training-retirement") is not None:
            continue
        caps = connection.execute("SELECT key FROM metadata WHERE key GLOB ?",
                                  ("queued-command-budget:" + attempt_id + ":*",)).fetchall()
        records = [runner._transfer_state(connection, item["key"].removeprefix("queued-command-budget:"),
                                          kind="queued-command-budget") for item in caps]
        if not records:
            continue
        retire_interrupted_evaluation(
            runner, attempt_id,
            {"request_identity": authority["training_request_identity"],
             "resource_receipt_hash": authority["training_resource_receipt_sha256"]},
            {"request_identity": row["request_id"], "resource_receipt_hash": row["resource_receipt_digest"]},
            records[0]["shared_execution_budget_seconds"])
