# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only proof for an operator-cancelled, never-allocated command.

This is deliberately not an automatic retry classification. Cancellation and
reconciliation are separate operator actions. No scheduler action, deadline
extension, checkpoint lookup or historical-record rewrite happens here.
"""
import json

from .execution import ExecutionBackendError
from .hpo_bridge import CommandRunRequest, CommandRunResult
from .schema import canonical_hash


def retired_pending_result(runner, request):
    """Return exact cancelled-command accounting only after complete reconciliation."""
    # Trusted runner extension: every row/namespace/backend is authenticated by
    # the same machinery used for ordinary command completion.
    # pylint: disable=protected-access
    runner.options.require_complete_accounting()
    if not isinstance(request, CommandRunRequest):
        raise ExecutionBackendError("pending retirement requires the exact typed command request")
    runner._validate_request(request)
    if not runner.ledger_path.is_file():
        raise ExecutionBackendError("pending retirement has no command ledger")
    connection = runner._connect()
    try:
        namespace = runner._prepared_namespace(connection, request, None)
        projections = runner._filesystem_projections(request, namespace=namespace)
        sdk = runner._make_sdk()
        backend_digest = runner._bind_backend(connection, sdk)
        _, capability_digest = runner._bind_sdk_capability(
            connection, sdk, remote_directory_inputs=(namespace is not None and any(
                namespace.external_directory(item.source) is not None for item in projections)))
        effective = runner._queue_execution_request(
            connection, request, backend_identity_digest=backend_digest,
            capability_digest=capability_digest, replay_only=True)
        if effective is None:
            raise ExecutionBackendError("pending retirement lacks its original execution window")
        identity, digest = runner._request_identity(
            effective, backend_identity_digest=backend_digest, capability_digest=capability_digest)
        rows = runner._rows(connection, "SELECT * FROM command_runs WHERE request_id=?", (identity,))
        if len(rows) != 1:
            raise ExecutionBackendError("pending retirement lacks its exact command")
        row = rows[0]
        if (
            row["request_digest"] != digest
            or row["logical_attempt_id"] != request.logical_attempt_id
        ):
            raise ExecutionBackendError("pending retirement requires reconciled operator cancellation")
        if (
            row["state"] != "Canceled"
            or row["terminal_at_epoch"] is None
            or row["timed_out"]
            or row["returncode"] in (None, 0)
        ):
            raise ExecutionBackendError("pending retirement requires reconciled operator cancellation")
        resources, provenance, evidence = runner._trusted_command_accounting(row)
        receipt = json.loads(row["resource_receipt_json"])
        census = receipt.get("sdk_receipt", {})
        if (receipt.get("scheduler_state") != "Canceled"
                or census.get("allocation_outcome") != "never_allocated"
                or census.get("never_allocated_attested") is not True
                or census.get("execution_observed") is not False
                or any(getattr(resources, name) != 0 for name in (
                    "wall_time_seconds", "gpu_hours", "cpu_hours"))):
            raise ExecutionBackendError("pending retirement cannot discard an allocated or uncertain attempt")
        return CommandRunResult(returncode=row["returncode"], resource_usage=resources,
                                resource_provenance=provenance, execution_evidence={**evidence,
                                                                                    "operator_retirement_outcome": "cancelled_before_allocation"})
    finally:
        connection.close()


def settle_retired_pending_budget(controller, *, run_claim, continuation, adapter,
                                  handoff, operator_intent_sha256):
    """Retire a flat HPO reservation after an authenticated operator withdrawal.

    This is an explicit preparation step, not automatic cancellation recovery.
    The original run lease, signed checkpoint handoff and complete scheduler
    census are required. Existing settlement includes completed siblings and
    retains every submitted-job charge. The next ordinary HPO lifecycle obtains
    a fresh parent/job lease; neither its recommendation nor journal is reset.
    """
    # Trusted controller/continuation integration, never a generated recipe API.
    # pylint: disable=protected-access
    from .budget import BudgetExceededError, BudgetState

    pid = controller.problem.problem_id
    if (
        not controller.scheduler_managed_execution
        or not controller._uses_persisted_budget
    ):
        raise ExecutionBackendError("pending retirement requires the original owned workflow and operator intent")
    if (
        run_claim.problem_id != pid
        or run_claim.stage != "discovery_run"
        or run_claim.owner != controller.owner
        or not run_claim.acquired
    ):
        raise ExecutionBackendError("pending retirement requires the original owned workflow and operator intent")
    if (
        continuation.evaluator.problem.canonical_fingerprint != controller.problem.canonical_fingerprint
        or handoff.get("operator_intent_sha256") != operator_intent_sha256
    ):
        raise ExecutionBackendError("pending retirement requires the original owned workflow and operator intent")
    controller.store.heartbeat_stage(run_claim, lease_seconds=controller.config.stage_lease_seconds)
    continuation.authenticate_retired_pending_handoff(adapter, handoff)
    receipt = controller.scheduler_reconciliation_receipt
    if receipt is None:
        raise ExecutionBackendError("pending retirement lacks reconciled scheduler accounting")
    evidence = handoff["scheduler_resource_evidence"]
    logical_id = handoff["last_physical_attempt_id"]
    jobs = [row for row in receipt.observed_state["jobs"] if row.get("logical_attempt_id") == logical_id]
    if (len(jobs) != 1 or jobs[0].get("state") != "Canceled"
            or jobs[0].get("sdk_job_id") != evidence["sdk_job_id"]
            or jobs[0].get("request_identity") != evidence["request_identity"]
            or jobs[0].get("scheduler_resource_receipt_sha256") != evidence["resource_receipt_hash"]):
        raise ExecutionBackendError("pending retirement differs from the complete original command census")
    summaries = controller._scheduler_retryable_logical_attempts(
        accounting_only_logical_ids=frozenset({logical_id}))
    if logical_id not in summaries or any(summaries[logical_id]["resources"].values()):
        raise ExecutionBackendError("pending retirement has allocated or uncertain consumption")
    child = controller.budget.get(logical_id)
    if (child.parent_id is None or any(child.estimate.values()) or any(child.actual.values())
            or not child.category_path.startswith("full_hpo/")
            or child.metadata.get("recipe_id") != continuation.bundle.recipe_id):
        raise ExecutionBackendError("pending retirement lacks its original full-HPO job lease")
    parent = controller.budget.get(child.parent_id)
    binding = {"version": 1, "handoff_hash": canonical_hash(handoff),
               "operator_intent_sha256": operator_intent_sha256,
               "allocation_id": logical_id, "logical_attempt_id": logical_id,
               "parent_allocation_id": parent.allocation_id,
               "request_identity": evidence["request_identity"],
               "resource_receipt_hash": evidence["resource_receipt_hash"]}
    kind = "operator_pending_retirement"
    prior = controller.store.get_artifact(pid, kind, logical_id)
    if prior is not None and any(prior.get(key) != value for key, value in binding.items()):
        raise ExecutionBackendError("pending retirement changed its durable accounting authority")
    if parent.outcome is not None:
        settlement = controller.store.get_artifact(pid, "scheduler_terminal_usage_settlement", parent.allocation_id)
        if (
            prior is None
            or settlement is None
            or parent.outcome != BudgetState.FAILED
            or child.outcome != BudgetState.FAILED
        ):
            raise ExecutionBackendError("retired HPO reservation has no exact completed settlement")
        if (
            any(settlement.get(key) != value for key, value in prior["coverage"].items())
            or dict(parent.actual) != settlement["actual"]
        ):
            raise ExecutionBackendError("retired HPO reservation has no exact completed settlement")
        return prior
    coverage = controller._complete_terminal_budget_coverage(parent, {logical_id}, summaries)
    if coverage is None:
        raise ExecutionBackendError("pending retirement cannot prove every sibling command and cost")
    if any(coverage["resources"].get(name, 0.0) > amount for name, amount in parent.estimate.items()):
        raise BudgetExceededError("retired HPO reservation exceeded its original compute allowance")
    record = {**binding, "coverage": coverage,
              "scheduler_reconciliation_sha256": receipt.canonical_fingerprint,
              "submitted_jobs_retained": controller.budget.snapshot()["submitted_jobs"]}
    if prior is not None:
        if prior["coverage"] != coverage:
            raise ExecutionBackendError("pending retirement terminal cost coverage changed")
        record = prior
    controller.store.put_operational_artifact(pid, kind, logical_id, record)
    submitted = controller.budget.snapshot()["submitted_jobs"]
    controller._settle_complete_terminal_usage(parent, coverage)
    if controller.budget.snapshot()["submitted_jobs"] != submitted:
        raise ExecutionBackendError("pending retirement altered submitted-job accounting")
    controller._persist_budget()
    return record
