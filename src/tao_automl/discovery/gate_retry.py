# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit, append-only operator retry of an infrastructure-rejected gate.

This does not accept a failed recipe, change its source/metric contract, renew
an old command, or refund a charge. Every gate runs under a new reservation.
The failed report, gate-result rows, scheduler receipts and budgets survive.
"""
import hashlib
import hmac
from dataclasses import dataclass
import re

from .compiler import _compiler_authentication_key
from .schema import StrictSchema, SchemaValidationError, canonical_hash, canonical_json
from .store import StoreError, _assert_selection_payload

# Dedicated controller/store authority, never a generated-recipe API.
# pylint: disable=protected-access
KIND = "operator_gate_retry"
DOMAIN = b"tao-discovery-operator-gate-retry-v1\0"


@dataclass(frozen=True, slots=True)
class GateRetryPolicy(StrictSchema):
    """Name one exact negative report and the operator-reviewed correction."""

    recipe_id: str
    failed_report_hash: str
    fix_revision: str
    reason: str
    version: int = 1

    def __post_init__(self):
        """Validate exact failure identity and the operator-reviewed correction."""
        if type(self.version) is not int or self.version != 1:
            raise SchemaValidationError("gate retry requires version 1")
        if not isinstance(self.recipe_id, str) or re.fullmatch(r"[a-zA-Z0-9_.-]+", self.recipe_id) is None:
            raise SchemaValidationError("gate retry requires a portable recipe identity")
        for value in (self.failed_report_hash, self.fix_revision):
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise SchemaValidationError("gate retry requires exact report/correction digests")
        if (not isinstance(self.reason, str) or not self.reason.strip() or len(self.reason) > 1024
                or any(ord(character) < 32 for character in self.reason)):
            raise SchemaValidationError("gate retry requires a single-line operator reason")


def _signature(store, payload):
    key = _compiler_authentication_key(store.path.parent, create=False)
    return hmac.new(key, DOMAIN + canonical_json(payload).encode(), hashlib.sha256).hexdigest()


def load(store, problem_id, recipe_id, *, connection=None):
    """Authenticate the complete append-only authorization chain for one recipe."""
    if connection is None:
        with store._connection() as owned:
            return load(store, problem_id, recipe_id, connection=owned)
    rows = connection.execute(
        "SELECT content_hash,payload_json FROM artifacts WHERE problem_id=? AND artifact_kind=? "
        "AND json_extract(payload_json,'$.intent.policy.recipe_id')=? ORDER BY rowid",
        (problem_id, KIND, recipe_id),
    ).fetchall()
    previous = None
    for row in rows:
        value = dict(store._verified_mapping(row, "operator gate retry"))
        signature = value.pop("authenticator", None)
        if (set(value) != {"intent", "retry_id", "new_input_hash"}
                or not isinstance(signature, str) or not hmac.compare_digest(signature, _signature(store, value))):
            raise StoreError("operator gate retry authentication failed")
        intent = value["intent"]
        if set(intent) != {"problem_id", "policy", "base_input_hash", "prior_input_hash", "prior_attempt", "predecessor"}:
            raise StoreError("operator gate retry intent is malformed")
        policy = GateRetryPolicy.from_dict(intent["policy"])
        predecessor = canonical_hash(previous) if previous is not None else None
        expected_prior = previous["new_input_hash"] if previous else intent["base_input_hash"]
        if (
            intent["problem_id"] != problem_id
            or policy.recipe_id != recipe_id
            or intent["predecessor"] != predecessor
        ):
            raise StoreError("operator gate retry changed its original contract or lineage")
        if (
            intent["prior_input_hash"] != expected_prior
            or (previous and intent["base_input_hash"] != previous["intent"]["base_input_hash"])
        ):
            raise StoreError("operator gate retry changed its original contract or lineage")
        if (
            value["retry_id"] != canonical_hash(intent)
            or value["new_input_hash"] != canonical_hash({
                "original": intent["base_input_hash"], "gate_retry": value["retry_id"]})
        ):
            raise StoreError("operator gate retry changed its original contract or lineage")
        previous = {**value, "authenticator": signature}
    return previous


def bind_input(store, problem_id, recipe_id, base_identity):
    """Keep conventional gate identity unchanged unless a retry was authorized."""
    record = load(store, problem_id, recipe_id)
    if record is None:
        return base_identity
    original = canonical_hash(base_identity)
    if original != record["intent"]["base_input_hash"]:
        raise StoreError("gate retry cannot change the original recipe/plan/evidence/policy")
    return {"original": original, "gate_retry": record["retry_id"]}


def authorize(controller, *, run_claim, policy: GateRetryPolicy):
    """Authorize revalidation only while holding the original workflow lease."""
    if not isinstance(policy, GateRetryPolicy):
        raise StoreError("gate retry requires a typed operator policy")
    store, pid = controller.store, controller.problem.problem_id
    if (run_claim.problem_id != pid or run_claim.stage != "discovery_run"
            or run_claim.owner != controller.owner or not run_claim.acquired
            or not controller._uses_persisted_budget):
        raise StoreError("gate retry requires the owned persisted workflow")
    store.heartbeat_stage(run_claim, lease_seconds=controller.config.stage_lease_seconds)
    with store._transaction() as connection:
        store._assert_selection_open(connection, pid)
        previous = load(store, pid, policy.recipe_id, connection=connection)
        if previous is not None and previous["intent"]["policy"] == policy.to_dict():
            return previous
        owner = connection.execute(
            "SELECT state,owner,claim_token,lease_expires_at FROM stage_claims "
            "WHERE problem_id=? AND stage='discovery_run' AND scope_id=?", (pid, run_claim.scope_id),
        ).fetchone()
        if (owner is None or owner["state"] != "running" or owner["owner"] != controller.owner
                or owner["claim_token"] != run_claim.token or owner["lease_expires_at"] <= store._now()):
            raise StoreError("gate retry lost its workflow lease")
        row = connection.execute(
            "SELECT * FROM stage_claims WHERE problem_id=? AND stage='feasibility_gates' AND scope_id=?",
            (pid, policy.recipe_id),
        ).fetchone()
        if row is None or row["state"] != "completed" or row["output_hash"] != policy.failed_report_hash:
            raise StoreError("gate retry requires the exact completed negative report")
        report = controller._read_authenticated_json(
            controller.state_root / "gates" / (policy.recipe_id + ".json"),
            expected_hash=policy.failed_report_hash, description="operator gate retry report")
        if (report.get("eligible") is not False or report.get("recipe_id") != policy.recipe_id
                or not any(item.get("required") and item.get("status") == "failed" for item in report.get("results", ()))):
            raise StoreError("gate retry cannot reopen a successful or unclassified report")
        observations = [item for item in store.list_quarantined_observations(pid, phase="feasibility_gates")
                        if canonical_hash(item["payload"].get("report")) == policy.failed_report_hash
                        and item["payload"].get("input_identity_hash") == row["input_hash"]]
        if len(observations) != 1:
            raise StoreError("gate retry lacks its immutable failure/settlement record")
        for value in observations[0]["payload"]["allocations"].values():
            allocation = controller.budget.get(value["allocation_id"])
            if allocation.outcome is None or dict(allocation.actual) != value["actual"]:
                raise StoreError("gate retry cannot abandon unsettled physical work")
        base = previous["intent"]["base_input_hash"] if previous else row["input_hash"]
        expected_prior = previous["new_input_hash"] if previous else base
        if row["input_hash"] != expected_prior:
            raise StoreError("gate retry predecessor no longer owns the original contract")
        intent = {"problem_id": pid, "policy": policy.to_dict(), "base_input_hash": base,
                  "prior_input_hash": row["input_hash"], "prior_attempt": row["attempt"],
                  "predecessor": canonical_hash(previous) if previous else None}
        identity = canonical_hash(intent)
        record = {"intent": intent, "retry_id": identity,
                  "new_input_hash": canonical_hash({"original": base, "gate_retry": identity})}
        _assert_selection_payload(record, "operator gate retry")
        record["authenticator"] = _signature(store, record)
        connection.execute(
            "INSERT INTO artifacts(problem_id,artifact_kind,artifact_id,content_hash,payload_json,selection_eligible,created_at) "
            "VALUES(?,?,?,?,?,0,?)", (pid, KIND, identity, canonical_hash(record), canonical_json(record), store._now()))
        connection.execute(
            "UPDATE stage_claims SET state='failed',input_hash=?,output_hash=NULL,lease_expires_at=NULL,"
            "failure_reason=?,updated_at=? WHERE problem_id=? AND stage='feasibility_gates' AND scope_id=?",
            (record["new_input_hash"], "Operator-authorized revalidation: " + policy.reason,
             store._now(), pid, policy.recipe_id))
        store._audit(connection, "authorized", KIND, identity, {
            "recipe_id": policy.recipe_id, "failed_report_hash": policy.failed_report_hash,
            "prior_attempt": row["attempt"], "prior_input_hash": row["input_hash"],
            "new_input_hash": record["new_input_hash"], "historical_charges_retained": True})
        return record
