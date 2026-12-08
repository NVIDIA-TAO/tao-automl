# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One explicit, signed research-protocol transition at a settled boundary.

This controller-owned persistence boundary deliberately uses the store's
transaction helpers: eligibility and publication must share the SQLite write
lock. It never edits a prior row or treats old research as newly generated.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from typing import Any, Mapping

from .compiler import _compiler_authentication_key
from .schema import StrictSchema, SchemaValidationError, canonical_hash, canonical_json
from .store import DiscoveryStore, ImmutableRecordError, StoreError, _assert_selection_payload

# All calls below are inside the same controller/store trust boundary.
# pylint: disable=protected-access

ARTIFACT_KIND = "research_protocol_upgrade"
ARTIFACT_ID = "pre-recipe-v1"
_DOMAIN = b"tao-discovery-research-protocol-upgrade-v1\0"
_BOUNDARY_ARTIFACT_ID = "generation-boundary-v2"
_BOUNDARY_DOMAIN = b"tao-discovery-research-protocol-upgrade-v2\0"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_LEDGER_KEYS = {
    "stage_claims": ("stage", "scope_id"),
    "artifacts": ("artifact_kind", "artifact_id"),
    "proposals": ("proposal_id",),
    "recipes": ("recipe_id",),
    "experiments": ("experiment_id",),
    "evidence": ("record_id",),
    "generation_summaries": ("generation_number",),
    "promotions": ("promotion_id",),
    "budget_snapshots": ("snapshot_id",),
}
_BOUNDARY_LEDGER_KEYS = {
    **_LEDGER_KEYS,
    "gate_results": ("recipe_id", "gate_name", "attempt"),
    "compatibility_edges": ("left_recipe_id", "right_recipe_id"),
    "source_revisions": ("source_kind", "source_id"),
}


@dataclass(frozen=True, slots=True)
class ResearchProtocolUpgradeApproval(StrictSchema):
    """Exact operator authorization; no wildcard compatibility or budget reset."""

    old_protocol_fingerprint: str
    new_protocol_fingerprint: str
    old_run_input_hash: str
    new_run_input_hash: str
    budget_snapshot_hash: str
    reason: str

    def __post_init__(self) -> None:
        """Validate exact hashes and a nonempty operator explanation."""
        for name in (
            "old_protocol_fingerprint", "new_protocol_fingerprint",
            "old_run_input_hash", "new_run_input_hash", "budget_snapshot_hash",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
                raise SchemaValidationError(f"protocol upgrade {name} must be a SHA-256 digest")
        if self.old_protocol_fingerprint == self.new_protocol_fingerprint:
            raise SchemaValidationError("protocol upgrade requires distinct old and new protocols")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise SchemaValidationError("protocol upgrade requires an operator reason")


@dataclass(frozen=True, slots=True)
class GenerationBoundaryUpgradeApproval(ResearchProtocolUpgradeApproval):
    """Additional explicit approval binding finalized candidate history."""

    completed_generation_boundary_hash: str

    def __post_init__(self) -> None:
        """Keep legacy approval semantics and require an exact boundary."""
        ResearchProtocolUpgradeApproval.__post_init__(self)
        value = self.completed_generation_boundary_hash
        if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
            raise SchemaValidationError("completed generation boundary requires a SHA-256 digest")


def parse_approval(payload: Mapping[str, Any]) -> ResearchProtocolUpgradeApproval:
    """An extra exact boundary field opts into the separately reviewed mode."""
    schema = (GenerationBoundaryUpgradeApproval if "completed_generation_boundary_hash" in payload
              else ResearchProtocolUpgradeApproval)
    return schema.from_dict(payload)


def _signature(store: DiscoveryStore, payload: Mapping[str, Any]) -> str:
    key = _compiler_authentication_key(store.path.parent, create=False)
    domain = _BOUNDARY_DOMAIN if payload.get("version") == 2 else _DOMAIN
    return hmac.new(key, domain + canonical_json(payload).encode(), hashlib.sha256).hexdigest()


def _rows(connection, problem_id: str, table: str):
    return connection.execute(f"SELECT * FROM {table} WHERE problem_id = ?", (problem_id,)).fetchall()


def _ledger_prefix(connection, problem_id: str, *, boundary=False) -> list[dict[str, Any]]:
    prefix = []
    for table, names in (_BOUNDARY_LEDGER_KEYS if boundary else _LEDGER_KEYS).items():
        for row in _rows(connection, problem_id, table):
            item = {
                "table": table, "key": {name: row[name] for name in names},
                "row_hash": canonical_hash(dict(row)),
            }
            if boundary and table == "proposals":
                item["lifecycle"] = {name: row[name] for name in ("status", "rejection_reason", "updated_at")}
            prefix.append(item)
    return sorted(prefix, key=canonical_json)


def _verify_prefix(connection, problem_id: str, prefix, *, boundary_anchor=None) -> None:
    keys = _BOUNDARY_LEDGER_KEYS if boundary_anchor is not None else _LEDGER_KEYS
    for item in prefix:
        table, key = item["table"], item["key"]
        if table not in keys or tuple(key) != keys[table]:
            # Canonical JSON sorts keys: compare sets for compound identities.
            if table not in keys or set(key) != set(keys[table]):
                raise StoreError("protocol upgrade has an invalid historical ledger identity")
        where = " AND ".join(f"{name} = ?" for name in key)
        row = connection.execute(
            f"SELECT * FROM {table} WHERE problem_id = ? AND {where}",
            (problem_id, *key.values()),
        ).fetchone()
        payload = dict(row) if row is not None else None
        if payload is not None and boundary_anchor is not None and table == "proposals":
            _verify_proposal_lifecycle(connection, item, payload, boundary_anchor)
            payload.update(item["lifecycle"])
        if payload is None or canonical_hash(payload) != item["row_hash"]:
            raise ImmutableRecordError("protocol upgrade historical ledger prefix changed")


def _verify_proposal_lifecycle(connection, item, row, anchor):
    """Allow only audited full-HPO status transitions of screened history.

    The signed prefix still binds every original byte, including the original
    status. Only lifecycle columns may advance; scientific proposal bodies,
    negative results, and rejected proposals cannot be rewritten or reopened.
    """
    original = item["lifecycle"]
    status, reason = original["status"], original["rejection_reason"]
    transitions = {
        "screened": {"promoted"},
        "promoted": {"experiment_failed"},
        "experiment_failed": {"promoted"},
    } if status == "screened" else {}
    events = connection.execute(
        "SELECT * FROM audit_events WHERE sequence>? AND entity_kind='proposal' AND entity_id=? AND action='status_changed' ORDER BY sequence",
        (anchor["sequence"], row["proposal_id"]),
    ).fetchall()
    for event in events:
        change = json.loads(event["payload_json"])
        if (change.get("problem_id") != row["problem_id"]
                or change.get("from") != status or change.get("to") not in transitions.get(status, set())):
            raise ImmutableRecordError("protocol upgrade historical proposal has an invalid lifecycle transition")
        status, reason = change["to"], change.get("reason")
        if ((status == "experiment_failed" and (not isinstance(reason, str) or not reason.startswith("full HPO failed: ")))
                or (status != "experiment_failed" and reason is not None)):
            raise ImmutableRecordError("protocol upgrade historical proposal has an invalid lifecycle reason")
    if row["status"] != status or row["rejection_reason"] != reason:
        raise ImmutableRecordError("protocol upgrade historical proposal lifecycle lacks matching audit evidence")
    if not events and row["updated_at"] != original["updated_at"]:
        raise ImmutableRecordError("protocol upgrade historical proposal timestamp changed without a transition")
    if events and row["updated_at"] != json.loads(events[-1]["payload_json"]).get("updated_at"):
        raise ImmutableRecordError("protocol upgrade historical proposal timestamp lacks matching audit evidence")


def _audit_anchor(connection):
    row = connection.execute("SELECT sequence,event_hash FROM audit_events ORDER BY sequence DESC LIMIT 1").fetchone()
    return dict(row) if row is not None else {"sequence": 0, "event_hash": "0" * 64}


def _install_retired_claim_guards(connection, *, verify_only=False, boundary=False):
    """Old controller binaries must also be unable to reclaim retired scopes.

    Persistent SQLite triggers are installed in the publication transaction;
    unlike a Python-only guard they apply to an older already-constructed store.
    No existing claim is rewritten to retire it.
    """
    for operation in ("UPDATE", "DELETE"):
        name = f"discovery_protocol_upgrade_retired_claim_{operation.lower()}"
        if boundary:
            name += "_boundary_v2"
        artifact_id = _BOUNDARY_ARTIFACT_ID if boundary else ARTIFACT_ID
        statement = f"""CREATE TRIGGER {name} BEFORE {operation} ON stage_claims
        WHEN OLD.stage IN ('discovery_run', 'research_generation')
          AND OLD.scope_id NOT LIKE '%@upgrade-%'
          AND EXISTS (SELECT 1 FROM artifacts
            WHERE problem_id=OLD.problem_id AND artifact_kind='{ARTIFACT_KIND}' AND artifact_id='{artifact_id}')
        BEGIN SELECT RAISE(ABORT, 'retired research protocol claim is immutable'); END"""
        existing = connection.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name=?", (name,)).fetchone()
        if existing is None:
            if verify_only:
                raise StoreError("protocol upgrade retired-claim guard is missing")
            connection.execute(statement)
        elif existing["sql"] != statement:
            raise StoreError("protocol upgrade retired-claim guard definition changed")


def _verify_audit_anchor(connection, anchor):
    previous = "0" * 64
    sequence = 0
    for row in connection.execute("SELECT * FROM audit_events WHERE sequence<=? ORDER BY sequence", (anchor["sequence"],)):
        payload = {name: row[name] for name in ("occurred_at", "action", "entity_kind", "entity_id")}
        payload.update(payload=json.loads(row["payload_json"]), previous_hash=previous)
        if row["previous_hash"] != previous or canonical_hash(payload) != row["event_hash"]:
            raise StoreError("protocol upgrade historical audit chain changed")
        previous, sequence = row["event_hash"], row["sequence"]
    if sequence != anchor["sequence"] or previous != anchor["event_hash"]:
        raise StoreError("protocol upgrade historical audit anchor changed")


def load_transition(store: DiscoveryStore, problem_id: str, *, connection=None):
    """Authenticate the sole transition and every preserved historical row."""
    if connection is None:
        with store._connection() as owned:
            return load_transition(store, problem_id, connection=owned)
    rows = connection.execute(
        "SELECT artifact_id,content_hash,payload_json FROM artifacts WHERE problem_id=? AND artifact_kind=?",
        (problem_id, ARTIFACT_KIND),
    ).fetchall()
    if not rows:
        return None
    if len(rows) != 1 or rows[0]["artifact_id"] not in {ARTIFACT_ID, _BOUNDARY_ARTIFACT_ID}:
        raise StoreError("protocol upgrade requires exactly one recognized transition")
    row = rows[0]
    receipt = dict(store._verified_mapping(row, "research protocol upgrade"))
    authenticator = receipt.pop("authenticator", None)
    if not isinstance(authenticator, str) or not hmac.compare_digest(authenticator, _signature(store, receipt)):
        raise StoreError("research protocol upgrade signature does not authenticate")
    boundary = row["artifact_id"] == _BOUNDARY_ARTIFACT_ID
    if receipt.get("version") != (2 if boundary else 1) or receipt.get("problem_id") != problem_id:
        raise StoreError("research protocol upgrade has the wrong identity")
    _verify_audit_anchor(connection, receipt["preserved_audit_anchor"])
    if boundary:
        _verify_audit_anchor(connection, _audit_anchor(connection))
    _verify_prefix(connection, problem_id, receipt["preserved_ledger_prefix"],
                   boundary_anchor=receipt["preserved_audit_anchor"] if boundary else None)
    _install_retired_claim_guards(connection, verify_only=True, boundary=boundary)
    return {**receipt, "authenticator": authenticator}


def _eligibility(controller, connection, approval: ResearchProtocolUpgradeApproval):
    store, problem_id = controller.store, controller.problem.problem_id
    boundary = isinstance(approval, GenerationBoundaryUpgradeApproval)
    store._assert_selection_open(connection, problem_id)
    if store.path.parent != controller.workspace_root or not controller._uses_persisted_budget:
        raise StoreError("protocol upgrade requires the workspace's persistent store and budget")
    current = controller._run_input_payload()
    old = {**current, "research_protocol_fingerprint": approval.old_protocol_fingerprint}
    if (
        current["research_protocol_fingerprint"] != approval.new_protocol_fingerprint
        or canonical_hash(current) != approval.new_run_input_hash
        or canonical_hash(old) != approval.old_run_input_hash
    ):
        raise ImmutableRecordError("protocol upgrade does not bind unchanged run inputs and exact protocols")
    stages = _rows(connection, problem_id, "stage_claims")
    original = next((row for row in stages if row["stage"] == "discovery_run" and row["scope_id"] == "controller"), None)
    if original is None or original["state"] != "failed" or original["input_hash"] != approval.old_run_input_hash:
        raise ImmutableRecordError("protocol upgrade requires the exact original failed run claim")
    if any(row["state"] == "running" for row in stages):
        raise StoreError("protocol upgrade rejects active or unreconciled stage claims")
    if any(row["stage"] == "discovery_run" and row["state"] == "completed" for row in stages):
        raise StoreError("protocol upgrade rejects a completed run")
    if connection.execute("SELECT 1 FROM artifacts WHERE problem_id=? AND artifact_kind IN ('termination','selection_manifest')", (problem_id,)).fetchone():
        raise StoreError("protocol upgrade rejects a terminal run")
    summary_path = controller.state_root / "run_summary.json"
    if summary_path.exists() or summary_path.is_symlink():
        raise StoreError("protocol upgrade rejects an existing run summary")
    for table in ("recipes", "gate_results"):
        if not boundary and connection.execute(f"SELECT 1 FROM {table} WHERE problem_id=? AND recipe_id!='baseline'", (problem_id,)).fetchone():
            raise StoreError("protocol upgrade is restricted to pre-recipe campaigns")
    if _rows(connection, problem_id, "final_confirmations"):
        raise StoreError("protocol upgrade rejects any prior confirmation")
    for row in _rows(connection, problem_id, "experiments"):
        envelope = store._verified_mapping(row, "baseline verification result")
        result = envelope.get("result", {})
        phases = {"baseline_verification", "micro_hpo"} if boundary else {"baseline_verification"}
        if envelope.get("phase") not in phases or not isinstance(result, dict):
            raise StoreError("protocol upgrade requires an authenticated baseline verification envelope")
        if ((not boundary and row["recipe_id"] != "baseline") or row["phase"] != envelope.get("phase")
                or result.get("split_purpose") != "exploration_validation"
                or result.get("split_name") not in controller.problem.validation_policy.exploration_split_names):
            raise StoreError("protocol upgrade permits baseline verification only, not candidate or confirmation experiments")
    budget_row = connection.execute(
        "SELECT content_hash,payload_json FROM budget_snapshots WHERE problem_id=? ORDER BY created_at DESC,rowid DESC LIMIT 1",
        (problem_id,),
    ).fetchone()
    if budget_row is None:
        raise StoreError("protocol upgrade requires an immutable budget snapshot")
    budget = dict(store._verified_mapping(budget_row, "protocol upgrade budget"))
    if canonical_hash(budget) != approval.budget_snapshot_hash or canonical_hash(controller.budget.snapshot()) != approval.budget_snapshot_hash:
        raise ImmutableRecordError("protocol upgrade budget snapshot changed or was reset")
    terminal = {"completed", "failed", "cancelled", "consumed", "released"}
    for allocation in budget["allocations"]:
        if allocation["state"] in terminal and allocation["accounting_state"] in {"consumed", "released"}:
            continue
        if not boundary or not _is_unsubmitted_family_plan(store, connection, problem_id, allocation):
            raise StoreError("protocol upgrade rejects unsettled budget allocations")
    attempts = []
    for row in _rows(connection, problem_id, "artifacts"):
        if row["artifact_kind"] == "research_call_attempt":
            attempt = store._verified_mapping(row, "research attempt")
            audit_row = connection.execute(
                "SELECT content_hash,payload_json FROM artifacts WHERE problem_id=? AND artifact_kind='prompt_audit' AND artifact_id=?",
                (problem_id, attempt["attempt_id"]),
            ).fetchone()
            if audit_row is None:
                raise StoreError("protocol upgrade rejects an unsettled issued research call")
            store._verified_mapping(audit_row, "settled research audit")
            attempts.append(attempt)
    completed = sorted(
        int(row["artifact_id"]) for row in _rows(connection, problem_id, "artifacts")
        if row["artifact_kind"] == "research_generation"
    )
    if completed != list(range(len(completed))):
        raise StoreError("protocol upgrade requires a contiguous completed-generation prefix")
    for generation in completed:
        claim = next((row for row in stages if row["stage"] == "research_generation" and row["scope_id"] == str(generation)), None)
        raw = connection.execute(
            "SELECT content_hash,payload_json FROM artifacts WHERE problem_id=? AND artifact_kind='research_generation' AND artifact_id=?",
            (problem_id, str(generation)),
        ).fetchone()
        packet = connection.execute("SELECT 1 FROM generation_summaries WHERE problem_id=? AND generation_number=?", (problem_id, generation)).fetchone()
        if claim is None or claim["state"] != "completed" or claim["output_hash"] != raw["content_hash"] or packet is None:
            raise StoreError("protocol upgrade lacks authenticated completed-generation lineage")
    unfinished = next((row for row in stages if row["stage"] == "research_generation" and row["scope_id"] == str(len(completed))), None)
    if unfinished is None or unfinished["state"] != "failed":
        raise StoreError("protocol upgrade requires a failed unfinished research generation")
    if boundary:
        _validate_completed_boundary(controller, connection, completed, stages)
    prefix = _ledger_prefix(connection, problem_id, boundary=boundary)
    anchor = _audit_anchor(connection)
    if boundary and approval.completed_generation_boundary_hash != canonical_hash({"ledger": prefix, "audit": anchor}):
        raise ImmutableRecordError("completed generation boundary changed after approval")
    return {
        "next_generation": len(completed), "preserved_ledger_prefix": prefix,
        "preserved_audit_anchor": anchor,
        "original_run_claim_hash": canonical_hash(dict(original)),
        "completed_generation_scopes": [{
            "generation": n, "scope_id": str(n),
            "input_hash": next(row["input_hash"] for row in stages if row["stage"] == "research_generation" and row["scope_id"] == str(n)),
        } for n in completed],
        "issued_research_attempt_ids": sorted(item["attempt_id"] for item in attempts),
    }


def _is_unsubmitted_family_plan(store, connection, problem_id, allocation):
    """Recognize an unchanged, unreserved plan, never a submitted allocation."""
    if (allocation["state"] != "proposed" or allocation["accounting_state"] != "proposed"
            or allocation.get("parent_id") is not None or allocation.get("outcome") is not None
            or any(allocation.get("actual", {}).values())):
        return False
    metadata = allocation.get("metadata", {})
    number, recipe = metadata.get("generation_number"), metadata.get("recipe_id")
    if isinstance(number, bool) or not isinstance(number, int) or number < 0 or not isinstance(recipe, str):
        return False
    if (allocation["allocation_id"] != f"planned-family-{number}-{recipe}"
            or allocation["category_path"] != f"full_hpo/planned/generation-{number}/{recipe}"):
        return False
    row = connection.execute(
        "SELECT content_hash,payload_json FROM artifacts WHERE problem_id=? AND artifact_kind='budget_reallocation' AND artifact_id=?",
        (problem_id, f"generation-{number}"),
    ).fetchone()
    if row is None:
        return False
    plan = store._verified_mapping(row, "unsubmitted generation budget plan")
    return (
        allocation["allocation_id"] in plan.get("planned_allocation_ids", ())
        and recipe in plan.get("selected_recipe_ids", ())
        and metadata == {"generation_number": number, "recipe_id": recipe,
                         "decision_hash": plan.get("decision_hash"), "selected": True}
    )


def _validate_completed_boundary(controller, connection, completed, stages):
    """Permit only fully finalized exploration history before any full HPO."""
    store, problem_id = controller.store, controller.problem.problem_id
    if not completed:
        raise StoreError("generation-boundary upgrade requires a completed generation")
    forbidden = ("full_hpo", "confirmation", "baseline_confirmation", "final_evaluation")
    if any(row["stage"].startswith(forbidden) for row in stages):
        raise StoreError("generation-boundary upgrade rejects post-discovery stage claims")
    if any(row["artifact_kind"].startswith(forbidden) for row in _rows(connection, problem_id, "artifacts")):
        raise StoreError("generation-boundary upgrade rejects post-discovery artifacts")
    if connection.execute(
        "SELECT 1 FROM promotions WHERE problem_id=? AND promotion_id='final-discovery-portfolio'", (problem_id,),
    ).fetchone():
        raise StoreError("generation-boundary upgrade rejects a frozen final portfolio")
    packets = _rows(connection, problem_id, "generation_summaries")
    if sorted(row["generation_number"] for row in packets) != completed:
        raise StoreError("generation-boundary upgrade requires exactly the finalized packet prefix")
    packet_results = {}
    packet_statuses = {}
    for row in packets:
        packet = store._verified_mapping(row, "completed-generation packet")
        packet_statuses.update(packet.get("proposal_statuses", {}))
        number = row["generation_number"]
        raw = connection.execute(
            "SELECT content_hash,payload_json FROM artifacts WHERE problem_id=? AND artifact_kind='generation_finalization' AND artifact_id=?",
            (problem_id, str(number)),
        ).fetchone()
        promotion = connection.execute(
            "SELECT content_hash,payload_json FROM promotions WHERE problem_id=? AND promotion_id=?",
            (problem_id, f"generation-{number}"),
        ).fetchone()
        claim = next((item for item in stages if item["stage"] == "generation_finalization" and item["scope_id"] == str(number)), None)
        if raw is None or promotion is None or claim is None or claim["state"] != "completed":
            raise StoreError("generation-boundary upgrade requires completed finalization and promotion lineage")
        manifest = store._verified_mapping(raw, "generation finalization")
        promotion_payload = store._verified_mapping(promotion, "generation promotion")
        if (manifest.get("packet_hash") != row["content_hash"]
                or manifest.get("promotion_hash") != promotion["content_hash"]
                or claim["output_hash"] != raw["content_hash"]):
            raise ImmutableRecordError("generation-boundary finalization differs from its immutable packet")
        controller._verify_generation_finalization(number, packet, promotion_payload, manifest)
        for result in packet.get("experiment_results", ()):
            identity, digest = result["experiment_id"], canonical_hash(result)
            if identity in packet_results and packet_results[identity] != digest:
                raise ImmutableRecordError("generation-boundary packets disagree on prior measurements")
            packet_results[identity] = digest
    experiments = _rows(connection, problem_id, "experiments")
    micro_ids = set()
    for row in experiments:
        if row["phase"] != "micro_hpo":
            continue
        envelope = store._verified_mapping(row, "completed micro-HPO result")
        micro_ids.add(row["experiment_id"])
        if packet_results.get(row["experiment_id"]) != canonical_hash(envelope["result"]):
            raise ImmutableRecordError("generation-boundary packet does not retain an exact micro-HPO result")
    if set(packet_results) != micro_ids:
        raise ImmutableRecordError("generation-boundary packet contains unbound experiment results")
    proposals = {row["proposal_id"]: row for row in _rows(connection, problem_id, "proposals")}
    closed_statuses = {"screened", "rejected", "gate_failed", "experiment_failed"}
    if any(row["generation_number"] not in completed or row["status"] not in closed_statuses for row in proposals.values()):
        raise StoreError("generation-boundary upgrade rejects unfinished or promoted proposals")
    if packet_statuses != {identity: row["status"] for identity, row in proposals.items()}:
        raise ImmutableRecordError("generation-boundary packet does not retain every proposal outcome")
    for row in _rows(connection, problem_id, "recipes"):
        if row["recipe_id"] == "baseline":
            continue
        proposal = proposals.get(row["proposal_id"])
        if proposal is None:
            raise StoreError("generation-boundary recipe lacks finalized proposal lineage")
        if proposal["status"] == "screened":
            claim = next((item for item in stages if item["stage"] == "micro_hpo" and item["scope_id"] == row["recipe_id"]), None)
            raw = connection.execute(
                "SELECT content_hash,payload_json FROM artifacts WHERE problem_id=? AND artifact_kind='micro_hpo' AND artifact_id=?",
                (problem_id, row["recipe_id"]),
            ).fetchone()
            if raw is None or claim is None or claim["state"] != "completed" or claim["output_hash"] != raw["content_hash"]:
                raise StoreError("generation-boundary screened recipe lacks completed micro-HPO lineage")
            store._verified_mapping(raw, "completed micro-HPO state")


def plan_upgrade(controller, old_protocol_fingerprint: str, reason: str, *, completed_generation_boundary=False):
    """Return exact approval fields without calling providers or writing state."""
    current = controller._run_input_payload()
    budget = controller.store.get_latest_budget_snapshot(controller.problem.problem_id)
    if budget is None:
        raise StoreError("protocol upgrade requires existing persisted budget state")
    fields = {
        "old_protocol_fingerprint": old_protocol_fingerprint,
        "new_protocol_fingerprint": current["research_protocol_fingerprint"],
        "old_run_input_hash": canonical_hash({**current, "research_protocol_fingerprint": old_protocol_fingerprint}),
        "new_run_input_hash": canonical_hash(current), "budget_snapshot_hash": canonical_hash(budget), "reason": reason,
    }
    with controller.store._connection() as connection:
        if completed_generation_boundary:
            fields["completed_generation_boundary_hash"] = canonical_hash({
                "ledger": _ledger_prefix(connection, controller.problem.problem_id, boundary=True),
                "audit": _audit_anchor(connection),
            })
        approval = parse_approval(fields)
        _eligibility(controller, connection, approval)
    return approval


def register_upgrade(controller, approval: ResearchProtocolUpgradeApproval):
    """Atomically append one signed transition; exact approval replay is a no-op."""
    store, problem_id = controller.store, controller.problem.problem_id
    if not store.verify_audit_chain():
        raise StoreError("protocol upgrade audit chain does not authenticate")
    existing = load_transition(store, problem_id)
    if existing is not None:
        if existing["approval"] != approval.to_dict() or canonical_hash(controller._run_input_payload()) != approval.new_run_input_hash:
            raise ImmutableRecordError("a different research protocol transition is already approved")
        return existing
    # Authenticate issued-call accounting before taking the store write lock.
    # Publication rechecks the complete row prefix, so a concurrent state change
    # cannot race this cache validation into an inconsistent transition.
    with store._connection() as connection:
        eligibility = _eligibility(controller, connection, approval)
    if controller._research_call_cache is not None:
        for allocation in controller.budget.snapshot()["allocations"]:
            scope = allocation.get("metadata", {}).get("research_scope")
            if scope is None:
                continue
            usage = controller._research_call_cache.allocation_usage(scope, allocation["allocation_id"])
            if usage is None or any(allocation["actual"].get(name) != amount for name, amount in usage.items()
                                    if name in allocation["estimate"]):
                raise StoreError("protocol upgrade research usage is not fully settled in its budget")
    with store._transaction() as connection:
        concurrent = load_transition(store, problem_id, connection=connection)
        if concurrent is not None:
            if concurrent["approval"] != approval.to_dict():
                raise ImmutableRecordError("a different research protocol transition is already approved")
            return concurrent
        if _eligibility(controller, connection, approval) != eligibility:
            raise StoreError("protocol upgrade eligibility changed before atomic publication")
        boundary = isinstance(approval, GenerationBoundaryUpgradeApproval)
        _install_retired_claim_guards(connection, boundary=boundary)
        transition_id = canonical_hash({"approval": approval, "eligibility": eligibility})
        receipt = {
            "version": 2 if boundary else 1, "problem_id": problem_id, "approval": approval.to_dict(),
            "transition_id": transition_id, "run_scope_id": f"controller@upgrade-{transition_id}",
            "research_scope_suffix": f"@upgrade-{transition_id}", **eligibility,
        }
        receipt["authenticator"] = _signature(store, receipt)
        _assert_selection_payload(receipt, "research protocol upgrade authority")
        payload_json, content_hash = canonical_json(receipt), canonical_hash(receipt)
        connection.execute(
            "INSERT INTO artifacts(problem_id,artifact_kind,artifact_id,content_hash,payload_json,selection_eligible,created_at) VALUES(?,?,?,?,?,0,?)",
            (problem_id, ARTIFACT_KIND, _BOUNDARY_ARTIFACT_ID if boundary else ARTIFACT_ID,
             content_hash, payload_json, store._now()),
        )
        store._audit(
            connection, "operator_protocol_upgrade", ARTIFACT_KIND, transition_id,
            {"content_hash": content_hash, "approval_hash": approval.canonical_fingerprint},
        )
        return receipt


def guard_claim(store, connection, problem_id: str, stage: str, scope_id: str, input_hash: str):
    """Prevent an old run scope from reopening after the explicit transition."""
    if stage != "discovery_run":
        return
    receipt = load_transition(store, problem_id, connection=connection)
    from .execution_revision_store import load as load_execution_revision
    execution_revision = load_execution_revision(store, problem_id, connection=connection)
    if execution_revision is not None:
        if receipt is not None and execution_revision["original_run_scope"] != receipt["run_scope_id"]:
            raise ImmutableRecordError("execution revision changed its research protocol ancestry")
        # The independently authenticated execution-revision guard owns the
        # successor run scope. All research-generation scopes remain unchanged.
        return
    if receipt is not None and (scope_id != receipt["run_scope_id"] or input_hash != receipt["approval"]["new_run_input_hash"]):
        raise ImmutableRecordError("research protocol upgrade requires its new authorized run scope")
