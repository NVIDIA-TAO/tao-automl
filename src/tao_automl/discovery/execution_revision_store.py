# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Append-only operator execution authority at a stopped full-HPO boundary."""
import hashlib
import hmac

from .compiler import _compiler_authentication_key
from .execution_revision import ExecutionRevisionPolicy
from .protocol_upgrade import _audit_anchor, _verify_audit_anchor
from .schema import canonical_hash, canonical_json
from .store import (ImmutableRecordError, StoreError, _assert_no_credentials,
                    _assert_selection_payload, _pre_final_recipe_contract_payload)

# Controller/store authority, not a generated-code API.
# pylint: disable=protected-access
KIND = "operator_execution_revision"
IDENTITY = "full-hpo-v1"
SUCCESSOR_PREFIX = "full-hpo-v2-"
DOMAIN = b"tao-discovery-execution-revision-v1\0"


def _check_payload(value):
    """Apply the existing typed-recipe structural split exception, not a blanket bypass."""
    _assert_no_credentials(value, "operator execution revision")
    policy = ExecutionRevisionPolicy.from_dict(value["policy"])
    projected = {**value, "policy": {**policy.to_dict(), "routes": [
        {**route.to_dict(), "original": _pre_final_recipe_contract_payload(route.original.to_dict()),
         "revised": _pre_final_recipe_contract_payload(route.revised.to_dict())}
        for route in policy.routes]}}
    if policy.repair is not None:
        projected["policy"]["repair"] = {**policy.repair.to_dict(), "targets": [
            {**target.to_dict(), **({"completed_fit": {**target.completed_fit.to_dict(),
                                                       "runtime_bundle": _pre_final_recipe_contract_payload(target.completed_fit.runtime_bundle.to_dict())}}
                                    if target.completed_fit is not None else {})} for target in policy.repair.targets]}
        # Authentication retains an exact second copy of each target. Apply
        # the same typed structural projection only after proving equality;
        # never exempt arbitrary repair evidence or test observations.
        originals = {target.recipe_id: target.to_dict() for target in policy.repair.targets}
        safe_targets = {target["recipe_id"]: target for target in projected["policy"]["repair"]["targets"]}
        if "repair_evidence" in value:
            projected["repair_evidence"] = {}
            for name, record in value["repair_evidence"].items():
                if name not in originals or record.get("target") != originals[name]:
                    raise StoreError("execution repair evidence differs from its exact approved target")
                projected["repair_evidence"][name] = {**record, "target": safe_targets[name]}
    _assert_selection_payload(projected, "operator execution revision")


def _signature(store, payload):
    key = _compiler_authentication_key(store.path.parent, create=False)
    return hmac.new(key, DOMAIN + canonical_json(payload).encode(), hashlib.sha256).hexdigest()


def _guards(connection, *, verify_only=False, upgrade=False):
    # SQL guards protect against an older binary that knows nothing about this
    # feature. They never rewrite historical run claims or optimizer journals.
    for operation in ("INSERT", "UPDATE", "DELETE"):
        alias = "OLD" if operation == "DELETE" else "NEW"
        name = "discovery_execution_revision_run_" + operation.lower()
        statement = f"""CREATE TRIGGER {name} BEFORE {operation} ON stage_claims
        WHEN {alias}.stage='discovery_run' AND EXISTS (
          SELECT 1 FROM artifacts WHERE problem_id={alias}.problem_id
          AND artifact_kind='{KIND}' AND artifact_id='{IDENTITY}'
          AND ({alias}.scope_id!=json_extract(payload_json,'$.run_scope_id')
            OR {alias}.input_hash!=json_extract(payload_json,'$.run_input_hash')))
        BEGIN SELECT RAISE(ABORT, 'retired execution contract cannot reclaim the workflow'); END"""
        successor_statement = f"""CREATE TRIGGER {name} BEFORE {operation} ON stage_claims
        WHEN {alias}.stage='discovery_run' AND EXISTS (
          SELECT 1 FROM artifacts AS authority WHERE authority.problem_id={alias}.problem_id
          AND authority.artifact_kind='{KIND}' AND authority.rowid=(
            SELECT MAX(latest.rowid) FROM artifacts AS latest
            WHERE latest.problem_id={alias}.problem_id AND latest.artifact_kind='{KIND}')
          AND ({alias}.scope_id!=json_extract(authority.payload_json,'$.run_scope_id')
            OR {alias}.input_hash!=json_extract(authority.payload_json,'$.run_input_hash')))
        BEGIN SELECT RAISE(ABORT, 'retired execution contract cannot reclaim the workflow'); END"""
        row = connection.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name=?", (name,)).fetchone()
        if row is None:
            if verify_only:
                raise StoreError("execution revision run guard is absent")
            connection.execute(successor_statement if upgrade else statement)
        elif row["sql"] == successor_statement:
            continue
        elif row["sql"] == statement:
            if upgrade:
                if verify_only:
                    raise StoreError("successor execution revision requires its upgraded run guard")
                # Only replace the exact known legacy guard, in the same
                # transaction that appends successor authority. No run row or
                # historical approval is rewritten by this schema transition.
                connection.execute("DROP TRIGGER " + name)
                connection.execute(successor_statement)
        else:
            raise StoreError("execution revision run guard changed")


def _verification(store, connection, problem_id, route):
    """Bind complete gate passes and their paid allocation, not a Boolean claim."""
    row = connection.execute("SELECT content_hash,payload_json FROM artifacts WHERE problem_id=? AND artifact_kind='execution_revision_verification' AND artifact_id=?",
                             (problem_id, route.revised.recipe_id)).fetchone()
    if row is None or row["content_hash"] != route.verification_record_hash:
        raise StoreError("execution revision lacks its exact completed feasibility evidence")
    record = store._verified_mapping(row, "execution revision verification")
    report, resources = record.get("gate_results", {}), record.get("resource_receipts", {})
    if (
        record.get("bundle_hash") != route.revised.content_hash
        or record.get("adapter_fingerprint") != route.adapter_fingerprint
        or record.get("eligible") is not True
    ):
        raise StoreError("execution revision feasibility evidence is incomplete")
    if (
        report.get("eligible") is not True
        or report.get("bundle_hash") != route.revised.content_hash
        or report.get("recipe_id") != route.revised.recipe_id
        or resources.get("report_hash") != canonical_hash(report)
    ):
        raise StoreError("execution revision feasibility evidence is incomplete")
    results = report.get("results", ())
    required = {"adapter_source_binding", "user_constraint_validation", "immutable_split_metric_validation",
                "source_patch_application", "holdout_namespace_isolation", "secret_scanning", "output_path_isolation",
                "formatting", "static_analysis", "one_batch_smoke_execution", "imports", "configuration_resolution",
                "model_construction", "dataset_loader_construction", "one_batch_forward", "finite_loss",
                "backward_pass", "optimizer_step", "checkpoint_save", "checkpoint_reload", "full_state_resume",
                "scheduler_horizon_preserved", "checkpoint_artifact_integrity", "resource_memory_preflight",
                "evaluation_metric_parsing", "evaluator_parity"}
    passed = {result.get("name") for result in results
              if result.get("status") == "passed" and result.get("required") is True}
    if (required - passed or len(results) != len({result.get("name") for result in results})
            or any(result.get("required") and result.get("status") not in {"passed", "not_applicable"}
                   for result in results)):
        raise StoreError("execution revision lacks required static/runtime feasibility passes")
    # The verification artifact must identify settled controller accounting.
    # Complete GPU/native proofs may use a parent with several child commands;
    # every charge remains in the unchanged budget ledger.
    allocation_id = resources.get("allocation_id")
    if not isinstance(allocation_id, str) or not allocation_id:
        raise StoreError("execution revision verification lacks its charged allocation")
    budgets = connection.execute("SELECT content_hash,payload_json FROM budget_snapshots WHERE problem_id=? ORDER BY rowid DESC LIMIT 1", (problem_id,)).fetchone()
    if budgets is None:
        raise StoreError("execution revision verification has no persisted accounting")
    budget = store._verified_mapping(budgets, "execution revision verification accounting")
    allocations = [item for item in budget["allocations"] if item["allocation_id"] == allocation_id]
    if (len(allocations) != 1 or allocations[0].get("outcome") != "completed"
            or allocations[0].get("accounting_state") not in {"consumed", "released"}):
        raise StoreError("execution revision verification allocation is not settled")
    return row["content_hash"]


def _unmeasured_terminal_predecessor(store, connection, problem_id, predecessor, claim):
    """Allow only an exact completed, unsealed run with no measured HPO winners."""
    prior = ExecutionRevisionPolicy.from_dict(predecessor["policy"])
    identity = ("final@execution-revision-" + predecessor["revision"]
                if prior.repair is not None and prior.repair.evaluation_only else "final")
    row = connection.execute("SELECT content_hash,payload_json FROM artifacts WHERE problem_id=? "
                             "AND artifact_kind='termination' AND artifact_id=?", (problem_id, identity)).fetchone()
    if row is None or row["content_hash"] != claim["output_hash"]:
        raise StoreError("evaluation-only successor lacks the exact committed predecessor summary")
    summary = store._verified_mapping(row, "terminal evaluation predecessor")
    if (
        summary.get("problem_id") != problem_id
        or summary.get("selection_manifest_hash") is not None
    ):
        raise StoreError("evaluation-only successor cannot reopen scientific selection or measured winners")
    if (
        summary.get("full_hpo_recipe_ids")
        or summary.get("confirmed_recipe_ids")
        or summary.get("final_evaluation_ids")
        or not summary.get("promoted_recipe_ids")
    ):
        raise StoreError("evaluation-only successor cannot reopen scientific selection or measured winners")
    return row["content_hash"]


def load(store, problem_id, *, connection=None):
    """Authenticate and return the latest append-only execution revision."""
    if connection is None:
        with store._connection() as owned:
            return load(store, problem_id, connection=owned)
    rows = connection.execute("SELECT artifact_id,content_hash,payload_json FROM artifacts WHERE problem_id=? AND artifact_kind=? ORDER BY rowid",
                              (problem_id, KIND)).fetchall()
    if not rows:
        return None
    if len(rows) > 64:
        raise StoreError("execution revision successor chain exceeds its finite bound")
    previous = None
    for row in rows:
        value = dict(store._verified_mapping(row, "operator execution revision"))
        signature = value.pop("authenticator", None)
        if not isinstance(signature, str) or not hmac.compare_digest(signature, _signature(store, value)):
            raise StoreError("execution revision authentication failed")
        policy = ExecutionRevisionPolicy.from_dict(value["policy"])
        _check_payload(value)
        if (value["problem_id"] != problem_id or value["revision"] != policy.canonical_fingerprint
                or value["run_input_hash"] != canonical_hash({"original": policy.run_input_hash, "revision": value["revision"]})
                or value["run_scope_id"] != value["original_run_scope"] + "@execution-revision-" + value["revision"]):
            raise StoreError("execution revision run identity changed")
        if previous is None:
            if row["artifact_id"] != IDENTITY or value.get("version") != 1 or policy.repair is not None:
                raise StoreError("execution revision chain lacks its original approval")
        else:
            if (
                row["artifact_id"] != SUCCESSOR_PREFIX + value["revision"]
                or value.get("version") != 2
                or policy.repair is None
                or policy.repair.predecessor_revision != previous["revision"]
            ):
                raise StoreError("execution revision successor changed its preserved lineage")
            if (
                value.get("predecessor_hash") != canonical_hash(previous)
                or value["original_run_scope"] != previous["original_run_scope"]
                or policy.run_input_hash != previous["policy"]["run_input_hash"]
                or value["portfolio_hash"] != previous["portfolio_hash"]
            ):
                raise StoreError("execution revision successor changed its preserved lineage")
            evidence = value.get("repair_evidence", {})
            if set(evidence) != {target.recipe_id for target in policy.repair.targets}:
                raise StoreError("execution revision successor lacks exact repair evidence")
            for target in policy.repair.targets:
                if (evidence[target.recipe_id].get("target") != target.to_dict()
                        or evidence[target.recipe_id].get("predecessor_revision") != previous["revision"]):
                    raise StoreError("execution revision successor repair evidence changed")
            if "predecessor_terminal_summary_hash" in value:
                claim = connection.execute("SELECT * FROM stage_claims WHERE problem_id=? "
                                           "AND stage='discovery_run' AND scope_id=?", (problem_id, previous["run_scope_id"])).fetchone()
                if (not policy.repair.evaluation_only or claim is None or claim["state"] != "completed"
                        or _unmeasured_terminal_predecessor(store, connection, problem_id, previous, claim)
                        != value["predecessor_terminal_summary_hash"]):
                    raise StoreError("evaluation-only successor changed its terminal predecessor")
        _verify_audit_anchor(connection, value["preserved_audit_anchor"])
        for route in policy.routes:
            if _verification(store, connection, problem_id, route) != value["verification_records"][route.original.recipe_id]:
                raise StoreError("execution revision verification binding changed")
        previous = {**value, "authenticator": signature}
    _guards(connection, verify_only=True, upgrade=len(rows) > 1)
    return previous


def register(controller, runtime, *, original_scope):
    """Atomically bind an already-verified revision without resetting any state.

    Registration is deliberately restricted to a frozen research portfolio,
    unfinished full HPO, no confirmation, and no live scheduler commands. It
    does not itself cancel jobs, pay for gates, or authorize checkpoint imports.
    """
    store, pid, policy = controller.store, controller.problem.problem_id, runtime.policy
    if (policy.problem_fingerprint != controller.problem.canonical_fingerprint
            or policy.run_input_hash != canonical_hash(controller._run_input_payload())
            or not controller._uses_persisted_budget):
        raise StoreError("execution revision changed original problem/run/budget authority")
    if (controller.config.final_evaluation_enabled
            or controller.adapter.spec.checkpoint_policy.selected_training_metadata_fields):
        raise StoreError("execution revision currently requires fixed-contract confirmation and disabled final evaluation")
    existing = load(store, pid)
    if existing is not None:
        if existing["policy"] == policy.to_dict():
            return existing
        if policy.repair is None or policy.repair.predecessor_revision != existing["revision"]:
            raise ImmutableRecordError("execution revision policy cannot change on resume")
    elif policy.repair is not None:
        raise StoreError("execution repair requires an existing approved predecessor")
    if not store.verify_audit_chain():
        raise StoreError("execution revision requires an intact historical audit chain")
    if controller.scheduler_managed_execution:
        receipt = controller.scheduler_reconciliation_receipt
        if receipt is None or any(job.get("state") not in {"Complete", "Error", "Canceled", "Timeout", "Preempted"}
                                  for job in receipt.observed_state.get("jobs", ())):
            raise StoreError("execution revision requires reconciled terminal scheduler commands")
    # A host can die after publishing immutable approval inputs but before
    # releasing its preparation lease. Recover only expired claims through the
    # normal store API; live owners still fail the checks below. Do not require
    # a manual database edit just to finish that interrupted activation.
    store.reconcile_expired_claims()
    with store._transaction() as connection:
        concurrent = load(store, pid, connection=connection)
        if concurrent is not None:
            if concurrent["policy"] == policy.to_dict():
                return concurrent
            if existing is None or canonical_hash(concurrent) != canonical_hash(existing):
                raise ImmutableRecordError("another execution revision was concurrently approved")
        elif existing is not None:
            raise StoreError("execution revision predecessor disappeared")
        if connection.execute("SELECT COUNT(*) FROM artifacts WHERE problem_id=? AND artifact_kind=?", (pid, KIND)).fetchone()[0] >= 64:
            raise StoreError("execution revision successor chain reached its finite bound")
        store._assert_selection_open(connection, pid)
        claims = connection.execute("SELECT * FROM stage_claims WHERE problem_id=?", (pid,)).fetchall()
        predecessor_scope = existing["run_scope_id"] if existing is not None else original_scope
        predecessor_input = existing["run_input_hash"] if existing is not None else policy.run_input_hash
        old = [row for row in claims if row["stage"] == "discovery_run" and row["scope_id"] == predecessor_scope]
        evaluation_only = policy.repair is not None and policy.repair.evaluation_only
        terminal_summary_hash = None
        if (evaluation_only and existing is not None and len(old) == 1 and old[0]["state"] == "completed"):
            terminal_summary_hash = _unmeasured_terminal_predecessor(store, connection, pid, existing, old[0])
        if (len(old) != 1 or (old[0]["state"] != "failed" and terminal_summary_hash is None)
                or old[0]["input_hash"] != predecessor_input
                or any(row["state"] == "running" for row in claims)):
            raise StoreError("execution revision requires a stopped original controller and reconciled stage leases")
        if any(row["stage"].startswith(("confirmation", "baseline_confirmation", "final_evaluation"))
               or (row["state"] == "completed" and (
                   row["stage"] == "full_hpo" if policy.repair is not None
                   else row["stage"].startswith("full_hpo"))) for row in claims):
            raise StoreError("execution revision cannot reopen completed full HPO or confirmation")
        portfolio = connection.execute("SELECT content_hash,payload_json FROM promotions WHERE problem_id=? AND promotion_id='final-discovery-portfolio'", (pid,)).fetchone()
        if portfolio is None:
            raise StoreError("execution revision requires the existing frozen research portfolio")
        frozen = store._verified_mapping(portfolio, "frozen research portfolio")
        selected = {item["recipe_id"] for item in frozen.get("selected", ())}
        if not selected or set(runtime.routes) != {"baseline", *selected}:
            raise StoreError("execution revision must cover the exact portfolio and matched baseline")
        if existing is not None:
            predecessor_policy = ExecutionRevisionPolicy.from_dict(existing["policy"])
            before = {route.original.recipe_id: route for route in predecessor_policy.routes}
            if (original_scope != existing["original_run_scope"]
                    or portfolio["content_hash"] != existing["portfolio_hash"]
                    or set(before) != set(runtime.routes)
                    or any(route.original != before[name].original
                           or route.configuration_mutations != before[name].configuration_mutations
                           for name, route in runtime.routes.items())):
                raise StoreError("execution repair cannot change the original portfolio or execution configuration delta")
            if evaluation_only and any(route.revised != before[name].revised
                                       or route.adapter_fingerprint != before[name].adapter_fingerprint
                                       for name, route in runtime.routes.items()):
                raise StoreError("completed-fit evaluation recovery cannot change source/configuration/adapter")
        budget_row = connection.execute("SELECT content_hash,payload_json FROM budget_snapshots WHERE problem_id=? ORDER BY rowid DESC LIMIT 1", (pid,)).fetchone()
        if budget_row is None or canonical_hash(store._verified_mapping(budget_row, "execution revision budget")) != policy.budget_snapshot_hash:
            raise StoreError("execution revision budget snapshot changed; no charges may be reset")
        budget = store._verified_mapping(budget_row, "execution revision budget")
        if any(item.get("outcome") is None and item.get("state") in {"submitted", "pending", "running"}
               for item in budget["allocations"]):
            raise StoreError("execution revision requires settlement of every submitted original reservation")
        verification = {}
        for name, route in runtime.routes.items():
            if name != "baseline":
                original = connection.execute("SELECT content_hash FROM recipes WHERE problem_id=? AND recipe_id=?", (pid, name)).fetchone()
                if original is None or original["content_hash"] != route.original.content_hash:
                    raise StoreError("execution revision original recipe differs from the ledger")
            verification[name] = _verification(store, connection, pid, route)
        repair_evidence = {}
        if policy.repair is not None:
            from .execution_repair import authenticate_target
            for target in policy.repair.targets:
                components = [target.recipe_id, "full_hpo"]
                if predecessor_policy.repair is not None:
                    components.extend(("execution-revisions", existing["revision"]))
                components.extend((target.algorithm, "discovery_trial_journal.json"))
                repair_evidence[target.recipe_id] = authenticate_target(
                    controller, runtime.routes[target.recipe_id].original, target,
                    journal_path=controller.bridge.workspace_root.joinpath(*components),
                    predecessor_revision=existing["revision"],
                    maximum_trials=1 if predecessor_policy.repair is not None else controller.config.full_hpo_trials)
        value = {"version": 2 if existing is not None else 1, "problem_id": pid, "policy": policy.to_dict(),
                 "revision": runtime.revision, "original_run_scope": original_scope,
                 "run_scope_id": original_scope + "@execution-revision-" + runtime.revision,
                 "run_input_hash": canonical_hash({"original": policy.run_input_hash, "revision": runtime.revision}),
                 "preserved_audit_anchor": _audit_anchor(connection), "verification_records": verification,
                 "portfolio_hash": portfolio["content_hash"]}
        if existing is not None:
            value.update(predecessor_hash=canonical_hash(existing), repair_evidence=repair_evidence)
        if terminal_summary_hash is not None:
            value["predecessor_terminal_summary_hash"] = terminal_summary_hash
        _check_payload(value)
        value["authenticator"] = _signature(store, value)
        _guards(connection, upgrade=existing is not None)
        identity = SUCCESSOR_PREFIX + runtime.revision if existing is not None else IDENTITY
        connection.execute("INSERT INTO artifacts(problem_id,artifact_kind,artifact_id,content_hash,payload_json,selection_eligible,created_at) VALUES(?,?,?,?,?,0,?)",
                           (pid, KIND, identity, canonical_hash(value), canonical_json(value), store._now()))
        store._audit(connection, "operator_execution_revision", KIND, runtime.revision,
                     {"content_hash": canonical_hash(value), "original_run_scope": original_scope})
        return value


def guard_claim(store, connection, problem_id, stage, scope_id, input_hash):
    """Reject controller claims outside the authorized execution revision."""
    if stage != "discovery_run":
        return
    record = load(store, problem_id, connection=connection)
    if record is not None and (scope_id != record["run_scope_id"] or input_hash != record["run_input_hash"]):
        raise ImmutableRecordError("execution revision requires its exact authorized run scope")
