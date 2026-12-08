# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit, append-only operator reopen of an infrastructure-failed confirmation.

A confirmation fit that the scheduler interrupted before today's classifiers
existed can be persisted as a terminal scientific failure. This module lets an
operator name that exact failure and continue it from its latest-progress
checkpoint under a new, separately charged reservation.

Nothing is deleted, refunded or rewritten. The failed experiment row, its
completed stage claim, its scheduler receipt and its budget settlement stay.
The authenticated failed outcome receipt is archived by rename, never removed.
The reopened scope receives a new experiment and stage identity
(``<experiment>-reopen-<n>``); the failed row is hidden only from queries that
read the scientific record, so it cannot be averaged with its replacement.

Evidence is revalidated with the current classifiers against the controller's
command ledger. A genuine training failure, a proven memory violation, a
missing/incompatible checkpoint or any changed identity is refused.
"""
from dataclasses import dataclass, field
import hashlib
import hmac
import os
from pathlib import Path
import re

from .compiler import _compiler_authentication_key
from .schema import SchemaValidationError, StrictSchema, canonical_hash, canonical_json
from .store import StoreError, _assert_selection_payload

# Dedicated controller/store/evaluator authority, never a generated-recipe API.
# pylint: disable=protected-access
KIND = "operator_confirmation_retry"
POLICY_KIND = "operator_confirmation_retry_policy"
REFUSAL_KIND = "operator_confirmation_retry_refusal"
DEFERRAL_KIND = "operator_confirmation_retry_deferral"
MAX_DEFERRALS = 3
DOMAIN = b"tao-discovery-operator-confirmation-retry-v1\0"
CLASSIFICATIONS = ("HostDeadline", "TrainingNodeFailure")
EVIDENCE = "operator_confirmation_retry_sha256"
REOPEN_SUFFIX = "-reopen-"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_IDENTIFIER = re.compile(r"confirmation-[A-Za-z0-9_.-]{1,240}")


class ConfirmationRetryError(StoreError):
    """The named target cannot be reopened; nothing was changed."""


def _digest(value):
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


@dataclass(frozen=True, slots=True)
class ConfirmationRetryTarget(StrictSchema):
    """Bind one exact failed confirmation fit and its scheduler evidence."""

    experiment_id: str
    failed_result_hash: str
    failed_outcome_hash: str
    request_id: str
    resource_receipt_digest: str
    classification: str

    def __post_init__(self):
        """Validate exact failed-result and scheduler-request identities."""
        if not isinstance(self.experiment_id, str) or _IDENTIFIER.fullmatch(self.experiment_id) is None:
            raise SchemaValidationError("confirmation retry requires an exact confirmation experiment identity")
        for name in ("failed_result_hash", "failed_outcome_hash", "request_id", "resource_receipt_digest"):
            if not _digest(getattr(self, name)):
                raise SchemaValidationError("confirmation retry requires exact digest: " + name)
        if self.classification not in CLASSIFICATIONS:
            raise SchemaValidationError(
                "confirmation retry classification must be one of " + ", ".join(CLASSIFICATIONS))


@dataclass(frozen=True, slots=True)
class ConfirmationRetryPolicy(StrictSchema):
    """Immutable operator authorization; it grants no budget or test authority."""

    problem_id: str
    targets: tuple[ConfirmationRetryTarget, ...]
    reason: str
    version: int = 1
    withdraw: tuple[str, ...] = field(default=(), metadata={"omit_empty_for_compatibility": True})

    def __post_init__(self):
        """Require bounded unique retry targets and operator justification."""
        if type(self.version) is not int or self.version != 1:
            raise SchemaValidationError("confirmation retry requires version 1")
        if not isinstance(self.problem_id, str) or not self.problem_id.strip():
            raise SchemaValidationError("confirmation retry requires its problem identity")
        if (not isinstance(self.reason, str) or not self.reason.strip() or len(self.reason) > 2048
                or any(ord(character) < 32 or ord(character) == 127 for character in self.reason)):
            raise SchemaValidationError("confirmation retry requires a bounded single-line operator reason")
        if (any(not isinstance(item, str) or _IDENTIFIER.fullmatch(item) is None for item in self.withdraw)
                or len(set(self.withdraw)) != len(self.withdraw) or len(self.withdraw) > 64
                or set(self.withdraw) & {item.experiment_id for item in self.targets}):
            raise SchemaValidationError("confirmation retry withdrawals must be unique exact scopes")
        if (not 1 <= len(self.targets) + len(self.withdraw) or len(self.targets) > 64
                or any(not isinstance(item, ConfirmationRetryTarget) for item in self.targets)
                or len({item.experiment_id for item in self.targets}) != len(self.targets)
                or len({item.request_id for item in self.targets}) != len(self.targets)):
            raise SchemaValidationError("confirmation retry requires unique bounded targets")


def reopened_experiment_id(base, sequence):
    """Return the experiment identity owned by one reopen in a scope's chain."""
    return f"{base}{REOPEN_SUFFIX}{sequence}"


def _signature(store, payload):
    key = _compiler_authentication_key(store.path.parent, create=False)
    return hmac.new(key, DOMAIN + canonical_json(payload).encode(), hashlib.sha256).hexdigest()


def _insert(store, connection, kind, artifact_id, record):
    _assert_selection_payload(record, "operator confirmation retry")
    connection.execute(
        "INSERT INTO artifacts(problem_id,artifact_kind,artifact_id,content_hash,payload_json,selection_eligible,created_at) "
        "VALUES(?,?,?,?,?,0,?)",
        (record_problem(record), kind, artifact_id, canonical_hash(record), canonical_json(record), store._now()))


def record_problem(record):
    """Return the problem identity embedded in a policy, retry or refusal record."""
    return record["intent"]["problem_id"] if "intent" in record else record["policy"]["problem_id"]


# ----------------------------------------------------------------- store state

def policies(store, problem_id, *, connection=None):
    """Authenticate every persisted operator policy for one problem."""
    if connection is None:
        with store._connection() as owned:
            return policies(store, problem_id, connection=owned)
    result = []
    for row in connection.execute(
            "SELECT artifact_id,content_hash,payload_json FROM artifacts WHERE problem_id=? AND artifact_kind=? "
            "ORDER BY rowid", (problem_id, POLICY_KIND)).fetchall():
        value = dict(store._verified_mapping(row, "operator confirmation retry policy"))
        signature = value.pop("authenticator", None)
        if (set(value) != {"policy"} or not isinstance(signature, str)
                or not hmac.compare_digest(signature, _signature(store, value))):
            raise StoreError("operator confirmation retry policy authentication failed")
        policy = ConfirmationRetryPolicy.from_dict(value["policy"])
        if policy.problem_id != problem_id or row["artifact_id"] != canonical_hash(policy.to_dict()):
            raise StoreError("operator confirmation retry policy changed its identity")
        result.append(policy)
    return tuple(result)


def load(store, problem_id, *, connection=None):
    """Authenticate every append-only reopen chain, keyed by base experiment ID."""
    if connection is None:
        with store._connection() as owned:
            return load(store, problem_id, connection=owned)
    rows = connection.execute(
        "SELECT artifact_id,content_hash,payload_json FROM artifacts WHERE problem_id=? AND artifact_kind=? "
        "ORDER BY rowid", (problem_id, KIND)).fetchall()
    chains = {}
    for row in rows:
        value = dict(store._verified_mapping(row, "operator confirmation retry"))
        signature = value.pop("authenticator", None)
        if (set(value) != {"intent", "retry_id"} or not isinstance(signature, str)
                or not hmac.compare_digest(signature, _signature(store, value))):
            raise StoreError("operator confirmation retry authentication failed")
        intent = value["intent"]
        if not isinstance(intent, dict) or set(intent) != {
                "problem_id", "policy_hash", "reason", "target", "reopen_sha256",
                "base_experiment_id", "superseded_experiment_id", "reopened_experiment_id",
                "result_phase", "input_identity_hash", "superseded_stage", "evaluator", "predecessor"}:
            raise StoreError("operator confirmation retry intent is malformed")
        target = ConfirmationRetryTarget.from_dict(intent["target"])
        base = intent["base_experiment_id"]
        chain = chains.setdefault(base, [])
        previous = chain[-1] if chain else None
        expected_superseded = previous["intent"]["reopened_experiment_id"] if previous else base
        if (
            intent["problem_id"] != problem_id
            or row["artifact_id"] != value["retry_id"]
            or value["retry_id"] != canonical_hash(intent)
            or intent["predecessor"] != (canonical_hash(previous) if previous else None)
        ):
            raise StoreError("operator confirmation retry changed its original target or lineage")
        if (
            intent["superseded_experiment_id"] != expected_superseded
            or target.experiment_id != expected_superseded
            or intent["reopened_experiment_id"] != reopened_experiment_id(base, len(chain) + 1)
        ):
            raise StoreError("operator confirmation retry changed its original target or lineage")
        if (
            intent["reopen_sha256"] != authorization_id(
                problem_id, intent["policy_hash"], target, base, expected_superseded,
                intent["input_identity_hash"], intent["predecessor"])
        ):
            raise StoreError("operator confirmation retry changed its original target or lineage")
        chain.append({**value, "authenticator": signature})
    return chains


def superseded_experiment_ids(store, problem_id, connection):
    """Experiment rows replaced by an authenticated reopen; never deleted."""
    if connection.execute("SELECT 1 FROM artifacts WHERE problem_id=? AND artifact_kind=? LIMIT 1",
                          (problem_id, KIND)).fetchone() is None:
        return frozenset()
    return frozenset(record["intent"]["superseded_experiment_id"]
                     for chain in load(store, problem_id, connection=connection).values() for record in chain)


def effective_experiment_id(store, problem_id, base):
    """Map a conventional confirmation identity to its current reopened scope."""
    chain = load(store, problem_id).get(base)
    return chain[-1]["intent"]["reopened_experiment_id"] if chain else base


def scheduling_order(store, problem_id, experiment_ids):
    """Order one serial confirmation loop so reopened scopes run last.

    Seeds within a recipe are serial, so each recipe worker owns at most one live
    scheduler job. A reopen revisits an earlier seed while a later seed's job from
    a previous controller incarnation may still be live; driving that job first
    keeps the one-slot-per-worker invariant and the authorized concurrency
    ceiling. Returns indices into ``experiment_ids``; results stay in input order.
    Without any operator reopen record this is the identity order.
    """
    experiment_ids = tuple(experiment_ids)
    with store._connection() as connection:
        named = {target.experiment_id for policy in policies(store, problem_id, connection=connection)
                 for target in policy.targets}
        chains = load(store, problem_id, connection=connection) if named or connection.execute(
            "SELECT 1 FROM artifacts WHERE problem_id=? AND artifact_kind=? LIMIT 1",
            (problem_id, KIND)).fetchone() is not None else {}

    def reopened(base):
        return base in chains or any(
            name == base or name.startswith(base + REOPEN_SUFFIX) for name in named)

    order = range(len(experiment_ids))
    return tuple([index for index in order if not reopened(experiment_ids[index])]
                 + [index for index in order if reopened(experiment_ids[index])])


def authorization_id(problem_id, policy_hash, target, base, superseded, input_identity_hash, predecessor):
    """Deterministic identity shared by the evaluator and store records."""
    return canonical_hash({
        "problem_id": problem_id, "policy_hash": policy_hash, "target": target.to_dict(),
        "base_experiment_id": base, "superseded_experiment_id": superseded,
        "input_identity_hash": input_identity_hash, "predecessor": predecessor})


def bind_policy(controller):
    """Persist operator authority under the owned workflow lease (append-only).

    Store-level facts are validated first. A target that fails them gets a
    signed refusal record instead of authority. A newer policy naming a scope,
    or withdrawing it, retires an earlier still-pending target by refusal.
    """
    policy = controller.confirmation_retry_policy
    if policy is None:
        return
    store, pid = controller.store, controller.problem.problem_id
    if policy.problem_id != pid:
        raise ConfirmationRetryError("confirmation retry policy belongs to another problem")
    policy_hash = canonical_hash(policy.to_dict())
    if any(canonical_hash(item.to_dict()) == policy_hash for item in policies(store, pid)):
        return
    problems = {}
    for target in policy.targets:
        try:
            _check_stored_failure(store, pid, target)
        except ConfirmationRetryError as exc:
            problems[target.experiment_id] = (_reason_class(exc), str(exc))
    with store._transaction() as connection:
        existing = policies(store, pid, connection=connection)
        if any(canonical_hash(item.to_dict()) == policy_hash for item in existing):
            return
        store._assert_selection_open(connection, pid)
        record = {"policy": policy.to_dict()}
        record["authenticator"] = _signature(store, record)
        _insert(store, connection, POLICY_KIND, policy_hash, record)
        store._audit(connection, "authorized", POLICY_KIND, policy_hash, {
            "targets": [target.experiment_id for target in policy.targets],
            "withdrawn": list(policy.withdraw), "reason": policy.reason,
            "historical_charges_retained": True})
        named = {target.experiment_id for target in policy.targets}
        for prior in existing:
            prior_hash = canonical_hash(prior.to_dict())
            for target in prior.targets:
                if target.experiment_id in named or target.experiment_id in policy.withdraw:
                    if _open(store, pid, prior_hash, target, connection=connection):
                        _refuse(store, pid, prior_hash, target, "OperatorWithdrawn"
                                if target.experiment_id in policy.withdraw else "OperatorSuperseded",
                                "replaced by operator policy " + policy_hash, phase="bind", connection=connection)
        for target in policy.targets:
            if target.experiment_id in problems:
                reason_class, message = problems[target.experiment_id]
                _refuse(store, pid, policy_hash, target, reason_class, message, phase="bind",
                        connection=connection)


def _target_key(policy_hash, experiment_id, **extra):
    return canonical_hash({"policy_hash": policy_hash, "experiment_id": experiment_id, **extra})


def _authenticated_rows(store, problem_id, kind, connection):
    result = {}
    for row in connection.execute(
            "SELECT artifact_id,content_hash,payload_json FROM artifacts WHERE problem_id=? AND artifact_kind=? "
            "ORDER BY rowid", (problem_id, kind)).fetchall():
        value = dict(store._verified_mapping(row, "operator confirmation retry " + kind))
        signature = value.pop("authenticator", None)
        intent = value.get("intent")
        if (set(value) != {"intent"} or not isinstance(intent, dict) or not isinstance(signature, str)
                or not hmac.compare_digest(signature, _signature(store, value))
                or intent.get("problem_id") != problem_id):
            raise StoreError("operator confirmation retry " + kind + " authentication failed")
        result[row["artifact_id"]] = intent
    return result


def refusals(store, problem_id, *, connection=None):
    """Authenticated refusal records keyed by (policy hash, experiment ID) identity."""
    if connection is None:
        with store._connection() as owned:
            return refusals(store, problem_id, connection=owned)
    rows = _authenticated_rows(store, problem_id, REFUSAL_KIND, connection)
    for artifact_id, intent in rows.items():
        if artifact_id != _target_key(intent["policy_hash"], intent["target"]["experiment_id"]):
            raise StoreError("operator confirmation retry refusal changed its identity")
    return rows


def _deferrals(store, problem_id, policy_hash, target, connection):
    rows = _authenticated_rows(store, problem_id, DEFERRAL_KIND, connection)
    return [intent for intent in rows.values()
            if intent["policy_hash"] == policy_hash and intent["target"] == target.to_dict()]


def _consumed(store, problem_id, policy_hash, target, connection):
    return any(record["intent"]["policy_hash"] == policy_hash
               and record["intent"]["target"]["experiment_id"] == target.experiment_id
               for chain in load(store, problem_id, connection=connection).values() for record in chain)


def _open(store, problem_id, policy_hash, target, *, connection):
    return (_target_key(policy_hash, target.experiment_id) not in refusals(store, problem_id, connection=connection)
            and not _consumed(store, problem_id, policy_hash, target, connection))


def _reason_class(exc):
    return type(exc).__name__


def _bounded_message(message):
    text = "".join(character if 32 <= ord(character) != 127 else " " for character in str(message))[:1000]
    try:
        _assert_selection_payload({"message": text}, "operator confirmation retry refusal")
    except Exception:  # pylint: disable=broad-except
        return "<redacted: diagnostic resembled sensitive material>"
    return text


def _refuse(store, problem_id, policy_hash, target, reason_class, message, *, phase, connection=None, deferrals=0):
    """Durably record one refusal; the scope then keeps its original failed result."""
    if connection is None:
        with store._transaction() as owned:
            return _refuse(store, problem_id, policy_hash, target, reason_class, message, phase=phase,
                           connection=owned, deferrals=deferrals)
    artifact_id = _target_key(policy_hash, target.experiment_id)
    if artifact_id in refusals(store, problem_id, connection=connection):
        return None
    intent = {"problem_id": problem_id, "policy_hash": policy_hash, "target": target.to_dict(),
              "phase": phase, "reason_class": reason_class, "message": _bounded_message(message),
              "deferrals": deferrals}
    record = {"intent": intent}
    record["authenticator"] = _signature(store, record)
    _insert(store, connection, REFUSAL_KIND, artifact_id, record)
    store._audit(connection, "refused", REFUSAL_KIND, artifact_id, {
        "experiment_id": target.experiment_id, "policy_hash": policy_hash, "phase": phase,
        "reason_class": reason_class, "failed_result_retained": True})
    return intent


def _defer(store, problem_id, policy_hash, target, exc):
    """Record one bounded transient deferral; return False once refusal replaced it."""
    with store._transaction() as connection:
        count = len(_deferrals(store, problem_id, policy_hash, target, connection))
        if count + 1 >= MAX_DEFERRALS:
            _refuse(store, problem_id, policy_hash, target, _reason_class(exc),
                    "transient condition persisted: " + str(exc), phase="apply", connection=connection,
                    deferrals=count + 1)
            return False
        intent = {"problem_id": problem_id, "policy_hash": policy_hash, "target": target.to_dict(),
                  "sequence": count + 1, "reason_class": _reason_class(exc), "message": _bounded_message(exc)}
        record = {"intent": intent}
        record["authenticator"] = _signature(store, record)
        artifact_id = _target_key(policy_hash, target.experiment_id, deferral=count + 1)
        _insert(store, connection, DEFERRAL_KIND, artifact_id, record)
        store._audit(connection, "deferred", DEFERRAL_KIND, artifact_id, {
            "experiment_id": target.experiment_id, "sequence": count + 1, "limit": MAX_DEFERRALS,
            "reason_class": _reason_class(exc)})
        return True


def _pending(store, problem_id, experiment_id):
    with store._connection() as connection:
        refused = refusals(store, problem_id, connection=connection)
        found = [(policy, target) for policy in policies(store, problem_id, connection=connection)
                 for target in policy.targets
                 if target.experiment_id == experiment_id
                 and _target_key(canonical_hash(policy.to_dict()), target.experiment_id) not in refused]
    return found[-1] if found else (None, None)


# ------------------------------------------------------------- controller side

def apply(controller, bundle, hpo, *, result_phase, split_name, split_purpose, seed, fold,
          input_identity, selected_training_context=None):
    """Return the current experiment identity, reopening it when authorized.

    Called by the controller before it claims a confirmation scope. Without
    authority this is a pure lookup. A refused target is recorded once and the
    scope keeps its failed result; it never fails the controller run. Only a
    transient observation condition defers, at most ``MAX_DEFERRALS`` times.
    """
    # pylint: disable=too-many-locals
    from .recovery import (DeferredBackendIdentityError, DeferredControlStoreError, DeferredObservationError,
                           DeferredTerminalObservationError)
    store, pid = controller.store, controller.problem.problem_id
    base = controller._phase_experiment_id("confirmation", bundle.recipe_id, split_name, seed, fold)
    chain = load(store, pid).get(base, [])
    current = chain[-1]["intent"]["reopened_experiment_id"] if chain else base
    policy, target = _pending(store, pid, current)
    if target is None:
        return current
    policy_hash = canonical_hash(policy.to_dict())
    evaluator = getattr(controller.phase_evaluator, "reopen_failed_confirmation", None)
    fold_seed, fold_count = controller._fold_generation_parameters(fold)
    predecessor = canonical_hash(chain[-1]) if chain else None
    input_hash = canonical_hash(input_identity)
    authorization = authorization_id(pid, policy_hash, target, base, current, input_hash, predecessor)
    request = {"phase": "confirmation", "split_name": split_name, "split_purpose": split_purpose,
               "seed": seed, "fold": fold, "checkpoint": None, "fold_seed": fold_seed, "fold_count": fold_count,
               "target": target.to_dict(), "authorization_sha256": authorization,
               **({"selected_training_context": selected_training_context}
                  if selected_training_context is not None else {})}
    committing = []
    try:
        return _reopen(controller, bundle, hpo, evaluator, request, committing, policy=policy, target=target,
                       base=base, chain=chain, current=current, result_phase=result_phase,
                       split_name=split_name, split_purpose=split_purpose, seed=seed, fold=fold,
                       input_hash=input_hash, predecessor=predecessor, authorization=authorization)
    except (DeferredTerminalObservationError, DeferredObservationError,
            DeferredBackendIdentityError, DeferredControlStoreError) as exc:
        _restore(evaluator, bundle, hpo, request, committing)
        if _defer(store, pid, policy_hash, target, exc):
            raise
        return current
    except Exception as exc:  # pylint: disable=broad-except
        restored = _restore(evaluator, bundle, hpo, request, committing)
        _refuse(store, pid, policy_hash, target, _reason_class(exc),
                str(exc) + ("" if restored is None else "; receipt restoration: " + restored), phase="apply")
        return current


def _restore(evaluator, bundle, hpo, request, committing):
    """Undo an evaluator archive so the original failed outcome is served again."""
    if not committing:
        return None
    try:
        evaluator(bundle, hpo.best_config, action="restore", **request)
    except Exception as exc:  # pylint: disable=broad-except
        return f"{type(exc).__name__}: {exc}"
    return None


def _reopen(controller, bundle, hpo, evaluator, request, committing, *, policy, target, base, chain, current,
            result_phase, split_name, split_purpose, seed, fold, input_hash, predecessor, authorization):
    # pylint: disable=too-many-arguments,too-many-locals
    store, pid = controller.store, controller.problem.problem_id
    stage = _validate_store_target(controller, bundle, target, result_phase=result_phase,
                                   split_name=split_name, seed=seed, fold=fold, input_hash=input_hash)
    if not callable(evaluator):
        raise ConfirmationRetryError("confirmation retry requires a command-based phase evaluator")
    checked = evaluator(bundle, hpo.best_config, action="validate", **request)
    rebuilt = controller._phase_result(bundle.recipe_id, checked["outcome"], "confirmation",
                                       split_name, split_purpose, seed, fold)
    if (rebuilt.experiment_id != current
            or canonical_hash(rebuilt) != stage["output_hash"]):
        raise ConfirmationRetryError("stored failed confirmation differs from its authenticated evaluator outcome")
    committing.append(True)
    committed = evaluator(bundle, hpo.best_config, action="commit", **request)
    facts = dict(committed["facts"])
    policy_hash = canonical_hash(policy.to_dict())
    intent = {
        "problem_id": pid, "policy_hash": policy_hash, "reason": policy.reason, "target": target.to_dict(),
        "reopen_sha256": authorization, "base_experiment_id": base,
        "superseded_experiment_id": current, "reopened_experiment_id": reopened_experiment_id(base, len(chain) + 1),
        "result_phase": result_phase, "input_identity_hash": input_hash,
        "superseded_stage": stage, "evaluator": facts, "predecessor": predecessor}
    with store._transaction() as connection:
        store._assert_selection_open(connection, pid)
        if len(load(store, pid, connection=connection).get(base, [])) != len(chain):
            raise ConfirmationRetryError("confirmation scope was reopened concurrently")
        if dict(_stage_row(connection, pid, current) or {}) != stage:
            raise ConfirmationRetryError("failed confirmation stage changed during reopen")
        record = {"intent": intent, "retry_id": canonical_hash(intent)}
        record["authenticator"] = _signature(store, record)
        _insert(store, connection, KIND, record["retry_id"], record)
        store._audit(connection, "reopened", KIND, record["retry_id"], {
            "superseded_experiment_id": current, "reopened_experiment_id": intent["reopened_experiment_id"],
            "failed_result_hash": target.failed_result_hash, "failed_outcome_hash": target.failed_outcome_hash,
            "request_id": target.request_id, "resource_receipt_digest": target.resource_receipt_digest,
            "classification": target.classification, "continuation_record_sha256": facts.get(
                "continuation_record_sha256"), "historical_charges_retained": True,
            "failed_row_retained": True, "failed_stage_claim_retained": True})
    return intent["reopened_experiment_id"]


def _stage_row(connection, problem_id, scope_id):
    row = connection.execute(
        "SELECT state,attempt,input_hash,output_hash,owner FROM stage_claims "
        "WHERE problem_id=? AND stage='confirmation' AND scope_id=?", (problem_id, scope_id)).fetchone()
    return None if row is None else {key: row[key] for key in ("state", "attempt", "input_hash", "output_hash", "owner")}


def _check_stored_failure(store, pid, target):
    """Cheap store facts, checked at bind and again before any mutation."""
    from .schema import ExperimentStatus
    decided = 0
    with store._connection() as connection:
        row = connection.execute(
            "SELECT content_hash,phase,recipe_id FROM experiments WHERE problem_id=? AND experiment_id=?",
            (pid, target.experiment_id)).fetchone()
        stage = _stage_row(connection, pid, target.experiment_id)
        if row is not None:
            baseline = row["recipe_id"] == "baseline"
            decided = connection.execute(
                "SELECT COUNT(*) FROM final_confirmations WHERE problem_id=?" + ("" if baseline else " AND recipe_id=?"),
                (pid,) if baseline else (pid, row["recipe_id"])).fetchone()[0]
    if row is None or row["content_hash"] != target.failed_result_hash:
        raise ConfirmationRetryError("confirmation retry requires the exact stored failed result")
    if row["phase"] not in {"confirmation", "confirmation_baseline"}:
        raise ConfirmationRetryError("confirmation retry target is not a confirmation result")
    existing = [item for item in store.list_experiments(pid, recipe_id=row["recipe_id"], phase=row["phase"])
                if item.experiment_id == target.experiment_id]
    if len(existing) != 1 or existing[0].status != ExperimentStatus.FAILED:
        raise ConfirmationRetryError("confirmation retry cannot reopen a successful or hidden result")
    if not (existing[0].failure_reason or "").startswith("confirmation training exited "):
        raise ConfirmationRetryError("confirmation retry applies only to an exited training command")
    if (stage is None or stage["state"] != "completed"
            or stage["output_hash"] != canonical_hash(existing[0])):
        raise ConfirmationRetryError("confirmation retry requires the exact completed stage claim")
    recipes = ([recipe.recipe_id for recipe in store.list_recipes(pid)] if row["recipe_id"] == "baseline"
               else [row["recipe_id"]])
    if decided or any(store.get_artifact(pid, kind, recipe_id) is not None
                      for recipe_id in recipes for kind in ("confirmation_decision", "confirmation_rejection")):
        raise ConfirmationRetryError("confirmation retry cannot reopen a scope already used by a decision")
    return row, existing[0], stage


def _validate_store_target(controller, bundle, target, *, result_phase, split_name, seed, fold, input_hash):
    """Read-only store/budget checks; the failed row and claim stay untouched."""
    # pylint: disable=too-many-arguments
    store, pid = controller.store, controller.problem.problem_id
    row, existing, stage = _check_stored_failure(store, pid, target)
    if row["phase"] != result_phase or row["recipe_id"] != bundle.recipe_id:
        raise ConfirmationRetryError("confirmation retry target belongs to another phase or recipe")
    if existing.seed != seed or existing.fold != fold or existing.split_name != split_name:
        raise ConfirmationRetryError("confirmation retry target differs from the requested scope")
    if stage["input_hash"] != input_hash:
        raise ConfirmationRetryError("confirmation retry cannot change the scientific input identity")
    base = f"confirmation-{bundle.recipe_id}-{split_name}-{fold}-{seed}"
    allocations = [item for item in controller.budget.allocations()
                   if item.allocation_id == base or item.allocation_id.startswith(base + "-")]
    if not allocations or any(item.outcome is None for item in allocations):
        raise ConfirmationRetryError("confirmation retry cannot abandon unsettled physical work")
    return stage


# -------------------------------------------------------------- evaluator side

def reopen_evaluator_scope(evaluator, bundle, root, identity, adapter, target, authorization, *, action):
    """Authenticate the failed outcome and seal its latest progress, then archive.

    Sealing uses ``TrainingContinuation.retain`` itself with the staged output
    collected through the runner, so the record is the one an interrupted
    command would have produced. The receipt and its display mirror are
    renamed into an archive and never removed. Returns the authenticated failed
    outcome (for the controller's hash check) and the sealed facts.
    """
    # pylint: disable=too-many-locals,too-many-branches
    from .hpo_bridge import HPOBridgeError
    from .recovery import CheckpointContinuationError
    from .training_continuation import TrainingContinuation

    target = ConfirmationRetryTarget.from_dict(dict(target))
    if not _digest(authorization) or action not in {"validate", "commit", "restore"}:
        raise HPOBridgeError("confirmation retry requires an exact authorization and action")
    commit = action == "commit"
    identity_hash = str(identity["identity_hash"])
    receipt = evaluator._result_receipt_path(bundle, root, cache_kind="phase_confirmation",
                                             input_identity_hash=identity_hash)
    archive = receipt.parent / "superseded" / f"{receipt.stem}.{authorization}.json"
    mirror = root / "trial_result.json"
    mirror_archive = root / f"trial_result.superseded-{authorization}.json"
    if action == "restore":
        # Called only before the reopen record exists: serve the failed result
        # again. The sealed continuation record (if any) is kept for a later,
        # idempotent completion; it never changes the failed scope.
        restored = []
        for archived, original in ((archive, receipt), (mirror_archive, mirror)):
            if (archived.is_file() and not archived.is_symlink()
                    and not original.exists() and not original.is_symlink()):
                os.rename(archived, original)
                restored.append(original.name)
        return {"facts": {"restored": restored}}
    if receipt.exists() or receipt.is_symlink():
        source = receipt
    elif archive.exists() and not archive.is_symlink():
        source = archive
    else:
        raise HPOBridgeError("confirmation retry requires the authenticated failed outcome receipt")
    unsigned, outcome = evaluator._authenticated_outcome_receipt(
        bundle, root, source, cache_kind="phase_confirmation", input_identity_hash=identity_hash)
    evidence = outcome.execution_evidence
    if (unsigned["outcome_hash"] != target.failed_outcome_hash or outcome.status != "failure"
            or not str(outcome.failure_reason or "").startswith("confirmation training exited ")
            or evidence.get("trusted_runner.training.request_identity") != target.request_id
            or evidence.get("trusted_runner.training.resource_receipt_hash") != target.resource_receipt_digest):
        raise HPOBridgeError("confirmation retry outcome differs from the named failed training command")
    if (root / "training_complete.json").exists():
        raise HPOBridgeError("confirmation retry cannot reopen a completed fit")
    continuation = TrainingContinuation(evaluator, bundle, root, identity_hash, label="confirmation-training")
    records = continuation._records()
    sealed = [row for row in records
              if row["command_result"]["execution_evidence"].get("request_identity") == target.request_id]
    if sealed:
        record = sealed[-1]
        # An earlier refused/deferred attempt (possibly under an earlier policy)
        # may have sealed this exact command; completing from it is idempotent.
        if (record is not records[-1] or record["scheduler_state"] != target.classification
                or not _digest(record["command_result"]["execution_evidence"].get(EVIDENCE))):
            raise HPOBridgeError("failed confirmation command was sealed under other authority")
        attempt_id = record["attempt_id"]
    else:
        pending = continuation.pending_dispatch()
        if pending is None:
            raise HPOBridgeError("failed confirmation has no unretired training dispatch to continue")
        layout = continuation.dispatch_layout(adapter, pending)
        policy = adapter.spec.checkpoint_policy
        if not policy.supports_full_state_resume or not policy.resume_argv:
            raise HPOBridgeError("confirmation retry requires adapter-declared full-state resume")
        method = getattr(evaluator.command_runner, "confirmation_retry_interruption", None)
        if not callable(method):
            raise HPOBridgeError("confirmation retry requires the authenticated scheduler command ledger")
        arguments = {"request_id": target.request_id, "logical_attempt_id": pending["attempt_id"],
                     "resource_receipt_digest": target.resource_receipt_digest,
                     "classification": target.classification, "authorization_sha256": authorization}
        method(collect=False, **arguments)
        attempt_id = pending["attempt_id"]
        if not commit:
            return {"outcome": outcome, "facts": {"logical_attempt_id": attempt_id}}
        interruption = method(collect=True, **arguments)
        if interruption.logical_attempt_id != attempt_id or interruption.interruption_kind != target.classification:
            raise HPOBridgeError("collected interruption differs from the failed training dispatch")
        try:
            continuation.retain(adapter, attempt_id, layout.output, interruption)
        except CheckpointContinuationError:
            pass  # retain seals compatible progress and then defers.
        else:  # pragma: no cover - retain never returns normally.
            raise HPOBridgeError("training continuation did not seal latest progress")
        record = continuation._records()[-1]
        if record["attempt_id"] != attempt_id:
            raise HPOBridgeError("sealed continuation differs from the failed training dispatch")
    if not commit:
        return {"outcome": outcome, "facts": {"logical_attempt_id": attempt_id}}
    if record["checkpoint"] is None or record["checkpoint_mount"] is None:
        raise HPOBridgeError("confirmation retry requires sealed full-state progress")
    continuation._authenticate_snapshot(adapter, record["checkpoint"], record["checkpoint_mount"])
    if source == receipt:
        archive.parent.mkdir(mode=0o700, exist_ok=True)
        if archive.exists() or archive.is_symlink():
            raise HPOBridgeError("confirmation retry archive already exists")
        os.rename(receipt, archive)
    if mirror.exists() or mirror.is_symlink():
        if mirror.is_symlink() or mirror_archive.exists() or mirror_archive.is_symlink():
            raise HPOBridgeError("confirmation retry result mirror is unsafe")
        os.rename(mirror, mirror_archive)
    return {"outcome": outcome, "facts": {
        "logical_attempt_id": attempt_id, "continuation_record_sha256": canonical_hash(record),
        "sealed_by_sha256": record["command_result"]["execution_evidence"][EVIDENCE],
        "continuation_sequence": record["sequence"], "scheduler_state": record["scheduler_state"],
        "checkpoint_sha256": record["checkpoint"]["sha256"],
        "archived_outcome_receipt": str(Path(archive).relative_to(Path(receipt).parent.parent)),
        "archived_result_mirror": mirror_archive.name}}
