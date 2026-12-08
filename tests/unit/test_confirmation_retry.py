# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator reopen of an infrastructure-interrupted confirmation fit."""
import json
import os
from pathlib import Path
import stat
from types import SimpleNamespace

import pytest

from tao_automl.discovery import confirmation_retry, slurm_node_failure
from tao_automl.discovery.confirmation_retry import (
    ConfirmationRetryPolicy, ConfirmationRetryTarget, reopen_evaluator_scope)
from tao_automl.discovery.execution import ExecutionBackendError
from tao_automl.discovery.hpo_bridge import (
    CommandRecipeTrialEvaluator, CommandRunResult, HPOBridgeError, TrialOutcome, _checkpoint_path_identity)
from tao_automl.discovery.recovery import TerminalInterruptionError
from tao_automl.discovery.schema import ResourceProfile, SchemaValidationError, canonical_hash

from slurm_terminal_harness import (
    ATTEMPT, REQUEST, Harness, accepted_node_failure, host_terminal, receipt)

AUTHORIZATION = "a" * 64


def target(**changes):
    value = {"experiment_id": "confirmation-baseline-confirmation_validation-1234-none",
             "failed_result_hash": "1" * 64, "failed_outcome_hash": "2" * 64, "request_id": REQUEST,
             "resource_receipt_digest": "3" * 64, "classification": "HostDeadline"}
    value.update(changes)
    return value


# --- policy schema --------------------------------------------------------

def test_policy_binds_exact_targets():
    policy = ConfirmationRetryPolicy.from_dict({
        "version": 1, "problem_id": "problem", "reason": "node failure", "targets": [target()]})
    assert policy.targets[0].classification == "HostDeadline"
    assert ConfirmationRetryPolicy.from_dict(policy.to_dict()) == policy


@pytest.mark.parametrize("changes", [
    {"classification": "Timeout"}, {"classification": "TrainingFailure"},
    {"failed_result_hash": "x"}, {"request_id": "A" * 64},
    {"experiment_id": "micro_hpo-recipe-1"}, {"experiment_id": "confirmation-a b"},
])
def test_policy_rejects_unbound_or_unsupported_targets(changes):
    with pytest.raises(SchemaValidationError):
        ConfirmationRetryTarget.from_dict(target(**changes))


@pytest.mark.parametrize("value", [
    {"version": 2, "problem_id": "p", "reason": "r", "targets": [target()]},
    {"version": 1, "problem_id": "p", "reason": "", "targets": [target()]},
    {"version": 1, "problem_id": "p", "reason": "two\nlines", "targets": [target()]},
    {"version": 1, "problem_id": "p", "reason": "r", "targets": []},
    {"version": 1, "problem_id": "p", "reason": "r", "targets": [target(), target()]},
])
def test_policy_rejects_malformed_authority(value):
    with pytest.raises(SchemaValidationError):
        ConfirmationRetryPolicy.from_dict(value)


# --- ledger classification with today's classifiers ------------------------

def terminal_harness(resource, *, host=False):
    harness = Harness(resource)
    harness.row.update(state="Error", returncode=1, timed_out=0, terminal_at_epoch=1000.0,
                       resource_receipt_json=json.dumps(resource, sort_keys=True),
                       resource_receipt_digest=canonical_hash(resource))
    if host:
        harness.state[("host-terminal", REQUEST)] = host_terminal()
    runner = harness.runner
    runner.options.require_complete_accounting = lambda: None
    runner._connect = lambda: SimpleNamespace(close=lambda: None)
    runner._make_sdk = object
    runner._bind_backend = lambda connection, sdk: "backend"
    return harness


def interrupt(harness, classification="HostDeadline", *, collect, **changes):
    arguments = {"request_id": REQUEST, "logical_attempt_id": ATTEMPT,
                 "resource_receipt_digest": harness.row["resource_receipt_digest"],
                 "classification": classification, "authorization_sha256": AUTHORIZATION}
    arguments.update(changes)
    return harness.runner.confirmation_retry_interruption(collect=collect, **arguments)


def test_host_deadline_with_unobservable_memory_is_reclassified_and_collected():
    harness = terminal_harness(receipt(within_limit=None), host=True)
    assert interrupt(harness, collect=False)["interruption_kind"] == "HostDeadline"
    assert harness.collected == []
    error = interrupt(harness, collect=True)
    assert isinstance(error, TerminalInterruptionError) and error.interruption_kind == "HostDeadline"
    evidence = error.result.execution_evidence
    assert error.result.returncode == 124 and error.logical_attempt_id == ATTEMPT
    assert evidence["host_terminal_receipt_hash"] == host_terminal()["receipt_sha256"]
    assert evidence[confirmation_retry.EVIDENCE] == AUTHORIZATION
    assert evidence["confirmation_retry_ledger_returncode"] == "1"
    assert harness.collected == ["Error"]
    # The terminal ledger row (and therefore its charge) is not rewritten.
    assert harness.row["returncode"] == 1 and harness.row["timed_out"] == 0


def test_proven_memory_violation_is_refused():
    harness = terminal_harness(receipt(within_limit=False), host=True)
    with pytest.raises(ExecutionBackendError, match="memory violation"):
        interrupt(harness, collect=True)
    assert harness.collected == []


def test_genuine_training_failure_is_refused():
    harness = terminal_harness(receipt(within_limit=True))  # no protected host interruption
    with pytest.raises(ExecutionBackendError, match="training failure stays terminal"):
        interrupt(harness, collect=True)
    with pytest.raises(ExecutionBackendError, match="training failure stays terminal"):
        interrupt(harness, "TrainingNodeFailure", collect=True)
    assert harness.collected == []


@pytest.mark.parametrize("changes", [
    {"logical_attempt_id": "other-attempt"}, {"resource_receipt_digest": "9" * 64},
])
def test_ledger_identity_must_match_the_target(changes):
    harness = terminal_harness(receipt(within_limit=None), host=True)
    with pytest.raises(ExecutionBackendError, match="differs from the named failed command"):
        interrupt(harness, collect=True, **changes)


def test_successful_or_nonterminal_rows_are_refused():
    harness = terminal_harness(receipt(within_limit=None), host=True)
    harness.row.update(state="Complete", returncode=0)
    with pytest.raises(ExecutionBackendError, match="differs from the named failed command"):
        interrupt(harness, collect=False)


def node_failure_harness(*, consent=2, evaluation=False, monkeypatch):
    monkeypatch.setattr(slurm_node_failure, "from_job", accepted_node_failure)
    harness = terminal_harness(receipt(node_failure=True))
    if consent:
        harness.consent(training=consent)
    if evaluation:
        harness.mark_evaluation()
    return harness


def test_allocated_training_node_failure_without_prior_intent_is_reclassified(monkeypatch):
    harness = node_failure_harness(monkeypatch=monkeypatch)
    error = interrupt(harness, "TrainingNodeFailure", collect=True)
    evidence = error.result.execution_evidence
    assert error.interruption_kind == "TrainingNodeFailure" and error.result.returncode == 1
    assert evidence["node_failure_recovery_sha256"] == evidence["resource_receipt_hash"]
    assert evidence["training_node_failure_continuation_limit"] == "2"
    assert harness.collected == ["Error"]
    assert ("training-dispatch-authority", REQUEST) not in harness.state


def test_node_failure_requires_training_consent(monkeypatch):
    harness = node_failure_harness(consent=None, monkeypatch=monkeypatch)
    with pytest.raises(ExecutionBackendError, match="max_training_continuations"):
        interrupt(harness, "TrainingNodeFailure", collect=True)


def test_evaluation_command_cannot_be_reclassified_as_training(monkeypatch):
    harness = node_failure_harness(evaluation=True, monkeypatch=monkeypatch)
    with pytest.raises(ExecutionBackendError, match="evaluation command"):
        interrupt(harness, "TrainingNodeFailure", collect=False)


def test_prelaunch_node_failure_is_not_training_progress(monkeypatch):
    monkeypatch.setattr(slurm_node_failure, "from_job", accepted_node_failure)
    harness = terminal_harness(receipt(node_failure=True, prelaunch=True))
    harness.consent(training=2)
    with pytest.raises(ExecutionBackendError, match="training failure stays terminal"):
        interrupt(harness, "TrainingNodeFailure", collect=False)


def test_host_deadline_must_not_be_named_as_node_failure():
    harness = terminal_harness(receipt(within_limit=None), host=True)
    with pytest.raises(ExecutionBackendError):
        interrupt(harness, "TrainingNodeFailure", collect=False)


# --- evaluator: seal latest progress and archive the failed outcome -------

class Runner:
    def __init__(self, output, *, write=True, refuse=False):
        self.output, self.write, self.refuse, self.calls = output, write, refuse, []

    def confirmation_retry_interruption(self, *, collect, **arguments):
        self.calls.append(collect)
        if self.refuse:
            raise ExecutionBackendError("a training failure stays terminal")
        if not collect:
            return {"interruption_kind": "HostDeadline"}
        if self.write:  # staged-output readback of the interrupted fit
            (self.output / "latest.ckpt").write_bytes(b"step-27500 progress")
        evidence = {"request_identity": REQUEST, "resource_receipt_hash": "3" * 64,
                    "interruption_kind": "HostDeadline", "host_terminal_receipt_hash": "4" * 64,
                    confirmation_retry.EVIDENCE: arguments["authorization_sha256"]}
        return TerminalInterruptionError(
            "interrupted", scheduler_state="Error", logical_attempt_id=arguments["logical_attempt_id"],
            result=CommandRunResult(returncode=124, execution_evidence=evidence))


class Evaluator:
    timeout_seconds = 14400.0
    _result_receipt_path = staticmethod(CommandRecipeTrialEvaluator._result_receipt_path)
    _training_command_receipt_path = staticmethod(CommandRecipeTrialEvaluator._training_command_receipt_path)
    _write_json = staticmethod(CommandRecipeTrialEvaluator._write_json)
    _persist_authenticated_outcome = CommandRecipeTrialEvaluator._persist_authenticated_outcome
    _load_authenticated_outcome = CommandRecipeTrialEvaluator._load_authenticated_outcome
    _authenticated_outcome_receipt = CommandRecipeTrialEvaluator._authenticated_outcome_receipt

    def __init__(self, runner):
        self.command_runner, self.key = runner, os.urandom(32)

    def _local_authentication_key(self, bundle, *, create):
        return self.key

    @staticmethod
    def _checkpoint_roles(adapter, output):
        latest = output / "latest.ckpt"
        return None, (SimpleNamespace(path=str(latest)) if latest.exists() else None)

    @staticmethod
    def _snapshot_resume_checkpoint(adapter, latest, destination):
        mount = destination / _checkpoint_path_identity(latest)["sha256"]
        mount.mkdir(parents=True, exist_ok=True)
        copy = mount / latest.name
        copy.write_bytes(latest.read_bytes())
        return copy, mount


def scope(tmp_path, **runner_options):
    from tao_automl.discovery.training_continuation import TrainingContinuation
    source = tmp_path / "recipe" / "source"
    source.mkdir(parents=True)
    bundle = SimpleNamespace(isolated_source_path=str(source), recipe_id="baseline", content_hash="h" * 64)
    root = tmp_path / "phase-runs" / "confirmation-confirmation_validation-seed-1234-fold-none"
    root.mkdir(parents=True, mode=0o700)
    for directory in (tmp_path / "recipe", root.parent, root):
        directory.chmod(0o700)
    identity = {"identity_hash": "i" * 64}
    output = root / "train"
    output.mkdir(mode=0o700)
    evaluator = Evaluator(Runner(output, **runner_options))
    adapter = SimpleNamespace(
        spec=SimpleNamespace(checkpoint_policy=SimpleNamespace(supports_full_state_resume=True,
                                                               resume_argv=("--resume",))),
        check_checkpoint_compatibility=lambda path: SimpleNamespace(compatible=True, reason=""))
    continuation = TrainingContinuation(evaluator, bundle, root, identity["identity_hash"],
                                        label="confirmation-training")
    layout = continuation.layout(adapter, ATTEMPT)
    continuation.dispatch(SimpleNamespace(attempt_id=ATTEMPT, deadline_epoch_seconds=2.0e9),
                          layout, ("train",), Path("/"), {})
    failed = TrialOutcome(metrics={}, status="failure", failure_reason="confirmation training exited 1: alarm",
                          execution_evidence={"trusted_runner.training.request_identity": REQUEST,
                                              "trusted_runner.training.resource_receipt_hash": "3" * 64})
    evaluator._persist_authenticated_outcome(bundle, root, failed, cache_kind="phase_confirmation",
                                             input_identity_hash=identity["identity_hash"])
    receipt_path = evaluator._result_receipt_path(bundle, root, cache_kind="phase_confirmation",
                                                  input_identity_hash=identity["identity_hash"])
    outcome_hash = json.loads(receipt_path.read_text())["outcome_hash"]
    return SimpleNamespace(evaluator=evaluator, bundle=bundle, root=root, identity=identity, adapter=adapter,
                           continuation=continuation, receipt=receipt_path, output=output,
                           target=target(failed_outcome_hash=outcome_hash))


def reopen(case, *, action, **changes):
    return reopen_evaluator_scope(case.evaluator, case.bundle, case.root, case.identity, case.adapter,
                                  {**case.target, **changes}, AUTHORIZATION, action=action)


def cached(case):
    return case.evaluator._load_authenticated_outcome(case.bundle, case.root, cache_kind="phase_confirmation",
                                                      input_identity_hash=case.identity["identity_hash"])


def test_validation_alone_changes_nothing(tmp_path):
    case = scope(tmp_path)
    checked = reopen(case, action="validate")
    assert checked["outcome"].status == "failure"
    assert case.evaluator.command_runner.calls == [False]
    assert case.receipt.is_file() and case.continuation._records() == []
    assert case.continuation.pending_dispatch()["attempt_id"] == ATTEMPT


def test_commit_seals_latest_progress_and_archives_without_deleting(tmp_path):
    case = scope(tmp_path)
    original = case.receipt.read_bytes()
    result = reopen(case, action="commit")
    (record,) = case.continuation._records()
    assert record["attempt_id"] == ATTEMPT and record["scheduler_state"] == "HostDeadline"
    assert record["training_output"] == str(case.output)
    assert record["command_result"]["execution_evidence"][confirmation_retry.EVIDENCE] == AUTHORIZATION
    assert result["facts"]["continuation_record_sha256"] == canonical_hash(record)
    assert result["facts"]["checkpoint_sha256"] == record["checkpoint"]["sha256"]
    # Supersede, never delete: the signed receipt and its mirror are renamed.
    archived = case.receipt.parent / "superseded" / f"{case.receipt.stem}.{AUTHORIZATION}.json"
    assert not case.receipt.exists() and archived.read_bytes() == original
    assert stat.S_IMODE(archived.stat().st_mode) & 0o222 == 0
    assert (case.root / f"trial_result.superseded-{AUTHORIZATION}.json").is_file()
    assert not (case.root / "trial_result.json").exists()
    # The normal confirmation path now resumes a new attempt from the snapshot.
    assert cached(case) is None
    assert case.continuation.pending_dispatch() is None
    layout = case.continuation.layout(case.adapter, ATTEMPT + "-retry-1")
    assert layout.checkpoint is not None and layout.checkpoint.read_bytes() == b"step-27500 progress"
    assert layout.output != case.output
    # A crash after evaluator commit is idempotent and needs no new readback.
    assert reopen(case, action="commit")["facts"] == result["facts"]
    assert reopen(case, action="validate")["outcome"] == result["outcome"]
    assert case.evaluator.command_runner.calls == [False, True]


def test_missing_staged_checkpoint_refuses_without_archiving(tmp_path):
    case = scope(tmp_path, write=False)
    with pytest.raises(HPOBridgeError, match="no latest-progress checkpoint"):
        reopen(case, action="commit")
    assert case.receipt.is_file() and (case.root / "trial_result.json").is_file()
    assert case.continuation._records() == []
    assert cached(case).status == "failure"


def test_incompatible_staged_checkpoint_is_refused(tmp_path):
    case = scope(tmp_path)
    case.adapter.check_checkpoint_compatibility = lambda path: SimpleNamespace(compatible=False, reason="shape")
    with pytest.raises(HPOBridgeError, match="incompatible"):
        reopen(case, action="commit")
    assert case.receipt.is_file() and case.continuation._records() == []


def test_ledger_refusal_changes_nothing(tmp_path):
    case = scope(tmp_path, refuse=True)
    with pytest.raises(ExecutionBackendError, match="stays terminal"):
        reopen(case, action="commit")
    assert case.receipt.is_file() and case.continuation._records() == []


@pytest.mark.parametrize("changes", [
    {"failed_outcome_hash": "5" * 64}, {"request_id": "6" * 64}, {"resource_receipt_digest": "7" * 64},
])
def test_outcome_must_match_the_named_failure(tmp_path, changes):
    case = scope(tmp_path)
    with pytest.raises(HPOBridgeError, match="differs from the named failed"):
        reopen(case, action="commit", **changes)
    assert case.evaluator.command_runner.calls == [] and case.receipt.is_file()


def test_completed_fit_is_never_reopened(tmp_path):
    case = scope(tmp_path)
    (case.root / "training_complete.json").write_text("{}")
    with pytest.raises(HPOBridgeError, match="completed fit"):
        reopen(case, action="validate")


# --- controller: supersede, re-budget and resume through the normal path ---

def test_post_seal_failure_restores_the_receipt_and_later_completes_idempotently(tmp_path):
    case = scope(tmp_path)
    archive = case.receipt.parent / "superseded" / f"{case.receipt.stem}.{AUTHORIZATION}.json"
    archive.parent.mkdir(mode=0o700)
    archive.write_text("obstacle")  # the archive step fails after sealing
    with pytest.raises(HPOBridgeError, match="archive already exists"):
        reopen(case, action="commit")
    (record,) = case.continuation._records()  # progress was sealed
    archive.unlink()
    assert reopen(case, action="restore")["facts"]["restored"] == []
    assert cached(case).status == "failure"  # the failed result is still served
    # A later attempt completes from the sealed record without a new readback.
    result = reopen(case, action="commit")
    assert result["facts"]["continuation_record_sha256"] == canonical_hash(record)
    assert case.evaluator.command_runner.calls == [False, True]
    assert cached(case) is None
    # Restoring before the store record exists serves the failed outcome again.
    restored = reopen(case, action="restore")["facts"]["restored"]
    assert restored == [case.receipt.name, "trial_result.json"] and cached(case).status == "failure"


def test_completion_accepts_progress_sealed_under_an_earlier_refused_authority(tmp_path):
    case = scope(tmp_path)
    reopen(case, action="commit")
    reopen(case, action="restore")
    other = "b" * 64
    result = reopen_evaluator_scope(case.evaluator, case.bundle, case.root, case.identity, case.adapter,
                                    case.target, other, action="commit")
    assert result["facts"]["sealed_by_sha256"] == AUTHORIZATION
    assert (case.receipt.parent / "superseded" / f"{case.receipt.stem}.{other}.json").is_file()


class FakePhaseEvaluator:
    """Real controller/store/budget; only the trainer boundary is replaced."""

    def __init__(self):
        self.calls, self.outcomes, self.reopens, self.refuse, self.restores = [], [], [], {}, []
        self.archived = set()

    @staticmethod
    def request_identity(bundle, config, **kwargs):
        return {"recipe_id": bundle.recipe_id, "seed": kwargs["seed"], "split_name": kwargs["split_name"]}

    def __call__(self, bundle, config, **kwargs):
        self.calls.append(kwargs["logical_attempt_id"])
        return self.outcomes.pop(0)

    def reopen_failed_confirmation(self, bundle, config, *, action, target, authorization_sha256, **kwargs):
        scope_id = target["experiment_id"]
        if action == "restore":
            self.restores.append(scope_id)
            self.archived.discard(scope_id)
            return {"facts": {"restored": []}}
        self.reopens.append((action, scope_id))
        failure = self.refuse.get((action, scope_id))
        if action == "commit":
            self.archived.add(scope_id)  # archive happens before a late failure
        if failure is not None:
            raise failure() if isinstance(failure, type) else failure
        facts = {"logical_attempt_id": "attempt"}
        if action == "commit":
            facts.update(continuation_record_sha256="c" * 64, checkpoint_sha256="d" * 64)
        return {"outcome": self.failed, "facts": facts}


def outcome(status, **metrics):
    return TrialOutcome(
        metrics=metrics, status=status,
        failure_reason=None if status == "success" else "confirmation training exited 1: alarm",
        resource_usage=ResourceProfile(cpu_hours=0.00001, wall_time_seconds=0.05, cpu_count=1, accelerator_count=0),
        execution_evidence={"trusted_runner.training.request_identity": REQUEST,
                            "trusted_runner.training.resource_receipt_hash": "3" * 64})


@pytest.fixture
def failed_scope(tmp_path):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "functional"))
    import regression_support  # pylint: disable=import-outside-toplevel
    from tao_automl.discovery.hpo_bridge import HPORunResult
    controller, _ = regression_support.controller(tmp_path)
    pid = controller.problem.problem_id
    controller.store.put_problem(controller.problem, controller.adapter.spec)
    controller.store.put_recipe(pid, controller._baseline_bundle())
    bundle = controller.store.get_recipe(pid, "baseline")
    split, purpose, fold = controller._confirmation_targets()[0]
    hpo = HPORunResult(recipe_id="baseline", algorithm="same-protocol-baseline", workspace=str(tmp_path / "ws"),
                       run_kind="confirmation_baseline", trials=(), best_metrics={},
                       best_config=bundle.resolved_base_config, best_rec_id=None, completed=True,
                       sufficiently_faithful_runs=0, state_fingerprint="0" * 64)
    evaluator = FakePhaseEvaluator()
    evaluator.failed = outcome("failure")
    controller.phase_evaluator = evaluator

    def evaluate(seed=3):
        return controller._evaluate_phase_target(
            bundle, hpo, phase="confirmation", result_phase="confirmation_baseline",
            split_name=split, split_purpose=purpose, seed=seed, fold=fold, checkpoint=None)

    failed, targets = {}, {}
    for seed in (3, 7):
        evaluator.outcomes.append(evaluator.failed)
        failed[seed] = evaluate(seed)
        with controller.store._connection() as connection:
            content_hash = connection.execute("SELECT content_hash FROM experiments WHERE experiment_id=?",
                                              (failed[seed].experiment_id,)).fetchone()[0]
        targets[seed] = target(experiment_id=failed[seed].experiment_id, failed_result_hash=content_hash,
                               request_id=f"{seed}" * 64)
    return SimpleNamespace(controller=controller, evaluator=evaluator, evaluate=evaluate, failed=failed[3],
                           failures=failed, target=targets[3], targets=targets, pid=pid,
                           allocation=f"confirmation-baseline-{split}-None-3")


def authorize(case, *targets, withdraw=(), **changes):
    targets = targets or ({**case.target, **changes},)
    case.controller.confirmation_retry_policy = ConfirmationRetryPolicy.from_dict({
        "version": 1, "problem_id": case.pid, "reason": "interrupted by an allocated node failure",
        "targets": list(targets), **({"withdraw": list(withdraw)} if withdraw else {})})
    confirmation_retry.bind_policy(case.controller)
    return canonical_hash(case.controller.confirmation_retry_policy.to_dict())


def rows(case, sql, *parameters):
    with case.controller.store._connection() as connection:
        return [dict(row) for row in connection.execute(sql, parameters).fetchall()]


def refusals(case):
    return {intent["target"]["experiment_id"]: intent
            for intent in confirmation_retry.refusals(case.controller.store, case.pid).values()}


def visible(case):
    return sorted(item.experiment_id for item in case.controller.store.list_experiments(
        case.pid, recipe_id="baseline", phase="confirmation_baseline"))


def test_failed_scope_stays_terminal_without_authority(failed_scope):
    case = failed_scope
    assert case.failed.status.value == "failed"
    assert case.evaluate() == case.failed
    assert case.evaluator.calls == [case.allocation, case.allocation.replace("-3", "-7")]


def test_reopen_charges_a_new_allocation_and_supersedes_without_deleting(failed_scope):
    case = failed_scope
    before = rows(case, "SELECT * FROM stage_claims WHERE scope_id=?", case.failed.experiment_id)
    spent = dict(case.controller.budget.get(case.allocation).actual)
    authorize(case)
    case.evaluator.outcomes.append(outcome("success", rmse=0.25, mae=0.2))
    result = case.evaluate()
    reopened = case.failed.experiment_id + "-reopen-1"
    assert result.experiment_id == reopened and result.status.value == "completed"
    assert [action for action, _ in case.evaluator.reopens] == ["validate", "commit"]
    # A new, separately charged reservation; the consumed one is unchanged.
    assert case.evaluator.calls[-1] == case.allocation + "-retry-1"
    assert dict(case.controller.budget.get(case.allocation).actual) == spent
    assert case.controller.budget.get(case.allocation + "-retry-1").outcome is not None
    # The failed row and its completed claim are retained, only hidden.
    assert len(rows(case, "SELECT * FROM experiments WHERE experiment_id=?", case.failed.experiment_id)) == 1
    assert rows(case, "SELECT * FROM stage_claims WHERE scope_id=?", case.failed.experiment_id) == before
    assert visible(case) == sorted([reopened, case.failures[7].experiment_id])
    assert case.failed.experiment_id in {item.experiment_id for item in case.controller.store.list_experiments(
        case.pid, recipe_id="baseline", include_superseded=True)}
    events = rows(case, "SELECT action, entity_kind FROM audit_events WHERE entity_kind LIKE 'operator_confirmation%'")
    assert {(e["action"], e["entity_kind"]) for e in events} == {
        ("authorized", confirmation_retry.POLICY_KIND), ("reopened", confirmation_retry.KIND)}
    (chain,) = confirmation_retry.load(case.controller.store, case.pid).values()
    assert chain[0]["intent"]["superseded_stage"]["output_hash"] == canonical_hash(case.failed)
    # Idempotent afterwards: no second reopen, evaluator call or allocation.
    calls = list(case.evaluator.calls)
    assert case.evaluate() == result
    assert len(case.evaluator.reopens) == 2 and case.evaluator.calls == calls
    assert case.evaluator.restores == []


def test_reopened_scope_records_a_further_failure_under_its_own_identity(failed_scope):
    case = failed_scope
    authorize(case)
    case.evaluator.outcomes.append(outcome("failure"))
    result = case.evaluate()
    assert result.experiment_id.endswith("-reopen-1") and result.status.value == "failed"
    assert case.evaluate() == result  # no automatic further retry


REFUSALS = {
    "store": (None, "ConfirmationRetryError"),  # decision recorded after bind
    "evaluator": (("validate", HPOBridgeError("interrupted training has no latest-progress checkpoint")),
                  "HPOBridgeError"),
    "ledger": (("validate", ExecutionBackendError("a training failure stays terminal")), "ExecutionBackendError"),
    "rebuild": ("rebuild", "ConfirmationRetryError"),
    "collection": (("commit", ExecutionBackendError("collected host deadline is not an interruption")),
                   "ExecutionBackendError"),
    "post_seal": (("commit", HPOBridgeError("confirmation retry archive already exists")), "HPOBridgeError"),
}


@pytest.mark.parametrize("kind", sorted(REFUSALS))
def test_each_refusal_is_recorded_once_and_never_blocks_the_run_or_other_scopes(failed_scope, kind):
    case = failed_scope
    failure, reason_class = REFUSALS[kind]
    authorize(case, case.target, case.targets[7])
    if kind == "store":
        case.controller.store.put_artifact(case.pid, "confirmation_decision", "baseline", {"decision": "x"})
    elif kind == "rebuild":
        case.evaluator.failed = outcome("failure", rmse=1.0)
    else:
        case.evaluator.refuse[(failure[0], case.failed.experiment_id)] = failure[1]
    assert case.evaluate() == case.failed  # the run continues with the original failed result
    refusal = refusals(case)[case.failed.experiment_id]
    assert refusal["reason_class"] == reason_class and refusal["phase"] == "apply"
    if kind in {"collection", "post_seal"}:
        assert case.evaluator.restores == [case.failed.experiment_id]
        assert case.failed.experiment_id not in case.evaluator.archived
    attempts = len(case.evaluator.reopens)
    for _ in range(2):  # later resumes see the refusal and do not retry
        assert case.evaluate() == case.failed
    assert len(case.evaluator.reopens) == attempts
    assert len(rows(case, "SELECT * FROM audit_events WHERE action='refused'")) == 1
    if kind == "store":
        return  # a decision now covers every baseline scope
    case.evaluator.failed = outcome("failure")
    case.evaluator.refuse.clear()
    case.evaluator.outcomes.append(outcome("success", rmse=0.25, mae=0.2))
    assert case.evaluate(7).experiment_id.endswith("-reopen-1")  # the other target still reopens


def test_store_write_failure_after_archive_restores_and_refuses(failed_scope, monkeypatch):
    case = failed_scope
    authorize(case)
    original = confirmation_retry._insert

    def failing(store, connection, kind, artifact_id, record):
        if kind == confirmation_retry.KIND:
            raise OSError("disk full")
        return original(store, connection, kind, artifact_id, record)

    monkeypatch.setattr(confirmation_retry, "_insert", failing)
    assert case.evaluate() == case.failed
    assert case.evaluator.restores == [case.failed.experiment_id]
    assert refusals(case)[case.failed.experiment_id]["reason_class"] == "OSError"
    assert confirmation_retry.load(case.controller.store, case.pid) == {}


def test_transient_collection_defers_boundedly_then_refuses(failed_scope):
    from tao_automl.discovery.recovery import DeferredTerminalObservationError
    case = failed_scope
    authorize(case)
    case.evaluator.refuse[("commit", case.failed.experiment_id)] = DeferredTerminalObservationError(
        "terminal staged output readback is incomplete")
    for _ in range(confirmation_retry.MAX_DEFERRALS - 1):
        with pytest.raises(DeferredTerminalObservationError):
            case.evaluate()
        assert case.failed.experiment_id not in refusals(case)
    assert case.evaluate() == case.failed  # bound reached: recorded refusal, run continues
    refusal = refusals(case)[case.failed.experiment_id]
    assert refusal["deferrals"] == confirmation_retry.MAX_DEFERRALS
    assert refusal["reason_class"] == "DeferredTerminalObservationError"
    assert len(case.evaluator.restores) == confirmation_retry.MAX_DEFERRALS
    assert case.evaluate() == case.failed and not case.evaluator.archived


def test_transient_deferral_then_success_completes(failed_scope):
    from tao_automl.discovery.recovery import DeferredTerminalObservationError
    case = failed_scope
    authorize(case)
    case.evaluator.refuse[("commit", case.failed.experiment_id)] = DeferredTerminalObservationError("timeout")
    with pytest.raises(DeferredTerminalObservationError):
        case.evaluate()
    case.evaluator.refuse.clear()
    case.evaluator.outcomes.append(outcome("success", rmse=0.25, mae=0.2))
    assert case.evaluate().experiment_id.endswith("-reopen-1")


@pytest.mark.parametrize("changes", [
    {"failed_result_hash": "9" * 64}, {"experiment_id": "confirmation-baseline-confirmation-99-none"},
])
def test_bind_time_mismatch_records_a_refusal_instead_of_authority(failed_scope, changes):
    case = failed_scope
    authorize(case, {**case.target, **changes}, case.targets[7])
    (refusal,) = refusals(case).values()
    assert refusal["phase"] == "bind" and refusal["reason_class"] == "ConfirmationRetryError"
    assert case.evaluate() == case.failed and case.evaluator.reopens == []
    case.evaluator.outcomes.append(outcome("success", rmse=0.25, mae=0.2))
    assert case.evaluate(7).experiment_id.endswith("-reopen-1")


def test_decided_scope_is_refused_at_bind(failed_scope):
    case = failed_scope
    case.controller.store.put_artifact(case.pid, "confirmation_rejection", "baseline", {"confirmed": False})
    authorize(case)
    assert refusals(case)[case.failed.experiment_id]["phase"] == "bind"
    assert case.evaluate() == case.failed and case.evaluator.reopens == []


def test_refused_target_can_be_corrected_by_a_new_policy(failed_scope):
    case = failed_scope
    authorize(case, failed_outcome_hash="8" * 64)
    case.evaluator.refuse[("validate", case.failed.experiment_id)] = HPOBridgeError("outcome differs")
    assert case.evaluate() == case.failed
    case.evaluator.refuse.clear()
    authorize(case)  # corrected
    case.evaluator.outcomes.append(outcome("success", rmse=0.25, mae=0.2))
    assert case.evaluate().experiment_id.endswith("-reopen-1")


def test_pending_target_can_be_superseded_or_withdrawn(failed_scope):
    case = failed_scope
    first = authorize(case, case.target, case.targets[7])
    authorize(case, {**case.target, "failed_outcome_hash": "8" * 64}, withdraw=[case.targets[7]["experiment_id"]])
    found = refusals(case)
    assert found[case.failed.experiment_id]["policy_hash"] == first
    assert found[case.failed.experiment_id]["reason_class"] == "OperatorSuperseded"
    assert found[case.failures[7].experiment_id]["reason_class"] == "OperatorWithdrawn"
    assert case.evaluate(7) == case.failures[7] and case.evaluator.reopens == []
    authorize(case, {**case.target, "failed_outcome_hash": "8" * 64})  # identical policy: idempotent
    assert len(refusals(case)) == 2


def test_policy_for_another_problem_is_refused_without_persisting(failed_scope):
    case = failed_scope
    with pytest.raises(confirmation_retry.ConfirmationRetryError, match="another problem"):
        case.controller.confirmation_retry_policy = ConfirmationRetryPolicy.from_dict({
            "version": 1, "problem_id": "other", "reason": "r", "targets": [case.target]})
        confirmation_retry.bind_policy(case.controller)
    assert confirmation_retry.policies(case.controller.store, case.pid) == ()


def test_tampered_refusal_record_fails_authentication(failed_scope):
    case = failed_scope
    authorize(case, failed_result_hash="9" * 64)
    with case.controller.store._transaction() as connection:
        row = connection.execute("SELECT rowid, payload_json FROM artifacts WHERE artifact_kind=?",
                                 (confirmation_retry.REFUSAL_KIND,)).fetchone()
        payload = json.loads(row["payload_json"])
        payload["intent"]["reason_class"] = "rewritten"
        connection.execute("UPDATE artifacts SET payload_json=?, content_hash=? WHERE rowid=?",
                           (json.dumps(payload), canonical_hash(payload), row["rowid"]))
    with pytest.raises(Exception, match="authentication failed"):
        confirmation_retry.refusals(case.controller.store, case.pid)


def test_tampered_retry_record_fails_authentication(failed_scope):
    case = failed_scope
    authorize(case)
    case.evaluator.outcomes.append(outcome("success", rmse=0.25, mae=0.2))
    case.evaluate()
    with case.controller.store._transaction() as connection:
        row = connection.execute("SELECT rowid, payload_json FROM artifacts WHERE artifact_kind=?",
                                 (confirmation_retry.KIND,)).fetchone()
        payload = json.loads(row["payload_json"])
        payload["intent"]["reason"] = "rewritten"
        connection.execute("UPDATE artifacts SET payload_json=?, content_hash=? WHERE rowid=?",
                           (json.dumps(payload), canonical_hash(payload), row["rowid"]))
    with pytest.raises(Exception, match="authentication failed"):
        case.controller.store.list_experiments(case.pid)


@pytest.mark.parametrize("argv", [
    ["run", "--mode", "discovery", "--confirmation-retry-policy", "policy.json"],
    ["resume", "--mode", "discovery", "--confirmation-retry-policy", "policy.json"],
    ["run", "--mode", "hpo", "--confirmation-retry-policy", "policy.json"],
])
def test_cli_accepts_confirmation_retry_only_on_discovery_resume_execute(argv, capsys):
    from tao_automl import cli
    assert cli.main(argv) == 2
    assert "confirmation retry" in capsys.readouterr().err


# --- serial scheduling keeps one live job per recipe worker -------------------

def test_scheduling_is_identity_without_operator_reopen(failed_scope):
    case = failed_scope
    ids = [case.failures[3].experiment_id, case.failures[7].experiment_id, "confirmation-baseline-x-9-none"]
    assert confirmation_retry.scheduling_order(case.controller.store, case.pid, ids) == (0, 1, 2)


def test_named_and_reopened_scopes_run_after_every_other_scope(failed_scope):
    case = failed_scope
    first, second = case.failures[3].experiment_id, case.failures[7].experiment_id
    ids = [first, "confirmation-baseline-a-5-none", second, "confirmation-baseline-b-9-none"]
    authorize(case)  # names seed 3 only
    assert confirmation_retry.scheduling_order(case.controller.store, case.pid, ids) == (1, 2, 3, 0)
    case.evaluator.outcomes.append(outcome("success", rmse=0.25, mae=0.2))
    case.evaluate()  # seed 3 now owns a reopen chain; it stays last after consumption
    assert confirmation_retry.scheduling_order(case.controller.store, case.pid, ids) == (1, 2, 3, 0)


def test_controller_drives_reopened_scope_last_and_keeps_protocol_order(failed_scope, monkeypatch):
    case = failed_scope
    authorize(case)
    controller = case.controller
    (split, purpose, fold), = controller._confirmation_targets()[:1]
    monkeypatch.setattr(controller, "_confirmation_targets", lambda: ((split, purpose, fold),))
    protocol = tuple(controller.problem.validation_policy.finalist_seeds)
    assert protocol[0] == 3 and len(protocol) > 2
    seeds = []
    results = controller._serial_confirmation_scopes(
        "baseline", lambda split_name, split_purpose, fold, seed: seeds.append(seed) or seed)
    assert seeds == [*protocol[1:], 3]  # only the named scope is deferred
    assert results == protocol
