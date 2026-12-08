# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Consented allocated node failure of sealed-lineage training continues from progress."""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tao_automl.discovery import slurm_node_failure
from tao_automl.discovery.execution import ExecutionBackendError
from tao_automl.discovery.hpo_bridge import (
    CommandRecipeTrialEvaluator, CommandRunResult, HPOBridgeError, _checkpoint_path_identity)
from tao_automl.discovery.recovery import CheckpointContinuationError, TerminalInterruptionError
from tao_automl.discovery.slurm_execution import SlurmCommandRunner
from tao_automl.discovery.training_continuation import TrainingContinuation

from slurm_terminal_harness import ATTEMPT, FINGERPRINT, REQUEST, Harness, accepted_node_failure, receipt

POLICY = {"version": 1, "max_evaluation_retries": 1, "reason": "operator approved"}


@pytest.fixture(autouse=True)
def authenticated_census(monkeypatch):
    # The full v6 node-failure census is validated elsewhere; keep its result.
    monkeypatch.setattr(slurm_node_failure, "from_job", accepted_node_failure)


def node_failure(*, training=2, intent=True, evaluation=False, prelaunch=False):
    harness = Harness(receipt(node_failure=True, prelaunch=prelaunch))
    if training is not False:
        harness.consent(training=training)
    if intent:
        harness.mark_training()
    if evaluation:
        harness.mark_evaluation()
    return harness


# --- policy -----------------------------------------------------------------

def test_original_policy_schema_remains_evaluation_only():
    assert slurm_node_failure.policy(dict(POLICY)) == POLICY


def test_policy_accepts_finite_training_consent():
    value = {**POLICY, "max_training_continuations": 3}
    assert slurm_node_failure.policy(value) == value


@pytest.mark.parametrize("count", [0, -1, 256, True, 1.0, "2", None])
def test_policy_rejects_unbounded_or_untyped_training_consent(count):
    with pytest.raises(ExecutionBackendError):
        slurm_node_failure.policy({**POLICY, "max_training_continuations": count})


def test_policy_rejects_unknown_fields():
    with pytest.raises(ExecutionBackendError):
        slurm_node_failure.policy({**POLICY, "max_training_retries": 1})


def test_configure_keeps_receipt_policy_and_stores_training_consent_separately():
    harness = Harness(receipt(node_failure=True))
    harness.consent(training=2)
    assert harness.state[("node-failure-recovery", FINGERPRINT)] == {
        "policy": POLICY, "options_fingerprint": FINGERPRINT}
    assert harness.state[("training-node-failure-recovery", FINGERPRINT)] == {
        "version": 1, "max_training_continuations": 2, "reason": POLICY["reason"],
        "options_fingerprint": FINGERPRINT}
    assert slurm_node_failure.training_limit(harness.runner, None) == 2


def test_training_consent_extends_existing_evaluation_consent():
    harness = Harness(receipt(node_failure=True))
    harness.consent()
    assert slurm_node_failure.training_limit(harness.runner, None) is None
    harness.consent(training=1)
    harness.consent()  # the original policy file stays valid afterwards
    assert slurm_node_failure.training_limit(harness.runner, None) == 1


def test_training_consent_is_immutable():
    harness = Harness(receipt(node_failure=True))
    harness.consent(training=1)
    with pytest.raises(AssertionError, match="overwrite"):
        harness.consent(training=2)


def test_receipt_must_embed_only_the_evaluation_policy():
    raw = {key: None for key in slurm_node_failure.source.RECEIPT_FIELDS}
    raw.update(provenance=slurm_node_failure.PROVENANCE, accounting_profile=slurm_node_failure.PROFILE,
               terminal_cause="Error", recovery={
                   "policy": {**POLICY, "max_training_continuations": 1}, "options_fingerprint": "a" * 64,
                   "source_accounting_profile": slurm_node_failure.source.PROFILE, "request_identity": "b" * 64,
                   "contract_sha256": "c" * 64, "capability_sha256": "d" * 64, "queue_observations": [],
                   "owner": {}})
    with pytest.raises(ExecutionBackendError, match="only the evaluation recovery policy"):
        slurm_node_failure.validate_receipt(raw, sdk_job_id="x", cpu_count=1, gpu_count=1,
                                            created_at_epoch=0, deadline_epoch=1)


# --- runner classification ------------------------------------------------

def test_consented_training_node_failure_is_a_collected_interruption():
    harness = node_failure()
    with pytest.raises(TerminalInterruptionError) as raised:
        harness.terminal()
    error = raised.value
    evidence = error.result.execution_evidence
    assert error.interruption_kind == "TrainingNodeFailure"
    assert error.logical_attempt_id == ATTEMPT
    assert error.result.returncode == 1
    assert evidence["node_failure_recovery_sha256"] == evidence["resource_receipt_hash"]
    assert evidence["training_node_failure_continuation_limit"] == "2"
    assert harness.collected == ["Error"]  # staged latest progress is read back
    assert harness.row["returncode"] == 1 and harness.row["timed_out"] == 0


@pytest.mark.parametrize("setup", [
    {"training": False}, {"training": None}, {"intent": False},
])
def test_training_node_failure_without_consent_or_intent_stays_terminal(setup):
    harness = node_failure(**setup)
    result = harness.terminal()
    assert result.returncode == 1
    assert "interruption_kind" not in result.execution_evidence
    assert harness.collected == []


def test_evaluation_node_failure_is_unchanged():
    harness = node_failure(evaluation=True)
    with pytest.raises(TerminalInterruptionError) as raised:
        harness.terminal()
    assert raised.value.interruption_kind == "EvaluationNodeFailure"
    assert "training_node_failure_continuation_limit" not in raised.value.result.execution_evidence
    assert harness.collected == []


def test_prelaunch_node_failure_remains_startup_recovery():
    harness = node_failure(prelaunch=True)
    with pytest.raises(TerminalInterruptionError) as raised:
        harness.terminal()
    assert raised.value.interruption_kind == "StartupNodeFailure"
    assert harness.collected == []


def test_unauthenticated_census_stays_terminal():
    harness = Harness(receipt(node_failure=False))
    harness.consent(training=2)
    harness.mark_training()
    assert harness.terminal().returncode == 1
    assert harness.collected == []


def test_training_intent_must_match_its_command():
    harness = node_failure()
    harness.state[("training-dispatch-authority", REQUEST)]["logical_attempt_id"] = "other"
    with pytest.raises(ExecutionBackendError, match="intent differs"):
        harness.terminal()


def test_training_intent_is_registered_only_before_first_submission():
    harness = Harness(receipt())
    request = SimpleNamespace(logical_attempt_id=ATTEMPT)
    harness.runner._register_training(None, request, harness.row, False)
    assert ("training-dispatch-authority", REQUEST) not in harness.state
    harness.runner._register_training(None, request, harness.row, True)
    harness.runner._register_training(None, request, harness.row, False)
    assert harness.state[("training-dispatch-authority", REQUEST)]["logical_attempt_id"] == ATTEMPT


def test_training_intent_cannot_join_evaluation_role():
    runner = object.__new__(SlurmCommandRunner)
    with pytest.raises(ExecutionBackendError, match="another command role"):
        runner.run(SimpleNamespace(), evaluation_recovery={}, training_recovery=True)


def interruption(kind="TrainingNodeFailure", *, attempt=ATTEMPT, limit="1", digest="e" * 64):
    evidence = {"request_identity": REQUEST, "resource_receipt_hash": "e" * 64,
                "interruption_kind": kind, "node_failure_recovery_sha256": digest}
    if limit is not None:
        evidence["training_node_failure_continuation_limit"] = limit
    return TerminalInterruptionError("interrupted", scheduler_state="Error", logical_attempt_id=attempt,
                                     result=CommandRunResult(returncode=1, execution_evidence=evidence))


def test_recovery_accepts_authenticated_training_node_failure_only():
    assert interruption().interruption_kind == "TrainingNodeFailure"
    with pytest.raises(ValueError):
        interruption(digest="0" * 64)


# --- sealed continuation lineage ------------------------------------------

class Evaluator:
    timeout_seconds = 14400.0

    def __init__(self, root, failures):
        self.root, self.failures, self.calls = root, failures, []
        self.key = os.urandom(32)

    def _training_command_receipt_path(self, bundle, root, *, receipt_kind, input_identity_hash):
        return self.root / "receipts" / "training.json"

    def _local_authentication_key(self, bundle, *, create):
        return self.key

    _write_json = staticmethod(CommandRecipeTrialEvaluator._write_json)

    def _run(self, argv, cwd, environment, **kwargs):
        self.calls.append(kwargs)
        raise self.failures.pop(0)

    def _checkpoint_roles(self, adapter, output):
        latest = output / "latest.ckpt"
        return None, (SimpleNamespace(path=str(latest)) if latest.exists() else None)

    def _snapshot_resume_checkpoint(self, adapter, latest, destination):
        mount = destination / _checkpoint_path_identity(latest)["sha256"]
        mount.mkdir(parents=True, exist_ok=True)
        copy = mount / latest.name
        copy.write_bytes(latest.read_bytes())
        return copy, mount


def lineage(tmp_path, failures):
    (tmp_path / "receipts").mkdir(mode=0o700)
    evaluator = Evaluator(tmp_path, failures)
    continuation = TrainingContinuation(evaluator, SimpleNamespace(content_hash="h" * 64),
                                        tmp_path / "trial", "i" * 64)
    adapter = SimpleNamespace(
        spec=SimpleNamespace(checkpoint_policy=SimpleNamespace(supports_full_state_resume=True,
                                                               resume_argv=("--resume",))),
        check_checkpoint_compatibility=lambda path: SimpleNamespace(compatible=True, reason=""))
    return evaluator, continuation, adapter


def run_attempt(continuation, adapter, output, attempt_id):
    output.mkdir(parents=True, exist_ok=True)
    attempt = SimpleNamespace(attempt_id=attempt_id, deadline_epoch_seconds=20000.0)
    layout = SimpleNamespace(output=output, label="recipe-training", checkpoint=None, checkpoint_mount=None)
    return continuation.execute(adapter, attempt, layout, ("train",), Path("/"), {},
                                prepared=False, recovery_only=False)


def test_training_node_failure_seals_latest_progress_for_continuation(tmp_path):
    evaluator, continuation, adapter = lineage(tmp_path, [interruption(limit="2")])
    output = tmp_path / "trial" / "train"
    output.mkdir(parents=True)
    (output / "latest.ckpt").write_bytes(b"progress")
    with pytest.raises(CheckpointContinuationError):
        run_attempt(continuation, adapter, output, ATTEMPT)
    assert evaluator.calls == [{"attempt": evaluator.calls[0]["attempt"], "training_recovery": True}]
    (record,) = continuation._records()
    assert record["scheduler_state"] == "TrainingNodeFailure"
    assert record["checkpoint"] is not None and record["checkpoint_mount"] is not None
    assert record["command_result"]["execution_evidence"]["interruption_kind"] == "TrainingNodeFailure"


def test_training_node_failure_without_progress_is_not_a_fresh_fit(tmp_path):
    _, continuation, adapter = lineage(tmp_path, [interruption()])
    with pytest.raises(HPOBridgeError, match="no latest-progress checkpoint"):
        run_attempt(continuation, adapter, tmp_path / "trial" / "train", ATTEMPT)
    assert continuation._records() == []


def test_training_node_failure_bound_returns_the_terminal_failure(tmp_path):
    second = "attempt-2"
    _, continuation, adapter = lineage(tmp_path, [interruption(limit="1"),
                                                  interruption(attempt=second, limit="1")])
    first_output = tmp_path / "trial" / "train"
    first_output.mkdir(parents=True)
    (first_output / "latest.ckpt").write_bytes(b"progress")
    with pytest.raises(CheckpointContinuationError):
        run_attempt(continuation, adapter, first_output, ATTEMPT)
    second_output = continuation.layout(adapter, second).output
    second_output.mkdir(parents=True)
    (second_output / "latest.ckpt").write_bytes(b"more progress")
    result = run_attempt(continuation, adapter, second_output, second)
    assert result.returncode == 1  # exactly the unconsented terminal outcome
    assert [row["attempt_id"] for row in continuation._records()] == [ATTEMPT]
    with pytest.raises(HPOBridgeError, match="exceed operator consent"):
        continuation.retain(adapter, second, second_output, interruption(attempt=second, limit="1"))


@pytest.mark.parametrize("limit", [None, "0", "256", "x"])
def test_training_node_failure_requires_a_finite_bound(tmp_path, limit):
    _, continuation, _ = lineage(tmp_path, [])
    error = interruption(limit=limit)
    with pytest.raises(HPOBridgeError, match="finite operator continuation bound"):
        continuation.training_node_failures_exhausted(error)



@pytest.mark.parametrize("prelaunch,expected", [(False, True), (True, False)])
def test_reconciliation_classifies_only_allocated_training_failure(prelaunch, expected):
    from tao_automl.discovery.schema import canonical_hash
    scheduler = receipt(node_failure=True, prelaunch=prelaunch)
    job = {"scheduler_resource_receipt": scheduler, "scheduler_resource_receipt_sha256": canonical_hash(scheduler),
           "state": "Error", "returncode": 1}
    assert slurm_node_failure.training_from_job(job) is expected
    assert slurm_node_failure.startup_from_job(job) is (not expected)
