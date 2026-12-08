# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two acceptance runs: real CPU learning, recorded research, no mocked execution."""

import hashlib
import importlib.util
import json
import os
import datetime as dt
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

from tao_automl.cli import main
from tao_automl.discovery.schema import canonical_hash, canonical_json
from tao_automl.discovery.recipe_execution import RecipeExecutionPolicy
from tao_automl.discovery.compute_allowance import ComputeAllowancePolicy
from tao_automl.discovery.job_allowance import JobAllowancePolicy
from tao_automl.discovery.supervisor import supervise
from tao_automl.discovery.recovery import DEFERRED_SUBMISSION_EXIT_CODE

from regression_support import controller as regression_controller


EXAMPLE = Path(__file__).resolve().parents[2] / "examples/learned_classification_discovery/demo.py"
SPEC = importlib.util.spec_from_file_location("learned_classification_example", EXAMPLE)
CLASSIFICATION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CLASSIFICATION)


@pytest.fixture(autouse=True)
def single_cpu():
    """Child trainers inherit the declared one-CPU, zero-GPU allocation."""
    previous = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {min(previous)})
    try:
        yield
    finally:
        os.sched_setaffinity(0, previous)


def checkpoint_hashes(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*.json")
        if path.name in {"metric_best.json", "resume_latest.json"}
        or path.parent.name in {"best", "latest"}
    }


def verify_pipeline(run, summary, workspace, report_path):
    """Check measured end-to-end artifacts, not isolated internal functions."""
    pid = run.problem.problem_id
    assert summary.generations_completed == 2
    assert len(summary.viable_recipe_ids) == 3
    assert summary.confirmed_recipe_ids
    micro = run.store.list_experiments(pid, phase="micro_hpo", for_selection=True)
    full = run.store.list_experiments(pid, phase="full_hpo", for_selection=True)
    assert Counter(row.recipe_id for row in micro) == {
        recipe_id: 2 for recipe_id in summary.viable_recipe_ids
    }
    assert Counter(row.recipe_id for row in full) == {
        recipe_id: 2 for recipe_id in summary.full_hpo_recipe_ids
    }
    metric = run.problem.primary_metric.name
    for row in micro + full:
        assert row.status.value == "completed" and metric in row.metrics
        assert row.resource_usage.accelerator_count == 0
        checkpoint = json.loads(Path(row.checkpoint_latest).read_text())
        assert checkpoint["global_step"] > 0
        assert checkpoint["model"] and checkpoint["optimizer"] and checkpoint["scheduler"]
    for recipe_id in summary.viable_recipe_ids:
        gate = json.loads((workspace / "controller-state/gates" / f"{recipe_id}.json").read_text())
        assert gate["eligible"] and not gate["exact_failure_reasons"]
        statuses = {item["name"]: item["status"] for item in gate["results"]}
        for name in ("full_state_resume", "finite_loss", "optimizer_step", "evaluator_parity"):
            assert statuses[name] == "passed"
    results = list((workspace / "automl-state").glob("*/full_hpo/bayesian/discovery_hpo_result.json"))
    assert len(results) == len(summary.full_hpo_recipe_ids)
    for path in results:
        result = json.loads(path.read_text())
        assert result["completed"] and result["algorithm"] == "bayesian"
        assert len(result["trials"]) == 2
    baseline = run.store.list_experiments(pid, phase="confirmation_baseline", for_selection=True)
    confirmation = run.store.list_experiments(pid, phase="confirmation", for_selection=True)
    seeds = set(run.problem.validation_policy.finalist_seeds)
    assert len(baseline) == len(seeds) and {row.seed for row in baseline} == seeds
    assert confirmation and {row.seed for row in confirmation} == seeds
    assert set(summary.confirmation_decisions) == set(summary.full_hpo_recipe_ids)
    for recipe_id, outcome in summary.confirmation_decisions.items():
        decision = run.store.get_artifact(pid, "confirmation_decision", recipe_id)
        assert decision["execution_completed"]
        assert (outcome == "improved") == (recipe_id in summary.confirmed_recipe_ids)
        assert decision["seeds"] == sorted(seeds)
        assert decision["inconclusive_action"] == "stop"
        if outcome != "improved":
            assert main(["export-recipe", "--workspace", str(workspace), "--problem-id", pid,
                         "--recipe-id", recipe_id, "--destination",
                         str(workspace.parent / "declined-exports" / recipe_id)]) != 0
    assert not any(row.split_purpose.is_test for row in run.store.list_experiments(pid, for_selection=True))
    for recipe_id in summary.confirmed_recipe_ids:
        destination = workspace.parent / "exports" / recipe_id
        assert main(["export-recipe", "--workspace", str(workspace), "--problem-id", pid,
                     "--recipe-id", recipe_id, "--destination", str(destination)]) == 0
        manifest = json.loads((destination / "export_manifest.json").read_text())
        knowledge = json.loads((destination / "discovery_knowledge.json").read_text())
        assert manifest["successful_recipe_export"]
        assert knowledge["export_eligibility"]["scientific_outcome"]["decision"] == "improved"
        assert manifest["knowledge_hash"] == canonical_hash(knowledge)
        checkpoint = manifest["selected_checkpoint"]
        selected = knowledge["selected_checkpoint_identity"]
        assert checkpoint["sha256"] == selected["sha256"]
        copied = (destination / checkpoint["relative_path"]).read_bytes()
        assert copied == Path(selected["path"]).read_bytes()
        assert len(copied) == checkpoint["size_bytes"]
    report = {
        "summary": summary.to_dict(),
        "metric": metric,
        "direction": run.problem.primary_metric.direction.value,
        "experiment_counts": {
            phase: len(run.store.list_experiments(pid, phase=phase, for_selection=False))
            for phase in ("baseline_verification", "micro_hpo", "full_hpo",
                          "confirmation_baseline", "confirmation", "final_evaluation")
        },
        "baseline_mean": sum(row.metrics[metric] for row in baseline) / len(baseline),
        "candidate_means": {
            recipe_id: sum(row.metrics[metric] for row in confirmation if row.recipe_id == recipe_id) / len(seeds)
            for recipe_id in {row.recipe_id for row in confirmation}
        },
        "research_is_recorded": True,
        "training_and_metrics_are_real": True,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")


def verify_restart(original, summary, restarted, research, root):
    before = canonical_hash(original.store.list_experiments(original.problem.problem_id))
    budget = original.budget.snapshot()
    checkpoints = checkpoint_hashes(root)
    assert checkpoints
    assert restarted.execute(resume=True) == summary
    assert not (getattr(research, "requests", ()) or getattr(research, "packets", ()))
    assert canonical_hash(restarted.store.list_experiments(original.problem.problem_id)) == before
    assert restarted.budget.snapshot() == budget
    assert checkpoint_hashes(root) == checkpoints


def classification_training_acceptance(tmp_path):
    """Real training across controller restarts, retaining every completed result."""
    workspace = tmp_path / "run"
    first_wave_path = tmp_path / "first_wave.json"
    if not first_wave_path.exists():
        run, research = CLASSIFICATION.controller(
            workspace, recipe_execution_policy=RecipeExecutionPolicy(max_concurrent_recipes=2),
            job_allowance_policy=JobAllowancePolicy(128, 160, "Bounded functional training and recovery"),
        )
        from tao_automl import cli
        from tao_automl.discovery.recovery import DeferredSubmissionReconciliationError

        def interrupt_after_training(*_args, **_kwargs):
            raise DeferredSubmissionReconciliationError(
                "Functional submission uncertainty after the first real training wave"
            )
        research.run_next_generation = interrupt_after_training
        # Exercise public exception-to-exit classification, then let the real
        # supervisor restart this process and finish actual training. Returning
        # 75 directly previously missed submission errors accidentally mapped
        # to the CLI's fatal exit code 2.
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(cli, "_run", lambda _args: run.execute())
            exit_code = cli.main(["run", "--mode", "discovery", "--execute"])
        assert exit_code == DEFERRED_SUBMISSION_EXIT_CODE
        results = run.store.list_experiments(run.problem.problem_id, phase="micro_hpo")
        assert len(results) == 4 and all(row.status.value == "completed" for row in results)
        first_wave = {
            "pid": os.getpid(),
            "budget": run.budget.snapshot(),
            "input_hash": canonical_hash(run._run_input_payload()),
            "results": {row.experiment_id: canonical_hash(row) for row in results},
            "checkpoints": checkpoint_hashes(workspace),
            "journals": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                         (workspace / "automl-state").glob("*/micro_hpo/bayesian/discovery_trial_journal.json")},
        }
        with first_wave_path.open("x") as stream:
            stream.write(canonical_json(first_wave))
        # Trusted fixture hosting interruption after genuine completed work;
        # the supervisor, not this function, must launch the next process.
        return exit_code
    first_wave = json.loads(first_wave_path.read_text())
    assert os.getpid() != first_wave["pid"]
    previous = first_wave["budget"]
    previous_identity = first_wave["input_hash"]
    previous_checkpoints = first_wave["checkpoints"]
    previous_journals = first_wave["journals"]
    allowance = ComputeAllowancePolicy(
        previous_limits={"cpu_hours": 0.5}, limits={"cpu_hours": 0.75},
        reason="Operator approves completion after inspecting actual training costs",
    )
    run, research = CLASSIFICATION.controller(workspace, compute_allowance_policy=allowance)
    assert canonical_hash(run._run_input_payload()) == previous_identity
    restored = run.budget.snapshot()
    assert {k: v for k, v in restored.items() if k not in {"content_hash", "envelope_fingerprint"}} == {
        k: v for k, v in previous.items() if k not in {"content_hash", "envelope_fingerprint"}
    }
    storage_fault = tmp_path / "storage_fault_verified.json"
    if not storage_fault.exists():
        # A real SQLite CANTOPEN after real training must return the hosting
        # recovery code. Only this fixture's store path is temporarily changed;
        # the original database and trainer/checkpoint bytes remain untouched.
        from tao_automl import cli
        original_path = run.store.path
        try:
            run.store.path = tmp_path / "unavailable-parent" / "discovery.sqlite3"
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(cli, "_run", lambda _args, **_kwargs: run.store.get_latest_budget_snapshot(run.problem.problem_id))
                exit_code = cli.main(["resume", "--mode", "discovery", "--execute"])
            assert exit_code == DEFERRED_SUBMISSION_EXIT_CODE
            assert not run.store.path.parent.exists()
        finally:
            run.store.path = original_path
        assert run.budget.snapshot() == restored
        storage_fault.write_text(canonical_json({"exit_code": exit_code, "cause": "real SQLite CANTOPEN"}))
        return exit_code
    assert run.budget.envelope.max_concurrency == 2 and run.budget.envelope.max_jobs == 160
    plan = run.plan()
    assert plan.maximum_resource_envelope["original_limits"] == {"cpu_hours": 0.5}
    assert plan.maximum_resource_envelope["limits"] == {"cpu_hours": 0.75}
    assert plan.training_jobs_submitted == 0
    assert run.store.get_artifact(run.problem.problem_id, "compute_allowance_policy", "operator") is None
    assert run.store.get_latest_budget_snapshot(run.problem.problem_id) == previous
    summary = run.execute(resume=True)
    assert run.compute_allowance_policy == allowance
    assert run.budget.snapshot()["transitions"][:len(previous["transitions"])] == previous["transitions"]
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
               for path, digest in previous_journals.items())
    assert all(checkpoint_hashes(workspace)[path] == digest for path, digest in previous_checkpoints.items())
    current_results = {row.experiment_id: row for row in run.store.list_experiments(run.problem.problem_id)}
    assert all(canonical_hash(current_results[identity]) == digest
               for identity, digest in first_wave["results"].items())
    assert len(research.packets) == 1
    assert len(research.packets[0].experiment_results) >= 4
    assert all(row.metrics for row in research.packets[0].experiment_results)
    assert not summary.final_evaluation_ids
    for row in run.store.list_experiments(run.problem.problem_id, phase="micro_hpo"):
        checkpoint = json.loads(Path(row.checkpoint_latest).read_text())
        assert checkpoint["global_step"] == 48
        assert checkpoint["epoch"] == checkpoint["scheduler"]["horizon"] == 12
        assert any(value != 0 for value in checkpoint["model"]["weights"])
    verify_pipeline(run, summary, workspace, tmp_path / "functional_report.json")
    for phase in ("micro_hpo", "full_hpo"):
        trials = []
        for path in (workspace / "automl-state").glob(f"*/{phase}/bayesian/discovery_trial_journal.json"):
            trials.extend((path.parent.parent.parent.name, row)
                          for row in json.loads(path.read_text())["trials"])
        assert any(
            left_id != right_id
            and max(dt.datetime.fromisoformat(left["started_at"]), dt.datetime.fromisoformat(right["started_at"]))
            < min(dt.datetime.fromisoformat(left["completed_at"]), dt.datetime.fromisoformat(right["completed_at"]))
            for left_id, left in trials for right_id, right in trials
        ), f"{phase} never overlapped independent real-training recipes"
    restarted, replay = CLASSIFICATION.controller(workspace)
    assert restarted.compute_allowance_policy == allowance
    verify_restart(run, summary, restarted, replay, tmp_path)
    with pytest.raises(ValueError, match="cannot change or reset"):
        CLASSIFICATION.controller(workspace, compute_allowance_policy=ComputeAllowancePolicy(
            previous_limits={"cpu_hours": 0.5}, limits={"cpu_hours": 1.0}, reason="Changed limit",
        ))
    return 0


def test_classification_training_end_to_end(tmp_path, monkeypatch):
    """The same acceptance run, now hosted and resumed by the real supervisor."""
    # Use the installed package, including its canonical shared-core mapping.
    # Forcing src/ ahead of it hides the wheel's private _shared modules.
    search_path = (str(Path(__file__).parent), os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(value for value in search_path if value))
    arguments = ["run", "--execute", "--workspace", str(tmp_path)]
    # No hosting deadline: the supervisor hosts the campaign until it completes.
    policy = dict(state_directory=tmp_path / "hosting", max_restarts=256,
                  backoff_seconds=0, controller_module="test_training")
    assert supervise(arguments, **policy) == 0
    with sqlite3.connect(tmp_path / "hosting/supervisor.sqlite3") as connection:
        assert connection.execute("SELECT restarts,phase,returncode FROM state").fetchone() == (2, "complete", 0)
        starts = connection.execute("SELECT payload FROM events WHERE event='controller_started'").fetchall()
        assert [json.loads(row[0])["restart"] for row in starts] == [0, 1, 2]
        count = connection.execute("SELECT count(*) FROM events").fetchone()[0]
    # Completed hosting replay neither retrains nor consumes another retry.
    assert supervise(arguments, **policy) == 0
    with sqlite3.connect(tmp_path / "hosting/supervisor.sqlite3") as connection:
        assert connection.execute("SELECT count(*) FROM events").fetchone()[0] == count
    with pytest.raises(ValueError, match="recovery envelope changed"):
        supervise(arguments, **{**policy, "max_restarts": 257})
    with pytest.raises(ValueError, match="recovery envelope changed"):
        supervise(arguments, **{**policy, "deadline_epoch": time.time() + 300})


def test_regression_training_end_to_end(tmp_path):
    run, research = regression_controller(tmp_path)
    summary = run.execute()
    assert len(research.requests) == 14
    synthesis = next(request for request in research.requests if request.role.value == "next_generation_synthesizer")
    context = json.loads(synthesis.context_json)
    assert context["authoritative_composition_candidates"]
    assert context["research_evidence_packet"]["experiment_results"]
    assert len(summary.final_evaluation_ids) == 1
    assert run.store.get_artifact(run.problem.problem_id, "selection_manifest", "frozen")
    for row in run.store.list_experiments(run.problem.problem_id, phase="micro_hpo"):
        checkpoint = json.loads(Path(row.checkpoint_latest).read_text())
        assert checkpoint["model"] == checkpoint["config"]["estimator"]["coefficients"]
        trajectory = checkpoint["config"]["fitted_measurements"]["trajectory"]
        assert len(trajectory) > 1
        assert trajectory[0]["measurements"]["rmse"] != trajectory[-1]["measurements"]["rmse"]
    verify_pipeline(run, summary, tmp_path / "run", tmp_path / "functional_report.json")
    restarted, replay = regression_controller(tmp_path)
    verify_restart(run, summary, restarted, replay, tmp_path)


if __name__ == "__main__":
    # Fixed operator fixture entry point; never an LLM-provided module/command.
    arguments = sys.argv[1:]
    if arguments[-1:] == ["--recover-submissions"]:
        assert arguments[0] == "resume"
        arguments = arguments[:-1]
    assert len(arguments) == 4 and arguments[0] in {"run", "resume"}
    assert arguments[1:3] == ["--execute", "--workspace"]
    raise SystemExit(classification_training_acceptance(Path(arguments[3])))
