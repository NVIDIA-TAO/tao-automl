# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Conventional HPO must still launch actual model training through the SDK."""

import json
import sys
from pathlib import Path

from tao_automl.runner import AutoMLRunner
from tao_sdk.platforms.virtualenv import VirtualEnvSDK


def test_hpo_trains_random_forest_on_iris(tmp_path):
    """Fit two real models using installed dependencies, without network access."""
    # Reuse the test environment read-only; only job/state paths are temporary.
    # The SDK launches real child processes, never a mocked training callback.
    runtime = Path(sys.prefix)
    sdk = VirtualEnvSDK(
        venv_path=runtime,
        work_dir=tmp_path / "jobs",
        state_file=tmp_path / "jobs.db",
    )
    runner = AutoMLRunner(
        sdk=sdk,
        skill_dir=Path(__file__).resolve().parents[2] / "examples/virtualenv_random_forest/skill",
        action="train",
        poll_interval=0.01,
    )
    result = runner.run(
        automl_settings={
            "algorithm": "bayesian",
            "metric": "accuracy",
            "direction": "maximize",
            "automl_max_recommendations": 2,
            "automl_delete_intermediate_ckpt": False,
            "run_baseline": False,
            "run_final_evaluation": False,
        },
        automl_hyperparameters=["model.n_estimators", "model.max_depth"],
        workspace_path=str(tmp_path / "automl-state"),
        gpu_count=0,
    )
    assert result["progress"]["completed"] == 2
    assert {item["status"] for item in result["history"]} == {"success"}
    jobs = sdk.list_jobs()
    assert len(jobs) == 2
    measurements = []
    for job in jobs:
        path = Path(job["local_results_dir"]) / "results_dir/metrics.json"
        metrics = json.loads(path.read_text())
        assert 0 <= metrics["accuracy"] <= 1
        assert Path(metrics["python_prefix"]).resolve() == runtime.resolve()
        assert 4 <= metrics["model"]["n_estimators"] <= 12
        assert 1 <= metrics["model"]["max_depth"] <= 5
        measurements.append(metrics)
    assert abs(result["best"]["metric_value"] - max(row["accuracy"] for row in measurements)) < 1e-7
    (tmp_path / "functional_report.json").write_text(json.dumps({
        "workflow": "conventional_hpo",
        "dataset": "sklearn bundled Iris; deterministic 112 train / 38 validation split",
        "algorithm": "bayesian",
        "real_training_jobs": len(jobs),
        "measurements": measurements,
        "best_accuracy": result["best"]["metric_value"],
        "training_and_metrics_are_real": True,
    }, indent=2) + "\n")
