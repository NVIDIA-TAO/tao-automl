# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator-owned feasibility harness for the regression fixture."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import sys
from pathlib import Path


def _sha256_file(path: Path) -> str:
    """Hash a checkpoint without reading the whole artifact into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    """Run independently trusted feasibility checks for a compiled recipe."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(source))
    core = importlib.import_module("tiny_regression.core")
    objective = importlib.import_module("tiny_regression.training_objective")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))

    core.write_checkpoints(config, output)
    before = core.read_config(output / "progress" / "resume_latest.json")
    feature, target = core.rows(config["inputs"]["training_file"])[0]
    coefficients = config["estimator"]["coefficients"]
    prediction = coefficients["slope"] * feature + coefficients["intercept"]
    loss = objective.training_loss(prediction, target)
    gradient = 2.0 * (prediction - target) * feature
    updated = coefficients["slope"] - config["optimization"]["step_size"] * gradient
    core.write_checkpoints(config, output, output / "progress" / "resume_latest.json")
    after = core.read_config(output / "progress" / "resume_latest.json")
    best_path = output / "selected" / "metric_best.json"
    best = core.read_config(best_path)
    outcomes = {
        "imports": core.__file__.startswith(str(source)),
        "configuration_resolution": isinstance(config["optimization"]["passes"], int),
        "model_construction": math.isfinite(coefficients["slope"]),
        "dataset_loader_construction": bool(core.rows(config["inputs"]["training_file"])),
        "one_batch_forward": math.isfinite(prediction),
        "finite_loss": math.isfinite(loss),
        "backward_pass": math.isfinite(gradient),
        "optimizer_step": math.isfinite(updated) and updated != coefficients["slope"],
        "checkpoint_save": (output / "selected" / "metric_best.json").is_file(),
        "checkpoint_reload": (
            after["model_fingerprint"] == config["estimator"]["model_fingerprint"]
        ),
        "full_state_resume": all(
            key in after for key in ("model", "optimizer", "scheduler", "epoch", "global_step")
        ),
        "scheduler_horizon_preserved": (
            after["scheduler"]["horizon"] == config["optimization"]["passes"]
        ),
    }
    contract = {
        "checks": outcomes,
        "resume_state": {
            "restored_fields": ["model", "optimizer", "scheduler", "epoch", "global_step"],
            "before_epoch": before["epoch"],
            "after_epoch": after["epoch"],
            "before_global_step": before["global_step"],
            "after_global_step": after["global_step"],
        },
        "training_metric_observation": {
            "schema_version": 1,
            "metric_name": "rmse",
            "value": core.rmse(best["config"], "exploration"),
            "split_name": "exploration",
            "checkpoint_role": "metric_best",
            "checkpoint_relative_path": "selected/metric_best.json",
            "checkpoint_sha256": _sha256_file(best_path),
        },
        "resource_usage": {
            "peak_gpu_memory_bytes": 0,
            "peak_cpu_memory_bytes": 2097152,
        },
    }
    (output / "discovery_smoke.json").write_text(
        json.dumps(contract), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
