# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator-owned feasibility harness for the classification fixture."""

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
    trainer = importlib.import_module("trainer")
    objective = importlib.import_module("training_objective")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))

    trainer.write_checkpoints(config, output)
    before = trainer.load_json(output / "latest" / "latest.ckpt")
    feature, label = trainer.load_rows(config["data"]["train"])[0]
    threshold = float(config["training"]["decision_threshold"])
    prediction = feature - threshold
    loss = objective.training_loss(prediction, label)
    gradient = -2.0 * (prediction - label)
    updated = threshold - float(config["training"]["learning_rate"]) * gradient
    trainer.write_checkpoints(config, output, output / "latest" / "latest.ckpt")
    after = trainer.load_json(output / "latest" / "latest.ckpt")
    best_path = output / "best" / "best.ckpt"
    best = trainer.load_json(best_path)
    outcomes = {
        "imports": trainer.__file__.startswith(str(source)),
        "configuration_resolution": isinstance(config["training"]["epochs"], int),
        "model_construction": math.isfinite(threshold),
        "dataset_loader_construction": bool(trainer.load_rows(config["data"]["train"])),
        "one_batch_forward": math.isfinite(prediction),
        "finite_loss": math.isfinite(loss),
        "backward_pass": math.isfinite(gradient),
        "optimizer_step": math.isfinite(updated) and updated != threshold,
        "checkpoint_save": (output / "best" / "best.ckpt").is_file(),
        "checkpoint_reload": after["model_fingerprint"] == config["model"]["fingerprint"],
        "full_state_resume": all(
            key in after for key in ("model", "optimizer", "scheduler", "epoch", "global_step")
        ),
        "scheduler_horizon_preserved": (
            after["scheduler"]["horizon"] == config["training"]["epochs"]
        ),
    }
    contract = {
        "checks": {
            name: {"passed": passed, "reason": "trusted independent harness"}
            for name, passed in outcomes.items()
        },
        "resume_state": {
            "restored_fields": ["model", "optimizer", "scheduler", "epoch", "global_step"],
            "before_epoch": before["epoch"],
            "after_epoch": after["epoch"],
            "before_global_step": before["global_step"],
            "after_global_step": after["global_step"],
        },
        "training_metric_observation": {
            "schema_version": 1,
            "metric_name": "accuracy",
            "value": trainer.accuracy(best["config"], "exploration"),
            "split_name": "exploration",
            "checkpoint_role": "metric_best",
            "checkpoint_relative_path": "best/best.ckpt",
            "checkpoint_sha256": _sha256_file(best_path),
        },
        "resource_usage": {
            "peak_gpu_memory_bytes": 0,
            "peak_cpu_memory_bytes": 1048576,
        },
    }
    (output / "discovery_smoke.json").write_text(
        json.dumps(contract), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
