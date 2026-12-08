# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent numerical checkpoint continuation and evaluator parity checks."""

import argparse
import hashlib
import importlib
import json
import math
import resource
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "config", "output"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    source, output = Path(args.source).resolve(), Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(source))
    core = importlib.import_module("tiny_regression.core")
    config = core.read_config(args.config)
    data = core.rows(config["inputs"]["training_file"])
    initial = core.initial_state(config)
    first, observation = core.step(config, initial, data)
    raw = output / "numeric_update_1.json"
    raw.write_text(json.dumps(first, sort_keys=True), encoding="utf-8")
    reloaded = core.read_config(raw)
    reference, reference_obs = core.step(config, first, data)
    resumed, resumed_obs = core.step(config, reloaded, data)
    best, latest = core.write_checkpoints(config, output)
    best_path = output / "selected/metric_best.json"
    checks = {
        "imports": Path(core.__file__).is_relative_to(source),
        "configuration_resolution": type(config["optimization"]["passes"]) is int,
        "model_construction": all(math.isfinite(v) for v in initial["model"].values()),
        "dataset_loader_construction": bool(data), "one_batch_forward": math.isfinite(observation["loss"]),
        "finite_loss": math.isfinite(observation["loss"]),
        "backward_pass": all(math.isfinite(v) for v in observation["gradients"].values()),
        "optimizer_step": first["model"] != initial["model"],
        "checkpoint_save": best_path.is_file(), "checkpoint_reload": reloaded == first,
        "full_state_resume": resumed == reference and resumed_obs == reference_obs,
        "scheduler_horizon_preserved": resumed["scheduler"]["horizon"] == config["optimization"]["passes"],
    }
    report = {"checks": checks, "resume_state": {
        "restored_fields": ["model", "optimizer", "scheduler", "epoch", "global_step"],
        "before_epoch": first["epoch"], "after_epoch": resumed["epoch"],
        "before_global_step": first["global_step"], "after_global_step": resumed["global_step"],
    }, "training_metric_observation": {
        "schema_version": 1, "metric_name": "rmse", "value": core.rmse(best["config"], "exploration"),
        "split_name": "exploration", "checkpoint_role": "metric_best",
        "checkpoint_relative_path": "selected/metric_best.json",
        "checkpoint_sha256": hashlib.sha256(best_path.read_bytes()).hexdigest(),
    }, "resource_usage": {"peak_gpu_memory_bytes": 0,
        "peak_cpu_memory_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024},
        "numerical_resume": {"reference": reference, "resumed": resumed,
                             "reference_observation": reference_obs, "resumed_observation": resumed_obs}}
    (output / "discovery_smoke.json").write_text(json.dumps(report), encoding="utf-8")


if __name__ == "__main__":
    main()
