# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator-owned finite gradients, checkpoint continuation and recorded metric checks."""
import argparse
import copy
import hashlib
import importlib
import json
import math
from pathlib import Path
import resource
import sys


def scientific_state(state):
    """Every behavior-bearing state field; elapsed/resource observations are not replay state."""
    selected = {
        key: state[key]
        for key in (
            "config",
            "model_fingerprint",
            "model",
            "optimizer",
            "scheduler",
            "epoch",
            "global_step",
            "rng_state",
            "training_phase",
            "selection_policy",
            "best_score",
        )
    }
    selected["curves"] = [
        {key: value for key, value in point.items() if key != "seconds"}
        for point in state["curves"]
    ]
    if "selected_checkpoint" in state:
        selected["selected_checkpoint"] = scientific_state(state["selected_checkpoint"])
    return json.loads(json.dumps(selected, sort_keys=True, allow_nan=False))


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "config", "output"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    source, output = Path(args.source).resolve(), Path(args.output).resolve()
    sys.path.insert(0, str(source))
    training = importlib.import_module("training")
    model = importlib.import_module("model")
    objective = importlib.import_module("objective")
    evaluator = importlib.import_module("evaluator")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    before = training.initialize(config, 11)
    inputs, labels = evaluator.rows(config["data"]["train"])
    inputs, labels = inputs[:4], labels[:4]
    score = model.forward(model.arrays(before["model"]["weights"]), inputs)[0]
    loss, derivative = objective.loss_and_gradient(score, labels)
    epsilon = 1e-6
    numeric = []
    for row, column in ((0, int(labels[0])), (1, 0), (3, 9)):
        shifted = score.copy()
        shifted[row, column] += epsilon
        upper = objective.loss_and_gradient(shifted, labels)[0]
        shifted[row, column] -= 2 * epsilon
        lower = objective.loss_and_gradient(shifted, labels)[0]
        numeric.append(((upper - lower) / (2 * epsilon), float(derivative[row, column])))
    updated = training.activate(copy.deepcopy(before))
    _, gradient = training.step(updated, inputs, labels)
    first = training.plain(training.fit(config, output, seed=11, stop_after=1))
    saved = output / "latest/state.json"
    loaded = json.loads(saved.read_text(encoding="utf-8"))
    resumed = training.plain(training.fit(
        config, output / "fresh-resume", seed=999, resume=saved, stop_after=1
    ))
    reference = training.plain(
        training.fit(config, output / "uninterrupted", seed=11, stop_after=2)
    )
    best_path = output / "best/model.json"
    best = json.loads(best_path.read_text(encoding="utf-8"))
    curve = best["curves"][-1]
    recorded_score = best["best_score"]
    if (
        best["selection_policy"] != "exploration_metric_best"
        or curve["epoch"] != best["epoch"]
        or recorded_score != curve["metrics"]["accuracy"]
        or not 0 <= recorded_score <= 1
    ):
        raise ValueError("recorded metric-best observation is inconsistent")
    checks = {
        "imports": all(
            Path(module.__file__).resolve().parent == source
            for module in (training, model, objective, evaluator)
        ),
        "configuration_resolution": type(config["optimization"]["epochs"]) is int,
        "model_construction": set(before["model"]["weights"]) == set(model.shapes()),
        "dataset_loader_construction": len(labels) == 4 and inputs.shape == (4, model.INPUTS),
        "one_batch_forward": bool(model.np.isfinite(score).all()),
        "finite_loss": math.isfinite(loss),
        "backward_pass": all(
            math.isclose(measured, stated, rel_tol=1e-5, abs_tol=1e-6)
            for measured, stated in numeric
        ),
        "optimizer_step": all(
            bool(model.np.isfinite(value).all()) for value in gradient.values()
        )
        and before["model"] != training.plain(updated["model"]),
        "checkpoint_save": best_path.is_file(),
        "checkpoint_reload": scientific_state(loaded) == scientific_state(first),
        "full_state_resume": scientific_state(resumed) == scientific_state(reference)
        and scientific_state(
            json.loads((output / "fresh-resume/best/model.json").read_text())
        )
        == scientific_state(
            json.loads((output / "uninterrupted/best/model.json").read_text())
        ),
        "scheduler_horizon_preserved": resumed["scheduler"]["horizon"]
        == config["optimization"]["epochs"],
    }
    report = {
        "checks": checks,
        "resume_state": {
            "restored_fields": list(training.SCIENTIFIC_STATE),
            "before_epoch": first["epoch"],
            "after_epoch": resumed["epoch"],
            "before_global_step": first["global_step"],
            "after_global_step": resumed["global_step"],
        },
        "training_metric_observation": {
            "schema_version": 1,
            "metric_name": "accuracy",
            "value": recorded_score,
            "split_name": "exploration",
            "checkpoint_role": "metric_best",
            "checkpoint_relative_path": "best/model.json",
            "checkpoint_sha256": hashlib.sha256(best_path.read_bytes()).hexdigest(),
        },
        "resource_usage": {
            "peak_gpu_memory_bytes": 0,
            "peak_cpu_memory_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
        },
    }
    (output / "discovery_smoke.json").write_text(
        json.dumps(report, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
