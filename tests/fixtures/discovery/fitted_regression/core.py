# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tiny, genuinely fitted CPU regressor; no numerical third-party dependency."""

import copy
import csv
import json
import math
import os
import resource
import time
from pathlib import Path

from tiny_regression.training_objective import training_loss, prediction_gradient


def read_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return [(float(x), float(y)) for x, y in csv.reader(stream)]


def generated_fold_rows(data, *, fold=-1, **_kwargs):
    if fold >= 0:
        raise ValueError("This fitted example uses explicit disjoint splits, not generated folds")
    return data


def initial_state(config):
    return {
        "model": copy.deepcopy(config["estimator"]["coefficients"]),
        "optimizer": {"velocity": {"slope": 0.0, "intercept": 0.0}, "momentum": 0.2,
                      "step_size": config["optimization"]["step_size"]},
        "scheduler": {"horizon": config["optimization"]["passes"], "updates": 0},
        "epoch": 0, "global_step": 0,
        "model_fingerprint": config["estimator"]["model_fingerprint"],
    }


def predict(config, model, x):
    return model["slope"] * x + model["intercept"] + config["capabilities"]["quadratic_term"] * x * x


def step(config, state, data):
    """One full-batch momentum-GD update using only the supplied training rows."""
    state = copy.deepcopy(state)
    assert state["scheduler"]["horizon"] == config["optimization"]["passes"]
    if state["global_step"] >= state["scheduler"]["horizon"]:
        raise ValueError("The fixed training horizon has already completed")
    residuals = [(x, predict(config, state["model"], x), y) for x, y in data]
    loss = sum(training_loss(p, y) for _, p, y in residuals) / len(data)
    gradients = {
        "slope": sum(prediction_gradient(p, y) * x for x, p, y in residuals) / len(data),
        "intercept": sum(prediction_gradient(p, y) for _, p, y in residuals) / len(data),
    }
    for name, gradient in gradients.items():
        velocity = state["optimizer"]["momentum"] * state["optimizer"]["velocity"][name] + gradient
        state["optimizer"]["velocity"][name] = velocity
        state["model"][name] -= state["optimizer"]["step_size"] * velocity
    state["global_step"] += 1
    state["epoch"] += 1
    state["scheduler"]["updates"] += 1
    return state, {"loss": loss, "gradients": gradients}


def metric(config, model, split):
    key = {"train": "training_file", "exploration": "exploration_file",
           "confirmation": "confirmation_file", "final_test": "final_holdout_file"}[split]
    residuals = [predict(config, model, x) - y for x, y in rows(config["inputs"][key])]
    return {"rmse": math.sqrt(sum(v * v for v in residuals) / len(residuals)),
            "mae": sum(abs(v) for v in residuals) / len(residuals)}


def rmse(config, split):
    return metric(config, config["estimator"]["coefficients"], split)["rmse"]


def write_checkpoints(config, output, restore=None, *, phase="micro_hpo"):
    """Fit parameters, select a measured validation epoch, persist real state."""
    started, wall_started = time.process_time(), time.perf_counter()
    if phase not in {"baseline_verification", "smoke", "micro_hpo", "full_hpo", "confirmation"}:
        raise ValueError("Unsupported training phase; final evaluation never trains")
    confirmation = phase == "confirmation"
    monitoring_split = "train" if confirmation else "exploration"
    output = Path(output)
    state = read_config(restore) if restore else initial_state(config)
    data = rows(config["inputs"]["training_file"])
    trajectory, candidates = [], []
    while state["global_step"] < config["optimization"]["passes"]:
        state, observation = step(config, state, data)
        measured = metric(config, state["model"], monitoring_split)
        trajectory.append({"iteration": state["epoch"], "measurements": measured,
                           "seconds": time.perf_counter() - wall_started, "train_loss": observation["loss"]})
        candidates.append((measured["rmse"], copy.deepcopy(state)))
    if not candidates:
        raise ValueError("No training updates requested after checkpoint restoration")
    best = copy.deepcopy(state) if confirmation else min(candidates, key=lambda pair: pair[0])[1]
    runtime = {"cpu_hours": (time.process_time() - started) / 3600.0,
               "peak_cpu_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
               "examples_per_second": len(data) * len(trajectory) / max(time.perf_counter() - wall_started, 1e-12),
               "accelerator_count": 0, "cpu_count": len(os.sched_getaffinity(0))}
    for relative, selected in (("selected/metric_best.json", best), ("progress/resume_latest.json", state)):
        selected["selection_method"] = "fixed_training_horizon" if confirmation else "measured_exploration_epoch"
        selected["config"] = copy.deepcopy(config)
        selected["config"]["estimator"]["coefficients"] = copy.deepcopy(selected["model"])
        selected["config"]["fitted_measurements"] = {"trajectory": trajectory, "runtime": runtime,
                                                     "trajectory_split": monitoring_split}
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(selected, sort_keys=True), encoding="utf-8")
        (path.parent / "metadata.json").write_text(json.dumps({
            "model_fingerprint": selected["model_fingerprint"], "epoch": selected["epoch"],
            "global_step": selected["global_step"], "full_scheduler_epochs": config["optimization"]["passes"],
        }), encoding="utf-8")
    return best, state


def evaluation_statistics(config, split, *, fold=-1, **_kwargs):
    if fold >= 0:
        raise ValueError("Generated evaluation folds are not part of this example")
    key = {"train": "training_file", "exploration": "exploration_file",
           "confirmation": "confirmation_file", "final_test": "final_holdout_file"}[split]
    data = rows(config["inputs"][key])
    fitted = config["fitted_measurements"]
    slices = {}
    for name, predicate in (("low", lambda x: x < 1), ("high", lambda x: x >= 1)):
        residuals = [predict(config, config["estimator"]["coefficients"], x) - y for x, y in data if predicate(x)]
        if residuals:
            slices['range/' + name] = {"rmse": math.sqrt(sum(v * v for v in residuals) / len(residuals)),
                                      "mae": sum(abs(v) for v in residuals) / len(residuals)}
    return {"summary": metric(config, config["estimator"]["coefficients"], split),
            "diagnostics": {"slices": slices}, "trajectory": fitted["trajectory"], "runtime": fitted["runtime"]}


def write_smoke(_config, _output):
    raise RuntimeError("The independently pinned feasibility harness is required")
