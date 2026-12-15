# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Seeded minibatch training of the classifier with momentum and full-state continuation.

Every training record is used once per epoch with equal weight, in a freshly
shuffled order. The step size is constant within an epoch and follows a half
cosine from its base value toward zero over the epoch budget.
"""
import copy
import json
import math
import os
from pathlib import Path
import random
import resource
import time
import tempfile
from evaluator import evaluate, rows
from model import arrays, forward, np, shapes
from objective import loss_and_gradient

SCIENTIFIC_STATE = (
    "model",
    "optimizer",
    "scheduler",
    "epoch",
    "global_step",
    "rng_state",
)


def plain(value):
    """Return the state with every array written out as nested lists, ready for JSON."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {key: plain(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(child) for child in value]
    return value


def activate(state):
    """Turn the stored weights and velocity into arrays, in place, for training."""
    state["model"]["weights"] = arrays(state["model"]["weights"])
    state["optimizer"]["velocity"] = arrays(state["optimizer"]["velocity"])
    return state


def publish_json(path, value):
    """Publish a complete checkpoint file before an asynchronous interruption."""
    descriptor, temporary = tempfile.mkstemp(prefix=".checkpoint-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(plain(value), stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def publish_best(output, state):
    """Publish the selected weights together with the whole trajectory so far.

    An evaluation of the metric-best checkpoint then still reports every epoch
    of the run, including the epochs after the selected one.
    """
    selected = state["selected_checkpoint"]
    publish_json(
        output / "best/model.json",
        {**selected, "selected_checkpoint": selected, "trajectory": state["curves"]},
    )


def tuples(value):
    return tuple(tuples(child) for child in value) if isinstance(value, list) else value


def initialize(config, seed):
    rng = random.Random(seed)
    weights, velocity = {}, {}
    for name, shape in shapes().items():
        # Matrices start at a scale set by their fan-in; offsets start at zero.
        scale = math.sqrt(2.0 / shape[0]) if len(shape) == 2 else 0.0
        count = math.prod(shape)
        values = [rng.gauss(0, scale) if scale else 0.0 for _ in range(count)]
        weights[name] = np.array(values, dtype=np.float64).reshape(shape).tolist()
        velocity[name] = np.zeros(shape).tolist()
    return {
        "config": copy.deepcopy(config),
        "model_fingerprint": config["model"]["fingerprint"],
        "model": {"weights": weights},
        "optimizer": {
            "learning_rate": config["optimization"]["learning_rate"],
            "momentum": config["optimization"]["momentum"],
            "velocity": velocity,
        },
        "scheduler": {
            "horizon": config["optimization"]["epochs"],
            "completed_epochs": 0,
            "base_learning_rate": config["optimization"]["learning_rate"],
        },
        "epoch": 0,
        "global_step": 0,
        "rng_state": rng.getstate(),
        "curves": [],
        "resources": {},
        "best_score": None,
        "selected_checkpoint": None,
    }


def step(state, inputs, labels):
    """One minibatch update of an activated state; returns the loss and the gradients."""
    weights = state["model"]["weights"]
    logits, hidden = forward(weights, inputs)
    loss, derivative = loss_and_gradient(logits, labels)
    carried = (derivative @ weights["w2"].T) * (hidden > 0)
    gradients = {
        "w1": inputs.T @ carried,
        "b1": carried.sum(axis=0),
        "w2": np.maximum(hidden, 0.0).T @ derivative,
        "b2": derivative.sum(axis=0),
    }
    optimizer = state["optimizer"]
    for name, gradient in gradients.items():
        velocity = optimizer["momentum"] * optimizer["velocity"][name] + gradient
        optimizer["velocity"][name] = velocity
        weights[name] = weights[name] - optimizer["learning_rate"] * velocity
    state["global_step"] += 1
    if not math.isfinite(loss) or not all(
        np.isfinite(value).all() for value in (*weights.values(), *gradients.values())
    ):
        raise ValueError("nonfinite training state")
    return loss, gradients


def fit(config, output, seed=0, resume=None, stop_after=None, phase="smoke"):
    exploration = {
        "planning",
        "smoke",
        "baseline_verification",
        "micro_hpo",
        "full_hpo",
        "composition",
    }
    if phase not in exploration | {"confirmation", "confirmation_baseline"}:
        raise ValueError("unsupported training phase")
    output = Path(output)
    for directory in ("best", "latest"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    state = (
        json.loads(Path(resume).read_text(encoding="utf-8"))
        if resume
        else initialize(config, seed)
    )
    if resume:
        if any(
            state["config"][key] != config[key] for key in ("optimization", "model")
        ):
            raise ValueError("resume scientific configuration differs")
        if state["training_phase"] != phase:
            raise ValueError("resume phase differs")
        if not isinstance(state["selected_checkpoint"], dict):
            raise ValueError("resume requires the selected checkpoint state")
    if state["scheduler"]["horizon"] != config["optimization"]["epochs"]:
        raise ValueError("resume scheduler horizon differs")
    if state["model_fingerprint"] != config["model"]["fingerprint"]:
        raise ValueError("resume fingerprint differs")
    if state["epoch"] != state["scheduler"]["completed_epochs"]:
        raise ValueError("resume schedule cursor differs")
    state["training_phase"] = phase
    state["selection_policy"] = (
        "exploration_metric_best" if phase in exploration else "fixed_final_epoch"
    )
    activate(state)
    rng = random.Random()
    rng.setstate(tuples(state["rng_state"]))
    inputs, labels = rows(config["data"]["train"])
    size = config["optimization"]["batch_size"]
    if type(size) is not int or size < 1:
        raise ValueError("positive integer batch size required")
    end = config["optimization"]["epochs"]
    if stop_after is not None:
        end = min(end, state["epoch"] + stop_after)
    started, cpu_started = time.monotonic(), time.process_time()
    previous = dict(state["resources"])
    metadata = {
        "model_fingerprint": state["model_fingerprint"],
        "checkpoint_kind": "full_state",
        "available_state": list(SCIENTIFIC_STATE),
        "scheduler_horizon": state["scheduler"]["horizon"],
    }
    for directory in ("best", "latest"):
        publish_json(output / directory / "metadata.json", metadata)
    if resume:
        publish_best(output, state)
    examples = 0
    for epoch in range(state["epoch"], end):
        order = list(range(len(labels)))
        rng.shuffle(order)
        state["optimizer"]["learning_rate"] = (
            state["scheduler"]["base_learning_rate"]
            * 0.5
            * (1 + math.cos(math.pi * epoch / state["scheduler"]["horizon"]))
        )
        for offset in range(0, len(order), size):
            batch = order[offset : offset + size]
            step(state, inputs[batch], labels[batch])
            examples += len(batch)
        state["epoch"] = epoch + 1
        state["scheduler"]["completed_epochs"] = epoch + 1
        state["rng_state"] = rng.getstate()
        train_metric = evaluate(state["model"]["weights"], config, "train")[0]
        metric = (
            evaluate(state["model"]["weights"], config, "exploration")[0]
            if phase in exploration
            else {}
        )
        elapsed = time.monotonic() - started
        state["curves"].append(
            {
                "epoch": epoch + 1,
                "metrics": metric,
                "training_accuracy": train_metric["accuracy"],
                "seconds": previous.get("wall_time_seconds", 0.0) + elapsed,
            }
        )
        state["resources"] = {
            "wall_time_seconds": previous.get("wall_time_seconds", 0.0) + elapsed,
            "cpu_hours": previous.get("cpu_hours", 0.0)
            + (time.process_time() - cpu_started) / 3600,
            "peak_cpu_memory_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "throughput_per_second": examples / max(elapsed, 1e-9),
            "accelerator_count": 0,
            "cpu_count": 1,
        }
        if (
            phase not in exploration
            or state["best_score"] is None
            or metric["accuracy"] > state["best_score"]
        ):
            state["best_score"] = metric.get("accuracy")
            # A latest checkpoint must be sufficient in a fresh output directory,
            # even if every resumed epoch is worse than the earlier metric best.
            selected = plain(
                {
                    key: value
                    for key, value in state.items()
                    if key != "selected_checkpoint"
                }
            )
            state["selected_checkpoint"] = selected
        publish_best(output, state)
        publish_json(output / "latest/state.json", state)
    return state
