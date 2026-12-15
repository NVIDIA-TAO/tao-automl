# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed accuracy definition. Evaluation never trains or consults train labels."""
import copy
import json
from pathlib import Path
import resource
import time
from model import CLASSES, INPUTS, arrays, np, predict

ROOT = Path(__file__).resolve().parent

# Column order of every data file: 64 intensities, row by row, then the label.
COLUMNS = (*(f"p{index:02d}" for index in range(INPUTS)), "label")


def rows(path):
    """Load ``(inputs, labels)``: intensities scaled to [0, 1] and classes 0 to 9."""
    table = np.loadtxt(ROOT / path, delimiter=",", dtype=np.int64, ndmin=2)
    if table.shape[0] == 0 or table.shape[1] != len(COLUMNS):
        raise ValueError("nonempty dataset with 64 intensities and a label required")
    labels = table[:, -1]
    if labels.min() < 0 or labels.max() >= CLASSES:
        raise ValueError("labels outside the model's classes")
    return table[:, :-1] / 16.0, labels


def evaluate(weights, config, split):
    inputs, labels = rows(config["data"][split])
    correct = predict(weights, inputs) == labels
    recalls = {
        int(label): float(correct[labels == label].mean()) for label in np.unique(labels)
    }
    if len(recalls) != CLASSES:
        raise ValueError("every class required for balanced accuracy")
    metrics = {
        "accuracy": float(correct.mean()),
        "balanced_accuracy": sum(recalls.values()) / len(recalls),
    }
    slices = {f"class/{label}": {"accuracy": value} for label, value in recalls.items()}
    return metrics, slices


def measure(checkpoint, config, split):
    state = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
    expected = config["model"]["fingerprint"]
    if (
        not isinstance(expected, str)
        or not expected
        or state["model_fingerprint"] != expected
        or state["model_fingerprint"] != state["config"]["model"]["fingerprint"]
    ):
        raise ValueError("checkpoint model identity differs")
    selected = copy.deepcopy(state["config"])
    selected["data"] = config["data"]
    started = time.monotonic()
    metrics, slices = evaluate(arrays(state["model"]["weights"]), selected, split)
    elapsed = max(time.monotonic() - started, 1e-9)
    return {
        "metrics": metrics,
        "slices": slices,
        "curves": [point for point in state.get("trajectory", state["curves"]) if point["metrics"]],
        "resources": {
            **state["resources"],
            "accelerator_count": 0,
            "cpu_count": 1,
            "inference_latency_ms": elapsed * 1000 / len(rows(selected["data"][split])[1]),
            "inference_memory_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
        },
    }
