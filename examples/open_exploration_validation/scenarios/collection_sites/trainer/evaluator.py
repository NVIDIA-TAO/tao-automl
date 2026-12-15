# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed accuracy definition. Evaluation never trains or consults train labels."""
import copy
import json
from pathlib import Path
import resource
import time
from model import logit, probability

ROOT = Path(__file__).resolve().parent

# Column order of every data file.
COLUMNS = ("x1", "x2", "label", "site", "annotator", "session")


def rows(path):
    """Load ``(x1, x2, label, site, annotator, session)`` records."""
    result = []
    for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
        if line:
            x1, x2, label, site, annotator, session = line.split(",")
            result.append((float(x1), float(x2), int(label), int(site), int(annotator), int(session)))
    if not result or any(row[2] not in (0, 1) for row in result):
        raise ValueError("nonempty binary dataset required")
    return result


def evaluate(weights, config, split):
    values = rows(config["data"][split])
    outcomes = [
        (row, int(probability(logit(weights, row)) >= 0.5) == row[2]) for row in values
    ]
    accuracy = sum(correct for _, correct in outcomes) / len(outcomes)
    classes = {
        label: [correct for row, correct in outcomes if row[2] == label] for label in (0, 1)
    }
    if not all(classes.values()):
        raise ValueError("both classes required for balanced accuracy")
    balanced = sum(sum(group) / len(group) for group in classes.values()) / 2
    slices = {
        f"class/{label}": {"accuracy": sum(group) / len(group)}
        for label, group in classes.items()
    }
    for site in sorted({row[3] for row in values}):
        group = [correct for row, correct in outcomes if row[3] == site]
        slices[f"site/{site}"] = {"accuracy": sum(group) / len(group)}
    return {"accuracy": accuracy, "balanced_accuracy": balanced}, slices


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
    metrics, slices = evaluate(state["model"]["weights"], selected, split)
    elapsed = max(time.monotonic() - started, 1e-9)
    return {
        "metrics": metrics,
        "slices": slices,
        "curves": [point for point in state.get("trajectory", state["curves"]) if point["metrics"]],
        "resources": {
            **state["resources"],
            "accelerator_count": 0,
            "cpu_count": 1,
            "inference_latency_ms": elapsed * 1000 / len(rows(selected["data"][split])),
            "inference_memory_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
        },
    }
