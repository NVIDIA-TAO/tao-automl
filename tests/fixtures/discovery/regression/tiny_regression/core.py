# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression calculations kept separate to exercise a different source layout."""

from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path

from tiny_regression.evaluation_contract import EVALUATION_OFFSET

ROOT = Path(__file__).resolve().parents[1]


def read_config(path):
    """Load one regression fixture configuration."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(relative_path):
    """Load feature/target rows from a fixture split."""
    result = []
    for line in (ROOT / relative_path).read_text(encoding="utf-8").splitlines():
        feature, target = line.split(",")
        result.append((float(feature), float(target)))
    return result


def _membership_fingerprint(indexed_values):
    """Hash stable source-position identities without exposing row contents."""
    identities = []
    for index, value in indexed_values:
        member = json.dumps(
            {"source_index": index, "value": list(value)},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        identities.append(hashlib.sha256(member).hexdigest())
    encoded = json.dumps(
        sorted(identities), separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def generated_fold_rows(
    values,
    *,
    fold,
    fold_seed,
    fold_count,
    fold_manifest,
    consumer_role="evaluation",
    receipt_output=None,
):
    """Partition rows and emit the fixed generated-fold consumption receipt."""
    if fold < 0 or not fold_manifest or not Path(fold_manifest).is_file():
        return values
    if consumer_role not in {"training", "evaluation"}:
        raise ValueError("generated fold consumer role is invalid")
    manifest = read_config(fold_manifest)
    expected = {
        "fold_index": fold,
        "fold_seed": fold_seed,
        "fold_count": fold_count,
    }
    if not manifest.get("generated") or any(
        manifest.get(name) != value for name, value in expected.items()
    ):
        raise ValueError("generated fold manifest disagrees with command arguments")
    if manifest.get("materialized_by_trusted_partitioner") is True:
        # The trusted controller has already mounted only this process's
        # physical partition at the conventional split path.
        return values
    assignment = {
        name: manifest[name]
        for name in (
            "dataset_identity", "dataset_revision", "source_split_name",
            "source_split_fingerprint", "fold_seed", "fold_count", "fold_index",
        )
    }
    encoded = json.dumps(
        assignment, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    if manifest.get("assignment_identity") != hashlib.sha256(encoded).hexdigest():
        raise ValueError("generated fold manifest identity is invalid")
    indexed = list(enumerate(values))
    ordered = sorted(
        indexed,
        key=lambda item: hashlib.sha256(
            f"{fold_seed}:{item[0]}:{item[1]!r}".encode("utf-8")
        ).hexdigest(),
    )
    selected = [item for position, item in enumerate(ordered) if position % fold_count == fold]
    complement = [
        item for position, item in enumerate(ordered) if position % fold_count != fold
    ]
    if not selected:
        raise ValueError("generated confirmation fold is empty")
    included, excluded = (
        (complement, selected) if consumer_role == "training" else (selected, complement)
    )
    if not included or not excluded:
        raise ValueError("generated fold cannot produce complementary non-empty views")
    if receipt_output is not None:
        receipt = {
            "version": 1,
            "assignment_identity": manifest["assignment_identity"],
            "consumer_role": consumer_role,
            "membership_algorithm": "sha256_canonical_member_ids_v1",
            "source_membership_fingerprint": _membership_fingerprint(indexed),
            "source_count": len(indexed),
            "included_membership_fingerprint": _membership_fingerprint(included),
            "included_count": len(included),
            "excluded_membership_fingerprint": _membership_fingerprint(excluded),
            "excluded_count": len(excluded),
        }
        (Path(receipt_output) / "discovery_fold_receipt.json").write_text(
            json.dumps(receipt, sort_keys=True, allow_nan=False), encoding="utf-8"
        )
    return [value for _index, value in included]


def rmse(
    config,
    split_name="exploration",
    *,
    fold=-1,
    fold_seed=0,
    fold_count=1,
    fold_manifest=None,
):
    """Return exact root-mean-square error for one authorized split view."""
    residuals = evaluation_residuals(
        config,
        split_name,
        fold=fold,
        fold_seed=fold_seed,
        fold_count=fold_count,
        fold_manifest=fold_manifest,
    )
    return math.sqrt(
        sum(residual * residual for _feature, residual in residuals) / len(residuals)
    )


def evaluation_residuals(
    config,
    split_name="exploration",
    *,
    fold=-1,
    fold_seed=0,
    fold_count=1,
    fold_manifest=None,
    receipt_output=None,
):
    """Return feature-tagged residuals for the standalone evaluator."""
    coefficients = config["estimator"]["coefficients"]
    slope = float(coefficients["slope"])
    intercept = float(coefficients["intercept"])
    curvature = float(config["capabilities"]["quadratic_term"])
    residuals = []
    split_key = {
        "train": "training_file",
        "exploration": "exploration_file",
        "confirmation": "confirmation_file",
        "final_test": "final_holdout_file",
    }[split_name]
    values = generated_fold_rows(
        rows(config["inputs"][split_key]),
        fold=fold,
        fold_seed=fold_seed,
        fold_count=fold_count,
        fold_manifest=fold_manifest,
        consumer_role="evaluation",
        receipt_output=receipt_output,
    )
    for feature, target in values:
        prediction = slope * feature + intercept + curvature * feature * feature + EVALUATION_OFFSET
        residuals.append((feature, prediction - target))
    return residuals


def evaluation_statistics(
    config,
    split_name="exploration",
    *,
    fold=-1,
    fold_seed=0,
    fold_count=1,
    fold_manifest=None,
    receipt_output=None,
):
    """Build a structurally distinct typed regression result payload."""
    residuals = evaluation_residuals(
        config,
        split_name,
        fold=fold,
        fold_seed=fold_seed,
        fold_count=fold_count,
        fold_manifest=fold_manifest,
        receipt_output=receipt_output,
    )
    score = math.sqrt(
        sum(residual * residual for _feature, residual in residuals) / len(residuals)
    )
    mae = sum(abs(residual) for _feature, residual in residuals) / len(residuals)
    groups = {}
    for name, selected in (
        ("range/low", [item for item in residuals if item[0] <= 1.5]),
        ("range/high", [item for item in residuals if item[0] > 1.5]),
    ):
        values = selected or residuals
        groups[name] = {
            "rmse": math.sqrt(
                sum(residual * residual for _feature, residual in values) / len(values)
            ),
            "mae": sum(abs(residual) for _feature, residual in values) / len(values),
        }
    return {
        "summary": {"rmse": score, "mae": mae},
        "diagnostics": {"slices": groups},
        "trajectory": [
            {
                "iteration": 1,
                "measurements": {"rmse": score + 0.2, "mae": mae + 0.1},
                "seconds": 0.015,
            },
            {
                "iteration": 3,
                "measurements": {"rmse": score, "mae": mae},
                "seconds": 0.03,
            },
        ],
        "runtime": {
            "cpu_hours": 0.00001,
            "peak_cpu_bytes": 1572864,
            "examples_per_second": 91.25,
            "accelerator_count": 1,
        },
    }


def write_checkpoints(config, output, resume=None):
    """Write distinct metric-best and latest full-state checkpoints."""
    output = Path(output)
    (output / "selected").mkdir(parents=True, exist_ok=True)
    (output / "progress").mkdir(parents=True, exist_ok=True)
    prior = read_config(resume) if resume else {"epoch": 0, "global_step": 0}
    common = {
        "config": config,
        "model_fingerprint": config["estimator"]["model_fingerprint"],
        "model": dict(config["estimator"]["coefficients"]),
        "optimizer": {"step_size": config["optimization"]["step_size"]},
        "scheduler": {"horizon": config["optimization"]["passes"]},
    }
    (output / "selected" / "metric_best.json").write_text(
        json.dumps({
            **common, "epoch": prior["epoch"] + 1,
            "global_step": prior["global_step"] + 2,
        }), encoding="utf-8"
    )
    (output / "progress" / "resume_latest.json").write_text(
        json.dumps({
            **common, "epoch": prior["epoch"] + 2,
            "global_step": prior["global_step"] + 4,
        }), encoding="utf-8"
    )
    metadata = json.dumps({
        "model_fingerprint": config["estimator"]["model_fingerprint"],
    })
    (output / "selected" / "metadata.json").write_text(metadata, encoding="utf-8")
    (output / "progress" / "metadata.json").write_text(metadata, encoding="utf-8")


def write_smoke(config, output):
    """Exercise the trusted one-batch feasibility contract."""
    from tiny_regression.training_objective import training_loss

    write_checkpoints(config, output)
    before = read_config(Path(output) / "progress" / "resume_latest.json")
    feature, target = rows(config["inputs"]["training_file"])[0]
    coefficients = config["estimator"]["coefficients"]
    prediction = coefficients["slope"] * feature + coefficients["intercept"]
    loss = training_loss(prediction, target)
    gradient = 2.0 * (prediction - target) * feature
    updated = coefficients["slope"] - config["optimization"]["step_size"] * gradient
    write_checkpoints(config, output, Path(output) / "progress" / "resume_latest.json")
    after = read_config(Path(output) / "progress" / "resume_latest.json")
    outcomes = {
        "imports": True,
        "configuration_resolution": isinstance(config["optimization"]["passes"], int),
        "model_construction": math.isfinite(coefficients["slope"]),
        "dataset_loader_construction": bool(rows(config["inputs"]["training_file"])),
        "one_batch_forward": math.isfinite(prediction),
        "finite_loss": math.isfinite(loss),
        "backward_pass": math.isfinite(gradient),
        "optimizer_step": math.isfinite(updated) and updated != coefficients["slope"],
        "checkpoint_save": (Path(output) / "selected" / "metric_best.json").is_file(),
        "checkpoint_reload": (
            after["model_fingerprint"] == config["estimator"]["model_fingerprint"]
        ),
        "full_state_resume": all(key in after for key in (
            "model", "optimizer", "scheduler", "epoch", "global_step"
        )),
        "scheduler_horizon_preserved": (
            after["scheduler"]["horizon"] == config["optimization"]["passes"]
        ),
        "evaluator_parity": rmse(config) == rmse(after["config"]),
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
        "resource_usage": {"peak_gpu_memory_bytes": 0, "peak_cpu_memory_bytes": 2097152},
    }
    (Path(output) / "discovery_smoke.json").write_text(json.dumps(contract), encoding="utf-8")
