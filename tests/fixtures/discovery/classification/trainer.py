# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic stdlib-only classification trainer fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from evaluation_contract import EVALUATION_OFFSET

ROOT = Path(__file__).resolve().parent


def load_json(path):
    """Load one fixture JSON object."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_rows(relative_path):
    """Load numeric feature/label rows from a fixture split."""
    rows = []
    for line in (ROOT / relative_path).read_text(encoding="utf-8").splitlines():
        feature, label = line.split(",")
        rows.append((float(feature), int(label)))
    return rows


def _membership_fingerprint(indexed_rows):
    """Hash stable source-position identities without exposing row contents."""
    identities = []
    for index, row in indexed_rows:
        member = json.dumps(
            {"source_index": index, "value": list(row)},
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
    rows,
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
        return rows
    if consumer_role not in {"training", "evaluation"}:
        raise ValueError("generated fold consumer role is invalid")
    manifest = load_json(fold_manifest)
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
        # The namespace already exposes only the role-specific physical
        # partition at the ordinary split path. Recipe code must not partition
        # or self-attest consumption.
        return rows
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
    indexed = list(enumerate(rows))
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
    return [row for _index, row in included]


def accuracy(
    config,
    split_name="exploration",
    *,
    fold=-1,
    fold_seed=0,
    fold_count=1,
    fold_manifest=None,
):
    """Return exact classification accuracy for one authorized split view."""
    return evaluation_statistics(
        config,
        split_name,
        fold=fold,
        fold_seed=fold_seed,
        fold_count=fold_count,
        fold_manifest=fold_manifest,
    )["metrics"]["accuracy"]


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
    """Build primary, secondary, slice, curve, and resource fixture evidence."""
    threshold = float(config["training"]["decision_threshold"])
    hidden_shift = float(config["experimental"]["feature_shift"])
    rows = generated_fold_rows(
        load_rows(config["data"][split_name]),
        fold=fold,
        fold_seed=fold_seed,
        fold_count=fold_count,
        fold_manifest=fold_manifest,
        consumer_role="evaluation",
        receipt_output=receipt_output,
    )
    observations = [
        (
            feature,
            label,
            int(feature + hidden_shift + EVALUATION_OFFSET >= threshold) == label,
        )
        for feature, label in rows
    ]
    score = sum(correct for _feature, _label, correct in observations) / len(rows)
    class_scores = {}
    for label in (0, 1):
        selected = [correct for _feature, observed, correct in observations if observed == label]
        class_scores[label] = (
            sum(selected) / len(selected) if selected else score
        )
    hard = [
        correct
        for feature, _label, correct in observations
        if abs(feature + hidden_shift + EVALUATION_OFFSET - threshold) <= 0.4
    ]
    hard_score = sum(hard) / len(hard) if hard else score
    balanced = sum(class_scores.values()) / len(class_scores)
    return {
        "metrics": {"accuracy": score, "balanced_accuracy": balanced},
        "slice_metrics": {
            "class/0": {"accuracy": class_scores[0]},
            "class/1": {"accuracy": class_scores[1]},
            "difficulty/hard": {"accuracy": hard_score},
        },
        "learning_curve": [
            {
                "step": 1,
                "scores": {"accuracy": max(0.0, score - 0.1)},
                "elapsed_seconds": 0.01,
            },
            {
                "step": 2,
                "scores": {"accuracy": score},
                "elapsed_seconds": 0.02,
            },
        ],
        "resources": {
            "peak_cpu_memory_bytes": 786432,
            "throughput_per_second": 137.5,
            "inference_latency_ms": 0.25,
            "accelerator_count": 1,
        },
    }


def write_checkpoints(config, output, resume=None):
    """Write distinct metric-best and latest full-state checkpoints."""
    from model_definition import MODEL_STATE_SCALE

    output = Path(output)
    (output / "best").mkdir(parents=True, exist_ok=True)
    (output / "latest").mkdir(parents=True, exist_ok=True)
    prior = load_json(resume) if resume else {"epoch": 0, "global_step": 0}
    common = {
        "config": config,
        "model_fingerprint": config["model"]["fingerprint"],
        "model": {
            "threshold": config["training"]["decision_threshold"] * MODEL_STATE_SCALE,
        },
        "optimizer": {"learning_rate": config["training"]["learning_rate"]},
        "scheduler": {"horizon": config["training"]["epochs"]},
    }
    (output / "best" / "best.ckpt").write_text(
        json.dumps({
            **common, "epoch": prior["epoch"] + 1,
            "global_step": prior["global_step"] + 1,
        }), encoding="utf-8"
    )
    (output / "latest" / "latest.ckpt").write_text(
        json.dumps({
            **common, "epoch": prior["epoch"] + 2,
            "global_step": prior["global_step"] + 2,
        }), encoding="utf-8"
    )
    metadata = json.dumps({"model_fingerprint": config["model"]["fingerprint"]})
    (output / "best" / "checkpoint_metadata.json").write_text(metadata, encoding="utf-8")
    (output / "latest" / "checkpoint_metadata.json").write_text(metadata, encoding="utf-8")


def smoke(config, output):
    """Exercise the trusted one-batch feasibility contract."""
    from training_objective import training_loss

    write_checkpoints(config, output)
    before = load_json(Path(output) / "latest" / "latest.ckpt")
    feature, label = load_rows(config["data"]["train"])[0]
    threshold = float(config["training"]["decision_threshold"])
    prediction = feature - threshold
    loss = training_loss(prediction, label)
    gradient = -2.0 * (prediction - label)
    updated = threshold - float(config["training"]["learning_rate"]) * gradient
    write_checkpoints(config, output, Path(output) / "latest" / "latest.ckpt")
    after = load_json(Path(output) / "latest" / "latest.ckpt")
    outcomes = {
        "imports": True,
        "configuration_resolution": isinstance(config["training"]["epochs"], int),
        "model_construction": math.isfinite(threshold),
        "dataset_loader_construction": bool(load_rows(config["data"]["train"])),
        "one_batch_forward": math.isfinite(prediction),
        "finite_loss": math.isfinite(loss),
        "backward_pass": math.isfinite(gradient),
        "optimizer_step": math.isfinite(updated) and updated != threshold,
        "checkpoint_save": (Path(output) / "best" / "best.ckpt").is_file(),
        "checkpoint_reload": after["model_fingerprint"] == config["model"]["fingerprint"],
        "full_state_resume": all(key in after for key in (
            "model", "optimizer", "scheduler", "epoch", "global_step"
        )),
        "scheduler_horizon_preserved": (
            after["scheduler"]["horizon"] == config["training"]["epochs"]
        ),
        "evaluator_parity": accuracy(config) == accuracy(after["config"]),
    }
    checks = {
        name: {"passed": passed, "reason": "behavioral fixture assertion"}
        for name, passed in outcomes.items()
    }
    contract = {
        "checks": checks,
        "resume_state": {
            "restored_fields": ["model", "optimizer", "scheduler", "epoch", "global_step"],
            "before_epoch": before["epoch"],
            "after_epoch": after["epoch"],
            "before_global_step": before["global_step"],
            "after_global_step": after["global_step"],
        },
        "resource_usage": {"peak_gpu_memory_bytes": 0, "peak_cpu_memory_bytes": 1048576},
    }
    (Path(output) / "discovery_smoke.json").write_text(json.dumps(contract), encoding="utf-8")


def main():
    """Run the classification fixture command interface."""
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="action", required=True)
    for action in ("train", "smoke"):
        child = subparsers.add_parser(action)
        child.add_argument("--config", required=True)
        child.add_argument("--output", required=True)
        child.add_argument("--resume")
        child.add_argument("--seed", type=int, default=0)
        child.add_argument("--fold", type=int, default=-1)
        child.add_argument("--fold-seed", type=int, default=0)
        child.add_argument("--fold-count", type=int, default=1)
        child.add_argument("--fold-manifest")
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--split", default="exploration")
    evaluate.add_argument("--fold", type=int, default=-1)
    evaluate.add_argument("--fold-seed", type=int, default=0)
    evaluate.add_argument("--fold-count", type=int, default=1)
    evaluate.add_argument("--fold-manifest")
    args = parser.parse_args()
    config = load_json(args.config)
    if args.action == "train":
        if args.fold >= 0 and args.fold_manifest and Path(args.fold_manifest).is_file():
            contract = load_json(args.fold_manifest)
            generated_fold_rows(
                load_rows(config["data"][contract["source_split_name"]]),
                fold=args.fold,
                fold_seed=args.fold_seed,
                fold_count=args.fold_count,
                fold_manifest=args.fold_manifest,
                consumer_role="training",
                receipt_output=args.output,
            )
        write_checkpoints(config, args.output, args.resume)
    elif args.action == "smoke":
        smoke(config, args.output)
    else:
        checkpoint = load_json(args.checkpoint)
        evaluation_config = dict(checkpoint["config"])
        # Dataset routing is phase-owned and comes from the trusted invocation
        # config; model/training state remains frozen in the checkpoint.
        evaluation_config["data"] = config["data"]
        print(json.dumps(evaluation_statistics(
            evaluation_config,
            args.split,
            fold=args.fold,
            fold_seed=args.fold_seed,
            fold_count=args.fold_count,
            fold_manifest=args.fold_manifest,
            receipt_output=args.output,
        )))


if __name__ == "__main__":
    main()
