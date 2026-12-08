# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Positional-command CLI for the regression fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tiny_regression.core import (
    evaluation_statistics,
    generated_fold_rows,
    read_config,
    rows,
    write_checkpoints,
    write_smoke,
)


def main():
    """Run the positional regression fixture command interface."""
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("fit", "measure", "check"))
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--restore")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fold", type=int, default=-1)
    parser.add_argument("--fold-seed", type=int, default=0)
    parser.add_argument("--fold-count", type=int, default=1)
    parser.add_argument("--fold-manifest")
    parser.add_argument("--split", default="exploration")
    parser.add_argument("--phase", choices=("baseline_verification", "smoke", "micro_hpo", "full_hpo", "confirmation"), default="micro_hpo")
    args = parser.parse_args()
    if args.action in {"fit", "check"}:
        if len(args.paths) != 2:
            parser.error("fit/check requires CONFIG OUTPUT")
        config_path, output = args.paths
        config = read_config(config_path)
        if args.action == "fit":
            if args.fold >= 0 and args.fold_manifest and Path(args.fold_manifest).is_file():
                contract = read_config(args.fold_manifest)
                key = {
                    "train": "training_file",
                    "exploration": "exploration_file",
                    "confirmation": "confirmation_file",
                    "final_test": "final_holdout_file",
                }[contract["source_split_name"]]
                generated_fold_rows(
                    rows(config["inputs"][key]),
                    fold=args.fold,
                    fold_seed=args.fold_seed,
                    fold_count=args.fold_count,
                    fold_manifest=args.fold_manifest,
                    consumer_role="training",
                    receipt_output=output,
                )
            write_checkpoints(config, output, args.restore, phase=args.phase)
        else:
            write_smoke(config, output)
        return
    if len(args.paths) != 3:
        parser.error("measure requires CHECKPOINT CONFIG OUTPUT")
    checkpoint, config_path, output = args.paths
    saved = read_config(checkpoint)
    evaluation_config = dict(saved["config"])
    # Dataset routing is phase-owned; estimator state remains checkpoint-bound.
    evaluation_config["inputs"] = read_config(config_path)["inputs"]
    print("standalone regression evaluation complete")
    print(json.dumps({"evaluation": evaluation_statistics(
        evaluation_config,
        args.split,
        fold=args.fold,
        fold_seed=args.fold_seed,
        fold_count=args.fold_count,
        fold_manifest=args.fold_manifest,
        receipt_output=output,
    )}))


if __name__ == "__main__":
    main()
