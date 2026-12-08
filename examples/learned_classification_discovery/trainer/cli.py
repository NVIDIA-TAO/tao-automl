# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ordinary train/evaluate entrypoints for the learned classification example."""
import argparse
import json
from pathlib import Path
from evaluator import measure
from training import fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--phase", default="smoke")
    parser.add_argument("--resume")
    parser.add_argument("--checkpoint")
    parser.add_argument("--split", default="exploration")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.action == "train":
        fit(config, args.output, args.seed, args.resume, phase=args.phase)
    else:
        print(json.dumps(measure(args.checkpoint, config, args.split), allow_nan=False))


if __name__ == "__main__":
    main()
