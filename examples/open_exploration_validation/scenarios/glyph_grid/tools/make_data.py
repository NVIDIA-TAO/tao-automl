# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate the data of the glyph-grid scenario. OPERATOR-ONLY.

This file states the scenario's hidden property and must never be shown to a
research role: it lives outside the trainer's source root, and the scenario's
evidence provider exposes only named trainer files.

Rows are 64 integer intensities (0 to 16) of an 8 by 8 scan, row by row, then
the label (0 to 9). The scans are the handwritten-digit set bundled with
scikit-learn. The hidden property: in the training file a fixed share of the
labels was replaced by a class drawn uniformly at random, so about 27% of the
training labels are wrong. Exploration, confirmation and final-test labels are
all correct. The trainer has no regularization of any kind, so it fits the wrong
labels as training goes on.
"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits

TRAIN, EXPLORATION, CONFIRMATION = 400, 400, 400
REPLACED_SHARE = 0.30


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    digits = load_digits()
    pixels, labels = digits.data.astype(int), digits.target.astype(int)
    order = np.random.default_rng(20261210).permutation(len(labels))
    bounds = {
        "train": (0, TRAIN),
        "exploration": (TRAIN, TRAIN + EXPLORATION),
        "confirmation": (TRAIN + EXPLORATION, TRAIN + EXPLORATION + CONFIRMATION),
        "final_test": (TRAIN + EXPLORATION + CONFIRMATION, len(labels)),
    }
    noise = np.random.default_rng(31)
    for name, (start, stop) in bounds.items():
        index = order[start:stop]
        values = labels[index].copy()
        if name == "train":
            replaced = noise.random(len(values)) < REPLACED_SHARE
            values[replaced] = noise.integers(0, 10, int(replaced.sum()))
            wrong = float((values != labels[index]).mean())
            print(f"train: {len(values)} records, {wrong:.3f} wrong labels")
        lines = [",".join(str(item) for item in (*pixels[row], label)) for row, label in zip(index, values)]
        (output / f"{name}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(name, len(lines))


if __name__ == "__main__":
    main()
