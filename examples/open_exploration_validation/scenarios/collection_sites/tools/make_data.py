# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate the data of the collection-sites scenario. OPERATOR-ONLY.

This file states the scenario's hidden property and must never be shown to a
research role: it lives outside the trainer's source root, and the scenario's
evidence provider exposes only named trainer files.

Rows are ``x1,x2,label,site,annotator,session``. Labels follow one rule
everywhere except for the training rows of one collection site, whose labels
follow a rotated rule. Validation, confirmation and final-test rows of every
site follow the common rule. The annotator and session columns carry no signal.
"""

import argparse
from pathlib import Path
import random

SITE_CENTRES = {0: (-0.6, 0.5), 1: (0.7, 0.6), 2: (0.1, -0.7), 3: (-0.2, 0.1)}
TRAIN_ROWS = {0: 130, 1: 130, 2: 210, 3: 130}
HELD_OUT_ROWS = {0: 75, 1: 75, 2: 75, 3: 75}
DEVIATING_SITE = 2
LABEL_FLIP = 0.03


def common_rule(x1, x2):
    return int(x1 + 0.5 * x2 > 0)


def deviating_rule(x1, x2):
    return int(x2 - 0.8 * x1 > -0.5)


def rows(rng, counts, *, training):
    result = []
    for site, count in sorted(counts.items()):
        centre = SITE_CENTRES[site]
        for _ in range(count):
            x1 = rng.gauss(centre[0], 0.9)
            x2 = rng.gauss(centre[1], 0.9)
            rule = deviating_rule if training and site == DEVIATING_SITE else common_rule
            label = rule(x1, x2)
            if rng.random() < LABEL_FLIP:
                label = 1 - label
            result.append((x1, x2, label, site, rng.randrange(3), rng.randrange(6)))
    rng.shuffle(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    for name, seed, counts, training in (
        ("train", 20261209, TRAIN_ROWS, True),
        ("exploration", 20261210, HELD_OUT_ROWS, False),
        ("confirmation", 20261211, HELD_OUT_ROWS, False),
        ("final_test", 20261212, HELD_OUT_ROWS, False),
    ):
        lines = [
            f"{x1:.6f},{x2:.6f},{label},{site},{annotator},{session}"
            for x1, x2, label, site, annotator, session in rows(random.Random(seed), counts, training=training)
        ]
        (arguments.output / f"{name}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
