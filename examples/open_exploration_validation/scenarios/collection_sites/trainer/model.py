# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trainable binary classifier over two measurements; the evaluator uses this same forward map."""
import math


def features(example):
    """Return the trainable coordinates of one example ``(x1, x2, ...)``."""
    return [1.0, float(example[0]), float(example[1])]


def logit(weights, example):
    values = features(example)
    if len(weights) != len(values):
        raise ValueError("checkpoint/model shape mismatch")
    return sum(weight * feature for weight, feature in zip(weights, values))


def probability(score):
    """Stable logistic link."""
    if score >= 0:
        return 1.0 / (1.0 + math.exp(-score))
    exp_score = math.exp(score)
    return exp_score / (1.0 + exp_score)
