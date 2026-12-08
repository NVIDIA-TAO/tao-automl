# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trainable binary classifier; the evaluator uses this same forward map."""
import math


def features(value):
    """Return trainable coordinates, not an answer or a metric."""
    return [1.0, float(value)]


def logit(weights, value):
    values = features(value)
    if len(weights) != len(values):
        raise ValueError("checkpoint/model shape mismatch")
    return sum(weight * feature for weight, feature in zip(weights, values))


def probability(score):
    """Stable logistic link."""
    if score >= 0:
        return 1.0 / (1.0 + math.exp(-score))
    exp_score = math.exp(score)
    return exp_score / (1.0 + exp_score)
