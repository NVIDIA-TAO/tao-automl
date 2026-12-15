# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mean softmax cross entropy over a batch and its derivative with respect to the logits."""
from model import np


def loss_and_gradient(logits, labels):
    if labels.min() < 0 or labels.max() >= logits.shape[1]:
        raise ValueError("labels outside the model's classes")
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probability = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    picked = np.arange(len(labels))
    loss = float(-log_probability[picked, labels].mean())
    derivative = np.exp(log_probability)
    derivative[picked, labels] -= 1.0
    return loss, derivative / len(labels)
