# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Binary cross entropy and its derivative with respect to the model logit."""
import math
from model import probability


def loss_and_gradient(score, label):
    if label not in (0, 1):
        raise ValueError("binary labels required")
    loss = max(score, 0.0) - label * score + math.log1p(math.exp(-abs(score)))
    return loss, probability(score) - label
