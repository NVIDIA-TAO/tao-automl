# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A source-editable loss scale whose analytic gradient is actually applied."""

LOSS_OFFSET = 0.0


def training_loss(prediction, target):
    return (1.0 + 20.0 * LOSS_OFFSET) * (prediction - target) ** 2


def prediction_gradient(prediction, target):
    return 2.0 * (1.0 + 20.0 * LOSS_OFFSET) * (prediction - target)
