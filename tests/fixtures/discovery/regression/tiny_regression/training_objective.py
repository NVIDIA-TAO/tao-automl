# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Training-only objective behavior for the regression fixture."""

LOSS_OFFSET = 0.0


def training_loss(prediction, target):
    """Return the fixture's deterministic squared-error training objective."""
    return (prediction - target) ** 2 + LOSS_OFFSET
