# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Training-only objective behavior for the classification fixture."""

LOSS_OFFSET = 0.0


def training_loss(prediction, label):
    """Return the fixture's deterministic squared-error training objective."""
    return (prediction - label) ** 2 + LOSS_OFFSET
