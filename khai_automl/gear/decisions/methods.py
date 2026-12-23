# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How the trial proposer draws a trial's hyperparameters — the HPO gear's own names: ``random``
re-draws, ``grid`` walks the cartesian product, ``bayesian`` maximizes a Gaussian process's
expected improvement over the scored trials.
"""

from khai.core.cv.api import Name


class Method(Name):
    """A hyperparameter search method the proposer offers (a request's ``method``)."""

    RANDOM = "random"
    GRID = "grid"
    BAYESIAN = "bayesian"


METHODS = Method.values()

__all__ = ["METHODS", "Method"]
