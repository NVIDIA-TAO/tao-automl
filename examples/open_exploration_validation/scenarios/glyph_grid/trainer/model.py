# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trainable ten-class classifier over an 8 by 8 scan; the evaluator uses this same forward map."""
import os

# One thread, so a run is the same arithmetic wherever it executes.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402

INPUTS = 64
HIDDEN = 64
CLASSES = 10


def shapes():
    """Name and shape of every trainable array, in a fixed order."""
    return {
        "w1": (INPUTS, HIDDEN),
        "b1": (HIDDEN,),
        "w2": (HIDDEN, CLASSES),
        "b2": (CLASSES,),
    }


def arrays(weights):
    """Return the stored weights as float arrays, refusing a checkpoint of another shape."""
    result = {}
    for name, shape in shapes().items():
        value = np.array(weights[name], dtype=np.float64)
        if value.shape != shape:
            raise ValueError("checkpoint/model shape mismatch")
        result[name] = value
    return result


def forward(weights, inputs):
    """Return ``(logits, hidden pre-activations)`` for a batch of scans."""
    hidden = inputs @ weights["w1"] + weights["b1"]
    return np.maximum(hidden, 0.0) @ weights["w2"] + weights["b2"], hidden


def predict(weights, inputs):
    """Class of the largest logit for each scan."""
    return forward(weights, inputs)[0].argmax(axis=1)
