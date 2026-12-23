# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The HPO gear (sequential hyperparameter search, the ``hpo`` workflow): its declarations
(``gear.yaml``, ``steps.yaml``, ``components.yaml``, ``workflows/``) and its rules (``decisions``:
the trial proposer and the layout of the ``propose_trial`` step), which ``decide`` Jobs run in
the hpo image."""
