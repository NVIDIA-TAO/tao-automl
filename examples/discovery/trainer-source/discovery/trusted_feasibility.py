# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Non-attesting template for an operator-owned Discovery feasibility harness.

Replace this file with trainer-specific, independently implemented checks that
write ``discovery_smoke.json``, then update its SHA-256 in trainer_adapter.yaml.
The template deliberately fails so it can never grant GPU budget by accident.
"""

raise SystemExit(
    "implement independent trainer feasibility checks and update the pinned SHA-256"
)
