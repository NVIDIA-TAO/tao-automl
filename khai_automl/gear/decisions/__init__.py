# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""HPO-gear decisions, as pure rules (JSON in, JSON out): the trial proposer (``propose``, over
``sampler``'s draws and grid points and ``bayesian``'s expected-improvement ranking) and the
layout of the ``propose_trial`` step (``layout``).

``DECISIONS`` is what the hpo plug-in registers (``ops/plugin.py``): component name -> the rule.
A rule takes the call (``input``, ``answer``, ``ask``) and returns ``{"decision", "reason"}``;
neither rule asks. Each component's request and result schemas are declared in
``gear/components.yaml``. The rules import the standard library, ``khai.core`` and this package
only.
"""

from khai_automl.gear.decisions import layout, propose

DECISIONS = {
    propose.COMPONENT: propose.decide_trial,
    layout.COMPONENT: layout.decide_layout,
}

__all__ = ["DECISIONS"]
