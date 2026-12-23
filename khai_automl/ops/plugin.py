# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hpo stack's plug-in: it publishes the hpo gear's declarations (``gear/``) through the
image's describe document and runs the gear's decisions (``gear/decisions``: the trial proposer
and the ``propose_trial`` layout) as ``decide`` Jobs. The image runs nothing else: a trial's
training and evaluation are Jobs of the model's stack.

``decisions()`` joins the three places a decision is declared: ``gear.yaml`` names the component
of each decision point and ``steps.yaml`` the layout of a step type, ``components.yaml`` holds its
request and result schemas and ``gear/decisions`` its function. A component missing from one of them is the gear's own error.
"""

from pathlib import Path
from typing import Any

import yaml
from khai.core.cv.api import ErrorCode, Operation
from khai.core.cv.api import load_components
from khai.core.cv.api import KhaiError
from khai.op.api import Decision
from khai.op.api import Registries, StackPlugin

from khai_automl.gear.decisions import DECISIONS

GEAR_ROOT = Path(__file__).resolve().parent.parent / "gear"


def _declared(name: str) -> dict[str, Any]:
    """The mapping of the gear's declaration file ``name``."""
    return yaml.safe_load((GEAR_ROOT / name).read_text())


def _named() -> list[str]:
    """The components the declarations name, sorted: the ones of ``gear.yaml``'s decision points
    and the ``layout`` of each step type of ``steps.yaml``. ``KhaiError`` (``schema``) unless
    they are exactly the components ``gear/decisions`` has a function for.
    """
    points = {point["component"] for point in _declared("gear.yaml")["decisions"].values()}
    layouts = {step["layout"] for step in _declared("steps.yaml").values() if step.get("layout")}
    named = points | layouts
    if named != set(DECISIONS):
        raise KhaiError(
            ErrorCode.SCHEMA.value,
            f"gear.yaml and steps.yaml name the decision components {sorted(named)};"
            f" gear/decisions has {sorted(DECISIONS)}",
        )
    return sorted(named)


def decisions() -> list[Decision]:
    """The gear's decisions as the plug-in registers them: each component ``gear.yaml`` names
    for a decision point or ``steps.yaml`` names as a step type's layout, with its schemas from
    ``components.yaml``. Neither rule asks, so none answers a decision
    point (``point`` is ``None``). ``KhaiError`` (``schema``) for a component ``components.yaml``
    does not declare.
    """
    components = load_components(GEAR_ROOT)
    registered = []
    for component in _named():
        if component not in components:
            raise KhaiError(ErrorCode.SCHEMA.value, f"components.yaml does not declare {component}")
        declared = components[component]
        registered.append(
            Decision(
                component=component,
                point=None,
                input_schema=declared["request"],
                output_schema=declared["result"],
                decide=DECISIONS[component],
            )
        )
    return registered


def _register(tables: Registries) -> None:
    """Add the hpo gear's decisions, each under its component name."""
    for decision in decisions():
        tables.decisions.add(decision)


PLUGIN = StackPlugin(
    name="hpo",
    operations=frozenset({Operation.DECIDE}),
    packs_root=None,
    register=_register,
    gear_root=GEAR_ROOT,
    khai_api={"op": 1, "core": 1},
)
