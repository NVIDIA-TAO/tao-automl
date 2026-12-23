# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gear's declaration files (``khai_automl/gear/``) as the tests read them."""

from pathlib import Path
from typing import Any

import yaml
from khai.core.cv.workflows.declarations import load_components

PACKAGE = Path(__file__).resolve().parents[2]
GEAR = PACKAGE / "gear"


def declared(name: str) -> dict[str, Any]:
    """The mapping of the declaration file ``name`` (``gear.yaml``, ``steps.yaml``, ...);
    ``components.yaml`` through ``load_components`` (its ``$defs`` expanded)."""
    if name == "components.yaml":
        return load_components(GEAR)
    return yaml.safe_load((GEAR / name).read_text())


def workflows() -> dict[str, dict[str, Any]]:
    """The gear's workflows by id (``workflows/<id>.yaml``)."""
    return {path.stem: yaml.safe_load(path.read_text()) for path in sorted((GEAR / "workflows").glob("*.yaml"))}


def component(name: str) -> dict[str, Any]:
    """The ``components.yaml`` entry of component ``name``."""
    return declared("components.yaml")[name]


def gear_defaults() -> dict[str, Any]:
    """The gear's default settings (``gear.yaml`` ``defaults.values``)."""
    return declared("gear.yaml")["defaults"]["values"]
