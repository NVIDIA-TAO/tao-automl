# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``hpo-fixture`` model (``hpo_fixture_models``) as a request carries it: its configuration
entry ``{"schema", "defaults", "tunable"}``, built the way an image's describe document builds
``capabilities.configurations`` — the schema and defaults of its ``ExperimentConfig`` and the
ranges of its ``automl`` marks.
"""

from collections.abc import Mapping
from copy import deepcopy
from functools import cache
from typing import Any

from khai.core.cv.config import ConfigSpec, installed
from khai.core.cv.config import loader
from khai.core.cv.config.tuning import tunable_map

MODEL = "hpo-fixture"
SPEC = ConfigSpec(name="hpo-test", models="hpo_fixture_models")


@cache
def _entry() -> dict[str, Any]:
    """The fixture model's configuration entry, read once through tao-khai's loader."""
    with installed(SPEC):
        recipe = loader.model_recipe(MODEL)
    schema = recipe["config_schema"]
    return {"schema": schema, "defaults": recipe["defaults"], "tunable": tunable_map(schema)}


def configuration() -> dict[str, Any]:
    """A fresh copy of the fixture model's configuration entry."""
    return deepcopy(_entry())


def with_configuration(request: Mapping[str, Any]) -> dict[str, Any]:
    """``request`` in the gear's call shape: a request for the fixture model carries its
    configuration (where tao-khai's proposer looked the model up by id); any other is unchanged.
    """
    if request["model"] != MODEL:
        return dict(request)
    return {**request, "configuration": configuration()}
