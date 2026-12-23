# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures shared by the khai_automl suites."""

import pytest

from khai.core.cv.config import ConfigSpec, installed


@pytest.fixture(autouse=True)
def _fixture_models():
    """Declare the tiny fixture models for every test: the config loader sees the same ids the
    tests name, without any gear package installed."""
    with installed(ConfigSpec(name="hpo-test", models="fixtures.models")):
        yield
