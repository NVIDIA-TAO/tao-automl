# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The golden proposals: for every request recorded from the implementation the gear was moved
from (``fixtures/golden_propose.json``, written by ``fixtures/generate_golden.py`` before the
move), this package's ``propose`` returns the recorded trial — or fails with the recorded error —
for the methods ``random``, ``grid`` and ``bayesian``.

Only the call shape differs: where the recorded implementation looked a declared model up by its
id, the request carries the model's configuration. Floats are compared to 1e-9 relative, so
another platform's last bit of ``math.exp`` / ``math.log`` does not fail the suite; everything
else — integers, strings, booleans, the error's type and message — is compared exactly.
"""

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from fixture_model import with_configuration
from gear_files import component
from khai.core.cv.validation import check_json
from khai_automl.gear.decisions import methods
from khai_automl.gear.decisions.propose import propose

GOLDEN = json.loads((Path(__file__).resolve().parent / "fixtures" / "golden_propose.json").read_text())
CASES = GOLDEN["cases"]


def same(got: Any, expected: Any) -> bool:
    """Whether two JSON values are equal: floats to 1e-9 relative, the rest exactly (a boolean
    never equals a number).
    """
    if isinstance(expected, dict):
        same_keys = isinstance(got, dict) and got.keys() == expected.keys()
        return same_keys and all(same(got[key], expected[key]) for key in expected)
    if isinstance(expected, list):
        return isinstance(got, list) and len(got) == len(expected) and all(map(same, got, expected))
    if type(expected) is float:
        return type(got) is float and math.isclose(got, expected, rel_tol=1e-9, abs_tol=0.0)
    return type(got) is type(expected) and got == expected


def outcome(request: dict[str, Any]) -> dict[str, Any]:
    """What ``propose`` does with ``request``, in the golden file's form."""
    try:
        return {"result": propose(request)}
    except ValueError as error:
        return {"error": {"type": type(error).__name__, "message": str(error)}}


def kind_of(expected: dict[str, Any]) -> str:
    """A recorded outcome's kind: ``error``, the ``default`` trial, a ``model``-based proposal
    (it carries ``acquisition``) or a ``plain`` one.
    """
    if "error" in expected:
        return "error"
    if expected["result"]["default"]:
        return "default"
    return "model" if "acquisition" in expected["result"] else "plain"


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_propose_returns_the_recorded_outcome(case):
    request = with_configuration(case["request"])
    got = json.loads(json.dumps(outcome(request)))  # as it travels
    assert same(got, case["expected"]), (got, case["expected"])


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_the_recorded_requests_and_results_meet_the_components_schemas(case):
    """The request shape the proposer was moved with is the one ``components.yaml`` declares."""
    declared = component("hpo.propose")
    check_json(with_configuration(case["request"]), declared["request"], "request")
    if "result" in case["expected"]:
        check_json(case["expected"]["result"], declared["result"], "result")


def test_the_golden_file_covers_every_method_and_outcome():
    """Each method has plain proposals and failures recorded; ``bayesian`` also has model-based
    proposals (``acquisition``) and random fallbacks; every method has its default trial.
    """
    kinds = Counter()
    for case in CASES:
        kinds[(case["request"]["method"], kind_of(case["expected"]))] += 1
    assert {method for method, _ in kinds} == set(methods.METHODS)
    for method in methods.METHODS:
        assert all(kinds[(method, kind)] > 0 for kind in ("default", "plain", "error")), method
    assert kinds[(methods.Method.BAYESIAN, "model")] > 0
    assert sum(kinds.values()) == len(CASES) == 144


def test_the_comparison_tells_values_apart():
    assert same({"a": [1, 1.0, "x", True, None]}, {"a": [1, 1.0, "x", True, None]})
    assert same(0.1 + 0.2, 0.3)
    assert not same(0.3001, 0.3)
    assert not same(1, 1.0) and not same(True, 1) and not same({"a": 1}, {"a": 1, "b": 2})
