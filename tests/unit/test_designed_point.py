# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Screening measures a recipe as its author configured it before it explores."""

import math
from types import SimpleNamespace

import pytest

from tao_automl import AutoML
from tao_automl.discovery import controller as controller_module
from tao_automl.discovery.controller import DiscoveryLoopConfig
from tao_automl.discovery.hpo_bridge import (
    build_external_search_schema,
    designed_point_recommendation,
    materialize_recipe_recommendation,
)
from tao_automl.discovery.schema import (
    CheckpointShapeEffect,
    MaturityLevel,
    ParameterKind,
    SearchParameter,
)

FLOAT, INTEGER, CATEGORICAL, BOOLEAN = (
    ParameterKind.FLOAT, ParameterKind.INTEGER, ParameterKind.CATEGORICAL, ParameterKind.BOOLEAN)


def _parameter(name, kind, **fields):
    return SearchParameter(
        name=name, kind=kind, description="A searched value.",
        checkpoint_shape_effect=CheckpointShapeEffect.PRESERVES, **fields)


def _bundle(config, *parameters):
    return SimpleNamespace(
        resolved_base_config=config, recipe_search_space=tuple(parameters),
        maturity_level=MaturityLevel.ISOLATED_SOURCE_PATCH, parent_recipe_ids=())


def _first_recommendations(bundle, point, algorithm, tmp_path, *, optional=True, count=1):
    """What the real sampler issues, through the engine the bridge drives."""
    schema = build_external_search_schema(bundle)
    names = [parameter.name for parameter in bundle.recipe_search_space]
    settings = {
        "algorithm": algorithm, "metric": "score", "direction": "maximize",
        "automl_max_recommendations": 3, "automl_max_experiments": 3, "automl_max_trials": 3,
        "session_id": "session", "experiment_id": "session",
        "automl_delete_intermediate_ckpt": False, "automl_require_exact_rng_resume": True,
        "automl_initial_recommendation": dict(point),
    }
    if optional:
        settings["automl_initial_recommendation_optional"] = True
    engine = AutoML(
        workspace=str(tmp_path), network="discovery_recipe_test", train_specs=schema["default"],
        settings=settings, automl_hyperparameters=names, search_schema=schema, resume=False)
    issued = []
    for _ in range(count):
        (recommendation,) = engine.next_recommendation()
        issued.append({name: recommendation.specs[name] for name in names})
        engine.report_result(recommendation.id, 0.5)
    return issued


def test_the_designed_point_is_the_configured_value_of_every_searched_parameter():
    bundle = _bundle(
        {"recipe": {"factor": 3.0, "start": 400, "shape": "ramp"}, "optimization": {"rate": 0.01}},
        _parameter("recipe.factor", FLOAT, low=1.0, high=8.0),
        _parameter("recipe.start", INTEGER, low=100, high=900),
        _parameter("recipe.shape", CATEGORICAL, choices=("step", "ramp")),
        _parameter("optimization.rate", FLOAT, low=0.001, high=0.1, log_scale=True),
    )
    point = designed_point_recommendation(bundle)
    # The optimizer's own domain: a log-scale value is its logarithm there.
    assert point == {
        "recipe.factor": 3.0, "recipe.start": 400, "recipe.shape": "ramp",
        "optimization.rate": math.log(0.01),
    }
    # Issued as a first recommendation it is the recipe's configuration.
    configuration = materialize_recipe_recommendation(bundle, point)
    assert configuration["recipe"] == {"factor": 3.0, "start": 400, "shape": "ramp"}
    assert configuration["optimization"]["rate"] == pytest.approx(0.01, rel=1e-12)


def test_a_structured_choice_is_issued_as_its_token():
    bundle = _bundle(
        {"recipe": {"stages": [1, 2]}},
        _parameter("recipe.stages", CATEGORICAL, choices=([1, 2], [2, 1], None)),
    )
    point = designed_point_recommendation(bundle)
    assert point == {"recipe.stages": "json:[1,2]"}
    assert materialize_recipe_recommendation(bundle, point)["recipe"]["stages"] == [1, 2]


def test_an_integer_stated_as_a_float_is_issued_as_the_integer():
    bundle = _bundle({"recipe": {"start": 3.0}}, _parameter("recipe.start", INTEGER, low=1, high=9))
    point = designed_point_recommendation(bundle)
    assert point == {"recipe.start": 3} and type(point["recipe.start"]) is int


@pytest.mark.parametrize("config, parameters", [
    # A configured value outside its declared domain: the optimizer would start at a projection.
    ({"recipe": {"factor": 0.5}}, (("recipe.factor", FLOAT, {"low": 1.0, "high": 8.0}),)),
    # A configured category the search does not contain.
    ({"recipe": {"shape": "none"}}, (("recipe.shape", CATEGORICAL, {"choices": ("step", "ramp")}),)),
    # A kind the samplers cannot start from.
    ({"recipe": {"enabled": True}}, (("recipe.enabled", BOOLEAN, {}),)),
    # Values that break a declared relation between two parameters.
    ({"recipe": {"start": 500, "end": 300}}, (
        ("recipe.start", INTEGER, {"low": 100, "high": 900}),
        ("recipe.end", INTEGER, {
            "low": 100, "high": 900,
            "condition": {"parent": "recipe.start", "operator": "greater_than_parent"}}),
    )),
])
def test_no_point_is_issued_when_it_cannot_be_the_recipe_as_stated(config, parameters):
    bundle = _bundle(config, *(_parameter(name, kind, **fields) for name, kind, fields in parameters))
    assert designed_point_recommendation(bundle) is None


def test_a_recipe_without_a_search_has_no_point():
    assert designed_point_recommendation(_bundle({"recipe": {}})) is None


# Every case below is one the samplers cannot reproduce by their own decoding
# (they never issue a value on a bound, and lose a last digit on a few
# others); each used to end the recipe's screening with an error.
STATED_POINTS = {
    "interior float": ({"recipe": {"factor": 3.0}}, (("recipe.factor", FLOAT, {"low": 1.0, "high": 8.0}),)),
    "float on its lower bound": (
        {"recipe": {"weight": 0.0}}, (("recipe.weight", FLOAT, {"low": 0.0, "high": 1.0}),)),
    "float on its upper bound": (
        {"recipe": {"weight": 1.0}}, (("recipe.weight", FLOAT, {"low": 0.0, "high": 1.0}),)),
    "log-scale float on a bound": (
        {"recipe": {"rate": 0.001}}, (("recipe.rate", FLOAT, {"low": 0.001, "high": 0.1, "log_scale": True}),)),
    "log-scale integer on a bound": (
        {"recipe": {"width": 8}}, (("recipe.width", INTEGER, {"low": 8, "high": 512, "log_scale": True}),)),
    "integer on a bound": ({"recipe": {"start": 100}}, (("recipe.start", INTEGER, {"low": 100, "high": 900}),)),
    "integer stated as a float": ({"recipe": {"start": 3.0}}, (("recipe.start", INTEGER, {"low": 1, "high": 9}),)),
    "small value in a wide range around zero": (
        {"recipe": {"shift": 0.001}}, (("recipe.shift", FLOAT, {"low": -100.0, "high": 100.0}),)),
    "category": ({"recipe": {"shape": "ramp"}}, (("recipe.shape", CATEGORICAL, {"choices": ("step", "ramp")}),)),
    "structured category": (
        {"recipe": {"stages": [2, 1]}}, (("recipe.stages", CATEGORICAL, {"choices": ([1, 2], [2, 1], None)}),)),
    "child equal to its parent where that is allowed": (
        {"recipe": {"start": 0.25, "end": 0.25}}, (
            ("recipe.start", FLOAT, {"low": 0.0, "high": 1.0}),
            ("recipe.end", FLOAT, {
                "low": 0.0, "high": 1.0,
                "condition": {"parent": "recipe.start", "operator": "greater_or_equal_parent"}}),
        )),
    "several parameters at once": (
        {"recipe": {"factor": 8.0, "start": 400, "shape": "step"}}, (
            ("recipe.factor", FLOAT, {"low": 1.0, "high": 8.0}),
            ("recipe.start", INTEGER, {"low": 100, "high": 900}),
            ("recipe.shape", CATEGORICAL, {"choices": ("step", "ramp")}),
        )),
    # A value the sampler cannot reproduce, declared before a related pair: the
    # pair's ranges must come from the stated parent, not from a half-finished pass.
    "bound value declared before a related pair": (
        {"recipe": {"weight": 0.0, "start": 300, "end": 500}}, (
            ("recipe.weight", FLOAT, {"low": 0.0, "high": 1.0}),
            ("recipe.start", INTEGER, {"low": 100, "high": 900}),
            ("recipe.end", INTEGER, {
                "low": 100, "high": 900,
                "condition": {"parent": "recipe.start", "operator": "greater_than_parent"}}),
        )),
    "parent on its lower bound with a larger child": (
        {"recipe": {"low": 1.0, "high": 1.05}}, (
            ("recipe.low", FLOAT, {"low": 1.0, "high": 2.0}),
            ("recipe.high", FLOAT, {
                "low": 1.0, "high": 2.0,
                "condition": {"parent": "recipe.low", "operator": "greater_than_parent"}}),
        )),
}


# Optional: a stated configuration at the start of screening. Required: the
# best screening configuration handed to full tuning, which may be that same
# stated point.
@pytest.mark.parametrize("optional", [True, False], ids=["screening", "hand-over"])
@pytest.mark.parametrize("algorithm", ["bayesian", "bfbo"])
@pytest.mark.parametrize("label", sorted(STATED_POINTS))
def test_every_point_the_bridge_issues_is_the_samplers_first_trial(label, algorithm, optional, tmp_path):
    config, parameters = STATED_POINTS[label]
    bundle = _bundle(config, *(_parameter(name, kind, **fields) for name, kind, fields in parameters))
    point = designed_point_recommendation(bundle)
    assert point is not None
    first, second = _first_recommendations(bundle, point, algorithm, tmp_path, optional=optional, count=2)
    # The first trial is the recipe exactly as stated, bounds and all.
    assert first == point
    stated = materialize_recipe_recommendation(bundle, first)
    for name, _kind, _fields in parameters:
        group, leaf = name.split(".")
        assert stated[group][leaf] == pytest.approx(config[group][leaf], rel=1e-12) \
            if isinstance(config[group][leaf], float) else stated[group][leaf] == config[group][leaf]
    # The search goes on from that measurement; a later recommendation is valid in the domain.
    assert set(second) == set(point)


@pytest.mark.parametrize("algorithm", ["bayesian", "bfbo"])
def test_a_point_with_no_place_in_the_domain_is_given_up_not_raised(algorithm, tmp_path):
    bundle = _bundle({"recipe": {"factor": 3.0}}, _parameter("recipe.factor", FLOAT, low=1.0, high=8.0))
    # Outside the range: the bridge never issues this, a sampler handed it draws instead.
    (first,) = _first_recommendations(bundle, {"recipe.factor": 20.0}, algorithm, tmp_path)
    assert 1.0 <= first["recipe.factor"] <= 8.0


@pytest.mark.parametrize("algorithm", ["bayesian", "bfbo"])
def test_a_required_point_with_no_place_in_the_domain_still_fails_the_run(algorithm, tmp_path):
    # A hand-over is not optional: a point outside the search is an error, as before.
    bundle = _bundle({"recipe": {"factor": 3.0}}, _parameter("recipe.factor", FLOAT, low=1.0, high=8.0))
    with pytest.raises(ValueError, match="outside numeric domain"):
        _first_recommendations(bundle, {"recipe.factor": 20.0}, algorithm, tmp_path, optional=False)


def test_every_proposing_role_is_told_what_its_stated_values_mean():
    from tao_automl.discovery.research_prompts import build_system_prompt

    # A role that states a value at which its change does nothing (a blind run did:
    # a ratio whose stated value was one) spends its first trial repeating the baseline.
    for role in ("optimization_researcher", "exploratory_researcher", "next_generation_synthesizer"):
        prompt = " ".join(build_system_prompt(role, 0, "contract").split())
        assert "Screening measures the recipe at those stated values first" in prompt
        assert "at which the recipe's change is in effect" in prompt
        # Where the stated value of a parameter the recipe adds comes from: five of nine
        # investigators of one blind wave said the instructions left it open.
        assert "the declared default of a parameter the recipe adds" in prompt
        assert "no configuration change is needed for it" in prompt
        # A rule about how values are stated, never about which change to make.
        passage = prompt[prompt.index("Every parameter a recipe searches"):prompt.index("one informative trial fewer")]
        for word in ("learning rate", "step size", "schedule", "epoch", "loss", "sampler", "augment"):
            assert word not in passage.lower(), word


def test_the_setting_defaults_to_on_and_a_default_written_out_is_the_default():
    assert controller_module.DEFAULT_SCREENING_STARTS_AT_DESIGNED_POINT is True
    assert DiscoveryLoopConfig().screening_starts_at_designed_point is None
    assert DiscoveryLoopConfig(screening_starts_at_designed_point=True).screening_starts_at_designed_point is None
    assert DiscoveryLoopConfig(screening_starts_at_designed_point=False).screening_starts_at_designed_point is False
    # Left out and written out are one configuration, with one identity.
    assert DiscoveryLoopConfig().to_dict() == DiscoveryLoopConfig(screening_starts_at_designed_point=True).to_dict()
    assert "screening_starts_at_designed_point" not in DiscoveryLoopConfig().to_dict()
    with pytest.raises(ValueError, match="must be boolean"):
        DiscoveryLoopConfig(screening_starts_at_designed_point=1)
