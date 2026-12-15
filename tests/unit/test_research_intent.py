# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Research intents, typed predictions, exploration capacity and the expectation ledger."""

from dataclasses import replace

import pytest

from tao_automl.discovery.expectations import (
    BaselineReference,
    baseline_reference,
    build_expectation_ledger,
    expected_maximum_of_standard_normals,
    open_leads,
    oriented_change,
    replication_candidates,
    student_t_quantile,
    unexpected_records,
)
from tao_automl.discovery.research import (
    GenerationAllocation,
    GenerationCategory,
    InvestigationOutput,
    ResearchEngine,
    ResearchProposalContractError,
    _diverse_initial_proposal_limit,
    _validate_follow_up_proposal,
    deduplicate_and_validate_proposals,
    exploration_slot_bounds,
    json_schema_for,
    undeclared_intent_reason,
)
from tao_automl.discovery.research_hypotheses import ResearchHypothesis
from tao_automl.discovery.research_prompts import build_system_prompt
from tao_automl.discovery.schema import (
    CheckpointShapeEffect,
    ConfigMutation,
    ConfigMutationKind,
    ExpectationOutcome,
    ExperimentResult,
    ExperimentStatus,
    ImplementationKind,
    LearningCurvePoint,
    MaturityLevel,
    MetricDirection,
    ParameterKind,
    PredictedEffect,
    ResearchEvidencePacket,
    ResearchIntent,
    ResearchProposal,
    ResourceProfile,
    RiskLevel,
    SchemaValidationError,
    SearchParameter,
    SettledChoice,
    SplitPurpose,
    ProposalStatus,
    VariationScope,
)
from tao_automl.discovery.research_prompts import EXPLORATION_METHOD
from pathlib import Path

from tao_automl.discovery import research as research_module
from tao_automl.discovery import schema as schema_module


FOLLOW_UP = GenerationCategory.FOLLOW_UP_UNEXPECTED_RESULTS


def proposal(identity="p", *, intent=None, prediction=None, surfaces=("optimizer",), references=("e1",)):
    """A minimal valid proposal; intent and prediction are absent unless given."""
    parameter = SearchParameter(
        name="optimization.learning_rate", kind=ParameterKind.FLOAT, low=0.01, high=0.1,
        description="Step size.", checkpoint_shape_effect=CheckpointShapeEffect.PRESERVES,
    )
    return ResearchProposal(
        proposal_id=identity,
        generation_number=0,
        title=f"Idea {identity}",
        mechanism_category=f"category-{identity}",
        hypothesis=f"A bounded change {identity} alters what the trained model can represent.",
        baseline_observation="The baseline reaches a stable validation value.",
        expected_metric_or_slice_effect="Validation accuracy changes by a measurable amount.",
        evidence_references=tuple(references),
        implementation_kind=ImplementationKind.CONFIG_ONLY,
        maturity_level=MaturityLevel.DECLARED_PARAMETER,
        implementation_plan="Set one declared configuration value and search it.",
        configuration_changes=(ConfigMutation(("optimization", "learning_rate"), ConfigMutationKind.SET, 0.05),),
        source_changes=(),
        new_files=(),
        dependency_changes=(),
        files_or_modules_affected=("training.py",),
        proposed_search_space=(parameter,),
        smoke_test_plan="Run the required gates.",
        compatibility_tags=(),
        incompatibility_tags=(),
        checkpoint_compatibility="Shape unchanged.",
        estimated_training_cost=ResourceProfile(),
        estimated_inference_cost=ResourceProfile(),
        deployment_impact="None.",
        risk=RiskLevel.LOW,
        confidence=0.5,
        success_measurement=f"Compare measured accuracy for {identity} with the baseline.",
        likely_failure_modes=("No measurable change.",),
        why_metric_should_change="The update rule changes the trained weights.",
        exact_behavior_change=f"Set the learning rate for {identity} to a searched value.",
        changed_surfaces=tuple(surfaces),
        checkpoint_shape_effect=CheckpointShapeEffect.PRESERVES,
        research_intent=intent,
        predicted_effect=prediction,
    )


def prediction(low, high, *, transient=False):
    return PredictedEffect(low, high, "Stated before the run from the visible baseline trajectory.", transient)


def result(recipe, value, curve=(), *, metric="accuracy"):
    return ExperimentResult(
        experiment_id=f"exp-{recipe}", recipe_id=recipe, status=ExperimentStatus.COMPLETED,
        split_name="exploration", split_purpose=SplitPurpose.EXPLORATION_VALIDATION,
        metrics={metric: value}, resource_usage=ResourceProfile(), seed=0, faithful=True,
        learning_curve=tuple(LearningCurvePoint(step, {metric: item}) for step, item in curve),
    )


# ------------------------------------------------------------------ schema


def test_absent_intent_and_prediction_leave_stored_records_unchanged():
    legacy = proposal("legacy")
    payload = legacy.to_dict()
    assert "research_intent" not in payload and "predicted_effect" not in payload
    assert ResearchProposal.from_dict(payload).content_hash == legacy.content_hash
    declared = replace(
        legacy, research_intent=ResearchIntent.CHALLENGE_ASSUMPTION,
        predicted_effect=prediction(-0.02, 0.0), content_hash="",
    )
    assert declared.content_hash != legacy.content_hash
    # The same mechanism under another declared purpose is still the same idea.
    assert declared.semantic_hash == legacy.semantic_hash
    assert ResearchProposal.from_dict(declared.to_dict()).predicted_effect == declared.predicted_effect


def test_predicted_effect_requires_an_ordered_finite_interval_and_a_basis():
    with pytest.raises(SchemaValidationError):
        PredictedEffect(0.1, 0.0, "reversed interval is not a prediction")
    with pytest.raises(SchemaValidationError):
        PredictedEffect(float("nan"), 0.0, "not finite")
    with pytest.raises(SchemaValidationError):
        PredictedEffect(0.0, 0.1, "  ")


def test_new_responses_must_declare_intent_and_prediction():
    schema = json_schema_for(InvestigationOutput)
    proposal_schema = schema["properties"]["proposals"]["items"]
    assert {"research_intent", "predicted_effect"} <= set(proposal_schema["required"])
    assert "null" not in str(proposal_schema["properties"]["research_intent"].get("type"))
    hypothesis_schema = schema["properties"]["hypotheses"]["items"]
    assert "research_intent" in hypothesis_schema["required"]
    assert "research_intent" in {field for field in ResearchHypothesis.__dataclass_fields__}


def test_protocol_version_and_prompts_cover_the_new_contract():
    assert ResearchEngine.DURABLE_RESEARCH_PROTOCOL_VERSION >= 49
    common = build_system_prompt("optimization_researcher", 0, "contract")
    for value in ResearchIntent:
        assert value.value in common
    assert "predicted_effect" in common
    critic = build_system_prompt("scientific_critic", 0, "contract")
    assert "Never set" in critic and "no failure was observed" in critic
    assert "expectation_ledger" in build_system_prompt("experiment_result_analyst", 1, "contract")
    explorer = build_system_prompt("exploratory_researcher", 0, "contract")
    assert "characterize_response" in explorer


# ------------------------------------------------------- deterministic screening


def test_undeclared_intent_or_prediction_is_rejected_before_critique():
    assert undeclared_intent_reason(proposal("a")) == "proposal declares no research_intent"
    only_intent = proposal("b", intent=ResearchIntent.EXPLORE_UNTESTED_MECHANISM)
    assert "predicted_effect" in undeclared_intent_reason(only_intent)
    vague = proposal("c", intent=ResearchIntent.EXPLORE_UNTESTED_MECHANISM,
                     prediction=PredictedEffect(0.0, 0.1, "a guess"))
    assert "too vague" in undeclared_intent_reason(vague)
    complete = proposal("d", intent=ResearchIntent.CHARACTERIZE_RESPONSE, prediction=prediction(-0.05, 0.0))
    assert undeclared_intent_reason(complete) is None
    follow_up = proposal("e", intent=ResearchIntent.FOLLOW_UP_UNEXPECTED_RESULT,
                         prediction=prediction(0.0, 0.05), references=("e1", "expectation:r1"))
    assert "left its predicted interval" in undeclared_intent_reason(follow_up)
    assert undeclared_intent_reason(follow_up, frozenset({"expectation:r1"})) is None


def test_engine_screening_rejects_undeclared_proposals_only_when_required():
    undeclared = proposal("a")
    declared = proposal("b", intent=ResearchIntent.ADDRESS_OBSERVED_FAILURE, prediction=prediction(0.0, 0.05))
    arguments = dict(generation_number=0, maximum_maturity_level=3,
                     known_evidence_references=frozenset({"e1"}))
    viable, rejected = deduplicate_and_validate_proposals([undeclared, declared], **arguments)
    assert [item.proposal_id for item in viable] == ["a", "b"] and not rejected
    viable, rejected = deduplicate_and_validate_proposals(
        [undeclared, declared], require_declared_intent=True, **arguments)
    assert [item.proposal_id for item in viable] == ["b"]
    assert rejected[0].status == ProposalStatus.REJECTED
    assert rejected[0].rejection_reason == "proposal declares no research_intent"


def test_exploration_slot_bounds_never_round_exploration_away():
    assert exploration_slot_bounds(0, 0.25, 0.5) == (0, 0)
    assert exploration_slot_bounds(1, 0.25, 0.5) == (0, 0)
    assert exploration_slot_bounds(2, 0.25, 0.5) == (1, 1)
    assert exploration_slot_bounds(8, 0.25, 0.5) == (2, 4)
    assert exploration_slot_bounds(8, 0.0, 0.5) == (0, 4)
    assert exploration_slot_bounds(8, 0.0, 0.0) == (0, 0)


def test_first_wave_reserves_and_caps_exploratory_candidates():
    failure_driven = [
        proposal(f"f{index}", intent=ResearchIntent.ADDRESS_OBSERVED_FAILURE,
                 prediction=prediction(0.0, 0.05), surfaces=(f"surface{index}",))
        for index in range(6)
    ]
    exploratory = [
        proposal(f"x{index}", intent=ResearchIntent.CHARACTERIZE_RESPONSE,
                 prediction=prediction(-0.05, 0.0), surfaces=("optimizer",))
        for index in range(4)
    ]
    candidates = [*failure_driven, *exploratory]
    # Without a reserve the late, same-surface exploratory ideas are all cut.
    selected, overflow = _diverse_initial_proposal_limit(candidates, 4)
    assert all(item.proposal_id.startswith("f") for item in selected)
    assert len(selected) + len(overflow) == len(candidates)
    selected, overflow = _diverse_initial_proposal_limit(
        candidates, 4, exploration_floor=1, exploration_cap=2)
    kinds = [item.proposal_id[0] for item in selected]
    assert kinds.count("x") == 1 and len(selected) == 4
    # The cap holds even when exploratory candidates come first and are diverse.
    crowded = [
        *(replace(item, changed_surfaces=(f"new{index}",), content_hash="")
          for index, item in enumerate(exploratory)),
        *failure_driven,
    ]
    selected, _ = _diverse_initial_proposal_limit(crowded, 4, exploration_floor=1, exploration_cap=2)
    assert [item.proposal_id[0] for item in selected].count("x") == 2
    # A wave that is not over capacity is returned untouched.
    assert _diverse_initial_proposal_limit(candidates[:3], 4, exploration_floor=1, exploration_cap=1) == (
        candidates[:3], [])


def test_the_exploration_cap_never_leaves_a_slot_empty():
    exploratory = [
        proposal(f"x{index}", intent=ResearchIntent.CHARACTERIZE_RESPONSE,
                 prediction=prediction(-0.05, 0.0), surfaces=("optimizer",))
        for index in range(6)
    ]
    one_failure = proposal("f0", intent=ResearchIntent.ADDRESS_OBSERVED_FAILURE,
                           prediction=prediction(0.0, 0.05), surfaces=("loss",))
    # Nothing but exploratory candidates: the cap protects nobody, so the wave is filled.
    selected, overflow = _diverse_initial_proposal_limit(exploratory, 4, exploration_floor=1, exploration_cap=2)
    assert len(selected) == 4 and len(overflow) == 2
    # One failure-driven candidate keeps its slot; the rest of the wave is still used.
    selected, _ = _diverse_initial_proposal_limit(
        [one_failure, *exploratory[:5]], 4, exploration_floor=1, exploration_cap=2)
    assert len(selected) == 4 and "f0" in {item.proposal_id for item in selected}
    # A one-slot wave has bounds (0, 0) and is still filled.
    selected, _ = _diverse_initial_proposal_limit(exploratory[:2], 1, exploration_floor=0, exploration_cap=0)
    assert len(selected) == 1
    # With a floor and a cap of zero a failure-driven candidate always wins the slot.
    selected, _ = _diverse_initial_proposal_limit(
        [*exploratory[:2], one_failure], 1, exploration_floor=0, exploration_cap=0)
    assert [item.proposal_id for item in selected] == ["f0"]


# -------------------------------------------------------------- allocation

SCHEDULED = [item for item in GenerationCategory if item is not FOLLOW_UP]
NOVELTY = GenerationCategory.HIGH_NOVELTY_CHALLENGERS


def test_default_allocation_keeps_the_released_identity():
    default = GenerationAllocation()
    assert default.to_dict() == {
        "refine_successful_mechanisms": 0.35, "address_remaining_failure_modes": 0.30,
        "compose_complementary_winners": 0.25, "high_novelty_challengers": 0.10,
    }
    assert default.follow_up_share == 0.15
    explicit = GenerationAllocation(0.35, 0.30, 0.25, 0.10, 0.2)
    assert explicit.to_dict()["follow_up_unexpected_results"] == 0.2
    assert GenerationAllocation.from_dict(explicit.to_dict()) == explicit
    # Writing the default out is the same configuration as leaving it out.
    assert GenerationAllocation(0.35, 0.30, 0.25, 0.10, 0.15).to_dict() == default.to_dict()
    with pytest.raises(SchemaValidationError):
        GenerationAllocation(0.25, 0.25, 0.25, 0.25, 0.75)
    with pytest.raises(SchemaValidationError):
        GenerationAllocation(0.25, 0.25, 0.25, 0.20)


def test_follow_up_reserve_is_opt_in_bounded_and_leaves_the_schedule_alone():
    allocation = GenerationAllocation()
    for total in range(0, 13):
        for generation in range(1, 6):
            plain = allocation.counts(total, generation_number=generation)
            reserved = allocation.counts(total, generation_number=generation, reserve_follow_up=True)
            assert plain[FOLLOW_UP] == 0 and sum(plain.values()) == total
            assert sum(reserved.values()) == total
            # The reserve only takes slots; it never moves one between scheduled categories.
            assert all(reserved[item] <= plain[item] for item in SCHEDULED)
            assert reserved[FOLLOW_UP] <= total // 2
    assert allocation.counts(1, reserve_follow_up=True)[FOLLOW_UP] == 0
    assert allocation.counts(2, reserve_follow_up=True)[FOLLOW_UP] == 1
    assert allocation.counts(8, reserve_follow_up=True)[FOLLOW_UP] == 1
    assert allocation.counts(20, reserve_follow_up=True)[FOLLOW_UP] == 3
    assert GenerationAllocation(0, 0, 1, 0, 0.0).counts(8, reserve_follow_up=True)[FOLLOW_UP] == 0
    # Listing the category as unavailable overrides a requested reserve.
    assert allocation.counts(8, unavailable=(FOLLOW_UP,), reserve_follow_up=True)[FOLLOW_UP] == 0


def test_every_wave_of_four_or_more_keeps_a_slot_for_exploration():
    allocation = GenerationAllocation()
    for total in range(4, 13):
        for generation in range(1, 6):
            assert allocation.counts(total, generation_number=generation)[NOVELTY] >= 1
            assert allocation.counts(
                total, generation_number=generation, reserve_follow_up=True)[NOVELTY] >= 1
    # Smaller waves and a zero share are left to the schedule.
    assert allocation.counts(3, generation_number=1)[NOVELTY] == 0
    assert GenerationAllocation(0.5, 0.25, 0.25, 0.0).counts(8, generation_number=1)[NOVELTY] == 0
    assert allocation.counts(8, generation_number=1, unavailable=(NOVELTY,))[NOVELTY] == 0


def test_moved_slots_come_from_the_most_over_served_category():
    allocation = GenerationAllocation()
    refine = GenerationCategory.REFINE_SUCCESSFUL_MECHANISMS
    for total in (4, 6, 8):
        plain = {item: 0 for item in SCHEDULED}
        reserved = dict(plain)
        for generation in range(1, 31):
            for totals, flag in ((plain, False), (reserved, True)):
                counts = allocation.counts(total, generation_number=generation, reserve_follow_up=flag)
                for item in SCHEDULED:
                    totals[item] += counts[item]
        # The category with the largest share is not the one that always pays: it keeps the
        # largest count with and without a reserve, and loses under a third of its share.
        assert plain[refine] == max(plain.values()) and reserved[refine] == max(reserved.values())
        assert plain[refine] >= 0.24 * 30 * total
        assert all(value > 0 for value in plain.values()) and reserved[refine] > 0


def test_lineage_scenarios_cover_unknown_surprises():
    allocation = GenerationAllocation()
    both = allocation.lineage_count_scenarios(8, generation_number=1)
    none = allocation.lineage_count_scenarios(8, generation_number=1, unexpected_results_available=False)
    some = allocation.lineage_count_scenarios(8, generation_number=1, unexpected_results_available=True)
    assert all(item[FOLLOW_UP] == 0 for item in none)
    assert all(item[FOLLOW_UP] > 0 for item in some)
    assert set(map(lambda item: tuple(item.items()), both)) == set(
        map(lambda item: tuple(item.items()), (*none, *some)))


# ------------------------------------------------------------ noise and margins


def test_student_t_quantiles_and_expected_maxima_match_reference_values():
    for degrees, expected in ((1, 31.821), (2, 6.965), (4, 3.747), (9, 2.821), (30, 2.457)):
        assert student_t_quantile(0.99, degrees) == pytest.approx(expected, abs=2e-3)
    assert student_t_quantile(0.975, 4) == pytest.approx(2.776, abs=2e-3)
    assert expected_maximum_of_standard_normals(1) == 0.0
    for count, expected in ((2, 0.5642), (4, 1.0294), (6, 1.2672), (20, 1.8675)):
        assert expected_maximum_of_standard_normals(count) == pytest.approx(expected, abs=0.03)


def curve(points, metric="accuracy"):
    return tuple(LearningCurvePoint(step, {metric: value}) for step, value in points)


def reference(values=(0.80, 0.81, 0.79, 0.80, 0.80), *, curves=None, declared=None, metric="accuracy",
              seeds=True):
    """Baseline runs with mean 0.80 and sample standard deviation 0.00707 by default, seeds 0..n-1."""
    runs = [
        ({metric: value}, curve(curves[index], metric) if curves else ())
        for index, value in enumerate(values)
    ]
    return baseline_reference(
        metric, MetricDirection.MAXIMIZE, runs, declared_noise_standard_deviation=declared,
        seeds=list(range(len(values))) if seeds else None)


MARGIN = 3.7469 * 0.0070711 * (1.2 ** 0.5)  # Student t (4 dof, 0.99) x sd x sqrt(1 + 1/5)


def test_baseline_reference_measures_declares_or_admits_ignorance():
    measured = reference()
    assert measured.runs == 5 and measured.noise_is_measured
    assert measured.value == pytest.approx(0.80)
    assert measured.noise_standard_deviation == pytest.approx(0.0070711, abs=1e-6)
    assert measured.margin() == pytest.approx(MARGIN, rel=1e-3)
    assert "5 baseline runs" in measured.basis()
    declared = reference((0.80,), declared=0.01)
    assert not declared.noise_is_measured
    assert declared.margin() == pytest.approx(2.3263 * 0.01 * 2 ** 0.5, rel=1e-3)
    assert "operator-declared" in declared.basis()
    unknown = reference((0.80,))
    assert unknown.margin() is None and "no measured or declared" in unknown.basis()
    # A measurement outranks a declaration; two runs are a measurement, and an honest one.
    assert reference((0.80, 0.82), declared=1.0).noise_is_measured
    assert reference((0.80, 0.82)).margin() > 0.5
    assert baseline_reference("accuracy", MetricDirection.MAXIMIZE, [({}, ())]).value is None
    with pytest.raises(ValueError):
        BaselineReference(value=0.8, noise_is_measured=True, runs=1, noise_standard_deviation=0.01)
    # The best of several runs is held to a margin at a rate divided by their number.
    assert measured.margin(0.01, 4) == pytest.approx(
        student_t_quantile(1 - 0.01 / 4, 4) * 0.0070711 * 1.2 ** 0.5, rel=1e-3)
    assert measured.margin(0.01, 4) > measured.margin(0.01, 1) > measured.margin(0.10, 4)
    assert measured.seed_values == {0: 0.80, 1: 0.81, 2: 0.79, 3: 0.80, 4: 0.80}


def test_identical_repeats_and_a_zero_declaration_measure_nothing():
    # A trainer that ignores its seed returns the same number every time.
    identical = reference((0.80, 0.80, 0.80, 0.80, 0.80))
    assert not identical.noise_is_measured and identical.margin() is None
    assert identical.runs == 5 and "identical" in identical.source and "identical" in identical.basis()
    # A declaration is then used, and it must be a positive number.
    assert reference((0.80, 0.80, 0.80), declared=0.004).margin() > 0
    with pytest.raises(ValueError):
        reference((0.80,), declared=0.0)
    proposals = {"r": proposal("p", intent=ResearchIntent.CHARACTERIZE_RESPONSE, prediction=prediction(-0.1, -0.02))}
    record = build_expectation_ledger(
        metric="accuracy", direction=MetricDirection.MAXIMIZE, reference=identical,
        proposals_by_recipe=proposals, representatives={"r": result("r", 0.95)})[0]
    assert not record.lead and not record.candidate


def test_oriented_change_follows_the_metric_direction():
    assert oriented_change(0.9, 0.8, MetricDirection.MAXIMIZE) == pytest.approx(0.1)
    assert oriented_change(0.9, 0.8, MetricDirection.MINIMIZE) == pytest.approx(-0.1)


def ledger(proposals, results, *, against=None, trials=None, direction=MetricDirection.MAXIMIZE,
           replications=None):
    return build_expectation_ledger(
        metric="accuracy", direction=direction,
        reference=reference() if against is None else against,
        proposals_by_recipe=proposals, representatives=results, trial_counts=trials,
        replications=replications,
    )


# ------------------------------------------------------------ expectation ledger


def test_ledger_separates_leads_from_results_that_are_merely_unexpected():
    proposals = {
        "expected": proposal("p1", intent=ResearchIntent.ADDRESS_OBSERVED_FAILURE, prediction=prediction(0.0, 0.05)),
        "harmful_probe": proposal("p2", intent=ResearchIntent.CHARACTERIZE_RESPONSE, prediction=prediction(-0.10, -0.02)),
        "less_bad": proposal("p3", intent=ResearchIntent.CHALLENGE_ASSUMPTION, prediction=prediction(-0.10, -0.05)),
        "disappointing": proposal("p4", intent=ResearchIntent.EXPLORE_UNTESTED_MECHANISM, prediction=prediction(0.05, 0.08)),
        "unmeasured": proposal("p5", intent=ResearchIntent.CHALLENGE_ASSUMPTION, prediction=prediction(-0.02, 0.02)),
        "legacy": proposal("p6"),
    }
    results = {
        "expected": result("expected", 0.83),
        # Predicted to hurt; it beat the baseline by eight standard deviations.
        "harmful_probe": result("harmful_probe", 0.86),
        # Predicted to hurt; it did nothing. Unexpected, but not an improvement.
        "less_bad": result("less_bad", 0.80),
        "disappointing": result("disappointing", 0.78),
        "legacy": result("legacy", 0.81),
    }
    records = {item.recipe_id: item for item in ledger(proposals, results)}
    assert records["expected"].outcome == ExpectationOutcome.AS_PREDICTED
    probe = records["harmful_probe"]
    assert probe.outcome == ExpectationOutcome.UNEXPECTED_IMPROVEMENT and probe.lead
    assert probe.observed_change == pytest.approx(0.06)
    assert probe.tolerance == pytest.approx(MARGIN, rel=1e-3)
    assert probe.noise_runs == 5 and probe.selected_from_trials == 1
    assert probe.record_id == "expectation:harmful_probe"
    assert probe.method and "5 baseline" in probe.baseline_source
    less_bad = records["less_bad"]
    assert less_bad.outcome == ExpectationOutcome.UNEXPECTED_IMPROVEMENT and not less_bad.lead
    assert "reserves no experiment" in less_bad.note
    assert records["disappointing"].outcome == ExpectationOutcome.UNEXPECTED_DEGRADATION
    assert not records["disappointing"].lead
    assert records["unmeasured"].outcome == ExpectationOutcome.NOT_COMPARABLE
    assert "no faithful completed result" in records["unmeasured"].note
    assert records["legacy"].outcome == ExpectationOutcome.NOT_COMPARABLE
    assert records["legacy"].research_intent == ResearchIntent.ADDRESS_OBSERVED_FAILURE
    everything = tuple(records.values())
    assert {item.recipe_id for item in unexpected_records(everything)} == {
        "harmful_probe", "less_bad", "disappointing"}
    assert [item.recipe_id for item in open_leads(everything, 0)] == ["harmful_probe"]
    assert open_leads(everything, 1) == ()


def test_the_best_of_several_tuned_runs_must_clear_a_higher_bar():
    proposals = {"r": proposal("p", intent=ResearchIntent.CHARACTERIZE_RESPONSE, prediction=prediction(-0.01, 0.0))}
    results = {"r": result("r", 0.835)}  # +0.035: beyond the margin of 0.029 for a single run
    single = ledger(proposals, results, trials={"r": 1})[0]
    assert single.lead and single.selection_allowance == 0.0
    best_of_six = ledger(proposals, results, trials={"r": 6})[0]
    assert best_of_six.selected_from_trials == 6
    assert best_of_six.selection_allowance == pytest.approx(
        reference().margin(0.01, 6) - reference().margin(0.01), rel=1e-6)
    assert best_of_six.outcome == ExpectationOutcome.AS_PREDICTED and not best_of_six.lead
    # It is still worth training again: the first screen is deliberately looser.
    assert best_of_six.candidate and best_of_six.replication_runs is None
    assert "not trained again" in best_of_six.note


def test_replication_decides_whether_a_screening_result_is_a_lead():
    proposals = {"r": proposal("p", intent=ResearchIntent.CHARACTERIZE_RESPONSE, prediction=prediction(-0.01, 0.0))}
    results = {"r": result("r", 0.835)}
    trials = {"r": 6}
    # Baseline by seed: 0.80, 0.81, 0.79, 0.80, 0.80. Fresh runs that beat their own seed's
    # baseline by about 0.03 every time: the paired improvement holds.
    held = ledger(proposals, results, trials=trials,
                  replications={"r": {1: 0.842, 2: 0.818, 3: 0.833, 4: 0.829}})[0]
    assert held.replication_runs == 4
    assert held.replicated_change == pytest.approx((0.032 + 0.028 + 0.033 + 0.029) / 4)
    assert held.replicated_change - held.replication_margin > 0
    assert held.lead and held.outcome == ExpectationOutcome.UNEXPECTED_IMPROVEMENT
    # Fresh runs that scatter around the baseline: the screening result was selection.
    faded = ledger(proposals, results, trials=trials,
                   replications={"r": {1: 0.812, 2: 0.786, 3: 0.803, 4: 0.799}})[0]
    assert faded.replication_runs == 4 and not faded.lead
    assert "not shown to exceed" in faded.note
    # A strict single-run pass is overruled by a replication that does not hold.
    strong = {"r": result("r", 0.90)}
    assert ledger(proposals, strong, trials=trials)[0].lead
    overruled = ledger(proposals, strong, trials=trials,
                       replications={"r": {1: 0.812, 2: 0.786, 3: 0.803, 4: 0.799}})[0]
    assert not overruled.lead
    # Identical paired differences are not trusted below the measured single-run noise.
    tiny = ledger(proposals, results, trials=trials,
                  replications={"r": {1: 0.813, 2: 0.793, 3: 0.803, 4: 0.803}})[0]
    assert tiny.replicated_change == pytest.approx(0.003) and not tiny.lead
    # Seeds without a baseline run of their own, and a single pair, are not a replication.
    assert ledger(proposals, results, trials=trials, replications={"r": {7: 0.9, 8: 0.9}})[0] \
        .replication_runs is None
    assert ledger(proposals, results, trials=trials, replications={"r": {1: 0.9}})[0].replication_runs is None
    # Two pairs cannot decide anything either: the single-run rule stands.
    two = ledger(proposals, {"r": result("r", 0.90)}, trials=trials, replications={"r": {1: 0.9, 2: 0.9}})[0]
    assert two.replication_runs is None and two.lead
    # The replicated result must still beat what its author predicted.
    confident = {"r": proposal("p", intent=ResearchIntent.ADDRESS_OBSERVED_FAILURE, prediction=prediction(0.02, 0.05))}
    expected = ledger(confident, results, trials=trials,
                      replications={"r": {1: 0.842, 2: 0.818, 3: 0.833, 4: 0.829}})[0]
    assert not expected.lead and expected.outcome == ExpectationOutcome.AS_PREDICTED


def test_a_refinement_must_beat_the_recipe_it_refines():
    parent = proposal("parent-proposal", intent=ResearchIntent.CHARACTERIZE_RESPONSE, prediction=prediction(-0.05, 0.0))
    child = replace(
        proposal("child-proposal", intent=ResearchIntent.FOLLOW_UP_UNEXPECTED_RESULT,
                 prediction=prediction(0.0, 0.01), references=("expectation:parent",)),
        parent_recipe_ids=("parent",), generation_number=1, content_hash="",
    )
    proposals = {"parent": parent, "child": child}
    records = {item.recipe_id: item for item in ledger(
        proposals, {"parent": result("parent", 0.86), "child": result("child", 0.865)})}
    assert records["parent"].lead and records["parent"].incumbent_change == 0.0
    # The child beats the baseline by 0.065 and its prediction by 0.055, but its parent by 0.005.
    assert records["child"].incumbent_change == pytest.approx(0.06)
    assert not records["child"].lead and not records["child"].candidate
    better = {item.recipe_id: item for item in ledger(
        proposals, {"parent": result("parent", 0.86), "child": result("child", 0.92)})}
    assert better["child"].lead


def test_only_the_most_promising_candidates_of_a_generation_are_trained_again():
    proposals = {
        name: proposal(f"p-{name}", intent=ResearchIntent.CHARACTERIZE_RESPONSE, prediction=prediction(-0.01, 0.0))
        for name in ("a", "b", "c", "d")
    }
    results = {"a": result("a", 0.84), "b": result("b", 0.90), "c": result("c", 0.86), "d": result("d", 0.80)}
    records = ledger(proposals, results, trials={name: 4 for name in proposals})
    assert [item.recipe_id for item in replication_candidates(records, 0, 2)] == ["b", "c"]
    assert [item.recipe_id for item in replication_candidates(records, 0, 9)] == ["b", "c", "a"]
    assert replication_candidates(records, 1, 2) == () and replication_candidates(records, 0, 0) == ()
    # A result that was already trained again is not offered a second time.
    again = ledger(proposals, results, trials={name: 4 for name in proposals},
                   replications={"b": {1: 0.91, 2: 0.89, 3: 0.90, 4: 0.90}})
    assert [item.recipe_id for item in replication_candidates(again, 0, 2)] == ["c", "a"]


def test_without_a_noise_scale_nothing_is_a_lead():
    proposals = {"r": proposal("p", intent=ResearchIntent.CHARACTERIZE_RESPONSE, prediction=prediction(-0.1, -0.02))}
    record = ledger(proposals, {"r": result("r", 0.95)}, against=reference((0.80,)))[0]
    assert record.outcome == ExpectationOutcome.UNEXPECTED_IMPROVEMENT
    assert not record.lead and record.tolerance == 0.0 and record.noise_standard_deviation is None
    assert "no measured or declared" in record.tolerance_basis
    declared = ledger(proposals, {"r": result("r", 0.95)}, against=reference((0.80,), declared=0.01))[0]
    assert declared.lead and "operator-declared" in declared.tolerance_basis


def test_ledger_handles_minimized_metrics_and_a_missing_baseline():
    proposals = {"r": proposal("p", intent=ResearchIntent.ADDRESS_OBSERVED_FAILURE, prediction=prediction(0.0, 0.02))}
    minimized = ledger(proposals, {"r": result("r", 0.70)}, direction=MetricDirection.MINIMIZE)[0]
    assert minimized.observed_change == pytest.approx(0.10)
    assert minimized.outcome == ExpectationOutcome.UNEXPECTED_IMPROVEMENT and minimized.lead
    worse = ledger(proposals, {"r": result("r", 0.90)}, direction=MetricDirection.MINIMIZE)[0]
    assert worse.outcome == ExpectationOutcome.UNEXPECTED_DEGRADATION and not worse.lead
    no_baseline = ledger(
        proposals, {"r": result("r", 0.9)},
        against=baseline_reference("accuracy", MetricDirection.MAXIMIZE, [({}, ())]),
    )[0]
    assert no_baseline.outcome == ExpectationOutcome.NOT_COMPARABLE


def test_ledger_reports_a_temporary_loss_only_when_it_persists_beyond_measured_noise():
    offsets = (0.0, 0.01, -0.01, 0.0, 0.0)
    base = ((1, 0.60), (2, 0.70), (3, 0.78), (4, 0.80))
    against = reference(curves=[tuple((step, value + offset) for step, value in base) for offset in offsets])
    assert against.curve[2] == pytest.approx(0.70) and against.step_noise[2] == pytest.approx(0.0070711, abs=1e-6)
    dipped = ((1, 0.60), (2, 0.55), (3, 0.70), (4, 0.84))
    one_point = ((1, 0.60), (2, 0.55), (3, 0.78), (4, 0.84))
    steady = ((1, 0.61), (2, 0.71), (3, 0.79), (4, 0.84))
    unpredicted = {"r": proposal("p", intent=ResearchIntent.EXPLORE_UNTESTED_MECHANISM, prediction=prediction(0.02, 0.06))}
    record = ledger(unpredicted, {"r": result("r", 0.84, dipped)}, against=against)[0]
    assert record.outcome == ExpectationOutcome.AS_PREDICTED
    assert record.transient_degradation_observed is True
    assert record.largest_interim_shortfall == pytest.approx(0.15)
    assert record.largest_interim_shortfall_step == 2
    assert "recovered" in record.note
    # A single interim point below the baseline is not a temporary loss.
    assert ledger(unpredicted, {"r": result("r", 0.84, one_point)}, against=against)[0] \
        .transient_degradation_observed is False
    predicted = {"r": proposal("p", intent=ResearchIntent.CHARACTERIZE_RESPONSE,
                               prediction=prediction(0.02, 0.06, transient=True))}
    assert ledger(predicted, {"r": result("r", 0.84, dipped)}, against=against)[0] \
        .transient_degradation_observed is True
    record = ledger(predicted, {"r": result("r", 0.84, steady)}, against=against)[0]
    assert record.transient_degradation_observed is False and "was not observed" in record.note
    # One shared interim point cannot show that a loss persisted.
    short = reference(curves=[tuple((step, value + offset) for step, value in ((1, 0.60), (2, 0.80)))
                              for offset in offsets])
    unjudged_short = ledger(unpredicted, {"r": result("r", 0.84, ((1, 0.40), (2, 0.84)))}, against=short)[0]
    assert unjudged_short.transient_degradation_observed is None
    # A baseline repeat without a curve does not erase the trajectory of the others.
    partial = reference(curves=[tuple((step, value + offset) for step, value in base) if index else ()
                                for index, offset in enumerate(offsets)])
    assert partial.curve[2] == pytest.approx(0.70) and 2 in partial.step_noise
    # A run that trails and never recovers is a loss, not a temporary one.
    lost = ledger(unpredicted, {"r": result("r", 0.70, dipped[:3] + ((4, 0.70),))}, against=against)[0]
    assert lost.transient_degradation_observed is False
    assert lost.outcome == ExpectationOutcome.UNEXPECTED_DEGRADATION
    without_curve = ledger(unpredicted, {"r": result("r", 0.84)}, against=against)[0]
    assert without_curve.transient_degradation_observed is None
    # One baseline run has a curve but no point-by-point noise: reported, not judged.
    unjudged = ledger(unpredicted, {"r": result("r", 0.84, dipped)}, against=reference((0.80,), curves=[base]))[0]
    assert unjudged.transient_degradation_observed is None
    assert unjudged.largest_interim_shortfall == pytest.approx(0.15)
    assert "without a verdict" in unjudged.note


PACKET = dict(
    proposal_ids=("p",), proposal_statuses={"p": ProposalStatus.SCREENED},
    implementation_statuses={"p": "screened"}, experiment_results=(), exact_failures={},
    overall_metrics={}, secondary_metrics={}, slice_metrics={}, learning_curves={},
    recipe_hpo_sensitivity={}, seed_fold_variance={}, cost_evidence={},
    compatibility_findings=(), remaining_failure_modes=("none",),
    pareto_frontier_recipe_ids=(), confidence=None, uncertainty="screening only",
)


def surprising_ledger():
    proposals = {"r": proposal("p", intent=ResearchIntent.CHARACTERIZE_RESPONSE, prediction=prediction(-0.1, -0.02))}
    return proposals, ledger(proposals, {"r": result("r", 0.9)})


def test_packet_carries_the_ledger_and_validates_its_identities():
    _, records = surprising_ledger()
    assert records[0].lead
    packet = ResearchEvidencePacket(generation_number=0, expectation_ledger=records, **PACKET)
    assert ResearchEvidencePacket.from_dict(packet.to_dict()).expectation_ledger == records
    assert "expectation_ledger" not in ResearchEvidencePacket(generation_number=0, **PACKET).to_dict()
    with pytest.raises(SchemaValidationError):
        ResearchEvidencePacket(generation_number=0, expectation_ledger=(*records, *records), **PACKET)
    with pytest.raises(SchemaValidationError):
        ResearchEvidencePacket(
            generation_number=0,
            expectation_ledger=(replace(records[0], proposal_id="someone-else"),), **PACKET)
    # A record cannot be marked as a lead without the evidence that makes it one.
    with pytest.raises(SchemaValidationError):
        replace(records[0], noise_standard_deviation=None)
    with pytest.raises(SchemaValidationError):
        replace(records[0], outcome=ExpectationOutcome.AS_PREDICTED)
    # Replication is recorded whole or not at all.
    with pytest.raises(SchemaValidationError):
        replace(records[0], replication_runs=4)


def test_follow_up_must_cite_and_may_refine_only_the_lead_it_pursues():
    _, records = surprising_ledger()
    leads = open_leads(records, 0)
    good = proposal("f", intent=ResearchIntent.FOLLOW_UP_UNEXPECTED_RESULT,
                    prediction=prediction(0.0, 0.1), references=("expectation:r",))
    _validate_follow_up_proposal(good, leads)
    _validate_follow_up_proposal(replace(good, parent_recipe_ids=("r",), content_hash=""), leads)
    with pytest.raises(ResearchProposalContractError):
        _validate_follow_up_proposal(replace(good, parent_recipe_ids=("other",), content_hash=""), leads)
    with pytest.raises(ResearchProposalContractError):
        _validate_follow_up_proposal(replace(good, research_intent=ResearchIntent.EXPLORE_UNTESTED_MECHANISM,
                                             content_hash=""), leads)
    with pytest.raises(ResearchProposalContractError):
        _validate_follow_up_proposal(replace(good, evidence_references=("e1",), content_hash=""), leads)


# ------------------------------------------------------- full-horizon screening


def _controller_stub(intent, predicted, *, fraction=None):
    """Just the collaborators the optimizer-selection methods read."""
    from types import SimpleNamespace

    from tao_automl.discovery.controller import DiscoveryController
    from tao_automl.discovery.hpo_bridge import InnerOptimizerSelector

    stored = proposal("p", intent=intent, prediction=predicted)
    stub = SimpleNamespace(
        problem=SimpleNamespace(problem_id="problem"),
        store=SimpleNamespace(get_recipe_proposal=lambda _problem, _recipe: stored),
        bridge=SimpleNamespace(selector=InnerOptimizerSelector),
        config=SimpleNamespace(full_horizon_trial_fraction=fraction),
    )
    stub._requires_full_horizon = lambda bundle: DiscoveryController._requires_full_horizon(stub, bundle)
    return stub, SimpleNamespace(recipe_id="recipe", recipe_search_space=stored.proposed_search_space)


def test_exploratory_and_dipping_recipes_are_never_ranked_at_a_shortened_horizon():
    from tao_automl.discovery.controller import DiscoveryController
    from tao_automl.discovery.hpo_bridge import InnerOptimizerContext, InnerOptimizerSelector

    promotion = InnerOptimizerSelector.PROMOTION_ALGORITHMS
    # Everything an early-pruning optimizer needs is available.
    context = InnerOptimizerContext(
        meaningful_fidelity=True, checkpoint_shape_compatible=True,
        available_parallelism=4, maximum_trials=27,
    )
    steady, bundle = _controller_stub(ResearchIntent.ADDRESS_OBSERVED_FAILURE, prediction(0.0, 0.05))
    assert not DiscoveryController._requires_full_horizon(steady, bundle)
    assert DiscoveryController._selected_inner_optimizer(steady, bundle, context, "auto") in promotion
    assert DiscoveryController._selected_inner_optimizer(steady, bundle, context, "asha") == "asha"
    assert DiscoveryController._full_horizon_algorithms(steady, bundle, context, ("asha", "bayesian")) == (
        "asha", "bayesian")
    assert DiscoveryController._full_horizon_trial_limit(steady, bundle, context, "auto", 27) == 27

    for intent, predicted in (
        (ResearchIntent.ADDRESS_OBSERVED_FAILURE, prediction(0.0, 0.05, transient=True)),
        (ResearchIntent.CHARACTERIZE_RESPONSE, prediction(-0.05, 0.0)),
        (ResearchIntent.CHALLENGE_ASSUMPTION, prediction(-0.02, 0.02)),
        (ResearchIntent.EXPLORE_UNTESTED_MECHANISM, prediction(0.0, 0.03)),
        (ResearchIntent.FOLLOW_UP_UNEXPECTED_RESULT, prediction(0.0, 0.03)),
    ):
        stub, bundle = _controller_stub(intent, predicted)
        assert DiscoveryController._requires_full_horizon(stub, bundle)
        # Automatic selection, an explicit operator choice and a race all fall back to full length.
        assert DiscoveryController._selected_inner_optimizer(stub, bundle, context, "auto") not in promotion
        assert DiscoveryController._selected_inner_optimizer(stub, bundle, context, "asha") not in promotion
        assert DiscoveryController._selected_inner_optimizer(stub, bundle, context, "bayesian") == "bayesian"
        assert DiscoveryController._full_horizon_algorithms(stub, bundle, context, ("asha", "bayesian")) == (
            "bayesian",)
        only_promotion = DiscoveryController._full_horizon_algorithms(stub, bundle, context, ("asha", "hyperband"))
        assert len(only_promotion) == 1 and only_promotion[0] not in promotion


def test_full_length_screening_is_paid_for_with_fewer_trials():
    from tao_automl.discovery.controller import DiscoveryController
    from tao_automl.discovery.hpo_bridge import InnerOptimizerContext

    rich = InnerOptimizerContext(
        meaningful_fidelity=True, checkpoint_shape_compatible=True, available_parallelism=4, maximum_trials=20)
    plain = InnerOptimizerContext(maximum_trials=20)
    stub, bundle = _controller_stub(ResearchIntent.CHARACTERIZE_RESPONSE, prediction(-0.05, 0.0))
    limit = DiscoveryController._full_horizon_trial_limit
    # The phase would have pruned early: a quarter of the cap, never fewer than three.
    assert limit(stub, bundle, rich, "auto", 20) == 5
    assert limit(stub, bundle, rich, "asha", 20) == 5
    assert limit(stub, bundle, rich, ("asha", "hyperband"), 20) == 5
    # A race that already holds a full-length optimizer keeps that optimizer's trials.
    assert limit(stub, bundle, rich, ("asha", "bayesian"), 20) == 20
    assert limit(stub, bundle, rich, "asha", 9) == 3
    assert limit(stub, bundle, rich, "asha", 2) == 2
    # The phase already uses full-length trials: nothing changes.
    assert limit(stub, bundle, plain, "auto", 20) == 20
    assert limit(stub, bundle, rich, "bayesian", 20) == 20
    half, bundle = _controller_stub(ResearchIntent.CHARACTERIZE_RESPONSE, prediction(-0.05, 0.0), fraction=0.5)
    assert limit(half, bundle, rich, "asha", 20) == 10


def test_plateau_waits_one_generation_for_a_lead_and_no_longer():
    from tao_automl.discovery.controller import DiscoveryController

    proposals, records = surprising_ledger()
    pending = DiscoveryController._has_unpursued_unexpected_result
    fresh = ResearchEvidencePacket(generation_number=0, expectation_ledger=records, **PACKET)
    quiet = ResearchEvidencePacket(generation_number=0, **PACKET)
    assert pending(fresh, [proposals["r"]]) is True
    assert pending(quiet, [proposals["r"]]) is False
    # One generation later the same record no longer holds the verdict, pursued or not.
    later = ResearchEvidencePacket(generation_number=1, expectation_ledger=records, **PACKET)
    assert pending(later, [proposals["r"]]) is False
    # A result that is unexpected without being a lead never holds it.
    merely = {"r": proposal("p", intent=ResearchIntent.CHALLENGE_ASSUMPTION, prediction=prediction(-0.10, -0.05))}
    not_a_lead = ledger(merely, {"r": result("r", 0.80)})
    assert not_a_lead[0].outcome.is_unexpected
    assert pending(ResearchEvidencePacket(generation_number=0, expectation_ledger=not_a_lead, **PACKET), []) is False


# ------------------------------------------------------------ exploration coverage


def declared(identity, choice, scope, **keywords):
    return replace(
        proposal(identity, **keywords), changed_choice=choice, variation_scope=scope, content_hash="",
    )


def test_the_coverage_declaration_is_optional_in_stored_records_and_required_in_new_answers():
    legacy = proposal("legacy")
    payload = legacy.to_dict()
    assert "changed_choice" not in payload and "variation_scope" not in payload
    sorted_one = declared("legacy", SettledChoice.DATA, VariationScope.OVER_TRAINING)
    assert sorted_one.content_hash != legacy.content_hash
    # Sorting an idea does not make it another idea.
    assert sorted_one.semantic_hash == legacy.semantic_hash
    again = ResearchProposal.from_dict(sorted_one.to_dict())
    assert (again.changed_choice, again.variation_scope) == (
        SettledChoice.DATA, VariationScope.OVER_TRAINING)
    with pytest.raises(SchemaValidationError):
        replace(legacy, changed_choice="schedule", content_hash="")
    schema = json_schema_for(InvestigationOutput)["properties"]["proposals"]["items"]
    assert {"changed_choice", "variation_scope"} <= set(schema["required"])
    assert set(schema["properties"]["variation_scope"]["enum"]) == {item.value for item in VariationScope}
    # A missing declaration is counted, not punished: the proposal stays usable.
    assert undeclared_intent_reason(replace(
        legacy, research_intent=ResearchIntent.CHARACTERIZE_RESPONSE,
        predicted_effect=prediction(-0.02, 0.0), content_hash="",
    )) is None


def test_coverage_counts_only_measured_or_pending_experiments_as_tried():
    def at(item, status):
        failed = status in {ProposalStatus.REJECTED, ProposalStatus.GATE_FAILED}
        return replace(item, status=status, rejection_reason="cut" if failed else None,
                       content_hash="")

    prior = [
        at(declared("a", SettledChoice.DATA, VariationScope.UNIFORM), ProposalStatus.SCREENED),
        at(declared("b", SettledChoice.DATA, VariationScope.UNIFORM), ProposalStatus.REJECTED),
        at(declared("c", SettledChoice.OPTIMIZATION, VariationScope.ACROSS_PARTS), ProposalStatus.PROMOTED),
        # Proposed and never run: it must not close the kind it names.
        at(declared("d", SettledChoice.OBJECTIVE, VariationScope.OVER_TRAINING), ProposalStatus.REJECTED),
        at(declared("e", SettledChoice.STARTING_POINT, VariationScope.ACROSS_EXAMPLES), ProposalStatus.GATE_FAILED),
        at(declared("f", SettledChoice.OTHER, VariationScope.UNIFORM), ProposalStatus.SCREENED),
        proposal("undeclared"),
    ]
    coverage = ResearchEngine._exploration_coverage(prior)
    assert coverage["counted"]["data"]["uniform"] == {"measured": 1, "pending": 0, "not_run": 1}
    assert coverage["counted"]["objective"]["over_training"] == {"measured": 0, "pending": 0, "not_run": 1}
    assert coverage["scopes_without_measured_or_pending_experiment"] == ["over_training", "across_examples"]
    open_choices = coverage["choices_without_measured_or_pending_experiment"]
    assert open_choices == ["objective", "trained_parts", "starting_point", "duration_and_stages"]
    # "other" is a place to put things, never a kind that is listed as open.
    assert "other" not in open_choices and "other" in coverage["counted"]
    assert coverage["experiments_without_declaration"] == 1
    # A proposal of the current wave is pending: it closes its kind until it is decided.
    pending = [declared("g", SettledChoice.DURATION_AND_STAGES, VariationScope.OVER_TRAINING)]
    with_pending = ResearchEngine._exploration_coverage(prior, pending)
    assert with_pending["counted"]["duration_and_stages"]["over_training"]["pending"] == 1
    assert with_pending["scopes_without_measured_or_pending_experiment"] == ["across_examples"]
    assert "duration_and_stages" not in with_pending["choices_without_measured_or_pending_experiment"]
    # One proposal is counted once, however many lists carry it; the same inputs give the same table.
    assert ResearchEngine._exploration_coverage(prior + prior, pending + pending) == with_pending
    # Nothing proposed: every scope and every named choice is open, and nothing is invented.
    empty = ResearchEngine._exploration_coverage([])
    assert empty["counted"] == {} and len(empty["scopes_without_measured_or_pending_experiment"]) == 4
    assert len(empty["choices_without_measured_or_pending_experiment"]) == 6
    # The table states what was tried; it does not say what to do.
    assert "not what is worth trying" in coverage["explanation"]
    assert "not checked" in coverage["explanation"]


def test_the_exploring_roles_are_told_how_to_read_the_coverage_and_nothing_else():
    assert "exploration_coverage" in EXPLORATION_METHOD
    # The table informs the choice; the rule for choosing stays the method's own.
    assert "does not\nsay it is worth measuring" in EXPLORATION_METHOD
    assert "propose it unless" not in EXPLORATION_METHOD
    explorer = build_system_prompt("exploratory_researcher", 0, "contract")
    assert "exploration_coverage" in explorer
    # No technique, model, schedule or timing is named by the method, the field descriptions
    # or the table.
    schema = json_schema_for(InvestigationOutput)["properties"]["proposals"]["items"]["properties"]
    texts = [
        EXPLORATION_METHOD, schema["changed_choice"]["description"],
        schema["variation_scope"]["description"],
        ResearchEngine._exploration_coverage([])["explanation"],
    ]
    for content in texts:
        lowered = " ".join(content.lower().split())
        for word in ("learning rate", "pulse", "restart", "weight decay", "dropout", "augment",
                     "chosen time", "shrink", "re-initial", "reinitial"):
            assert word not in lowered, word


def test_the_reserve_belongs_to_the_exploratory_investigator_when_every_role_explores():
    # A healthy baseline: every role declares an exploratory intent. Ten candidates, six slots.
    candidates = [
        proposal(f"role{index}", intent=ResearchIntent.EXPLORE_UNTESTED_MECHANISM,
                 prediction=prediction(-0.01, 0.02))
        for index in range(8)
    ] + [
        proposal("probe-a", intent=ResearchIntent.CHARACTERIZE_RESPONSE, prediction=prediction(-0.12, 0.0)),
        proposal("probe-b", intent=ResearchIntent.CHALLENGE_ASSUMPTION, prediction=prediction(-0.12, 0.02)),
    ]
    floor, cap = exploration_slot_bounds(6, 0.25, 0.5)
    # Without knowing whose proposals they are, the last role in the order loses both probes.
    kept, cut = _diverse_initial_proposal_limit(candidates, 6, exploration_floor=floor, exploration_cap=cap)
    assert {"probe-a", "probe-b"} <= {item.proposal_id for item in cut}
    # The reserve is the exploratory investigator's: its probes are admitted first, in its order.
    kept, cut = _diverse_initial_proposal_limit(
        candidates, 6, exploration_floor=floor, exploration_cap=cap,
        reserved_first=frozenset({"probe-a", "probe-b"}),
    )
    assert [item.proposal_id for item in kept[:2]] == ["probe-a", "probe-b"]
    assert len(kept) == 6 and len(cut) == 4
    assert [item.proposal_id for item in kept[2:]] == ["role0", "role1", "role2", "role3"]
    # It reserves no more than the floor, and nothing changes when the wave is not oversubscribed.
    kept, _cut = _diverse_initial_proposal_limit(
        candidates, 6, exploration_floor=1, exploration_cap=cap,
        reserved_first=frozenset({"probe-a", "probe-b"}),
    )
    assert [item.proposal_id for item in kept[:2]] == ["probe-a", "role0"]
    assert _diverse_initial_proposal_limit(
        candidates[:5], 6, exploration_floor=floor, exploration_cap=cap,
        reserved_first=frozenset({"probe-a"}),
    ) == (candidates[:5], [])


def test_scarce_slots_go_to_kinds_of_experiment_when_the_surfaces_say_nothing():
    # A trainer that binds the recipe namespace to several surfaces: every recipe with a
    # parameter of its own declares all of them. Nine candidates in role order, six slots.
    bound = ("optimizer", "scheduler", "loss", "data", "checkpointing")

    def candidate(identity, choice, scope, intent=ResearchIntent.EXPLORE_UNTESTED_MECHANISM):
        return declared(identity, choice, scope, intent=intent,
                        prediction=prediction(-0.01, 0.02), surfaces=bound)

    wave = [
        candidate("a", SettledChoice.OBJECTIVE, VariationScope.ACROSS_EXAMPLES,
                  ResearchIntent.ADDRESS_OBSERVED_FAILURE),
        candidate("b", SettledChoice.OBJECTIVE, VariationScope.ACROSS_EXAMPLES),
        candidate("c", SettledChoice.OBJECTIVE, VariationScope.UNIFORM),
        candidate("d", SettledChoice.OPTIMIZATION, VariationScope.ACROSS_PARTS),
        candidate("e", SettledChoice.OPTIMIZATION, VariationScope.OVER_TRAINING),
        candidate("f", SettledChoice.OBJECTIVE, VariationScope.UNIFORM),
        candidate("g", SettledChoice.OBJECTIVE, VariationScope.UNIFORM),
        candidate("probe-a", SettledChoice.DATA, VariationScope.UNIFORM, ResearchIntent.CHARACTERIZE_RESPONSE),
        candidate("probe-b", SettledChoice.TRAINED_PARTS, VariationScope.ACROSS_PARTS,
                  ResearchIntent.CHARACTERIZE_RESPONSE),
    ]
    floor, cap = exploration_slot_bounds(6, 0.25, 0.5)
    arguments = dict(exploration_floor=floor, exploration_cap=cap,
                     reserved_first=frozenset({"probe-a", "probe-b"}))
    kept, cut = _diverse_initial_proposal_limit(wave, 6, **arguments)
    # Six slots, six kinds. Role order alone would admit a, b, c, d: three experiments on
    # one choice, and cut the only one of kind e.
    assert [item.proposal_id for item in kept] == ["probe-a", "probe-b", "a", "c", "d", "e"]
    assert [item.proposal_id for item in cut] == ["b", "f", "g"]
    assert len({(item.changed_choice, item.variation_scope) for item in kept}) == 6
    # The same wave without declarations is placed as before: by surfaces, then by order.
    undeclared = [replace(item, changed_choice=None, variation_scope=None, content_hash="") for item in wave]
    kept, _cut = _diverse_initial_proposal_limit(undeclared, 6, **arguments)
    assert [item.proposal_id for item in kept] == ["probe-a", "probe-b", "a", "b", "c", "d"]
    # The reserve and the cap are untouched: a failure-driven candidate keeps its slot.
    kept, _cut = _diverse_initial_proposal_limit(wave, 3, exploration_floor=1, exploration_cap=1,
                                                 reserved_first=frozenset({"probe-a", "probe-b"}))
    assert [item.proposal_id for item in kept] == ["probe-a", "a", "c"]


def test_a_new_kind_is_preferred_before_a_new_surface_and_order_breaks_ties():
    def candidate(identity, choice, scope, surfaces):
        return declared(identity, choice, scope, intent=ResearchIntent.ADDRESS_OBSERVED_FAILURE,
                        prediction=prediction(0.0, 0.02), surfaces=surfaces)

    first = candidate("first", SettledChoice.DATA, VariationScope.UNIFORM, ("data",))
    same_kind_new_surface = candidate("surface", SettledChoice.DATA, VariationScope.UNIFORM, ("loss",))
    new_kind_same_surface = candidate("kind", SettledChoice.DATA, VariationScope.OVER_TRAINING, ("data",))
    repeat = candidate("repeat", SettledChoice.DATA, VariationScope.UNIFORM, ("data",))
    kept, _cut = _diverse_initial_proposal_limit(
        [first, repeat, same_kind_new_surface, new_kind_same_surface], 2)
    assert [item.proposal_id for item in kept] == ["first", "kind"]
    # No new kind left: an unrepresented surface, then the order.
    kept, cut = _diverse_initial_proposal_limit([first, repeat, same_kind_new_surface], 2)
    assert [item.proposal_id for item in kept] == ["first", "surface"]
    assert [item.proposal_id for item in cut] == ["repeat"]
    kept, _cut = _diverse_initial_proposal_limit(
        [first, repeat, replace(repeat, proposal_id="again", content_hash="")], 2)
    assert [item.proposal_id for item in kept] == ["first", "repeat"]
    # A candidate that declares no kind does not count as a new one.
    silent = replace(repeat, proposal_id="silent", changed_choice=None, variation_scope=None, content_hash="")
    kept, _cut = _diverse_initial_proposal_limit([first, silent, new_kind_same_surface], 2)
    assert [item.proposal_id for item in kept] == ["first", "kind"]
    # Nor does one that declares half of it.
    half = replace(repeat, proposal_id="half", variation_scope=None, content_hash="")
    kept, _cut = _diverse_initial_proposal_limit([first, half, new_kind_same_surface], 2)
    assert [item.proposal_id for item in kept] == ["first", "kind"]
    # The first slot is the first candidate in the order, whatever it declares.
    kept, _cut = _diverse_initial_proposal_limit([silent, new_kind_same_surface], 1)
    assert [item.proposal_id for item in kept] == ["silent"]


def test_the_kind_preference_works_inside_the_reserve_and_the_cap_never_past_them():
    def candidate(identity, choice, scope, intent):
        return declared(identity, choice, scope, intent=intent, prediction=prediction(-0.01, 0.02))

    failure, explore = ResearchIntent.ADDRESS_OBSERVED_FAILURE, ResearchIntent.CHARACTERIZE_RESPONSE
    one_kind = (SettledChoice.OBJECTIVE, VariationScope.UNIFORM)
    other_kind = (SettledChoice.OPTIMIZATION, VariationScope.UNIFORM)
    # A cap of zero: an exploratory candidate of a new kind takes no slot from a
    # failure-driven one, declared or not.
    silent = [proposal(f"f{index}", intent=failure, prediction=prediction(0.0, 0.02)) for index in range(2)]
    probe = candidate("x", *one_kind, explore)
    kept, _cut = _diverse_initial_proposal_limit([*silent, probe], 2, exploration_floor=0, exploration_cap=0)
    assert [item.proposal_id for item in kept] == ["f0", "f1"]
    # Between the reserve and the cap the preference serves both classes alike: an
    # exploratory candidate of a new kind is taken before a failure-driven repeat of an
    # admitted kind, and the cap still bounds how many such slots there are.
    wave = [
        *(candidate(f"f{index}", *one_kind, failure) for index in range(3)),
        candidate("x0", *one_kind, explore), candidate("x1", *other_kind, explore),
        candidate("x2", SettledChoice.DATA, VariationScope.UNIFORM, explore),
    ]
    kept, cut = _diverse_initial_proposal_limit(wave, 4, exploration_floor=1, exploration_cap=2)
    assert [item.proposal_id for item in kept] == ["x0", "x1", "f0", "f1"]
    assert [item.proposal_id for item in cut] == ["f2", "x2"]
    # What the reserve admits counts as admitted: a later candidate of that kind is a repeat.
    reserved_kind = [
        candidate("f-same", *one_kind, failure), candidate("x-reserved", *one_kind, explore),
        candidate("f-other", *other_kind, failure),
    ]
    kept, _cut = _diverse_initial_proposal_limit(
        reserved_kind, 2, exploration_floor=1, exploration_cap=1, reserved_first=frozenset({"x-reserved"}))
    assert [item.proposal_id for item in kept] == ["x-reserved", "f-other"]


def test_two_experiments_that_share_a_label_are_both_counted():
    # Roles of one wave may use the same local label; their ids are made unique only later.
    first = replace(declared("p1", SettledChoice.OPTIMIZATION, VariationScope.UNIFORM),
                    title="Another step size", content_hash="")
    second = replace(declared("p1", SettledChoice.DATA, VariationScope.ACROSS_EXAMPLES),
                     title="Another record weighting", content_hash="")
    third = replace(declared("p1", SettledChoice.DURATION_AND_STAGES, VariationScope.OVER_TRAINING),
                    title="Another staging", content_hash="")
    coverage = ResearchEngine._exploration_coverage([], [first, second, third])
    assert set(coverage["counted"]) == {"optimization", "data", "duration_and_stages"}
    assert coverage["scopes_without_measured_or_pending_experiment"] == ["across_parts"]
    # A new proposal that reuses the label of a measured one does not hide the measurement.
    measured = replace(first, status=ProposalStatus.SCREENED, content_hash="")
    both = ResearchEngine._exploration_coverage([measured], [second])
    assert both["counted"]["optimization"]["uniform"] == {"measured": 1, "pending": 0, "not_run": 0}
    assert both["counted"]["data"]["across_examples"]["pending"] == 1


def test_every_piece_of_parent_advice_is_tied_to_a_message_the_engine_can_raise():
    source = "\n".join(
        Path(module.__file__).read_text() for module in (research_module, schema_module))
    for phrase, advice in research_module._PARENT_PRESERVATION_ADVICE:
        # The phrase is matched in an engine message; a rewording there must fail here.
        words = phrase.split()
        assert any(word in source for word in (phrase, " ".join(words[-2:]))), phrase
        assert advice and advice[0].islower() or advice.split("_")[0].islower()
        assert research_module.parent_preservation_advice(f"proposal x {phrase} y") == advice
    fallback = research_module.parent_preservation_advice("an error nobody listed")
    assert fallback == research_module._PARENT_PRESERVATION_FALLBACK
    # The fallback claims nothing about which field is wrong.
    assert "compare every field" in fallback
    assert research_module.parent_preservation_advice(
        "search_overrides: cannot override non-inherited parameters: ['x']"
    ).startswith("search_parameter_overrides may name only parameters inherited")

