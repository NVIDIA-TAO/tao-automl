# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An exploratory probe, its unexpected result and its follow-up, on real training.

Research responses are scripted; everything else is the stock pipeline. The
first wave contains one failure-driven tuning proposal and one probe whose
registered prediction is that it will do harm. The probe measures a large
gain instead. The test checks that the controller records the contradiction,
that the next wave reserves a slot to pursue it, that the follow-up is bound
to the measured record, and that the finding survives seeded confirmation
against a matched baseline.
"""

import difflib
import hashlib
import importlib.util
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from tao_automl.discovery.research import (
    INVESTIGATION_ROLES,
    CritiqueDecision,
    GenerationAllocation,
    GenerationCategory,
    ResearchGeneration,
    ResearchProviderResponse,
    ResearchRole,
)
from tao_automl.discovery.schema import (
    CheckpointShapeEffect,
    ConfigMutation,
    ConfigMutationKind,
    ExpectationOutcome,
    ExperimentPlan,
    ImplementationKind,
    MaturityLevel,
    ParameterKind,
    PredictedEffect,
    RecipeParameterExtension,
    ResearchIntent,
    ResearchProposal,
    ResourceProfile,
    RiskLevel,
    SearchParameter,
    SettledChoice,
    SourcePatchOperation,
    VariationScope,
)


HARNESS = Path(__file__).resolve().parents[2] / "examples/open_exploration_validation/harness/run_scenario.py"
SPEC = importlib.util.spec_from_file_location("open_exploration_harness", HARNESS)
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


@pytest.fixture(autouse=True)
def single_cpu():
    """Child trainers inherit the declared one-CPU, zero-GPU allocation."""
    previous = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {min(previous)})
    try:
        yield
    finally:
        os.sched_setaffinity(0, previous)


def _patch(source_root, relative_path, before, after):
    path = source_root / relative_path
    raw = path.read_text(encoding="utf-8")
    assert raw.count(before) == 1, "scripted patch preimage differs"
    changed = raw.replace(before, after)
    return SourcePatchOperation(
        relative_path,
        "".join(difflib.unified_diff(
            raw.splitlines(keepends=True), changed.splitlines(keepends=True),
            fromfile=f"a/{relative_path}", tofile=f"b/{relative_path}",
        )),
        expected_sha256=hashlib.sha256(raw.encode()).hexdigest(),
    )


def _proposal(identity, generation, *, title, category, hypothesis, behavior, references, intent,
              prediction, parameter, mutation, cost, patches=(), extensions=(), surfaces=("optimizer",)):
    source = bool(patches)
    return ResearchProposal(
        proposal_id=identity,
        generation_number=generation,
        title=title,
        mechanism_category=category,
        hypothesis=hypothesis,
        baseline_observation="The verified baseline reaches a stable exploration accuracy within the horizon.",
        expected_metric_or_slice_effect="Exploration accuracy moves by the registered predicted amount.",
        evidence_references=tuple(references),
        implementation_kind=(ImplementationKind.ISOLATED_SOURCE_PATCH if source else ImplementationKind.CONFIG_ONLY),
        maturity_level=(MaturityLevel.ISOLATED_SOURCE_PATCH if source else MaturityLevel.DECLARED_PARAMETER),
        implementation_plan=behavior,
        configuration_changes=(mutation,),
        source_changes=tuple(patches),
        new_files=(),
        dependency_changes=(),
        files_or_modules_affected=("training.py",),
        proposed_search_space=(parameter,),
        smoke_test_plan="Finite differences, real updates, full-state resume and evaluator parity.",
        compatibility_tags=(),
        incompatibility_tags=(),
        checkpoint_compatibility="Shape unchanged.",
        estimated_training_cost=cost,
        estimated_inference_cost=ResourceProfile(),
        deployment_impact="The trained forward map keeps its form; only training changes.",
        risk=RiskLevel.LOW,
        confidence=0.4,
        success_measurement="Compare measured exploration accuracy with the verified baseline at the full horizon.",
        likely_failure_modes=("The measured accuracy may not move.",),
        why_metric_should_change="The change alters which gradient updates shape the trained weights.",
        exact_behavior_change=behavior,
        changed_surfaces=tuple(surfaces),
        checkpoint_shape_effect=CheckpointShapeEffect.PRESERVES,
        recipe_parameter_extensions=tuple(extensions),
        research_intent=intent,
        predicted_effect=prediction,
    )


def _plan(proposal, adapter):
    return ExperimentPlan(
        plan_id=f"plan-{proposal.proposal_id}",
        proposal_id=proposal.proposal_id,
        base_source_revision=adapter.source_revision,
        maturity_level=proposal.maturity_level,
        implementation_kind=proposal.implementation_kind,
        configuration_mutations=proposal.configuration_changes,
        source_patch_operations=proposal.source_changes,
        new_source_files=proposal.new_files,
        dependency_changes=proposal.dependency_changes,
        test_additions=proposal.test_additions,
        training_intention="Train the isolated recipe with bounded recipe-specific micro-HPO.",
        evaluation_intention="Evaluate only on the declared exploration validation split.",
        recipe_search_space=proposal.proposed_search_space,
        expected_resource_changes=ResourceProfile(),
        changed_surfaces=proposal.changed_surfaces,
        checkpoint_shape_effect=proposal.checkpoint_shape_effect,
        parent_recipe_ids=proposal.parent_recipe_ids,
        recipe_parameter_extensions=proposal.recipe_parameter_extensions,
    )


def _accept(proposal):
    return CritiqueDecision(
        proposal_id=proposal.proposal_id, accepted=True, relevant=True, materially_distinct=True,
        falsifiable=True, evidence_supported=True, task_consistent=True, deployment_compliant=True,
        trainer_and_hardware_feasible=True, repository_support_verified=True,
        connected_to_observed_failure=True, lowest_sufficient_maturity=True,
    )


class ScriptedExploration:
    """Typed fixture answers; the engine, critic call and planner call are real."""

    provider_id = "scripted-open-exploration"

    def __init__(self, adapter, training_source_id):
        self.adapter = adapter
        # The authenticated repository-source record of the file every patch edits.
        self.training_source_id = training_source_id
        self.requests = []
        self.follow_up_context = None
        self.novelty_context = None
        root = adapter.source_root
        self.cost = adapter.spec.default_resource_profile
        self.site_parameter = SearchParameter(
            name="recipe.excluded_site", kind=ParameterKind.CATEGORICAL, choices=(0, 1, 2, 3),
            description="Collection site whose training records are left out.",
            checkpoint_shape_effect=CheckpointShapeEffect.PRESERVES,
        )
        self.site_patch = _patch(
            root, "training.py",
            '    values = rows(config["data"]["train"])\n',
            '    values = rows(config["data"]["train"])\n'
            '    excluded_site = config.get("recipe", {}).get("excluded_site", -1)\n'
            '    values = [record for record in values if record[3] != excluded_site]\n',
        )
        # The same patch with one context line copied inexactly: it cannot apply.
        self.broken_site_patch = replace(
            self.site_patch,
            unified_diff=self.site_patch.unified_diff.replace(
                ' values = rows(config["data"]["train"])', ' values = row(config["data"]["train"])'),
        )
        assert self.broken_site_patch != self.site_patch
        self.explorer_answers = 0
        self.weight_parameter = SearchParameter(
            name="recipe.site_two_weight", kind=ParameterKind.FLOAT, low=0.0, high=1.0,
            description="Weight of the gradient contribution of records from site 2.",
            checkpoint_shape_effect=CheckpointShapeEffect.PRESERVES,
        )
        self.weight_patch = _patch(
            root, "training.py",
            "        loss, derivative = loss_and_gradient(logit(weights, example), example[2])\n",
            "        loss, derivative = loss_and_gradient(logit(weights, example), example[2])\n"
            '        if example[3] == 2:\n'
            '            derivative *= state["config"].get("recipe", {}).get("site_two_weight", 1.0)\n',
        )

    def maximum_request_tokens(self, request):
        return 5

    def _first_wave(self, role, context):
        assert self.training_source_id in context["context_reference_ids"]
        references = source = [self.training_source_id]
        if role == ResearchRole.BASELINE_DIAGNOSTICIAN:
            return (replace(_proposal(
                "tune-step-size", 0, title="Tune the step size", category="optimizer_step_size",
                hypothesis="The remaining exploration error may shrink with a better matched step size.",
                behavior="Search the declared learning rate between 0.02 and 0.2.",
                references=references[:1], intent=ResearchIntent.ADDRESS_OBSERVED_FAILURE,
                prediction=PredictedEffect(0.0, 0.03, "A converged linear model rarely gains much from step-size tuning."),
                parameter=SearchParameter(
                    name="optimization.learning_rate", kind=ParameterKind.FLOAT, low=0.02, high=0.2,
                    description="Step size of the minibatch updates.",
                    checkpoint_shape_effect=CheckpointShapeEffect.PRESERVES),
                mutation=ConfigMutation(("optimization", "learning_rate"), ConfigMutationKind.SET, 0.08),
                cost=self.cost,
            ), changed_choice=SettledChoice.OPTIMIZATION, variation_scope=VariationScope.UNIFORM,
                content_hash=""),)
        if role == ResearchRole.EXPLORATORY_RESEARCHER:
            # The explorer is called last and is shown what the rest of its wave covered.
            coverage = context["exploration_coverage"]
            if self.requests:
                # Inside a campaign the step-size proposal of an earlier role is pending:
                # its kind is tried, the others are open.
                assert coverage["counted"] == {
                    "optimization": {"uniform": {"measured": 0, "pending": 1, "not_run": 0}}}
                assert coverage["scopes_without_measured_or_pending_experiment"] == [
                    "over_training", "across_examples", "across_parts"]
                assert "optimization" not in coverage["choices_without_measured_or_pending_experiment"]
                assert coverage["experiments_without_declaration"] == 0
            # The first answer carries a diff that does not apply; the engine says so and asks again.
            self.explorer_answers += 1
            site_patch = self.broken_site_patch if self.explorer_answers == 1 else self.site_patch
            return (_proposal(
                "leave-one-site-out", 0, title="Response to leaving one collection site out",
                category="training_population_response",
                hypothesis="Leaving out one site's training records measures how much each site contributes.",
                behavior="Drop every training record of one collection site, chosen by a searched parameter.",
                references=source[:1], intent=ResearchIntent.CHARACTERIZE_RESPONSE,
                prediction=PredictedEffect(
                    -0.15, -0.01,
                    "Fewer training records normally cost accuracy; no evidence says any site is redundant."),
                parameter=self.site_parameter,
                mutation=ConfigMutation(("recipe", "excluded_site"), ConfigMutationKind.SET, 0),
                cost=self.cost, patches=(site_patch,),
                extensions=(RecipeParameterExtension(self.site_parameter, 0, ("training.py",)),),
                surfaces=("checkpointing", "data", "optimizer", "scheduler"),
            ),)
        return ()

    def _follow_up(self, context):
        self.follow_up_context = context
        (record,) = context["unexpected_results"]
        source = self.training_source_id
        return (_proposal(
            "down-weight-site-two", 1, title="Graded weight for the site whose removal helped",
            category="training_population_weighting",
            hypothesis="If site 2 records pull the boundary away, shrinking their weight recovers the gain gradually.",
            behavior="Scale the gradient contribution of site 2 training records by a searched weight in [0, 1].",
            # Exactly what the follow-up policy asks for: the source it edits and the lead it pursues.
            references=(source, record["record_id"]),
            intent=ResearchIntent.FOLLOW_UP_UNEXPECTED_RESULT,
            prediction=PredictedEffect(0.02, 0.12, "The measured leave-one-site-out gain predicts a graded gain."),
            parameter=self.weight_parameter,
            mutation=ConfigMutation(("recipe", "site_two_weight"), ConfigMutationKind.SET, 0.5),
            cost=self.cost, patches=(self.weight_patch,),
            extensions=(RecipeParameterExtension(self.weight_parameter, 0.5, ("training.py",)),),
            surfaces=("checkpointing", "data", "optimizer", "scheduler"),
        ),)

    def complete(self, request):
        self.requests.append(request)
        context = json.loads(request.context_json)
        role, generation = request.role, request.generation_number
        if role in INVESTIGATION_ROLES:
            payload = {"role": role.value, "generation_number": generation, "findings": [],
                       "proposals": [item.to_dict() for item in self._first_wave(role, context)]}
        elif role == ResearchRole.EXPERIMENT_RESULT_ANALYST:
            surprising = [item for item in context["research_evidence_packet"]["expectation_ledger"]
                          if item["outcome"].startswith("unexpected")]
            payload = {
                "role": role.value, "generation_number": generation,
                "findings": [{
                    "finding_id": "probe-contradicted-its-prediction", "role": role.value,
                    "generation_number": generation,
                    "observation": "Leaving one site out was predicted to cost accuracy and measured a gain.",
                    "inference": "Either that site's records disagree with the others, or one run is noise.",
                    "recommended_action": "Vary the weight of that site's records and repeat under other seeds.",
                    "evidence_references": [
                        surprising[0]["record_id"] if surprising
                        else context["research_evidence_packet_reference_id"]],
                    "confidence": 0.5,
                }],
                "remaining_failure_modes": ["Why the removed site hurt is not established."],
                "compatibility_findings": [], "uncertainty": "Single screening runs only.",
            }
        elif role == ResearchRole.NEXT_GENERATION_SYNTHESIZER:
            if context["generation_category"] == GenerationCategory.HIGH_NOVELTY_CHALLENGERS.value:
                self.novelty_context = context
            proposals = (self._follow_up(context)
                         if context["generation_category"] == GenerationCategory.FOLLOW_UP_UNEXPECTED_RESULTS.value
                         else ())
            payload = {"role": role.value, "generation_number": generation, "findings": [],
                       "proposals": [item.to_dict() for item in proposals]}
        elif role == ResearchRole.SCIENTIFIC_CRITIC:
            payload = {"role": role.value, "generation_number": generation,
                       "decisions": [_accept(ResearchProposal.from_dict(value)).to_dict()
                                     for value in context["candidate_proposals"]]}
        elif role == ResearchRole.IMPLEMENTATION_PLANNER:
            payload = {"role": role.value, "generation_number": generation,
                       "plans": [_plan(ResearchProposal.from_dict(value), self.adapter).to_dict()
                                 for value in context["accepted_proposals"]]}
        else:
            raise AssertionError(f"unexpected research role {role}")
        return ResearchProviderResponse(payload, f"scripted-call-{len(self.requests)}")


def _training_source_id(scenario, trainer):
    (record,) = [item for item in RUNNER.build_evidence(scenario, trainer)
                 if item.source_attestation is not None
                 and item.source_attestation.relative_path == "training.py"]
    return record.record_id


def test_probe_surprise_follow_up_and_confirmation(tmp_path):
    scenario = RUNNER.load_scenario("collection_sites")
    trainer = RUNNER.build_adapter(scenario, (RUNNER.ROOT / "scenarios/collection_sites/trainer").resolve())
    provider = ScriptedExploration(trainer, _training_source_id(scenario, trainer))
    run, engine = RUNNER.build_controller(
        scenario, tmp_path / "run", provider=provider,
        loop_overrides={
            "max_generations": 2, "proposals_per_generation": 2, "max_compositions": 0,
            "full_hpo_trials": 2,
            # One slot answers remaining failures, one is reserved for a surprise.
            "generation_allocation": GenerationAllocation(0, 1, 0, 0, 0.5),
        },
    )
    summary = run.execute()
    pid = run.problem.problem_id
    assert summary.generations_completed == 2

    first = run._load_packet(0)
    ledger = {record.proposal_id: record for record in first.expectation_ledger}
    probe = ledger["leave-one-site-out"]
    # Predicted to cost accuracy; measured a large gain: the contradiction is recorded, not hidden.
    assert probe.research_intent == ResearchIntent.CHARACTERIZE_RESPONSE
    assert probe.outcome == ExpectationOutcome.UNEXPECTED_IMPROVEMENT
    assert probe.predicted_change_high < 0 < probe.observed_change
    assert probe.observed_change > 0.05
    # The comparison rests on five trainings of the unchanged baseline, and the gain exceeds
    # what their spread and the choice of the best tuned run could produce: it is a lead.
    assert probe.noise_runs == 5 and "5 baseline runs" in probe.tolerance_basis
    assert probe.candidate and probe.generation_number == 0
    # Before it counted, the configuration behind the result was trained again under the four
    # other seeds and compared, seed by seed, with the baseline run of the same seed.
    assert probe.replication_runs == 4
    assert probe.replicated_change - probe.replication_margin > 0.05
    assert probe.lead
    repeats = [run.store.get_artifact(pid, "lead_replication", f"{probe.recipe_id}-seed-{seed}")
               for seed in range(run._baseline_seed() + 1, run._baseline_seed() + 5)]
    assert all(item["status"] == "success" for item in repeats)
    tuned = ledger["tune-step-size"]
    assert tuned.outcome == ExpectationOutcome.AS_PREDICTED and not tuned.lead
    first_seed = run._baseline_seed() + 1
    replicates = [run.store.get_artifact(pid, "baseline_noise", f"seed-{seed}")
                  for seed in range(first_seed, first_seed + 4)]
    assert all(item["status"] == "success" for item in replicates)
    values = [run._verified_baseline_metrics["accuracy"], *(item["metrics"]["accuracy"] for item in replicates)]
    assert probe.baseline_value == pytest.approx(sum(values) / 5)
    baseline = run._verified_baseline_metrics["accuracy"]

    # The next wave reserved a slot for the surprise and bound the follow-up to it.
    second = ResearchGeneration.from_dict(run.store.get_artifact(pid, "research_generation", "1"))
    assert second.allocation_counts[GenerationCategory.FOLLOW_UP_UNEXPECTED_RESULTS.value] == 1
    (follow_up,) = second.proposals
    assert follow_up.research_intent == ResearchIntent.FOLLOW_UP_UNEXPECTED_RESULT
    assert probe.record_id in follow_up.evidence_references
    assert second.proposal_categories[follow_up.proposal_id] == (
        GenerationCategory.FOLLOW_UP_UNEXPECTED_RESULTS.value)
    assert provider.follow_up_context["unexpected_results"][0]["record_id"] == probe.record_id
    assert "follow_up_policy" in provider.follow_up_context

    # The finding is promoted on measurements and survives seeded confirmation.
    assert summary.confirmed_recipe_ids
    decisions = [run.store.get_artifact(pid, "confirmation_decision", recipe_id)
                 for recipe_id in summary.confirmed_recipe_ids]
    assert any(item and item.get("decision") == "improved" for item in decisions), decisions
    last = run._load_packet(1)
    best = max(metrics["accuracy"] for metrics in last.overall_metrics.values())
    assert best >= baseline + 0.05

    # Nine investigators (the explorer answered twice), critic and planner; then analysis,
    # two categories, critic and planner.
    assert len(provider.requests) == 17
    roles = [request.role for request in provider.requests]
    assert roles.count(ResearchRole.EXPLORATORY_RESEARCHER) == 2
    assert roles.count(ResearchRole.NEXT_GENERATION_SYNTHESIZER) == 2
    # The explorer's first diff did not apply; it was told why and its second answer ran.
    explorer = [record for record in engine.audit_records
                if record.role == ResearchRole.EXPLORATORY_RESEARCHER]
    assert "does not apply" in explorer[0].validation_error
    assert explorer[1].validation_error is None
    assert first.proposal_statuses["leave-one-site-out"].value in {"screened", "promoted"}

    # A restarted controller replays the persisted campaign without new research.
    replay = ScriptedExploration(trainer, provider.training_source_id)
    restarted, _ = RUNNER.build_controller(
        scenario, tmp_path / "run", provider=replay,
        loop_overrides={
            "max_generations": 2, "proposals_per_generation": 2, "max_compositions": 0,
            "full_hpo_trials": 2, "generation_allocation": GenerationAllocation(0, 1, 0, 0, 0.5),
        },
    )
    assert restarted.execute(resume=True).confirmed_recipe_ids == summary.confirmed_recipe_ids
    assert not replay.requests
    # The replay read the stored baseline repeats; it did not train them again.
    assert restarted._load_packet(0).expectation_ledger == first.expectation_ledger


class ScriptedNull(ScriptedExploration):
    """One exploratory probe that changes only the order in which records are visited."""

    provider_id = "scripted-null-exploration"

    def __init__(self, adapter, training_source_id):
        super().__init__(adapter, training_source_id)
        self.order_parameter = SearchParameter(
            name="recipe.shuffle_offset", kind=ParameterKind.CATEGORICAL, choices=tuple(range(8)),
            description="Number of draws discarded before the first shuffle.",
            checkpoint_shape_effect=CheckpointShapeEffect.PRESERVES,
        )
        self.order_patch = _patch(
            adapter.source_root, "training.py",
            '    rng.setstate(tuples(state["rng_state"]))\n',
            '    rng.setstate(tuples(state["rng_state"]))\n'
            '    if not resume:\n'
            '        for _ in range(int(config.get("recipe", {}).get("shuffle_offset", 0))):\n'
            '            rng.random()\n',
        )

    def _first_wave(self, role, context):
        if role != ResearchRole.EXPLORATORY_RESEARCHER:
            return ()
        return (_proposal(
            "visit-order", 0, title="Response to the order in which records are visited",
            category="record_order_response",
            hypothesis="The trained model may depend on the order in which training records are visited.",
            behavior="Discard a searched number of random draws before the first shuffle.",
            references=[self.training_source_id], intent=ResearchIntent.CHARACTERIZE_RESPONSE,
            prediction=PredictedEffect(
                -0.005, 0.005, "A convex model should end in nearly the same place whatever the visiting order."),
            parameter=self.order_parameter,
            mutation=ConfigMutation(("recipe", "shuffle_offset"), ConfigMutationKind.SET, 0),
            cost=self.cost, patches=(self.order_patch,),
            extensions=(RecipeParameterExtension(self.order_parameter, 0, ("training.py",)),),
            surfaces=("checkpointing", "data", "optimizer", "scheduler"),
        ),)

    def _follow_up(self, context):
        raise AssertionError("a campaign with no lead must not be asked for a follow-up")


def test_a_probe_with_no_effect_is_not_a_lead_and_is_not_confirmed(tmp_path):
    scenario = RUNNER.load_scenario("collection_sites")
    trainer = RUNNER.build_adapter(scenario, (RUNNER.ROOT / "scenarios/collection_sites/trainer").resolve())
    provider = ScriptedNull(trainer, _training_source_id(scenario, trainer))
    run, _ = RUNNER.build_controller(
        scenario, tmp_path / "run", provider=provider,
        loop_overrides={
            "max_generations": 2, "proposals_per_generation": 2, "max_compositions": 0,
            "full_hpo_trials": 2, "generation_allocation": GenerationAllocation(0, 1, 0, 0, 0.5),
        },
    )
    summary = run.execute()
    pid = run.problem.problem_id
    (record,) = run._load_packet(0).expectation_ledger
    # Six tuned runs of a change that does nothing: the best of them is not called a discovery.
    assert record.selected_from_trials > 1 and record.noise_runs == 5
    assert abs(record.observed_change) <= record.tolerance + record.selection_allowance
    assert not record.lead and not record.outcome.is_unexpected
    # It did not pass even the loose first screen, so nothing was spent on training it again.
    assert not record.candidate and record.replication_runs is None
    # Nothing was reserved for a follow-up and no follow-up was requested.
    if summary.generations_completed > 1:
        second = ResearchGeneration.from_dict(run.store.get_artifact(pid, "research_generation", "1"))
        assert second.allocation_counts[GenerationCategory.FOLLOW_UP_UNEXPECTED_RESULTS.value] == 0
    assert provider.follow_up_context is None
    # Whatever the portfolio did with it, seeded confirmation does not call it an improvement.
    decisions = [run.store.get_artifact(pid, "confirmation_decision", recipe_id)
                 for recipe_id in summary.confirmed_recipe_ids]
    assert not any(item and item.get("decision") == "improved" for item in decisions), decisions


class ScriptedUnrepaired(ScriptedExploration):
    """The explorer's diff never applies, and its later answers are not even well formed."""

    provider_id = "scripted-unrepaired-exploration"

    def _first_wave(self, role, context):
        proposals = super()._first_wave(role, context)
        if role == ResearchRole.EXPLORATORY_RESEARCHER:
            return (replace(proposals[0], source_changes=(self.broken_site_patch,), content_hash=""),)
        return proposals

    def complete(self, request):
        if request.role == ResearchRole.EXPLORATORY_RESEARCHER and self.explorer_answers >= 1:
            self.requests.append(request)
            self.explorer_answers += 1
            # Not an answer to this request at all.
            return ResearchProviderResponse({"role": "nobody"}, f"scripted-call-{len(self.requests)}")
        return super().complete(request)


def test_a_refused_patch_is_kept_when_no_later_answer_is_valid(tmp_path):
    scenario = RUNNER.load_scenario("collection_sites")
    trainer = RUNNER.build_adapter(scenario, (RUNNER.ROOT / "scenarios/collection_sites/trainer").resolve())
    overrides = {
        "max_generations": 1, "proposals_per_generation": 2, "max_compositions": 0,
        "full_hpo_trials": 2, "generation_allocation": GenerationAllocation(0, 1, 0, 0, 0.5),
    }
    provider = ScriptedUnrepaired(trainer, _training_source_id(scenario, trainer))
    run, engine = RUNNER.build_controller(scenario, tmp_path / "run", provider=provider, loop_overrides=overrides)
    summary = run.execute()
    assert summary.generations_completed == 1
    explorer = [record for record in engine.audit_records
                if record.role == ResearchRole.EXPLORATORY_RESEARCHER]
    # Three permitted answers: the first was refused for its diff, the others were malformed.
    assert len(explorer) == 3
    assert explorer[0].validation_error.startswith("ResearchRepairValidationError:")
    assert all(item.validation_error and not item.validation_error.startswith("ResearchRepair")
               for item in explorer[1:])
    # The first answer was valid in every other respect, so the wave went on with it, and the
    # proposal met the compiler exactly as it would have without the check.
    packet = run._load_packet(0)
    assert packet.proposal_statuses["leave-one-site-out"].value == "gate_failed"
    assert packet.proposal_statuses["tune-step-size"].value in {"screened", "promoted"}
    # A restarted controller reaches the same campaign without asking anything again.
    replay = ScriptedUnrepaired(trainer, provider.training_source_id)
    restarted, _ = RUNNER.build_controller(scenario, tmp_path / "run", provider=replay, loop_overrides=overrides)
    assert restarted.execute(resume=True).confirmed_recipe_ids == summary.confirmed_recipe_ids
    assert not replay.requests


class ScriptedMissingDigest(ScriptedExploration):
    """The explorer's first answer leaves the base digest of its source change empty."""

    provider_id = "scripted-missing-digest"

    def _first_wave(self, role, context):
        proposals = super()._first_wave(role, context)
        if role == ResearchRole.EXPLORATORY_RESEARCHER:
            # The parent class hands out its deliberately broken diff on the first answer; this
            # variant always uses the correct diff and withholds only the digest, once.
            patch = self.site_patch if self.explorer_answers > 1 else replace(self.site_patch, expected_sha256=None)
            return (replace(proposals[0], source_changes=(patch,), content_hash=""),)
        return proposals


def test_a_missing_base_digest_is_corrected_instead_of_costing_the_proposal(tmp_path):
    scenario = RUNNER.load_scenario("collection_sites")
    trainer = RUNNER.build_adapter(scenario, (RUNNER.ROOT / "scenarios/collection_sites/trainer").resolve())
    provider = ScriptedMissingDigest(trainer, _training_source_id(scenario, trainer))
    run, engine = RUNNER.build_controller(
        scenario, tmp_path / "run", provider=provider,
        loop_overrides={
            "max_generations": 1, "proposals_per_generation": 2, "max_compositions": 0,
            "full_hpo_trials": 2, "generation_allocation": GenerationAllocation(0, 1, 0, 0, 0.5),
        },
    )
    run.execute()
    explorer = [record for record in engine.audit_records
                if record.role == ResearchRole.EXPLORATORY_RESEARCHER]
    assert len(explorer) == 2
    assert "expected_sha256 is required" in explorer[0].validation_error
    assert explorer[1].validation_error is None
    # The corrected proposal ran; without the correction it would have been rejected before critique.
    assert run._load_packet(0).proposal_statuses["leave-one-site-out"].value in {"screened", "promoted"}


class ScriptedRefiningFollowUp(ScriptedExploration):
    """The follow-up refines the lead's own recipe with a second change to the file it changed."""

    provider_id = "scripted-refining-follow-up"

    def _follow_up(self, context):
        self.follow_up_context = context
        (record,) = context["unexpected_results"]
        (parent,) = [item for item in context["authoritative_parent_recipes"]
                     if item["proposal"]["proposal_id"] == "leave-one-site-out"]
        # The controller states the file as the parent left it, and its digest.
        (after,) = parent["source_after_changes"]
        assert after["relative_path"] == "training.py"
        assert hashlib.sha256(after["text"].encode()).hexdigest() == after["sha256"]
        assert "excluded_site" in after["text"]
        before = "        loss, derivative = loss_and_gradient(logit(weights, example), example[2])\n"
        assert after["text"].count(before) == 1
        changed = after["text"].replace(
            before, before + "        if example[3] == 3:\n            derivative *= 0.5\n")
        second = SourcePatchOperation(
            "training.py",
            "".join(difflib.unified_diff(
                after["text"].splitlines(keepends=True), changed.splitlines(keepends=True),
                fromfile="a/training.py", tofile="b/training.py",
            )),
            expected_sha256=after["sha256"],
        )
        base = ResearchProposal.from_dict(parent["proposal"])
        self.second_patch = second
        return (replace(
            base,
            proposal_id="halve-site-three-on-top", generation_number=1,
            title="Leave one site out and halve the pull of another",
            hypothesis="If the gain comes from disagreement between sites, damping a second site adds to it.",
            exact_behavior_change=(
                "Keep the parent's searched site exclusion and scale the gradient contribution of "
                "site 3 training records by one half."),
            implementation_plan=(
                "Keep the parent's searched site exclusion and scale the gradient contribution of "
                "site 3 training records by one half."),
            evidence_references=(self.training_source_id, record["record_id"]),
            research_intent=ResearchIntent.FOLLOW_UP_UNEXPECTED_RESULT,
            predicted_effect=PredictedEffect(0.02, 0.2, "The parent's measured gain should carry over."),
            parent_recipe_ids=(parent["recipe_id"],),
            source_changes=(*base.source_changes, second),
            status=type(base.status)("proposed"),
            content_hash="",
        ),)


def test_a_follow_up_can_change_a_file_its_parent_already_changed(tmp_path):
    scenario = RUNNER.load_scenario("collection_sites")
    trainer = RUNNER.build_adapter(scenario, (RUNNER.ROOT / "scenarios/collection_sites/trainer").resolve())
    provider = ScriptedRefiningFollowUp(trainer, _training_source_id(scenario, trainer))
    run, engine = RUNNER.build_controller(
        scenario, tmp_path / "run", provider=provider,
        loop_overrides={
            "max_generations": 2, "proposals_per_generation": 2, "max_compositions": 0,
            "full_hpo_trials": 2, "generation_allocation": GenerationAllocation(0, 1, 0, 0, 0.5),
        },
    )
    summary = run.execute()
    assert summary.generations_completed == 2
    pid = run.problem.problem_id
    second = ResearchGeneration.from_dict(run.store.get_artifact(pid, "research_generation", "1"))
    (follow_up,) = second.proposals
    assert follow_up.proposal_id == "halve-site-three-on-top"
    assert len(follow_up.source_changes) == 2
    assert follow_up.source_changes[1] == provider.second_patch
    # Both changes were compiled into one recipe and trained: the refinement ran.
    last = run._load_packet(1)
    assert last.proposal_statuses["halve-site-three-on-top"].value in {"screened", "promoted"}
    synthesis = [record for record in engine.audit_records
                 if record.role == ResearchRole.NEXT_GENERATION_SYNTHESIZER]
    assert all(record.validation_error is None for record in synthesis)


def test_repeated_changes_to_one_file_must_each_state_their_base():
    from tao_automl.discovery.config_extensions import resolve_recipe_parameter_extensions

    scenario = RUNNER.load_scenario("collection_sites")
    trainer = RUNNER.build_adapter(scenario, (RUNNER.ROOT / "scenarios/collection_sites/trainer").resolve())
    provider = ScriptedExploration(trainer, _training_source_id(scenario, trainer))
    provider.explorer_answers = 1
    (probe,) = provider._first_wave(
        ResearchRole.EXPLORATORY_RESEARCHER, {"context_reference_ids": [provider.training_source_id], "exploration_coverage": {}})
    assert resolve_recipe_parameter_extensions(trainer, probe)
    # A second change to the same file with no stated base has more than one possible meaning.
    unanchored = replace(provider.weight_patch, expected_sha256=None)
    with pytest.raises(ValueError, match="requires its exact base SHA-256"):
        resolve_recipe_parameter_extensions(
            trainer, replace(probe, source_changes=(*probe.source_changes, unanchored), content_hash=""))
    # With its base stated, the pair is accepted (whether the base is right is the compiler's check).
    anchored = replace(provider.weight_patch, expected_sha256="0" * 64)
    pair = replace(probe, source_changes=(*probe.source_changes, anchored), content_hash="")
    assert resolve_recipe_parameter_extensions(trainer, pair)
    # A composition of several parents keeps one change per file, as before.
    with pytest.raises(ValueError, match="distinct exact destinations"):
        resolve_recipe_parameter_extensions(
            trainer, replace(pair, parent_recipe_ids=("recipe-a", "recipe-b"), content_hash=""))
    # A new file and a change to the same path stay refused.
    from tao_automl.discovery.schema import NewFileOperation
    added = NewFileOperation("training.py", "VALUE = 1\n")
    with pytest.raises(ValueError, match="distinct exact destinations"):
        resolve_recipe_parameter_extensions(
            trainer, replace(probe, new_files=(added,), content_hash=""))


def test_a_parameter_on_a_file_whose_inherited_change_has_no_digest_is_reported_to_the_role(tmp_path):
    from tao_automl.discovery.research import InvestigationOutput, ResearchRepairValidationError
    from tao_automl.discovery.schema import canonical_json

    scenario = RUNNER.load_scenario("collection_sites")
    trainer = RUNNER.build_adapter(scenario, (RUNNER.ROOT / "scenarios/collection_sites/trainer").resolve())
    provider = ScriptedExploration(trainer, _training_source_id(scenario, trainer))
    provider.explorer_answers = 1
    _run, engine = RUNNER.build_controller(scenario, tmp_path / "run", provider=provider)
    evidence = RUNNER.build_evidence(scenario, trainer)
    (probe,) = provider._first_wave(
        ResearchRole.EXPLORATORY_RESEARCHER, {"context_reference_ids": [provider.training_source_id], "exploration_coverage": {}})
    carried = replace(provider.site_patch, expected_sha256=None)
    child = replace(probe, source_changes=(carried,), content_hash="")
    output = InvestigationOutput(ResearchRole.NEXT_GENERATION_SYNTHESIZER, 1, (), (child,))
    sources = frozenset({provider.training_source_id})
    # Its own change: the role is told which digest to supply.
    with pytest.raises(ResearchRepairValidationError, match="expected_sha256 is required"):
        engine._source_patch_repair_validator(evidence, sources)(output)
    # A change it must repeat exactly from its parent: it is told to move or drop the parameter.
    check = engine._source_patch_repair_validator(
        evidence, sources, inherited_changes=frozenset({canonical_json(carried)}))
    with pytest.raises(ResearchRepairValidationError, match="carried from a parent recipe") as refusal:
        check(output)
    assert "expected_sha256 is required" not in str(refusal.value)


def test_the_high_novelty_step_is_shown_what_the_campaign_measured_and_what_its_wave_proposed(tmp_path):
    scenario = RUNNER.load_scenario("collection_sites")
    trainer = RUNNER.build_adapter(scenario, (RUNNER.ROOT / "scenarios/collection_sites/trainer").resolve())
    provider = ScriptedExploration(trainer, _training_source_id(scenario, trainer))
    run, _engine = RUNNER.build_controller(
        scenario, tmp_path / "run", provider=provider,
        loop_overrides={
            "max_generations": 2, "proposals_per_generation": 4, "max_compositions": 0,
            "full_hpo_trials": 2,
            # Half of the second wave answers remaining failures, half explores; a lead reserves one slot.
            "generation_allocation": GenerationAllocation(0, 0.5, 0, 0.5, 0.25),
        },
    )
    run.execute()
    context = provider.novelty_context
    assert context is not None, "the wave had no high-novelty step"
    coverage = context["exploration_coverage"]
    # The step-size proposal of the first wave was screened: its kind has a measurement.
    assert coverage["counted"]["optimization"]["uniform"]["measured"] == 1
    assert "uniform" not in coverage["scopes_without_measured_or_pending_experiment"]
    assert "optimization" not in coverage["choices_without_measured_or_pending_experiment"]
    # The probe of the first wave declared nothing; the follow-up step runs after this one.
    assert coverage["experiments_without_declaration"] == 1
    assert "exploration_method" in context and "exploration_policy" in context
    # No other category is shown the table.
    others = [json.loads(request.context_json) for request in provider.requests
              if request.role == ResearchRole.NEXT_GENERATION_SYNTHESIZER]
    assert sum("exploration_coverage" in item for item in others) == 1


def test_a_recipe_parameter_must_declare_every_surface_its_namespace_binds(tmp_path):
    from tao_automl.discovery.research import InvestigationOutput, ResearchRepairValidationError

    scenario = RUNNER.load_scenario("collection_sites")
    trainer = RUNNER.build_adapter(scenario, (RUNNER.ROOT / "scenarios/collection_sites/trainer").resolve())
    provider = ScriptedExploration(trainer, _training_source_id(scenario, trainer))
    provider.explorer_answers = 1
    _run, engine = RUNNER.build_controller(scenario, tmp_path / "run", provider=provider)
    evidence = RUNNER.build_evidence(scenario, trainer)
    (probe,) = provider._first_wave(
        ResearchRole.EXPLORATORY_RESEARCHER,
        {"context_reference_ids": [provider.training_source_id], "exploration_coverage": {}})
    check = engine._source_patch_repair_validator(
        evidence, frozenset({provider.training_source_id}),
        extension_points=trainer.spec.recipe_config_extension_points,
    )
    # The scripted probe declares all four surfaces of the operator's namespace.
    check(InvestigationOutput(ResearchRole.EXPLORATORY_RESEARCHER, 0, (), (probe,)))
    # Declaring only what the patch touches is what cost two recipes in the blind runs.
    narrow = replace(probe, changed_surfaces=("data",), content_hash="")
    with pytest.raises(ResearchRepairValidationError) as refusal:
        check(InvestigationOutput(ResearchRole.EXPLORATORY_RESEARCHER, 0, (), (narrow,)))
    assert "add checkpointing, optimizer, scheduler" in str(refusal.value)
    # The reason says what is wrong; it does not claim that a source change is at fault.
    assert str(refusal.value).startswith("ResearchRepairValidationError: the answer has defects") or \
        str(refusal.value).startswith("the answer has defects")
    # The rule needs no source text: a campaign whose evidence carries none is checked too.
    without_sources = engine._source_patch_repair_validator(
        (), frozenset(), extension_points=trainer.spec.recipe_config_extension_points)
    with pytest.raises(ResearchRepairValidationError, match="add checkpointing, optimizer, scheduler"):
        without_sources(InvestigationOutput(ResearchRole.EXPLORATORY_RESEARCHER, 0, (), (narrow,)))
    assert engine._source_patch_repair_validator((), frozenset()) is None
    # A long list of defects is cut with a count, not silently.
    many = tuple(replace(narrow, proposal_id=f"probe-{index}", content_hash="") for index in range(40))
    with pytest.raises(ResearchRepairValidationError, match="further defect\\(s\\) not listed here"):
        without_sources(InvestigationOutput(ResearchRole.EXPLORATORY_RESEARCHER, 0, (), many))


class ScriptedRefinementRewritesItsParent(ScriptedRefiningFollowUp):
    """The first refinement changes the default of the parameter it inherits; the second copies it."""

    provider_id = "scripted-refinement-rewrites-its-parent"
    follow_up_answers = 0

    def _follow_up(self, context):
        (proposal,) = super()._follow_up(context)
        self.follow_up_answers += 1
        if self.follow_up_answers == 1:
            (extension,) = proposal.recipe_parameter_extensions
            proposal = replace(
                proposal, recipe_parameter_extensions=(replace(extension, default=1),), content_hash="")
        return (proposal,)


def test_a_refinement_that_rewrites_what_it_inherits_is_told_what_to_copy(tmp_path):
    scenario = RUNNER.load_scenario("collection_sites")
    trainer = RUNNER.build_adapter(scenario, (RUNNER.ROOT / "scenarios/collection_sites/trainer").resolve())
    provider = ScriptedRefinementRewritesItsParent(trainer, _training_source_id(scenario, trainer))
    run, engine = RUNNER.build_controller(
        scenario, tmp_path / "run", provider=provider,
        loop_overrides={
            "max_generations": 2, "proposals_per_generation": 2, "max_compositions": 0,
            "full_hpo_trials": 2, "generation_allocation": GenerationAllocation(0, 1, 0, 0, 0.5),
        },
    )
    run.execute()
    assert provider.follow_up_answers == 2
    refusals = [record.validation_error for record in engine.audit_records
                if record.role == ResearchRole.NEXT_GENERATION_SYNTHESIZER and record.validation_error]
    assert len(refusals) == 1
    assert "recipe_parameter_extensions must repeat every extension of the parent recipe" in refusals[0]
    # Nothing the model wrote is repeated in the reason.
    assert "excluded_site" not in refusals[0] and "halve-site-three" not in refusals[0]
    # The corrected refinement ran; in the blind runs four such proposals were lost instead.
    last = run._load_packet(1)
    assert last.proposal_statuses["halve-site-three-on-top"].value in {"screened", "promoted"}


def test_repeats_and_replications_measure_the_same_when_run_side_by_side(tmp_path):
    scenario = RUNNER.load_scenario("collection_sites")
    trainer = RUNNER.build_adapter(scenario, (RUNNER.ROOT / "scenarios/collection_sites/trainer").resolve())
    overrides = {
        "max_generations": 2, "proposals_per_generation": 2, "max_compositions": 0,
        "full_hpo_trials": 2, "generation_allocation": GenerationAllocation(0, 1, 0, 0, 0.5),
    }
    ledgers = []
    for workers in (1, 3):
        provider = ScriptedExploration(trainer, _training_source_id(scenario, trainer))
        run, _engine = RUNNER.build_controller(
            scenario, tmp_path / f"run-{workers}", provider=provider,
            loop_overrides=overrides, concurrent_recipes=workers,
        )
        summary = run.execute()
        assert summary.generations_completed == 2 and summary.confirmed_recipe_ids
        pid = run.problem.problem_id
        first = run._baseline_seed() + 1
        repeats = [run.store.get_artifact(pid, "baseline_noise", f"seed-{seed}")["metrics"]["accuracy"]
                   for seed in range(first, first + 4)]
        records = {record.proposal_id: record for record in run._load_packet(0).expectation_ledger}
        probe = records["leave-one-site-out"]
        assert probe.lead and probe.replication_runs == 4
        ledgers.append((repeats, probe.baseline_value, probe.observed_change,
                        probe.replicated_change, probe.replication_margin))
    # Trainings are seeded: running them side by side changes when they run, not what they measure.
    assert ledgers[0] == ledgers[1]


def test_the_first_screening_trial_is_the_recipe_as_designed(tmp_path):
    scenario = RUNNER.load_scenario("collection_sites")
    trainer = RUNNER.build_adapter(scenario, (RUNNER.ROOT / "scenarios/collection_sites/trainer").resolve())
    provider = ScriptedExploration(trainer, _training_source_id(scenario, trainer))
    provider.explorer_answers = 1
    run, _engine = RUNNER.build_controller(
        scenario, tmp_path / "run", provider=provider,
        loop_overrides={
            "max_generations": 1, "proposals_per_generation": 2, "max_compositions": 0,
            "micro_hpo_trials": 2, "full_hpo_trials": 1,
        },
    )
    run.execute()
    pid = run.problem.problem_id
    recipe_of = {record.proposal_id: record.recipe_id for record in run._load_packet(0).expectation_ledger}

    def trials(proposal_id):
        return run.store.get_artifact(pid, "micro_hpo", recipe_of[proposal_id])["trials"]

    # Each recipe states a value for what it searches. The first trial is that
    # configuration, the one its registered prediction is about; the next explores.
    probe = trials("leave-one-site-out")
    assert probe[0]["recommendation"] == {"recipe.excluded_site": 0}
    assert probe[0]["configuration"]["recipe"]["excluded_site"] == 0
    tuned = trials("tune-step-size")
    assert tuned[0]["recommendation"] == {"optimization.learning_rate": 0.08}
    assert len(probe) == len(tuned) == 2
    assert tuned[1]["recommendation"] != tuned[0]["recommendation"]


class ScriptedStatedStepSize(ScriptedExploration):
    """The step-size recipe with a chosen range and stated value."""

    low, high, stated = 0.02, 0.2, 0.08

    def _first_wave(self, role, context):
        proposals = super()._first_wave(role, context)
        if role != ResearchRole.BASELINE_DIAGNOSTICIAN:
            return proposals
        (proposal,) = proposals
        parameter = SearchParameter(
            name="optimization.learning_rate", kind=ParameterKind.FLOAT, low=self.low, high=self.high,
            description="Step size of the minibatch updates.",
            checkpoint_shape_effect=CheckpointShapeEffect.PRESERVES)
        return (replace(
            proposal, proposed_search_space=(parameter,),
            configuration_changes=(ConfigMutation(
                ("optimization", "learning_rate"), ConfigMutationKind.SET, self.stated),),
            content_hash=""),)


def _first_step_size_trials(tmp_path, *, low, high, stated, **overrides):
    scenario = RUNNER.load_scenario("collection_sites")
    trainer = RUNNER.build_adapter(scenario, (RUNNER.ROOT / "scenarios/collection_sites/trainer").resolve())
    provider = ScriptedStatedStepSize(trainer, _training_source_id(scenario, trainer))
    provider.low, provider.high, provider.stated = low, high, stated
    provider.explorer_answers = 1
    run, _engine = RUNNER.build_controller(
        scenario, tmp_path / "run", provider=provider,
        loop_overrides={
            "max_generations": 1, "proposals_per_generation": 2, "max_compositions": 0,
            "micro_hpo_trials": 2, "full_hpo_trials": 1, **overrides,
        },
    )
    run.execute()
    pid = run.problem.problem_id
    packet = run._load_packet(0)
    recipe_of = {record.proposal_id: record.recipe_id for record in packet.expectation_ledger}
    trials = run.store.get_artifact(pid, "micro_hpo", recipe_of["tune-step-size"])["trials"]
    return [trial["recommendation"]["optimization.learning_rate"] for trial in trials], packet


def test_a_value_stated_on_a_bound_of_its_range_is_measured_first_and_costs_nothing(tmp_path):
    # The sampler never issues a value on a bound, so it cannot reproduce this one.
    # Before, that failed the recipe's whole screening; now the value is issued as stated.
    values, packet = _first_step_size_trials(tmp_path, low=0.08, high=0.2, stated=0.08)
    assert values[0] == 0.08 and len(values) == 2
    assert packet.proposal_statuses["tune-step-size"].value in {"screened", "promoted"}


def test_a_bound_valued_winner_of_screening_is_carried_into_full_tuning(tmp_path):
    # 0.2 is the top of the range and wins screening. Full tuning starts by measuring the
    # best screening configuration again; the sampler cannot reproduce a bound either, and
    # refusing it there ended the recipe one stage later than where it had been fixed.
    values, packet = _first_step_size_trials(tmp_path, low=0.02, high=0.2, stated=0.2)
    assert values[0] == 0.2
    recipe = {record.proposal_id: record.recipe_id for record in packet.expectation_ledger}["tune-step-size"]
    run_root = tmp_path / "run"
    import sqlite3
    (database,) = run_root.rglob("discovery.sqlite3")
    with sqlite3.connect(database) as connection:
        ((status, reason),) = connection.execute(
            "SELECT status, rejection_reason FROM proposals WHERE proposal_id = 'tune-step-size'").fetchall()
        screening = json.loads(connection.execute(
            "SELECT payload_json FROM artifacts WHERE artifact_kind = 'micro_hpo' AND artifact_id = ?",
            (recipe,)).fetchone()[0])
        kinds = {kind: payload for kind, payload in connection.execute(
            "SELECT artifact_kind, payload_json FROM artifacts WHERE artifact_id = ? AND artifact_kind IN "
            "('full_hpo', 'full_hpo_failure', 'full_hpo_screening_handoff')", (recipe,)).fetchall()}
    # The stated bound value is the best screening trial, so it is what is handed over.
    best = max(screening["trials"], key=lambda trial: trial["metrics"]["accuracy"])
    assert best["recommendation"] == {"optimization.learning_rate": 0.2}
    assert json.loads(kinds["full_hpo_screening_handoff"])["recommendation"] == {
        "optimization.learning_rate": 0.2}
    # Full tuning ran from it and the recipe did not fail.
    assert status != "experiment_failed", reason
    assert "full_hpo" in kinds and "full_hpo_failure" not in kinds


def test_a_recipe_stated_at_the_measured_baseline_keeps_the_samplers_draw(tmp_path):
    # 0.04 is the baseline's own step size: with no source change and nothing else
    # set, the recipe as stated is the baseline, which was measured already.
    values, _packet = _first_step_size_trials(tmp_path, low=0.02, high=0.2, stated=0.04)
    assert values[0] != 0.04


def test_the_setting_restores_the_samplers_first_draw(tmp_path):
    values, _packet = _first_step_size_trials(
        tmp_path, low=0.02, high=0.2, stated=0.08, screening_starts_at_designed_point=False)
    assert values[0] != 0.08


def test_a_proposal_is_told_which_source_evidence_it_lacks(tmp_path):
    from types import SimpleNamespace

    from tao_automl.discovery.research import InvestigationOutput, ResearchRepairValidationError

    # An operator whose parameter namespace also reaches the loss, which lives
    # in another file than the one a recipe patches. Everything is built from
    # that declaration, so the evidence is authenticated as a campaign's is.
    stock = RUNNER.load_scenario("collection_sites")
    (point,) = stock.RECIPE_CONFIG_EXTENSION_POINTS
    scenario = SimpleNamespace(**{name: getattr(stock, name) for name in dir(stock) if not name.startswith("__")})
    scenario.RECIPE_CONFIG_EXTENSION_POINTS = [{
        **point,
        "consumer_files": [*point["consumer_files"], "objective.py"],
        "changed_surfaces": [*point["changed_surfaces"], "loss"],
    }]
    trainer = RUNNER.build_adapter(scenario, (RUNNER.ROOT / "scenarios/collection_sites/trainer").resolve())
    provider = ScriptedExploration(trainer, _training_source_id(scenario, trainer))
    provider.explorer_answers = 1
    _run, engine = RUNNER.build_controller(scenario, tmp_path / "run", provider=provider)
    problem = RUNNER.build_problem(scenario, trainer)
    evidence = RUNNER.build_evidence(scenario, trainer)
    sources = engine._source_evidence_ids(evidence, problem, trainer.spec)
    record_of = {item.source_attestation.relative_path: item.record_id
                 for item in evidence if item.source_attestation is not None}
    assert set(record_of.values()) == set(sources)
    (probe,) = provider._first_wave(
        ResearchRole.EXPLORATORY_RESEARCHER,
        {"context_reference_ids": [provider.training_source_id], "exploration_coverage": {}})
    probe = replace(probe, changed_surfaces=(*probe.changed_surfaces, "loss"), content_hash="")

    def validator(shown=None):
        check = engine._source_patch_repair_validator(
            evidence, sources, extension_points=trainer.spec.recipe_config_extension_points,
            problem_spec=problem, coverage_adapter=trainer.spec)
        if shown is not None:
            check.visible_evidence_ids = frozenset(shown)
        return check

    def answer(proposal):
        return InvestigationOutput(ResearchRole.EXPLORATORY_RESEARCHER, 0, (), (proposal,))

    # The probe cites the file it changes; nothing it cites is on the loss surface.
    with pytest.raises(ResearchRepairValidationError) as refusal:
        validator()(answer(probe))
    message = str(refusal.value)
    assert "no cited record is on: loss" in message
    assert f"loss: {record_of['objective.py']}" in message
    # With that record added the answer stands.
    complete = replace(
        probe, evidence_references=(*probe.evidence_references, record_of["objective.py"]), content_hash="")
    validator()(answer(complete))
    # The gate holds the same rule, in the same words.
    from tao_automl.discovery.evidence_coverage import source_evidence_coverage
    cited = tuple(item for item in evidence if item.record_id in probe.evidence_references)
    assert source_evidence_coverage(trainer, problem, probe, cited).error == (
        "source evidence does not cover the adapter-bound implementation surface(s): ['loss']")
    assert source_evidence_coverage(
        trainer, problem, complete,
        tuple(item for item in evidence if item.record_id in complete.evidence_references),
    ).error is None

    # Citing another file leaves the changed file without its record. The path is not repeated.
    elsewhere = replace(probe, evidence_references=(record_of["model.py"],), content_hash="")
    with pytest.raises(ResearchRepairValidationError) as refusal:
        validator()(answer(elsewhere))
    assert "1 file(s) changed by source_changes have no repository source record" in str(refusal.value)
    assert "training.py" not in str(refusal.value)
    # Citing no source at all is said plainly.
    card = next(item.record_id for item in evidence if item.source_attestation is None)
    with pytest.raises(ResearchRepairValidationError, match="cites no repository source record"):
        validator()(answer(replace(probe, evidence_references=(card,), content_hash="")))

    # A role that was shown only part of the evidence is never pointed at a record it
    # cannot cite: with the loss file outside its prompt the defect is not one it can
    # correct, nothing is asked of it, and the gate decides as it did before.
    validator(shown={provider.training_source_id})(answer(probe))
    # Shown the record, it is named.
    with pytest.raises(ResearchRepairValidationError, match="records you were shown on them: loss: "):
        validator(shown={provider.training_source_id, record_of["objective.py"]})(answer(probe))
    # Without a problem and an adapter the rule is not checked here; the gate remains.
    engine._source_patch_repair_validator(
        evidence, sources, extension_points=trainer.spec.recipe_config_extension_points,
    )(answer(probe))
