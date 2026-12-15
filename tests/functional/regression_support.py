# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recorded research and trainer contract for the real regression acceptance run."""

from dataclasses import replace
from pathlib import Path
from tao_automl.discovery.adapter import CommandTrainerAdapter
from tao_automl.discovery.budget import BudgetManager
from tao_automl.discovery.controller import DiscoveryController
from tao_automl.discovery.controller import DiscoveryLoopConfig
from tao_automl.discovery.evidence import EvidenceKind
from tao_automl.discovery.evidence import EvidenceQuery
from tao_automl.discovery.evidence import EvidenceRecord
from tao_automl.discovery.evidence import EvidenceView
from tao_automl.discovery.evidence import RepositoryEvidenceProvider
from tao_automl.discovery.gates import FeasibilityGateRunner
from tao_automl.discovery.gates import GatePolicy
from tao_automl.discovery.hpo_bridge import CommandRecipePhaseEvaluator
from tao_automl.discovery.hpo_bridge import CommandRecipeTrialEvaluator
from tao_automl.discovery.research import CritiqueDecision
from tao_automl.discovery.research import GenerationAllocation
from tao_automl.discovery.research import INVESTIGATION_ROLES
from tao_automl.discovery.research import ResearchEngine
from tao_automl.discovery.research import ResearchProviderResponse
from tao_automl.discovery.research import ResearchRole
from tao_automl.discovery.schema import BudgetEnvelope
from tao_automl.discovery.schema import BudgetValue
from tao_automl.discovery.schema import CheckpointShapeEffect
from tao_automl.discovery.schema import ConfigMutation
from tao_automl.discovery.schema import ConfigMutationKind
from tao_automl.discovery.schema import ConfirmationAggregation
from tao_automl.discovery.schema import DatasetSpec
from tao_automl.discovery.schema import EvaluatorSpec
from tao_automl.discovery.schema import ExperimentPlan
from tao_automl.discovery.schema import FinalTestPolicy
from tao_automl.discovery.schema import HardwareLimits
from tao_automl.discovery.schema import ImplementationKind
from tao_automl.discovery.schema import MaturityLevel
from tao_automl.discovery.schema import MetricDirection
from tao_automl.discovery.schema import MetricSpec
from tao_automl.discovery.schema import ParameterKind
from tao_automl.discovery.schema import ProblemSpec
from tao_automl.discovery.schema import RepositorySpec
from tao_automl.discovery.schema import PredictedEffect
from tao_automl.discovery.schema import ResearchIntent
from tao_automl.discovery.schema import ResearchProposal
from tao_automl.discovery.schema import ResourceProfile
from tao_automl.discovery.schema import RiskLevel
from tao_automl.discovery.schema import SearchParameter
from tao_automl.discovery.schema import SourcePatchOperation
from tao_automl.discovery.schema import SplitPurpose
from tao_automl.discovery.schema import SplitSpec
from tao_automl.discovery.schema import TrainerAdapterSpec
from tao_automl.discovery.schema import TrainerIdentitySpec
from tao_automl.discovery.schema import ValidationPolicy
from tao_automl.discovery.schema import ConfirmationDecisionPolicy
from tao_automl.discovery.schema import canonical_hash
import difflib
import hashlib
import json
import shutil
import sys

FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "fixtures/discovery"
FIXTURE = FIXTURE_ROOT / "fitted_regression"


CASES = {
    "regression": {
        "metric": "rmse",
        "metric_path": "evaluation.summary.rmse",
        "secondary_metric": "mae",
        "secondary_metric_path": "evaluation.summary.mae",
        "secondary_direction": MetricDirection.MINIMIZE,
        "expected_peak_cpu_memory_bytes": 1572864,
        "expected_slice": "range/high",
        "direction": MetricDirection.MINIMIZE,
        "modality": "tabular-regression",
        "model": "tiny-affine-regressor",
        "parameter": "estimator.coefficients.slope",
        "path": ("estimator", "coefficients", "slope"),
        "default": 1.1,
        "low": 0.6,
        "high": 1.8,
        "unexposed": "capabilities.quadratic_term",
        "patch_path": "tiny_regression/training_objective.py",
        "patch_before": "LOSS_OFFSET = 0.0",
        "patch_after": "LOSS_OFFSET = 0.05",
        "config_surfaces": ("optimizer/initialization",),
        "patch_surface": "loss",
    },
}


def _adapter(name: str) -> CommandTrainerAdapter:
    adapter = CommandTrainerAdapter.from_file(FIXTURE_ROOT / name / "adapter.json")
    adapter.verify_source_revision()
    return adapter


def _problem(name: str, adapter: CommandTrainerAdapter) -> ProblemSpec:
    case = CASES[name]
    fingerprints = adapter.dataset_split_fingerprints()
    purposes = {
        "train": SplitPurpose.TRAIN,
        "exploration": SplitPurpose.EXPLORATION_VALIDATION,
        "confirmation": SplitPurpose.CONFIRMATION_VALIDATION,
        "final_test": SplitPurpose.FINAL_TEST,
    }
    splits = tuple(
        SplitSpec(
            split_name,
            purposes[split_name],
            f"{name}-{split_name}-v1",
            fingerprints[split_name],
            location=str(adapter.source_root),
        )
        for split_name in purposes
    )
    dataset = DatasetSpec(
        identity=f"tiny-{name}-dataset",
        fingerprint=canonical_hash(fingerprints),
        splits=splits,
        modalities=(case["modality"],),
        label_contract=f"Deterministic numeric labels for the {name} fixture.",
    )
    evaluator = EvaluatorSpec(
        identity=f"tiny-{name}-evaluator",
        fingerprint=adapter.evaluator_fingerprint(),
        semantics=f"Run the standalone fixture evaluator and parse exact {case['metric']}.",
    )
    problem = ProblemSpec(
        problem_id=f"tiny-{name}-problem",
        task_description=f"Improve deterministic tiny {name} validation behavior.",
        modalities=(case["modality"],),
        trainer=TrainerIdentitySpec(model=case["model"], trainer="stdlib-command-trainer"),
        repository=RepositorySpec(
            source_root=str(adapter.source_root), revision=adapter.source_revision,
            installed_distribution=f"fixture-{name}",
        ),
        base_configuration=adapter.spec.base_config,
        primary_metric=MetricSpec(
            case["metric"], case["direction"], evaluator_key=case["metric_path"],
            definition=f"Exact deterministic {case['metric']} on exploration data.",
        ),
        secondary_metrics=(MetricSpec(
            case["secondary_metric"],
            case["secondary_direction"],
            evaluator_key=case["secondary_metric_path"],
            definition=(
                f"Exact deterministic {case['secondary_metric']} on exploration data."
            ),
        ),),
        dataset=dataset,
        evaluator=evaluator,
        validation_policy=ValidationPolicy(
            ("exploration",),
            ("confirmation",),
            finalist_seeds=(3, 7),
            confirmation_aggregation=ConfirmationAggregation.ARITHMETIC_MEAN,
        ),
        final_test_policy=FinalTestPolicy(("final_test",)),
        global_compute_budget=BudgetEnvelope(
            limits=(BudgetValue("gpu_hours", 0.02, "GPU-hour"),),
            max_jobs=8,
            max_concurrency=2,
        ),
        # The accelerator count is an operator-owned upper bound used to turn
        # the hard logical-attempt deadline into a fail-closed GPU-hour
        # reservation. It is deliberately explicit in both generic fixtures.
        hardware_limits=HardwareLimits(
            accelerator_count=1,
            cpu_memory_bytes=64 * 1024 * 1024,
        ),
        comparison_protocol="Use identical split fingerprints, evaluator, fidelity, and seed policy.",
        maximum_maturity_level=MaturityLevel.ISOLATED_SOURCE_PATCH,
    )
    problem.assert_executable()
    return problem


def _search_parameter(name: str) -> SearchParameter:
    case = CASES[name]
    return SearchParameter(
        name=case["parameter"],
        kind=ParameterKind.FLOAT,
        low=case["low"],
        high=case["high"],
        description=f"Recipe-local essential parameter for the {name} fixture.",
        checkpoint_shape_effect=CheckpointShapeEffect.PRESERVES,
    )


def _patch(name: str, adapter: CommandTrainerAdapter) -> SourcePatchOperation:
    case = CASES[name]
    path = adapter.source_root / case["patch_path"]
    original = path.read_text(encoding="utf-8")
    assert original.count(case["patch_before"]) == 1
    changed = original.replace(case["patch_before"], case["patch_after"])
    diff = "".join(difflib.unified_diff(
        original.splitlines(keepends=True),
        changed.splitlines(keepends=True),
        fromfile=f"a/{case['patch_path']}",
        tofile=f"b/{case['patch_path']}",
    ))
    return SourcePatchOperation(
        relative_path=case["patch_path"],
        unified_diff=diff,
        expected_sha256=hashlib.sha256(original.encode("utf-8")).hexdigest(),
    )


def _proposal_and_plan(
    name: str,
    adapter: CommandTrainerAdapter,
    *,
    code_change: bool,
) -> tuple[ResearchProposal, ExperimentPlan]:
    case = CASES[name]
    suffix = "source" if code_change else "config"
    implementation = (
        ImplementationKind.ISOLATED_SOURCE_PATCH if code_change else ImplementationKind.CONFIG_ONLY
    )
    maturity = MaturityLevel.ISOLATED_SOURCE_PATCH if code_change else MaturityLevel.DECLARED_PARAMETER
    mutation = ConfigMutation(case["path"], ConfigMutationKind.SET, case["default"])
    patches = (_patch(name, adapter),) if code_change else ()
    evidence_id = f"{name}-baseline-evidence"
    source_evidence = _source_evidence(name, adapter) if code_change else None
    proposal = ResearchProposal(
        proposal_id=f"{name}-{suffix}-proposal",
        generation_number=0,
        title=f"{name.title()} {suffix} recipe",
        mechanism_category="measured_behavior_adjustment",
        hypothesis="A bounded behavior adjustment can improve the observed validation residual.",
        baseline_observation="The baseline has non-zero residual error on exploration validation.",
        expected_metric_or_slice_effect=f"Improve validation {case['metric']} in its declared direction.",
        evidence_references=(
            (evidence_id, source_evidence.record_id)
            if source_evidence is not None
            else (evidence_id,)
        ),
        implementation_kind=implementation,
        maturity_level=maturity,
        implementation_plan=(
            "Apply one isolated, hash-guarded source edit and retain recipe-local tuning."
            if code_change else "Mutate one existing declared configuration value."
        ),
        configuration_changes=(mutation,),
        source_changes=patches,
        new_files=(),
        dependency_changes=(),
        files_or_modules_affected=(case["patch_path"] if code_change else adapter.spec.base_config,),
        proposed_search_space=(_search_parameter(name),),
        smoke_test_plan="Run all required one-batch, checkpoint, resume, resource, and evaluator gates.",
        compatibility_tags=(f"{name}-checkpoint-shape",),
        incompatibility_tags=(),
        checkpoint_compatibility="The fixture model/checkpoint shape remains unchanged.",
        estimated_training_cost=ResourceProfile(gpu_hours=0.001, wall_time_seconds=0.1),
        estimated_inference_cost=ResourceProfile(),
        deployment_impact="No deployment-path or inference-count change.",
        risk=RiskLevel.LOW,
        confidence=0.7,
        success_measurement=f"Compare finite {case['metric']} using the immutable evaluator.",
        likely_failure_modes=("The bounded adjustment may not improve the validation residual.",),
        why_metric_should_change="The adjusted decision behavior directly changes validation predictions.",
        exact_behavior_change=(
            f"Replace only {case['patch_before']!r} with {case['patch_after']!r}."
            if code_change else f"Set {case['parameter']} to {case['default']}."
        ),
        changed_surfaces=tuple(sorted(set(
            case["config_surfaces"]
            + ((case["patch_surface"],) if code_change else ())
        ))),
        checkpoint_shape_effect=CheckpointShapeEffect.PRESERVES,
        research_intent=ResearchIntent.ADDRESS_OBSERVED_FAILURE,
        # Recorded fixture prediction: some improvement, of unstated size.
        predicted_effect=PredictedEffect(
            expected_change_low=0.0,
            expected_change_high=1.0e6,
            basis="The adjustment acts on the residual the baseline leaves on validation.",
        ),
    )
    plan = ExperimentPlan(
        plan_id=f"{name}-{suffix}-plan",
        proposal_id=proposal.proposal_id,
        base_source_revision=adapter.source_revision,
        maturity_level=maturity,
        implementation_kind=implementation,
        configuration_mutations=(mutation,),
        source_patch_operations=patches,
        new_source_files=(),
        dependency_changes=(),
        test_additions=(),
        training_intention="Run the adapter-declared training argv.",
        evaluation_intention="Run the adapter-declared standalone evaluation argv.",
        recipe_search_space=proposal.proposed_search_space,
        expected_resource_changes=ResourceProfile(),
        changed_surfaces=proposal.changed_surfaces,
        checkpoint_shape_effect=CheckpointShapeEffect.PRESERVES,
    )
    return proposal, plan


def _evidence(name: str) -> EvidenceRecord:
    return EvidenceRecord(
        record_id=f"{name}-baseline-evidence",
        kind=EvidenceKind.BASELINE,
        title=f"{name.title()} exploration baseline",
        location=f"fixture://{name}/baseline",
        structured_finding={"split": "exploration", "observation": "non-zero residual error"},
        relevance="Grounds the bounded recipe in measured exploration behavior.",
        reuse_information="Synthetic deterministic fixture measurement.",
        split_purposes=(SplitPurpose.EXPLORATION_VALIDATION,),
    )


def _source_evidence(
    name: str, adapter: CommandTrainerAdapter,
) -> EvidenceRecord:
    """Return exact adapter-attested source authority for a fixture patch."""
    return _repository_source_evidence(adapter, CASES[name]["patch_path"])


def _repository_source_evidence(
    adapter: CommandTrainerAdapter, relative_path: str,
) -> EvidenceRecord:
    """Return one exact adapter-attested fixture source file."""
    records = RepositoryEvidenceProvider(
        adapter,
        include_patterns=(relative_path,),
        license="Apache-2.0",
        max_records=1,
    ).collect(EvidenceQuery(
        problem_fingerprint="generic-fixture-problem",
        view=EvidenceView.DIAGNOSIS,
        allowed_kinds=(EvidenceKind.REPOSITORY_SOURCE,),
        consumer_role="fixture_gate",
    ))
    assert len(records) == 1
    return records[0]


class _ScriptedClosedLoop:
    """Recorded regression proposals; only research responses are scripted."""

    def __init__(self, adapter, *, task="regression"):
        config_proposal, config_plan = _proposal_and_plan(
            task, adapter, code_change=False
        )
        source_proposal, source_plan = _proposal_and_plan(
            task, adapter, code_change=True
        )
        config_surfaces = config_proposal.changed_surfaces
        source_surfaces = source_proposal.changed_surfaces
        composable_surfaces = tuple(sorted({*config_surfaces, *source_surfaces}))
        combined_surfaces = tuple(sorted({
            *config_surfaces,
            *source_surfaces,
        }))
        composable_tags = tuple(
            f"composable:{surface}" for surface in composable_surfaces
        )
        self.config_proposal = replace(
            config_proposal,
            changed_surfaces=config_surfaces,
            compatibility_tags=(
                *config_proposal.compatibility_tags,
                *composable_tags,
            ),
            content_hash="",
        )
        self.config_plan = replace(
            config_plan,
            plan_id=f"{task}-config-plan-controller",
            changed_surfaces=config_surfaces,
        )
        self.source_proposal = replace(
            source_proposal,
            changed_surfaces=source_surfaces,
            compatibility_tags=(
                *source_proposal.compatibility_tags,
                *composable_tags,
            ),
            content_hash="",
        )
        self.source_plan = replace(
            source_plan,
            plan_id=f"{task}-source-plan-controller",
            changed_surfaces=source_surfaces,
        )
        parents = (
            f"recipe-{canonical_hash(self.config_plan)[:20]}",
            f"recipe-{canonical_hash(self.source_plan)[:20]}",
        )
        self.composition_proposal = replace(
            self.source_proposal,
            proposal_id=f"{task}-composition-proposal",
            generation_number=1,
            title="Compatible isolated composition",
            mechanism_category="complementary_mechanism_composition",
            hypothesis=(
                "Combining two measured, compatible mechanisms may preserve their complementary effects."
            ),
            implementation_kind=ImplementationKind.COMPOSITION_OF_RECIPES,
            maturity_level=MaturityLevel.ISOLATED_SOURCE_PATCH,
            implementation_plan="Recompile both parent behavior changes from the pinned base revision.",
            configuration_changes=self.config_proposal.configuration_changes,
            parent_recipe_ids=parents,
            changed_surfaces=combined_surfaces,
            exact_behavior_change="Apply the measured configuration mutation and isolated source edit together.",
            evidence_driven_difference="Generation-one measured results support testing the composition.",
            content_hash="",
        )
        self.composition_plan = ExperimentPlan(
            plan_id=f"{task}-composition-plan",
            proposal_id=self.composition_proposal.proposal_id,
            base_source_revision=adapter.source_revision,
            maturity_level=MaturityLevel.ISOLATED_SOURCE_PATCH,
            implementation_kind=ImplementationKind.COMPOSITION_OF_RECIPES,
            configuration_mutations=self.config_plan.configuration_mutations,
            source_patch_operations=self.source_plan.source_patch_operations,
            new_source_files=(),
            dependency_changes=(),
            test_additions=(),
            training_intention="Train the isolated compiled composition.",
            evaluation_intention="Evaluate it with the immutable standalone evaluator.",
            recipe_search_space=self.config_plan.recipe_search_space,
            expected_resource_changes=ResourceProfile(),
            changed_surfaces=combined_surfaces,
            checkpoint_shape_effect=CheckpointShapeEffect.PRESERVES,
            parent_recipe_ids=parents,
        )
        self.received_packets = []
        self.received_prior_proposals = []
        self.received_composition_candidates = []
        self.received_parent_recipe_evidence = []
        self.received_initial_evidence = ()


def _plan(proposal: ResearchProposal, adapter: TrainerAdapterSpec) -> ExperimentPlan:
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
        expected_resource_changes=proposal.estimated_training_cost,
        changed_surfaces=proposal.changed_surfaces,
        checkpoint_shape_effect=proposal.checkpoint_shape_effect,
        parent_recipe_ids=proposal.parent_recipe_ids,
    )


def _decision(proposal: ResearchProposal, *, accepted: bool = True) -> CritiqueDecision:
    return CritiqueDecision(
        proposal_id=proposal.proposal_id,
        accepted=accepted,
        relevant=accepted,
        materially_distinct=accepted,
        falsifiable=accepted,
        evidence_supported=accepted,
        task_consistent=accepted,
        deployment_compliant=accepted,
        trainer_and_hardware_feasible=accepted,
        repository_support_verified=accepted,
        connected_to_observed_failure=accepted,
        lowest_sufficient_maturity=accepted,
        rejection_reasons=() if accepted else ("The mechanism is unsupported by evidence.",),
    )


def _investigation(role: ResearchRole, generation: int, proposals=(), findings=()):
    return {
        "role": role.value,
        "generation_number": generation,
        "findings": [item.to_dict() for item in findings],
        "proposals": [item.to_dict() for item in proposals],
    }


class _RecordedLoopProvider:
    """Supply typed fixture outputs while exercising every actual engine role."""

    provider_id = "recorded-actual-fifteen-call-schedule"

    def __init__(self, scripted, adapter):
        self.scripted = scripted
        self.adapter = adapter
        self.requests = []

    def maximum_request_tokens(self, request):
        return 5

    def complete(self, request):
        self.requests.append(request)
        context = json.loads(request.context_json)
        role = request.role
        generation = request.generation_number
        if role in INVESTIGATION_ROLES:
            proposals = ()
            if role == ResearchRole.BASELINE_DIAGNOSTICIAN:
                proposals = (self.scripted.config_proposal,)
            elif role == ResearchRole.DATA_AND_LABEL_DIAGNOSTICIAN:
                proposals = (replace(
                    self.scripted.source_proposal,
                    mechanism_category="isolated_objective_implementation",
                    hypothesis="Changing the isolated training objective addresses the measured residual differently.",
                    content_hash="",
                ),)
            payload = _investigation(role, generation, proposals)
        elif role == ResearchRole.EXPERIMENT_RESULT_ANALYST:
            assert context["research_evidence_packet"]["experiment_results"]
            payload = {
                "role": role.value, "generation_number": generation,
                "findings": [{
                    "finding_id": "measured-parent-outcome", "role": role.value,
                    "generation_number": generation,
                    "observation": "The exposed prior proposal has a measured screening outcome.",
                    "inference": "Its complementary mechanism still needs a joint faithful measurement.",
                    "recommended_action": "Evaluate the authoritative compatible composition.",
                    "evidence_references": [context["research_evidence_packet"]["proposal_ids"][0]],
                    "confidence": 0.5,
                }],
                "remaining_failure_modes": ["The compatible parent effects still need joint measurement."],
                "compatibility_findings": [], "uncertainty": "No combined measurement exists yet.",
            }
        elif role == ResearchRole.NEXT_GENERATION_SYNTHESIZER:
            assert context["generation_category"] == "compose_complementary_winners"
            assert context["research_evidence_packet"]["experiment_results"]
            (candidate,) = context["authoritative_composition_candidates"]
            proposal = replace(
                self.scripted.composition_proposal,
                parent_recipe_ids=tuple(candidate["parent_recipe_ids"]),
                evidence_references=(
                    *self.scripted.composition_proposal.evidence_references,
                    context["research_evidence_packet_reference_id"],
                    context["prior_proposals"][0]["proposal_id"],
                    "measured-parent-outcome",
                ),
                exact_behavior_change="; ".join(
                    parent["proposal"]["exact_behavior_change"]
                    for parent in context["authoritative_parent_recipes"]
                ),
                content_hash="",
            )
            payload = _investigation(role, generation, (proposal,))
        elif role == ResearchRole.SCIENTIFIC_CRITIC:
            payload = {
                "role": role.value, "generation_number": generation,
                "decisions": [_decision(ResearchProposal.from_dict(value)).to_dict()
                              for value in context["candidate_proposals"]],
            }
        elif role == ResearchRole.IMPLEMENTATION_PLANNER:
            payload = {
                "role": role.value, "generation_number": generation,
                "plans": [replace(
                    _plan(ResearchProposal.from_dict(value), self.adapter.spec),
                    expected_resource_changes=ResourceProfile(),
                ).to_dict() for value in context["accepted_proposals"]],
            }
        else:
            raise AssertionError(f"Unexpected paid logical role: {role}")
        return ResearchProviderResponse(
            payload, f"recorded-role-call-{len(self.requests)}",
            usage={"prompt_tokens": 2, "completion_tokens": 1},
        )


def fitted_adapter(root):
    parent = _adapter("regression")
    source = root / "source"
    if not source.exists():
        shutil.copytree(parent.source_root, source)
        for name in ("core.py", "training_objective.py", "__main__.py"):
            shutil.copyfile(FIXTURE / name, source / "tiny_regression" / name)
        shutil.copyfile(FIXTURE / "trusted_feasibility_harness.py", source / "trusted_feasibility_harness.py")
    trusted = hashlib.sha256((source / "trusted_feasibility_harness.py").read_bytes()).hexdigest()
    spec = replace(parent.spec, source_root=str(source), source_revision="sha256:" + "0" * 64,
        train_command=replace(parent.spec.train_command,
                              argv=(*parent.spec.train_command.argv, "--phase", "{phase}")),
        metric_parser=replace(parent.spec.metric_parser, resource_paths={
            **parent.spec.metric_parser.resource_paths,
            "cpu_count": "evaluation.runtime.cpu_count"}),
        trusted_feasibility_harness=replace(parent.spec.trusted_feasibility_harness,
                                           files={"trusted_feasibility_harness.py": trusted}),
        default_resource_profile=ResourceProfile(cpu_hours=0.0001, wall_time_seconds=0.1,
            peak_cpu_memory_bytes=32 * 1024**2, cpu_count=1, accelerator_count=0))
    provisional = CommandTrainerAdapter(spec)
    result = CommandTrainerAdapter(replace(spec, source_revision="sha256:" + provisional.source_manifest_hash()))
    result.verify_source_revision()
    return result


def controller(root):
    adapter = fitted_adapter(root)
    problem = _problem("regression", adapter)
    problem = replace(problem, target_improvement=0.0,
        training_command=tuple(adapter.spec.train_command.argv),
        evaluation_command=tuple(adapter.spec.evaluation_command.argv),
        validation_policy=replace(problem.validation_policy, matched_baseline_confirmation=True,
            finalist_seeds=(3, 7, 11, 17, 23),
            confirmation_decision_policy=ConfirmationDecisionPolicy(
                minimum_primary_improvement=0.01,
                secondary_max_regression={metric.name: 0.0 for metric in problem.secondary_metrics},
                comparison_family_size=2)),
        hardware_limits=replace(problem.hardware_limits, accelerator_count=0, cpu_count=1,
                                cpu_memory_bytes=256 * 1024**2),
        global_compute_budget=BudgetEnvelope(limits=(BudgetValue("cpu_hours", 0.25, "CPU-hour"),
            BudgetValue("llm_calls", 18, "call"), BudgetValue("llm_tokens", 200, "token")),
            max_jobs=80, max_concurrency=1))
    scripted = _ScriptedClosedLoop(adapter, task="regression")
    for name in ("config_proposal", "source_proposal", "composition_proposal"):
        proposal = getattr(scripted, name)
        (parameter,) = proposal.proposed_search_space
        setattr(scripted, name, replace(proposal,
            proposed_search_space=(replace(parameter, low=1.25, high=1.65),),
            estimated_training_cost=ResourceProfile(cpu_hours=0.0001, wall_time_seconds=0.1,
                                                    cpu_count=1, accelerator_count=0),
            hypothesis="Fitted affine residuals can improve through initialization and applied loss-gradient scaling.",
            content_hash=""))
    provider = _RecordedLoopProvider(scripted, adapter)
    gate = FeasibilityGateRunner(problem, adapter, policy=GatePolicy(command_timeout_seconds=3,
        focused_test_commands=((sys.executable, "-c", "from pathlib import Path; compile(Path('tiny_regression/core.py').read_text(), 'core.py', 'exec')"),)))
    result = DiscoveryController(problem, adapter, ResearchEngine(provider), root / "run",
        evidence=(_evidence("regression"), _source_evidence("regression", adapter)),
        config=DiscoveryLoopConfig(max_generations=2, proposals_per_generation=2,
            # Composition only; the follow-up reserve is off so the recorded
            # schedule stays the same whatever the measurements turn out to be.
            generation_allocation=GenerationAllocation(0, 0, 1, 0, 0), micro_hpo_trials=2,
            micro_hpo_gpu_hours_per_recipe=0.01, full_hpo_trials=2,
            full_hpo_seed_from_screening=True, max_portfolio_size=2,
            max_compositions=1, plateau_generations=3, verify_baseline=True,
            confirmation_enabled=True,
            final_evaluation_enabled=True, inner_optimizer="bayesian",
            phase_estimates={
                **{phase: {"llm_calls": 0.0, "llm_tokens": 0.0}
                   for phase in BudgetManager.STANDARD_PHASES},
                "llm_research": {"cpu_hours": 0.0, "llm_calls": 1.0, "llm_tokens": 5.0},
                "static_checks": {"cpu_hours": 0.0, "llm_calls": 0.0, "llm_tokens": 0.0}}),
        gate_runner=gate, trial_evaluator=CommandRecipeTrialEvaluator(adapter, timeout_seconds=3),
        phase_evaluator=CommandRecipePhaseEvaluator(adapter, problem=problem, timeout_seconds=3))
    assert result.problem.canonical_fingerprint == result.phase_evaluator.problem.canonical_fingerprint
    return result, provider
