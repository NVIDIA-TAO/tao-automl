# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recorded research, genuine learned classification and stock Discovery execution.

This is an offline integration example, not a live-LLM or generalization claim.
Only proposal content is recorded; all gates, training and metrics are executed.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import difflib
import hashlib
from pathlib import Path
import sys

from tao_automl.discovery.adapter import CommandTrainerAdapter
from tao_automl.discovery.controller import DiscoveryController, DiscoveryLoopConfig
from tao_automl.discovery.evidence import (
    EvidenceKind,
    EvidenceQuery,
    EvidenceView,
    RepositoryEvidenceProvider,
)
from tao_automl.discovery.gates import FeasibilityGateRunner, GatePolicy
from tao_automl.discovery.hpo_bridge import (
    CommandRecipePhaseEvaluator,
    CommandRecipeTrialEvaluator,
)
from tao_automl.discovery.research import ResearchGeneration
from tao_automl.discovery.schema import (
    BudgetEnvelope,
    BudgetValue,
    CheckpointShapeEffect,
    ConfigMutation,
    ConfigMutationKind,
    ConfirmationAggregation,
    DatasetSpec,
    EvaluatorSpec,
    ExperimentPlan,
    FinalTestPolicy,
    HardwareLimits,
    ImplementationKind,
    MaturityLevel,
    MetricDirection,
    MetricSpec,
    ParameterKind,
    ProblemSpec,
    RepositorySpec,
    ResearchProposal,
    ResourceProfile,
    RiskLevel,
    SearchParameter,
    SourcePatchOperation,
    SplitPurpose,
    SplitSpec,
    TrainerAdapterSpec,
    TrainerIdentitySpec,
    TrainingConstraints,
    ValidationPolicy,
    ConfirmationDecisionPolicy,
    canonical_hash,
    canonical_json,
)


ROOT = Path(__file__).resolve().parent


def adapter(source_root: Path | None = None) -> CommandTrainerAdapter:
    """Operator contract: CPU-only commands and independently pinned harness."""
    source = (source_root or ROOT / "trainer").resolve()
    python = sys.executable
    common = ["--config", "{config}", "--output", "{output_dir}"]
    declared = {
        "adapter_id": "learned-classification-command-v1",
        "source_root": str(source),
        "source_revision": "sha256:" + "0" * 64,
        "base_config": "base_config.json",
        "train_command": {
            "argv": [
                python,
                "cli.py",
                "train",
                *common,
                "--seed",
                "{seed}",
                "--phase",
                "{phase}",
            ]
        },
        "evaluation_command": {
            "argv": [
                python,
                "cli.py",
                "evaluate",
                *common,
                "--checkpoint",
                "{checkpoint}",
                "--split",
                "{split_name}",
            ]
        },
        "smoke_command": {
            "argv": [python, "trusted_harness.py", "--source", "{source_root}", *common]
        },
        "trusted_feasibility_harness": {
            "entrypoint": "trusted_harness.py",
            "files": {
                "trusted_harness.py": hashlib.sha256(
                    (source / "trusted_harness.py").read_bytes()
                ).hexdigest()
            },
            "command": {
                "argv": [
                    python,
                    "{trusted_harness}",
                    "--source",
                    "{source_root}",
                    *common,
                ]
            },
        },
        "metric_parser": {
            "source": "stdout",
            "format": "json",
            "metric_paths": {
                "accuracy": "metrics.accuracy",
                "balanced_accuracy": "metrics.balanced_accuracy",
            },
            "required_metrics": ["accuracy", "balanced_accuracy"],
            "slice_metrics_path": "slices",
            "learning_curve_path": "curves",
            "learning_curve_step_path": "epoch",
            "learning_curve_metric_paths": {"accuracy": "metrics.accuracy"},
            "learning_curve_wall_time_path": "seconds",
            "resource_paths": {
                key: "resources." + key
                for key in (
                    "peak_cpu_memory_bytes",
                    "throughput_per_second",
                    "inference_latency_ms",
                    "inference_memory_bytes",
                    "accelerator_count",
                    "cpu_count",
                )
            },
        },
        "checkpoint_policy": {
            "best_patterns": ["best/model.json"],
            "latest_patterns": ["latest/state.json"],
            "resume_argv": ["--resume", "{checkpoint}"],
            "metadata_filename": "metadata.json",
            "model_fingerprint_config_path": "model.fingerprint",
        },
        "schema_paths": ["base_config.json", "public_hpo_schema.json"],
        "immutable_config_fields": ["model.kind", "data.final_test"],
        "dataset_fingerprint_inputs": {
            name: [f"data/{name}.csv"]
            for name in ("train", "exploration", "confirmation", "final_test")
        },
        "relevant_source_files": {
            "model": ["model.py"],
            "loss": ["objective.py"],
            "optimizer": ["training.py"],
            "scheduler": ["training.py"],
            "checkpointing": ["training.py"],
            "data": ["evaluator.py"],
            "evaluation": ["evaluator.py", "cli.py"],
        },
        "model_identity": "learned-logistic",
        "model_fingerprint": "learned-logistic-v1",
        "training_budget_config_paths": {"max_epochs": "optimization.epochs"},
        "config_field_bindings": [
            {
                "path_pattern": "optimization." + name,
                "changed_surfaces": [surface],
                "checkpoint_shape_effect": "preserves",
                "public_hpo_exposed": name == "learning_rate",
            }
            for name, surface in (
                ("learning_rate", "optimizer"),
                ("momentum", "optimizer"),
                ("batch_size", "optimizer"),
                ("epochs", "scheduler"),
            )
        ]
        + [
            {
                "path_pattern": "model.fingerprint",
                "changed_surfaces": ["model", "checkpointing"],
                "checkpoint_shape_effect": "unknown",
                "public_hpo_exposed": False,
            }
        ],
        "default_resource_profile": {
            "cpu_hours": 10 / 3600,
            "wall_time_seconds": 10,
            "peak_cpu_memory_bytes": 128 * 1024 * 1024,
            "accelerator_count": 0,
            "cpu_count": 1,
        },
    }
    spec = TrainerAdapterSpec.from_dict(declared)
    provisional = CommandTrainerAdapter(spec)
    result = CommandTrainerAdapter(
        replace(spec, source_revision="sha256:" + provisional.source_manifest_hash())
    )
    result.verify_source_revision()
    return result


def problem(trainer: CommandTrainerAdapter) -> ProblemSpec:
    fingerprints = trainer.dataset_split_fingerprints()
    purposes = (
        SplitPurpose.TRAIN,
        SplitPurpose.EXPLORATION_VALIDATION,
        SplitPurpose.CONFIRMATION_VALIDATION,
        SplitPurpose.FINAL_TEST,
    )
    splits = tuple(
        SplitSpec(
            name,
            purpose,
            "learned-binary-" + name,
            fingerprints[name],
            location=str(trainer.source_root),
        )
        for name, purpose in zip(
            ("train", "exploration", "confirmation", "final_test"), purposes
        )
    )
    result = ProblemSpec(
        problem_id="learned-classification-recorded-v1",
        task_description="Train binary classifiers and compare measured accuracy using fixed split contracts.",
        modalities=("tabular-classification",),
        trainer=TrainerIdentitySpec(
            model="learned-logistic", trainer="stdlib-minibatch-gradient"
        ),
        repository=RepositorySpec(
            source_root=str(trainer.source_root), revision=trainer.source_revision
        ),
        base_configuration=trainer.spec.base_config,
        primary_metric=MetricSpec(
            "accuracy",
            MetricDirection.MAXIMIZE,
            evaluator_key="metrics.accuracy",
            definition="Fraction of actual checkpoint predictions equal to binary labels.",
        ),
        secondary_metrics=(
            MetricSpec(
                "balanced_accuracy",
                MetricDirection.MAXIMIZE,
                evaluator_key="metrics.balanced_accuracy",
                definition="Mean of per-class recall.",
            ),
        ),
        dataset=DatasetSpec(
            identity="fixed-nonlinear-binary-v1",
            fingerprint=canonical_hash(fingerprints),
            splits=splits,
            modalities=("tabular-classification",),
            label_contract="Fixed binary labels; only the train split updates weights.",
        ),
        evaluator=EvaluatorSpec(
            identity="binary-accuracy-v1",
            fingerprint=trainer.evaluator_fingerprint(),
            semantics="Fixed threshold on learned checkpoint logits; never fit during evaluation.",
        ),
        validation_policy=ValidationPolicy(
            ("exploration",),
            ("confirmation",),
            finalist_seeds=(3, 7, 11, 17, 23),
            confirmation_aggregation=ConfirmationAggregation.ARITHMETIC_MEAN,
            matched_baseline_confirmation=True,
            confirmation_decision_policy=ConfirmationDecisionPolicy(
                minimum_primary_improvement=0.01,
                secondary_max_regression={"balanced_accuracy": 0.0},
                comparison_family_size=3,
            ),
        ),
        final_test_policy=FinalTestPolicy(("final_test",)),
        global_compute_budget=BudgetEnvelope(
            limits=(BudgetValue("cpu_hours", 0.5, "CPU-hour"),),
            max_jobs=128,
            max_concurrency=1,
        ),
        hardware_limits=HardwareLimits(
            accelerator_count=0, cpu_count=1, cpu_memory_bytes=128 * 1024 * 1024
        ),
        comparison_protocol="Identical immutable evaluator, splits, full 12-epoch horizon and matched confirmation seeds.",
        maximum_maturity_level=MaturityLevel.ISOLATED_SOURCE_PATCH,
        training_constraints=TrainingConstraints(
            max_epochs=12, immutable_config_fields=("optimization.epochs",)
        ),
    )
    result.assert_executable()
    return result


def source_evidence(trainer):
    return RepositoryEvidenceProvider(
        trainer,
        include_patterns=("model.py", "training.py"),
        license="Apache-2.0",
        max_records=2,
    ).collect(
        EvidenceQuery(
            problem_fingerprint="learned-classification-recorded-v1",
            view=EvidenceView.DIAGNOSIS,
            allowed_kinds=(EvidenceKind.REPOSITORY_SOURCE,),
            consumer_role="recorded_example",
        )
    )


def recipe(trainer, evidence, kind, generation):
    """Typed recorded hypotheses. These do not contain expected measured scores."""
    maturity = {
        "config": MaturityLevel.DECLARED_PARAMETER,
        "capability": MaturityLevel.EXISTING_CAPABILITY,
        "source": MaturityLevel.ISOLATED_SOURCE_PATCH,
    }[kind]
    implementation = {
        "config": ImplementationKind.CONFIG_ONLY,
        "capability": ImplementationKind.EXISTING_BUT_UNEXPOSED_CAPABILITY,
        "source": ImplementationKind.ISOLATED_SOURCE_PATCH,
    }[kind]
    change = ConfigMutation(
        ("optimization", "momentum" if kind == "capability" else "learning_rate"),
        ConfigMutationKind.SET,
        0.6 if kind == "capability" else 0.12,
    )
    parameter = SearchParameter(
        name="optimization.learning_rate",
        kind=ParameterKind.FLOAT,
        low=0.03,
        high=0.25,
        description="Step size for actual minibatch gradient updates.",
        checkpoint_shape_effect=CheckpointShapeEffect.PRESERVES,
    )
    patches = ()
    shape = CheckpointShapeEffect.PRESERVES
    surfaces = ("optimizer",)
    behavior = (
        "Set momentum to 0.6 in the existing velocity update."
        if kind == "capability"
        else "Set learning rate to 0.12."
    )
    if kind == "source":
        path = trainer.source_root / "model.py"
        raw = path.read_text(encoding="utf-8")
        old = "return [1.0, float(value)]"
        if raw.count(old) != 1:
            raise ValueError("recorded patch preimage differs")
        after = raw.replace(old, "return [1.0, float(value), float(value) ** 2]")
        patches = (
            SourcePatchOperation(
                "model.py",
                "".join(
                    difflib.unified_diff(
                        raw.splitlines(keepends=True),
                        after.splitlines(keepends=True),
                        fromfile="a/model.py",
                        tofile="b/model.py",
                    )
                ),
                expected_sha256=hashlib.sha256(raw.encode()).hexdigest(),
            ),
        )
        surfaces = ("model", "optimizer")
        shape = CheckpointShapeEffect.CHANGES
        behavior = "Add one trainable quadratic feature coordinate; retain the fixed metric and learn all weights."
    proposal = ResearchProposal(
        proposal_id="recorded-" + kind,
        generation_number=generation,
        title="Recorded " + kind + " hypothesis",
        mechanism_category="learned_model_or_update",
        hypothesis="A bounded change may improve measured held-out accuracy.",
        baseline_observation="Use the controller's measured baseline and committed same-run evidence, without promised improvement.",
        expected_metric_or_slice_effect="Measure accuracy and per-class recall, without a predeclared outcome.",
        evidence_references=tuple(record.record_id for record in evidence),
        implementation_kind=implementation,
        maturity_level=maturity,
        implementation_plan=behavior,
        configuration_changes=(change,),
        source_changes=patches,
        new_files=(),
        dependency_changes=(),
        files_or_modules_affected=("model.py",) if patches else ("training.py",),
        proposed_search_space=(parameter,),
        smoke_test_plan="Finite differences, real updates, full-state resume and evaluator parity.",
        compatibility_tags=(),
        incompatibility_tags=(),
        checkpoint_compatibility=(
            "New shape requires fresh model initialization."
            if patches
            else "Shape unchanged."
        ),
        estimated_training_cost=trainer.spec.default_resource_profile,
        estimated_inference_cost=ResourceProfile(),
        deployment_impact="One extra feature for the source hypothesis; otherwise unchanged forward map.",
        risk=RiskLevel.LOW,
        confidence=0.5,
        success_measurement="Compare actual accuracy against the seeded baseline.",
        likely_failure_modes=("Measured accuracy may not improve.",),
        why_metric_should_change="Training changes checkpoint weights or representable decision functions.",
        exact_behavior_change=behavior,
        changed_surfaces=surfaces,
        checkpoint_shape_effect=shape,
    )
    plan = ExperimentPlan(
        plan_id="recorded-" + kind + "-plan",
        proposal_id=proposal.proposal_id,
        base_source_revision=trainer.source_revision,
        maturity_level=maturity,
        implementation_kind=implementation,
        configuration_mutations=(change,),
        source_patch_operations=patches,
        new_source_files=(),
        dependency_changes=(),
        test_additions=(),
        training_intention="Run real minibatch training.",
        evaluation_intention="Evaluate the learned checkpoint using the immutable metric.",
        recipe_search_space=(parameter,),
        expected_resource_changes=ResourceProfile(),
        changed_surfaces=surfaces,
        checkpoint_shape_effect=shape,
    )
    return proposal, plan


class RecordedResearch:
    """Explicit offline test double; later wave requires genuine measured feedback."""

    audit_records = ()

    def __init__(self, trainer, evidence):
        self.first = tuple(
            recipe(trainer, evidence, name, 0) for name in ("config", "capability")
        )
        self.second = (recipe(trainer, evidence, "source", 1),)
        self.packets = []

    @staticmethod
    def generation(number, pairs):
        return ResearchGeneration(
            generation_number=number,
            proposals=tuple(pair[0] for pair in pairs),
            plans=tuple(pair[1] for pair in pairs),
            rejected_proposals=(),
            findings=(),
            critiques=(),
            proposal_categories={},
            allocation_counts={},
            audit_request_ids=(),
        )

    def run_initial_generation(self, *_args, **_kwargs):
        return self.generation(0, self.first)

    def run_next_generation(self, _problem, _adapter, packet, **_kwargs):
        if (
            packet.generation_number != 0
            or not packet.experiment_results
            or not packet.overall_metrics
        ):
            raise ValueError(
                "second recorded generation requires committed measured feedback"
            )
        self.packets.append(packet)
        return self.generation(1, self.second)


def controller(workspace: Path, *, recipe_execution_policy=None, job_allowance_policy=None,
               compute_allowance_policy=None):
    trainer = adapter()
    task = problem(trainer)
    evidence = source_evidence(trainer)
    research = RecordedResearch(trainer, evidence)
    # Fixed operator source-only test, never an LLM-provided shell command.
    focused = (
        sys.executable,
        "-c",
        "import model, objective; assert len(model.features(0.5)) >= 2; "
        "loss, derivative = objective.loss_and_gradient(0.2, 1); assert loss > 0 and derivative < 0",
    )
    result = DiscoveryController(
        task,
        trainer,
        research,
        workspace,
        evidence=evidence,
        recipe_execution_policy=recipe_execution_policy,
        job_allowance_policy=job_allowance_policy,
        compute_allowance_policy=compute_allowance_policy,
        config=DiscoveryLoopConfig(
            max_generations=2,
            proposals_per_generation=2,
            micro_hpo_trials=2,
            # Historic field name; the stock controller normalizes this to CPU-hours here.
            micro_hpo_gpu_hours_per_recipe=0.02,
            full_hpo_trials=2,
            full_hpo_seed_from_screening=True,
            max_portfolio_size=3,
            max_compositions=0,
            plateau_generations=3,
            inner_optimizer="bayesian",
            verify_baseline=True,
            confirmation_enabled=True,
            final_evaluation_enabled=False,
            deterministic_seed=20260919,
            phase_estimates={
                "llm_research": {"cpu_hours": 0},
                "static_checks": {"cpu_hours": 0},
            },
        ),
        gate_runner=FeasibilityGateRunner(
            task,
            trainer,
            policy=GatePolicy(
                command_timeout_seconds=10,
                allowed_inherited_environment=(),
                focused_test_commands=(focused,),
            ),
        ),
        trial_evaluator=CommandRecipeTrialEvaluator(trainer, timeout_seconds=10),
        phase_evaluator=CommandRecipePhaseEvaluator(trainer, timeout_seconds=10),
    )
    return result, research


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    if args.workspace.exists():
        parser.error(
            "use a fresh workspace; this demonstration does not silently resume"
        )
    run, research = controller(args.workspace)
    summary = run.execute()
    print(
        canonical_json(
            {
                "kind": "recorded-research-real-learning",
                "summary": summary,
                "measured_feedback_packets": len(research.packets),
            }
        )
    )


if __name__ == "__main__":
    main()
