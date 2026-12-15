# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one validation scenario with the stock Discovery engine and controller.

Everything is the stock pipeline: the typed research engine with its real
prompts, independent critique, the compiler, the feasibility gates, micro-HPO,
portfolio selection, full HPO and seeded confirmation, on real training. The
only substitution is the transport of research calls: a mailbox provider, so
that research agents who are told nothing about the scenario can answer each
role request through files.

The scenario's operator-only material (its data generator) is never exposed:
research roles receive the named trainer source files, the operator's data
card and the measured baseline, exactly as an operator would supply them.

Usage::

    python run_scenario.py --scenario collection_sites --workspace RUN_DIR

Use a fresh workspace. Answer the requests that appear in RUN_DIR/mailbox with
``python -m tao_automl.discovery.research_mailbox``.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from tao_automl.discovery.adapter import CommandTrainerAdapter
from tao_automl.discovery.controller import DiscoveryController, DiscoveryLoopConfig
from tao_automl.discovery.evidence import (
    EvidenceKind,
    EvidenceQuery,
    EvidenceRecord,
    EvidenceView,
    RepositoryEvidenceProvider,
)
from tao_automl.discovery.gates import FeasibilityGateRunner, GatePolicy
from tao_automl.discovery.hpo_bridge import (
    CommandRecipePhaseEvaluator,
    CommandRecipeTrialEvaluator,
)
from tao_automl.discovery.research import ResearchEngine
from tao_automl.discovery.research_mailbox import MailboxResearchProvider
from tao_automl.discovery.schema import (
    BudgetEnvelope,
    BudgetValue,
    ConfirmationAggregation,
    ConfirmationDecisionPolicy,
    DatasetSpec,
    EvaluatorSpec,
    FinalTestPolicy,
    HardwareLimits,
    MaturityLevel,
    MetricDirection,
    MetricSpec,
    ProblemSpec,
    RepositorySpec,
    SplitPurpose,
    SplitSpec,
    TrainerAdapterSpec,
    TrainerIdentitySpec,
    TrainingConstraints,
    ValidationPolicy,
    canonical_hash,
    canonical_json,
)


ROOT = Path(__file__).resolve().parent.parent
SPLITS = (
    ("train", SplitPurpose.TRAIN),
    ("exploration", SplitPurpose.EXPLORATION_VALIDATION),
    ("confirmation", SplitPurpose.CONFIRMATION_VALIDATION),
    ("final_test", SplitPurpose.FINAL_TEST),
)


def load_scenario(name: str):
    """Import ``scenarios/<name>/scenario.py``; it holds the operator's declarations."""
    path = ROOT / "scenarios" / name / "scenario.py"
    spec = importlib.util.spec_from_file_location(f"scenario_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_adapter(scenario, source_root: Path) -> CommandTrainerAdapter:
    """Operator contract: CPU-only commands and an independently pinned harness."""
    python = sys.executable
    common = ["--config", "{config}", "--output", "{output_dir}"]
    declared = {
        "adapter_id": f"{scenario.NAME}-command-v1",
        "source_root": str(source_root),
        "source_revision": "sha256:" + "0" * 64,
        "base_config": "base_config.json",
        "train_command": {"argv": [python, "cli.py", "train", *common, "--seed", "{seed}", "--phase", "{phase}"]},
        "evaluation_command": {"argv": [python, "cli.py", "evaluate", *common, "--checkpoint", "{checkpoint}",
                                         "--split", "{split_name}"]},
        "smoke_command": {"argv": [python, "trusted_harness.py", "--source", "{source_root}", *common]},
        "trusted_feasibility_harness": {
            "entrypoint": "trusted_harness.py",
            "files": {"trusted_harness.py": hashlib.sha256(
                (source_root / "trusted_harness.py").read_bytes()).hexdigest()},
            "command": {"argv": [python, "{trusted_harness}", "--source", "{source_root}", *common]},
        },
        "metric_parser": {
            "source": "stdout",
            "format": "json",
            "metric_paths": {name: f"metrics.{name}" for name in scenario.METRICS},
            "required_metrics": list(scenario.METRICS),
            "slice_metrics_path": "slices",
            "learning_curve_path": "curves",
            "learning_curve_step_path": "epoch",
            "learning_curve_metric_paths": {scenario.PRIMARY_METRIC: f"metrics.{scenario.PRIMARY_METRIC}"},
            "learning_curve_wall_time_path": "seconds",
            "resource_paths": {key: "resources." + key for key in (
                "peak_cpu_memory_bytes", "throughput_per_second", "inference_latency_ms",
                "inference_memory_bytes", "accelerator_count", "cpu_count",
            )},
        },
        "checkpoint_policy": {
            "best_patterns": ["best/model.json"],
            "latest_patterns": ["latest/state.json"],
            "resume_argv": ["--resume", "{checkpoint}"],
            "metadata_filename": "metadata.json",
            "model_fingerprint_config_path": "model.fingerprint",
        },
        "schema_paths": ["base_config.json", "public_hpo_schema.json"],
        "immutable_config_fields": list(scenario.IMMUTABLE_CONFIG_FIELDS),
        "dataset_fingerprint_inputs": {name: [f"data/{name}.csv"] for name, _ in SPLITS},
        "relevant_source_files": scenario.RELEVANT_SOURCE_FILES,
        "model_identity": scenario.MODEL_IDENTITY,
        "model_fingerprint": scenario.MODEL_FINGERPRINT,
        "training_budget_config_paths": {"max_epochs": "optimization.epochs"},
        "config_field_bindings": scenario.CONFIG_FIELD_BINDINGS,
        "recipe_config_extension_points": scenario.RECIPE_CONFIG_EXTENSION_POINTS,
        "default_resource_profile": scenario.DEFAULT_RESOURCE_PROFILE,
    }
    spec = TrainerAdapterSpec.from_dict(declared)
    provisional = CommandTrainerAdapter(spec)
    result = CommandTrainerAdapter(
        replace(spec, source_revision="sha256:" + provisional.source_manifest_hash())
    )
    result.verify_source_revision()
    return result


def build_problem(scenario, trainer: CommandTrainerAdapter) -> ProblemSpec:
    fingerprints = trainer.dataset_split_fingerprints()
    splits = tuple(
        SplitSpec(name, purpose, f"{scenario.NAME}-{name}", fingerprints[name], location=str(trainer.source_root))
        for name, purpose in SPLITS
    )
    direction = MetricDirection.MAXIMIZE
    result = ProblemSpec(
        problem_id=scenario.PROBLEM_ID,
        task_description=scenario.TASK_DESCRIPTION,
        modalities=scenario.MODALITIES,
        trainer=TrainerIdentitySpec(model=scenario.MODEL_IDENTITY, trainer=scenario.TRAINER_IDENTITY),
        repository=RepositorySpec(source_root=str(trainer.source_root), revision=trainer.source_revision),
        base_configuration=trainer.spec.base_config,
        primary_metric=MetricSpec(
            scenario.PRIMARY_METRIC, direction,
            evaluator_key=f"metrics.{scenario.PRIMARY_METRIC}",
            definition=scenario.METRICS[scenario.PRIMARY_METRIC],
        ),
        secondary_metrics=tuple(
            MetricSpec(name, direction, evaluator_key=f"metrics.{name}", definition=definition)
            for name, definition in scenario.METRICS.items() if name != scenario.PRIMARY_METRIC
        ),
        dataset=DatasetSpec(
            identity=scenario.DATASET_IDENTITY,
            fingerprint=canonical_hash(fingerprints),
            splits=splits,
            modalities=scenario.MODALITIES,
            label_contract=scenario.LABEL_CONTRACT,
        ),
        evaluator=EvaluatorSpec(
            identity=scenario.EVALUATOR_IDENTITY,
            fingerprint=trainer.evaluator_fingerprint(),
            semantics=scenario.EVALUATOR_SEMANTICS,
        ),
        validation_policy=ValidationPolicy(
            ("exploration",), ("confirmation",),
            finalist_seeds=(3, 7, 11, 17, 23),
            confirmation_aggregation=ConfirmationAggregation.ARITHMETIC_MEAN,
            matched_baseline_confirmation=True,
            confirmation_decision_policy=ConfirmationDecisionPolicy(
                minimum_primary_improvement=scenario.MINIMUM_IMPROVEMENT,
                secondary_max_regression={
                    name: 0.0 for name in scenario.METRICS if name != scenario.PRIMARY_METRIC
                },
                comparison_family_size=3,
            ),
        ),
        final_test_policy=FinalTestPolicy(("final_test",)),
        global_compute_budget=BudgetEnvelope(
            limits=(BudgetValue("cpu_hours", scenario.CPU_HOUR_BUDGET, "CPU-hour"),),
            max_jobs=scenario.MAX_JOBS,
            max_concurrency=1,
        ),
        hardware_limits=HardwareLimits(accelerator_count=0, cpu_count=1, cpu_memory_bytes=256 * 1024 * 1024),
        comparison_protocol=scenario.COMPARISON_PROTOCOL,
        maximum_maturity_level=MaturityLevel.ISOLATED_SOURCE_PATCH,
        training_constraints=TrainingConstraints(
            max_epochs=scenario.MAX_EPOCHS, immutable_config_fields=("optimization.epochs",)
        ),
    )
    result.assert_executable()
    return result


def build_evidence(scenario, trainer: CommandTrainerAdapter) -> tuple[EvidenceRecord, ...]:
    """What an operator hands the research roles: source files and a data card."""
    source = RepositoryEvidenceProvider(
        trainer,
        include_patterns=tuple(scenario.VISIBLE_SOURCE_FILES),
        license="Apache-2.0",
        max_records=len(scenario.VISIBLE_SOURCE_FILES),
    ).collect(EvidenceQuery(
        problem_fingerprint=scenario.PROBLEM_ID,
        view=EvidenceView.DIAGNOSIS,
        allowed_kinds=(EvidenceKind.REPOSITORY_SOURCE,),
        consumer_role="operator_evidence",
    ))
    if len(source) != len(scenario.VISIBLE_SOURCE_FILES):
        raise ValueError("a declared visible source file was not collected as evidence")
    configuration = tuple(
        EvidenceRecord(
            record_id=f"{scenario.NAME}-{name.replace('.', '-').replace('_', '-')}",
            kind=EvidenceKind(kind),
            title=name,
            location=f"operator://{scenario.NAME}/{name}",
            excerpt=json.dumps(
                {
                    section: value
                    for section, value in json.loads(
                        (trainer.source_root / name).read_text(encoding="utf-8")
                    ).items()
                    if sections is None or section in sections
                },
                indent=2,
            ),
            relevance="The trainer's current configuration values and its publicly searchable range.",
            revision_or_commit=trainer.source_revision,
            reuse_information="Operator-supplied trainer configuration file.",
        )
        for name, (kind, sections) in getattr(scenario, "VISIBLE_CONFIG_FILES", {}).items()
    )
    documents = tuple(
        EvidenceRecord(
            record_id=f"{scenario.NAME}-{identity}",
            kind=EvidenceKind.USER_DOCUMENT,
            title=document["title"],
            location=f"operator://{scenario.NAME}/{identity}",
            excerpt=document["text"],
            structured_finding=document.get("structured", {}),
            relevance=document["relevance"],
            reuse_information="Operator-authored description supplied with the problem.",
            split_purposes=(SplitPurpose.TRAIN, SplitPurpose.EXPLORATION_VALIDATION),
        )
        for identity, document in scenario.OPERATOR_DOCUMENTS.items()
    )
    return (*source, *configuration, *documents)


def build_controller(scenario, workspace: Path, *, mailbox: Path | None = None, provider=None,
                     loop_overrides=None, concurrent_recipes: int = 1):
    """Assemble the stock controller; research goes to ``provider`` or to a mailbox."""
    trainer = build_adapter(scenario, (ROOT / "scenarios" / scenario.NAME / "trainer").resolve())
    problem = build_problem(scenario, trainer)
    evidence = build_evidence(scenario, trainer)
    engine_holder: list[ResearchEngine] = []

    def last_validation_error() -> str | None:
        records = engine_holder[0].audit_records if engine_holder else ()
        return records[-1].validation_error if records else None

    if provider is None:
        if mailbox is None:
            raise ValueError("a research provider or a mailbox folder is required")
        provider = MailboxResearchProvider(mailbox, validation_error_source=last_validation_error)
    engine = ResearchEngine(provider, validation_retries=2)
    engine_holder.append(engine)
    loop = dict(scenario.LOOP)
    loop.update(loop_overrides or {})
    controller = DiscoveryController(
        problem, trainer, engine, workspace,
        evidence=evidence,
        config=DiscoveryLoopConfig(
            phase_estimates={"llm_research": {"cpu_hours": 0}, "static_checks": {"cpu_hours": 0}},
            **loop,
        ),
        gate_runner=FeasibilityGateRunner(
            problem, trainer,
            policy=GatePolicy(
                command_timeout_seconds=scenario.COMMAND_TIMEOUT_SECONDS,
                allowed_inherited_environment=(),
                focused_test_commands=(tuple(scenario.focused_test_command(sys.executable)),),
            ),
        ),
        trial_evaluator=CommandRecipeTrialEvaluator(trainer, timeout_seconds=scenario.COMMAND_TIMEOUT_SECONDS),
        phase_evaluator=CommandRecipePhaseEvaluator(trainer, timeout_seconds=scenario.COMMAND_TIMEOUT_SECONDS),
        **({"recipe_execution_policy": {"version": 1, "max_concurrent_recipes": concurrent_recipes}}
           if concurrent_recipes > 1 else {}),
    )
    return controller, engine


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--max-generations", type=int)
    arguments = parser.parse_args()
    if arguments.workspace.exists():
        parser.error("use a fresh workspace; a validation run is never silently resumed")
    arguments.workspace.mkdir(parents=True)
    scenario = load_scenario(arguments.scenario)
    overrides = {}
    if arguments.max_generations is not None:
        overrides["max_generations"] = arguments.max_generations
    controller, engine = build_controller(
        scenario, arguments.workspace / "run", mailbox=arguments.workspace / "mailbox",
        loop_overrides=overrides,
    )
    summary = controller.execute()
    report = {
        "scenario": scenario.NAME,
        "research_protocol_version": ResearchEngine.DURABLE_RESEARCH_PROTOCOL_VERSION,
        "summary": json.loads(canonical_json(summary)),
        "research_calls": len(engine.audit_records),
    }
    (arguments.workspace / "summary.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
