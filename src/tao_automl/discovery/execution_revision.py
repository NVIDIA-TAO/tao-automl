# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit operator revisions of physical execution, not optimizer history.

A logical recipe and its recommendations remain immutable. A revised execution
has a separately compiled bundle, adapter, gates, output namespace and result
provenance. This module never generates shell commands or migrates checkpoint
internals. Trainer-specific checkpoint transitions belong to trusted adapters.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
import re
from typing import Any, Mapping

from .compiler import apply_config_mutations
from .execution_repair import ExecutionRepairApproval
from .evaluation_config_repair import TrainingFieldOmission
from .hpo_bridge import HPOBridgeError, _materialize_trial_model_identity, merge_recommendation
from .schema import ConfigMutation, RecipeBundle, SchemaValidationError, StrictSchema, canonical_hash
from .secure_io import ensure_directory_nofollow

REVISION_EVIDENCE = "operator_execution_revision_sha256"
CONFIG_EVIDENCE = "effective_configuration_sha256"
BUNDLE_EVIDENCE = "effective_recipe_bundle_sha256"


def _digest(value, name):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise SchemaValidationError(f"execution revision {name} requires an exact SHA-256")


def _value(config, path):
    current = config
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise HPOBridgeError(f"logical recommendation lacks {path}")
        current = current[part]
    return current


@dataclass(frozen=True, slots=True)
class ExecutionRevisionRoute(StrictSchema):
    """Exact original/revised recipes and reviewed non-search configuration delta."""

    original: RecipeBundle
    revised: RecipeBundle
    configuration_mutations: tuple[ConfigMutation, ...]
    adapter_fingerprint: str
    verification_record_hash: str

    def __post_init__(self):
        """Validate the isolated recipe delta and verification identities."""
        for name in ("adapter_fingerprint", "verification_record_hash"):
            _digest(getattr(self, name), name)
        self.validate_bundles(self.original, self.revised, self.configuration_mutations)

    @staticmethod
    def validate_bundles(left, right, configuration_mutations):
        """Validate the operator delta before paid gates have produced a receipt."""
        if (left.recipe_id == right.recipe_id or left.content_hash == right.content_hash
                or Path(left.isolated_source_path).resolve() == Path(right.isolated_source_path).resolve()):
            raise SchemaValidationError("execution revision requires a separately compiled isolated recipe")
        for name in ("dataset_contract", "evaluator_contract", "recipe_search_space", "dependency_identity",
                     "checkpoint_shape_effect", "disabled_final_test_policy", "scientific_qualification"):
            if getattr(left, name) != getattr(right, name):
                raise SchemaValidationError(f"execution revision cannot change {name}")
        if (left.checkpoint_policy.selection_checkpoint_role != right.checkpoint_policy.selection_checkpoint_role
                or left.checkpoint_policy.required_resume_state != right.checkpoint_policy.required_resume_state):
            raise SchemaValidationError("execution revision cannot weaken selection or resume state semantics")
        # The original scientific search stays intact. Execution amendments may
        # not override an optimizer-owned parameter, including a parent object.
        for mutation in configuration_mutations:
            changed = ".".join(mutation.path)
            for parameter in left.recipe_search_space:
                if (changed == parameter.name or changed.startswith(parameter.name + ".")
                        or parameter.name.startswith(changed + ".")):
                    raise SchemaValidationError("execution revision overlaps an HPO parameter")
        expected = apply_config_mutations(left.resolved_base_config, configuration_mutations)
        fingerprint_path = left.checkpoint_policy.model_fingerprint_config_path
        if fingerprint_path != right.checkpoint_policy.model_fingerprint_config_path:
            raise SchemaValidationError("execution revision changed model identity field semantics")
        if fingerprint_path:
            expected = merge_recommendation(expected, {fingerprint_path: right.resulting_model_fingerprint})
        if canonical_hash(expected) != canonical_hash(right.resolved_base_config):
            raise SchemaValidationError("revised recipe configuration differs from the explicit operator delta")

    def materialize(self, bundle: RecipeBundle, config: Mapping[str, Any], revision: str):
        """Keep the logical HPO root and vary only its physical output subspace."""
        normalized = replace(bundle, output_root=self.original.output_root, content_hash="")
        if normalized != self.original:
            raise HPOBridgeError("execution revision received a changed original recipe")
        recommendation = {parameter.name: _value(config, parameter.name)
                          for parameter in self.original.recipe_search_space}
        original, _ = _materialize_trial_model_identity(
            self.original, merge_recommendation(self.original.resolved_base_config, recommendation))
        materialized, _ = _materialize_trial_model_identity(self.original, config)
        if canonical_hash(original) != canonical_hash(materialized):
            raise HPOBridgeError("logical recommendation changed non-search configuration")
        effective, _ = _materialize_trial_model_identity(
            self.revised, merge_recommendation(self.revised.resolved_base_config, recommendation))
        physical = replace(self.revised,
                           output_root=str(Path(bundle.output_root) / "execution-revisions" / revision), content_hash="")
        return physical, effective

    def authenticate_trial(self, trial, revision):
        """Verify measured execution provenance without inventing a metric."""
        _, effective = self.materialize(self.original, trial["configuration"], revision)
        evidence = trial.get("execution_evidence", {})
        return (evidence.get(REVISION_EVIDENCE) == revision
                and evidence.get(BUNDLE_EVIDENCE) == self.revised.content_hash
                and evidence.get(CONFIG_EVIDENCE) == canonical_hash(effective)
                and evidence.get("logical_recipe_bundle_sha256") == self.original.content_hash)


@dataclass(frozen=True, slots=True)
class ExecutionRevisionPolicy(StrictSchema):
    """Operator authority for one full-HPO/confirmation execution amendment."""

    problem_fingerprint: str
    run_input_hash: str
    budget_snapshot_hash: str
    runtime_fingerprint: str
    routes: tuple[ExecutionRevisionRoute, ...]
    reason: str
    version: int = 1
    repair: ExecutionRepairApproval | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True})
    evaluation_training_only_omissions: tuple[TrainingFieldOmission, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True})

    def __post_init__(self):
        """Validate immutable execution routes and operator authority."""
        if type(self.version) is not int or self.version not in (1, 2):
            raise SchemaValidationError("execution revision requires version 1 or 2")
        if (self.version == 1 and self.repair is not None
                or self.version == 2 and not isinstance(self.repair, ExecutionRepairApproval)):
            raise SchemaValidationError("only a version-2 successor may declare exact execution repairs")
        for name in ("problem_fingerprint", "run_input_hash", "budget_snapshot_hash", "runtime_fingerprint"):
            _digest(getattr(self, name), name)
        if not self.routes or len(self.routes) > 64:
            raise SchemaValidationError("execution revision requires one to 64 explicit recipe routes")
        names = [route.original.recipe_id for route in self.routes]
        if len(names) != len(set(names)) or "baseline" not in names:
            raise SchemaValidationError("execution revision requires unique routes including matched baseline")
        if self.repair is not None and {target.recipe_id for target in self.repair.targets} != set(names) - {"baseline"}:
            raise SchemaValidationError("execution repair must cover the exact unfinished portfolio")
        if (len(self.evaluation_training_only_omissions) > 16
                or len({item.path for item in self.evaluation_training_only_omissions})
                != len(self.evaluation_training_only_omissions)):
            raise SchemaValidationError("execution revision requires unique bounded evaluation-only omissions")
        if not isinstance(self.reason, str) or not self.reason.strip() or len(self.reason) > 4096:
            raise SchemaValidationError("execution revision requires a bounded operator explanation")


class ExecutionRevisionRuntime:
    """Dispatch already-compiled recipes through existing command evaluators.

    The installed operator provider supplies evaluators, including any explicit
    full-state checkpoint import adapter. The controller separately authenticates
    approval and verification records before enabling this runtime. Construction
    alone does not authorize physical execution.
    """

    def __init__(self, policy: ExecutionRevisionPolicy, evaluators, *, runtime_fingerprint):
        if runtime_fingerprint != policy.runtime_fingerprint:
            raise ValueError("execution revision runtime differs from operator approval")
        self.policy = policy
        self.revision = policy.canonical_fingerprint
        self.routes = {route.original.recipe_id: route for route in policy.routes}
        if set(evaluators) != set(self.routes):
            raise ValueError("execution revision requires trial/phase evaluators for every route")
        self.evaluators = dict(evaluators)
        self._authorized = False
        for name, (trial, phase) in self.evaluators.items():
            if (trial.adapter.spec.canonical_fingerprint != self.routes[name].adapter_fingerprint
                    or phase.adapter.spec != trial.adapter.spec
                    or trial.command_runner is not phase.command_runner):
                raise ValueError("revision evaluator adapter or scheduler ownership differs")
            trial.evaluation_training_only_omissions = policy.evaluation_training_only_omissions
            phase.evaluation_training_only_omissions = policy.evaluation_training_only_omissions

    def _resolve(self, bundle, config):
        if not self._authorized:
            raise HPOBridgeError("execution revision is not controller-authorized")
        try:
            route = self.routes[bundle.recipe_id]
        except KeyError as exc:
            raise HPOBridgeError("recipe has no approved execution revision") from exc
        physical, effective = route.materialize(bundle, config, self.revision)
        ensure_directory_nofollow(Path(physical.output_root).parent, mode=0o700)
        return route, physical, effective

    def _annotate(self, outcome, route, effective):
        if outcome is None:
            return None
        evidence = {REVISION_EVIDENCE: self.revision, CONFIG_EVIDENCE: canonical_hash(effective),
                    BUNDLE_EVIDENCE: route.revised.content_hash,
                    "logical_recipe_bundle_sha256": route.original.content_hash}
        for key, value in evidence.items():
            if key in outcome.execution_evidence and outcome.execution_evidence[key] != value:
                raise HPOBridgeError("physical outcome disagrees with its execution revision")
        return replace(outcome, execution_evidence={**outcome.execution_evidence, **evidence})

    def authenticate_trial(self, recipe_id, trial):
        """Selection cannot relabel historical metrics as revised measurements."""
        return self.routes[recipe_id].authenticate_trial(trial, self.revision)

    def wrap(self, trial, phase):
        """Preserve ordinary screening; amend only full HPO and confirmation."""
        for revised_trial, revised_phase in self.evaluators.values():
            if (revised_trial.command_runner is not trial.command_runner
                    or revised_phase.command_runner is not phase.command_runner
                    or revised_trial.execution_envelope != trial.execution_envelope
                    or revised_phase.execution_envelope != phase.execution_envelope):
                raise ValueError("revision must retain the original runner and resource deadline")
        return _RevisedTrialEvaluator(self, trial), _RevisedPhaseEvaluator(self, phase)


class _RevisedTrialEvaluator:
    def __init__(self, runtime, original):
        self.runtime, self.original = runtime, original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __call__(self, bundle, config, index):
        return self.original(bundle, config, index)

    def evaluate_recommendation(self, bundle, config, context):
        if context.phase != "full_hpo":
            return self.original.evaluate_recommendation(bundle, config, context)
        route, physical, effective = self.runtime._resolve(bundle, config)
        target = (next((item for item in self.runtime.policy.repair.targets if item.recipe_id == bundle.recipe_id), None)
                  if self.runtime.policy.repair is not None else None)
        evaluator = self.runtime.evaluators[bundle.recipe_id][0]
        if target is not None and target.completed_fit is not None:
            from .completed_fit_recovery import evaluate_fit
            outcome = evaluate_fit(evaluator, target, physical, effective, context,
                                   self.runtime.policy.evaluation_training_only_omissions)
        else:
            outcome = evaluator.evaluate_recommendation(physical, effective, context)
        return self.runtime._annotate(outcome, route, effective)


class _RevisedPhaseEvaluator:
    def __init__(self, runtime, original):
        self.runtime, self.original = runtime, original

    def __getattr__(self, name):
        return getattr(self.original, name)

    def _invoke(self, method, bundle, config, **kwargs):
        if kwargs.get("phase") != "confirmation" or kwargs.get("selected_training_context") is not None:
            raise HPOBridgeError("this execution revision requires fresh fixed-contract confirmation")
        route, physical, effective = self.runtime._resolve(bundle, config)
        evaluator = self.runtime.evaluators[bundle.recipe_id][1]
        result = getattr(evaluator, method)(physical, effective, **kwargs)
        if method == "request_identity":
            return {**result, REVISION_EVIDENCE: self.runtime.revision,
                    CONFIG_EVIDENCE: canonical_hash(effective), BUNDLE_EVIDENCE: route.revised.content_hash}
        return self.runtime._annotate(result, route, effective)

    def request_identity(self, bundle, config, **kwargs):
        return self._invoke("request_identity", bundle, config, **kwargs)

    def load_cached_result(self, bundle, config, **kwargs):
        return self._invoke("load_cached_result", bundle, config, **kwargs)

    def reopen_failed_confirmation(self, bundle, config, **kwargs):
        """Route an operator reopen to the revised physical confirmation scope."""
        if kwargs.get("phase") != "confirmation" or kwargs.get("selected_training_context") is not None:
            raise HPOBridgeError("this execution revision requires fresh fixed-contract confirmation")
        _route, physical, effective = self.runtime._resolve(bundle, config)
        evaluator = self.runtime.evaluators[bundle.recipe_id][1]
        return evaluator.reopen_failed_confirmation(physical, effective, **kwargs)

    def __call__(self, bundle, config, **kwargs):
        return self._invoke("__call__", bundle, config, **kwargs)
