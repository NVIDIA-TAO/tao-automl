# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit evaluation-only projection of checkpoint-bound training coordinates.

An operator can repair serialization after a completed fit without changing its
configuration, checkpoint, evaluator, metrics, splits or HPO recommendation. This
is not a proposal surface, arbitrary config override, or general failure retry.
"""
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json
import re

from .schema import SchemaValidationError, StrictSchema, canonical_hash

ARTIFACT = "operator_evaluation_config_repair"
TRANSFER = "evaluation-config-repair"


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


@dataclass(frozen=True, slots=True)
class TrainingCoordinateProjection(StrictSchema):
    """Only an adapter-declared training-budget field may be projected."""

    budget: str
    before: int
    after: int
    checkpoint_metadata_path: str

    def __post_init__(self):
        """Require an exact checkpoint-bound training coordinate."""
        if (self.budget not in {"max_steps", "max_epochs"}
                or any(type(v) is not int or v <= 0 for v in (self.before, self.after))
                or self.before == self.after
                or not isinstance(self.checkpoint_metadata_path, str)
                or re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*){0,15}", self.checkpoint_metadata_path) is None):
            raise SchemaValidationError("exact positive checkpoint-bound training coordinate required")


@dataclass(frozen=True, slots=True)
class TrainingFieldOmission(StrictSchema):
    """Operator-reviewed training-only scalar absent from a frozen evaluator.

    This is not automatic unknown-key filtering. The operator must verify that
    the pinned evaluator does not consume this field or use it for model/data
    construction. The exact original value and completed fit remain bound.
    """

    path: str
    value_sha256: str
    reason: str

    def __post_init__(self):
        """Require an explicitly reviewed training-only scalar omission."""
        if (
            not isinstance(self.path, str)
            or re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*){1,15}", self.path) is None
            or not _sha(self.value_sha256)
        ):
            raise SchemaValidationError("exact reviewed training-only scalar omission required")
        if (
            not isinstance(self.reason, str)
            or not self.reason.strip()
            or len(self.reason) > 2048
        ):
            raise SchemaValidationError("exact reviewed training-only scalar omission required")


@dataclass(frozen=True, slots=True)
class EvaluationConfigRepairTarget(StrictSchema):
    """Bind a repair to one completed fit, never a recipe family or future fit."""

    recipe_id: str
    execution_id: str
    phase: str
    recipe_content_hash: str
    configuration_hash: str
    checkpoint_identity_sha256: str
    checkpoint_metadata_sha256: str
    training_request_identity: str
    evaluator_fingerprint: str
    projections: tuple[TrainingCoordinateProjection, ...]
    failed_evaluation_request_identity: str | None = None
    training_only_omissions: tuple[TrainingFieldOmission, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True},
    )

    def __post_init__(self):
        """Bind bounded projections to one immutable completed fit."""
        for name in ("recipe_id", "execution_id"):
            if not isinstance(getattr(self, name), str) or re.fullmatch(r"[A-Za-z0-9_.-]{1,200}", getattr(self, name)) is None:
                raise SchemaValidationError("portable evaluation repair identity required")
        if self.phase not in {"micro_hpo", "full_hpo"}:
            raise SchemaValidationError("evaluation config repair is restricted to exploration HPO")
        for name in ("recipe_content_hash", "configuration_hash", "checkpoint_identity_sha256",
                     "checkpoint_metadata_sha256", "training_request_identity", "evaluator_fingerprint"):
            if not _sha(getattr(self, name)):
                raise SchemaValidationError("exact evaluation repair digest required: " + name)
        if self.failed_evaluation_request_identity is not None and not _sha(self.failed_evaluation_request_identity):
            raise SchemaValidationError("failed evaluation requires its exact request identity")
        if (not 0 <= len(self.projections) <= 2
                or len({p.budget for p in self.projections}) != len(self.projections)):
            raise SchemaValidationError("unique bounded training coordinate projections required")
        if (len(self.training_only_omissions) > 16
                or any(not isinstance(item, TrainingFieldOmission) for item in self.training_only_omissions)
                or len({item.path for item in self.training_only_omissions}) != len(self.training_only_omissions)
                or not (self.projections or self.training_only_omissions)):
            raise SchemaValidationError("unique bounded evaluation repairs required")


@dataclass(frozen=True, slots=True)
class EvaluationConfigRepairPolicy(StrictSchema):
    """Immutable operator authorization; it grants no compute or test authority."""

    problem_fingerprint: str
    targets: tuple[EvaluationConfigRepairTarget, ...]
    reason: str
    execution_revision: str | None = None
    version: int = 1

    def __post_init__(self):
        """Validate problem-bound authority and unique repair targets."""
        if type(self.version) is not int or self.version != 1 or not _sha(self.problem_fingerprint):
            raise SchemaValidationError("versioned problem-bound evaluation repair required")
        if self.execution_revision is not None and not _sha(self.execution_revision):
            raise SchemaValidationError("exact execution revision required")
        if not isinstance(self.reason, str) or not self.reason.strip() or len(self.reason) > 4096:
            raise SchemaValidationError("bounded operator repair explanation required")
        if not 1 <= len(self.targets) <= 64 or len({(t.recipe_id, t.execution_id, t.phase) for t in self.targets}) != len(self.targets):
            raise SchemaValidationError("unique bounded evaluation repair targets required")


def resolve(controller, requested):
    """Read retained authority; adding a target cannot overwrite a prior one."""
    policies = {}
    for record in controller.store.list_artifacts(controller.problem.problem_id, ARTIFACT):
        if set(record) != {"policy"}:
            raise ValueError("evaluation repair authority schema changed")
        policy = EvaluationConfigRepairPolicy.from_dict(record["policy"])
        policies[canonical_hash(policy)] = policy
    for value in requested or ():
        policy = value if isinstance(value, EvaluationConfigRepairPolicy) else EvaluationConfigRepairPolicy.from_dict(value)
        policies[canonical_hash(policy)] = policy
    owners = {}
    revision = controller.execution_revision.revision if controller.execution_revision is not None else None
    from .execution_revision_store import KIND, load as load_revision
    retained_revisions = {record["revision"] for record in controller.store.list_artifacts(
        controller.problem.problem_id, KIND)}
    if retained_revisions:
        load_revision(controller.store, controller.problem.problem_id)
    active = {}
    for key, policy in sorted(policies.items()):
        if policy.problem_fingerprint != controller.problem.canonical_fingerprint:
            raise ValueError("evaluation repair belongs to another problem or execution revision")
        if policy.execution_revision != revision:
            if policy.execution_revision not in retained_revisions:
                raise ValueError("evaluation repair belongs to an unapproved historical execution revision")
            continue  # Retain old authority; never apply it to a successor fit.
        active[key] = policy
        for target in policy.targets:
            identity = (target.recipe_id, target.execution_id, target.phase)
            if identity in owners:
                raise ValueError("evaluation repair target already has immutable authority")
            owners[identity] = key
    return tuple(active[key] for key in sorted(active))


def bind(controller):
    """Called under the workflow lease; keep this operational data out of research."""
    policies = controller.evaluation_config_repairs
    if not policies:
        return
    evaluators = [controller.trial_evaluator]
    if controller.execution_revision is not None:
        evaluators = [controller.execution_revision.evaluators[name][0]
                      for name in sorted(controller.execution_revision.evaluators)]
    for evaluator in evaluators:
        if not hasattr(evaluator, "_resume_authenticated_training_completion"):
            raise ValueError("evaluation repair requires authenticated command-based training")
    for policy in policies:
        controller.store.put_operational_artifact(controller.problem.problem_id, ARTIFACT,
                                                  canonical_hash(policy), {"policy": policy.to_dict()})
    for evaluator in evaluators:
        evaluator.evaluation_config_repairs = policies


def _get(value, path):
    for token in path.split("."):
        if not isinstance(value, Mapping) or token not in value:
            raise ValueError("evaluation repair coordinate is absent: " + path)
        value = value[token]
    return value


def projected_config(policy, target, bundle, adapter, config, checkpoint, identity, training_result):
    """Authenticate inputs and derive a separate config; never mutate originals."""
    from .hpo_bridge import authenticate_checkpoint_content
    if (
        bundle.content_hash != target.recipe_content_hash
        or canonical_hash(config) != target.configuration_hash
        or identity["sha256"] != target.checkpoint_identity_sha256
    ):
        raise ValueError("evaluation repair differs from its exact completed fit/evaluator")
    if (
        bundle.evaluator_contract.fingerprint != target.evaluator_fingerprint
        or adapter.evaluator_fingerprint() != target.evaluator_fingerprint
        or training_result.execution_evidence.get("request_identity") != target.training_request_identity
    ):
        raise ValueError("evaluation repair differs from its exact completed fit/evaluator")
    authenticate_checkpoint_content(checkpoint, identity, label="evaluation configuration repair")
    point = Path(checkpoint)
    parent = point if point.is_dir() else point.parent
    metadata_path = parent / adapter.spec.checkpoint_policy.metadata_filename
    if metadata_path.is_symlink() or not metadata_path.is_file() or metadata_path.stat().st_size > 2**20:
        raise ValueError("checkpoint metadata is not a bounded regular file")
    raw = metadata_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != target.checkpoint_metadata_sha256:
        raise ValueError("checkpoint metadata changed after repair approval")
    metadata = json.loads(raw)
    return project_coordinates(target, bundle, adapter.spec, config, metadata)


def project_coordinates(target, bundle, adapter_spec, config, metadata):
    """Derive a separate evaluator config; shared by execution and export."""
    from .hpo_bridge import merge_recommendation
    updates = {}
    for projection in target.projections:
        path = adapter_spec.training_budget_config_paths.get(projection.budget)
        if not path or path not in adapter_spec.immutable_config_fields:
            raise ValueError("evaluation repair needs a declared immutable training-budget path")
        if any(path == p.name or path.startswith(p.name + ".") or p.name.startswith(path + ".")
               for p in bundle.recipe_search_space):
            raise ValueError("evaluation repair cannot change an HPO parameter")
        if (type(_get(config, path)) is not int or _get(config, path) != projection.before
                or type(_get(metadata, projection.checkpoint_metadata_path)) is not int
                or _get(metadata, projection.checkpoint_metadata_path) != projection.after):
            raise ValueError("evaluation repair differs from checkpoint-bound training coordinates")
        updates[path] = projection.after
    revised = merge_recommendation(config, updates)
    return project_training_fields(target.training_only_omissions, bundle, adapter_spec, revised)


def project_training_fields(omissions, bundle, adapter_spec, config):
    """Apply explicitly approved scalar omissions, never heuristic key filtering."""
    from .adapter import _config_pattern_matches
    from .hpo_bridge import merge_recommendation
    revised = merge_recommendation(config, {})
    protected = (*adapter_spec.training_budget_config_paths.values(),
                 adapter_spec.checkpoint_policy.model_fingerprint_config_path)
    for omission in omissions:
        path = omission.path
        if path not in adapter_spec.immutable_config_fields:
            raise ValueError("evaluation omission requires an exact operator-owned immutable field")
        if any(_config_pattern_matches(binding.path_pattern, path)
               and not set(binding.changed_surfaces) <= {"training", "checkpointing"}
               for binding in adapter_spec.config_field_bindings):
            raise ValueError("evaluation omission conflicts with declared non-training semantics")
        if any(other and (path == other or path.startswith(other + ".") or other.startswith(path + "."))
               for other in (*protected, *(p.name for p in bundle.recipe_search_space))):
            raise ValueError("evaluation omission cannot remove model identity, training budget or HPO parameters")
        value = _get(config, path)
        if (isinstance(value, (Mapping, list, tuple))
                or canonical_hash(value) != omission.value_sha256):
            raise ValueError("evaluation omission differs from its exact original scalar")
        # Reject overlapping removals; a missing path is never silently ignored.
        parent_path, name = path.rsplit(".", 1)
        parent = _get(revised, parent_path)
        if not isinstance(parent, dict) or name not in parent:
            raise ValueError("evaluation omission path is missing or overlaps another repair")
        del parent[name]
    return revised


def prepare_training_only_config(evaluator, bundle, adapter, config_path):
    """Revision-owned projection for new fits, including matched confirmation."""
    omissions = getattr(evaluator, "evaluation_training_only_omissions", ())
    if not omissions:
        return config_path
    import yaml
    if config_path.is_symlink() or not config_path.is_file() or config_path.stat().st_size > 2**20:
        raise ValueError("training-only evaluation projection input is unsafe")
    original = yaml.safe_load(config_path.read_text())
    projected = project_training_fields(omissions, bundle, adapter.spec, original)
    path = config_path.parent / ("evaluation-only-config-" + canonical_hash({
        "original": original, "omissions": omissions}) + config_path.suffix)
    serialized = evaluator._serialized_config(projected, "json" if path.suffix == ".json" else "yaml")
    if path.exists() or path.is_symlink():
        if path.is_symlink() or not path.is_file() or path.read_text() != serialized:
            raise ValueError("training-only evaluation projection changed")
    else:
        evaluator._write_text(path, serialized, description="immutable evaluation-only projection")
    return path


def prepare_config(evaluator, bundle, adapter, config, config_path, checkpoint, identity,
                   training_result, context, attempts):
    """Replay old failed dispatch unchanged; project only for a new evaluation."""
    from .hpo_bridge import ExecutionControlPlaneError
    candidates = [(p, t) for p in getattr(evaluator, "evaluation_config_repairs", ()) for t in p.targets
                  if (t.recipe_id, t.execution_id, t.phase) == (bundle.recipe_id, context.execution_id, context.phase)]
    if not candidates:
        return config_path
    if len(candidates) != 1:
        raise ExecutionControlPlaneError("ambiguous evaluation repair authority")
    policy, target = candidates[0]
    try:
        revised = projected_config(policy, target, bundle, adapter, config, checkpoint, identity, training_result)
        records, failed = attempts._records()
        attempts.configuration_repair = {"policy": policy.to_dict(), "target": target.to_dict()}
        if target.failed_evaluation_request_identity is not None and not failed:
            if not records:
                raise ValueError("approved failed evaluation has no retained dispatch")
            return config_path
        if target.failed_evaluation_request_identity is not None:
            matched = [attempts._read(attempts.directory / (canonical_hash(r["attempt_id"]) + ".interruption.json"))
                       for r in records if r["attempt_id"] in failed]
            if not any(v["state"] == "EvaluationConfigRepair" and
                       v["command_result"]["execution_evidence"].get("evaluation_config_repair_sha256") == canonical_hash(policy)
                       for v in matched):
                raise ValueError("failed evaluation lacks its exact repair interruption receipt")
        path = config_path.parent / ("evaluation-config-" + canonical_hash(policy) + config_path.suffix)
        encoding = "json" if config_path.suffix == ".json" else "yaml"
        serialized = evaluator._serialized_config(revised, encoding)
        if path.exists() or path.is_symlink():
            if path.is_symlink() or not path.is_file() or path.read_text() != serialized:
                raise ValueError("immutable evaluation projection changed")
        else:
            evaluator._write_text(path, serialized, description="checkpoint-bound evaluation configuration")
        attempts.configuration_repair_applied = canonical_hash(policy)
        return path
    except (ValueError, OSError, KeyError) as error:
        raise ExecutionControlPlaneError("evaluation configuration repair refused: " + str(error)) from error


def record_failed_dispatch(runner, attempt_id, result, authorization):
    """Append parent-authenticated repair authority to one terminal evaluator."""
    from .slurm_execution import ExecutionBackendError
    policy = EvaluationConfigRepairPolicy.from_dict(authorization["policy"])
    target = EvaluationConfigRepairTarget.from_dict(authorization["target"])
    if (target not in policy.targets or not target.failed_evaluation_request_identity
            or result.execution_evidence.get("request_identity") != target.failed_evaluation_request_identity
            or result.returncode == 0 or attempt_id.endswith("-evaluation")):
        raise ExecutionBackendError("repair does not authorize this failed evaluation")
    connection = runner._connect()
    try:
        row = runner._row(connection, target.failed_evaluation_request_identity)
        authority = runner._transfer_state(connection, row["request_id"], kind="evaluation-dispatch-authority")
        if (
            row["state"] != "Error"
            or row["returncode"] != result.returncode
            or row["logical_attempt_id"] != attempt_id
            or row["terminal_at_epoch"] is None
        ):
            raise ExecutionBackendError("repair lacks exact terminal evaluator and completed training authority")
        if (
            not row["resource_receipt_digest"]
            or row["resource_receipt_digest"] != result.execution_evidence.get("resource_receipt_hash")
        ):
            raise ExecutionBackendError("repair lacks exact terminal evaluator and completed training authority")
        if (
            not authority
            or authority["training_request_identity"] != target.training_request_identity
        ):
            raise ExecutionBackendError("repair lacks exact terminal evaluator and completed training authority")
        runner._require_within_resource_bound(row)
        record = {"version": 1, "policy": policy.to_dict(), "target": target.to_dict(),
                  "policy_sha256": canonical_hash(policy), "request_identity": row["request_id"],
                  "resource_receipt_sha256": row["resource_receipt_digest"],
                  "contract_sha256": row["contract_digest"], "logical_attempt_id": attempt_id}
        runner._transfer_state(connection, row["request_id"], record, kind=TRANSFER)
        return record
    finally:
        connection.close()


def from_row(runner, connection, row):
    """Read only previously authenticated exact repair authority."""
    value = runner._transfer_state(connection, row["request_id"], kind=TRANSFER)
    if value is None:
        return None
    policy = EvaluationConfigRepairPolicy.from_dict(value["policy"])
    target = EvaluationConfigRepairTarget.from_dict(value["target"])
    if (
        set(value) != {"version", "policy", "target", "policy_sha256", "request_identity",
                       "resource_receipt_sha256", "contract_sha256", "logical_attempt_id"}
        or value["version"] != 1
        or target not in policy.targets
        or value["policy_sha256"] != canonical_hash(policy)
    ):
        raise ValueError("evaluation repair terminal binding changed")
    if (
        target.failed_evaluation_request_identity != row["request_id"]
        or value["request_identity"] != row["request_id"]
        or value["resource_receipt_sha256"] != row["resource_receipt_digest"]
        or value["contract_sha256"] != row["contract_digest"]
        or value["logical_attempt_id"] != row["logical_attempt_id"]
    ):
        raise ValueError("evaluation repair terminal binding changed")
    if (
        row["state"] != "Error"
        or row["returncode"] in (None, 0)
        or row["terminal_at_epoch"] is None
    ):
        raise ValueError("evaluation repair terminal binding changed")
    return value


def from_job(controller, job, *, settled_continuation=None):
    """Authenticate current authority or an exact already-settled historical receipt.

    Historical approval cannot authorize new work. Its optional continuation
    must already be committed and charged before it can validate an old census.
    """
    value = job.get("evaluation_config_repair")
    if value is None:
        return False
    policy = EvaluationConfigRepairPolicy.from_dict(value["policy"])
    target = EvaluationConfigRepairTarget.from_dict(value["target"])
    stored = controller.store.get_artifact(controller.problem.problem_id, ARTIFACT, canonical_hash(policy))
    revision = controller.execution_revision.revision if controller.execution_revision is not None else None
    historical = False
    if policy.execution_revision != revision and stored == {"policy": policy.to_dict()}:
        from .execution_revision_store import KIND, load as load_revision
        load_revision(controller.store, controller.problem.problem_id)
        if any(record["revision"] == policy.execution_revision for record in controller.store.list_artifacts(
                controller.problem.problem_id, KIND)):
            historical = True
    if (
        stored != {"policy": policy.to_dict()}
        or policy.problem_fingerprint != controller.problem.canonical_fingerprint
        or (policy.execution_revision != revision and not historical)
    ):
        raise ValueError("evaluation repair is not bound to retained operator authority")
    if (
        target not in policy.targets
        or value["policy_sha256"] != canonical_hash(policy)
    ):
        raise ValueError("evaluation repair is not bound to retained operator authority")
    if (
        value["request_identity"] != job.get("request_identity")
        or target.failed_evaluation_request_identity != job.get("request_identity")
        or value["resource_receipt_sha256"] != job.get("scheduler_resource_receipt_sha256")
        or value["contract_sha256"] != job.get("contract_sha256")
        or value["logical_attempt_id"] != job.get("logical_attempt_id")
    ):
        raise ValueError("evaluation repair is not bound to retained operator authority")
    if (
        job.get("state") != "Error"
        or job.get("returncode") in (None, 0)
    ):
        raise ValueError("evaluation repair is not bound to retained operator authority")
    if historical:
        if settled_continuation is None:
            return False
        from .budget import BudgetState
        attempt = job.get("logical_attempt_id")
        original = controller.store.get_artifact(
            controller.problem.problem_id, "evaluation_continuation", attempt)
        allocation = controller.budget.get(attempt)
        if (original != settled_continuation
                or settled_continuation.get("original_attempt_id") != attempt
                or settled_continuation.get("interrupted_evaluation", {}).get("request_identity")
                != job.get("request_identity")
                or allocation.outcome is None
                or allocation.accounting_state not in {BudgetState.CONSUMED, BudgetState.RELEASED}):
            raise ValueError("historical evaluation receipt lacks its exact settled continuation")
    return True
