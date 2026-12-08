# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluation-only successors of authenticated completed-fit/failed-eval trials.

Old observations, optimizer journals, checkpoints and charged training remain
immutable. A successor uses the existing optimizer and command executor but may
issue only evaluation commands for the exact retained recommendation.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import hashlib
import json

from .evaluation_config_repair import EvaluationConfigRepairTarget, project_coordinates
from .schema import canonical_hash


def completed_command_receipt(evidence, role="evaluation"):
    """Resolve only the completed leaf of authenticated retry accounting.

    An evaluation continuation wraps its failed predecessors and completed
    command in aggregate accounting. Never pick an arbitrary matching receipt
    from that history: interrupted leaves are not the terminal observation.
    """
    from .hpo_bridge import HPOBridgeError
    prefix = "trusted_runner." + role + "."
    current = evidence
    for _ in range(8):
        raw = current.get(prefix + "accounting_json")
        if raw is not None:
            record = json.loads(raw)
            if canonical_hash(record) != current.get(prefix + "accounting_sha256"):
                raise HPOBridgeError("completed command accounting digest changed")
            child = record["execution_evidence"]
            if any(current.get(prefix + key) != value for key, value in child.items()):
                raise HPOBridgeError("completed command accounting differs from flattened evidence")
        else:
            child = {key[len(prefix):]: value for key, value in current.items() if key.startswith(prefix)}
        request, receipt = child.get("request_identity"), child.get("resource_receipt_hash")
        if request and receipt:
            return request, receipt
        if "trusted_runner.completed.accounting_json" not in child:
            raise HPOBridgeError("evaluation lacks an exact completed command receipt")
        current, prefix = child, "trusted_runner.completed."
    raise HPOBridgeError("completed command accounting nesting exceeds its finite bound")


def authenticate_fit(evaluator, target, config):
    """Join parent-authenticated training and failure receipts to checkpoint bytes."""
    from .hpo_bridge import HPOBridgeError, authenticate_checkpoint_content
    fit = target.completed_fit
    if fit is None or canonical_hash(config) != fit.configuration_hash:
        raise HPOBridgeError("completed-fit recovery configuration differs from the original fit")
    bundle = fit.runtime_bundle
    root = Path(bundle.output_root) / "hpo-trials" / target.execution_id
    evaluator._verify_materialized_source(bundle)
    completed = evaluator._load_authenticated_training_completion(
        bundle, root, receipt_kind="recipe_training", input_identity_hash=fit.input_identity_hash)
    failed = evaluator._load_authenticated_outcome(
        bundle, root, cache_kind="recipe_trial", input_identity_hash=fit.input_identity_hash)
    if completed is None or failed is None:
        raise HPOBridgeError("completed-fit recovery lacks authenticated training/failure receipts")
    completion, trained = completed
    if (
        completion.get("configuration_hash") != fit.configuration_hash
        or trained.execution_evidence.get("request_identity") != fit.training_request_identity
        or trained.execution_evidence.get("resource_receipt_hash") != fit.training_resource_receipt_sha256
    ):
        raise HPOBridgeError("completed-fit recovery differs from authenticated original execution")
    if (
        failed.status != "failure"
        or failed.metrics
        or completed_command_receipt(failed.execution_evidence) != (
            target.terminal_request_id, target.terminal_accounting_hash)
    ):
        raise HPOBridgeError("completed-fit recovery differs from authenticated original execution")
    points = completion["checkpoints"]
    best = points[bundle.checkpoint_policy.selection_checkpoint_role]
    latest = points["latest_progress"]
    if (best["sha256"] != fit.checkpoint_identity_sha256
            or failed.checkpoint_best_identity != best or failed.checkpoint_latest_identity != latest):
        raise HPOBridgeError("completed-fit recovery checkpoint differs from the failed evaluation")
    authenticate_checkpoint_content(best["path"], best, label="recovered completed fit")
    authenticate_checkpoint_content(latest["path"], latest, label="retained latest progress")
    point = Path(best["path"])
    parent = point if point.is_dir() else point.parent
    metadata = parent / bundle.checkpoint_policy.metadata_filename
    if metadata.is_symlink() or not metadata.is_file() or metadata.stat().st_size > 2**20:
        raise HPOBridgeError("completed-fit metadata is absent or unsafe")
    raw = metadata.read_bytes()
    if hashlib.sha256(raw).hexdigest() != fit.checkpoint_metadata_sha256:
        raise HPOBridgeError("completed-fit metadata changed")
    return best, latest, json.loads(raw), trained


@dataclass(frozen=True)
class _CheckpointEvaluationRecovery:
    """Internal authority produced only after authenticating a completed fit."""

    target: object
    evaluation_config: dict
    original_config_hash: str
    checkpoint: dict
    latest: dict
    policy_hash: str


def evaluate_fit(evaluator, target, bundle, config, context, omissions):
    """Evaluate an authenticated completed fit without repeating its training."""
    from .hpo_bridge import HPOBridgeError
    if context.phase != "full_hpo" or target.completed_fit is None:
        raise HPOBridgeError("completed-fit recovery is restricted to full HPO")
    fit = target.completed_fit
    if replace(bundle, output_root=fit.runtime_bundle.output_root, content_hash="") != fit.runtime_bundle:
        raise HPOBridgeError("evaluation-only successor changed the trainer, recipe or evaluator")
    best, latest, metadata, _trained = authenticate_fit(evaluator, target, config)
    projection = EvaluationConfigRepairTarget(
        bundle.recipe_id, context.execution_id, "full_hpo", bundle.content_hash,
        fit.configuration_hash, fit.checkpoint_identity_sha256, fit.checkpoint_metadata_sha256,
        fit.training_request_identity, bundle.evaluator_contract.fingerprint,
        fit.projections, training_only_omissions=tuple(omissions))
    evaluation_config = project_coordinates(projection, bundle, evaluator.adapter.spec, config, metadata)
    authority = _CheckpointEvaluationRecovery(
        target, evaluation_config, canonical_hash(config), dict(best), dict(latest),
        canonical_hash({"target": target, "omissions": tuple(omissions)}))
    result = evaluator.evaluate_checkpoint(
        bundle, config, best["path"], phase="full_hpo_checkpoint_recovery",
        logical_attempt_id=context.logical_attempt_id, _recovery=authority)
    # Training costs were already settled in the predecessor. Keep provenance
    # under a distinct prefix; only the newly executed evaluator is charged.
    return replace(
        result, checkpoint_best_identity=best, checkpoint_latest=latest["path"],
        checkpoint_latest_identity=latest, execution_evidence={
            **result.execution_evidence,
            "completed_fit_recovery_sha256": authority.policy_hash,
            "recovered_training.request_identity": fit.training_request_identity,
            "recovered_training.resource_receipt_hash": fit.training_resource_receipt_sha256,
            "recovered_training.configuration_hash": fit.configuration_hash,
            "recovered_training.execution_id": target.execution_id,
            "recovered_evaluation.configuration_hash": canonical_hash(evaluation_config),
        },
    )


def validate_recovery_authority(evaluator, authority, bundle, config, checkpoint):
    """Do not broaden the public baseline-only checkpoint API into free evaluation."""
    from .hpo_bridge import HPOBridgeError
    if (not isinstance(authority, _CheckpointEvaluationRecovery)
            or authority.original_config_hash != canonical_hash(config)
            or Path(checkpoint).resolve() != Path(authority.checkpoint["path"]).resolve()
            or replace(bundle, output_root=authority.target.completed_fit.runtime_bundle.output_root,
                       content_hash="") != authority.target.completed_fit.runtime_bundle):
        raise HPOBridgeError("checkpoint evaluation has no exact completed-fit recovery authority")
    if evaluator.adapter.evaluator_fingerprint() != bundle.evaluator_contract.fingerprint:
        raise HPOBridgeError("completed-fit recovery changed its frozen evaluator")
    return authority.evaluation_config
