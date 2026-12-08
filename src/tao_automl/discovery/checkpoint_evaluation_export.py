# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preserve a selected checkpoint's evaluation-only configuration in an export.

The training recipe remains immutable. An operator-provided adapter must match
the compiler/revision identity; no field path is inferred from a technique,
trainer name, or checkpoint filename. This helper never launches evaluation.
"""
from collections.abc import Mapping
from pathlib import Path
import hashlib
import json

from .evaluation_config_repair import (ARTIFACT, EvaluationConfigRepairPolicy,
                                       EvaluationConfigRepairTarget, project_coordinates)
from .hpo_bridge import authenticate_checkpoint_content
from .schema import canonical_hash, canonical_json

CONFIG_FILE = "selected-checkpoint-evaluation.json"


def prepare(store, problem, bundle, trial, config, checkpoint_identity, *,
            adapter_spec=None, adapter_fingerprint, execution_revision=None):
    """Join parent-recorded successful evaluation, immutable authority and bytes."""
    evidence = trial.get("execution_evidence", {})
    applied = evidence.get("trusted_runner.evaluation.evaluation_config_repair_sha256")
    recovered = evidence.get("completed_fit_recovery_sha256")
    if applied is None and recovered is None:
        return None
    if adapter_spec is None:
        raise ValueError("repaired checkpoint export requires --trainer-adapter matching its verified adapter")
    if adapter_spec.canonical_fingerprint != adapter_fingerprint:
        raise ValueError("checkpoint evaluation export adapter differs from verified compilation/revision")
    if recovered is not None:
        from .execution_revision_store import load
        from .execution_revision import ExecutionRevisionPolicy
        record = load(store, problem.problem_id)
        if record is None or record["revision"] != execution_revision:
            raise ValueError("recovered checkpoint lacks its authenticated execution revision")
        authority = ExecutionRevisionPolicy.from_dict(record["policy"])
        candidates = [item for item in authority.repair.targets
                      if item.completed_fit is not None
                      and item.completed_fit.runtime_bundle.recipe_id == bundle.recipe_id]
        if len(candidates) != 1:
            raise ValueError("recovered checkpoint lacks one exact completed-fit target")
        original = candidates[0]
        fit = original.completed_fit
        if (recovered != canonical_hash({"target": original, "omissions": authority.evaluation_training_only_omissions})
                or evidence.get("recovered_training.request_identity") != fit.training_request_identity
                or evidence.get("recovered_training.configuration_hash") != fit.configuration_hash):
            raise ValueError("recovered checkpoint export changed its original training authority")
        target = EvaluationConfigRepairTarget(
            bundle.recipe_id, trial["execution_id"], "full_hpo", bundle.content_hash,
            fit.configuration_hash, fit.checkpoint_identity_sha256, fit.checkpoint_metadata_sha256,
            fit.training_request_identity, bundle.evaluator_contract.fingerprint,
            fit.projections, training_only_omissions=authority.evaluation_training_only_omissions)
        policy_payload, applied = authority.to_dict(), recovered
    else:
        target, policy_payload = _original_target(store, problem, bundle, trial, execution_revision, applied)
    if (
        trial.get("status") != "success"
        or trial.get("faithful") is not True
        or not checkpoint_identity
    ):
        raise ValueError("checkpoint export differs from repaired configuration, checkpoint or training receipt")
    if (
        canonical_hash(config) != target.configuration_hash
        or checkpoint_identity["sha256"] != target.checkpoint_identity_sha256
    ):
        raise ValueError("checkpoint export differs from repaired configuration, checkpoint or training receipt")
    if (
        bundle.evaluator_contract.fingerprint != target.evaluator_fingerprint
        or evidence.get("recovered_training.request_identity" if recovered else
                        "trusted_runner.training.request_identity") != target.training_request_identity
    ):
        raise ValueError("checkpoint export differs from repaired configuration, checkpoint or training receipt")
    checkpoint = Path(checkpoint_identity["path"])
    authenticate_checkpoint_content(checkpoint, checkpoint_identity,
                                    label="exported repaired evaluation input")
    parent = checkpoint if checkpoint.is_dir() else checkpoint.parent
    metadata_path = parent / adapter_spec.checkpoint_policy.metadata_filename
    if (metadata_path.is_symlink() or not metadata_path.is_file()
            or metadata_path.stat().st_size > 2**20):
        raise ValueError("checkpoint export metadata is absent or unsafe")
    raw = metadata_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != target.checkpoint_metadata_sha256:
        raise ValueError("checkpoint export metadata changed after repair approval")
    configuration = project_coordinates(target, bundle, adapter_spec, config, json.loads(raw))
    if recovered and canonical_hash(configuration) != evidence.get("recovered_evaluation.configuration_hash"):
        raise ValueError("exported evaluation configuration differs from the measured recovery")
    return {
        "version": 1, "purpose": "selected_checkpoint_evaluation_only",
        "policy_sha256": applied, "policy": policy_payload,
        "adapter_fingerprint": adapter_fingerprint,
        "execution_id": target.execution_id,
        "checkpoint_identity_sha256": checkpoint_identity["sha256"],
        "checkpoint_metadata_filename": adapter_spec.checkpoint_policy.metadata_filename,
        "checkpoint_metadata_sha256": target.checkpoint_metadata_sha256,
        "training_configuration_sha256": canonical_hash(config),
        "evaluation_configuration_sha256": canonical_hash(configuration),
        "configuration": configuration,
    }


def _original_target(store, problem, bundle, trial, execution_revision, applied):
    record = store.get_artifact(problem.problem_id, ARTIFACT, applied)
    if not isinstance(record, Mapping) or set(record) != {"policy"}:
        raise ValueError("selected evaluation lacks retained repair authority")
    policy = EvaluationConfigRepairPolicy.from_dict(record["policy"])
    if (canonical_hash(policy) != applied
            or policy.problem_fingerprint != problem.canonical_fingerprint
            or policy.execution_revision != execution_revision
            or trial.get("status") != "success"
            or trial.get("faithful") is not True):
        raise ValueError("checkpoint export repair differs from selected faithful execution")
    targets = [target for target in policy.targets
               if target.recipe_id == bundle.recipe_id
               and target.execution_id == trial.get("execution_id")
               and target.phase == "full_hpo"]
    if len(targets) != 1:
        raise ValueError("selected checkpoint lacks one exact evaluation repair target")
    # The CLI authenticates the compiled source tree and adapter identity; the
    # parent-recorded successful evaluation attests this exact repair policy.
    # Do not recompute the evaluator identity with a default adapter here:
    # provider adapters may preserve a pinned evaluator across source revisions.
    # Runtime repair already checked the actual provider's evaluator identity.
    return targets[0], policy.to_dict()


def encoded_config(record):
    """Encode the authenticated standalone-evaluation configuration."""
    return (canonical_json(record["configuration"]) + "\n").encode("utf-8")


def configuration_manifest(record):
    """Bind the exported evaluation configuration to its exact bytes."""
    return {"relative_path": CONFIG_FILE, "sha256": hashlib.sha256(encoded_config(record)).hexdigest()}


def copy_metadata(source_checkpoint, destination_checkpoint, record):
    """A file checkpoint needs its separately authenticated metadata sidecar."""
    source, destination = Path(source_checkpoint), Path(destination_checkpoint)
    name = record["checkpoint_metadata_filename"]
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError("checkpoint metadata filename is not portable")
    original = (source if source.is_dir() else source.parent) / name
    if original.is_symlink() or not original.is_file() or original.stat().st_size > 2**20:
        raise ValueError("checkpoint metadata source is absent or unsafe")
    raw = original.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["checkpoint_metadata_sha256"]:
        raise ValueError("checkpoint metadata changed before export copy")
    target = (destination if destination.is_dir() else destination.parent) / name
    if target.exists() or target.is_symlink():
        if target.is_symlink() or not target.is_file() or target.read_bytes() != raw:
            raise ValueError("exported checkpoint metadata conflicts with selected checkpoint")
    else:
        with target.open("xb") as stream:
            stream.write(raw)


def authenticate_staged(root, knowledge, manifest):
    """Fail closed if the separate config is missing, changed or substituted."""
    record = knowledge.get("selected_checkpoint_evaluation")
    entry = manifest.get("checkpoint_evaluation_config")
    if record is None:
        if entry is not None:
            raise ValueError("checkpoint evaluation manifest has no authenticated configuration")
        return
    if entry != configuration_manifest(record):
        raise ValueError("checkpoint evaluation manifest differs from authenticated configuration")
    if canonical_hash(record["configuration"]) != record["evaluation_configuration_sha256"]:
        raise ValueError("checkpoint evaluation configuration identity changed")
    path = Path(root) / CONFIG_FILE
    if path.is_symlink() or not path.is_file() or path.read_bytes() != encoded_config(record):
        raise ValueError("exported checkpoint evaluation configuration changed")
    selected = manifest.get("selected_checkpoint", {})
    relative = selected.get("relative_path")
    if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("exported repaired checkpoint path is unsafe")
    checkpoint = Path(root) / relative
    filename = record["checkpoint_metadata_filename"]
    if not isinstance(filename, str) or Path(filename).name != filename or filename in {".", ".."}:
        raise ValueError("exported checkpoint metadata filename is unsafe")
    metadata = (checkpoint if checkpoint.is_dir() else checkpoint.parent) / filename
    if (metadata.is_symlink() or not metadata.is_file() or metadata.stat().st_size > 2**20
            or hashlib.sha256(metadata.read_bytes()).hexdigest() != record["checkpoint_metadata_sha256"]):
        raise ValueError("exported repaired checkpoint metadata changed")
