# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Derived trial costs without rewriting results or charging retries twice.

Budget settlement and command deadlines retain their original physical scope.
This projection is only for research and recipe comparison. It includes sealed
interrupted fits belonging to the same scientific execution, not unrelated
trials or the historical cost of a user-supplied checkpoint.
"""
from dataclasses import replace
import json
import os
from pathlib import Path
import re
import stat

from tao_automl.discovery.schema import ResourceProfile, canonical_hash
from tao_automl.discovery.secure_io import open_directory_nofollow


def interrupted_training_costs(evaluator, bundle, workspace, trial):
    """Return authenticated additive cost evidence, or None without interruptions.

    Immutable experiment/engine/outcome records remain unchanged. In particular,
    this must not be fed back into execution-budget settlement or deadline debit.
    Peak/device/deployment observations retain their original measurement scope.
    """
    from tao_automl.discovery.hpo_bridge import CommandRunResult, HPOBridgeError
    from tao_automl.discovery.training_continuation import TrainingContinuation

    execution_id = trial.get("execution_id")
    if not isinstance(execution_id, str) or re.fullmatch(r"[A-Za-z0-9_.-]+", execution_id) is None:
        raise HPOBridgeError("trial cost evidence requires a portable execution identity")
    runtime = replace(bundle, output_root=str(Path(workspace) / "trial-outputs"), content_hash="")
    root = Path(runtime.output_root) / "hpo-trials" / execution_id
    descriptor = open_directory_nofollow(root)
    try:
        fd = os.open("execution_identity.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=descriptor)
        with os.fdopen(fd, "r", encoding="utf-8") as stream:
            metadata = os.fstat(stream.fileno())
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > 1048576:
                raise HPOBridgeError("trial cost execution identity is unsafe")
            identity = json.load(stream)
    finally:
        os.close(descriptor)
    if not isinstance(identity, dict):
        raise HPOBridgeError("trial cost execution identity is malformed")
    identity_hash = identity.get("identity_hash")
    if (canonical_hash({k: v for k, v in identity.items() if k != "identity_hash"}) != identity_hash
            or identity.get("recipe_content_hash") != runtime.content_hash
            or identity.get("recipe_id") != bundle.recipe_id
            or identity.get("context", {}).get("execution_id") != execution_id):
        raise HPOBridgeError("trial cost execution binding changed")
    continuation = TrainingContinuation(evaluator, runtime, root, identity_hash)
    records = continuation._records()
    if not records:
        return None
    path = evaluator._result_receipt_path(
        runtime, root, cache_kind="recipe_trial", input_identity_hash=identity_hash)
    sealed = continuation._signed_read(path)
    expected = {"version": 1, "cache_kind": "recipe_trial", "recipe_id": bundle.recipe_id,
                "runtime_bundle_hash": runtime.content_hash, "result_root": str(root.resolve()),
                "input_identity_hash": identity_hash}
    outcome = sealed.get("outcome")
    if (any(sealed.get(k) != v for k, v in expected.items()) or not isinstance(outcome, dict)
            or sealed.get("outcome_hash") != canonical_hash(outcome)):
        raise HPOBridgeError("trial cost outcome binding changed")
    for name in ("resource_usage", "resource_provenance", "execution_evidence"):
        if canonical_hash(outcome.get(name, {})) != canonical_hash(trial.get(name, {})):
            raise HPOBridgeError("trial cost outcome differs from the committed engine result")
    profile = ResourceProfile.from_dict(trial["resource_usage"])
    provenance = dict(trial.get("resource_provenance", {}))
    evidence = trial.get("execution_evidence", {})
    included = {
        value: evidence.get(key.removesuffix("request_identity") + "resource_receipt_hash")
        for key, value in evidence.items() if key.endswith(".request_identity")
    }
    prior = []
    receipts = []
    seen = set()
    for record in records:
        value = record["command_result"]
        command = CommandRunResult(
            returncode=value["returncode"], resource_usage=ResourceProfile.from_dict(value["resource_usage"]),
            resource_provenance=value["resource_provenance"], execution_evidence=value["execution_evidence"])
        request = command.execution_evidence.get("request_identity")
        digest = command.execution_evidence.get("resource_receipt_hash")
        if (
            command.returncode == 0
            or not isinstance(request, str)
            or not isinstance(digest, str)
        ):
            raise HPOBridgeError("interrupted training cost has invalid or duplicate command identity")
        if (
            re.fullmatch(r"[0-9a-f]{64}", request) is None
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            or request in seen
        ):
            raise HPOBridgeError("interrupted training cost has invalid or duplicate command identity")
        seen.add(request)
        already_included = request in included
        if already_included and included[request] != digest:
            raise HPOBridgeError("interrupted training cost receipt changed")
        receipts.append({"request_identity": request, "resource_receipt_hash": digest,
                         "interruption_record_hash": canonical_hash(record),
                         "already_in_outcome": already_included})
        if not already_included:
            prior.append(command)
    dimensions = ("gpu_hours", "cpu_hours", "wall_time_seconds")
    values = {name: getattr(profile, name) + sum(getattr(item.resource_usage, name) for item in prior)
              for name in dimensions}
    proof = {"version": 1, "execution_id": execution_id, "runtime_bundle_hash": runtime.content_hash,
             "outcome_hash": sealed["outcome_hash"], "interrupted_commands": receipts,
             "original_cost": {name: getattr(profile, name) for name in dimensions},
             "cumulative_observed_cost": values,
             "scope": "same_scientific_execution_physical_attempts; excludes_other_fidelity_windows",
             "budget_settlement_changed": False, "metrics_changed": False}
    for name in dimensions:
        if name in provenance and all(name in item.resource_provenance for item in prior):
            provenance[name] = "authenticated_interrupted_training_cost:" + canonical_hash(proof)
        else:
            provenance.pop(name, None)  # A lower bound is not a complete measured cost.
    return {"resource_usage": replace(profile, **values).to_dict(),
            "resource_provenance": provenance, "proof": proof}
