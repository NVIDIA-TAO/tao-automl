# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit terminal confirmation selection, never metric ranking or resume progress."""

from __future__ import annotations

import json
from collections.abc import Mapping
import os
from pathlib import Path
import stat

from tao_automl.discovery.schema import (
    CONFIRMATION_RESERVED_METADATA_FIELDS, CheckpointPolicy, canonical_hash, canonical_json,
)
from tao_automl.discovery.store import contains_high_confidence_credential, contains_pre_final_test_measurement
from tao_automl.discovery.training_context import SelectedTrainingContext, _unique
from tao_automl.discovery.secure_io import open_directory_nofollow


def _read_metadata(path):
    """Read bounded regular metadata through one component-safe nonblocking descriptor."""
    parent = open_directory_nofollow(path.parent)
    descriptor = None
    try:
        descriptor = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=parent)
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > 65536:
            raise ValueError("unsafe or oversized confirmation metadata")
        raw = os.read(descriptor, 65537)
        after = os.fstat(descriptor)
        current = os.stat(path.name, dir_fd=parent, follow_symlinks=False)

        def stamp(item):
            return (item.st_dev, item.st_ino, item.st_mode, item.st_nlink,
                    item.st_size, item.st_mtime_ns, item.st_ctime_ns)

        if len(raw) != before.st_size or stamp(before) != stamp(after) or stamp(before) != stamp(current):
            raise ValueError("confirmation metadata changed while reading")
        return raw.decode('utf-8')
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent)


def validate_confirmation_policy(policy, problem):
    """Bind optional final seed selection prospectively, without ranking confirmation seeds."""
    if policy.confirmation_final_seed is None:
        return
    validation = problem.validation_policy
    if policy.confirmation_final_seed not in validation.finalist_seeds:
        raise ValueError("confirmation final seed must be a predeclared ValidationPolicy seed")
    if validation.generate_confirmation_folds or len(validation.confirmation_split_names) != 1:
        raise ValueError("confirmation final seed currently requires one explicit confirmation split")


def validate_confirmation_context(context, *, checkpoint_policy=None):
    """Validate counters under the independently bound selection policy.

    Metric-best selection retains its historical selected <= progress rule.
    A fixed endpoint is not chosen from a metric history: it may follow the
    last resumable save, or precede additional diagnostic progress. Both counts
    must still be positive exact integers. The protected phase caller supplies
    the policy; checkpoint metadata cannot opt into a different selection role.
    """
    if type(context) is not SelectedTrainingContext:
        raise ValueError("terminal confirmation requires the protected selected context")
    if checkpoint_policy is not None and type(checkpoint_policy) is not CheckpointPolicy:
        raise ValueError("terminal confirmation requires the typed checkpoint policy")
    fixed_endpoint = (checkpoint_policy is not None
                      and checkpoint_policy.selection_checkpoint_role == "fixed_endpoint")
    document = context.document
    try:
        metadata = [document['checkpoints'][role]['metadata'] for role in ('best', 'latest')]
        best, latest = (item['global_step'] for item in metadata)
    except (KeyError, TypeError) as exc:
        raise ValueError("terminal confirmation context lacks exact update counts") from exc
    if (type(best) is not int or type(latest) is not int or min(best, latest) <= 0
            or not fixed_endpoint and best > latest):
        raise ValueError("terminal confirmation requires positive integral selected/progress update counts")
    if any(CONFIRMATION_RESERVED_METADATA_FIELDS.intersection(item) for item in metadata):
        raise ValueError("selected context includes reserved terminal confirmation fields")


def confirmation_checkpoint(adapter, output, context, seed):
    """Verify one terminal save against the already authenticated selected duration.

    The phase evaluator, not worker metadata, supplies the original context.
    This helper grants neither phase permission nor full-state resume support.
    """
    from tao_automl.discovery.hpo_bridge import HPOBridgeError, authenticate_checkpoint_content

    if (not adapter.spec.checkpoint_policy.confirmation_selected_patterns
            or type(context) is not SelectedTrainingContext or type(seed) is not int or seed < 0):
        raise HPOBridgeError("fixed-duration confirmation requires its explicit policy and selected context")
    validate_confirmation_context(context, checkpoint_policy=adapter.spec.checkpoint_policy)
    artifacts = adapter.discover_checkpoints(output, hash_files=True)
    if len(artifacts) != 1 or artifacts[0].role != "confirmation_selected":
        raise HPOBridgeError("confirmation requires one terminal selected checkpoint and no best/progress fallback")
    artifact = artifacts[0]
    root = Path(artifact.path)
    name = adapter.spec.checkpoint_policy.metadata_filename
    if not root.is_dir() or not name:
        raise HPOBridgeError("terminal confirmation requires a metadata-bound directory checkpoint")
    # Reuse the actual directory identity representation, including its manifest.
    from tao_automl.discovery.hpo_bridge import _checkpoint_path_identity
    identity = _checkpoint_path_identity(root)
    path = root / name
    if (any(item.is_symlink() for item in (path, *path.parents))
            or not path.is_file() or path.stat().st_size > 65536):
        raise HPOBridgeError("terminal confirmation metadata is missing or unsafe")
    try:
        metadata = json.loads(_read_metadata(path), object_pairs_hook=_unique,
                              parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (ValueError, UnicodeError, OSError) as exc:
        raise HPOBridgeError("terminal confirmation metadata is malformed") from exc
    if contains_high_confidence_credential(metadata) or contains_pre_final_test_measurement(metadata):
        raise HPOBridgeError("terminal confirmation metadata contains prohibited information")
    document = context.document
    expected = document["checkpoints"]["best"]["metadata"]
    step = expected.get("global_step")
    if type(step) is not int or step <= 0:
        raise HPOBridgeError("selected confirmation duration must be an exact positive update count")
    required = {
        **{key: value for key, value in expected.items() if key != "seed"},
        "checkpoint_role": "confirmation_selected", "selection_method": "fixed_selected_update",
        "selected_context_sha256": context.canonical_fingerprint,
        "selected_configuration_hash": document["configuration_hash"],
        "global_step": step, "seed": seed, "validation_disabled": True,
        "training_completed": True, "full_state_resume_proven": False, "metric_best_score": None,
    }
    if not isinstance(metadata, dict) or any(
        key not in metadata or canonical_json(metadata[key]) != canonical_json(value)
        for key, value in required.items()
    ):
        raise HPOBridgeError("terminal confirmation metadata differs from its selected duration/context")
    if not adapter.check_checkpoint_compatibility(root).compatible:
        raise HPOBridgeError("terminal confirmation model identity is incompatible")
    authenticate_checkpoint_content(root, identity, label="terminal confirmation post-read")
    if adapter.discover_checkpoints(output, hash_files=True) != artifacts:
        raise HPOBridgeError("confirmation checkpoint changed during discovery")
    return artifact, identity


def confirmation_completion(adapter, output, context, seed):
    """Build the exact checkpoint portion of a protected completion receipt."""
    artifact, identity = confirmation_checkpoint(adapter, output, context, seed)
    return artifact, {
        "checkpoints": {"confirmation_selected": dict(identity)},
        "confirmation_selected_context_sha256": canonical_hash(context.document),
        "confirmation_seed": seed,
    }


def sealed_confirmation_identity(store, problem, recipe):
    """Authenticate export from the controller's exact seal; never fall back to an HPO artifact."""
    from tao_automl.discovery.hpo_bridge import authenticate_checkpoint_content

    validate_confirmation_policy(recipe.checkpoint_policy, problem)
    seed = recipe.checkpoint_policy.confirmation_final_seed
    if seed is None:
        raise ValueError("sealed confirmation selection requires an explicit final seed")
    status = store.status(problem.problem_id)
    manifest = store.get_artifact(problem.problem_id, "selection_manifest", "frozen")
    # Keep the ordered seal checks together; mapping access relies on short-circuiting.
    # pylint: disable-next=too-many-boolean-expressions
    if (not store.verify_audit_chain() or status.get("selection_sealed") is not True
            or not isinstance(manifest, Mapping) or canonical_hash(manifest) != status.get("selection_manifest_hash")
            or manifest.get("problem_fingerprint") != problem.canonical_fingerprint
            or recipe.recipe_id not in manifest.get("recipe_ids", ())):
        raise ValueError("confirmation export requires the unchanged protected selection seal")
    selected = manifest.get("selected_checkpoints", {}).get(recipe.recipe_id)
    # One conjunctive checkpoint-policy boundary, with no fallback identity.
    # pylint: disable-next=too-many-boolean-expressions
    if (not isinstance(selected, Mapping) or selected.get("selection_method") != "fixed_selected_update"
            or type(selected.get("confirmation_seed")) is not int or selected["confirmation_seed"] != seed
            or selected.get("recipe_content_hash") != recipe.content_hash
            or selected.get("checkpoint_latest") is not None
            or selected.get("checkpoint_latest_identity") is not None):
        raise ValueError("sealed confirmation checkpoint policy/recipe/seed differs")
    record = next((item for item in store.list_experiments(
        problem.problem_id, recipe_id=recipe.recipe_id, phase="confirmation", for_selection=True,
    ) if item.experiment_id == selected.get("confirmation_experiment_id")), None)
    if (record is None or record.status.value != "completed" or record.seed != seed
            or record.checkpoint_best != selected.get("checkpoint_best")
            or canonical_hash(record) != selected.get("confirmation_experiment_sha256")):
        raise ValueError("sealed confirmation result is missing, failed or changed")
    payload = {key: value for key, value in selected.items() if key != "identity_hash"}
    if canonical_hash(payload) != selected.get("identity_hash"):
        raise ValueError("sealed confirmation selection identity is malformed")
    return authenticate_checkpoint_content(
        selected["checkpoint_best"], selected["checkpoint_best_identity"], label="sealed confirmation export",
    )
