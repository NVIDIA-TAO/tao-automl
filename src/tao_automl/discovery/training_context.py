# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Protected selected-training metadata projection, never execution authority."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tao_automl.discovery.schema import ProblemSpec, RecipeBundle, canonical_hash, canonical_json
from tao_automl.discovery.store import contains_high_confidence_credential, contains_pre_final_test_measurement


class SelectedTrainingContextError(ValueError):
    """Selected metadata is missing, changed, unbound or outside the opt-in contract."""


@dataclass(frozen=True, slots=True)
class SelectedTrainingContext:
    """Immutable controller projection with private reauthentication inputs.

    Like the selected configuration, this is supplied by the protected phase
    caller, not deserialized from research output. It grants no permission.
    Only ``document`` is mounted; private checkpoint paths never enter it.
    """

    document_json: str
    checkpoint_paths: tuple[str, str]
    checkpoint_identities_json: tuple[str, str]
    checkpoint_root: str

    @property
    def document(self) -> dict[str, Any]:
        """Return a detached, minimal, finite JSON projection."""
        return json.loads(self.document_json)

    @property
    def canonical_fingerprint(self) -> str:
        """Bind every public context field without private execution locations."""
        return canonical_hash(self.document)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise SelectedTrainingContextError("duplicate checkpoint metadata field")
        result[key] = value
    return result


def _safe_directory(path: str, root: str) -> Path:
    value, parent = Path(path), Path(root)
    if (not value.is_absolute() or not parent.is_absolute() or ".." in value.parts
            or ".." in parent.parts or not value.is_relative_to(parent)):
        raise SelectedTrainingContextError("selected checkpoint is outside its authenticated workspace")
    if any(item.is_symlink() for item in (value, *value.parents)) or not value.is_dir():
        raise SelectedTrainingContextError("selected metadata requires a nonsymlinked directory checkpoint")
    return value


def _metadata_fields(bundle: RecipeBundle, problem: ProblemSpec) -> tuple[str, ...]:
    fields = bundle.checkpoint_policy.selected_training_metadata_fields
    if not fields or len(fields) > 32:
        raise SelectedTrainingContextError("operator must explicitly whitelist between one and 32 metadata fields")
    forbidden = {"test", "final", "heldout", "holdout", "validation", "evaluation", "metrics", "metric",
                 "loss", "score", "scores", "path", "paths", "authority", "authorization", "token", "secret",
                 "password", "api_key", "permission", "permissions", "capability", "capabilities",
                 *(item.name.casefold() for item in (problem.primary_metric, *problem.secondary_metrics))}
    for name in fields:
        parts = set(re.split(r"[._/-]+", name.casefold()))
        if parts & forbidden or name.casefold() in forbidden or "api_key" in name.casefold().split("."):
            raise SelectedTrainingContextError("metadata whitelist contains a measurement, path or authority field")
    return fields


def _projection(path, identity, root, bundle, fields):
    # Lazy import keeps the bridge/context dependency acyclic.
    from tao_automl.discovery.hpo_bridge import authenticate_checkpoint_content

    directory = _safe_directory(path, root)
    authenticate_checkpoint_content(directory, identity, label="selected training context")
    filename = bundle.checkpoint_policy.metadata_filename
    if filename is None:
        raise SelectedTrainingContextError("selected training metadata filename is undeclared")
    metadata = directory / filename
    if (any(item.is_symlink() for item in (metadata, *metadata.parents))
            or not metadata.is_file() or metadata.stat().st_size > 65536):
        raise SelectedTrainingContextError("directory-contained metadata is missing, unsafe or oversized")
    try:
        document = json.loads(metadata.read_text(encoding="utf-8"), object_pairs_hook=_unique,
                              parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (UnicodeError, ValueError) as exc:
        raise SelectedTrainingContextError("selected checkpoint metadata is malformed") from exc
    if (not isinstance(document, Mapping) or contains_pre_final_test_measurement(document)
            or contains_high_confidence_credential(document)):
        raise SelectedTrainingContextError("selected checkpoint metadata contains prohibited observations")
    projected = {}
    for name in fields:
        value = document
        for part in name.split("."):
            if not isinstance(value, Mapping) or part not in value:
                raise SelectedTrainingContextError("required selected metadata field is absent: " + name)
            value = value[part]
        if type(value) not in (str, int, float, bool) or isinstance(value, float) and not math.isfinite(value):
            raise SelectedTrainingContextError("selected metadata must contain finite scalar fields: " + name)
        if isinstance(value, str) and ("/" in value or "\\" in value or not value):
            raise SelectedTrainingContextError("selected metadata cannot expose an input path")
        projected[name] = value
    authenticate_checkpoint_content(directory, identity, label="selected training context post-read")
    return {"sha256": identity["sha256"], "size_bytes": identity["size_bytes"], "metadata": projected}


def build_selected_training_context(
    bundle: RecipeBundle, configuration: Mapping[str, Any], problem: ProblemSpec, *,
    origin: str, source_record_hash: str, source_stage_hash: str,
    trial: Mapping[str, Any], checkpoint_root: Path,
) -> SelectedTrainingContext:
    """Project only declared fields after the controller authenticates origin records."""
    from tao_automl.discovery.hpo_bridge import _materialize_trial_model_identity

    if origin not in {"full_hpo", "baseline_verification"}:
        raise SelectedTrainingContextError("selected metadata must originate before confirmation/final evaluation")
    if any(not re.fullmatch(r"[0-9a-f]{64}", value) for value in (source_record_hash, source_stage_hash)):
        raise SelectedTrainingContextError("immutable source record and completed-stage hashes are required")
    fields = _metadata_fields(bundle, problem)
    execution_config, _fingerprint = _materialize_trial_model_identity(bundle, configuration)
    paths, identities, checkpoints = [], [], {}
    for role in ("best", "latest"):
        path, identity = trial.get("checkpoint_" + role), trial.get("checkpoint_" + role + "_identity")
        if not isinstance(path, str) or not isinstance(identity, Mapping):
            raise SelectedTrainingContextError("selected and progress checkpoint attestations are required")
        checkpoints[role] = _projection(path, identity, str(checkpoint_root), bundle, fields)
        paths.append(path)
        identities.append(canonical_json(identity))
    if paths[0] == paths[1]:
        raise SelectedTrainingContextError("selected and progress checkpoint directories must be distinct")
    document = {"version": 1, "origin": origin, "problem_fingerprint": problem.canonical_fingerprint,
                "recipe_id": bundle.recipe_id, "recipe_content_hash": bundle.content_hash,
                "configuration_hash": canonical_hash(execution_config),
                "source_patch_plugin_hash": bundle.source_patch_plugin_hash,
                "source_record_hash": source_record_hash, "source_stage_hash": source_stage_hash,
                "metadata_fields": list(fields), "checkpoints": checkpoints}
    return SelectedTrainingContext(canonical_json(document), tuple(paths), tuple(identities), str(checkpoint_root))


def validate_selected_training_context(context, bundle, configuration, problem) -> Mapping[str, Any]:
    """Reauthenticate exact selected inputs before cache lookup or sandbox dispatch."""
    if type(context) is not SelectedTrainingContext:
        raise SelectedTrainingContextError("selected training context must come from the protected controller")
    document = context.document
    trial = {"checkpoint_" + role: path for role, path in zip(("best", "latest"), context.checkpoint_paths)}
    trial.update({"checkpoint_" + role + "_identity": json.loads(identity)
                  for role, identity in zip(("best", "latest"), context.checkpoint_identities_json)})
    expected = build_selected_training_context(
        bundle, configuration, problem, origin=document["origin"],
        source_record_hash=document["source_record_hash"], source_stage_hash=document["source_stage_hash"],
        trial=trial, checkpoint_root=Path(context.checkpoint_root),
    )
    if expected.document_json != context.document_json:
        raise SelectedTrainingContextError("selected training context differs from authenticated phase inputs")
    return expected.document
