# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic static and bounded-runtime feasibility gates for recipes."""

from __future__ import annotations

import ast
import datetime as dt
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import stat
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Protocol

from tao_automl.discovery.adapter import (
    AdapterError,
    CheckpointArtifact,
    CommandTrainerAdapter,
    TrainerAdapter,
)
from tao_automl.discovery.bounded_subprocess import (
    ABSOLUTE_MAX_CAPTURE_BYTES,
    DEFAULT_MAX_CAPTURE_BYTES,
    SubprocessOutputLimitExceeded,
    run_bounded_subprocess,
    text_output_overflow,
    validate_capture_limit,
)
from tao_automl.discovery.compiler import (
    RecipeCompilationError,
    _aggregate_checkpoint_shape_effect,
    _authenticate_registered_plugins,
    _bind_config_surfaces,
    _parse_config_bytes,
    _resolved_config_relative_path,
    _validate_extension_materialization,
    compiled_source_identity,
)
from tao_automl.discovery.config_extensions import resolve_recipe_parameter_extensions
from tao_automl.discovery.contract_evidence import filter_contract_evidence
from tao_automl.discovery.dependency import (
    DependencyResolutionError,
    authenticate_dependency_environment,
    prepare_dependency_runtime_command,
    validate_and_issue_resolution_receipt,
)
from tao_automl.discovery.isolation import (
    HoldoutBoundary,
    IsolationError,
    build_empty_root_sandbox,
    write_sandbox_manifest,
    _SECRET_ENV_NAME,
    _SECRET_ENV_VALUE,
)
from tao_automl.discovery.evidence import (
    EvidenceKind,
    EvidenceRecord,
    authenticated_source_evidence_ids,
    validate_evidence_provenance,
)
from tao_automl.discovery.hpo_bridge import HPOBridgeError, build_external_search_schema
from tao_automl.discovery.remote_namespace import PreparedRemoteNamespace
from tao_automl.discovery.schema import (
    CheckpointShapeEffect,
    ExperimentPlan,
    ImplementationKind,
    OperationalContract,
    ParameterKind,
    ProblemSpec,
    RecipeBundle,
    ResearchProposal,
    ResourceProfile,
    _is_finite_integral_number,
    canonical_hash,
    canonical_json,
    resource_requirement_shortfalls,
    validate_implementation_mechanism,
)
from tao_automl.discovery.secure_io import atomic_write_text, open_directory_nofollow
from tao_automl.discovery.trusted_invocation import (
    TrustedFeasibilityContext, PreparedTrustedCommand, PreparedTrustedFeasibility,
    PreparedLocalTrustedFeasibility, LOCAL_PREPARATION_PROTOCOL,
)
from tao_automl.discovery.store import (
    sanitize_persisted_command_argv,
    sanitize_persisted_diagnostic,
    sanitize_persisted_diagnostic_payload,
)


def _lexical_absolute_path(path: str | Path) -> Path:
    """Return an absolute normalized path without resolving symbolic links."""
    try:
        return Path(os.path.abspath(os.fspath(Path(path).expanduser())))
    except (OSError, TypeError, ValueError) as exc:
        raise IsolationError("recipe filesystem path is invalid") from exc


def _recipe_output_layout(bundle: RecipeBundle) -> tuple[Path, Path, Path]:
    """Authenticate the compiler-owned lexical source/output layout."""
    source = _lexical_absolute_path(bundle.isolated_source_path)
    output = _lexical_absolute_path(bundle.output_root)
    recipe_root = output.parent
    if (
        recipe_root.name != bundle.recipe_id
        or recipe_root.parent.name != "recipes"
        or output != recipe_root / "outputs"
        or source != recipe_root / "source"
    ):
        raise IsolationError(
            "bundle source/output paths are outside the compiler-owned recipe layout"
        )
    return recipe_root, source, output


def _gate_output_namespace(executor: Any) -> str | None:
    """Only a trusted executor may select a durable physical-attempt namespace."""
    value = getattr(executor, "feasibility_output_namespace", None)
    if value is not None and (not isinstance(value, str) or len(value) != 64
                              or any(character not in "0123456789abcdef" for character in value)):
        raise IsolationError("feasibility output namespace must be an authenticated digest")
    return value


def _feasibility_output_root(bundle: RecipeBundle, executor: Any) -> Path:
    """Keep retries separate without moving compiler-owned source/configuration."""
    _, _, output = _recipe_output_layout(bundle)
    namespace = _gate_output_namespace(executor)
    root = output / "feasibility"
    return root if namespace is None else root / "attempts" / namespace


def _authenticate_confined_directory(
    directory: str | Path,
    *,
    boundary: Path,
    create: bool,
    label: str,
) -> Path:
    """Open every path component without following links and enforce containment."""
    candidate = _lexical_absolute_path(directory)
    lexical_boundary = _lexical_absolute_path(boundary)
    if candidate != lexical_boundary and lexical_boundary not in candidate.parents:
        raise IsolationError(f"{label} escaped its lexical boundary")
    boundary_descriptor = -1
    candidate_descriptor = -1
    try:
        boundary_descriptor = open_directory_nofollow(
            lexical_boundary, create=create, mode=0o700
        )
        candidate_descriptor = open_directory_nofollow(
            candidate, create=create, mode=0o700
        )
        boundary_metadata = os.fstat(boundary_descriptor)
        candidate_metadata = os.fstat(candidate_descriptor)
        for metadata, description in (
            (boundary_metadata, "boundary"),
            (candidate_metadata, "candidate"),
        ):
            if (
                not stat.S_ISDIR(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
                or stat.S_IMODE(metadata.st_mode) & 0o022
            ):
                raise IsolationError(
                    f"{label} {description} is not owner controlled"
                )
        resolved_boundary = lexical_boundary.resolve(strict=True)
        resolved_candidate = candidate.resolve(strict=True)
        if (
            resolved_boundary != lexical_boundary
            or resolved_candidate != candidate
            or (
                resolved_candidate != resolved_boundary
                and resolved_boundary not in resolved_candidate.parents
            )
        ):
            raise IsolationError(f"{label} escaped its authenticated boundary")
        # Bind the lexical names returned to command construction to the same
        # inodes that passed the component-wise no-follow traversal.  This
        # closes a rename-and-replace window between the descriptor opens and
        # the subsequent high-level Path/command use.
        observed_boundary = os.stat(lexical_boundary, follow_symlinks=False)
        observed_candidate = os.stat(candidate, follow_symlinks=False)
        if (
            (observed_boundary.st_dev, observed_boundary.st_ino)
            != (boundary_metadata.st_dev, boundary_metadata.st_ino)
            or (observed_candidate.st_dev, observed_candidate.st_ino)
            != (candidate_metadata.st_dev, candidate_metadata.st_ino)
        ):
            raise IsolationError(f"{label} identity changed during authentication")
    except OSError as exc:
        raise IsolationError(f"{label} contains an unsafe filesystem component") from exc
    finally:
        if candidate_descriptor >= 0:
            os.close(candidate_descriptor)
        if boundary_descriptor >= 0:
            os.close(boundary_descriptor)
    return candidate


def _authenticate_output_directory(
    bundle: RecipeBundle,
    directory: str | Path,
    *,
    create: bool,
) -> Path:
    """Authenticate one writable directory beneath the immutable recipe output."""
    _, _, output = _recipe_output_layout(bundle)
    return _authenticate_confined_directory(
        directory,
        boundary=output,
        create=create,
        label="recipe output directory",
    )


def _authenticate_source_directory(bundle: RecipeBundle) -> Path:
    """Authenticate the isolated source root without following any component."""
    recipe_root, source, _output = _recipe_output_layout(bundle)
    return _authenticate_confined_directory(
        source,
        boundary=recipe_root,
        create=False,
        label="isolated recipe source",
    )


def _authenticate_sandbox_manifest_path(
    bundle: RecipeBundle,
    manifest_path: str | Path,
) -> Path:
    """Authenticate a sandbox manifest parent before any command can execute."""
    recipe_root, _source, output = _recipe_output_layout(bundle)
    candidate = _lexical_absolute_path(manifest_path)
    parent = candidate.parent
    control_root = recipe_root / "sandbox-manifests"
    if parent == control_root:
        _authenticate_confined_directory(
            parent,
            boundary=recipe_root,
            create=True,
            label="sandbox manifest directory",
        )
    elif parent == output or output in parent.parents:
        _authenticate_output_directory(bundle, parent, create=False)
    else:
        raise IsolationError("sandbox manifest escaped the recipe control boundary")
    return candidate


def _read_bounded_regular_file_nofollow(
    path: str | Path,
    *,
    maximum_bytes: int,
    label: str,
) -> bytes:
    """Read one owner-controlled regular file through a no-follow descriptor."""
    candidate = _lexical_absolute_path(path)
    if maximum_bytes <= 0:
        raise ValueError("bounded file limit must be positive")
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise OSError(f"{label} requires O_NOFOLLOW")
    parent_descriptor = open_directory_nofollow(candidate.parent)
    descriptor = -1
    try:
        descriptor = os.open(
            candidate.name,
            os.O_RDONLY | nofollow,
            dir_fd=parent_descriptor,
        )
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1
            or before.st_uid != os.geteuid()
            or before.st_mode & 0o022
        ):
            raise OSError(f"{label} is not an owner-controlled regular file")
        if before.st_size > maximum_bytes:
            raise ValueError(f"{label} exceeds {maximum_bytes} bytes")
        blocks: list[bytes] = []
        size = 0
        while True:
            block = os.read(descriptor, min(65_536, maximum_bytes + 1 - size))
            if not block:
                break
            blocks.append(block)
            size += len(block)
            if size > maximum_bytes:
                raise ValueError(f"{label} exceeds {maximum_bytes} bytes")
        after = os.fstat(descriptor)
        before_identity = (
            before.st_dev,
            before.st_ino,
            before.st_mode,
            before.st_nlink,
            before.st_uid,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        )
        after_identity = (
            after.st_dev,
            after.st_ino,
            after.st_mode,
            after.st_nlink,
            after.st_uid,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        )
        if before_identity != after_identity:
            raise OSError(f"{label} changed while it was read")
        return b"".join(blocks)
    except OSError as exc:
        raise OSError(f"{label} is unsafe or unavailable") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        os.close(parent_descriptor)


def _authenticated_compiled_config(
    bundle: RecipeBundle,
    adapter: TrainerAdapter,
) -> tuple[Path, bytes]:
    """Authenticate and semantically verify the compiler-owned recipe config."""
    recipe_root, _source, _output = _recipe_output_layout(bundle)
    relative_candidates = tuple(sorted(
        relative
        for relative in bundle.compiler_control_hashes
        if relative in {
            "config/resolved_config.json",
            "config/resolved_config.yaml",
        }
    ))
    if len(relative_candidates) != 1:
        raise IsolationError(
            "recipe must authenticate exactly one resolved JSON or YAML configuration"
        )
    relative = relative_candidates[0]
    expected_relative = _resolved_config_relative_path(adapter)
    if relative != expected_relative:
        raise IsolationError(
            "compiled configuration format disagrees with the trainer adapter"
        )
    config_path = recipe_root / relative
    _authenticate_confined_directory(
        config_path.parent,
        boundary=recipe_root,
        create=False,
        label="compiled configuration directory",
    )
    try:
        raw = _read_bounded_regular_file_nofollow(
            config_path,
            maximum_bytes=4_194_304,
            label="compiled configuration",
        )
        parsed = _parse_config_bytes(
            raw,
            "json" if config_path.suffix.casefold() == ".json" else "yaml",
        )
    except (OSError, RecipeCompilationError, TypeError, ValueError) as exc:
        raise IsolationError(f"compiled configuration is unsafe: {exc}") from exc
    actual_hash = canonical_hash(parsed)
    if actual_hash != canonical_hash(bundle.resolved_base_config):
        raise IsolationError(
            "compiled configuration differs from the immutable RecipeBundle"
        )
    control_hash = canonical_hash({
        "resolved_config": parsed,
        "serialized_sha256": hashlib.sha256(raw).hexdigest(),
    })
    if bundle.compiler_control_hashes.get(relative) != control_hash:
        raise IsolationError(
            "compiled configuration differs from the compiler control manifest"
        )
    return config_path, raw


def _verify_compiled_config_snapshot(
    bundle: RecipeBundle,
    adapter: TrainerAdapter,
    snapshot_path: Path,
) -> None:
    """Verify the private snapshot mounted into an untrusted trainer command."""
    recipe_root, _source, _output = _recipe_output_layout(bundle)
    expected_hash = canonical_hash(bundle.resolved_base_config)
    expected_suffix = Path(_resolved_config_relative_path(adapter)).suffix
    expected = (
        recipe_root
        / "authenticated-config"
        / f"resolved_config-{expected_hash}{expected_suffix}"
    )
    if snapshot_path != expected:
        raise IsolationError("authenticated configuration snapshot path changed")
    _authenticate_confined_directory(
        snapshot_path.parent,
        boundary=recipe_root,
        create=False,
        label="authenticated configuration snapshot directory",
    )
    try:
        raw = _read_bounded_regular_file_nofollow(
            snapshot_path,
            maximum_bytes=4_194_304,
            label="authenticated configuration snapshot",
        )
        parsed = _parse_config_bytes(
            raw,
            "json" if expected_suffix == ".json" else "yaml",
        )
    except (OSError, RecipeCompilationError, TypeError, ValueError) as exc:
        raise IsolationError(
            f"authenticated configuration snapshot is unsafe: {exc}"
        ) from exc
    if canonical_hash(parsed) != expected_hash:
        raise IsolationError(
            "authenticated configuration snapshot differs from the RecipeBundle"
        )
    relative = _resolved_config_relative_path(adapter)
    snapshot_control_hash = canonical_hash({
        "resolved_config": parsed,
        "serialized_sha256": hashlib.sha256(raw).hexdigest(),
    })
    if bundle.compiler_control_hashes.get(relative) != snapshot_control_hash:
        raise IsolationError(
            "authenticated configuration snapshot differs from compiler bytes"
        )


def _materialize_compiled_config_snapshot(
    bundle: RecipeBundle,
    adapter: TrainerAdapter,
) -> Path:
    """Copy authenticated config bytes into a private content-addressed mount."""
    source_path, raw = _authenticated_compiled_config(bundle, adapter)
    recipe_root, _source, _output = _recipe_output_layout(bundle)
    expected_hash = canonical_hash(bundle.resolved_base_config)
    snapshot_root = _authenticate_confined_directory(
        recipe_root / "authenticated-config",
        boundary=recipe_root,
        create=True,
        label="authenticated configuration snapshot directory",
    )
    snapshot_path = (
        snapshot_root
        / f"resolved_config-{expected_hash}{source_path.suffix.casefold()}"
    )
    try:
        atomic_write_text(
            snapshot_path,
            raw.decode("utf-8"),
            mode=stat.S_IRUSR,
        )
    except (OSError, UnicodeDecodeError) as exc:
        raise IsolationError(
            f"could not publish authenticated configuration snapshot: {exc}"
        ) from exc
    _verify_compiled_config_snapshot(bundle, adapter, snapshot_path)
    return snapshot_path


class GateStatus(str, Enum):
    """Outcome of one named feasibility check."""

    PASSED = "passed"
    FAILED = "failed"
    NOT_APPLICABLE = "not_applicable"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class GateResult:
    """Auditable outcome including bounded resource consumption."""

    name: str
    status: GateStatus
    required: bool
    reason: str
    duration_seconds: float = 0.0
    command_argv: tuple[str, ...] = ()
    stdout_tail: str = ""
    stderr_tail: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)
    resource_usage: ResourceProfile = ResourceProfile()
    resource_provenance: Mapping[str, str] = field(default_factory=dict)
    execution_evidence: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Freeze accounting and quarantine sensitive command diagnostics."""
        provenance, evidence = _freeze_command_accounting(
            self.resource_usage,
            self.resource_provenance,
            self.execution_evidence,
        )
        safe_provenance = {
            name: sanitize_persisted_diagnostic(source)
            for name, source in provenance.items()
        }
        safe_evidence = sanitize_persisted_diagnostic_payload(evidence)
        object.__setattr__(
            self, "reason", sanitize_persisted_diagnostic(self.reason)
        )
        object.__setattr__(
            self, "command_argv", sanitize_persisted_command_argv(self.command_argv)
        )
        object.__setattr__(
            self, "stdout_tail", sanitize_persisted_diagnostic(self.stdout_tail)
        )
        object.__setattr__(
            self, "stderr_tail", sanitize_persisted_diagnostic(self.stderr_tail)
        )
        object.__setattr__(
            self,
            "details",
            MappingProxyType(sanitize_persisted_diagnostic_payload(self.details)),
        )
        object.__setattr__(
            self, "resource_provenance", MappingProxyType(safe_provenance)
        )
        object.__setattr__(
            self, "execution_evidence", MappingProxyType(safe_evidence)
        )

    @property
    def passed(self) -> bool:
        """Return whether this gate permits the recipe to continue."""
        return self.status in {GateStatus.PASSED, GateStatus.NOT_APPLICABLE}

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe audit record."""
        return {
            "name": self.name,
            "status": self.status.value,
            "required": self.required,
            "reason": self.reason,
            "duration_seconds": self.duration_seconds,
            "command_argv": list(self.command_argv),
            "stdout_tail": self.stdout_tail,
            "stderr_tail": self.stderr_tail,
            "details": dict(self.details),
            "resource_usage": self.resource_usage.to_dict(),
            "resource_provenance": dict(self.resource_provenance),
            "execution_evidence": dict(self.execution_evidence),
        }


def _validate_metric_observation_fields(observation, *, label: str, role: str) -> None:
    """Validate shared metric/checkpoint fields without changing their semantic role."""
    if type(observation.schema_version) is not int or observation.schema_version != 1:
        raise ValueError(f"{label} schema_version must be 1")
    for name in ("metric_name", "split_name"):
        value = getattr(observation, name)
        if not isinstance(value, str) or not value.strip() or "\n" in value:
            raise ValueError(f"{label} {name} is invalid")
    if (isinstance(observation.value, bool)
            or not isinstance(observation.value, (int, float))
            or not math.isfinite(float(observation.value))):
        raise ValueError(f"{label} value must be finite")
    if observation.checkpoint_role != role:
        raise ValueError(f"{label} must name the {role} checkpoint role")
    relative = PurePosixPath(observation.checkpoint_relative_path)
    if (relative.is_absolute() or not relative.parts
            or any(part in {"", ".", ".."} for part in relative.parts)
            or relative.as_posix() != observation.checkpoint_relative_path):
        raise ValueError(f"{label} checkpoint path must be normalized and relative")
    if (not isinstance(observation.checkpoint_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", observation.checkpoint_sha256) is None):
        raise ValueError(f"{label} checkpoint_sha256 must be lowercase SHA-256")
    object.__setattr__(observation, "value", float(observation.value))


@dataclass(frozen=True)
class TrainingMetricObservation:
    """Typed training-side metric bound to one exact selection checkpoint."""

    schema_version: int
    metric_name: str
    value: float
    split_name: str
    checkpoint_role: str
    checkpoint_relative_path: str
    checkpoint_sha256: str

    def __post_init__(self) -> None:
        """Reject ambiguous, non-finite, or unbound metric observations."""
        _validate_metric_observation_fields(
            self, label="training metric observation", role="metric_best",
        )

    @classmethod
    def from_mapping(cls, value: Any) -> TrainingMetricObservation:
        """Parse the exact trusted-harness contract without coercing fields."""
        if not isinstance(value, Mapping):
            raise ValueError("training_metric_observation must be an object")
        expected = {
            "schema_version",
            "metric_name",
            "value",
            "split_name",
            "checkpoint_role",
            "checkpoint_relative_path",
            "checkpoint_sha256",
        }
        if set(value) != expected:
            missing = sorted(expected - set(value))
            extra = sorted(set(value) - expected)
            raise ValueError(
                "training_metric_observation schema mismatch; "
                f"missing={missing}, extra={extra}"
            )
        return cls(**{name: value[name] for name in expected})

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe parity audit record."""
        return {
            "schema_version": self.schema_version,
            "metric_name": self.metric_name,
            "value": self.value,
            "split_name": self.split_name,
            "checkpoint_role": self.checkpoint_role,
            "checkpoint_relative_path": self.checkpoint_relative_path,
            "checkpoint_sha256": self.checkpoint_sha256,
        }


@dataclass(frozen=True)
class FixedEndpointMetricObservation:
    """Trusted reference evaluation outside TRAIN, not a training-time metric.

    Only the pinned feasibility harness may emit this record. The boundary hash
    retains its actual isolated reference-evaluation receipt; a caller-supplied
    hash is not a runtime permission or independent proof of isolation.
    """

    schema_version: int
    metric_name: str
    value: float
    split_name: str
    checkpoint_role: str
    checkpoint_relative_path: str
    checkpoint_sha256: str
    evaluator_fingerprint: str
    evaluation_boundary_sha256: str

    def __post_init__(self) -> None:
        """Require a distinct endpoint role and exact evaluator/boundary identities."""
        _validate_metric_observation_fields(
            self, label="fixed endpoint metric observation", role="fixed_endpoint",
        )
        if (not isinstance(self.evaluator_fingerprint, str) or not self.evaluator_fingerprint.strip()
                or "\n" in self.evaluator_fingerprint):
            raise ValueError("fixed endpoint metric observation evaluator_fingerprint is invalid")
        if (not isinstance(self.evaluation_boundary_sha256, str)
                or re.fullmatch(r"[0-9a-f]{64}", self.evaluation_boundary_sha256) is None):
            raise ValueError("fixed endpoint metric observation evaluation_boundary_sha256 must be lowercase SHA-256")

    @classmethod
    def from_mapping(cls, value: Any) -> FixedEndpointMetricObservation:
        """Parse the exact isolated-reference contract without coercion."""
        expected = {
            "schema_version", "metric_name", "value", "split_name", "checkpoint_role",
            "checkpoint_relative_path", "checkpoint_sha256", "evaluator_fingerprint",
            "evaluation_boundary_sha256",
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise ValueError("fixed_endpoint_metric_observation schema mismatch")
        return cls(**{name: value[name] for name in expected})

    def to_dict(self) -> dict[str, Any]:
        """Retain provenance without claiming a metric-best or training-time value."""
        return {
            "schema_version": self.schema_version, "metric_name": self.metric_name,
            "value": self.value, "split_name": self.split_name,
            "checkpoint_role": self.checkpoint_role,
            "checkpoint_relative_path": self.checkpoint_relative_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "evaluator_fingerprint": self.evaluator_fingerprint,
            "evaluation_boundary_sha256": self.evaluation_boundary_sha256,
        }


@dataclass(frozen=True)
class FeasibilityReport:
    """Complete, ordered feasibility report for one immutable recipe."""

    recipe_id: str
    bundle_hash: str
    started_at: str
    completed_at: str
    results: tuple[GateResult, ...]

    @property
    def eligible(self) -> bool:
        """Return whether every required gate passed or was not applicable."""
        return all(result.passed or not result.required for result in self.results)

    @property
    def exact_failure_reasons(self) -> tuple[str, ...]:
        """Return every required-gate failure without discarding detail."""
        return tuple(
            f"{result.name}: {result.reason}"
            for result in self.results
            if result.required and not result.passed
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe report representation."""
        return {
            "recipe_id": self.recipe_id,
            "bundle_hash": self.bundle_hash,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "eligible": self.eligible,
            "exact_failure_reasons": list(self.exact_failure_reasons),
            "results": [result.to_dict() for result in self.results],
        }


@dataclass(frozen=True)
class GatePolicy:
    """Trusted operator policy; it is not part of the LLM ExperimentPlan."""

    run_runtime: bool = True
    run_evaluation_parser: bool = True
    command_timeout_seconds: float = 120.0
    max_output_chars: int = 8_000
    max_capture_bytes: int = DEFAULT_MAX_CAPTURE_BYTES
    formatting_commands: tuple[tuple[str, ...], ...] = ()
    static_analysis_commands: tuple[tuple[str, ...], ...] = ()
    focused_test_commands: tuple[tuple[str, ...], ...] = ()
    focused_recipe_context: bool = False
    evaluator_parity_absolute_tolerance: float = 1e-12
    evaluator_parity_relative_tolerance: float = 1e-12
    required_smoke_checks: tuple[str, ...] = (
        "imports",
        "configuration_resolution",
        "model_construction",
        "dataset_loader_construction",
        "one_batch_forward",
        "finite_loss",
        "backward_pass",
        "optimizer_step",
        "checkpoint_save",
        "checkpoint_reload",
        "full_state_resume",
        "scheduler_horizon_preserved",
        "evaluator_parity",
    )
    allowed_inherited_environment: tuple[str, ...] = (
        "PATH",
        "PYTHONPATH",
        "LD_LIBRARY_PATH",
        "CUDA_VISIBLE_DEVICES",
        "LANG",
        "LC_ALL",
        "TMPDIR",
    )
    tool_environment: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate trusted command, timeout, and environment policy."""
        for name in ("evaluator_parity_absolute_tolerance", "evaluator_parity_relative_tolerance"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative")
        if type(self.focused_recipe_context) is not bool:
            raise ValueError("focused_recipe_context must be a boolean")
        if self.focused_recipe_context and not self.focused_test_commands:
            raise ValueError("focused_recipe_context requires an operator focused command")
        if not isinstance(self.tool_environment, Mapping) or len(self.tool_environment) > 128:
            raise ValueError("gate tool_environment must be a bounded object")
        for name, value in self.tool_environment.items():
            # Preserve ordered type/size/secret checks before admitting environment values.
            # pylint: disable-next=too-many-boolean-expressions
            if (not isinstance(name, str) or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None
                    or not isinstance(value, str) or len(value.encode()) > 65536
                    or any(char in value for char in "\x00\r\n")
                    or _SECRET_ENV_NAME.search(name) or _SECRET_ENV_VALUE.search(value)):
                raise ValueError("gate tool_environment must contain credential-free scalar strings")
        object.__setattr__(self, "tool_environment", MappingProxyType(dict(self.tool_environment)))
        if (
            isinstance(self.command_timeout_seconds, bool)
            or not isinstance(self.command_timeout_seconds, (int, float))
            or not math.isfinite(float(self.command_timeout_seconds))
            or self.command_timeout_seconds <= 0
        ):
            raise ValueError("gate command timeout must be finite and positive")
        if (
            isinstance(self.max_output_chars, bool)
            or not isinstance(self.max_output_chars, int)
            or self.max_output_chars <= 0
        ):
            raise ValueError("gate maximum output length must be a positive integer")
        try:
            validate_capture_limit(self.max_capture_bytes)
        except ValueError as exc:
            raise ValueError("gate maximum capture size is invalid") from exc
        if self.max_capture_bytes < self.max_output_chars:
            raise ValueError(
                "gate maximum capture size cannot be smaller than its diagnostic tail"
            )
        for group in (
            self.formatting_commands,
            self.static_analysis_commands,
            self.focused_test_commands,
        ):
            for argv in group:
                if not argv:
                    raise ValueError("configured gate commands must have non-empty argv")
                if any(
                    not isinstance(token, str)
                    or not token
                    or "\x00" in token
                    or "\n" in token
                    for token in argv
                ):
                    raise ValueError(
                        "configured gate argv must contain non-empty single-line strings"
                    )
                _reject_shell_command(argv)
        if len(set(self.required_smoke_checks)) != len(self.required_smoke_checks):
            raise ValueError("required smoke checks must not contain duplicates")
        if any(
            not isinstance(name, str) or not name or "\n" in name or "\x00" in name
            for name in self.required_smoke_checks
        ):
            raise ValueError("required smoke checks must be non-empty single-line strings")
        if len(set(self.allowed_inherited_environment)) != len(
            self.allowed_inherited_environment
        ):
            raise ValueError("allowed inherited environment must not contain duplicates")
        if any(
            not isinstance(name, str)
            or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None
            for name in self.allowed_inherited_environment
        ):
            raise ValueError("allowed inherited environment contains an invalid variable name")

    def to_dict(self) -> dict[str, Any]:
        """Return every behavior-authorizing policy field canonically."""
        return {
            "run_runtime": self.run_runtime,
            "run_evaluation_parser": self.run_evaluation_parser,
            "command_timeout_seconds": float(self.command_timeout_seconds),
            "max_output_chars": self.max_output_chars,
            "max_capture_bytes": self.max_capture_bytes,
            "formatting_commands": [list(argv) for argv in self.formatting_commands],
            "static_analysis_commands": [
                list(argv) for argv in self.static_analysis_commands
            ],
            "focused_test_commands": [
                list(argv) for argv in self.focused_test_commands
            ],
            **({"focused_recipe_context": True} if self.focused_recipe_context else {}),
            **{name: float(getattr(self, name)) for name in (
                "evaluator_parity_absolute_tolerance", "evaluator_parity_relative_tolerance"
            ) if getattr(self, name) != 1e-12},
            **({"tool_environment": dict(self.tool_environment)} if self.tool_environment else {}),
            "required_smoke_checks": list(self.required_smoke_checks),
            "allowed_inherited_environment": list(
                self.allowed_inherited_environment
            ),
        }

    @property
    def canonical_fingerprint(self) -> str:
        """Bind stage caches to the complete trusted gate policy."""
        return canonical_hash(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> GatePolicy:
        """Parse trusted operator policy without coercing ambiguous values."""
        if not isinstance(value, Mapping):
            raise ValueError("feasibility_gates.policy must be an object")
        allowed = {
            "run_runtime",
            "run_evaluation_parser",
            "command_timeout_seconds",
            "max_output_chars",
            "max_capture_bytes",
            "formatting_commands",
            "static_analysis_commands",
            "focused_test_commands",
            "focused_recipe_context",
            "evaluator_parity_absolute_tolerance",
            "evaluator_parity_relative_tolerance",
            "required_smoke_checks",
            "tool_environment",
            "allowed_inherited_environment",
        }
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"unknown feasibility gate policy fields: {unknown}")

        parsed: dict[str, Any] = {}
        for name in ("evaluator_parity_absolute_tolerance", "evaluator_parity_relative_tolerance"):
            if name in value:
                parsed[name] = value[name]
        if "tool_environment" in value:
            parsed["tool_environment"] = value["tool_environment"]
        for name in ("run_runtime", "run_evaluation_parser", "focused_recipe_context"):
            if name in value:
                if type(value[name]) is not bool:
                    raise ValueError(f"feasibility_gates.policy.{name} must be a boolean")
                parsed[name] = value[name]
        if "command_timeout_seconds" in value:
            timeout = value["command_timeout_seconds"]
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
                raise ValueError(
                    "feasibility_gates.policy.command_timeout_seconds must be a number"
                )
            parsed["command_timeout_seconds"] = float(timeout)
        if "max_output_chars" in value:
            limit = value["max_output_chars"]
            if isinstance(limit, bool) or not isinstance(limit, int):
                raise ValueError(
                    "feasibility_gates.policy.max_output_chars must be an integer"
                )
            parsed["max_output_chars"] = limit
        if "max_capture_bytes" in value:
            capture_limit = value["max_capture_bytes"]
            if isinstance(capture_limit, bool) or not isinstance(capture_limit, int):
                raise ValueError(
                    "feasibility_gates.policy.max_capture_bytes must be an integer"
                )
            parsed["max_capture_bytes"] = capture_limit
        for name in (
            "formatting_commands",
            "static_analysis_commands",
            "focused_test_commands",
        ):
            if name in value:
                parsed[name] = _parse_argv_matrix(value[name], f"feasibility_gates.policy.{name}")
        for name in ("required_smoke_checks", "allowed_inherited_environment"):
            if name in value:
                parsed[name] = _parse_string_array(
                    value[name], f"feasibility_gates.policy.{name}"
                )
        return cls(**parsed)


@dataclass(frozen=True)
class CommandResult:
    """Captured outcome of one bounded, shell-free feasibility command."""

    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_seconds: float
    resource_usage: ResourceProfile = ResourceProfile()
    resource_provenance: Mapping[str, str] = field(default_factory=dict)
    execution_evidence: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate and freeze optional trusted-runner resource evidence."""
        provenance, evidence = _freeze_command_accounting(
            self.resource_usage,
            self.resource_provenance,
            self.execution_evidence,
        )
        overflow = text_output_overflow(
            self.stdout,
            self.stderr,
            ABSOLUTE_MAX_CAPTURE_BYTES,
        )
        if overflow is not None:
            stream, size = overflow
            raise ValueError(
                "command executor returned an unbounded "
                f"{stream} value ({size} bytes)"
            )
        object.__setattr__(self, "resource_provenance", provenance)
        object.__setattr__(self, "execution_evidence", evidence)


class CommandExecutor(Protocol):
    """Injectable, shell-free command execution used by runtime gates."""

    # Remote executors declare these accounting capabilities so the
    # controller can reserve scheduler launches and accelerator time for
    # commands that would otherwise look like local control-plane work.
    commands_consume_scheduler_jobs: bool
    commands_reserve_accelerators: bool

    def run(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        environment: Mapping[str, str],
        timeout_seconds: float,
    ) -> CommandResult:
        """Run an exact argument vector under the supplied trusted limits."""
        raise NotImplementedError


def _configure_executor_capture_limit(
    executor: CommandExecutor,
    max_output_bytes: int,
) -> None:
    """Configure an optional remote pre-capture bound without breaking plugins."""
    configure = getattr(executor, "configure_capture_limit", None)
    if configure is None:
        return
    if not callable(configure):
        raise ValueError("command executor capture-limit hook must be callable")
    result = configure(max_output_bytes)
    if result is not None:
        raise ValueError("command executor capture-limit hook must return None")


class SubprocessCommandExecutor:
    """Default bounded subprocess executor; shell command strings are rejected."""

    commands_consume_scheduler_jobs = False
    commands_reserve_accelerators = False

    def __init__(
        self,
        *,
        max_output_bytes: int = DEFAULT_MAX_CAPTURE_BYTES,
    ) -> None:
        """Set the hard, per-stream capture limit for feasibility commands."""
        self.max_output_bytes = validate_capture_limit(max_output_bytes)

    def run(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        environment: Mapping[str, str],
        timeout_seconds: float,
    ) -> CommandResult:
        """Execute an exact argument vector and capture its bounded result."""
        tokens = tuple(str(item) for item in argv)
        _reject_shell_command(tokens)
        started = time.monotonic()
        completed = run_bounded_subprocess(
            tokens,
            cwd=cwd,
            environment=environment,
            timeout_seconds=timeout_seconds,
            max_output_bytes=self.max_output_bytes,
        )
        return CommandResult(
            argv=tokens,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            duration_seconds=time.monotonic() - started,
        )

    def configure_capture_limit(self, max_output_bytes: int) -> None:
        """Apply an operator policy ceiling before the next local command."""
        self.max_output_bytes = validate_capture_limit(max_output_bytes)


DependencyChecker = Callable[[RecipeBundle, ExperimentPlan], tuple[bool, str, Mapping[str, Any]]]


_POSIX_SHELL_EXECUTABLES = {
    "sh", "bash", "dash", "zsh", "fish", "ksh", "mksh", "csh", "tcsh",
}
_SHELL_EXECUTABLES = {
    *_POSIX_SHELL_EXECUTABLES,
    "cmd",
    "cmd.exe",
    "powershell",
    "powershell.exe",
    "pwsh",
    "pwsh.exe",
}
_SHELL_COMMAND_FLAGS = {
    "-c",
    "/c",
    "-command",
    "--command",
    "-encodedcommand",
    "--encodedcommand",
}
_DEPENDENCY_CHECK_PLACEHOLDERS = frozenset({
    "{isolated_source}",
    "{recipe}",
    "{dependency_manifest}",
    "{output}",
})
_SECRET_PATTERNS = (
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"(?i)\b(?:api[_-]?key|access[_-]?token|client[_-]?secret|password)\s*[:=]\s*['\"]?[A-Za-z0-9+/_.=-]{12,}"),
    re.compile(r"\bgh[opusr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{16,}"),
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _reject_shell_command(argv: Sequence[str]) -> None:
    if not argv:
        raise ValueError("gate commands must have non-empty argv")
    for index, item in enumerate(argv):
        executable = str(item).replace("\\", "/").rsplit("/", 1)[-1].lower()
        if executable not in _SHELL_EXECUTABLES:
            continue
        later = tuple(str(token).lower() for token in argv[index + 1:])
        command_flag = any(token in _SHELL_COMMAND_FLAGS for token in later)
        if executable in _POSIX_SHELL_EXECUTABLES:
            command_flag = command_flag or any(
                token.startswith("-")
                and not token.startswith("--")
                and "c" in token[1:]
                for token in later
            )
        if command_flag:
            raise ValueError(
                "shell command-string execution is prohibited in feasibility gates"
            )


def _parse_string_array(
    value: Any,
    path: str,
    *,
    unique: bool = True,
) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{path} must be an array")
    result: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item or "\x00" in item or "\n" in item:
            raise ValueError(f"{path}[{index}] must be a non-empty single-line string")
        result.append(item)
    if unique and len(set(result)) != len(result):
        raise ValueError(f"{path} must not contain duplicates")
    return tuple(result)


def _parse_argv(value: Any, path: str) -> tuple[str, ...]:
    result = _parse_string_array(value, path, unique=False)
    if not result:
        raise ValueError(f"{path} must contain at least one argv token")
    _reject_shell_command(result)
    return result


def _parse_argv_matrix(value: Any, path: str) -> tuple[tuple[str, ...], ...]:
    if not isinstance(value, list):
        raise ValueError(f"{path} must be an array of argv arrays")
    return tuple(_parse_argv(item, f"{path}[{index}]") for index, item in enumerate(value))


@dataclass(frozen=True)
class DependencyCheckCommand:
    """Trusted, shell-free dependency resolver/checker command template."""

    argv: tuple[str, ...]

    def __post_init__(self) -> None:
        """Reject shell command strings and unrecognized placeholders."""
        if not self.argv:
            raise ValueError("dependency check command must have non-empty argv")
        _reject_shell_command(self.argv)
        for index, token in enumerate(self.argv):
            if not isinstance(token, str) or not token or "\x00" in token or "\n" in token:
                raise ValueError(
                    f"dependency check command argv[{index}] must be a non-empty single-line string"
                )
            if ("{" in token or "}" in token) and token not in _DEPENDENCY_CHECK_PLACEHOLDERS:
                raise ValueError(
                    "dependency check placeholders must be complete argv tokens and one of "
                    f"{sorted(_DEPENDENCY_CHECK_PLACEHOLDERS)}"
                )
        if "{dependency_manifest}" not in self.argv:
            raise ValueError(
                "dependency check command must receive the immutable {dependency_manifest}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return the exact trusted resolver argv template."""
        return {"argv": list(self.argv)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> DependencyCheckCommand:
        """Parse one strict dependency-check command from operator config."""
        if not isinstance(value, Mapping):
            raise ValueError("feasibility_gates.dependency_check must be an object")
        unknown = sorted(set(value) - {"argv"})
        if unknown:
            raise ValueError(f"unknown dependency check fields: {unknown}")
        if "argv" not in value:
            raise ValueError("feasibility_gates.dependency_check.argv is required")
        return cls(argv=_parse_argv(value["argv"], "feasibility_gates.dependency_check.argv"))


@dataclass(frozen=True)
class FeasibilityGateConfig:
    """Strict public CLI configuration for deterministic feasibility checks."""

    policy: GatePolicy = GatePolicy()
    dependency_check: DependencyCheckCommand | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the complete public feasibility configuration."""
        return {
            "policy": self.policy.to_dict(),
            "dependency_check": (
                self.dependency_check.to_dict()
                if self.dependency_check is not None else None
            ),
        }

    @property
    def canonical_fingerprint(self) -> str:
        """Return the immutable identity used by resume and gate caches."""
        return canonical_hash(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any] | None) -> FeasibilityGateConfig:
        """Parse feasibility configuration without ambiguous coercions."""
        if value is None:
            return cls()
        if not isinstance(value, Mapping):
            raise ValueError("feasibility_gates must be an object")
        unknown = sorted(set(value) - {"policy", "dependency_check"})
        if unknown:
            raise ValueError(f"unknown feasibility_gates fields: {unknown}")
        policy_raw = value.get("policy", {})
        policy = GatePolicy.from_dict(policy_raw)
        checker_raw = value.get("dependency_check")
        checker = (
            DependencyCheckCommand.from_dict(checker_raw)
            if checker_raw is not None
            else None
        )
        return cls(policy=policy, dependency_check=checker)


class ConfiguredDependencyChecker:
    """Execute a trusted resolver against compiler-owned immutable manifests."""

    def __init__(
        self,
        command: DependencyCheckCommand,
        policy: GatePolicy,
        *,
        command_executor: CommandExecutor | None = None,
    ) -> None:
        self.command = command
        self.policy = policy
        self.command_executor = command_executor or SubprocessCommandExecutor(
            max_output_bytes=policy.max_capture_bytes
        )
        _configure_executor_capture_limit(
            self.command_executor,
            policy.max_capture_bytes,
        )

    def __call__(
        self,
        bundle: RecipeBundle,
        plan: ExperimentPlan,
        *,
        command_isolator: Callable[..., Sequence[str]] | None = None,
    ) -> tuple[bool, str, Mapping[str, Any]]:
        """Run the configured checker and issue an authenticated receipt."""
        try:
            recipe_root, _, output_root = _recipe_output_layout(bundle)
            _authenticate_output_directory(bundle, output_root, create=False)
            source = _authenticate_source_directory(bundle)
            output = _authenticate_output_directory(
                bundle,
                _feasibility_output_root(bundle, self.command_executor) / "dependency-check",
                create=True,
            )
        except (IsolationError, OSError) as exc:
            return False, f"dependency checker output is unsafe: {exc}", {}
        recipe = recipe_root / "recipe_bundle.json"
        dependency_manifest = recipe_root / "dependency_changes.json"
        if not source.is_dir():
            return False, f"isolated source is absent: {source}", {}
        if recipe.is_symlink() or dependency_manifest.is_symlink():
            return False, "compiler-owned dependency inputs must not be symlinks", {}
        try:
            stored_recipe = json.loads(recipe.read_text(encoding="utf-8"))
            stored_dependencies = json.loads(
                dependency_manifest.read_text(encoding="utf-8")
            )
        except (OSError, ValueError, TypeError) as exc:
            return False, f"compiler-owned dependency inputs are unavailable: {exc}", {}
        if stored_recipe != bundle.to_dict():
            return False, "immutable recipe manifest disagrees with the in-memory bundle", {}
        expected_dependencies = [item.to_dict() for item in plan.dependency_changes]
        if stored_dependencies != expected_dependencies:
            return False, "immutable dependency manifest disagrees with the experiment plan", {}
        substitutions = {
            "{isolated_source}": str(source),
            "{recipe}": str(recipe),
            "{dependency_manifest}": str(dependency_manifest),
            "{output}": str(output),
        }
        argv = tuple(substitutions.get(token, token) for token in self.command.argv)
        environment = {
            name: os.environ[name]
            for name in self.policy.allowed_inherited_environment
            if name in os.environ
        }
        if command_isolator is None:
            return False, "dependency resolver requires empty-root command isolation", {}
        trusted_files: list[Path] = []
        for template_token, token in zip(self.command.argv[1:], argv[1:]):
            if template_token in _DEPENDENCY_CHECK_PLACEHOLDERS:
                continue
            candidate = Path(token).expanduser()
            if not candidate.is_absolute() or not candidate.exists():
                continue
            if candidate.is_symlink() or not candidate.is_file():
                return False, (
                    "trusted dependency resolver inputs must be regular non-symlink files: "
                    f"{candidate}"
                ), {}
            trusted_files.append(candidate.resolve(strict=True))
        try:
            isolated_argv = tuple(command_isolator(
                argv,
                cwd=source,
                environment=environment,
                output=output,
                read_only_paths=(recipe, dependency_manifest),
                trusted_files=tuple(trusted_files),
            ))
        except (IsolationError, OSError, TypeError, ValueError) as exc:
            return False, f"dependency resolver isolation failed: {exc}", {}
        try:
            completed = self.command_executor.run(
                isolated_argv,
                cwd=source,
                environment=environment,
                timeout_seconds=self.policy.command_timeout_seconds,
            )
            overflow = text_output_overflow(
                completed.stdout,
                completed.stderr,
                self.policy.max_capture_bytes,
            )
            if overflow is not None:
                stream, size = overflow
                return False, (
                    "dependency checker violated the trusted capture ceiling: "
                    f"{stream} returned {size} bytes, limit "
                    f"{self.policy.max_capture_bytes}"
                ), {
                    "stdout_tail": _tail(
                        completed.stdout, self.policy.max_output_chars
                    ),
                    "stderr_tail": _tail(
                        completed.stderr, self.policy.max_output_chars
                    ),
                }
        except SubprocessOutputLimitExceeded as exc:
            return False, (
                "dependency checker exceeded its bounded "
                f"{exc.stream} capture limit: {exc}"
            ), {
                "stdout_tail": _tail(exc.stdout, self.policy.max_output_chars),
                "stderr_tail": _tail(exc.stderr, self.policy.max_output_chars),
            }
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            return False, f"dependency checker could not complete: {type(exc).__name__}: {exc}", {}
        details = {
            "command_argv": list(completed.argv),
            "returncode": completed.returncode,
            "duration_seconds": completed.duration_seconds,
            "stdout_tail": _tail(completed.stdout, self.policy.max_output_chars),
            "stderr_tail": _tail(completed.stderr, self.policy.max_output_chars),
            "command_resource_usage": completed.resource_usage.to_dict(),
            "command_resource_provenance": dict(completed.resource_provenance),
            "command_execution_evidence": dict(completed.execution_evidence),
            "recipe_manifest": str(recipe),
            "dependency_manifest": str(dependency_manifest),
            "output": str(output),
        }
        try:
            post_recipe = json.loads(recipe.read_text(encoding="utf-8"))
            post_dependencies = json.loads(
                dependency_manifest.read_text(encoding="utf-8")
            )
            post_source_identity = compiled_source_identity(plan, source)
        except (OSError, ValueError, TypeError, RecipeCompilationError) as exc:
            return False, f"dependency checker invalidated immutable inputs: {exc}", details
        if (
            post_recipe != bundle.to_dict()
            or post_dependencies != expected_dependencies
            or post_source_identity != bundle.source_patch_plugin_hash
        ):
            return False, "dependency checker modified immutable recipe inputs", details
        if completed.returncode != 0:
            return False, f"dependency checker exited with status {completed.returncode}", details
        try:
            authenticated = validate_and_issue_resolution_receipt(bundle, plan)
        except DependencyResolutionError as exc:
            return False, (
                "dependency resolver did not produce an authenticated environment: "
                f"{exc}"
            ), details
        details = {
            **details,
            "resolved_environment_manifest": str(authenticated.manifest_path),
            "resolution_receipt": str(authenticated.receipt_path),
            "resolved_environment_identity": authenticated.execution_identity,
            "resolved_environment_tree_hash": (
                authenticated.manifest.environment_tree_hash
            ),
            "resolution_receipt_hash": authenticated.receipt.content_hash,
        }
        return True, "trusted dependency environment resolved and authenticated", details


def _tail(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    marker = "[truncated]\n"
    if limit <= len(marker):
        return marker[:limit]
    return marker + value[-(limit - len(marker)):]


def _streaming_sha256(path: Path) -> str:
    """Hash a potentially large artifact without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _freeze_command_accounting(
    resource_usage: ResourceProfile,
    resource_provenance: Mapping[str, str],
    execution_evidence: Mapping[str, str],
) -> tuple[Mapping[str, str], Mapping[str, str]]:
    """Validate the same provenance contract at every gate boundary."""
    if not isinstance(resource_usage, ResourceProfile):
        raise TypeError("command resource usage must be a ResourceProfile")
    if not isinstance(resource_provenance, Mapping):
        raise TypeError("command resource provenance must be a mapping")
    payload = resource_usage.to_dict()
    defaults = ResourceProfile().to_dict()
    provenance = dict(resource_provenance)
    if any(
        not isinstance(name, str)
        or name not in payload
        or payload[name] is None
        or not isinstance(source, str)
        or not source.strip()
        for name, source in provenance.items()
    ):
        raise ValueError(
            "command resource provenance must map measured fields to sources"
        )
    missing = sorted(
        name
        for name, value in payload.items()
        if value != defaults[name] and name not in provenance
    )
    if missing:
        raise ValueError(
            "command resource usage lacks provenance for " + ", ".join(missing)
        )
    if not isinstance(execution_evidence, Mapping):
        raise TypeError("command execution evidence must be a mapping")
    evidence = dict(execution_evidence)
    if any(
        not isinstance(name, str)
        or not name.strip()
        or not isinstance(value, str)
        or not value.strip()
        for name, value in evidence.items()
    ):
        raise ValueError("command execution evidence must contain non-empty strings")
    return MappingProxyType(provenance), MappingProxyType(evidence)


def _accounting_from_details(
    details: Mapping[str, Any],
) -> tuple[ResourceProfile, Mapping[str, str], Mapping[str, str]]:
    """Recover configured dependency-command accounting from trusted details."""
    raw_usage = details.get("command_resource_usage")
    raw_provenance = details.get("command_resource_provenance")
    raw_evidence = details.get("command_execution_evidence")
    if raw_usage is None and raw_provenance is None and raw_evidence is None:
        return ResourceProfile(), MappingProxyType({}), MappingProxyType({})
    if not isinstance(raw_usage, Mapping):
        raise ValueError("dependency command resource usage is malformed")
    usage = ResourceProfile.from_dict(raw_usage)
    provenance, evidence = _freeze_command_accounting(
        usage,
        raw_provenance,
        raw_evidence,
    )
    return usage, provenance, evidence


def _passed(
    name: str,
    reason: str,
    *,
    details: Mapping[str, Any] | None = None,
    resource_usage: ResourceProfile = ResourceProfile(),
    resource_provenance: Mapping[str, str] | None = None,
    execution_evidence: Mapping[str, str] | None = None,
) -> GateResult:
    return GateResult(
        name,
        GateStatus.PASSED,
        True,
        reason,
        details=details or {},
        resource_usage=resource_usage,
        resource_provenance=resource_provenance or {},
        execution_evidence=execution_evidence or {},
    )


def _failed(
    name: str,
    reason: str,
    *,
    details: Mapping[str, Any] | None = None,
    resource_usage: ResourceProfile = ResourceProfile(),
    resource_provenance: Mapping[str, str] | None = None,
    execution_evidence: Mapping[str, str] | None = None,
) -> GateResult:
    return GateResult(
        name,
        GateStatus.FAILED,
        True,
        reason,
        details=details or {},
        resource_usage=resource_usage,
        resource_provenance=resource_provenance or {},
        execution_evidence=execution_evidence or {},
    )


def _not_applicable(name: str, reason: str) -> GateResult:
    return GateResult(name, GateStatus.NOT_APPLICABLE, True, reason)


def _requires_trusted_focused_tests(plan: ExperimentPlan) -> bool:
    """Return whether a recipe changes behavior beyond public config tuning.

    Runtime smoke proves a bounded trainer contract, but it is not a focused
    regression test for the mechanism being introduced.  Every implementation
    mechanism beyond a declared public parameter therefore needs an
    operator-configured focused-test command.  Structural fields are checked
    as a second fail-closed line in case a malformed/legacy plan understates
    its implementation kind.
    """
    return bool(
        plan.implementation_kind != ImplementationKind.CONFIG_ONLY
        or plan.source_patch_operations
        or plan.new_source_files
        or plan.dependency_changes
        or plan.test_additions
    )


def _skipped(name: str, reason: str, *, required: bool) -> GateResult:
    return GateResult(name, GateStatus.SKIPPED, required, reason)


def _failed_prerequisite_reason(results: Sequence[GateResult]) -> str | None:
    """Describe prior required failures without treating their skips as roots."""
    failed = tuple(
        result.name
        for result in results
        if result.required and result.status == GateStatus.FAILED
    )
    if not failed:
        return None
    return (
        "not executed because required prerequisite gate(s) failed: "
        + ", ".join(dict.fromkeys(failed))
    )


def _runtime_skip_results(policy: GatePolicy, reason: str) -> list[GateResult]:
    """Return one explicit record for every runtime gate that was withheld."""
    names = (
        "one_batch_smoke_execution",
        *policy.required_smoke_checks,
        "checkpoint_artifact_integrity",
        "resource_memory_preflight",
        "evaluation_metric_parsing",
    )
    return [
        _skipped(name, reason, required=True)
        for name in dict.fromkeys(names)
    ]


def _normalize_contract_token(value: str) -> str:
    return " ".join(value.casefold().split())


def _normalize_surface(value: str) -> str:
    return str(value).strip().casefold().replace(".", "/").strip("/")


def _authenticated_parent_maturity_levels(
    bundle: RecipeBundle,
    plan: ExperimentPlan,
) -> tuple[int, ...]:
    """Re-authenticate composition maturity from immutable local parents."""
    if plan.implementation_kind.value != "composition_of_recipes":
        return ()
    recipe_directory = Path(bundle.output_root).expanduser().resolve().parent
    lineage_path = recipe_directory / "parent_recipe_lineage.json"
    if lineage_path.is_symlink() or not lineage_path.is_file():
        raise ValueError("composition parent maturity lineage is unavailable")
    payload = json.loads(lineage_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("composition parent maturity lineage must be an array")
    entries = {
        item.get("recipe_id"): item
        for item in payload
        if isinstance(item, dict) and isinstance(item.get("recipe_id"), str)
    }
    if set(entries) != set(plan.parent_recipe_ids) or len(entries) != len(payload):
        raise ValueError("composition parent maturity lineage IDs are inconsistent")
    levels: list[int] = []
    recipe_root = recipe_directory.parent
    for parent_id in plan.parent_recipe_ids:
        parent_directory = (recipe_root / parent_id).resolve()
        if parent_directory.parent != recipe_root:
            raise ValueError(f"unsafe parent recipe path {parent_id!r}")
        bundle_path = parent_directory / "recipe_bundle.json"
        plan_path = parent_directory / "experiment_plan.json"
        if (
            bundle_path.is_symlink() or plan_path.is_symlink()
            or not bundle_path.is_file() or not plan_path.is_file()
        ):
            raise ValueError(f"parent recipe {parent_id!r} lacks immutable records")
        parent_bundle = RecipeBundle.from_dict(
            json.loads(bundle_path.read_text(encoding="utf-8"))
        )
        parent_plan = ExperimentPlan.from_dict(
            json.loads(plan_path.read_text(encoding="utf-8"))
        )
        entry = entries[parent_id]
        expected = {
            "recipe_id": parent_id,
            "recipe_content_hash": parent_bundle.content_hash,
            "plan_hash": canonical_hash(parent_plan),
            "maturity_level": int(parent_bundle.maturity_level),
        }
        if entry != expected:
            raise ValueError(
                f"parent recipe {parent_id!r} maturity lineage is unauthenticated"
            )
        levels.append(int(parent_bundle.maturity_level))
    return tuple(levels)


def _union_contract_tokens(*groups: Iterable[str]) -> tuple[str, ...]:
    by_normalized: dict[str, str] = {}
    for group in groups:
        for value in group:
            by_normalized.setdefault(_normalize_contract_token(value), value)
    return tuple(by_normalized[key] for key in sorted(by_normalized))


def _parameter_maximum(parameter) -> tuple[int | None, str | None]:
    """Return an integral upper bound for a trainer epoch/step parameter."""
    if parameter.kind == ParameterKind.INTEGER:
        if not all(_is_finite_integral_number(value) for value in (parameter.low, parameter.high)):
            return None, f"integer parameter {parameter.name!r} has a non-integral bound"
        if parameter.low > parameter.high:
            return None, f"integer parameter {parameter.name!r} has reversed bounds"
        return int(parameter.high), None
    if parameter.kind == ParameterKind.CATEGORICAL:
        if not parameter.choices or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in parameter.choices
        ):
            return None, f"categorical parameter {parameter.name!r} has non-integral choices"
        return max(parameter.choices), None
    return None, f"parameter {parameter.name!r} is not an integral search dimension"


def _command_gate(
    name: str,
    command: Sequence[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    policy: GatePolicy,
    executor: CommandExecutor,
    prepared_invocation: PreparedTrustedFeasibility | PreparedLocalTrustedFeasibility | None = None,
) -> GateResult:
    try:
        if prepared_invocation is None:
            completed = executor.run(
                command, cwd=cwd, environment=environment, timeout_seconds=policy.command_timeout_seconds)
        else:
            completed = executor.run_prepared_trusted_feasibility(
                prepared_invocation, command, cwd=cwd, environment=environment,
                timeout_seconds=policy.command_timeout_seconds)
        overflow = text_output_overflow(
            completed.stdout,
            completed.stderr,
            policy.max_capture_bytes,
        )
        if overflow is not None:
            stream, size = overflow
            return GateResult(
                name=name,
                status=GateStatus.FAILED,
                required=True,
                reason=(
                    "command executor violated the trusted capture ceiling: "
                    f"{stream} returned {size} bytes, limit "
                    f"{policy.max_capture_bytes}"
                ),
                command_argv=completed.argv,
                stdout_tail=_tail(completed.stdout, policy.max_output_chars),
                stderr_tail=_tail(completed.stderr, policy.max_output_chars),
                resource_usage=completed.resource_usage,
                resource_provenance=completed.resource_provenance,
                execution_evidence=completed.execution_evidence,
            )
    except SubprocessOutputLimitExceeded as exc:
        return GateResult(
            name=name,
            status=GateStatus.FAILED,
            required=True,
            reason=(
                "command exceeded its bounded "
                f"{exc.stream} capture limit of {exc.limit_bytes} bytes"
            ),
            command_argv=tuple(command),
            stdout_tail=_tail(exc.stdout, policy.max_output_chars),
            stderr_tail=_tail(exc.stderr, policy.max_output_chars),
        )
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return _failed(name, f"command could not complete: {type(exc).__name__}: {exc}")
    status = GateStatus.PASSED if completed.returncode == 0 else GateStatus.FAILED
    reason = "command completed successfully" if completed.returncode == 0 else (
        f"command exited with status {completed.returncode}"
    )
    return GateResult(
        name=name,
        status=status,
        required=True,
        reason=reason,
        duration_seconds=completed.duration_seconds,
        command_argv=completed.argv,
        stdout_tail=_tail(completed.stdout, policy.max_output_chars),
        stderr_tail=_tail(completed.stderr, policy.max_output_chars),
        resource_usage=completed.resource_usage,
        resource_provenance=completed.resource_provenance,
        execution_evidence=completed.execution_evidence,
    )


class FeasibilityGateRunner:
    """Run every applicable pre-budget check and retain exact failures."""

    def __init__(
        self,
        problem: ProblemSpec,
        adapter: TrainerAdapter,
        *,
        policy: GatePolicy | None = None,
        command_executor: CommandExecutor | None = None,
        dependency_checker: DependencyChecker | None = None,
    ) -> None:
        origin_blockers = problem.input_origin_blockers()
        if origin_blockers:
            raise ValueError("; ".join(origin_blockers))
        self.problem = problem
        self.adapter = adapter
        self.policy = policy or GatePolicy()
        self.command_executor = command_executor or SubprocessCommandExecutor(
            max_output_bytes=self.policy.max_capture_bytes
        )
        _configure_executor_capture_limit(
            self.command_executor,
            self.policy.max_capture_bytes,
        )
        self.dependency_checker = dependency_checker

    def configuration_identity(self) -> Mapping[str, Any]:
        """Return the complete trusted authority behind one gate report.

        A cached eligibility decision is valid only under the same commands,
        required checks, resolver, and execution backend.  This record contains
        no environment values or credentials.
        """
        checker = self.dependency_checker
        if checker is None:
            checker_identity: Mapping[str, Any] | None = None
        elif isinstance(checker, ConfiguredDependencyChecker):
            checker_executor = checker.command_executor
            checker_identity = {
                "kind": "configured_dependency_checker",
                "command": checker.command.to_dict(),
                "policy_fingerprint": checker.policy.canonical_fingerprint,
                "executor_type": (
                    f"{type(checker_executor).__module__}."
                    f"{type(checker_executor).__qualname__}"
                ),
            }
        else:
            identity = getattr(checker, "configuration_identity", None)
            if callable(identity):
                supplied = identity()
                if not isinstance(supplied, Mapping):
                    raise ValueError(
                        "dependency checker configuration_identity must return a mapping"
                    )
                checker_identity = dict(supplied)
            else:
                checker_identity = {
                    "kind": "injected_dependency_checker",
                    "type": f"{type(checker).__module__}.{type(checker).__qualname__}",
                }

        executor = self.command_executor
        executor_identity: dict[str, Any] = {
            "type": f"{type(executor).__module__}.{type(executor).__qualname__}",
            "commands_consume_scheduler_jobs": getattr(
                executor, "commands_consume_scheduler_jobs", False
            ),
            "commands_reserve_accelerators": getattr(
                executor, "commands_reserve_accelerators", False
            ),
        }
        runner = getattr(executor, "runner", None)
        options_fingerprint = getattr(runner, "options_fingerprint", None)
        if options_fingerprint is not None:
            executor_identity["options_fingerprint"] = options_fingerprint
        return MappingProxyType({
            # Version three adds exact authenticated contract-policy screening;
            # version two's strict resume-counter checks remain. Old eligibility
            # must not be replayed under this changed screening contract.
            "version": 3,
            "policy": self.policy.to_dict(),
            "dependency_checker": checker_identity,
            "command_executor": executor_identity,
            "secret_patterns": [pattern.pattern for pattern in _SECRET_PATTERNS],
        })

    @property
    def configuration_fingerprint(self) -> str:
        """Return the cache/run identity of the trusted feasibility policy."""
        return canonical_hash(self.configuration_identity())

    def _holdout_boundary(self, bundle: RecipeBundle) -> HoldoutBoundary:
        boundary = HoldoutBoundary.from_problem(self.problem, self.adapter)
        if boundary.dataset.to_dict() != bundle.dataset_contract.to_dict():
            raise IsolationError("recipe dataset contract differs from holdout boundary")
        boundary.assert_projection_excludes_datasets(
            _authenticate_source_directory(bundle)
        )
        return boundary

    def _sandbox_command(
        self,
        bundle: RecipeBundle,
        argv: Sequence[str],
        *,
        cwd: Path,
        environment: Mapping[str, str],
        writable_paths: Iterable[Path],
        read_only_paths: Iterable[Path] = (),
        trusted_files: Iterable[Path] = (),
        accessible_splits: Iterable[str] = (),
        reference_evaluation_split: str | None = None,
        fit_with_exploration_validation: bool = False,
        authenticate_recipe_environment: bool = False,
        manifest_path: Path,
        trusted_feasibility_context: TrustedFeasibilityContext | None = None,
    ) -> tuple[str, ...] | PreparedTrustedCommand:
        writable_paths = tuple(
            _authenticate_output_directory(bundle, path, create=False)
            for path in writable_paths
        )
        manifest_path = _authenticate_sandbox_manifest_path(bundle, manifest_path)
        runtime_roots = [Path(path) for path in self.adapter.spec.runtime_roots]
        if fit_with_exploration_validation:
            self._holdout_boundary(bundle).assert_training_validation_values(
                bundle.resolved_base_config, label="trusted smoke fit configuration")
        if authenticate_recipe_environment:
            authenticated = authenticate_dependency_environment(bundle)
            if authenticated is not None:
                prepared = prepare_dependency_runtime_command(
                    authenticated,
                    argv,
                    inherited_environment=environment,
                )
                argv = prepared.argv
                environment = dict(prepared.environment)
                read_only_paths = (
                    *tuple(read_only_paths),
                    authenticated.environment_root,
                    authenticated.manifest_path,
                    authenticated.receipt_path,
                )
                runtime_roots.append(authenticated.environment_root)
        namespace = getattr(self.command_executor, "remote_namespace", None)
        preparation = None
        if trusted_feasibility_context is not None:
            prepare = getattr(self.command_executor, "prepare_trusted_feasibility", None)
            if prepare is not None:
                original_context = trusted_feasibility_context.with_command(tuple(argv), environment)
                preparation = prepare(original_context)
                if preparation is not None:
                    if type(preparation) is PreparedLocalTrustedFeasibility:
                        if (namespace is not None
                                or getattr(self.command_executor, "local_preflight_protocol", None)
                                != LOCAL_PREPARATION_PROTOCOL):
                            raise IsolationError("explicit local trusted preparation protocol required")
                        if any(preparation.manifest_path.is_relative_to(path) for path in writable_paths):
                            raise IsolationError("local preparation manifest overlaps model-writable output")
                        preparation.authenticate(original_context)
                    elif type(preparation) is not PreparedTrustedFeasibility:
                        raise IsolationError("trusted feasibility preparer returned an untyped capability")
                    elif getattr(self.command_executor, "local_preflight_protocol", None) is not None:
                        raise IsolationError("local executor cannot return a remote trusted preparation")
                    namespace = preparation.namespace
                    read_only_paths = (*tuple(read_only_paths), preparation.manifest_path)
                    # A retry has a new durable logical attempt/deadline and
                    # therefore a different trusted namespace. Never replace
                    # another attempt's immutable worker control or audit.
                    identity = canonical_hash(preparation.record())
                    manifest_path = _authenticate_sandbox_manifest_path(
                        bundle, manifest_path.with_name(
                            f"{manifest_path.stem}-{identity}{manifest_path.suffix}"),
                    )
        sandbox = build_empty_root_sandbox(
            argv,
            cwd=cwd,
            environment=environment,
            boundary=self._holdout_boundary(bundle),
            projected_source=Path(bundle.isolated_source_path),
            writable_paths=writable_paths,
            read_only_paths=read_only_paths,
            trusted_files=trusted_files,
            accessible_splits=accessible_splits,
            reference_evaluation_split=reference_evaluation_split,
            trusted_feasibility_context=(trusted_feasibility_context
                                         if trusted_feasibility_context is not None
                                         and self.adapter.spec.trusted_feasibility_harness.reference_evaluation_split is not None else None),
            fit_with_exploration_validation=fit_with_exploration_validation,
            declared_runtime_roots=runtime_roots,
            device_paths=(Path(path) for path in self.adapter.spec.device_paths),
            remote_namespace=namespace,
            local_runtime=getattr(self.command_executor, "local_runtime", None),
            local_inputs=getattr(self.command_executor, "local_inputs", None),
            remote_control_path=manifest_path.with_suffix(".remote.json"),
            recipe_identity={"recipe_id": bundle.recipe_id, "content_hash": bundle.content_hash,
                             "source_revision": bundle.base_source_revision},
        )
        if type(preparation) is PreparedLocalTrustedFeasibility:
            preparation.authenticate(original_context)
        if preparation is not None and (manifest_path.exists() or manifest_path.is_symlink()):
            expected = (json.dumps(dict(sandbox.manifest), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
            actual = _read_bounded_regular_file_nofollow(
                manifest_path, maximum_bytes=len(expected), label="trusted sandbox audit manifest",
            )
            if actual != expected:
                raise IsolationError("existing trusted sandbox audit differs; refusing overwrite")
        else:
            write_sandbox_manifest(manifest_path, sandbox.manifest)
        if preparation is not None:
            return PreparedTrustedCommand(sandbox.argv, preparation)
        return sandbox.argv

    @staticmethod
    def _sandbox_manifest_path(bundle: RecipeBundle, name: str, *, namespace: str | None = None) -> Path:
        """Place evidence outside every path writable by generated code."""
        if not name or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for character in name):
            raise IsolationError("sandbox manifest name is not portable")
        if namespace is not None:
            if (not isinstance(namespace, str) or len(namespace) != 64
                    or any(character not in "0123456789abcdef" for character in namespace)):
                raise IsolationError("sandbox manifest attempt namespace is invalid")
            name += "-" + namespace
        recipe_root, _source, _output = _recipe_output_layout(bundle)
        return _authenticate_sandbox_manifest_path(
            bundle,
            recipe_root / "sandbox-manifests" / f"{name}.json",
        )

    def _bind_adapter(
        self, bundle: RecipeBundle,
    ) -> tuple[TrainerAdapter | None, GateResult]:
        """Create and attest the adapter used by every recipe-aware gate."""
        try:
            expected_root = _authenticate_source_directory(bundle)
            adapter = self.adapter.clone_for_source(
                expected_root,
                source_revision=bundle.base_source_revision,
                model_fingerprint=bundle.resulting_model_fingerprint,
            )
            if adapter.source_root.expanduser().resolve() != expected_root:
                raise AdapterError("cloned adapter did not bind to the recipe source root")
            if adapter.spec.model_fingerprint != bundle.resulting_model_fingerprint:
                raise AdapterError("cloned adapter did not bind the resulting model identity")
            source_fingerprint = adapter.source_manifest_hash()
        except (AdapterError, OSError, RuntimeError, ValueError) as exc:
            return None, _failed(
                "adapter_source_binding",
                f"could not bind the trainer adapter to compiled recipe source: {exc}",
            )
        return adapter, _passed(
            "adapter_source_binding",
            "trainer adapter is bound to the compiled recipe source",
            details={
                "source_root": str(expected_root),
                "source_manifest_fingerprint": source_fingerprint,
                "adapter_contract_fingerprint": adapter.spec.canonical_fingerprint,
            },
        )

    def run(
        self,
        proposal: ResearchProposal,
        plan: ExperimentPlan,
        bundle: RecipeBundle,
        evidence: Iterable[EvidenceRecord],
        *,
        on_static_complete: Callable[[tuple[GateResult, ...]], None] | None = None,
        completed_static_results: tuple[GateResult, ...] | None = None,
    ) -> FeasibilityReport:
        """Screen a discovered recipe using the common feasibility pipeline."""
        return self._run(
            proposal, plan, bundle, evidence, on_static_complete=on_static_complete,
            completed_static_results=completed_static_results,
        )

    def run_execution_revision(
        self, plan: ExperimentPlan, bundle: RecipeBundle, *, original: RecipeBundle,
        configuration_mutations, on_static_complete=None, completed_static_results=None,
    ) -> FeasibilityReport:
        """Verify an operator amendment without relabelling historical citations.

        This does not approve a research proposal or activate a revision. The
        controller separately authenticates the original accepted recipe, the
        explicit revision policy, this complete report and its settled costs.
        All ordinary source/constraint/runtime checks still run on the exact
        revised bundle; prior scientific evidence is not promoted to new source.
        """
        from .execution_revision import ExecutionRevisionRoute
        ExecutionRevisionRoute.validate_bundles(original, bundle, configuration_mutations)
        if canonical_hash(plan) != bundle.experiment_plan_hash:
            raise ValueError("execution revision plan differs from its compiled bundle")
        report = self._run(None, plan, bundle, (), on_static_complete=on_static_complete,
                           completed_static_results=completed_static_results)
        substitutions = {
            "proposal_schema_validation": _not_applicable("proposal_schema_validation",
                                                          "operator execution amendment; exact original/revised bundle and configuration delta validated"),
            "evidence_provenance_validation": _not_applicable("evidence_provenance_validation",
                                                              "no new scientific proposal or support claim; original accepted research remains under its original revision"),
        }
        return replace(report, results=tuple(substitutions.get(item.name, item) for item in report.results))

    def run_baseline(
        self, plan: ExperimentPlan, bundle: RecipeBundle,
        *,
        on_static_complete: Callable[[tuple[GateResult, ...]], None] | None = None,
        completed_static_results: tuple[GateResult, ...] | None = None,
    ) -> FeasibilityReport:
        """Probe the unchanged operator baseline without inventing a hypothesis."""
        # The controller's historical baseline label is not its directory ID.
        # Recover the exact compiler-derived identity before any layout check;
        # every ordinary gate still authenticates the content-addressed layout.
        projected = replace(
            bundle, recipe_id=f"recipe-{canonical_hash(plan)[:20]}", content_hash="",
        )
        if any((
            plan.proposal_id != "baseline-verification",
            plan.implementation_kind != ImplementationKind.CONFIG_ONLY,
            int(plan.maturity_level) != 0,
            plan.configuration_mutations, plan.source_patch_operations,
            plan.new_source_files, plan.dependency_changes, plan.test_additions,
            plan.recipe_search_space, plan.parent_recipe_ids,
            plan.recipe_parameter_extensions,
            plan.resulting_operational_contract is not None,
            plan.checkpoint_shape_effect != CheckpointShapeEffect.PRESERVES,
            bundle.recipe_id != "baseline",
            bundle.implementation_kind != plan.implementation_kind,
            bundle.maturity_level != plan.maturity_level,
            bundle.recipe_search_space,
            bundle.resulting_model_fingerprint != self.adapter.spec.model_fingerprint,
        )):
            raise ValueError("baseline feasibility requires the unchanged operator projection")
        if canonical_json(bundle.resolved_base_config) != canonical_json(
            self._holdout_boundary(projected).redact_config(
                self.adapter.resolve_base_config(
                    self.problem.base_configuration
                    if isinstance(self.problem.base_configuration, Mapping) else None
                )
            )
        ):
            raise ValueError("baseline feasibility requires the unchanged operator projection")
        report = self._run(
            None, plan, projected, (), on_static_complete=on_static_complete,
            completed_static_results=completed_static_results,
        )
        return replace(report, recipe_id=bundle.recipe_id, bundle_hash=bundle.content_hash)

    def _run(
        self,
        proposal: ResearchProposal | None,
        plan: ExperimentPlan,
        bundle: RecipeBundle,
        evidence: Iterable[EvidenceRecord],
        *,
        on_static_complete: Callable[[tuple[GateResult, ...]], None] | None = None,
        completed_static_results: tuple[GateResult, ...] | None = None,
    ) -> FeasibilityReport:
        """Return a complete report; independent failures are not discarded."""
        origin_blockers = self.problem.input_origin_blockers()
        if origin_blockers:
            raise ValueError("; ".join(origin_blockers))
        started = _utc_now()
        records = tuple(evidence)
        results: list[GateResult] = []
        if proposal is None:
            required_baseline_checks = {
                "checkpoint_save", "checkpoint_reload", "full_state_resume", "evaluator_parity",
            }
            if required_baseline_checks - set(self.policy.required_smoke_checks):
                results.append(_failed(
                    "baseline_runtime_contract", "baseline policy omits required checkpoint/resume/parity checks",
                ))
            results.append(_not_applicable(
                "proposal_schema_validation", "unchanged operator baseline has no research proposal",
            ))
            results.append(_not_applicable(
                "evidence_provenance_validation", "baseline introduces no scientific support claim; source and immutable inputs are authenticated independently",
            ))
        else:
            results.append(self._schema_gate(proposal, plan, bundle))
            results.append(self._evidence_gate(proposal, records))
        recipe_adapter, binding_result = self._bind_adapter(bundle)
        results.append(binding_result)
        if completed_static_results is not None:
            # Only the controller's authenticated, already-paid phase may be
            # supplied here. Recheck immutable bindings before consuming it;
            # do not rerun scheduler commands or invent new resource evidence.
            if (not completed_static_results or recipe_adapter is None
                    or any(type(item) is not GateResult for item in completed_static_results)
                    or len({item.name for item in completed_static_results}) != len(completed_static_results)):
                raise ValueError("completed static phase lacks unique typed results and an adapter")
            fresh = [*results,
                     self._constraint_gate(proposal, plan, bundle, adapter=recipe_adapter),
                     self._immutable_contract_gate(bundle, adapter=recipe_adapter),
                     self._source_application_gate(plan, bundle, adapter=recipe_adapter, problem=self.problem)]
            cached = {item.name: item for item in completed_static_results}
            for item in fresh:
                prior = cached.get(item.name)
                if (prior is None or item.status != prior.status or item.required != prior.required
                        or canonical_json(item.details) != canonical_json(prior.details)):
                    raise ValueError("completed static phase changed its immutable " + item.name + " binding")
            return self._finish_runtime_phase(
                bundle, recipe_adapter, list(completed_static_results), started,
                on_static_complete=on_static_complete,
            )
        if recipe_adapter is None:
            results.append(_failed(
                "user_constraint_validation",
                "constraints cannot be checked without a recipe-bound adapter",
            ))
            results.append(_failed(
                "immutable_split_metric_validation",
                "immutable inputs cannot be checked without a recipe-bound adapter",
            ))
        else:
            results.append(self._constraint_gate(
                proposal, plan, bundle, adapter=recipe_adapter,
            ))
            results.append(self._immutable_contract_gate(
                bundle, adapter=recipe_adapter,
            ))
        results.append(self._source_application_gate(
            plan, bundle, adapter=recipe_adapter, problem=self.problem,
        ))
        try:
            boundary = self._holdout_boundary(bundle)
            namespace = getattr(self.command_executor, "remote_namespace", None)
            if namespace is None:
                launcher = shutil.which("bwrap")
                if launcher is None:
                    raise IsolationError(
                        "Bubblewrap is unavailable; pre-final execution cannot be isolated"
                    )
            else:
                if type(namespace) is not PreparedRemoteNamespace:
                    raise IsolationError("remote isolation requires a typed provider-bound namespace")
                # The launcher runs in the remote image, not on the controller.
                # Its bytes remain independently authenticated by the SDK and
                # worker before any workload starts; this is preparation only.
                launcher = namespace._for_operation()._declared("sandbox_launcher")
            trusted_files = self.adapter.trusted_feasibility_files()
            results.append(_passed(
                "holdout_namespace_isolation",
                "empty-root namespace inputs and hash-pinned trusted harness are available",
                details={
                    "root_mode": "empty_tmpfs",
                    "visible_splits": list(boundary.visible_split_names),
                    "withheld_final_splits": list(boundary.final_split_names),
                    "trusted_harness_files": sorted(trusted_files),
                    "sandbox_launcher": launcher,
                    "execution_location": "remote" if namespace is not None else "local",
                },
            ))
        except (AdapterError, IsolationError, OSError, ValueError) as exc:
            results.append(_failed(
                "holdout_namespace_isolation",
                f"pre-final empty-root namespace is unavailable: {exc}",
            ))
        results.append(self._secret_scan_gate(proposal, plan, bundle))
        results.append(self._output_isolation_gate(bundle))

        # Everything below this point can invoke an external process.  Retain
        # every deterministic prerequisite result above, but never execute a
        # recipe, dependency resolver, or configured tool after a required
        # prerequisite has already failed.
        blocked_reason = _failed_prerequisite_reason(results)
        if blocked_reason is not None:
            results.append(_skipped(
                "dependency_license_checks", blocked_reason, required=True,
            ))
        else:
            results.append(self._dependency_license_gate(proposal, plan, bundle))
            blocked_reason = _failed_prerequisite_reason(results)

        source_root = Path(bundle.isolated_source_path).resolve()
        environment = self._base_environment()
        environment.update(self.policy.tool_environment)
        command_groups = (
            ("formatting", self.policy.formatting_commands),
            ("static_analysis", self.policy.static_analysis_commands),
            ("focused_tests", self.policy.focused_test_commands),
        )
        for prefix, commands in command_groups:
            if commands:
                for index, command in enumerate(commands):
                    name = f"{prefix}:{index}"
                    if blocked_reason is not None:
                        results.append(_skipped(
                            name, blocked_reason, required=True,
                        ))
                        continue
                    try:
                        # Each terminal command owns an immutable output
                        # inventory. Giving a tool the shared feasibility
                        # parent lets later smoke/evaluation commands change
                        # that inventory and makes legitimate resume fail.
                        tool_output = _authenticate_output_directory(
                            bundle,
                            _feasibility_output_root(bundle, self.command_executor) / "tools" / f"{prefix}-{index}",
                            create=True,
                        )
                        tool_readonly = ()
                        tool_splits = ()
                        tool_environment = dict(environment)
                        focused_context_path = None
                        if prefix == "focused_tests" and self.policy.focused_recipe_context:
                            # Opt-in operator tests may exercise the actual compiled
                            # recipe and its search parameters. Give them only the
                            # authenticated plan/configuration and training inputs,
                            # never the store, evaluation splits or reference gallery.
                            if recipe_adapter is None or canonical_hash(plan) != bundle.experiment_plan_hash:
                                raise IsolationError("focused recipe plan differs from the compiled bundle")
                            config_path = _materialize_compiled_config_snapshot(bundle, recipe_adapter)
                            context = {
                                "version": 1,
                                "recipe_id": bundle.recipe_id,
                                "recipe_content_hash": bundle.content_hash,
                                "source_root": str(source_root),
                                "configuration_path": str(config_path),
                                "configuration_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                                "output_root": str(tool_output),
                                "experiment_plan": plan.to_dict(),
                            }
                            context_root = _authenticate_confined_directory(
                                Path(bundle.output_root).parent / "authenticated-focused-context",
                                boundary=Path(bundle.output_root).parent, create=True,
                                label="focused recipe context directory",
                            )
                            focused_context_path = context_root / (canonical_hash(context) + ".json")
                            atomic_write_text(focused_context_path, canonical_json(context), mode=stat.S_IRUSR)
                            tool_environment["TAO_DISCOVERY_FOCUSED_CONTEXT"] = str(focused_context_path)
                            tool_readonly = (focused_context_path, config_path)
                            tool_splits = tuple(
                                item.name for item in self.problem.dataset.splits
                                if item.purpose.value == "train"
                            )
                        isolated_command = self._sandbox_command(
                            bundle,
                            command,
                            cwd=source_root,
                            environment=tool_environment,
                            writable_paths=(tool_output,),
                            read_only_paths=tool_readonly,
                            accessible_splits=tool_splits,
                            manifest_path=self._sandbox_manifest_path(
                                bundle, f"{prefix}-{index}", namespace=_gate_output_namespace(self.command_executor),
                            ),
                        )
                    except (AdapterError, IsolationError, OSError, ValueError) as exc:
                        results.append(_failed(
                            name, f"command isolation could not be constructed: {exc}"
                        ))
                        blocked_reason = _failed_prerequisite_reason(results)
                        continue
                    result = _command_gate(
                        name, isolated_command, cwd=source_root,
                        environment=tool_environment, policy=self.policy,
                        executor=self.command_executor,
                    )
                    results.append(result)
                    if focused_context_path is not None:
                        try:
                            actual = _read_bounded_regular_file_nofollow(
                                focused_context_path, maximum_bytes=16 * 1024**2,
                                label="focused recipe context",
                            )
                            if actual != canonical_json(context).encode():
                                raise IsolationError("focused recipe context changed during execution")
                            _verify_compiled_config_snapshot(bundle, recipe_adapter, config_path)
                        except (IsolationError, OSError, ValueError) as exc:
                            results.append(_failed(name + ":input_integrity", str(exc)))
                    blocked_reason = _failed_prerequisite_reason(results)
            elif prefix == "static_analysis":
                if blocked_reason is not None:
                    results.append(_skipped(
                        "static_analysis", blocked_reason, required=True,
                    ))
                else:
                    results.append(self._default_static_gate(source_root, environment))
                    blocked_reason = _failed_prerequisite_reason(results)
            elif prefix == "formatting":
                if blocked_reason is not None:
                    results.append(_skipped(
                        "formatting", blocked_reason, required=True,
                    ))
                else:
                    results.append(self._default_formatting_gate(plan, source_root))
                    blocked_reason = _failed_prerequisite_reason(results)
            elif _requires_trusted_focused_tests(plan):
                if blocked_reason is not None:
                    results.append(_skipped(
                        "focused_tests", blocked_reason, required=True,
                    ))
                else:
                    results.append(_failed(
                        "focused_tests",
                        "behavior-changing recipes require an operator-configured "
                        "trusted focused-test command",
                    ))
                    blocked_reason = _failed_prerequisite_reason(results)
            else:
                results.append(_not_applicable("focused_tests", "the plan adds no tests"))

        return self._finish_runtime_phase(
            bundle, recipe_adapter, results, started, on_static_complete=on_static_complete,
        )

    def _finish_runtime_phase(
        self, bundle: RecipeBundle, recipe_adapter: TrainerAdapter | None,
        results: list[GateResult], started: str, *,
        on_static_complete: Callable[[tuple[GateResult, ...]], None] | None,
    ) -> FeasibilityReport:
        """Continue the same runtime phase after fresh or authenticated paid static checks."""
        blocked_reason = _failed_prerequisite_reason(results)
        # The caller may reserve the whole wave but admit its physical phases
        # sequentially. A failed callback must stop before any runtime command.
        # This boundary is reached even for blocked/disabled runtime checks so
        # their ordinary complete negative report can still be retained.
        if on_static_complete is not None:
            on_static_complete(tuple(results))

        if blocked_reason is not None:
            results.extend(_runtime_skip_results(self.policy, blocked_reason))
        elif self.policy.run_runtime and recipe_adapter is not None:
            results.extend(self._runtime_gates(bundle, adapter=recipe_adapter))
        elif self.policy.run_runtime:
            results.extend(_runtime_skip_results(
                self.policy, "runtime gates require a recipe-bound adapter",
            ))
        else:
            results.extend(_runtime_skip_results(
                self.policy, "runtime gates are disabled by trusted policy",
            ))
        return FeasibilityReport(
            recipe_id=bundle.recipe_id,
            bundle_hash=bundle.content_hash,
            started_at=started,
            completed_at=_utc_now(),
            results=tuple(results),
        )

    @staticmethod
    def _schema_gate(
        proposal: ResearchProposal,
        plan: ExperimentPlan,
        bundle: RecipeBundle,
    ) -> GateResult:
        mismatches = []
        if plan.proposal_id != proposal.proposal_id:
            mismatches.append("plan proposal_id")
        if plan.implementation_kind != proposal.implementation_kind:
            mismatches.append("implementation kind")
        if plan.maturity_level != proposal.maturity_level:
            mismatches.append("maturity level")
        if bundle.implementation_kind != plan.implementation_kind:
            mismatches.append("bundle implementation kind")
        if bundle.maturity_level != plan.maturity_level:
            mismatches.append("bundle maturity level")
        if tuple(bundle.recipe_search_space) != tuple(plan.recipe_search_space):
            mismatches.append("recipe search space")
        proposal_plan_fields = (
            ("configuration mutations", proposal.configuration_changes,
             plan.configuration_mutations),
            ("source patch operations", proposal.source_changes,
             plan.source_patch_operations),
            ("new source files", proposal.new_files, plan.new_source_files),
            ("dependency changes", proposal.dependency_changes,
             plan.dependency_changes),
            ("test additions", proposal.test_additions, plan.test_additions),
            ("proposal recipe search space", proposal.proposed_search_space,
             plan.recipe_search_space),
            ("recipe parameter extensions", proposal.recipe_parameter_extensions,
             plan.recipe_parameter_extensions),
            ("parent recipe IDs", proposal.parent_recipe_ids,
             plan.parent_recipe_ids),
            ("checkpoint shape effect", proposal.checkpoint_shape_effect,
             plan.checkpoint_shape_effect),
            ("changed surfaces", proposal.changed_surfaces,
             plan.changed_surfaces),
        )
        mismatches.extend(
            name for name, proposal_value, plan_value in proposal_plan_fields
            if canonical_json(proposal_value) != canonical_json(plan_value)
        )
        if proposal.resulting_operational_contract != plan.resulting_operational_contract:
            mismatches.append("resulting operational contract")
        mechanism_errors: list[str] = []
        try:
            parent_levels = _authenticated_parent_maturity_levels(bundle, plan)
            validate_implementation_mechanism(
                plan.implementation_kind,
                plan.maturity_level,
                source_patch_operations=plan.source_patch_operations,
                new_source_files=plan.new_source_files,
                test_additions=plan.test_additions,
                dependency_changes=plan.dependency_changes,
                parent_recipe_ids=plan.parent_recipe_ids,
                parent_maturity_levels=parent_levels,
                path="experiment_plan",
            )
        except (OSError, TypeError, ValueError) as exc:
            mechanism_errors.append(str(exc))
        if mismatches:
            return _failed("proposal_schema_validation", "mismatched " + ", ".join(mismatches))
        if mechanism_errors:
            return _failed(
                "proposal_schema_validation",
                "invalid implementation mechanism: " + "; ".join(mechanism_errors),
            )
        try:
            search_schema = build_external_search_schema(bundle)
        except (HPOBridgeError, TypeError, ValueError) as exc:
            return _failed(
                "proposal_schema_validation", f"recipe HPO schema cannot be translated: {exc}",
            )
        return _passed(
            "proposal_schema_validation", "proposal, plan, and bundle agree",
            details={
                "hpo_search_schema_hash": canonical_hash(search_schema),
                "optimizer_default_adjustments": search_schema.get(
                    "discovery_optimizer_default_adjustments", {},
                ),
            },
        )

    def _evidence_gate(
        self,
        proposal: ResearchProposal,
        records: tuple[EvidenceRecord, ...],
    ) -> GateResult:
        try:
            validate_evidence_provenance(records)
            visible = filter_contract_evidence(
                records, problem=self.problem, adapter_spec=self.adapter.spec,
            )
        except Exception as exc:
            return _failed("evidence_provenance_validation", str(exc))
        available = {record.record_id for record in visible}
        missing = sorted(set(proposal.evidence_references) - available)
        if missing:
            return _failed(
                "evidence_provenance_validation",
                f"proposal references absent or pre-final-ineligible evidence: {missing}",
            )
        try:
            authenticated_source_ids = authenticated_source_evidence_ids(
                visible, self.adapter
            )
        except Exception as exc:
            return _failed("evidence_provenance_validation", str(exc))
        cited_source_ids = {
            record.record_id
            for record in visible
            if (
                record.kind == EvidenceKind.REPOSITORY_SOURCE
                and record.record_id in proposal.evidence_references
            )
        }
        if (
            int(proposal.maturity_level) >= 1
            and not cited_source_ids.intersection(authenticated_source_ids)
        ):
            return _failed(
                "evidence_provenance_validation",
                "level 1+ implementation claim lacks cited repository-source "
                "evidence authenticated by the exact trainer adapter",
            )
        cited_source_records = tuple(
            record
            for record in visible
            if record.record_id in cited_source_ids.intersection(
                authenticated_source_ids
            )
        )
        if int(proposal.maturity_level) >= 1:
            coverage_error = self._source_evidence_coverage_error(
                proposal, cited_source_records
            )
            if coverage_error is not None:
                return _failed(
                    "evidence_provenance_validation", coverage_error
                )
        return _passed(
            "evidence_provenance_validation",
            f"validated {len(records)} provenance records, every proposal reference, "
            f"and {len(authenticated_source_ids)} adapter-bound source records",
        )

    def _source_evidence_coverage_error(
        self,
        proposal: ResearchProposal,
        cited_records: tuple[EvidenceRecord, ...],
    ) -> str | None:
        """Bind source authority to the exact path or trusted behavior surface.

        A valid blob from an unrelated file must never authorize an LLM claim
        about another implementation target. Existing files changed by a
        patch require exact-path evidence. For capability/config/new-file
        mechanisms, the operator-authored adapter manifest supplies the
        behavioral surface binding; LLM-authored surface labels are not an
        authority.
        """
        attested_paths = {
            record.source_attestation.relative_path
            for record in cited_records
            if record.source_attestation is not None
        }
        patch_paths = {
            operation.relative_path for operation in proposal.source_changes
        }
        uncovered_paths = sorted(patch_paths - attested_paths)
        if uncovered_paths:
            return (
                "source evidence is not bound to every existing patch target: "
                f"{uncovered_paths}"
            )

        try:
            cited_bindings = self.adapter.source_surface_bindings(attested_paths)
        except (AdapterError, OSError, RuntimeError, TypeError, ValueError) as exc:
            return f"cited source surfaces could not be authenticated: {exc}"
        cited_surfaces = {
            _normalize_surface(surface)
            for surfaces in cited_bindings.values()
            for surface in surfaces
        }

        required_surfaces: set[str] = set()
        # Exact attested patch targets already bind the behavior-bearing edit.
        # An unexposed config capability is a separate implementation claim,
        # even when the same proposal also contains a source patch. Public HPO
        # fields remain authenticated by the compiler's config binding record;
        # only non-public bindings need repository implementation evidence.
        config_paths = {
            ".".join(operation.path)
            for operation in proposal.configuration_changes
        } | {parameter.name for parameter in proposal.proposed_search_space}
        try:
            config_bindings = dict(self.adapter.config_path_bindings(config_paths))
            extensions = resolve_recipe_parameter_extensions(
                self.adapter, proposal, problem=self.problem,
            )
            for path, binding in extensions.items():
                config_bindings[path] = (binding,)
        except (AdapterError, OSError, RuntimeError, TypeError, ValueError) as exc:
            return f"claimed config surfaces could not be authenticated: {exc}"
        for bindings in config_bindings.values():
            for binding in bindings:
                if not binding.public_hpo_exposed:
                    required_surfaces.update(
                        _normalize_surface(surface)
                        for surface in binding.changed_surfaces
                    )

        new_paths = {
            operation.relative_path for operation in proposal.new_files
        }
        if new_paths:
            try:
                new_bindings = self.adapter.source_surface_bindings(new_paths)
            except (AdapterError, OSError, RuntimeError, TypeError, ValueError) as exc:
                return f"new-file source surfaces could not be authenticated: {exc}"
            required_surfaces.update(
                _normalize_surface(surface)
                for surfaces in new_bindings.values()
                for surface in surfaces
            )

        if (
            proposal.implementation_kind == ImplementationKind.DEPENDENCY_INTEGRATION
            or proposal.dependency_changes
        ):
            integration_paths = set(proposal.files_or_modules_affected)
            if not integration_paths:
                return (
                    "dependency integration must name an existing adapter-bound "
                    "source integration point in files_or_modules_affected"
                )
            source_root = self.adapter.source_root.expanduser().resolve()
            invalid_paths: list[str] = []
            for value in sorted(integration_paths):
                path = PurePosixPath(value)
                if (
                    path.is_absolute()
                    or not path.parts
                    or path.as_posix() != value
                    or any(part in {"", ".", ".."} for part in path.parts)
                ):
                    invalid_paths.append(value)
                    continue
                lexical = source_root.joinpath(*path.parts)
                try:
                    resolved = lexical.resolve(strict=True)
                except (OSError, RuntimeError, ValueError):
                    invalid_paths.append(value)
                    continue
                if resolved != lexical or not resolved.is_file():
                    invalid_paths.append(value)
            if invalid_paths:
                return (
                    "dependency integration names unsafe or nonexistent source "
                    f"integration point(s): {invalid_paths}"
                )
            try:
                integration_bindings = self.adapter.source_surface_bindings(
                    integration_paths
                )
            except (AdapterError, OSError, RuntimeError, TypeError, ValueError) as exc:
                return (
                    "dependency integration source surfaces could not be "
                    f"authenticated: {exc}"
                )
            unbound_integration_paths = sorted(
                path
                for path, surfaces in integration_bindings.items()
                if not surfaces
            )
            if unbound_integration_paths:
                return (
                    "dependency integration point is outside the adapter-bound "
                    f"source surface manifest: {unbound_integration_paths}"
                )
            uncited_integration_paths = sorted(
                integration_paths - attested_paths
            )
            if uncited_integration_paths:
                return (
                    "dependency integration lacks exact cited source evidence for "
                    f"integration point(s): {uncited_integration_paths}"
                )

        uncovered_surfaces = sorted(
            required
            for required in required_surfaces
            if not any(
                required == cited
                or required.startswith(cited + "/")
                or cited.startswith(required + "/")
                for cited in cited_surfaces
            )
        )
        if uncovered_surfaces:
            return (
                "source evidence does not cover the adapter-bound implementation "
                f"surface(s): {uncovered_surfaces}"
            )
        return None

    def _constraint_gate(
        self,
        proposal: ResearchProposal | None,
        plan: ExperimentPlan,
        bundle: RecipeBundle,
        *,
        adapter: TrainerAdapter | None = None,
    ) -> GateResult:
        adapter = adapter or self.adapter
        reasons: list[str] = []
        if plan.maturity_level > self.problem.maximum_maturity_level:
            reasons.append("maturity level exceeds the problem contract")
        normalized = {
            # Implementation classes are typed plan facts, not technique names.
            # Operators may permit/prohibit these alongside mechanism/surface
            # classes; schema/compile gates bind the plan to this exact kind.
            _normalize_contract_token(proposal.implementation_kind.value),
            _normalize_contract_token(proposal.mechanism_category),
            *(_normalize_contract_token(item) for item in proposal.compatibility_tags),
            *(_normalize_contract_token(item) for item in proposal.changed_surfaces),
        } if proposal is not None else set()
        prohibited = {
            _normalize_contract_token(item)
            for item in self.problem.solution_constraints.prohibited_classes
        }
        if normalized & prohibited:
            reasons.append(f"prohibited solution class: {sorted(normalized & prohibited)}")
        allowed = {
            _normalize_contract_token(item)
            for item in self.problem.solution_constraints.allowed_classes
        }
        if proposal is not None and allowed and not normalized & allowed:
            reasons.append("proposal is outside the allowed solution classes")

        operational = (
            plan.resulting_operational_contract
            if plan.resulting_operational_contract is not None
            else adapter.spec.operational_contract
        )
        derived_training_behaviors = []
        capabilities = adapter.spec.capabilities
        if capabilities.checkpoint_save_reload:
            derived_training_behaviors.append("checkpoint save and reload")
        if capabilities.full_state_resume:
            derived_training_behaviors.append("full-state resume")
        if capabilities.one_batch_smoke:
            derived_training_behaviors.append("one-batch smoke execution")
        if capabilities.resource_preflight:
            derived_training_behaviors.append("resource preflight")
        operational = OperationalContract(
            solution_properties=operational.solution_properties,
            training_behaviors=_union_contract_tokens(
                operational.training_behaviors, derived_training_behaviors,
            ),
            deployment_properties=operational.deployment_properties,
            deployment_impacts=operational.deployment_impacts,
        )
        solution_properties = {
            _normalize_contract_token(item) for item in operational.solution_properties
        }
        required_solution_properties = {
            _normalize_contract_token(item)
            for item in self.problem.solution_constraints.required_properties
        }
        missing_solution_properties = sorted(
            required_solution_properties - solution_properties
        )
        if missing_solution_properties:
            reasons.append(
                "required solution properties are not declared by the resulting "
                f"operational contract: {missing_solution_properties}"
            )

        training_behaviors = {
            _normalize_contract_token(item) for item in operational.training_behaviors
        }
        required_training_behaviors = {
            _normalize_contract_token(item)
            for item in self.problem.training_constraints.required_behaviors
        }
        missing_training_behaviors = sorted(
            required_training_behaviors - training_behaviors
        )
        if missing_training_behaviors:
            reasons.append(
                "required training behaviors are not declared by the resulting "
                f"operational contract: {missing_training_behaviors}"
            )
        prohibited_training_behaviors = {
            _normalize_contract_token(item)
            for item in self.problem.training_constraints.prohibited_behaviors
        }
        observed_prohibited_behaviors = sorted(
            training_behaviors & prohibited_training_behaviors
        )
        if observed_prohibited_behaviors:
            reasons.append(
                f"prohibited training behaviors: {observed_prohibited_behaviors}"
            )

        deployment_properties = {
            _normalize_contract_token(item) for item in operational.deployment_properties
        }
        required_deployment_properties = {
            _normalize_contract_token(item)
            for item in self.problem.deployment_constraints.required_properties
        }
        missing_deployment_properties = sorted(
            required_deployment_properties - deployment_properties
        )
        if missing_deployment_properties:
            reasons.append(
                "required deployment properties are not declared by the resulting "
                f"operational contract: {missing_deployment_properties}"
            )
        prohibited_impacts = {
            _normalize_contract_token(item)
            for item in self.problem.deployment_constraints.prohibited_impacts
        }
        impact_tokens = {
            *(_normalize_contract_token(item) for item in (
                (proposal.deployment_impact, *proposal.changed_surfaces, *proposal.incompatibility_tags)
                if proposal is not None else ()
            )),
            *(
                _normalize_contract_token(item)
                for item in operational.deployment_impacts
            ),
        }
        if impact_tokens & prohibited_impacts:
            reasons.append(f"prohibited deployment impact: {sorted(impact_tokens & prohibited_impacts)}")

        training_limits: Mapping[str, int] = {}
        constrained_training_limits = {
            "max_epochs": self.problem.training_constraints.max_epochs,
            "max_steps": self.problem.training_constraints.max_steps,
        }
        if any(limit is not None for limit in constrained_training_limits.values()):
            resolver = getattr(adapter, "training_budget_values", None)
            if not callable(resolver):
                reasons.append(
                    "trainer adapter cannot resolve declared epoch/step budget controls"
                )
            else:
                try:
                    training_limits = resolver(
                        bundle.resolved_base_config,
                        limit_names=tuple(
                            name for name, limit in constrained_training_limits.items()
                            if limit is not None and name in adapter.spec.training_budget_config_paths
                        ),
                    )
                except (AdapterError, KeyError, TypeError, ValueError) as exc:
                    reasons.append(f"training budget controls could not be resolved: {exc}")
        for limit_name, maximum in constrained_training_limits.items():
            if maximum is None:
                continue
            config_path = adapter.spec.training_budget_config_paths.get(limit_name)
            if not config_path:
                reasons.append(
                    f"cannot verify {limit_name}: trainer adapter does not declare its config path"
                )
                continue
            configured = training_limits.get(limit_name)
            if configured is None:
                reasons.append(
                    f"cannot verify {limit_name}: no resolved integral value was produced"
                )
                continue
            if configured > maximum:
                reasons.append(
                    f"configured {limit_name} {configured} exceeds limit {maximum}"
                )
            for parameter in bundle.recipe_search_space:
                if parameter.name != config_path:
                    continue
                search_maximum, error = _parameter_maximum(parameter)
                if error:
                    reasons.append(f"cannot verify {limit_name} search space: {error}")
                elif search_maximum is not None and search_maximum > maximum:
                    reasons.append(
                        f"recipe search space for {limit_name} reaches {search_maximum}, "
                        f"exceeding limit {maximum}"
                    )

        resource = bundle.resource_profile
        proposal_resource_floor = (
            proposal.total_estimated_resource_requirements
            if proposal is not None else ResourceProfile()
        )
        resource_shortfalls = resource_requirement_shortfalls(
            resource,
            proposal_resource_floor,
        )
        if resource_shortfalls:
            reasons.append(
                "compiled resource profile understates proposal total training/"
                "inference estimate for field(s): "
                + ", ".join(sorted(resource_shortfalls))
            )
        hardware = self.problem.hardware_limits
        deployment = self.problem.deployment_constraints
        wall_limit = self.problem.training_constraints.max_wall_time_seconds_per_run
        if wall_limit is not None and resource.wall_time_seconds > wall_limit:
            reasons.append(
                f"wall-time estimate {resource.wall_time_seconds} exceeds per-run limit {wall_limit}"
            )
        if hardware.accelerator_type is not None:
            if resource.accelerator_type is None:
                reasons.append("accelerator type estimate is absent")
            elif _normalize_contract_token(resource.accelerator_type) != _normalize_contract_token(
                hardware.accelerator_type
            ):
                reasons.append(
                    f"accelerator type {resource.accelerator_type!r} does not satisfy "
                    f"required type {hardware.accelerator_type!r}"
                )
        comparisons = (
            (hardware.accelerator_count, resource.accelerator_count, "accelerator count"),
            (hardware.accelerator_memory_bytes, resource.peak_gpu_memory_bytes, "GPU memory"),
            (hardware.cpu_count, resource.cpu_count, "CPU count"),
            (hardware.cpu_memory_bytes, resource.peak_cpu_memory_bytes, "CPU memory"),
            (hardware.disk_bytes, resource.disk_bytes, "disk usage"),
            (deployment.max_inference_latency_ms, resource.inference_latency_ms, "inference latency"),
            (deployment.max_inference_memory_bytes, resource.inference_memory_bytes, "inference memory"),
            (deployment.max_checkpoint_bytes, resource.checkpoint_bytes, "checkpoint size"),
        )
        for limit, value, label in comparisons:
            if limit is None:
                continue
            if value is None:
                reasons.append(f"{label} estimate is absent; cannot verify limit {limit}")
            elif value > limit:
                reasons.append(f"{label} estimate {value} exceeds limit {limit}")
        if reasons:
            return _failed(
                "user_constraint_validation", "; ".join(reasons),
                details={
                    "training_budget_values": dict(training_limits),
                    "operational_contract": operational.to_dict(),
                    "resource_profile": resource.to_dict(),
                    "proposal_resource_floor": (
                        proposal_resource_floor.to_dict()
                    ),
                },
            )
        return _passed(
            "user_constraint_validation",
            "proposal, exact operational properties, and resource estimates satisfy constraints",
            details={
                "training_budget_values": dict(training_limits),
                "operational_contract": operational.to_dict(),
                "resource_profile": resource.to_dict(),
                "proposal_resource_floor": (
                    proposal_resource_floor.to_dict()
                ),
            },
        )

    def _immutable_contract_gate(
        self,
        bundle: RecipeBundle,
        *,
        adapter: TrainerAdapter | None = None,
    ) -> GateResult:
        adapter = adapter or self.adapter
        expected_dataset = self.problem.dataset
        expected_evaluator = self.problem.evaluator
        if expected_dataset is None or expected_evaluator is None:
            return _failed("immutable_split_metric_validation", "problem contract is incomplete")
        reasons = []
        if bundle.dataset_contract.fingerprint != expected_dataset.fingerprint:
            reasons.append("dataset fingerprint changed")
        if bundle.dataset_contract.to_dict() != expected_dataset.to_dict():
            reasons.append("dataset or split contract changed")
        if bundle.evaluator_contract.fingerprint != expected_evaluator.fingerprint:
            reasons.append("evaluator fingerprint changed")
        if bundle.evaluator_contract.to_dict() != expected_evaluator.to_dict():
            reasons.append("evaluator semantics changed")
        try:
            visible_names = tuple(
                split.name for split in expected_dataset.splits
                if not split.purpose.is_test
            )
            # Dataset artifacts are intentionally absent from the projected
            # recipe tree.  Fingerprint the pinned original inputs, then mount
            # only phase-authorized splits into the empty-root namespace.
            observed_splits = dict(
                self.adapter.dataset_split_fingerprints(visible_names)
            )
            expected_splits = {
                split.name: split.fingerprint for split in expected_dataset.splits
                if not split.purpose.is_test
            }
            if set(observed_splits) != set(expected_splits):
                reasons.append(
                    "adapter-derived split names differ from the problem contract: "
                    f"observed={sorted(observed_splits)}, expected={sorted(expected_splits)}"
                )
            for split_name in sorted(set(observed_splits) & set(expected_splits)):
                if observed_splits[split_name] != expected_splits[split_name]:
                    reasons.append(
                        f"adapter-derived fingerprint changed for split {split_name!r}"
                    )
            observed_evaluator = adapter.evaluator_fingerprint()
            if observed_evaluator != expected_evaluator.fingerprint:
                reasons.append("adapter-derived evaluator fingerprint changed")
        except (AdapterError, OSError, RuntimeError, ValueError) as exc:
            reasons.append(f"could not independently fingerprint immutable inputs: {exc}")
        if reasons:
            return _failed("immutable_split_metric_validation", "; ".join(reasons))
        return _passed(
            "immutable_split_metric_validation",
            "bundle metadata and independently derived dataset/evaluator fingerprints are unchanged",
        )

    @staticmethod
    def _source_application_gate(
        plan: ExperimentPlan,
        bundle: RecipeBundle,
        *,
        adapter: TrainerAdapter | None = None,
        problem: ProblemSpec | None = None,
    ) -> GateResult:
        try:
            source = _authenticate_source_directory(bundle)
        except (IsolationError, OSError) as exc:
            return _failed(
                "source_patch_application",
                f"isolated source contains an unsafe filesystem component: {exc}",
            )
        changing = bool(plan.source_patch_operations or plan.new_source_files or plan.test_additions)
        if not source.is_dir():
            return _failed("source_patch_application", f"isolated source is absent: {source}")
        if changing and source.resolve() == Path.cwd().resolve():
            return _failed("source_patch_application", "code-changing bundle points at the controller checkout")
        try:
            expected = compiled_source_identity(plan, source)
        except RecipeCompilationError as exc:
            return _failed("source_patch_application", str(exc))
        if expected != bundle.source_patch_plugin_hash:
            return _failed("source_patch_application", "bundle patch/plugin hash is inconsistent")
        if adapter is None:
            return _failed(
                "source_patch_application",
                "source surface bindings cannot be verified without a recipe-bound adapter",
            )
        behavior_paths = tuple(dict.fromkeys(
            operation.relative_path
            for operation in (*plan.source_patch_operations, *plan.new_source_files)
        ))
        test_paths = tuple(dict.fromkeys(
            operation.relative_path for operation in plan.test_additions
        ))
        operation_paths = tuple(dict.fromkeys((*behavior_paths, *test_paths)))
        try:
            _validate_extension_materialization(plan, source)
            bindings = {
                path: tuple(surfaces)
                for path, surfaces in adapter.source_surface_bindings(operation_paths).items()
            }
            for path in test_paths:
                if bindings.get(path):
                    continue
                parsed = Path(path)
                test_only = (
                    "tests" in parsed.parts
                    or parsed.name.startswith("test_")
                    or parsed.name.endswith("_test.py")
                )
                if test_only:
                    bindings[path] = ("tests",)
            (
                config_bound_surfaces,
                config_binding_record,
                config_path_effects,
                config_maturity,
                registered_plugins,
            ) = _bind_config_surfaces(adapter, plan, problem=problem)
            registered_plugin_records = _authenticate_registered_plugins(
                adapter, registered_plugins
            )
            source_manifest_fingerprint = adapter.source_manifest_hash()
        except (
            AdapterError, OSError, RecipeCompilationError, RuntimeError,
            TypeError, ValueError,
        ) as exc:
            return _failed(
                "source_patch_application",
                f"could not derive trusted source/config surfaces: {exc}",
            )
        unmapped = sorted(path for path, surfaces in bindings.items() if not surfaces)
        declared = {_normalize_surface(surface) for surface in plan.changed_surfaces}
        actual = {
            _normalize_surface(surface)
            for path, surfaces in bindings.items()
            for surface in surfaces
            if not (path in test_paths and _normalize_surface(surface) == "tests")
        }
        missing = sorted(
            surface for surface in actual
            if not any(
                surface == candidate or surface.startswith(candidate + "/")
                for candidate in declared
            )
        )
        bound = tuple(sorted(declared | actual | set(config_bound_surfaces)))
        if unmapped or missing:
            return _failed(
                "source_patch_application",
                "source surface binding is incomplete: "
                f"unmapped={unmapped}, undeclared={missing}",
            )
        if tuple(bundle.compatibility.changed_surfaces) != bound:
            return _failed(
                "source_patch_application",
                "bundle compatibility surfaces differ from deterministic source bindings",
            )
        if plan.maturity_level < config_maturity:
            return _failed(
                "source_patch_application",
                "plan maturity level understates trusted config field exposure",
            )
        expected_shape_effect = _aggregate_checkpoint_shape_effect(
            plan, tuple(config_path_effects.values())
        )
        if bundle.checkpoint_shape_effect != expected_shape_effect:
            return _failed(
                "source_patch_application",
                "bundle checkpoint shape effect differs from trusted config bindings",
            )
        binding_path = Path(bundle.output_root).parent / "source_surface_bindings.json"
        expected_binding_record = {
            "changed_surfaces": list(bound),
            "destinations": {
                path: list(surfaces) for path, surfaces in sorted(bindings.items())
            },
        }
        try:
            if binding_path.is_symlink():
                raise OSError("binding record is a symlink")
            persisted_bindings = json.loads(binding_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            return _failed(
                "source_patch_application",
                f"source surface binding record is unavailable: {exc}",
            )
        if persisted_bindings != expected_binding_record:
            return _failed(
                "source_patch_application",
                "persisted source surface bindings differ from inspected destinations",
            )
        config_binding_record["changed_surfaces"] = list(bound)
        config_binding_path = Path(bundle.output_root).parent / "config_field_bindings.json"
        try:
            if config_binding_path.is_symlink():
                raise OSError("config binding record is a symlink")
            persisted_config_bindings = json.loads(
                config_binding_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError, TypeError) as exc:
            return _failed(
                "source_patch_application",
                f"config field binding record is unavailable: {exc}",
            )
        if persisted_config_bindings != config_binding_record:
            return _failed(
                "source_patch_application",
                "persisted config field bindings differ from inspected adapter bindings",
            )
        plugin_details: dict[str, Any] = {}
        if registered_plugins:
            plugin_binding_path = (
                Path(bundle.output_root).parent / "registered_plugin_bindings.json"
            )
            expected_plugin_bindings = {"plugins": list(registered_plugin_records)}
            try:
                if plugin_binding_path.is_symlink():
                    raise OSError("registered plugin binding record is a symlink")
                persisted_plugin_bindings = json.loads(
                    plugin_binding_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError, TypeError) as exc:
                return _failed(
                    "source_patch_application",
                    f"registered plugin binding record is unavailable: {exc}",
                )
            if persisted_plugin_bindings != expected_plugin_bindings:
                return _failed(
                    "source_patch_application",
                    "persisted registered plugin bindings differ from authenticated source",
                )
            plugin_details["registered_plugin_bindings"] = expected_plugin_bindings
        for operation in (*plan.new_source_files, *plan.test_additions):
            path = source / operation.relative_path
            if not path.is_file() or path.is_symlink():
                return _failed("source_patch_application", f"new file is missing or unsafe: {path}")
            if canonical_hash(path.read_text(encoding="utf-8")) == "":  # pragma: no cover
                return _failed("source_patch_application", f"could not hash {path}")
            if _streaming_sha256(path) != operation.content_sha256:
                return _failed("source_patch_application", f"new file content changed: {path}")
        return _passed(
            "source_patch_application",
            "compiled source, patch identity, and deterministic surface bindings are present",
            details={
                "source_manifest_fingerprint": source_manifest_fingerprint,
                "source_surface_bindings": expected_binding_record,
                "config_field_bindings": config_binding_record,
                **plugin_details,
            },
        )

    def _dependency_license_gate(
        self,
        proposal: ResearchProposal | None,
        plan: ExperimentPlan,
        bundle: RecipeBundle,
    ) -> GateResult:
        if proposal is not None and proposal.license_review.status == "rejected":
            return _failed("dependency_license_checks", "license review rejected the proposal")
        if proposal is not None and proposal.license_review.required and proposal.license_review.status != "approved":
            return _failed("dependency_license_checks", "required license review is not approved")
        for dependency in plan.dependency_changes:
            if dependency.action.value != "remove" and not dependency.license:
                return _failed(
                    "dependency_license_checks",
                    f"dependency {dependency.name!r} has no recorded license",
                )
        if not plan.dependency_changes:
            return _not_applicable("dependency_license_checks", "the recipe changes no dependencies")
        if self.dependency_checker is None:
            return _failed(
                "dependency_license_checks",
                "dependency changes require a trusted resolver/checker",
            )
        try:
            if isinstance(self.dependency_checker, ConfiguredDependencyChecker):
                def isolate_resolver(
                    argv: Sequence[str],
                    *,
                    cwd: Path,
                    environment: Mapping[str, str],
                    output: Path,
                    read_only_paths: Iterable[Path],
                    trusted_files: Iterable[Path],
                ) -> tuple[str, ...]:
                    return self._sandbox_command(
                        bundle,
                        argv,
                        cwd=cwd,
                        environment=environment,
                        writable_paths=(output,),
                        read_only_paths=read_only_paths,
                        trusted_files=trusted_files,
                        accessible_splits=(),
                        manifest_path=output / "resolver_sandbox.json",
                    )

                ok, reason, details = self.dependency_checker(
                    bundle, plan, command_isolator=isolate_resolver,
                )
            else:
                ok, reason, details = self.dependency_checker(bundle, plan)
        except Exception as exc:
            return _failed("dependency_license_checks", f"dependency checker failed: {exc}")
        try:
            resource_usage, resource_provenance, execution_evidence = (
                _accounting_from_details(details)
            )
        except (TypeError, ValueError) as exc:
            return _failed(
                "dependency_license_checks",
                f"dependency checker returned invalid command accounting: {exc}",
            )
        if ok:
            try:
                authenticated = validate_and_issue_resolution_receipt(bundle, plan)
            except DependencyResolutionError as exc:
                return _failed(
                    "dependency_license_checks",
                    "dependency checker did not yield an authenticated environment: "
                    f"{exc}",
                    details=details,
                )
            details = {
                **dict(details),
                "resolved_environment_identity": authenticated.execution_identity,
                "resolution_receipt_hash": authenticated.receipt.content_hash,
            }
        result_factory = _passed if ok else _failed
        return result_factory(
            "dependency_license_checks",
            reason,
            details=details,
            resource_usage=resource_usage,
            resource_provenance=resource_provenance,
            execution_evidence=execution_evidence,
        )

    @staticmethod
    def _secret_scan_gate(
        proposal: ResearchProposal | None,
        plan: ExperimentPlan,
        bundle: RecipeBundle,
    ) -> GateResult:
        texts = [
            *((proposal.implementation_plan, proposal.exact_behavior_change)
              if proposal is not None else ()),
            *(operation.unified_diff for operation in plan.source_patch_operations),
            *(operation.content for operation in (*plan.new_source_files, *plan.test_additions)),
            canonical_json(bundle.resolved_base_config),
        ]
        matches = []
        for index, text in enumerate(texts):
            if any(pattern.search(text) for pattern in _SECRET_PATTERNS):
                matches.append(index)
        if matches:
            return _failed("secret_scanning", f"secret-like material found in inputs {matches}")
        return _passed("secret_scanning", "no secret-like material found in recipe inputs")

    @staticmethod
    def _output_isolation_gate(bundle: RecipeBundle) -> GateResult:
        marker_descriptor = -1
        output_descriptor = -1
        marker_created = False
        marker_name = f".discovery-write-test-{secrets.token_hex(16)}"
        try:
            _, _, lexical_output = _recipe_output_layout(bundle)
            output = _authenticate_output_directory(
                bundle, lexical_output, create=True
            )
            source = _authenticate_source_directory(bundle)
            resolved_output = output.resolve(strict=True)
            if (
                source == resolved_output
                or source in resolved_output.parents
                or resolved_output in source.parents
            ):
                return _failed(
                    "output_path_isolation", "source and output trees overlap"
                )
            nofollow = getattr(os, "O_NOFOLLOW", None)
            if nofollow is None:
                raise OSError("write probe requires O_NOFOLLOW")
            output_descriptor = open_directory_nofollow(output)
            marker_descriptor = os.open(
                marker_name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | nofollow,
                0o600,
                dir_fd=output_descriptor,
            )
            marker_created = True
            os.write(marker_descriptor, b"isolated\n")
            os.fsync(marker_descriptor)
            os.close(marker_descriptor)
            marker_descriptor = -1
            os.unlink(marker_name, dir_fd=output_descriptor)
            marker_created = False
            os.fsync(output_descriptor)
        except (IsolationError, OSError) as exc:
            return _failed(
                "output_path_isolation", f"output tree is unsafe or not writable: {exc}"
            )
        finally:
            if marker_descriptor >= 0:
                os.close(marker_descriptor)
            if marker_created and output_descriptor >= 0:
                try:
                    os.unlink(marker_name, dir_fd=output_descriptor)
                except FileNotFoundError:
                    pass
            if output_descriptor >= 0:
                os.close(output_descriptor)
        return _passed("output_path_isolation", "output tree is writable and isolated from source")

    @staticmethod
    def _default_formatting_gate(
        plan: ExperimentPlan,
        source_root: Path,
    ) -> GateResult:
        """Inspect final compiled bytes for every source path changed by a plan."""
        relative_paths = tuple(dict.fromkeys(
            operation.relative_path
            for operation in (
                *plan.source_patch_operations,
                *plan.new_source_files,
                *plan.test_additions,
            )
        ))
        bad: list[str] = []
        unreadable: list[str] = []
        root = source_root.resolve()
        for relative_path in relative_paths:
            path = source_root / relative_path
            try:
                if path.is_symlink() or not path.is_file():
                    raise OSError("path is absent, not a file, or a symlink")
                path.resolve().relative_to(root)
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError, ValueError) as exc:
                unreadable.append(f"{relative_path}: {exc}")
                continue
            if any(line.endswith((" ", "\t")) for line in content.splitlines()):
                bad.append(relative_path)
            if content and not content.endswith("\n"):
                bad.append(relative_path)
        if unreadable:
            return _failed(
                "formatting",
                "could not inspect compiled modified files: "
                f"{sorted(unreadable)}",
            )
        if bad:
            return _failed(
                "formatting",
                "compiled modified files have trailing whitespace/newline issues: "
                f"{sorted(set(bad))}",
            )
        return _passed(
            "formatting",
            "compiled modified text satisfies deterministic whitespace checks",
            details={"inspected_paths": sorted(relative_paths)},
        )

    def _default_static_gate(
        self,
        source_root: Path,
        environment: Mapping[str, str],
    ) -> GateResult:
        del environment
        python_files = list(source_root.rglob("*.py"))
        if not python_files:
            return _not_applicable("static_analysis", "the source tree has no Python files")
        failures = []
        started = time.monotonic()
        for path in python_files:
            try:
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            except (OSError, SyntaxError, UnicodeError) as exc:
                failures.append(f"{path.relative_to(source_root)}: {exc}")
        if failures:
            return GateResult(
                "static_analysis", GateStatus.FAILED, True,
                "; ".join(failures[:20]), duration_seconds=time.monotonic() - started,
            )
        return GateResult(
            "static_analysis", GateStatus.PASSED, True,
            f"parsed {len(python_files)} Python files without modifying the source tree",
            duration_seconds=time.monotonic() - started,
        )

    def _runtime_gates(
        self,
        bundle: RecipeBundle,
        *,
        adapter: TrainerAdapter | None = None,
    ) -> list[GateResult]:
        results: list[GateResult] = []
        if adapter is None:
            try:
                adapter = self.adapter.clone_for_source(
                    Path(bundle.isolated_source_path),
                    source_revision=bundle.base_source_revision,
                    model_fingerprint=bundle.resulting_model_fingerprint,
                )
            except Exception as exc:
                results.append(_failed(
                    "imports", f"could not initialize isolated trainer adapter: {exc}",
                ))
                reason = _failed_prerequisite_reason(results)
                assert reason is not None
                results.extend(
                    result for result in _runtime_skip_results(self.policy, reason)
                    if result.name != "imports"
                )
                return results
        if adapter.source_root.resolve() != Path(bundle.isolated_source_path).resolve():
            results.append(_failed(
                "imports", "runtime adapter is not bound to recipe source",
            ))
            reason = _failed_prerequisite_reason(results)
            assert reason is not None
            results.extend(
                result for result in _runtime_skip_results(self.policy, reason)
                if result.name != "imports"
            )
            return results
        try:
            config_path = _materialize_compiled_config_snapshot(bundle, adapter)
        except (IsolationError, OSError, TypeError, ValueError) as exc:
            results.append(_failed(
                "configuration_resolution",
                f"compiled recipe configuration is unauthenticated: {exc}",
            ))
            reason = _failed_prerequisite_reason(results)
            assert reason is not None
            results.extend(
                result for result in _runtime_skip_results(self.policy, reason)
                if result.name != "configuration_resolution"
            )
            return results
        try:
            smoke_output = _authenticate_output_directory(
                bundle,
                _feasibility_output_root(bundle, self.command_executor) / "smoke",
                create=True,
            )
            # The recipe's own smoke command is untrusted and may fabricate
            # booleans, resource values, or checkpoint metadata.  Only the
            # hash-pinned base-adapter harness may write the gate contract.
            invocation = self.adapter.build_trusted_feasibility_command(
                isolated_source_root=Path(bundle.isolated_source_path),
                config_path=config_path,
                output_dir=smoke_output,
            )
            environment = self._command_environment(invocation.environment)
            trusted_context = None
            if getattr(self.command_executor, "trusted_feasibility_routing_enabled", False) is True:
                trusted_context = TrustedFeasibilityContext.create(
                    bundle=bundle, argv=tuple(invocation.argv), cwd=Path(invocation.cwd), environment=environment,
                    configuration_path=config_path, output_root=smoke_output,
                    trusted_harness=self.adapter.spec.trusted_feasibility_harness,
                    trusted_files=self.adapter.trusted_feasibility_files())
            isolated_argv = self._sandbox_command(
                bundle,
                invocation.argv,
                cwd=Path(invocation.cwd),
                environment=environment,
                writable_paths=(smoke_output,),
                read_only_paths=(config_path,),
                trusted_files=self.adapter.trusted_feasibility_files().values(),
                accessible_splits=(
                    *(
                        split.name for split in self.problem.dataset.splits
                        if split.purpose.value == "train"
                    ),
                    *(self._holdout_boundary(bundle).training_validation_split_names
                      if self.adapter.spec.training_validation_inputs
                      else self.problem.validation_policy.exploration_split_names),
                ),
                fit_with_exploration_validation=bool(self.adapter.spec.training_validation_inputs),
                authenticate_recipe_environment=True,
                manifest_path=self._sandbox_manifest_path(
                    bundle, "trusted-smoke", namespace=_gate_output_namespace(self.command_executor)),
                trusted_feasibility_context=trusted_context,
            )
        except Exception as exc:
            results.append(_failed(
                "one_batch_smoke_execution",
                f"trusted smoke harness is unavailable: {exc}",
            ))
            reason = _failed_prerequisite_reason(results)
            assert reason is not None
            results.extend(
                result for result in _runtime_skip_results(self.policy, reason)
                if result.name != "one_batch_smoke_execution"
            )
            return results
        prepared_invocation = None
        if isinstance(isolated_argv, PreparedTrustedCommand):
            prepared_invocation = isolated_argv.preparation
            environment = prepared_invocation.context.to_dict()["environment"]
            isolated_argv = isolated_argv.argv
        smoke_command = _command_gate(
            "one_batch_smoke_execution",
            isolated_argv,
            cwd=Path(invocation.cwd),
            environment=environment,
            policy=self.policy,
            executor=self.command_executor,
            prepared_invocation=prepared_invocation,
        )
        results.append(smoke_command)
        if smoke_command.status != GateStatus.PASSED:
            reason = _failed_prerequisite_reason(results)
            assert reason is not None
            results.extend(
                result for result in _runtime_skip_results(self.policy, reason)
                if result.name != "one_batch_smoke_execution"
            )
            return results
        try:
            _verify_compiled_config_snapshot(bundle, self.adapter, config_path)
            _authenticated_compiled_config(bundle, self.adapter)
            # Detect any host-side mutation during execution; the sandbox also
            # mounts this compiler-owned file read-only for the trainer.
            self.adapter.trusted_feasibility_files()
        except (AdapterError, IsolationError, OSError, ValueError) as exc:
            results.extend(
                _failed(name, f"trusted feasibility harness identity changed: {exc}")
                for name in self.policy.required_smoke_checks
            )
            reason = _failed_prerequisite_reason(results)
            assert reason is not None
            results.extend((
                _skipped("checkpoint_artifact_integrity", reason, required=True),
                _skipped("resource_memory_preflight", reason, required=True),
                _skipped("evaluation_metric_parsing", reason, required=True),
            ))
            return results

        contract_path = smoke_output / "discovery_smoke.json"
        try:
            _authenticate_output_directory(bundle, smoke_output, create=False)
            raw = _read_bounded_regular_file_nofollow(
                contract_path,
                maximum_bytes=1_048_576,
                label="smoke contract",
            )
            contract = json.loads(raw)
            if not isinstance(contract, dict) or not isinstance(contract.get("checks"), dict):
                raise ValueError("expected an object with a checks object")
        except (OSError, ValueError, TypeError) as exc:
            results.extend(
                _failed(name, f"invalid discovery_smoke.json: {exc}")
                for name in self.policy.required_smoke_checks
            )
            reason = _failed_prerequisite_reason(results)
            assert reason is not None
            results.extend((
                _skipped("checkpoint_artifact_integrity", reason, required=True),
                _skipped("resource_memory_preflight", reason, required=True),
                _skipped("evaluation_metric_parsing", reason, required=True),
            ))
            return results

        checks = contract["checks"]
        training_observation: TrainingMetricObservation | FixedEndpointMetricObservation | None = None
        parity_required = "evaluator_parity" in self.policy.required_smoke_checks
        for name in self.policy.required_smoke_checks:
            if name == "evaluator_parity":
                if name in checks:
                    results.append(_failed(
                        name,
                        "legacy evaluator_parity smoke assertions are not trusted; "
                        "a typed training_metric_observation is required",
                    ))
                    continue
                try:
                    keys = {key for key in ("training_metric_observation", "fixed_endpoint_metric_observation")
                            if key in contract}
                    endpoint = adapter.spec.checkpoint_policy.selection_checkpoint_role == "fixed_endpoint"
                    expected_key = "fixed_endpoint_metric_observation" if endpoint else "training_metric_observation"
                    if keys != {expected_key}:
                        raise ValueError("exactly the declared checkpoint selection observation is required")
                    if endpoint:
                        if adapter.spec.training_validation_inputs:
                            raise ValueError("fixed endpoint parity requires training without validation input grants")
                        training_observation = FixedEndpointMetricObservation.from_mapping(contract[expected_key])
                    else:
                        training_observation = TrainingMetricObservation.from_mapping(contract[expected_key])
                except (TypeError, ValueError) as exc:
                    results.append(_failed(
                        name, f"invalid {'fixed-endpoint reference' if endpoint else 'training-time metric'} observation: {exc}",
                    ))
                continue
            value = checks.get(name)
            if isinstance(value, bool):
                ok, detail = value, ""
            elif isinstance(value, dict):
                ok = value.get("passed") is True
                detail = str(value.get("reason", ""))
            else:
                ok, detail = False, "check is absent or malformed"
            if ok and name == "full_state_resume":
                ok, resume_detail = self._validate_resume_state(contract, adapter)
                detail = detail or resume_detail
            results.append((_passed if ok else _failed)(
                name,
                detail or ("trainer smoke attested pass" if ok else "trainer smoke attested failure"),
            ))

        blocked_reason = _failed_prerequisite_reason(results)
        if blocked_reason is not None:
            results.extend((
                _skipped(
                    "checkpoint_artifact_integrity", blocked_reason, required=True,
                ),
                _skipped(
                    "resource_memory_preflight", blocked_reason, required=True,
                ),
                _skipped(
                    "evaluation_metric_parsing", blocked_reason, required=True,
                ),
            ))
            self._append_deferred_parity_skip(
                results, parity_required=parity_required, reason=blocked_reason,
            )
            return results

        checkpoint_result = self._checkpoint_artifact_gate(adapter, smoke_output)
        results.append(checkpoint_result)
        blocked_reason = _failed_prerequisite_reason(results)
        if blocked_reason is not None:
            results.extend((
                _skipped(
                    "resource_memory_preflight", blocked_reason, required=True,
                ),
                _skipped(
                    "evaluation_metric_parsing", blocked_reason, required=True,
                ),
            ))
            self._append_deferred_parity_skip(
                results, parity_required=parity_required, reason=blocked_reason,
            )
            return results

        resource_result = self._resource_preflight_gate(contract, bundle)
        results.append(resource_result)
        blocked_reason = _failed_prerequisite_reason(results)
        if blocked_reason is not None:
            results.append(_skipped(
                "evaluation_metric_parsing", blocked_reason, required=True,
            ))
            self._append_deferred_parity_skip(
                results, parity_required=parity_required, reason=blocked_reason,
            )
            return results
        if self.policy.run_evaluation_parser:
            evaluation_result = self._evaluation_parser_gate(
                adapter, bundle, config_path, smoke_output
            )
            results.append(evaluation_result)
            for split_name in self.problem.validation_policy.exploration_split_names[1:]:
                split_result = self._evaluation_parser_gate(
                    adapter, bundle, config_path, smoke_output, split_name=split_name,
                )
                results.append(replace(split_result, name=f"evaluation_metric_parsing.{split_name}"))
            if parity_required:
                assert training_observation is not None
                results.append(self._evaluator_parity_gate(
                    training_observation,
                    evaluation_result,
                    adapter=adapter,
                    smoke_output=smoke_output,
                ))
        else:
            reason = "evaluation parser gate disabled by trusted policy"
            results.append(_skipped(
                "evaluation_metric_parsing",
                reason,
                required=True,
            ))
            self._append_deferred_parity_skip(
                results, parity_required=parity_required, reason=reason,
            )
        return results

    @staticmethod
    def _append_deferred_parity_skip(
        results: list[GateResult],
        *,
        parity_required: bool,
        reason: str,
    ) -> None:
        """Record a withheld parity comparison exactly once."""
        if parity_required and not any(
            result.name == "evaluator_parity" for result in results
        ):
            results.append(_skipped("evaluator_parity", reason, required=True))

    @staticmethod
    def _validate_resume_state(
        contract: Mapping[str, Any],
        adapter: CommandTrainerAdapter,
    ) -> tuple[bool, str]:
        state = contract.get("resume_state")
        if not isinstance(state, Mapping):
            return False, "full-state resume needs a structured resume_state record"
        restored = state.get("restored_fields")
        if not isinstance(restored, list):
            return False, "resume_state.restored_fields must be an array"
        if (
            any(type(name) is not str or not name.strip() for name in restored)
            or len(set(restored)) != len(restored)
        ):
            return False, "resume_state.restored_fields must contain unique nonempty strings"
        missing = sorted(set(adapter.checkpoint_policy.required_resume_state) - set(restored))
        if missing:
            return False, f"resume did not restore required fields: {missing}"
        counters = tuple(state.get(name) for name in (
            "before_epoch", "after_epoch", "before_global_step", "after_global_step",
        ))
        if any(type(value) is not int or value < 0 for value in counters):
            return False, "resume_state epoch/global-step observations must be nonnegative integers"
        before_epoch, after_epoch, before_step, after_step = counters
        if after_epoch < before_epoch or after_step <= before_step:
            return False, "resumed execution did not make monotonic global-step progress"
        return True, "model/optimizer/scheduler/epoch/global-step restored and advanced"

    def _checkpoint_artifact_gate(
        self,
        adapter: CommandTrainerAdapter,
        output: Path,
    ) -> GateResult:
        try:
            artifacts = adapter.discover_checkpoints(output, hash_files=True)
        except Exception as exc:
            return _failed("checkpoint_artifact_integrity", f"checkpoint discovery failed: {exc}")
        selection_role = self.adapter.spec.checkpoint_policy.selection_checkpoint_role
        by_role: dict[str, list[CheckpointArtifact]] = {selection_role: [], "latest_progress": []}
        for artifact in artifacts:
            by_role.setdefault(artifact.role, []).append(artifact)
        role_counts = {
            role: len(by_role[role])
            for role in (selection_role, "latest_progress")
        }
        if (role_counts != {selection_role: 1, "latest_progress": 1}
                or set(by_role) != {selection_role, "latest_progress"}):
            return _failed(
                "checkpoint_artifact_integrity",
                f"smoke run must emit exactly one {selection_role.replace('_', '-')} and exactly one "
                f"latest-progress artifact; found {role_counts}",
            )
        inodes: dict[tuple[int, int], str] = {}
        for artifact in artifacts:
            path = Path(artifact.path)
            compatibility = adapter.check_checkpoint_compatibility(path)
            if not compatibility.compatible:
                return _failed(
                    "checkpoint_artifact_integrity",
                    "smoke checkpoint does not attest the compiled recipe model identity: "
                    f"{compatibility.reason}",
                )
            try:
                resolved = path.resolve(strict=True)
                if resolved == path.parent.resolve() / path.name and path.is_symlink():
                    # A normal symlink can resolve to this lexical path only through
                    # a cycle, which ``resolve(strict=True)`` generally catches.
                    return _failed("checkpoint_artifact_integrity", f"unsafe checkpoint link: {path}")
                stats = resolved.stat()
            except (OSError, RuntimeError) as exc:
                return _failed("checkpoint_artifact_integrity", f"checkpoint link is invalid: {path}: {exc}")
            inode = (stats.st_dev, stats.st_ino)
            other_role = inodes.get(inode)
            if other_role and other_role != artifact.role:
                return _failed(
                    "checkpoint_artifact_integrity",
                    f"{selection_role.replace('_', '-')} and latest-progress checkpoints share a mutable inode",
                )
            inodes[inode] = artifact.role
        return _passed(
            "checkpoint_artifact_integrity",
            "separate best/progress checkpoint artifacts are readable and content hashed",
            details={"artifacts": [item.path for item in artifacts]},
        )

    def _resource_preflight_gate(
        self,
        contract: Mapping[str, Any],
        bundle: RecipeBundle,
    ) -> GateResult:
        raw = contract.get("resource_usage", {})
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            return _failed("resource_memory_preflight", "smoke resource_usage is not an object")
        try:
            gpu_memory = int(raw.get("peak_gpu_memory_bytes", bundle.resource_profile.peak_gpu_memory_bytes))
            cpu_memory = int(raw.get("peak_cpu_memory_bytes", bundle.resource_profile.peak_cpu_memory_bytes))
            if gpu_memory < 0 or cpu_memory < 0:
                raise ValueError("negative resource value")
        except (TypeError, ValueError) as exc:
            return _failed("resource_memory_preflight", f"invalid resource usage: {exc}")
        limits = self.problem.hardware_limits
        reasons = []
        if limits.accelerator_memory_bytes is not None and gpu_memory > limits.accelerator_memory_bytes:
            reasons.append(f"peak GPU memory {gpu_memory} > {limits.accelerator_memory_bytes}")
        if limits.cpu_memory_bytes is not None and cpu_memory > limits.cpu_memory_bytes:
            reasons.append(f"peak CPU memory {cpu_memory} > {limits.cpu_memory_bytes}")
        if reasons:
            return _failed("resource_memory_preflight", "; ".join(reasons))
        return _passed(
            "resource_memory_preflight",
            "measured/estimated resources fit hardware limits",
            details={"peak_gpu_memory_bytes": gpu_memory, "peak_cpu_memory_bytes": cpu_memory},
        )

    def _evaluation_parser_gate(
        self,
        adapter: CommandTrainerAdapter,
        bundle: RecipeBundle,
        config_path: Path,
        smoke_output: Path,
        *, split_name: str | None = None,
    ) -> GateResult:
        result: CommandResult | None = None
        try:
            _verify_compiled_config_snapshot(bundle, self.adapter, config_path)
            _authenticated_compiled_config(bundle, self.adapter)
            # Use the adapter's canonical checkpoint identity for both regular
            # files and sharded/directory checkpoints.  Duplicating a file-only
            # hash here would contradict the generic TrainerAdapter contract.
            artifacts = adapter.discover_checkpoints(smoke_output, hash_files=True)
            selection_role = self.adapter.spec.checkpoint_policy.selection_checkpoint_role
            best_candidates = [
                item for item in artifacts if item.role == selection_role
            ]
            latest_candidates = [
                item for item in artifacts if item.role == "latest_progress"
            ]
            if len(best_candidates) != 1 or len(latest_candidates) != 1:
                return _failed(
                    "evaluation_metric_parsing",
                    "evaluation requires exactly one metric-best and one "
                    "latest-progress checkpoint",
                )
            best = best_candidates[0]
            latest = latest_candidates[0]
            exploration_splits = (
                self.problem.validation_policy.exploration_split_names
            )
            split_name = split_name or exploration_splits[0]
            if split_name not in exploration_splits:
                return _failed("evaluation_metric_parsing", "split is outside exploration contract")
            best_path = Path(best.path)
            checkpoint_sha256 = best.sha256
            if checkpoint_sha256 is None:
                return _failed(
                    "evaluation_metric_parsing",
                    "metric-best checkpoint has no authenticated content hash",
                )
            latest_path = Path(latest.path)
            latest_checkpoint_sha256 = latest.sha256
            if latest_checkpoint_sha256 is None:
                return _failed(
                    "evaluation_metric_parsing",
                    "latest-progress checkpoint has no authenticated content hash",
                )
            _authenticate_output_directory(bundle, smoke_output, create=False)
            eval_output = _authenticate_output_directory(
                bundle,
                _feasibility_output_root(bundle, self.command_executor) / (
                    "evaluation" if split_name == exploration_splits[0] else f"evaluation-{split_name}"
                ),
                create=True,
            )
            invocation = adapter.build_evaluation_command(
                config_path=config_path,
                output_dir=eval_output,
                checkpoint=best_path,
                extra_context={
                    "split_name": split_name,
                    "split_purpose": "exploration_validation",
                },
            )
            environment = self._command_environment(invocation.environment)
            isolated_argv = self._sandbox_command(
                bundle,
                invocation.argv,
                cwd=Path(invocation.cwd),
                environment=environment,
                writable_paths=(eval_output,),
                read_only_paths=(config_path, best_path),
                accessible_splits=(split_name,),
                reference_evaluation_split=split_name,
                authenticate_recipe_environment=True,
                manifest_path=self._sandbox_manifest_path(bundle, (
                    "evaluation-parser" if split_name == exploration_splits[0] else f"evaluation-parser-{split_name}"
                ), namespace=_gate_output_namespace(self.command_executor)),
            )
            result = self.command_executor.run(
                isolated_argv,
                cwd=Path(invocation.cwd),
                environment=environment,
                timeout_seconds=self.policy.command_timeout_seconds,
            )
            _verify_compiled_config_snapshot(bundle, self.adapter, config_path)
            _authenticated_compiled_config(bundle, self.adapter)
            overflow = text_output_overflow(
                result.stdout,
                result.stderr,
                self.policy.max_capture_bytes,
            )
            if overflow is not None:
                stream, size = overflow
                return GateResult(
                    "evaluation_metric_parsing",
                    GateStatus.FAILED,
                    True,
                    "evaluation executor violated the trusted capture ceiling: "
                    f"{stream} returned {size} bytes, limit "
                    f"{self.policy.max_capture_bytes}",
                    command_argv=result.argv,
                    stdout_tail=_tail(
                        result.stdout, self.policy.max_output_chars
                    ),
                    stderr_tail=_tail(
                        result.stderr, self.policy.max_output_chars
                    ),
                    resource_usage=result.resource_usage,
                    resource_provenance=result.resource_provenance,
                    execution_evidence=result.execution_evidence,
                )
            if result.returncode != 0:
                return GateResult(
                    "evaluation_metric_parsing", GateStatus.FAILED, True,
                    f"evaluation command exited with status {result.returncode}",
                    duration_seconds=result.duration_seconds,
                    command_argv=result.argv,
                    stdout_tail=_tail(result.stdout, self.policy.max_output_chars),
                    stderr_tail=_tail(result.stderr, self.policy.max_output_chars),
                    resource_usage=result.resource_usage,
                    resource_provenance=result.resource_provenance,
                    execution_evidence=result.execution_evidence,
                )
            metrics = adapter.parse_metrics(
                stdout=result.stdout,
                stderr=result.stderr,
                output_dir=eval_output,
            )
            artifacts_after = adapter.discover_checkpoints(
                smoke_output, hash_files=True
            )
            best_after = [
                item for item in artifacts_after if item.role == selection_role
            ]
            latest_after = [
                item for item in artifacts_after if item.role == "latest_progress"
            ]
            if len(best_after) != 1 or len(latest_after) != 1:
                return _failed(
                    "evaluation_metric_parsing",
                    "checkpoint roles changed during standalone evaluation",
                    resource_usage=result.resource_usage,
                    resource_provenance=result.resource_provenance,
                    execution_evidence=result.execution_evidence,
                )
            if (
                Path(best_after[0].path).resolve() != best_path.resolve()
                or best_after[0].sha256 != checkpoint_sha256
            ):
                return _failed(
                    "evaluation_metric_parsing",
                    "metric-best checkpoint changed during standalone evaluation",
                    resource_usage=result.resource_usage,
                    resource_provenance=result.resource_provenance,
                    execution_evidence=result.execution_evidence,
                )
            if (
                Path(latest_after[0].path).resolve() != latest_path.resolve()
                or latest_after[0].sha256 != latest_checkpoint_sha256
            ):
                return _failed(
                    "evaluation_metric_parsing",
                    "latest-progress checkpoint changed during standalone evaluation",
                    resource_usage=result.resource_usage,
                    resource_provenance=result.resource_provenance,
                    execution_evidence=result.execution_evidence,
                )
            primary = self.problem.primary_metric
            missing_metrics = [spec.name for spec in (primary, *self.problem.secondary_metrics)
                               if spec is not None and spec.name not in metrics]
            if missing_metrics:
                return _failed("evaluation_metric_parsing", f"split {split_name} omitted required metrics: {missing_metrics}",
                               resource_usage=result.resource_usage,
                               resource_provenance=result.resource_provenance,
                               execution_evidence=result.execution_evidence)
            if primary is None or primary.name not in metrics:
                return _failed(
                    "evaluation_metric_parsing",
                    f"evaluation output is missing primary metric {getattr(primary, 'name', None)!r}",
                )
            value = metrics[primary.name]
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                return _failed("evaluation_metric_parsing", "primary metric is not finite")
            return _passed(
                "evaluation_metric_parsing",
                "standalone evaluation emitted the immutable primary metric",
                details={
                    "metrics": dict(metrics),
                    "checkpoint": best.path,
                    "checkpoint_role": best.role,
                    "checkpoint_sha256": checkpoint_sha256,
                    "split_name": split_name,
                },
                resource_usage=result.resource_usage,
                resource_provenance=result.resource_provenance,
                execution_evidence=result.execution_evidence,
            )
        except SubprocessOutputLimitExceeded as exc:
            return GateResult(
                "evaluation_metric_parsing",
                GateStatus.FAILED,
                True,
                "evaluation command exceeded its bounded "
                f"{exc.stream} capture limit of {exc.limit_bytes} bytes",
                stdout_tail=_tail(exc.stdout, self.policy.max_output_chars),
                stderr_tail=_tail(exc.stderr, self.policy.max_output_chars),
            )
        except (
            AdapterError,
            IsolationError,
            OSError,
            StopIteration,
            ValueError,
            subprocess.SubprocessError,
        ) as exc:
            accounting = (
                {
                    "resource_usage": result.resource_usage,
                    "resource_provenance": result.resource_provenance,
                    "execution_evidence": result.execution_evidence,
                }
                if result is not None
                else {}
            )
            return _failed(
                "evaluation_metric_parsing",
                f"evaluation/parser check failed: {exc}",
                **accounting,
            )

    def _evaluator_parity_gate(
        self,
        training: TrainingMetricObservation | FixedEndpointMetricObservation,
        evaluation: GateResult,
        *,
        adapter: TrainerAdapter,
        smoke_output: Path,
    ) -> GateResult:
        """Compare the declared reference and standalone metrics under exact identity."""
        if evaluation.status != GateStatus.PASSED:
            return _skipped(
                "evaluator_parity",
                "standalone evaluation did not produce a trusted primary metric",
                required=True,
            )
        primary = self.problem.primary_metric
        if primary is None:
            return _failed("evaluator_parity", "primary metric contract is absent")
        endpoint = isinstance(training, FixedEndpointMetricObservation)
        selection_role = self.adapter.spec.checkpoint_policy.selection_checkpoint_role
        expected_role = "fixed_endpoint" if endpoint else "metric_best"
        observation_key = "fixed_endpoint_metric_observation" if endpoint else "training_metric_observation"
        observation_label = "isolated fixed-endpoint reference" if endpoint else "training-time"
        if selection_role != expected_role:
            return _failed("evaluator_parity", "observation does not match the declared checkpoint selection role")
        if endpoint and (self.adapter.spec.training_validation_inputs
                         or self.problem.evaluator is None
                         or training.evaluator_fingerprint != self.problem.evaluator.fingerprint):
            return _failed("evaluator_parity", "fixed endpoint reference requires isolated evaluation under the exact evaluator contract")
        exploration_splits = self.problem.validation_policy.exploration_split_names
        if training.metric_name != primary.name:
            return _failed(
                "evaluator_parity",
                f"{observation_label} observation metric does not match the primary metric "
                f"({training.metric_name!r} != {primary.name!r})",
            )
        split_name = exploration_splits[0]
        if training.split_name != split_name:
            return _failed(
                "evaluator_parity",
                f"{observation_label} observation does not use the exact exploration split "
                f"({training.split_name!r} != {split_name!r})",
            )
        details = evaluation.details
        metrics = details.get("metrics")
        if not isinstance(metrics, Mapping) or primary.name not in metrics:
            return _failed(
                "evaluator_parity",
                "standalone evaluation details lack the primary metric",
            )
        if (
            details.get("checkpoint_role") != selection_role
            or details.get("split_name") != split_name
        ):
            return _failed(
                "evaluator_parity",
                f"standalone metric is not bound to {selection_role} on the exploration split",
            )
        try:
            training_checkpoint = (
                smoke_output / training.checkpoint_relative_path
            ).resolve(strict=True)
            standalone_checkpoint = Path(str(details["checkpoint"])).resolve(
                strict=True
            )
        except (KeyError, OSError, RuntimeError) as exc:
            return _failed(
                "evaluator_parity", f"parity checkpoint identity is unavailable: {exc}"
            )
        if training_checkpoint != standalone_checkpoint:
            return _failed(
                "evaluator_parity",
                "training and standalone metrics reference different checkpoints",
            )
        try:
            current_best = tuple(
                artifact
                for artifact in adapter.discover_checkpoints(
                    smoke_output, hash_files=True
                )
                if artifact.role == selection_role
            )
        except (AdapterError, OSError, RuntimeError, ValueError) as exc:
            return _failed(
                "evaluator_parity", f"parity checkpoint cannot be hashed: {exc}"
            )
        if len(current_best) != 1:
            return _failed(
                "evaluator_parity",
                f"parity requires exactly one current {selection_role.replace('_', '-')} checkpoint",
            )
        current_best_path = Path(current_best[0].path).resolve()
        standalone_sha256 = details.get("checkpoint_sha256")
        if (
            current_best_path != training_checkpoint
            or current_best[0].sha256 is None
            or training.checkpoint_sha256 != standalone_sha256
            or current_best[0].sha256 != training.checkpoint_sha256
        ):
            return _failed(
                "evaluator_parity",
                "training and standalone metrics reference different checkpoint content",
            )
        standalone_value = metrics[primary.name]
        if (
            isinstance(standalone_value, bool)
            or not isinstance(standalone_value, (int, float))
            or not math.isfinite(float(standalone_value))
        ):
            return _failed(
                "evaluator_parity", "standalone primary metric is not finite"
            )
        standalone_value = float(standalone_value)
        tolerance = max(
            self.policy.evaluator_parity_absolute_tolerance,
            self.policy.evaluator_parity_relative_tolerance
            * max(abs(training.value), abs(standalone_value)),
        )
        delta = abs(training.value - standalone_value)
        if delta > tolerance:
            return _failed(
                "evaluator_parity",
                f"{observation_label} and standalone primary metrics differ "
                f"({training.value} != {standalone_value}; delta={delta})",
                details={
                    observation_key: training.to_dict(),
                    "standalone_value": standalone_value,
                    "absolute_delta": delta,
                    "tolerance": tolerance,
                    "absolute_tolerance": self.policy.evaluator_parity_absolute_tolerance,
                    "relative_tolerance": self.policy.evaluator_parity_relative_tolerance,
                },
            )
        return _passed(
            "evaluator_parity",
            f"{observation_label} and standalone primary metrics agree for the exact "
            f"{selection_role.replace('_', '-')} checkpoint and exploration split",
            details={
                observation_key: training.to_dict(),
                "standalone_value": standalone_value,
                "absolute_delta": delta,
                "tolerance": tolerance,
                "absolute_tolerance": self.policy.evaluator_parity_absolute_tolerance,
                "relative_tolerance": self.policy.evaluator_parity_relative_tolerance,
            },
        )

    def _base_environment(self) -> dict[str, str]:
        return {
            name: os.environ[name]
            for name in self.policy.allowed_inherited_environment
            if name in os.environ
        }

    def _command_environment(self, declared: Mapping[str, str]) -> dict[str, str]:
        environment = self._base_environment()
        environment.update({str(key): str(value) for key, value in declared.items()})
        return environment


# Concise public aliases.
GateRunner = FeasibilityGateRunner
GateReport = FeasibilityReport


__all__ = [
    "CommandExecutor",
    "CommandResult",
    "ConfiguredDependencyChecker",
    "DependencyCheckCommand",
    "FeasibilityGateRunner",
    "FeasibilityGateConfig",
    "FeasibilityReport",
    "GatePolicy",
    "GateReport",
    "GateResult",
    "GateRunner",
    "GateStatus",
    "SubprocessCommandExecutor",
    "TrainingMetricObservation",
    "FixedEndpointMetricObservation",
]
