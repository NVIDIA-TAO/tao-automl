# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Handoff from immutable Discovery recipes to existing TAO AutoML engines."""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import shutil
import stat
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from tao_automl.brain.llm_client import (
    LLMAttemptContext,
    LLMAttemptLifecycleError,
    LLMAttemptOutcome,
    LLMAttemptReplay,
)
from tao_automl.discovery.adapter import TrainerAdapter
from tao_automl.discovery.bounded_subprocess import (
    ABSOLUTE_MAX_CAPTURE_BYTES,
    DEFAULT_MAX_CAPTURE_BYTES,
    SubprocessOutputLimitExceeded,
    run_bounded_subprocess,
    text_output_overflow,
    validate_capture_limit,
)
from tao_automl.discovery.compiler import compiled_source_identity
from tao_automl.discovery.analysis import aggregate_exploration_metrics
from tao_automl.discovery.dependency import (
    DependencyResolutionError,
    authenticate_dependency_environment,
    prepare_dependency_runtime_command,
)
from tao_automl.discovery.isolation import (
    HoldoutBoundary,
    IsolationError,
    build_empty_root_sandbox,
    write_sandbox_manifest,
)
from tao_automl.discovery.schema import (
    CheckpointShapeEffect,
    ExperimentPlan,
    LearningCurvePoint,
    MetricDirection,
    ParameterKind,
    ProblemSpec,
    RecipeBundle,
    ResourceProfile,
    SearchParameter,
    SplitPurpose,
    canonical_hash,
    canonical_json,
)
from tao_automl.discovery.secure_io import (
    atomic_write_text,
    ensure_directory_nofollow,
    open_directory_nofollow,
)
from tao_automl.discovery.store import (
    contains_high_confidence_credential,
    contains_pre_final_test_measurement,
    sanitize_persisted_diagnostic,
    sanitize_persisted_diagnostic_payload,
)
from tao_automl.discovery.training_context import (
    SelectedTrainingContext,
    validate_selected_training_context,
)


class HPOBridgeError(RuntimeError):
    """A recipe could not be safely handed to an existing inner optimizer."""


class NoEligibleHPOTrialError(HPOBridgeError):
    """A trusted selection policy found no eligible winner among measured trials.

    This is a terminal scientific outcome, not permission to select an invalid
    trial. Preserve the authenticated observations with an empty best summary.
    Other selector exceptions still fail closed as execution/policy failures.
    """


_OPTIMIZER_SESSION_DERIVATION = "discovery-scientific-v3"
_HPO_RUN_IDENTITY_VERSION = 2


class ExecutionControlPlaneError(HPOBridgeError):
    """An execution backend failed outside the scientific trial contract."""


class RetryableTrialError(HPOBridgeError):
    """A trial stopped without terminal evidence and must remain resumable."""


class RetryableLLMControlPlaneError(RetryableTrialError):
    """Durable LLM accounting failed without terminal optimizer evidence."""


class _TrustedFoldPartitioningError(HPOBridgeError):
    """A charged trusted partition command completed unsuccessfully."""

    def __init__(self, message: str, result: "CommandRunResult"):
        super().__init__(message)
        self.result = result


@dataclass(frozen=True, slots=True)
class TrainerExecutionEnvelope:
    """Trusted hard bound for one logical trainer/evaluator attempt.

    The timeout covers the complete command sequence for an attempt.  A
    command adapter therefore gives training the current remainder and gives
    evaluation only what remains after training.  Retrying an interrupted
    logical attempt requires a new controller reservation; it is never hidden
    inside this envelope.
    """

    total_wall_time_seconds: float
    operator_authored: bool

    def __post_init__(self) -> None:
        """Reject absent, ambiguous, or unbounded execution limits."""
        if (
            isinstance(self.total_wall_time_seconds, bool)
            or not isinstance(self.total_wall_time_seconds, (int, float))
            or not math.isfinite(float(self.total_wall_time_seconds))
            or self.total_wall_time_seconds <= 0
        ):
            raise HPOBridgeError(
                "trainer execution envelope must have a finite positive wall-time bound"
            )
        if type(self.operator_authored) is not bool:
            raise HPOBridgeError(
                "trainer execution envelope operator_authored must be boolean"
            )
        object.__setattr__(
            self, "total_wall_time_seconds", float(self.total_wall_time_seconds)
        )


@dataclass(frozen=True, slots=True)
class LogicalAttemptDeadline:
    """Authenticated stable identity plus process-local monotonic deadline."""

    attempt_id: str
    deadline_epoch_seconds: float
    monotonic_deadline: float

    def __post_init__(self) -> None:
        """Validate the durable attempt identity and both deadline clocks."""
        if not self.attempt_id or any(
            character
            not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
            for character in self.attempt_id
        ):
            raise HPOBridgeError("logical attempt ID must be a portable path component")
        for name in ("deadline_epoch_seconds", "monotonic_deadline"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or value <= 0
            ):
                raise HPOBridgeError(f"{name} must be finite and positive")
            object.__setattr__(self, name, float(value))


@dataclass(frozen=True, slots=True)
class CommandRunRequest:
    """Exact shell-free sandbox invocation supplied to a trusted runner."""

    argv: tuple[str, ...]
    cwd: Path
    environment: Mapping[str, str]
    timeout_seconds: float
    max_output_bytes: int = DEFAULT_MAX_CAPTURE_BYTES
    logical_attempt_id: str | None = None
    logical_deadline_epoch_seconds: float | None = None
    logical_time_limit_seconds: float | None = None
    logical_execution_budget_seconds: float | None = None

    def __post_init__(self) -> None:
        """Validate and freeze the evaluator-owned execution request."""
        if (
            not self.argv or not self.argv[0]
            or any(not isinstance(item, str) or "\x00" in item for item in self.argv)
        ):
            raise HPOBridgeError(
                "trusted command runner requires a non-empty executable and NUL-free string arguments"
            )
        if not isinstance(self.cwd, Path) or not self.cwd.is_absolute():
            raise HPOBridgeError("trusted command runner cwd must be an absolute Path")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(float(self.timeout_seconds))
            or self.timeout_seconds <= 0
        ):
            raise HPOBridgeError("trusted command runner timeout must be finite and positive")
        try:
            validate_capture_limit(self.max_output_bytes)
        except ValueError as exc:
            raise HPOBridgeError(
                "trusted command runner output limit is invalid"
            ) from exc
        logical_fields = (
            self.logical_attempt_id,
            self.logical_deadline_epoch_seconds,
            self.logical_time_limit_seconds,
        )
        if any(value is None for value in logical_fields) and any(
            value is not None for value in logical_fields
        ):
            raise HPOBridgeError(
                "logical attempt ID, absolute deadline, and stable time limit "
                "must be supplied together"
            )
        if self.logical_attempt_id is not None:
            if not self.logical_attempt_id or any(
                character
                not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
                for character in self.logical_attempt_id
            ):
                raise HPOBridgeError(
                    "trusted command runner logical attempt ID must be portable"
                )
            deadline = self.logical_deadline_epoch_seconds
            if (
                isinstance(deadline, bool)
                or not isinstance(deadline, (int, float))
                or not math.isfinite(float(deadline))
                or deadline <= 0
            ):
                raise HPOBridgeError(
                    "trusted command runner absolute deadline must be finite and positive"
                )
            object.__setattr__(
                self, "logical_deadline_epoch_seconds", float(deadline)
            )
            logical_time_limit = self.logical_time_limit_seconds
            if (
                isinstance(logical_time_limit, bool)
                or not isinstance(logical_time_limit, (int, float))
                or not math.isfinite(float(logical_time_limit))
                or logical_time_limit <= 0
            ):
                raise HPOBridgeError(
                    "trusted command runner stable time limit must be finite and positive"
                )
            object.__setattr__(
                self, "logical_time_limit_seconds", float(logical_time_limit)
            )
        budget = self.logical_execution_budget_seconds
        if budget is not None:
            if (self.logical_attempt_id is None or isinstance(budget, bool)
                    or not isinstance(budget, (int, float)) or not math.isfinite(budget) or budget <= 0):
                raise HPOBridgeError("shared execution budget requires a finite positive logical attempt")
            object.__setattr__(self, "logical_execution_budget_seconds", float(budget))
        environment = dict(self.environment)
        if any(
            not isinstance(name, str)
            or not isinstance(value, str)
            or not name
            for name, value in environment.items()
        ):
            raise HPOBridgeError("trusted command runner environment must contain strings")
        object.__setattr__(self, "cwd", self.cwd.resolve())
        object.__setattr__(self, "environment", MappingProxyType(environment))
        object.__setattr__(self, "timeout_seconds", float(self.timeout_seconds))


@dataclass(frozen=True, slots=True)
class CommandRunResult:
    """Bounded command completion data returned by a trusted runner."""

    returncode: int
    stdout: str = ""
    stderr: str = ""
    resource_usage: ResourceProfile = ResourceProfile()
    resource_provenance: Mapping[str, str] = field(default_factory=dict)
    execution_evidence: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Reject malformed provider output before it reaches result parsing."""
        if isinstance(self.returncode, bool) or not isinstance(self.returncode, int):
            raise HPOBridgeError("trusted command runner returncode must be an integer")
        if not isinstance(self.stdout, str) or not isinstance(self.stderr, str):
            raise HPOBridgeError("trusted command runner stdout/stderr must be strings")
        overflow = text_output_overflow(
            self.stdout,
            self.stderr,
            ABSOLUTE_MAX_CAPTURE_BYTES,
        )
        if overflow is not None:
            stream, size = overflow
            raise HPOBridgeError(
                "trusted command runner returned an unbounded "
                f"{stream} value ({size} bytes)"
            )
        if not isinstance(self.resource_usage, ResourceProfile):
            raise HPOBridgeError(
                "trusted command runner resource_usage must be a ResourceProfile"
            )
        if not isinstance(self.resource_provenance, Mapping):
            raise HPOBridgeError(
                "trusted command runner resource provenance must be a mapping"
            )
        known_resource_fields = frozenset(self.resource_usage.to_dict())
        resource_provenance = {
            name: sanitize_persisted_diagnostic(value)
            for name, value in self.resource_provenance.items()
        }
        if any(
            not isinstance(name, str)
            or name not in known_resource_fields
            or self.resource_usage.to_dict().get(name) is None
            or not isinstance(value, str)
            or not value.strip()
            for name, value in resource_provenance.items()
        ):
            raise HPOBridgeError(
                "trusted command runner resource provenance must map known resource "
                "fields to non-empty strings"
            )
        defaults = ResourceProfile().to_dict()
        missing_provenance = sorted(
            name
            for name, value in self.resource_usage.to_dict().items()
            if value != defaults[name] and name not in resource_provenance
        )
        if missing_provenance:
            raise HPOBridgeError(
                "trusted command runner omitted provenance for measured resource "
                "fields: " + ", ".join(missing_provenance)
            )
        if not isinstance(self.execution_evidence, Mapping):
            raise HPOBridgeError(
                "trusted command runner execution evidence must be a mapping"
            )
        execution_evidence = sanitize_persisted_diagnostic_payload(
            self.execution_evidence
        )
        if any(
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(value, str)
            or not value.strip()
            for name, value in execution_evidence.items()
        ):
            raise HPOBridgeError(
                "trusted command runner execution evidence must contain non-empty strings"
            )
        object.__setattr__(
            self, "resource_provenance", MappingProxyType(resource_provenance)
        )
        object.__setattr__(
            self, "execution_evidence", MappingProxyType(execution_evidence)
        )


def command_phase_resource_evidence(execution_evidence: Mapping[str, str]) -> tuple[dict[str, Any], ...]:
    """Verify retained command receipts and project only observed resource fields.

    Legacy digest-only outcomes intentionally yield no fabricated phase values.
    Authenticity of the enclosing outcome is supplied by the controller/store;
    these checks additionally bind each projection to its original runner digest.
    """
    phases = []
    for key, encoded in sorted(execution_evidence.items()):
        if not key.startswith("trusted_runner.") or not key.endswith(".accounting_json"):
            continue
        prefix = key.removesuffix("accounting_json")
        payload = json.loads(encoded)
        if (not isinstance(payload, dict) or set(payload) != {
                "resource_usage", "resource_provenance", "execution_evidence"}
                or canonical_json(payload) != encoded
                or canonical_hash(payload) != execution_evidence.get(prefix + "accounting_sha256")):
            raise HPOBridgeError("command phase resources differ from their retained receipt")
        checked = CommandRunResult(
            returncode=0,
            resource_usage=ResourceProfile.from_dict(payload["resource_usage"]),
            resource_provenance=payload["resource_provenance"],
            execution_evidence=payload["execution_evidence"],
        )
        if any(execution_evidence.get(prefix + name) != value
               for name, value in checked.execution_evidence.items()):
            raise HPOBridgeError("command phase identity differs from its retained receipt")
        if any(name.startswith("trusted_runner.") and name.endswith(".accounting_json")
               for name in checked.execution_evidence):
            # A retried command retains its aggregate AND the original attempt
            # receipts. Validate the aggregate, but bill only physical leaves;
            # otherwise interrupted attempts are counted again through it.
            continue
        profile = checked.resource_usage.to_dict()
        phases.append({
            "command_label": prefix.removeprefix("trusted_runner.").removesuffix("."),
            "accounting_sha256": execution_evidence[prefix + "accounting_sha256"],
            "resource_usage": {name: profile[name] for name in checked.resource_provenance},
            "resource_provenance": dict(checked.resource_provenance),
            "scope": "this_command_only_not_prior_attempts_or_deployment_latency",
        })
    return tuple(phases)


@runtime_checkable
class TrustedCommandRunner(Protocol):
    """Execute an evaluator-compiled request without changing its argv boundary."""

    def run(self, request: CommandRunRequest) -> CommandRunResult:
        """Return terminal output for the exact supplied invocation."""
        raise NotImplementedError


class LocalCommandRunner:
    """Default local subprocess implementation of the trusted runner boundary."""

    DEFAULT_MAX_OUTPUT_BYTES = DEFAULT_MAX_CAPTURE_BYTES

    def __init__(self, *, max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES) -> None:
        """Set the hard, per-stream capture limit for local commands."""
        self.max_output_bytes = validate_capture_limit(max_output_bytes)

    def run(self, request: CommandRunRequest) -> CommandRunResult:
        """Execute exactly one argv vector with no shell interpretation."""
        started = time.monotonic()
        completed = run_bounded_subprocess(
            request.argv,
            cwd=request.cwd,
            environment=request.environment,
            timeout_seconds=request.timeout_seconds,
            max_output_bytes=min(
                self.max_output_bytes,
                request.max_output_bytes,
            ),
        )
        return CommandRunResult(
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            resource_usage=ResourceProfile(wall_time_seconds=time.monotonic() - started),
            resource_provenance={"wall_time_seconds": "trusted_local_runner:monotonic_elapsed"},
        )


@dataclass(frozen=True, slots=True)
class FinalEvaluationAuthorization:
    """Opaque, process-local capability minted only after the durable seal."""

    problem_fingerprint: str
    selection_manifest_hash: str
    recipe_id: str
    recipe_content_hash: str
    checkpoint_sha256: str
    stage_claim_token: str
    nonce: str
    authenticator: str


_FINAL_AUTHORIZATION_SECRET = secrets.token_bytes(32)


def _authorization_message(fields: Mapping[str, str]) -> bytes:
    return canonical_json(dict(fields)).encode("utf-8")


def _mint_final_evaluation_authorization(
    *,
    problem_fingerprint: str,
    selection_manifest_hash: str,
    recipe_id: str,
    recipe_content_hash: str,
    checkpoint_sha256: str,
    stage_claim_token: str,
) -> FinalEvaluationAuthorization:
    """Mint a non-serializable workflow capability after controller DB checks.

    The controller is the durable authority and calls this private function
    only after it has revalidated the selection seal, manifest, selected
    recipe/checkpoint, and live final-evaluation stage claim.
    """
    values = {
        "problem_fingerprint": problem_fingerprint,
        "selection_manifest_hash": selection_manifest_hash,
        "recipe_id": recipe_id,
        "recipe_content_hash": recipe_content_hash,
        "checkpoint_sha256": checkpoint_sha256,
        "stage_claim_token": stage_claim_token,
        "nonce": secrets.token_hex(32),
    }
    if any(not isinstance(value, str) or not value for value in values.values()):
        raise HPOBridgeError("final-evaluation authorization fields must be nonempty")
    authenticator = hmac.new(
        _FINAL_AUTHORIZATION_SECRET,
        _authorization_message(values),
        hashlib.sha256,
    ).hexdigest()
    return FinalEvaluationAuthorization(**values, authenticator=authenticator)


def _validate_final_evaluation_authorization(
    authorization: FinalEvaluationAuthorization | None,
    *,
    problem_fingerprint: str,
    bundle: RecipeBundle,
    checkpoint_sha256: str,
) -> None:
    if not isinstance(authorization, FinalEvaluationAuthorization):
        raise HPOBridgeError(
            "final evaluation requires a post-seal controller authorization"
        )
    values = {
        "problem_fingerprint": authorization.problem_fingerprint,
        "selection_manifest_hash": authorization.selection_manifest_hash,
        "recipe_id": authorization.recipe_id,
        "recipe_content_hash": authorization.recipe_content_hash,
        "checkpoint_sha256": authorization.checkpoint_sha256,
        "stage_claim_token": authorization.stage_claim_token,
        "nonce": authorization.nonce,
    }
    expected_mac = hmac.new(
        _FINAL_AUTHORIZATION_SECRET,
        _authorization_message(values),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(expected_mac, authorization.authenticator):
        raise HPOBridgeError("final-evaluation authorization is invalid")
    expected = (
        authorization.problem_fingerprint == problem_fingerprint
        and authorization.recipe_id == bundle.recipe_id
        and authorization.recipe_content_hash == bundle.content_hash
        and authorization.checkpoint_sha256 == checkpoint_sha256
    )
    if not expected:
        raise HPOBridgeError(
            "final-evaluation authorization does not match recipe/checkpoint identity"
        )


CHECKPOINT_CONTENT_IDENTITY_SCHEME = (
    "tao-relative-path-nul-content-nul-sha256-v1"
)


def _checkpoint_path_identity(checkpoint: Path) -> Mapping[str, Any]:
    """Hash a checkpoint's relative paths and bytes using the TAO v1 framing."""
    declared = checkpoint.expanduser()
    if declared.is_symlink():
        raise HPOBridgeError("frozen checkpoint cannot be a symlink")
    try:
        resolved = declared.resolve(strict=True)
    except OSError as exc:
        raise HPOBridgeError(f"checkpoint does not exist: {declared}") from exc
    if not (resolved.is_file() or resolved.is_dir()):
        raise HPOBridgeError(f"checkpoint is not a file or directory: {resolved}")
    candidates = (resolved,) if resolved.is_file() else tuple(sorted(resolved.rglob("*")))
    digest = hashlib.sha256()
    size = 0
    for item in candidates:
        if item.is_symlink():
            raise HPOBridgeError(f"checkpoint contains a symlink: {item}")
        if not item.is_file():
            continue
        relative = item.name if resolved.is_file() else item.relative_to(resolved).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with item.open("rb") as stream:
            while data := stream.read(1024 * 1024):
                digest.update(data)
                size += len(data)
        digest.update(b"\0")
    return {
        "path": str(resolved),
        "sha256": digest.hexdigest(),
        "size_bytes": size,
    }


def _normalize_checkpoint_content_identity(
    value: Mapping[str, Any], *, label: str,
) -> Mapping[str, Any]:
    """Validate the immutable path/content tuple persisted for a checkpoint."""
    if not isinstance(value, Mapping) or set(value) != {
        "path", "sha256", "size_bytes",
    }:
        raise HPOBridgeError(f"{label} checkpoint identity has an invalid schema")
    path = value.get("path")
    digest = value.get("sha256")
    size = value.get("size_bytes")
    if not isinstance(path, str) or not path or not Path(path).is_absolute():
        raise HPOBridgeError(f"{label} checkpoint identity path is invalid")
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise HPOBridgeError(f"{label} checkpoint identity digest is invalid")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise HPOBridgeError(f"{label} checkpoint identity size is invalid")
    return MappingProxyType({
        "path": path,
        "sha256": digest,
        "size_bytes": size,
    })


def authenticate_checkpoint_content(
    checkpoint: str | Path,
    expected_identity: Mapping[str, Any],
    *,
    label: str = "selected",
) -> Mapping[str, Any]:
    """Re-hash one checkpoint and compare it to its persisted attestation."""
    expected = _normalize_checkpoint_content_identity(
        expected_identity, label=label,
    )
    try:
        observed = _checkpoint_path_identity(Path(checkpoint))
    except (OSError, HPOBridgeError) as exc:
        raise HPOBridgeError(
            f"{label} checkpoint content cannot be authenticated: {exc}"
        ) from exc
    if dict(observed) != dict(expected):
        raise HPOBridgeError(
            f"{label} checkpoint content changed after its training-completion "
            "attestation"
        )
    return expected


@dataclass(frozen=True)
class InnerOptimizerContext:
    """Measured facts used by deterministic automatic optimizer selection."""

    meaningful_fidelity: bool = False
    checkpoint_shape_compatible: bool = False
    metric_noise: float = 0.0
    available_parallelism: int = 1
    maximum_trials: int = 20

    def __post_init__(self) -> None:
        """Validate non-negative noise and positive execution capacity."""
        if self.metric_noise < 0 or not math.isfinite(self.metric_noise):
            raise ValueError("metric_noise must be finite and non-negative")
        if self.available_parallelism <= 0 or self.maximum_trials <= 0:
            raise ValueError("parallelism and maximum_trials must be positive")


class InnerOptimizerSelector:
    """Domain-neutral, stable policy over recipe search-space structure."""

    SUPPORTED = frozenset({
        "bayesian", "bfbo", "hyperband", "bohb", "asha", "pbt", "dehb",
        "hyperband_es", "llm", "hybrid", "autoresearch",
    })
    PROMOTION_ALGORITHMS = frozenset({
        "hyperband", "bohb", "asha", "pbt", "dehb", "hyperband_es",
    })

    @classmethod
    def select(
        cls,
        parameters: Sequence[SearchParameter],
        context: InnerOptimizerContext,
    ) -> str:
        """Choose an existing optimizer from typed search and runtime facts."""
        if not parameters:
            raise HPOBridgeError("recipe has no search parameters")
        conditional = any(parameter.condition for parameter in parameters)
        categorical = sum(
            parameter.kind in {ParameterKind.CATEGORICAL, ParameterKind.BOOLEAN}
            for parameter in parameters
        )
        numeric = len(parameters) - categorical
        shape_safe_parameters = all(
            parameter.checkpoint_shape_effect == CheckpointShapeEffect.PRESERVES
            for parameter in parameters
        )
        if (
            context.meaningful_fidelity
            and context.checkpoint_shape_compatible
            and shape_safe_parameters
            and context.maximum_trials >= 9
        ):
            if conditional or (categorical and numeric):
                return "dehb"
            if context.available_parallelism > 1:
                return "asha"
            return "bohb"
        if context.metric_noise >= 0.05 or categorical > numeric:
            return "bfbo"
        return "bayesian"

    @classmethod
    def validate_explicit(cls, algorithm: str) -> str:
        """Normalize and validate a user-selected existing optimizer."""
        normalized = str(algorithm).strip().lower()
        if normalized not in cls.SUPPORTED:
            raise HPOBridgeError(f"unsupported existing inner optimizer: {algorithm!r}")
        return normalized


@dataclass(frozen=True)
class TrialOutcome:
    """Result returned by a recipe trial evaluator."""

    metrics: Mapping[str, float]
    status: str = "success"
    failure_reason: str | None = None
    resource_usage: ResourceProfile = ResourceProfile()
    checkpoint_best: str | None = None
    checkpoint_latest: str | None = None
    slice_metrics: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    learning_curve: tuple[Mapping[str, Any], ...] = ()
    resource_provenance: Mapping[str, str] = field(default_factory=dict)
    execution_evidence: Mapping[str, str] = field(default_factory=dict)
    checkpoint_best_identity: Mapping[str, Any] | None = None
    checkpoint_latest_identity: Mapping[str, Any] | None = None
    split_metrics: Mapping[str, Mapping[str, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate and freeze all evidence carried through durable HPO state."""
        if self.status not in {"success", "failure"}:
            raise ValueError("trial status must be success or failure")
        if (self.status == "failure") != bool(self.failure_reason):
            raise ValueError("failed trials require a reason and successes cannot have one")
        if self.failure_reason is not None:
            object.__setattr__(
                self,
                "failure_reason",
                sanitize_persisted_diagnostic(self.failure_reason),
            )
        for name, value in self.metrics.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"trial metric {name!r} must be finite")
        normalized_slices: dict[str, Mapping[str, float]] = {}
        normalized_split_metrics = {}
        for split, values in self.split_metrics.items():
            if not isinstance(split, str) or not split or any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) for value in values.values()
            ):
                raise ValueError("split metrics must contain finite measured values")
            normalized_split_metrics[split] = MappingProxyType(dict(values))
        object.__setattr__(self, "split_metrics", MappingProxyType(normalized_split_metrics))
        for slice_name, values in self.slice_metrics.items():
            if not isinstance(slice_name, str) or not slice_name:
                raise ValueError("trial slice names must be non-empty strings")
            normalized: dict[str, float] = {}
            for metric_name, value in values.items():
                if (
                    not isinstance(metric_name, str)
                    or not metric_name
                    or isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                ):
                    raise ValueError(
                        f"trial slice metric {slice_name!r}/{metric_name!r} must be finite"
                    )
                normalized[metric_name] = float(value)
            normalized_slices[slice_name] = MappingProxyType(normalized)
        normalized_curve: list[Mapping[str, Any]] = []
        for index, point in enumerate(self.learning_curve):
            try:
                typed = (
                    point
                    if isinstance(point, LearningCurvePoint)
                    else LearningCurvePoint.from_dict(point)
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"trial learning curve record {index} is invalid: {exc}") from exc
            normalized_curve.append(MappingProxyType(typed.to_dict()))
        # ExperimentResult performs the same strict ordering check at the next
        # persistence boundary. Validate it here as well so authenticated
        # evaluator receipts can never bless duplicate or unordered steps.
        previous_step: int | None = None
        previous_wall: float | None = None
        for index, point in enumerate(normalized_curve):
            step = int(point["step"])
            wall = float(point["wall_time_seconds"])
            if previous_step is not None and step <= previous_step:
                raise ValueError(
                    f"trial learning curve record {index} has duplicate or unordered step"
                )
            if previous_wall is not None and wall < previous_wall:
                raise ValueError(
                    f"trial learning curve record {index} has decreasing wall time"
                )
            previous_step, previous_wall = step, wall
        provenance = {
            name: sanitize_persisted_diagnostic(value)
            for name, value in self.resource_provenance.items()
        }
        unknown = sorted(set(provenance) - set(ResourceProfile.__dataclass_fields__))
        if unknown:
            raise ValueError(f"trial resource provenance has unknown fields: {unknown}")
        if any(
            not isinstance(value, str) or not value.strip()
            for value in provenance.values()
        ):
            raise ValueError("trial resource provenance values must be non-empty strings")
        execution_evidence = sanitize_persisted_diagnostic_payload(
            self.execution_evidence
        )
        if any(
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(value, str)
            or not value.strip()
            for name, value in execution_evidence.items()
        ):
            raise ValueError(
                "trial execution evidence must contain non-empty string keys and values"
            )
        checkpoint_identities = {}
        for role in ("best", "latest"):
            checkpoint = getattr(self, f"checkpoint_{role}")
            identity = getattr(self, f"checkpoint_{role}_identity")
            if checkpoint is None:
                if identity is not None:
                    raise ValueError(
                        f"checkpoint_{role}_identity requires checkpoint_{role}"
                    )
                checkpoint_identities[role] = None
                continue
            if not isinstance(checkpoint, str) or not checkpoint:
                raise ValueError(f"checkpoint_{role} must be a non-empty path")
            if identity is None:
                checkpoint_identities[role] = None
                continue
            try:
                normalized_identity = _normalize_checkpoint_content_identity(
                    identity, label=role,
                )
            except HPOBridgeError as exc:
                raise ValueError(str(exc)) from exc
            if str(Path(checkpoint).expanduser().resolve()) != normalized_identity["path"]:
                raise ValueError(
                    f"checkpoint_{role} path disagrees with its content identity"
                )
            checkpoint_identities[role] = normalized_identity
        object.__setattr__(
            self,
            "metrics",
            MappingProxyType({name: float(value) for name, value in self.metrics.items()}),
        )
        object.__setattr__(self, "slice_metrics", MappingProxyType(normalized_slices))
        object.__setattr__(self, "learning_curve", tuple(normalized_curve))
        object.__setattr__(self, "resource_provenance", MappingProxyType(provenance))
        object.__setattr__(
            self, "execution_evidence", MappingProxyType(execution_evidence)
        )
        object.__setattr__(
            self, "checkpoint_best_identity", checkpoint_identities["best"]
        )
        object.__setattr__(
            self, "checkpoint_latest_identity", checkpoint_identities["latest"]
        )


def attest_trial_outcome_checkpoints(outcome: TrialOutcome) -> TrialOutcome:
    """Attach missing identities and reject changed checkpoint bytes."""
    identities: dict[str, Mapping[str, Any] | None] = {}
    for role in ("best", "latest"):
        checkpoint = getattr(outcome, f"checkpoint_{role}")
        expected = getattr(outcome, f"checkpoint_{role}_identity")
        if checkpoint is None:
            identities[role] = None
            continue
        if expected is None:
            try:
                identities[role] = _checkpoint_path_identity(Path(checkpoint))
            except (OSError, HPOBridgeError) as exc:
                raise HPOBridgeError(
                    f"{role} checkpoint could not be attested after evaluation: {exc}"
                ) from exc
        else:
            identities[role] = authenticate_checkpoint_content(
                checkpoint, expected, label=role,
            )
    return replace(
        outcome,
        checkpoint_best_identity=identities["best"],
        checkpoint_latest_identity=identities["latest"],
    )


def authenticate_hpo_trial_checkpoints(
    trial: Mapping[str, Any],
) -> Mapping[str, Mapping[str, Any] | None]:
    """Authenticate checkpoint bytes carried by one persisted HPO trial."""
    result: dict[str, Mapping[str, Any] | None] = {}
    for role in ("best", "latest"):
        checkpoint = trial.get(f"checkpoint_{role}")
        expected = trial.get(f"checkpoint_{role}_identity")
        if checkpoint is None:
            if expected is not None:
                raise HPOBridgeError(
                    f"persisted checkpoint_{role} identity has no checkpoint path"
                )
            result[role] = None
            continue
        if not isinstance(checkpoint, str) or not checkpoint:
            raise HPOBridgeError(
                f"persisted checkpoint_{role} path is invalid"
            )
        if not isinstance(expected, Mapping):
            raise HPOBridgeError(
                f"persisted checkpoint_{role} lacks a training-completion "
                "content attestation"
            )
        result[role] = authenticate_checkpoint_content(
            checkpoint, expected, label=f"persisted {role}",
        )
    return MappingProxyType(result)


TrialEvaluator = Callable[[RecipeBundle, Mapping[str, Any], int, bool], TrialOutcome]


@dataclass(frozen=True)
class TrialExecutionContext:
    """Durable identity and promotion lineage for one physical trainer run."""

    rec_id: int
    execution_id: str
    phase: str
    faithful: bool
    checkpoint_window: int
    logical_attempt_id: str | None = None
    resume_from_job_id: str | None = None
    resume_from_epoch: int | None = None
    resume_from_step: int | None = None
    early_stop_epoch: int | None = None
    fidelity: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate portable execution identity and resume offsets."""
        if self.rec_id < 0 or self.checkpoint_window < 0:
            raise ValueError("trial identifiers must be non-negative")
        if not self.execution_id or any(
            character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
            for character in self.execution_id
        ):
            raise ValueError("execution_id must be a portable path component")
        if self.logical_attempt_id is not None and (
            not self.logical_attempt_id
            or any(
                character
                not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
                for character in self.logical_attempt_id
            )
        ):
            raise ValueError("logical_attempt_id must be a portable path component")
        for name in ("resume_from_epoch", "resume_from_step", "early_stop_epoch"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer when supplied")
        canonical_json(self.fidelity)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe durable execution context."""
        return {
            "rec_id": self.rec_id,
            "execution_id": self.execution_id,
            "phase": self.phase,
            "faithful": self.faithful,
            "checkpoint_window": self.checkpoint_window,
            "logical_attempt_id": self.logical_attempt_id,
            "resume_from_job_id": self.resume_from_job_id,
            "resume_from_epoch": self.resume_from_epoch,
            "resume_from_step": self.resume_from_step,
            "early_stop_epoch": self.early_stop_epoch,
            "fidelity": dict(self.fidelity),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TrialExecutionContext":
        """Restore a durable execution context from validated primitive data."""
        return cls(**dict(value))


class TrialLifecycle(Protocol):
    """Optional scheduler/accounting hooks around each actual trial launch."""

    def before_trial(
        self, bundle: RecipeBundle, rec_id: int, faithful: bool,
    ) -> str | None:
        """Reserve work and optionally return its stable logical-attempt ID."""
        raise NotImplementedError

    def after_trial(
        self, bundle: RecipeBundle, rec_id: int, faithful: bool, outcome: TrialOutcome
    ) -> None:
        """Reconcile measured resources after one physical launch."""
        raise NotImplementedError

    def after_run(self, bundle: RecipeBundle, result: "HPORunResult") -> None:
        """Durably account a completed engine result before its file is published."""
        raise NotImplementedError

    def before_llm_attempt(self, context: LLMAttemptContext) -> None:
        """Claim one pre-reserved call immediately before a physical LLM request."""
        raise NotImplementedError

    def after_llm_attempt(
        self, context: LLMAttemptContext, outcome: LLMAttemptOutcome
    ) -> None:
        """Reconcile one physical LLM request, including failed retries."""
        raise NotImplementedError

    def replay_llm_response(
        self, context: LLMAttemptContext
    ) -> LLMAttemptReplay | None:
        """Return an exact durable response that has not reached saved state."""
        raise NotImplementedError

    def acknowledge_llm_responses(self) -> None:
        """Adopt delivered responses after brain/controller state is durable."""
        raise NotImplementedError


def _deep_freeze_json(value: Any) -> Any:
    """Recursively detach and freeze JSON-shaped durable selection state."""
    if isinstance(value, Mapping):
        return MappingProxyType({
            key: _deep_freeze_json(item) for key, item in value.items()
        })
    if isinstance(value, (list, tuple)):
        return tuple(_deep_freeze_json(item) for item in value)
    return value


def _deep_thaw_json(value: Any) -> Any:
    """Return detached JSON containers from recursively frozen state."""
    if isinstance(value, Mapping):
        return {key: _deep_thaw_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_deep_thaw_json(item) for item in value]
    return value


@dataclass(frozen=True)
class HPORunResult:
    """Serializable result of one existing-engine search over one recipe."""

    recipe_id: str
    algorithm: str
    workspace: str
    run_kind: str
    trials: tuple[Mapping[str, Any], ...]
    best_metrics: Mapping[str, float]
    best_config: Mapping[str, Any]
    best_rec_id: int | None
    completed: bool
    sufficiently_faithful_runs: int
    state_fingerprint: str

    def __post_init__(self) -> None:
        """Quarantine diagnostics before journals or result mirrors are written."""
        diagnostic_fields = {
            "failure_reason", "resource_provenance", "execution_evidence",
        }
        raw_selection = {
            "trials": [
                {
                    name: value for name, value in trial.items()
                    if name not in diagnostic_fields
                }
                if isinstance(trial, Mapping) else trial
                for trial in self.trials
            ],
            "best_metrics": self.best_metrics,
            "best_config": self.best_config,
        }
        if contains_pre_final_test_measurement(raw_selection):
            raise HPOBridgeError(
                "HPO result contains final-test-derived fields"
            )
        if contains_high_confidence_credential({
            "best_metrics": self.best_metrics,
            "best_config": self.best_config,
        }):
            raise HPOBridgeError(
                "HPO result selection fields contain high-confidence credential material"
            )
        safe_trial_values = []
        for trial in self.trials:
            if not isinstance(trial, Mapping):
                raise HPOBridgeError("HPO result trial must be an object")
            authoritative = {
                name: value for name, value in trial.items()
                if name not in diagnostic_fields
            }
            if contains_high_confidence_credential(authoritative):
                raise HPOBridgeError(
                    "HPO result trial selection fields contain high-confidence "
                    "credential material"
                )
            safe_trial = _deep_thaw_json(trial)
            for name in diagnostic_fields:
                if name in safe_trial:
                    safe_trial[name] = sanitize_persisted_diagnostic_payload(
                        safe_trial[name]
                    )
            safe_trial_values.append(_deep_freeze_json(safe_trial))
        safe_trials = tuple(safe_trial_values)
        safe_best_metrics = _deep_freeze_json(_deep_thaw_json(self.best_metrics))
        safe_best_config = _deep_freeze_json(_deep_thaw_json(self.best_config))
        selection_payload = {
            "trials": safe_trials,
            "best_metrics": safe_best_metrics,
            "best_config": safe_best_config,
        }
        if contains_pre_final_test_measurement(selection_payload):
            raise HPOBridgeError(
                "HPO result contains final-test-derived fields"
            )
        if contains_high_confidence_credential(selection_payload):
            raise HPOBridgeError(
                "HPO result contains high-confidence credential material"
            )
        object.__setattr__(self, "trials", safe_trials)
        object.__setattr__(self, "best_metrics", safe_best_metrics)
        object.__setattr__(self, "best_config", safe_best_config)

    def to_dict(self) -> dict[str, Any]:
        """Return the complete existing-engine run as JSON-safe data."""
        return {
            "recipe_id": self.recipe_id,
            "algorithm": self.algorithm,
            "workspace": self.workspace,
            "run_kind": self.run_kind,
            "trials": [_deep_thaw_json(item) for item in self.trials],
            "best_metrics": _deep_thaw_json(self.best_metrics),
            "best_config": _deep_thaw_json(self.best_config),
            "best_rec_id": self.best_rec_id,
            "completed": self.completed,
            "sufficiently_faithful_runs": self.sufficiently_faithful_runs,
            "state_fingerprint": self.state_fingerprint,
        }


def _deep_copy(value: Any) -> Any:
    return json.loads(canonical_json(value))


def _controller_authentication_key(
    bundle: RecipeBundle, *, create: bool
) -> bytes | None:
    """Load a restart-stable key outside generated-code and trainer mounts.

    Authenticated evaluator receipts and the HPO controller journal deliberately
    share this authority.  The key lives beside, rather than inside, the
    isolated source checkout and recipe output roots, so a trainer process may
    write its declared outputs without gaining the ability to forge controller
    state.
    """
    source_path = Path(os.path.abspath(
        os.fspath(Path(bundle.isolated_source_path).expanduser())
    ))
    if not source_path.is_absolute() or source_path.name in {"", ".", ".."}:
        raise HPOBridgeError("isolated source authentication path is unsafe")
    directory_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        recipe_descriptor = open_directory_nofollow(source_path.parent)
    except OSError as exc:
        raise HPOBridgeError("isolated source parent is unsafe") from exc
    try:
        recipe_metadata = os.fstat(recipe_descriptor)
        if (
            not stat.S_ISDIR(recipe_metadata.st_mode)
            or recipe_metadata.st_uid != os.geteuid()
            or stat.S_IMODE(recipe_metadata.st_mode)
            & (stat.S_IWGRP | stat.S_IWOTH)
        ):
            raise HPOBridgeError("isolated source parent ownership is unsafe")
        try:
            source_metadata = os.stat(
                source_path.name,
                dir_fd=recipe_descriptor,
                follow_symlinks=False,
            )
        except OSError as exc:
            raise HPOBridgeError("isolated source path is unsafe") from exc
        if (
            not stat.S_ISDIR(source_metadata.st_mode)
            or source_metadata.st_uid != os.geteuid()
        ):
            raise HPOBridgeError("isolated source path ownership is unsafe")
        authority_created = False
        try:
            authority_descriptor = os.open(
                ".controller-auth", directory_flags, dir_fd=recipe_descriptor
            )
        except FileNotFoundError:
            if not create:
                return None
            try:
                os.mkdir(".controller-auth", mode=0o700, dir_fd=recipe_descriptor)
                authority_created = True
            except FileExistsError:
                pass
            except OSError as exc:
                raise HPOBridgeError(
                    "controller authentication directory could not be created"
                ) from exc
            os.fsync(recipe_descriptor)
            try:
                authority_descriptor = os.open(
                    ".controller-auth", directory_flags, dir_fd=recipe_descriptor
                )
            except OSError as exc:
                raise HPOBridgeError(
                    "controller authentication directory is unsafe"
                ) from exc
        except OSError as exc:
            raise HPOBridgeError(
                "controller authentication directory is unsafe"
            ) from exc
    finally:
        os.close(recipe_descriptor)
    try:
        if authority_created:
            os.fchmod(
                authority_descriptor,
                stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR,
            )
        authority_metadata = os.fstat(authority_descriptor)
        authority_mode = stat.S_IMODE(authority_metadata.st_mode)
        if (
            not stat.S_ISDIR(authority_metadata.st_mode)
            or authority_metadata.st_uid != os.geteuid()
            or authority_mode != (stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        ):
            raise HPOBridgeError(
                "controller authentication directory permissions are unsafe"
            )
        key_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            key_descriptor = os.open(
                "outcome-receipt.key", key_flags, dir_fd=authority_descriptor
            )
        except FileNotFoundError as missing_key:
            if not create:
                return None
            temporary_name = (
                f".outcome-receipt.key.{os.getpid()}."
                f"{secrets.token_hex(8)}.tmp"
            )
            try:
                temporary_descriptor = os.open(
                    temporary_name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL
                    | getattr(os, "O_NOFOLLOW", 0),
                    stat.S_IRUSR | stat.S_IWUSR,
                    dir_fd=authority_descriptor,
                )
                os.fchmod(
                    temporary_descriptor, stat.S_IRUSR | stat.S_IWUSR
                )
                key = secrets.token_bytes(32)
                try:
                    written = os.write(temporary_descriptor, key)
                    if written != len(key):
                        raise HPOBridgeError(
                            "controller authentication key write was incomplete"
                        ) from missing_key
                    os.fsync(temporary_descriptor)
                finally:
                    os.close(temporary_descriptor)
                try:
                    os.link(
                        temporary_name,
                        "outcome-receipt.key",
                        src_dir_fd=authority_descriptor,
                        dst_dir_fd=authority_descriptor,
                        follow_symlinks=False,
                    )
                except FileExistsError:
                    pass
                finally:
                    try:
                        os.unlink(temporary_name, dir_fd=authority_descriptor)
                    except FileNotFoundError:
                        # A concurrent reader may have cleaned the published
                        # creator link after a crash-window style observation.
                        pass
                os.fsync(authority_descriptor)
                key_descriptor = os.open(
                    "outcome-receipt.key", key_flags, dir_fd=authority_descriptor
                )
            except HPOBridgeError:
                try:
                    os.unlink(temporary_name, dir_fd=authority_descriptor)
                except FileNotFoundError:
                    pass
                raise
            except OSError as exc:
                try:
                    os.unlink(temporary_name, dir_fd=authority_descriptor)
                except FileNotFoundError:
                    pass
                raise HPOBridgeError(
                    "controller authentication key is unsafe"
                ) from exc
        except OSError as exc:
            raise HPOBridgeError("controller authentication key is unsafe") from exc
        try:
            key_metadata = os.fstat(key_descriptor)
            if key_metadata.st_nlink != 1:
                for candidate in os.listdir(authority_descriptor):
                    if not candidate.startswith(".outcome-receipt.key.") or not (
                        candidate.endswith(".tmp")
                    ):
                        continue
                    try:
                        candidate_metadata = os.stat(
                            candidate,
                            dir_fd=authority_descriptor,
                            follow_symlinks=False,
                        )
                    except FileNotFoundError:
                        continue
                    if (
                        candidate_metadata.st_dev == key_metadata.st_dev
                        and candidate_metadata.st_ino == key_metadata.st_ino
                    ):
                        try:
                            os.unlink(candidate, dir_fd=authority_descriptor)
                        except FileNotFoundError:
                            # A concurrent creator or reader completed this cleanup.
                            pass
                os.fsync(authority_descriptor)
                key_metadata = os.fstat(key_descriptor)
            key_mode = stat.S_IMODE(key_metadata.st_mode)
            if (
                not stat.S_ISREG(key_metadata.st_mode)
                or key_metadata.st_uid != os.geteuid()
                or key_metadata.st_nlink != 1
                or key_mode != (stat.S_IRUSR | stat.S_IWUSR)
            ):
                raise HPOBridgeError(
                    "controller authentication key permissions are unsafe"
                )
            key = b""
            while len(key) <= 32:
                chunk = os.read(key_descriptor, 33 - len(key))
                if not chunk:
                    break
                key += chunk
        finally:
            os.close(key_descriptor)
    finally:
        os.close(authority_descriptor)
    if len(key) != 32:
        raise HPOBridgeError("controller authentication key is invalid")
    return key


def _set_dotted(config: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    if not parts or any(not part for part in parts):
        raise HPOBridgeError(f"invalid dotted search parameter: {dotted!r}")
    current = config
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            raise HPOBridgeError(
                f"search parameter parent is absent or non-object: {dotted!r}"
            )
        current = child
    if parts[-1] not in current:
        raise HPOBridgeError(f"search parameter is absent from recipe config: {dotted!r}")
    current[parts[-1]] = _deep_copy(value)


def _get_dotted(config: Mapping[str, Any], dotted: str) -> Any:
    parts = dotted.split(".")
    if not parts or any(not part for part in parts):
        raise HPOBridgeError(f"invalid dotted configuration path: {dotted!r}")
    current: Any = config
    for part in parts:
        if not isinstance(current, Mapping) or part not in current:
            raise HPOBridgeError(
                f"configuration path is absent from recipe config: {dotted!r}"
            )
        current = current[part]
    return current


def _materialize_trial_model_identity(
    bundle: RecipeBundle,
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    """Bind one recommendation to the checkpoint identity it must emit.

    Search parameters whose shape behavior is changing or unknown receive an
    identity derived from their concrete values. This prevents one static
    recipe fingerprint from authorizing checkpoints made with a different
    architecture. The trainer-visible field is adapter-declared and is never
    exposed as an HPO parameter.
    """
    materialized = _deep_copy(config)
    variable_shape_values = {
        parameter.name: _deep_copy(_get_dotted(materialized, parameter.name))
        for parameter in sorted(bundle.recipe_search_space, key=lambda item: item.name)
        if parameter.checkpoint_shape_effect != CheckpointShapeEffect.PRESERVES
    }
    expected = bundle.resulting_model_fingerprint
    if variable_shape_values:
        expected = canonical_hash({
            "recipe_model_fingerprint": bundle.resulting_model_fingerprint,
            "checkpoint_shape_parameters": variable_shape_values,
        })

    fingerprint_path = bundle.checkpoint_policy.model_fingerprint_config_path
    if variable_shape_values and not fingerprint_path:
        raise HPOBridgeError(
            "shape-changing or unknown recipe parameters require adapter-declared "
            "checkpoint_policy.model_fingerprint_config_path"
        )
    if fingerprint_path:
        configured = _get_dotted(materialized, fingerprint_path)
        if configured not in {bundle.resulting_model_fingerprint, expected}:
            raise HPOBridgeError(
                "trainer-visible model fingerprint was modified outside the recipe compiler"
            )
        _set_dotted(materialized, fingerprint_path, expected)
    return materialized, expected


def merge_recommendation(
    base_config: Mapping[str, Any],
    recommendation: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve an existing AutoML flat recommendation into a recipe config."""
    result = _deep_copy(base_config)
    for dotted, value in recommendation.items():
        _set_dotted(result, str(dotted), value)
    return result


def materialize_recipe_recommendation(
    bundle: RecipeBundle,
    recommendation: Mapping[str, Any],
) -> dict[str, Any]:
    """Decode recipe search values and verify relational constraints."""
    effective = _deep_copy(recommendation)
    parameters = {parameter.name: parameter for parameter in bundle.recipe_search_space}
    for name, parameter in parameters.items():
        categories = _structured_category_choices(parameter)
        if categories is not None and name in effective:
            token = effective[name]
            if not isinstance(token, str) or token not in categories:
                raise HPOBridgeError(
                    f"structured categorical recommendation for {name!r} is outside its declared choices"
                )
            # Decode only an exact member of this immutable recipe's domain,
            # never arbitrary JSON returned by a sampler or research provider.
            effective[name] = _deep_copy(categories[token])
        if not parameter.log_scale or name not in effective:
            continue
        latent = effective[name]
        if isinstance(latent, bool) or not isinstance(latent, (int, float)):
            raise HPOBridgeError(
                f"log-scale recommendation for {name!r} must be numeric"
            )
        latent = float(latent)
        lower = math.log(float(parameter.low))
        upper = math.log(float(parameter.high))
        if not math.isfinite(latent) or latent < lower or latent > upper:
            raise HPOBridgeError(
                f"log-scale recommendation for {name!r} is outside its latent bounds"
            )
        decoded = math.exp(latent)
        if parameter.kind == ParameterKind.INTEGER:
            effective[name] = int(round(decoded))
        else:
            effective[name] = decoded

    for name, parameter in parameters.items():
        if not parameter.condition:
            continue
        parent_name = parameter.condition["parent"]
        if name not in effective or parent_name not in effective:
            raise HPOBridgeError(
                f"conditional recipe recommendation must contain {parent_name!r} and {name!r}"
            )
        parent_value = effective[parent_name]
        child_value = effective[name]
        if (
            isinstance(parent_value, bool)
            or isinstance(child_value, bool)
            or not isinstance(parent_value, (int, float))
            or not isinstance(child_value, (int, float))
        ):
            raise HPOBridgeError(
                f"conditional recipe recommendation for {name!r} must be numeric"
            )
        comparisons = {
            "greater_than_parent": child_value > parent_value,
            "greater_or_equal_parent": child_value >= parent_value,
            "less_than_parent": child_value < parent_value,
            "less_or_equal_parent": child_value <= parent_value,
        }
        if not comparisons[parameter.condition["operator"]]:
            raise HPOBridgeError(
                f"conditional recipe recommendation for {name!r} violates "
                f"{parameter.condition['operator']} against {parent_name!r}"
            )

    return merge_recommendation(bundle.resolved_base_config, effective)


def _infer_json_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    raise HPOBridgeError(f"categorical choice has unsupported type {type(value).__name__}")


def _structured_category_choices(parameter: SearchParameter) -> dict[str, Any] | None:
    """Expose JSON-valued categories to existing scalar-only inner samplers.

    Scalar-only domains keep their existing schema and state identity. Compound
    or nullable domains use readable, type-preserving canonical tokens; the
    actual trainer configuration always receives the original JSON value.
    """
    if parameter.kind != ParameterKind.CATEGORICAL or not any(
        value is None or isinstance(value, (Mapping, list, tuple))
        for value in parameter.choices
    ):
        return None
    encoded = {"json:" + canonical_json(value): value for value in parameter.choices}
    if len(encoded) != len(parameter.choices):
        raise HPOBridgeError(
            f"structured categorical parameter {parameter.name!r} has duplicate JSON choices"
        )
    return encoded


def _optimizer_domain_default(parameter: SearchParameter, value: Any) -> Any:
    """Choose an initializer inside an explicitly declared recipe search domain.

    The frozen trainer configuration need not lie inside a prospective search
    interval. This projection affects optimizer initialization only, never the
    bundle, search bounds, observed metrics, or trainer recommendation decoding.
    """
    if parameter.kind in (ParameterKind.FLOAT, ParameterKind.INTEGER):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise HPOBridgeError(
                f"numeric parameter {parameter.name!r} has a non-numeric configured value"
            )
        try:
            finite = math.isfinite(float(value))
        except OverflowError:
            finite = False
        if not finite:
            raise HPOBridgeError(
                f"numeric parameter {parameter.name!r} has a non-finite configured value"
            )
        if parameter.kind == ParameterKind.INTEGER and not float(value).is_integer():
            raise HPOBridgeError(
                f"integer parameter {parameter.name!r} has a non-integral configured value"
            )
        if value < parameter.low:
            return int(parameter.low) if parameter.kind == ParameterKind.INTEGER else parameter.low
        if value > parameter.high:
            return int(parameter.high) if parameter.kind == ParameterKind.INTEGER else parameter.high
    elif parameter.kind == ParameterKind.CATEGORICAL:
        if not any(canonical_json(value) == canonical_json(item) for item in parameter.choices):
            return parameter.choices[0]
    elif parameter.kind == ParameterKind.BOOLEAN and not isinstance(value, bool):
        raise HPOBridgeError(
            f"boolean parameter {parameter.name!r} has a non-boolean configured value"
        )
    return value


def build_external_search_schema(bundle: RecipeBundle) -> dict[str, Any]:
    """Translate a recipe-local typed search space into AutoML's existing schema."""
    defaults = _deep_copy(bundle.resolved_base_config)
    root: dict[str, Any] = {"type": "object", "default": defaults, "properties": {}}
    leaves_by_name: dict[str, dict[str, Any]] = {}
    for parameter in bundle.recipe_search_space:
        parts = parameter.name.split(".")
        value: Any = bundle.resolved_base_config
        for part in parts:
            if not isinstance(value, Mapping) or part not in value:
                raise HPOBridgeError(
                    f"recipe search parameter {parameter.name!r} is absent from resolved config"
                )
            value = value[part]

        configured_value = value
        value = _optimizer_domain_default(parameter, configured_value)
        if canonical_json(value) != canonical_json(configured_value):
            _set_dotted(defaults, parameter.name, _deep_copy(value))
            root.setdefault("discovery_optimizer_default_adjustments", {})[parameter.name] = {
                "policy": "project_base_to_declared_domain_v1",
                "configured_value": _deep_copy(configured_value),
                "optimizer_value": _deep_copy(value),
            }

        properties = root["properties"]
        for part in parts[:-1]:
            node = properties.setdefault(part, {"type": "object", "properties": {}})
            if node.get("type") != "object":
                raise HPOBridgeError(f"search schema path collision at {parameter.name!r}")
            properties = node["properties"]
        leaf: dict[str, Any] = {"default": value, "automl_enabled": True}
        if parameter.kind == ParameterKind.FLOAT:
            leaf.update(type="number", minimum=parameter.low, maximum=parameter.high)
        elif parameter.kind == ParameterKind.INTEGER:
            leaf.update(type="integer", minimum=parameter.low, maximum=parameter.high)
        elif parameter.kind == ParameterKind.BOOLEAN:
            leaf.update(type="boolean")
        elif parameter.kind == ParameterKind.CATEGORICAL:
            categories = _structured_category_choices(parameter)
            if categories is None:
                choice_types = {_infer_json_type(item) for item in parameter.choices}
                if len(choice_types) != 1:
                    raise HPOBridgeError(
                        f"categorical parameter {parameter.name!r} mixes JSON scalar types"
                    )
                leaf.update(type=next(iter(choice_types)), enum=list(parameter.choices))
            else:
                default_token = "json:" + canonical_json(value)
                if default_token not in categories:
                    raise HPOBridgeError(
                        f"structured categorical parameter {parameter.name!r} has a default outside its declared choices"
                    )
                leaf.update(type="string", enum=list(categories), default=default_token,
                            discovery_transform="canonical_json_category_v1")
                # Flattening must see this entire structured value as one
                # categorical leaf, including when the real value is an object.
                _set_dotted(defaults, parameter.name, default_token)
        else:  # pragma: no cover - schema validation restricts the enum.
            raise HPOBridgeError(f"unsupported parameter kind: {parameter.kind}")
        if parameter.log_scale:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value <= 0
            ):
                raise HPOBridgeError(
                    f"log-scale parameter {parameter.name!r} has a non-positive default"
                )
            if not float(parameter.low) <= float(value) <= float(parameter.high):
                raise HPOBridgeError(
                    f"log-scale parameter {parameter.name!r} has a default outside "
                    "its declared bounds"
                )
            # Existing AutoML brains optimize this lossless latent domain; the
            # bridge exponentiates before producing the trainer configuration.
            leaf.update(
                type="number",
                default=math.log(float(value)),
                minimum=math.log(float(parameter.low)),
                maximum=math.log(float(parameter.high)),
                discovery_transform="natural_log",
            )
        if parameter.condition:
            parent = parameter.condition.get("parent")
            leaf["depends_on"] = parent
            operators = {
                "greater_than_parent": "> depends_on",
                "greater_or_equal_parent": ">= depends_on",
                "less_than_parent": "< depends_on",
                "less_or_equal_parent": "<= depends_on",
            }
            leaf["math_cond"] = operators[parameter.condition["operator"]]
        if parts[-1] in properties:
            raise HPOBridgeError(f"search schema path collision at {parameter.name!r}")
        properties[parts[-1]] = leaf
        leaves_by_name[parameter.name] = leaf
    for parameter in bundle.recipe_search_space:
        if parameter.condition:
            leaves_by_name[parameter.condition["parent"]]["parent_param"] = True
    return root


def designed_point_recommendation(bundle: RecipeBundle) -> dict[str, Any] | None:
    """The recipe as its author configured it, in the optimizer's domain, or None.

    A recipe states a value for every parameter it searches. Together those
    values are the experiment as it was designed, the configuration a
    registered expectation refers to. Screening measures that configuration
    first where the sampler can start at a given point, and explores the
    declared domain with the trials that follow; without this the first trial
    is a random draw, and a recipe with few trials may never be measured as
    designed.

    None, and the sampler's own first draw, when the point cannot be issued
    as stated: a configured value lies outside its declared domain (the
    optimizer would start at a projection nobody stated), a parameter is of a
    kind the samplers cannot start from, or the values break a declared
    relation between parameters. A pure function of the bundle, so a resumed
    or re-authenticated run derives the same point.

    The point is handed to the sampler as optional: a sampler that cannot
    reproduce a value (one on a bound of its range, for instance) still issues
    it as stated, and one that has no place for it draws instead. It never
    fails the screening.
    """
    if not bundle.recipe_search_space:
        return None
    schema = build_external_search_schema(bundle)
    if schema.get("discovery_optimizer_default_adjustments"):
        return None
    point: dict[str, Any] = {}
    for parameter in bundle.recipe_search_space:
        if parameter.kind == ParameterKind.BOOLEAN:
            return None
        leaf: Any = schema
        for part in parameter.name.split("."):
            leaf = leaf["properties"][part]
        value = leaf["default"]
        if value is None or isinstance(value, bool) or not isinstance(value, (str, int, float)):
            return None
        if (
            parameter.kind == ParameterKind.INTEGER
            and not parameter.log_scale
            and isinstance(value, float)
        ):
            # The samplers issue integers; a stated 3.0 is the integer 3.
            value = int(value)
        point[parameter.name] = _deep_copy(value)
    try:
        materialize_recipe_recommendation(bundle, point)
    except HPOBridgeError:
        return None
    return point


class ExistingAutoMLBridge:
    """Execute micro/full HPO by instantiating the repository's existing AutoML."""

    LLM_BACKED_OPTIMIZERS = frozenset({"llm", "hybrid", "autoresearch"})

    def __init__(
        self,
        problem: ProblemSpec,
        workspace_root: str | Path,
        *,
        selector: type[InnerOptimizerSelector] = InnerOptimizerSelector,
        deterministic_seed: int = 0,
        full_hpo_namespace: str | None = None,
        full_hpo_execution_namespace: str | None = None,
    ) -> None:
        self.problem = problem
        # Preserve the lexical path until component-wise no-follow opening.
        # ``Path.resolve`` here would erase a planted ancestor symlink and
        # convert an isolation violation into an apparently trusted path.
        try:
            self.workspace_root = Path(
                os.path.abspath(os.fspath(Path(workspace_root).expanduser()))
            )
        except (OSError, TypeError, ValueError) as exc:
            raise ValueError(
                "workspace_root must be a valid filesystem path"
            ) from exc
        if (
            not self.workspace_root.is_absolute()
            or self.workspace_root == Path(self.workspace_root.anchor)
        ):
            raise ValueError("workspace_root must be a non-root absolute path")
        self.selector = selector
        if isinstance(deterministic_seed, bool) or not isinstance(
            deterministic_seed, int
        ):
            raise ValueError("deterministic_seed must be an integer")
        self.deterministic_seed = deterministic_seed
        if (full_hpo_namespace is not None
                and (not isinstance(full_hpo_namespace, str)
                     or re.fullmatch(r"[0-9a-f]{64}", full_hpo_namespace) is None)):
            raise ValueError("full-HPO execution namespace requires an exact revision digest")
        self.full_hpo_namespace = full_hpo_namespace
        if (full_hpo_execution_namespace is not None
                and (full_hpo_namespace is None or not isinstance(full_hpo_execution_namespace, str)
                     or re.fullmatch(r"[0-9a-f]{64}", full_hpo_execution_namespace) is None)):
            raise ValueError("full-HPO repair execution identity requires a bounded approved namespace")
        self.full_hpo_execution_namespace = full_hpo_execution_namespace or full_hpo_namespace

    def state_components(self, recipe_id: str, run_kind: str, algorithm: str) -> tuple[str, ...]:
        """Keep old optimizer state immutable when an explicit repair branches."""
        if run_kind == "full_hpo" and self.full_hpo_namespace is not None:
            return (recipe_id, run_kind, "execution-revisions", self.full_hpo_namespace, algorithm)
        return (recipe_id, run_kind, algorithm)

    def state_directory(self, recipe_id: str, run_kind: str, algorithm: str) -> Path:
        """Return the exact existing-engine location; do not create state."""
        return self.workspace_root.joinpath(*self.state_components(recipe_id, run_kind, algorithm))

    def run_micro_hpo(
        self,
        bundle: RecipeBundle,
        evaluator: TrialEvaluator,
        *,
        maximum_gpu_hours: float,
        maximum_trials: int = 5,
        algorithm: str | None = None,
        faithful_trial_index: int = 0,
        resume: bool = False,
        optimizer_context: InnerOptimizerContext | None = None,
        trial_lifecycle: TrialLifecycle | None = None,
        trial_selector: Callable[
            [tuple[Mapping[str, Any], ...]], Mapping[str, Any]
        ] | None = None,
        trusted_compute_hours_per_trial: float | None = None,
        start_at_designed_point: bool = False,
    ) -> HPORunResult:
        """Give a viable recipe a cost-normalized bounded tuning opportunity."""
        if maximum_gpu_hours <= 0 or not math.isfinite(maximum_gpu_hours):
            raise ValueError("micro-HPO GPU-hour budget must be finite and positive")
        if trusted_compute_hours_per_trial is not None and (
            isinstance(trusted_compute_hours_per_trial, bool)
            or not isinstance(trusted_compute_hours_per_trial, (int, float))
            or not math.isfinite(float(trusted_compute_hours_per_trial))
            or trusted_compute_hours_per_trial <= 0
        ):
            raise ValueError(
                "trusted micro-HPO compute-hour estimate must be finite and positive"
            )
        expected = (
            float(trusted_compute_hours_per_trial)
            if trusted_compute_hours_per_trial is not None
            else max(bundle.resource_profile.gpu_hours, 1e-9)
        )
        # The controller commonly passes an exact ``expected * N`` bound.
        # Floor-division can turn that into ``N - 1`` after binary floating
        # point rounding (for example, five seconds expressed in GPU-hours).
        # Permit only a tiny dimensionless arithmetic tolerance.
        cost_limited_trials = math.floor(
            maximum_gpu_hours / expected + 1e-12
        )
        if cost_limited_trials < 1:
            raise HPOBridgeError(
                "one estimated recipe trial exceeds the approved micro-HPO GPU-hour budget"
            )
        trial_limit = max(1, min(maximum_trials, cost_limited_trials))
        if faithful_trial_index < 0 or faithful_trial_index >= trial_limit:
            raise ValueError("faithful_trial_index must select a micro-HPO trial")
        context = optimizer_context or InnerOptimizerContext(maximum_trials=trial_limit)
        return self._run(
            bundle,
            evaluator,
            run_kind="micro_hpo",
            maximum_trials=trial_limit,
            algorithm=algorithm,
            faithful_trial_index=faithful_trial_index,
            resume=resume,
            optimizer_context=replace(context, maximum_trials=trial_limit),
            trial_lifecycle=trial_lifecycle,
            trial_selector=trial_selector,
            initial_recommendation=(
                designed_point_recommendation(bundle) if start_at_designed_point else None
            ),
        )

    def run_full_hpo(
        self,
        bundle: RecipeBundle,
        evaluator: TrialEvaluator,
        *,
        maximum_trials: int,
        algorithm: str | None = None,
        resume: bool = False,
        optimizer_context: InnerOptimizerContext | None = None,
        trial_lifecycle: TrialLifecycle | None = None,
        trial_selector: Callable[[tuple[Mapping[str, Any], ...]], Mapping[str, Any]] | None = None,
        initial_recommendation: Mapping[str, Any] | None = None,
    ) -> HPORunResult:
        """Handoff one promoted recipe to an existing full HPO engine."""
        if maximum_trials <= 0:
            raise ValueError("full-HPO maximum_trials must be positive")
        context = optimizer_context or InnerOptimizerContext(maximum_trials=maximum_trials)
        return self._run(
            bundle,
            evaluator,
            run_kind="full_hpo",
            maximum_trials=maximum_trials,
            algorithm=algorithm,
            faithful_trial_index=0,
            resume=resume,
            optimizer_context=replace(context, maximum_trials=maximum_trials),
            trial_lifecycle=trial_lifecycle,
            trial_selector=trial_selector,
            initial_recommendation=initial_recommendation,
        )

    def run_optimizer_race(
        self,
        bundle: RecipeBundle,
        evaluator: TrialEvaluator,
        *,
        algorithms: Sequence[str],
        trials_per_algorithm: int,
        resume: bool = False,
        trial_lifecycle: TrialLifecycle | None = None,
        trial_selector: Callable[[tuple[Mapping[str, Any], ...]], Mapping[str, Any]] | None = None,
    ) -> tuple[HPORunResult, ...]:
        """Run a bounded independent race; every engine gets its own state."""
        unique = tuple(dict.fromkeys(self.selector.validate_explicit(item) for item in algorithms))
        if not unique:
            raise ValueError("optimizer race needs at least one existing algorithm")
        return tuple(
            self.run_full_hpo(
                bundle,
                evaluator,
                maximum_trials=trials_per_algorithm,
                algorithm=algorithm,
                resume=resume,
                trial_lifecycle=trial_lifecycle,
                trial_selector=trial_selector,
            )
            for algorithm in unique
        )

    @staticmethod
    def _execution_context(
        recommendation,
        run_kind: str,
        faithful: bool,
        *,
        fidelity_parameter: str | None = None,
        execution_namespace: str | None = None,
    ) -> TrialExecutionContext:
        rec_id = int(recommendation.id)
        window = int(getattr(recommendation, "checkpoint_window", 0) or 0)
        fidelity: dict[str, Any] = {}
        budget_names = {
            "epoch", "epochs", "n_epochs", "num_epochs", "max_epochs", "max_iters",
            "step", "steps", "num_steps", "max_steps",
        }
        for key, value in recommendation.specs.items():
            if (
                str(key) == fidelity_parameter
                or str(key).rsplit(".", 1)[-1] in budget_names
            ) and not isinstance(value, bool):
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    fidelity[str(key)] = value
        early_stop = getattr(recommendation, "early_stop_epoch", None)
        prefix = run_kind
        if execution_namespace is not None:
            if run_kind != "full_hpo" or re.fullmatch(r"[0-9a-f]{64}", execution_namespace) is None:
                raise HPOBridgeError("repair execution identity requires a full-HPO revision digest")
            prefix += "-repair-" + execution_namespace
        return TrialExecutionContext(
            rec_id=rec_id,
            execution_id=f"{prefix}-rec-{rec_id:06d}-window-{window:06d}",
            phase=run_kind,
            faithful=faithful,
            checkpoint_window=window,
            resume_from_job_id=getattr(recommendation, "resume_from_job_id", None),
            resume_from_epoch=getattr(recommendation, "resume_from_epoch", None),
            resume_from_step=getattr(recommendation, "resume_from_step", None),
            early_stop_epoch=early_stop,
            fidelity=fidelity,
        )

    @staticmethod
    def _lifecycle_rec_id(context: TrialExecutionContext) -> int:
        # Existing lifecycle implementations accept only an integer.  Fold
        # the decision window into that integer so promoted physical runs do
        # not reuse the first rung's budget allocation identity.
        return context.rec_id + context.checkpoint_window * 1_000_000

    @staticmethod
    def _invoke_evaluator(
        evaluator: TrialEvaluator,
        bundle: RecipeBundle,
        config: Mapping[str, Any],
        context: TrialExecutionContext,
    ) -> TrialOutcome:
        aware = getattr(evaluator, "evaluate_recommendation", None)
        if callable(aware):
            return aware(bundle, config, context)
        phased = getattr(evaluator, "evaluate_for_phase", None)
        if callable(phased):
            return phased(
                bundle,
                config,
                context.rec_id,
                context.faithful,
                phase=context.phase,
            )
        return evaluator(bundle, config, context.rec_id, context.faithful)

    @staticmethod
    def _mark_largest_fidelity_trials(
        trials: list[dict[str, Any]],
        *,
        fidelity_parameter: str,
        target_fidelity: float | None = None,
    ) -> None:
        successful = [
            item for item in trials
            if item.get("status") == "success"
            and fidelity_parameter in item.get("fidelity", {})
        ]
        if not successful:
            for item in trials:
                item["faithful"] = False
            return
        maximum = max(
            float(item["fidelity"][fidelity_parameter]) for item in successful
        )
        if target_fidelity is not None and maximum < target_fidelity:
            for item in trials:
                item["faithful"] = False
            return
        for item in trials:
            values = item.get("fidelity", {})
            item["faithful"] = bool(
                item.get("status") == "success"
                and fidelity_parameter in values
                and float(values[fidelity_parameter]) == maximum
            )

    @staticmethod
    def _successive_halving_execution_cost(
        maximum_fidelity_units: int,
        reduction_factor: int = 2,
    ) -> int:
        """Return the exact physical-run count used by existing HB-style brains."""
        remaining = maximum_fidelity_units
        s_max = 0
        while remaining > 1 and remaining % reduction_factor == 0:
            remaining //= reduction_factor
            s_max += 1
        if remaining != 1 or s_max == 0:
            raise HPOBridgeError(
                "successive-halving fidelity units must be a positive power of "
                "the reduction factor"
            )
        cost = 0
        for s_value in range(s_max, 0, -1):
            initial = int(math.ceil(
                ((s_max + 1) / (s_value + 1))
                * (reduction_factor ** s_value)
            ))
            cost += sum(
                int(initial * (reduction_factor ** (-index)))
                for index in range(s_value + 1)
            )
        return cost

    @classmethod
    def _bounded_successive_halving_schedule(
        cls,
        full_fidelity: int,
        maximum_executions: int,
        preferred_reduction_factor: int = 2,
    ) -> tuple[int, int, int, int]:
        """Choose complete integer rungs whose last value is the full horizon.

        Existing TAO promotion brains express fidelity as
        ``abstract_units * epoch_multiplier``.  Only a power-of-reduction
        abstract horizon produces an exact final rung in every supported
        Hyperband-family implementation, so the multiplier must divide the
        immutable resolved trainer horizon exactly. The reduction factor is
        selected deterministically from compatible integer divisors; it is not
        assumed to be two because generic trainers may expose horizons such as
        three epochs.
        """
        if maximum_executions < 3:
            raise HPOBridgeError(
                "multi-fidelity optimization requires at least three physical executions"
            )
        if (
            isinstance(full_fidelity, bool)
            or not isinstance(full_fidelity, int)
            or full_fidelity < 2
        ):
            raise HPOBridgeError(
                "adapter-declared full fidelity must be an integer of at least 2"
            )
        candidates: list[tuple[int, int, int, int]] = []
        maximum_factor = min(full_fidelity, maximum_executions - 1)
        for reduction_factor in range(2, maximum_factor + 1):
            fidelity_units = reduction_factor
            while fidelity_units <= full_fidelity:
                if full_fidelity % fidelity_units == 0:
                    cost = cls._successive_halving_execution_cost(
                        fidelity_units, reduction_factor
                    )
                    if cost <= maximum_executions:
                        candidates.append((
                            fidelity_units,
                            full_fidelity // fidelity_units,
                            cost,
                            reduction_factor,
                        ))
                if fidelity_units > full_fidelity // reduction_factor:
                    break
                fidelity_units *= reduction_factor
        if not candidates:
            raise HPOBridgeError(
                "no complete successive-halving schedule reaches adapter-declared "
                f"full fidelity {full_fidelity} within {maximum_executions} "
                "physical executions"
            )
        # Prefer the most granular complete schedule. For equal granularity,
        # preserve factor two when possible and otherwise choose the smaller
        # factor, then the lower physical cost.
        return max(candidates, key=lambda item: (
            item[0],
            item[3] == preferred_reduction_factor,
            -item[3],
            -item[2],
        ))

    def _prepare_state_directory(self, *components: str) -> Path:
        """Create an HPO state path component-by-component without symlinks."""
        if any(
            not component
            or component in {".", ".."}
            or "/" in component
            or "\\" in component
            for component in components
        ):
            raise HPOBridgeError("HPO state path contains an unsafe component")
        flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        descriptor = -1
        try:
            # Keep the component-authenticated workspace capability open for
            # the complete traversal. Reopening ``self.workspace_root`` by its
            # pathname here would reintroduce an ancestor-swap window because
            # O_NOFOLLOW protects only the final pathname component.
            descriptor = open_directory_nofollow(
                self.workspace_root, create=True, mode=0o700
            )
        except OSError as exc:
            raise HPOBridgeError("HPO workspace root is unsafe") from exc
        current = self.workspace_root
        try:
            root_metadata = os.fstat(descriptor)
            if (
                not stat.S_ISDIR(root_metadata.st_mode)
                or root_metadata.st_uid != os.geteuid()
                or stat.S_IMODE(root_metadata.st_mode)
                & (stat.S_IWGRP | stat.S_IWOTH)
            ):
                raise HPOBridgeError(
                    "HPO workspace root ownership or permissions are unsafe"
                )
            for component in components:
                try:
                    os.mkdir(component, mode=0o700, dir_fd=descriptor)
                except FileExistsError:
                    pass
                try:
                    child = os.open(component, flags, dir_fd=descriptor)
                except OSError as exc:
                    raise HPOBridgeError(
                        f"HPO state path component is unsafe: {component}"
                    ) from exc
                metadata = os.fstat(child)
                if (
                    not stat.S_ISDIR(metadata.st_mode)
                    or metadata.st_uid != os.geteuid()
                    or stat.S_IMODE(metadata.st_mode)
                    & (stat.S_IWGRP | stat.S_IWOTH)
                ):
                    os.close(child)
                    raise HPOBridgeError(
                        "HPO state path component ownership or permissions are "
                        f"unsafe: {component}"
                    )
                os.close(descriptor)
                descriptor = child
                current /= component
            os.fsync(descriptor)
            retained_identity = os.fstat(descriptor)

            # Before handing a lexical path to the existing AutoML API, prove
            # that it still resolves to the exact directory capability used for
            # creation. This detects both symlink replacement and rename/new-
            # directory substitution during traversal without touching the
            # replacement tree.
            verification_descriptor = -1
            try:
                verification_descriptor = open_directory_nofollow(current)
                observed_identity = os.fstat(verification_descriptor)
                if (
                    observed_identity.st_dev,
                    observed_identity.st_ino,
                ) != (
                    retained_identity.st_dev,
                    retained_identity.st_ino,
                ):
                    raise HPOBridgeError(
                        "HPO state path identity changed during creation"
                    )
            except OSError as exc:
                raise HPOBridgeError(
                    "HPO state path identity changed during creation"
                ) from exc
            finally:
                if verification_descriptor >= 0:
                    os.close(verification_descriptor)
        finally:
            if descriptor >= 0:
                os.close(descriptor)
        return current

    def _hpo_run_identity(
        self,
        bundle: RecipeBundle,
        *,
        workspace: Path,
        run_kind: str,
        algorithm: str,
        maximum_trials: int,
        faithful_trial_index: int,
        optimizer_context: InnerOptimizerContext,
        search_schema: Mapping[str, Any],
        fidelity_parameter: str | None,
        optimizer_session_id: str,
        initial_recommendation: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Bind durable optimizer state to every selection-relevant input."""
        primary = self.problem.primary_metric
        if primary is None:  # The caller checks this first; retain a local invariant.
            raise HPOBridgeError("problem has no primary metric")
        identity = {
            "version": _HPO_RUN_IDENTITY_VERSION,
            "problem_fingerprint": self.problem.canonical_fingerprint,
            "recipe_id": bundle.recipe_id,
            "recipe_content_hash": bundle.content_hash,
            "workspace": str(workspace.resolve()),
            "run_kind": run_kind,
            "algorithm": algorithm,
            "maximum_trials": maximum_trials,
            "faithful_trial_index": faithful_trial_index,
            "optimizer_context": {
                "meaningful_fidelity": optimizer_context.meaningful_fidelity,
                "checkpoint_shape_compatible": (
                    optimizer_context.checkpoint_shape_compatible
                ),
                "metric_noise": optimizer_context.metric_noise,
                "available_parallelism": optimizer_context.available_parallelism,
                "maximum_trials": optimizer_context.maximum_trials,
            },
            "search_schema_hash": canonical_hash(search_schema),
            "search_parameters": [
                parameter.to_dict() for parameter in bundle.recipe_search_space
            ],
            "primary_metric": {
                "name": primary.name,
                "direction": primary.direction.value,
                "evaluator_key": primary.evaluator_key,
            },
            "fidelity_parameter": fidelity_parameter,
            "deterministic_seed": self.deterministic_seed,
            "optimizer_session_derivation": _OPTIMIZER_SESSION_DERIVATION,
            "optimizer_session_id": optimizer_session_id,
        }
        if initial_recommendation is not None:
            identity["initial_recommendation"] = _deep_copy(initial_recommendation)
        identity["identity_hash"] = canonical_hash(identity)
        return identity

    def _optimizer_session_id(
        self,
        bundle: RecipeBundle,
        *,
        run_kind: str,
        algorithm: str,
    ) -> str:
        """Derive a path-independent, explicitly versioned optimizer identity."""
        # Locations authorize IO and remain bound by the complete recipe and
        # durable run identity. They are not scientific inputs to the RNG:
        # relocating unchanged, fingerprinted splits must not alter sampling.
        # Retain every other dataset/split field, including future fields.
        dataset_identity = bundle.dataset_contract.to_dict()
        for split in dataset_identity["splits"]:
            split.pop("location")
        identity = {
            "derivation": _OPTIMIZER_SESSION_DERIVATION,
            "recipe_id": bundle.recipe_id,
            "experiment_plan_hash": bundle.experiment_plan_hash,
            "source_patch_plugin_hash": bundle.source_patch_plugin_hash,
            "dependency_identity": bundle.dependency_identity,
            "resolved_base_config": bundle.resolved_base_config,
            "recipe_search_space": bundle.recipe_search_space,
            "dataset_contract": dataset_identity,
            "evaluator_contract": bundle.evaluator_contract,
            "run_kind": run_kind,
            "algorithm": algorithm,
            "deterministic_seed": self.deterministic_seed,
        }
        if run_kind == "full_hpo" and self.full_hpo_namespace is not None:
            identity["execution_revision"] = self.full_hpo_namespace
        return canonical_hash(identity)[:20]

    @staticmethod
    def _validate_optimizer_state_namespace(
        workspace: Path,
        *,
        expected_session_id: str,
        require_controller_state: bool,
    ) -> None:
        """Reject unsafe, legacy, or foreign state before AutoML mutates it."""
        automl_root = workspace / ".automl"
        try:
            root_descriptor = open_directory_nofollow(automl_root)
        except FileNotFoundError:
            if require_controller_state:
                raise HPOBridgeError(
                    "persisted HPO journal has no matching optimizer history state"
                ) from None
            return
        except OSError as exc:
            raise HPOBridgeError(
                "persisted optimizer state directory is unsafe"
            ) from exc

        session_ids: set[str] = set()
        entries_seen = 0

        def validate_tree(
            descriptor: int,
            relative_parts: tuple[str, ...],
        ) -> None:
            nonlocal entries_seen
            if len(relative_parts) > 8:
                raise HPOBridgeError(
                    "persisted optimizer state exceeds the supported directory depth"
                )
            try:
                names = sorted(os.listdir(descriptor))
            except OSError as exc:
                raise HPOBridgeError(
                    "persisted optimizer state directory cannot be listed safely"
                ) from exc
            entries_seen += len(names)
            if entries_seen > 10_000:
                raise HPOBridgeError(
                    "persisted optimizer state exceeds the supported entry bound"
                )
            for name in names:
                if name in {"", ".", ".."} or "/" in name or "\x00" in name:
                    raise HPOBridgeError(
                        "persisted optimizer state entry has an unsafe name"
                    )
                try:
                    metadata = os.stat(
                        name,
                        dir_fd=descriptor,
                        follow_symlinks=False,
                    )
                except OSError as exc:
                    raise HPOBridgeError(
                        "persisted optimizer state entry is unsafe"
                    ) from exc
                if stat.S_ISDIR(metadata.st_mode):
                    if (
                        metadata.st_uid != os.geteuid()
                        or stat.S_IMODE(metadata.st_mode) & 0o022
                    ):
                        raise HPOBridgeError(
                            "persisted optimizer state directory ownership is unsafe"
                        )
                    try:
                        child = os.open(
                            name,
                            os.O_RDONLY
                            | getattr(os, "O_DIRECTORY", 0)
                            | getattr(os, "O_NOFOLLOW", 0)
                            | getattr(os, "O_CLOEXEC", 0),
                            dir_fd=descriptor,
                        )
                    except OSError as exc:
                        raise HPOBridgeError(
                            "persisted optimizer state directory is unsafe"
                        ) from exc
                    try:
                        opened = os.fstat(child)
                        if (
                            opened.st_dev != metadata.st_dev
                            or opened.st_ino != metadata.st_ino
                        ):
                            raise HPOBridgeError(
                                "persisted optimizer state directory changed during validation"
                            )
                        validate_tree(child, (*relative_parts, name))
                    finally:
                        os.close(child)
                    continue
                if (
                    not stat.S_ISREG(metadata.st_mode)
                    or metadata.st_uid != os.geteuid()
                    or metadata.st_nlink != 1
                    or stat.S_IMODE(metadata.st_mode) & 0o022
                ):
                    raise HPOBridgeError(
                        "persisted optimizer state entry is unsafe"
                    )
                if (
                    relative_parts == ("controller",)
                    and name.endswith(".json")
                ):
                    session_ids.add(name[:-5])

        try:
            root_metadata = os.fstat(root_descriptor)
            if (
                not stat.S_ISDIR(root_metadata.st_mode)
                or root_metadata.st_uid != os.geteuid()
                or stat.S_IMODE(root_metadata.st_mode) & 0o022
            ):
                raise HPOBridgeError(
                    "persisted optimizer state root ownership is unsafe"
                )
            validate_tree(root_descriptor, ())
        finally:
            os.close(root_descriptor)
        if session_ids and session_ids != {expected_session_id}:
            raise HPOBridgeError(
                "persisted optimizer state uses an unsupported legacy or foreign "
                "session identity"
            )
        if require_controller_state and expected_session_id not in session_ids:
            raise HPOBridgeError(
                "persisted HPO journal has no matching optimizer history state"
            )

    @staticmethod
    def _assert_retained_state_parent(
        path: Path,
        retained_descriptor: int,
        *,
        description: str,
    ) -> None:
        """Prove a lexical state parent still names a retained capability."""
        verification_descriptor = -1
        try:
            verification_descriptor = open_directory_nofollow(path.parent)
            retained = os.fstat(retained_descriptor)
            observed = os.fstat(verification_descriptor)
            if (retained.st_dev, retained.st_ino) != (
                observed.st_dev,
                observed.st_ino,
            ):
                raise HPOBridgeError(
                    f"{description} parent identity changed during access"
                )
        except OSError as exc:
            raise HPOBridgeError(
                f"{description} parent identity changed during access"
            ) from exc
        finally:
            if verification_descriptor >= 0:
                os.close(verification_descriptor)

    @staticmethod
    def _read_state_json(path: Path, *, description: str) -> Mapping[str, Any]:
        """Read bounded JSON relative to a component-authenticated parent."""
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        parent_descriptor = -1
        descriptor = -1
        try:
            parent_descriptor = open_directory_nofollow(path.parent)
            descriptor = os.open(path.name, flags, dir_fd=parent_descriptor)
        except OSError as exc:
            if descriptor >= 0:
                os.close(descriptor)
            if parent_descriptor >= 0:
                os.close(parent_descriptor)
            raise HPOBridgeError(f"{description} is unreadable or unsafe") from exc
        try:
            before = os.fstat(descriptor)
            if (
                not stat.S_ISREG(before.st_mode)
                or before.st_uid != os.geteuid()
                or before.st_nlink != 1
                or before.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
            ):
                raise HPOBridgeError(
                    f"{description} is not an owner-controlled regular file"
                )
            if before.st_size > 64 * 1024 * 1024:
                raise HPOBridgeError(f"{description} exceeds the bounded state size")
            blocks: list[bytes] = []
            total = 0
            maximum_bytes = 64 * 1024 * 1024
            while True:
                block = os.read(
                    descriptor, min(65_536, maximum_bytes + 1 - total)
                )
                if not block:
                    break
                blocks.append(block)
                total += len(block)
                if total > maximum_bytes:
                    raise HPOBridgeError(
                        f"{description} exceeds the bounded state size"
                    )
            after = os.fstat(descriptor)

            def identity(metadata):
                return (
                    metadata.st_dev,
                    metadata.st_ino,
                    metadata.st_mode,
                    metadata.st_uid,
                    metadata.st_nlink,
                    metadata.st_size,
                    metadata.st_mtime_ns,
                    metadata.st_ctime_ns,
                )

            if identity(before) != identity(after):
                raise HPOBridgeError(f"{description} changed while being read")
            ExistingAutoMLBridge._assert_retained_state_parent(
                path, parent_descriptor, description=description
            )
            payload = json.loads(b"".join(blocks))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise HPOBridgeError(f"{description} is unreadable") from exc
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            os.close(parent_descriptor)
        if not isinstance(payload, Mapping):
            raise HPOBridgeError(f"{description} must contain a JSON object")
        return payload

    def _atomic_write_state_json(
        self, path: Path, payload: Mapping[str, Any], *, description: str
    ) -> None:
        """Publish JSON relative to a component-authenticated parent directory."""
        parent_descriptor = -1
        temporary_name = (
            f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
        )
        temporary_created = False
        try:
            serialized = (
                json.dumps(
                    payload, indent=2, sort_keys=True, allow_nan=False
                )
                + "\n"
            ).encode("utf-8")
            parent_descriptor = open_directory_nofollow(path.parent)
            parent_metadata = os.fstat(parent_descriptor)
            if (
                not stat.S_ISDIR(parent_metadata.st_mode)
                or parent_metadata.st_uid != os.geteuid()
                or stat.S_IMODE(parent_metadata.st_mode)
                & (stat.S_IWGRP | stat.S_IWOTH)
            ):
                raise HPOBridgeError(
                    f"{description} parent ownership or permissions are unsafe"
                )
            try:
                target_metadata = os.stat(
                    path.name,
                    dir_fd=parent_descriptor,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                target_metadata = None
            if target_metadata is not None and (
                not stat.S_ISREG(target_metadata.st_mode)
                or target_metadata.st_uid != os.geteuid()
                or target_metadata.st_nlink != 1
                or target_metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
            ):
                raise HPOBridgeError(f"{description} target is unsafe")
            descriptor = os.open(
                temporary_name,
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0),
                stat.S_IRUSR | stat.S_IWUSR,
                dir_fd=parent_descriptor,
            )
            temporary_created = True
            try:
                offset = 0
                while offset < len(serialized):
                    written = os.write(descriptor, serialized[offset:])
                    if written <= 0:
                        raise OSError("state JSON write made no progress")
                    offset += written
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            os.replace(
                temporary_name,
                path.name,
                src_dir_fd=parent_descriptor,
                dst_dir_fd=parent_descriptor,
            )
            temporary_created = False
            os.fsync(parent_descriptor)
            self._assert_retained_state_parent(
                path, parent_descriptor, description=description
            )
        except (OSError, TypeError, ValueError) as exc:
            raise HPOBridgeError(f"could not persist {description}") from exc
        finally:
            if temporary_created and parent_descriptor >= 0:
                try:
                    os.unlink(temporary_name, dir_fd=parent_descriptor)
                except FileNotFoundError:
                    pass
            if parent_descriptor >= 0:
                os.close(parent_descriptor)

    @staticmethod
    def _authenticated_envelope(
        unsigned: Mapping[str, Any], key: bytes
    ) -> dict[str, Any]:
        return {
            **dict(unsigned),
            "authenticator": hmac.new(
                key,
                canonical_json(unsigned).encode("utf-8"),
                hashlib.sha256,
            ).hexdigest(),
        }

    @staticmethod
    def _verify_authenticated_envelope(
        payload: Mapping[str, Any],
        *,
        bundle: RecipeBundle,
        identity: Mapping[str, Any],
        expected_fields: set[str],
        state_kind: str,
    ) -> Mapping[str, Any]:
        if set(payload) != expected_fields | {"authenticator"}:
            raise HPOBridgeError(
                f"persisted {state_kind} has missing or unknown fields"
            )
        key = _controller_authentication_key(bundle, create=False)
        if key is None:
            raise HPOBridgeError(
                f"persisted {state_kind} has no controller authentication key"
            )
        unsigned = {name: value for name, value in payload.items() if name != "authenticator"}
        expected_authenticator = hmac.new(
            key,
            canonical_json(unsigned).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        authenticator = payload.get("authenticator")
        if not isinstance(authenticator, str) or not hmac.compare_digest(
            authenticator, expected_authenticator
        ):
            raise HPOBridgeError(
                f"persisted {state_kind} authentication failed"
            )
        if payload.get("version") != 2 or payload.get("state_kind") != state_kind:
            raise HPOBridgeError(f"persisted {state_kind} version or kind changed")
        recorded_identity = payload.get("identity")
        if not isinstance(recorded_identity, Mapping) or canonical_json(
            recorded_identity
        ) != canonical_json(identity):
            raise HPOBridgeError(f"persisted {state_kind} run identity changed")
        return unsigned

    def _load_trial_journal(
        self,
        path: Path,
        *,
        bundle: RecipeBundle,
        identity: Mapping[str, Any],
    ) -> Mapping[str, Any] | None:
        try:
            metadata = path.lstat()
        except FileNotFoundError:
            return None
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
            raise HPOBridgeError("persisted trial journal is unsafe")
        payload = self._read_state_json(path, description="persisted trial journal")
        unsigned = self._verify_authenticated_envelope(
            payload,
            bundle=bundle,
            identity=identity,
            expected_fields={
                "version", "state_kind", "identity", "trials", "pending",
                "issued_queue",
            },
            state_kind="trial journal",
        )
        trials = unsigned.get("trials")
        pending = unsigned.get("pending")
        queue = unsigned.get("issued_queue")
        if not isinstance(trials, list) or not all(
            isinstance(item, Mapping) for item in trials
        ):
            raise HPOBridgeError("persisted trial journal trials are malformed")
        if pending is not None and not isinstance(pending, Mapping):
            raise HPOBridgeError("persisted pending trial is malformed")
        if not isinstance(queue, list) or not all(
            isinstance(item, Mapping) for item in queue
        ):
            raise HPOBridgeError(
                "persisted issued recommendation queue is malformed"
            )
        maximum_trials = identity.get("maximum_trials")
        if (
            not isinstance(maximum_trials, int)
            or len(trials) + len(queue) + int(pending is not None) > maximum_trials
        ):
            raise HPOBridgeError(
                "persisted trial journal exceeds its physical-execution bound"
            )
        return unsigned

    @staticmethod
    def _hpo_result_receipt_path(result_path: Path) -> Path:
        return result_path.with_name(result_path.name + ".receipt.json")

    def _load_authenticated_hpo_result(
        self,
        result_path: Path,
        *,
        bundle: RecipeBundle,
        identity: Mapping[str, Any],
    ) -> Mapping[str, Any] | None:
        receipt_path = self._hpo_result_receipt_path(result_path)
        result_exists = result_path.exists() or result_path.is_symlink()
        receipt_exists = receipt_path.exists() or receipt_path.is_symlink()
        if not result_exists and not receipt_exists:
            return None
        if result_path.is_symlink() or (
            result_exists and not result_path.is_file()
        ):
            raise HPOBridgeError("persisted HPO result is unsafe")
        if receipt_path.is_symlink() or not receipt_path.is_file():
            raise HPOBridgeError(
                "persisted HPO result has no safe authenticated receipt"
            )
        receipt = self._read_state_json(
            receipt_path, description="persisted HPO result receipt"
        )
        unsigned = self._verify_authenticated_envelope(
            receipt,
            bundle=bundle,
            identity=identity,
            expected_fields={
                "version", "state_kind", "identity", "result_hash", "result",
            },
            state_kind="HPO result",
        )
        result = unsigned.get("result")
        if not isinstance(result, Mapping) or unsigned.get("result_hash") != canonical_hash(result):
            raise HPOBridgeError("persisted HPO result receipt payload changed")
        expected_result_fields = {
            "recipe_id", "algorithm", "workspace", "run_kind", "trials",
            "best_metrics", "best_config", "best_rec_id", "completed",
            "sufficiently_faithful_runs", "state_fingerprint",
        }
        if set(result) != expected_result_fields:
            raise HPOBridgeError("persisted HPO result has an invalid schema")
        expected_result_identity = {
            "recipe_id": identity["recipe_id"],
            "algorithm": identity["algorithm"],
            "workspace": identity["workspace"],
            "run_kind": identity["run_kind"],
            "completed": True,
        }
        changed = [
            name for name, value in expected_result_identity.items()
            if result.get(name) != value
        ]
        if changed:
            raise HPOBridgeError(
                "persisted HPO result identity changed: " + ", ".join(changed)
            )
        trials = result.get("trials")
        if not isinstance(trials, list) or not all(
            isinstance(item, Mapping) for item in trials
        ):
            raise HPOBridgeError("persisted HPO result trials are malformed")
        if len(trials) > int(identity["maximum_trials"]):
            raise HPOBridgeError("persisted HPO result exceeds its trial bound")
        if result_exists:
            mirror = self._read_state_json(
                result_path, description="persisted HPO result mirror"
            )
            if canonical_json(mirror) != canonical_json(result):
                raise HPOBridgeError(
                    "persisted HPO result mirror differs from authenticated receipt"
                )
        else:
            self._atomic_write_state_json(
                result_path, result, description="HPO result mirror"
            )
        return result

    def _persist_authenticated_hpo_result(
        self,
        result_path: Path,
        result: HPORunResult,
        *,
        bundle: RecipeBundle,
        identity: Mapping[str, Any],
    ) -> None:
        result_payload = result.to_dict()
        receipt_path = self._hpo_result_receipt_path(result_path)
        if receipt_path.exists() or receipt_path.is_symlink():
            previous = self._load_authenticated_hpo_result(
                result_path, bundle=bundle, identity=identity
            )
            if previous is None or canonical_json(previous) != canonical_json(result_payload):
                raise HPOBridgeError("authenticated HPO result changed after commit")
            return
        if result_path.exists() or result_path.is_symlink():
            raise HPOBridgeError(
                "HPO result mirror exists without an authenticated receipt"
            )
        key = _controller_authentication_key(bundle, create=True)
        assert key is not None
        unsigned = {
            "version": 2,
            "state_kind": "HPO result",
            "identity": dict(identity),
            "result_hash": canonical_hash(result_payload),
            "result": result_payload,
        }
        self._atomic_write_state_json(
            receipt_path,
            self._authenticated_envelope(unsigned, key),
            description="HPO result receipt",
        )
        # Keep result publication as a distinct, injectable crash seam.  The
        # authenticated receipt and caller's durable accounting are already
        # committed, so restart can reconstruct this non-authoritative mirror.
        self._write_result(result_path, result)

    @staticmethod
    def _restore_hpo_result(
        payload: Mapping[str, Any],
        *,
        primary_metric: str,
        direction: MetricDirection,
        trial_selector: Callable[
            [tuple[Mapping[str, Any], ...]], Mapping[str, Any]
        ] | None,
    ) -> HPORunResult:
        """Construct the typed terminal result after receipt authentication."""
        try:
            trials = payload["trials"]
            best_metrics = payload["best_metrics"]
            best_config = payload["best_config"]
            if not isinstance(trials, list) or not all(
                isinstance(item, Mapping) for item in trials
            ):
                raise TypeError("trials must be a list of objects")
            if not isinstance(best_metrics, Mapping) or not isinstance(
                best_config, Mapping
            ):
                raise TypeError("best metrics and config must be objects")
            if type(payload["completed"]) is not bool:  # noqa: E721
                raise TypeError("completed must be boolean")
            if (
                isinstance(payload["sufficiently_faithful_runs"], bool)
                or not isinstance(payload["sufficiently_faithful_runs"], int)
                or payload["sufficiently_faithful_runs"] < 0
            ):
                raise TypeError("faithful-run count must be a non-negative integer")
            result = HPORunResult(
                recipe_id=payload["recipe_id"],
                algorithm=payload["algorithm"],
                workspace=payload["workspace"],
                run_kind=payload["run_kind"],
                trials=tuple(dict(item) for item in trials),
                best_metrics=dict(best_metrics),
                best_config=dict(best_config),
                best_rec_id=payload["best_rec_id"],
                completed=payload["completed"],
                sufficiently_faithful_runs=payload["sufficiently_faithful_runs"],
                state_fingerprint=payload["state_fingerprint"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise HPOBridgeError("authenticated HPO result is malformed") from exc
        if not result.completed:
            raise HPOBridgeError("authenticated HPO result is not terminal")
        if (
            not isinstance(result.state_fingerprint, str)
            or len(result.state_fingerprint) != 64
            or any(
                character not in "0123456789abcdef"
                for character in result.state_fingerprint
            )
        ):
            raise HPOBridgeError("authenticated HPO result state fingerprint is invalid")
        for trial in result.trials:
            if trial.get("checkpoint_best") is not None or trial.get(
                "checkpoint_latest"
            ) is not None:
                authenticate_hpo_trial_checkpoints(trial)
        faithful = tuple(sorted(
            (
                trial for trial in result.trials
                if trial.get("faithful") is True
                and trial.get("status") == "success"
                and isinstance(trial.get("metrics"), Mapping)
                and primary_metric in trial["metrics"]
                and not isinstance(trial["metrics"][primary_metric], bool)
                and isinstance(trial["metrics"][primary_metric], (int, float))
                and math.isfinite(float(trial["metrics"][primary_metric]))
            ),
            key=lambda trial: (
                int(trial["rec_id"]),
                int(trial.get("checkpoint_window", 0)),
                str(trial.get("execution_id", "")),
            ),
        ))
        expected_best: Mapping[str, Any] | None = None
        if faithful:
            if trial_selector is None:
                choose = max if direction == MetricDirection.MAXIMIZE else min
                expected_best = choose(
                    faithful,
                    key=lambda trial: float(trial["metrics"][primary_metric]),
                )
            else:
                no_eligible_trial = False
                try:
                    selected = trial_selector(faithful)
                except NoEligibleHPOTrialError:
                    no_eligible_trial = True
                except Exception as exc:
                    raise HPOBridgeError(
                        f"Discovery objective policy could not reselect a cached "
                        f"HPO trial: {exc}"
                    ) from exc
                if not no_eligible_trial:
                    matches = [
                        trial for trial in faithful
                        if canonical_hash(trial) == canonical_hash(selected)
                    ]
                    if len(matches) != 1:
                        raise HPOBridgeError(
                            "Discovery objective policy returned a trial outside the "
                            "authenticated faithful candidate set"
                        )
                    expected_best = matches[0]
        expected_metrics = (
            {} if expected_best is None else dict(expected_best["metrics"])
        )
        expected_config = (
            {} if expected_best is None else _deep_copy(expected_best["configuration"])
        )
        expected_id = None if expected_best is None else int(expected_best["rec_id"])
        if (
            canonical_json(result.best_metrics) != canonical_json(expected_metrics)
            or canonical_json(result.best_config) != canonical_json(expected_config)
            or result.best_rec_id != expected_id
            or result.sufficiently_faithful_runs != len(faithful)
        ):
            raise HPOBridgeError(
                "authenticated HPO result disagrees with the current selection policy"
            )
        return result

    def _validate_restored_hpo_state(
        self,
        automl: Any,
        bundle: RecipeBundle,
        *,
        run_kind: str,
        primary_metric: str,
        trials: Sequence[Mapping[str, Any]],
        pending: Mapping[str, Any] | None,
        issued_queue: Sequence[Mapping[str, Any]],
    ) -> None:
        """Reconcile signed bridge state with the optimizer's durable history.

        HMAC authentication prevents a trainer from forging journal bytes, but
        this independent reconciliation also catches deletion, rollback, a
        missing optimizer database, and report-before-journal crash windows.
        """
        # pylint: disable=too-many-boolean-expressions
        history = {int(item.id): item for item in automl.get_history()}
        completed_fields = {
            "rec_id", "execution_id", "checkpoint_window",
            "resume_from_job_id", "resume_from_epoch", "resume_from_step",
            "early_stop_epoch", "fidelity", "configuration", "recommendation",
            "status", "failure_reason", "metrics", "slice_metrics",
            "learning_curve", "resource_usage", "resource_provenance",
            "execution_evidence", "checkpoint_best", "checkpoint_latest",
            "checkpoint_best_identity", "checkpoint_latest_identity", "faithful",
            "started_at", "completed_at",
        }
        seen_executions: set[tuple[int, int, str]] = set()
        completed_by_window: dict[tuple[int, int], Mapping[str, Any]] = {}

        def validate_specs_and_config(
            record: Mapping[str, Any], *, label: str
        ) -> tuple[TrialExecutionContext, Any]:
            try:
                context = TrialExecutionContext.from_dict(record["context"])
                specs = record["recommendation"]
                config = record["configuration"]
            except (KeyError, TypeError, ValueError) as exc:
                raise HPOBridgeError(f"persisted {label} identity is malformed") from exc
            if context.phase != run_kind:
                raise HPOBridgeError(f"persisted {label} belongs to another run")
            if not isinstance(specs, Mapping) or not isinstance(config, Mapping):
                raise HPOBridgeError(f"persisted {label} config is malformed")
            recommendation = history.get(context.rec_id)
            if recommendation is None:
                raise HPOBridgeError(
                    f"persisted {label} is absent from optimizer history"
                )
            current_window = int(
                getattr(recommendation, "checkpoint_window", 0) or 0
            )
            if current_window != context.checkpoint_window:
                raise HPOBridgeError(
                    f"persisted {label} decision window changed in optimizer history"
                )
            if canonical_hash(recommendation.specs) != canonical_hash(specs):
                raise HPOBridgeError(
                    f"persisted {label} recommendation changed in optimizer history"
                )
            expected_config = materialize_recipe_recommendation(
                bundle, recommendation.specs
            )
            if canonical_hash(expected_config) != canonical_hash(config):
                raise HPOBridgeError(f"persisted {label} configuration changed")
            return context, recommendation

        for index, trial in enumerate(trials):
            if set(trial) != completed_fields:
                raise HPOBridgeError(
                    f"persisted completed trial {index} has an invalid schema"
                )
            try:
                rec_id = trial["rec_id"]
                checkpoint_window = trial["checkpoint_window"]
                execution_id = trial["execution_id"]
                if (
                    isinstance(rec_id, bool)
                    or not isinstance(rec_id, int)
                    or rec_id < 0
                    or isinstance(checkpoint_window, bool)
                    or not isinstance(checkpoint_window, int)
                    or checkpoint_window < 0
                    or not isinstance(execution_id, str)
                    or not execution_id
                    or type(trial["faithful"]) is not bool  # noqa: E721
                ):
                    raise TypeError("invalid completed execution identity")
                specs = trial["recommendation"]
                config = trial["configuration"]
                if not isinstance(specs, Mapping) or not isinstance(config, Mapping):
                    raise TypeError("completed config is not an object")
                outcome = _trial_outcome_from_dict(trial)
            except (KeyError, TypeError, ValueError) as exc:
                raise HPOBridgeError(
                    f"persisted completed trial {index} is malformed"
                ) from exc
            execution_key = (rec_id, checkpoint_window, execution_id)
            if execution_key in seen_executions:
                raise HPOBridgeError("persisted completed trial identity is duplicated")
            seen_executions.add(execution_key)
            if canonical_hash(materialize_recipe_recommendation(bundle, specs)) != canonical_hash(
                config
            ):
                raise HPOBridgeError(
                    f"persisted completed trial {index} configuration changed"
                )
            if rec_id not in history:
                raise HPOBridgeError(
                    f"persisted completed trial {index} is absent from optimizer history"
                )
            decision_key = (rec_id, checkpoint_window)
            if decision_key in completed_by_window:
                raise HPOBridgeError(
                    "persisted completed optimizer decision window is duplicated"
                )
            completed_by_window[decision_key] = trial
            if outcome.status == "success" and primary_metric not in outcome.metrics:
                raise HPOBridgeError(
                    f"persisted completed trial {index} omits the primary metric"
                )
            self._assert_selection_safe_outcome(
                outcome, label=f"persisted completed trial {index}"
            )
            if outcome.checkpoint_best is not None or outcome.checkpoint_latest is not None:
                authenticate_hpo_trial_checkpoints(trial)

        active_by_window: dict[
            tuple[int, int], tuple[str, Mapping[str, Any], TrialOutcome | None]
        ] = {}
        persisted_active: list[tuple[str, Mapping[str, Any]]] = []
        if pending is not None:
            persisted_active.append(("pending trial", pending))
        persisted_active.extend(
            (f"issued recommendation {index}", item)
            for index, item in enumerate(issued_queue)
        )
        for label, record in persisted_active:
            context, recommendation = validate_specs_and_config(record, label=label)
            decision_key = (context.rec_id, context.checkpoint_window)
            execution_key = (
                context.rec_id, context.checkpoint_window, context.execution_id
            )
            if execution_key in seen_executions:
                raise HPOBridgeError(
                    "persisted optimizer execution is both completed and active"
                )
            if decision_key in active_by_window:
                raise HPOBridgeError(
                    "persisted active optimizer decision window is duplicated"
                )
            seen_executions.add(execution_key)
            terminal_status = getattr(recommendation, "status", "pending") in {
                "success", "done", "failure", "error",
            }
            outcome_payload = record.get("outcome")
            outcome: TrialOutcome | None = None
            if outcome_payload is None:
                if terminal_status:
                    raise HPOBridgeError(
                        f"persisted {label} lacks the optimizer's terminal outcome"
                    )
            else:
                if label != "pending trial" or not isinstance(outcome_payload, Mapping):
                    raise HPOBridgeError(f"persisted {label} outcome is malformed")
                try:
                    outcome = _trial_outcome_from_dict(outcome_payload)
                except (TypeError, ValueError) as exc:
                    raise HPOBridgeError(
                        "persisted pending trial outcome is malformed"
                    ) from exc
                self._assert_selection_safe_outcome(
                    outcome, label="persisted pending trial"
                )
                reported = record.get("automl_reported")
                if reported not in {None, False, True}:
                    raise HPOBridgeError(
                        "persisted pending report marker is malformed"
                    )
                lifecycle_reconciled = record.get("lifecycle_reconciled")
                if lifecycle_reconciled not in {None, False, True}:
                    raise HPOBridgeError(
                        "persisted pending lifecycle marker is malformed"
                    )
                if reported is True and not terminal_status:
                    raise HPOBridgeError(
                        "persisted pending trial claims an optimizer report that is absent"
                    )
                if terminal_status:
                    self._validate_trial_against_recommendation(
                        outcome, recommendation, primary_metric, label=label
                    )
                    job_id = getattr(recommendation, "job_id", None)
                    if job_id is not None and job_id != context.execution_id:
                        raise HPOBridgeError(
                            f"persisted {label} execution changed in optimizer history"
                        )
            active_by_window[decision_key] = (label, record, outcome)

        orphaned_terminal: list[tuple[int, int]] = []
        for rec_id, recommendation in history.items():
            current_window = int(
                getattr(recommendation, "checkpoint_window", 0) or 0
            )
            decision_key = (rec_id, current_window)
            terminal = getattr(recommendation, "status", "pending") in {
                "success", "done", "failure", "error",
            }
            completed = completed_by_window.get(decision_key)
            active = active_by_window.get(decision_key)
            if completed is not None and active is not None:
                raise HPOBridgeError(
                    "optimizer decision window is both completed and active"
                )
            if completed is not None:
                if canonical_hash(recommendation.specs) != canonical_hash(
                    completed["recommendation"]
                ):
                    raise HPOBridgeError(
                        "persisted current recommendation changed in optimizer history"
                    )
                expected_config = materialize_recipe_recommendation(
                    bundle, recommendation.specs
                )
                if canonical_hash(expected_config) != canonical_hash(
                    completed["configuration"]
                ):
                    raise HPOBridgeError(
                        "persisted current configuration changed in optimizer history"
                    )
                outcome = _trial_outcome_from_dict(completed)
                self._validate_trial_against_recommendation(
                    outcome,
                    recommendation,
                    primary_metric,
                    label="completed trial",
                )
                job_id = getattr(recommendation, "job_id", None)
                if job_id is not None and job_id != completed["execution_id"]:
                    raise HPOBridgeError(
                        "persisted completed execution changed in optimizer history"
                    )
            elif terminal:
                if active is None or active[2] is None:
                    orphaned_terminal.append(decision_key)
                else:
                    self._validate_trial_against_recommendation(
                        active[2],
                        recommendation,
                        primary_metric,
                        label=active[0],
                    )
        if orphaned_terminal:
            raise HPOBridgeError(
                "optimizer history contains completed work absent from the "
                f"authenticated journal: {orphaned_terminal}"
            )

    def _assert_selection_safe_outcome(
        self, outcome: TrialOutcome, *, label: str
    ) -> None:
        payload = _trial_outcome_to_dict(outcome)
        if contains_pre_final_test_measurement(payload):
            raise HPOBridgeError(
                f"{label} contains final-test-derived fields"
            )
        if contains_high_confidence_credential(payload):
            raise HPOBridgeError(
                f"{label} contains high-confidence credential material"
            )
        self.validate_exploration_outcome(outcome, self.problem)

    @staticmethod
    def validate_exploration_outcome(outcome: TrialOutcome, problem: ProblemSpec) -> None:
        """Authenticate complete multi-split metrics before optimizer ingestion."""
        policy = problem.validation_policy
        if set(outcome.split_metrics) - set(policy.exploration_split_names):
            raise HPOBridgeError("trial includes observations outside the declared exploration splits")
        if len(policy.exploration_split_names) <= 1 or outcome.status != "success":
            return
        if set(outcome.split_metrics) != set(policy.exploration_split_names):
            raise HPOBridgeError("trial lacks every declared exploration split observation")
        try:
            expected = aggregate_exploration_metrics(
                outcome.split_metrics, (problem.primary_metric, *problem.secondary_metrics),
                policy.exploration_aggregation,
            )
        except ValueError as exc:
            raise HPOBridgeError(str(exc)) from exc
        if dict(outcome.metrics) != expected:
            raise HPOBridgeError("trial metrics disagree with immutable exploration aggregation")

    @staticmethod
    def _validate_trial_against_recommendation(
        outcome: TrialOutcome,
        recommendation: Any,
        primary_metric: str,
        *,
        label: str,
    ) -> None:
        status = getattr(recommendation, "status", "pending")
        if outcome.status == "success":
            if status not in {"success", "done"}:
                raise HPOBridgeError(
                    f"persisted {label} status disagrees with optimizer history"
                )
            if primary_metric not in outcome.metrics:
                raise HPOBridgeError(f"persisted {label} omits the primary metric")
            objective_values = getattr(recommendation, "objective_values", {})
            if isinstance(objective_values, Mapping) and objective_values:
                for name, observed in objective_values.items():
                    if name not in outcome.metrics or (
                        isinstance(observed, bool)
                        or not isinstance(observed, (int, float))
                        or not math.isfinite(float(observed))
                        or float(observed) != float(outcome.metrics[name])
                    ):
                        raise HPOBridgeError(
                            f"persisted {label} objective {name!r} disagrees "
                            "with optimizer history"
                        )
            else:
                observed = (
                    recommendation.primary_metric_value()
                    if callable(
                        getattr(recommendation, "primary_metric_value", None)
                    )
                    else getattr(recommendation, "result", None)
                )
                if (
                    isinstance(observed, bool)
                    or not isinstance(observed, (int, float))
                    or not math.isfinite(float(observed))
                    or float(observed) != float(outcome.metrics[primary_metric])
                ):
                    raise HPOBridgeError(
                        f"persisted {label} metric disagrees with optimizer history"
                    )
        elif status not in {"failure", "error"}:
            raise HPOBridgeError(
                f"persisted {label} status disagrees with optimizer history"
            )

    def _run(
        self,
        bundle: RecipeBundle,
        evaluator: TrialEvaluator,
        *,
        run_kind: str,
        maximum_trials: int,
        algorithm: str | None,
        faithful_trial_index: int,
        resume: bool,
        optimizer_context: InnerOptimizerContext,
        trial_lifecycle: TrialLifecycle | None,
        trial_selector: Callable[[tuple[Mapping[str, Any], ...]], Mapping[str, Any]] | None,
        initial_recommendation: Mapping[str, Any] | None = None,
    ) -> HPORunResult:
        # pylint: disable=too-many-boolean-expressions
        try:
            authenticate_dependency_environment(bundle)
        except DependencyResolutionError as exc:
            raise HPOBridgeError(
                f"recipe dependency environment failed authentication: {exc}"
            ) from exc
        primary = self.problem.primary_metric
        if primary is None:
            raise HPOBridgeError("problem has no primary metric")
        if not bundle.recipe_search_space:
            raise HPOBridgeError("recipe has no recipe-specific micro/full-HPO search space")
        selected = (
            self.selector.validate_explicit(algorithm)
            if algorithm else self.selector.select(bundle.recipe_search_space, optimizer_context)
        )
        if (
            initial_recommendation is not None
            and run_kind == "micro_hpo"
            and selected not in {"bayesian", "bfbo"}
        ):
            # Screening starts at the designed point only where the sampler
            # can start at a given point; any other optimizer keeps its own
            # first draw.
            initial_recommendation = None
        if initial_recommendation is not None:
            if run_kind not in {"full_hpo", "micro_hpo"} or selected not in {"bayesian", "bfbo"}:
                raise HPOBridgeError("an initial recommendation requires Bayesian/BFBO HPO")
            if set(initial_recommendation) != {
                parameter.name for parameter in bundle.recipe_search_space
            }:
                raise HPOBridgeError("screening initializer must match this recipe's search space")
            materialize_recipe_recommendation(bundle, initial_recommendation)
        promotion_algorithms = InnerOptimizerSelector.PROMOTION_ALGORITHMS
        fidelity_parameter = getattr(evaluator, "fidelity_parameter", None)
        fidelity_search = next((
            parameter
            for parameter in bundle.recipe_search_space
            if parameter.name == fidelity_parameter
        ), None)
        if fidelity_search is not None and selected not in promotion_algorithms:
            raise HPOBridgeError(
                f"single-fidelity optimizer {selected!r} cannot search the "
                f"adapter-declared fidelity path {fidelity_parameter!r}; keep "
                "the resolved full horizon fixed or choose a compatible "
                "promotion optimizer"
            )
        if fidelity_search is not None and fidelity_search.log_scale:
            raise HPOBridgeError(
                "adapter-declared fidelity parameters cannot use a log-scale "
                "latent domain"
            )
        if selected in self.LLM_BACKED_OPTIMIZERS and (
            trial_lifecycle is None
            or not callable(getattr(trial_lifecycle, "before_llm_attempt", None))
            or not callable(getattr(trial_lifecycle, "after_llm_attempt", None))
            or not callable(getattr(trial_lifecycle, "replay_llm_response", None))
            or not callable(
                getattr(trial_lifecycle, "acknowledge_llm_responses", None)
            )
        ):
            raise HPOBridgeError(
                f"Discovery inner optimizer {selected!r} requires a durable "
                "per-physical-attempt LLM budget lifecycle; no model call or "
                "transport retry is permitted without one"
            )
        from tao_automl import AutoML

        unsafe_shape_parameters = tuple(sorted(
            parameter.name
            for parameter in bundle.recipe_search_space
            if parameter.checkpoint_shape_effect != CheckpointShapeEffect.PRESERVES
        ))
        if selected in promotion_algorithms and (
            unsafe_shape_parameters
            or bundle.checkpoint_shape_effect == CheckpointShapeEffect.UNKNOWN
            or not optimizer_context.checkpoint_shape_compatible
            or not optimizer_context.meaningful_fidelity
        ):
            detail = (
                f"; unsafe parameters={list(unsafe_shape_parameters)}"
                if unsafe_shape_parameters else ""
            )
            raise HPOBridgeError(
                f"optimizer {selected!r} reuses checkpoints across fidelities, but "
                "meaningful fidelity and checkpoint shape compatibility are not "
                "explicitly proven"
                + detail
            )
        execution_aware = callable(getattr(evaluator, "evaluate_recommendation", None))
        if selected in promotion_algorithms and not execution_aware:
            raise HPOBridgeError(
                f"optimizer {selected!r} requires a promotion-aware trial evaluator"
            )
        full_fidelity: int | None = None
        if selected in promotion_algorithms:
            if not isinstance(fidelity_parameter, str) or not fidelity_parameter:
                raise HPOBridgeError(
                    f"optimizer {selected!r} requires an adapter-declared trainer "
                    "fidelity config path"
                )
            configured_fidelity = _get_dotted(
                bundle.resolved_base_config, fidelity_parameter
            )
            if (
                isinstance(configured_fidelity, bool)
                or not isinstance(configured_fidelity, int)
                or configured_fidelity <= 0
            ):
                raise HPOBridgeError(
                    "adapter-declared full fidelity must resolve to a positive "
                    f"integer at {fidelity_parameter!r}"
                )
            full_fidelity = configured_fidelity
        schema = build_external_search_schema(bundle)
        workspace = self._prepare_state_directory(
            *self.state_components(bundle.recipe_id, run_kind, selected)
        )
        session_id = self._optimizer_session_id(
            bundle,
            run_kind=run_kind,
            algorithm=selected,
        )
        result_path = workspace / "discovery_hpo_result.json"
        journal_path = workspace / "discovery_trial_journal.json"
        run_identity = self._hpo_run_identity(
            bundle,
            workspace=workspace,
            run_kind=run_kind,
            algorithm=selected,
            maximum_trials=maximum_trials,
            faithful_trial_index=faithful_trial_index,
            optimizer_context=optimizer_context,
            search_schema=schema,
            fidelity_parameter=fidelity_parameter,
            optimizer_session_id=session_id,
            initial_recommendation=initial_recommendation,
        )
        if not resume:
            existing_state = (
                result_path,
                self._hpo_result_receipt_path(result_path),
                journal_path,
                workspace / ".automl",
            )
            if any(path.exists() or path.is_symlink() for path in existing_state):
                raise HPOBridgeError(
                    "HPO workspace already contains durable state; use resume=True "
                    "instead of replaying physical work"
                )
        previous_trials: list[dict[str, Any]] = []
        pending_trial: dict[str, Any] | None = None
        issued_queue: list[dict[str, Any]] = []
        previous = (
            self._load_authenticated_hpo_result(
                result_path, bundle=bundle, identity=run_identity
            )
            if resume else None
        )
        if previous is not None:
            # The engine completion hook committed durable accounting before
            # this receipt was published.  The authenticated terminal payload
            # is therefore authoritative and avoids consulting mutable or
            # already-pruned optimizer state during idempotent resume.
            return self._restore_hpo_result(
                previous,
                primary_metric=primary.name,
                direction=primary.direction,
                trial_selector=trial_selector,
            )
        if resume:
            journal = self._load_trial_journal(
                journal_path, bundle=bundle, identity=run_identity
            )
            if journal is not None:
                previous_trials = [dict(item) for item in journal.get("trials", ())]
                if journal.get("pending") is not None:
                    if not isinstance(journal["pending"], Mapping):
                        raise HPOBridgeError("persisted pending trial is malformed")
                    pending_trial = dict(journal["pending"])
                raw_queue = journal.get("issued_queue", ())
                if not isinstance(raw_queue, list) or not all(
                    isinstance(item, Mapping) for item in raw_queue
                ):
                    raise HPOBridgeError(
                        "persisted issued recommendation queue is malformed"
                    )
                issued_queue = [dict(item) for item in raw_queue]
            self._validate_optimizer_state_namespace(
                workspace,
                expected_session_id=session_id,
                require_controller_state=bool(
                    previous_trials or pending_trial is not None or issued_queue
                ),
            )
        names = [parameter.name for parameter in bundle.recipe_search_space]
        settings: dict[str, Any] = {
            "algorithm": selected,
            "metric": primary.name,
            "direction": primary.direction.value,
            "automl_max_recommendations": maximum_trials,
            "automl_max_experiments": maximum_trials,
            "automl_max_trials": maximum_trials,
            "session_id": session_id,
            "experiment_id": session_id,
            "automl_delete_intermediate_ckpt": False,
            "automl_require_exact_rng_resume": True,
        }
        if initial_recommendation is not None:
            settings["automl_initial_recommendation"] = _deep_copy(initial_recommendation)
            if run_kind == "micro_hpo":
                # A stated configuration, never measured: the sampler issues
                # it as stated or draws, and never fails the run for it.
                settings["automl_initial_recommendation_optional"] = True
        if selected in promotion_algorithms:
            settings["automl_fidelity_parameter"] = fidelity_parameter
        faithful_target: float | None = None
        # Existing multi-fidelity/population algorithms require bounded
        # algorithm-specific controls. These do not change trainer technique.
        if selected in {"hyperband", "bohb", "dehb", "hyperband_es"}:
            maximum_fidelity, epoch_multiplier, _, reduction_factor = (
                self._bounded_successive_halving_schedule(
                    int(full_fidelity), maximum_trials
                )
            )
            faithful_target = float(full_fidelity)
            settings.update({
                "automl_max_epochs": maximum_fidelity,
                "automl_reduction_factor": reduction_factor,
                "epoch_multiplier": epoch_multiplier,
            })
        if selected == "asha":
            maximum_fidelity, epoch_multiplier, _, reduction_factor = (
                self._bounded_successive_halving_schedule(
                    int(full_fidelity), maximum_trials
                )
            )
            rung_count = 1
            remaining_fidelity = maximum_fidelity
            while remaining_fidelity > 1:
                remaining_fidelity //= reduction_factor
                rung_count += 1
            configuration_limit = max(1, maximum_trials // rung_count)
            faithful_target = float(full_fidelity)
            settings.update({
                "automl_max_epochs": maximum_fidelity,
                "automl_reduction_factor": reduction_factor,
                "epoch_multiplier": epoch_multiplier,
                "automl_max_concurrent": min(
                    configuration_limit, max(1, optimizer_context.available_parallelism)
                ),
                "automl_max_trials": configuration_limit,
                "automl_min_top_configs": 1,
            })
        if selected == "pbt":
            if maximum_trials < 2:
                raise HPOBridgeError("PBT requires at least two physical executions")
            population_size = min(
                maximum_trials, max(2, optimizer_context.available_parallelism)
            )
            maximum_generations = max(1, maximum_trials // population_size)
            generations = max(
                generation
                for generation in range(1, maximum_generations + 1)
                if int(full_fidelity) % generation == 0
            )
            evaluation_interval = int(full_fidelity) // generations
            faithful_target = float(full_fidelity)
            settings.update({
                "automl_population_size": population_size,
                "automl_max_generations": generations,
                "automl_eval_interval": evaluation_interval,
            })

        from .recipe_execution import IsolatedOptimizer
        # A resumed Discovery wave can include a recipe whose optimizer has
        # never started (also true for the first parallel wave). The namespace
        # validation above rejects missing state if the journal records work.
        # Do not ask AutoML's strict resume API to invent a missing controller.
        # A partial existing .automl tree still takes the strict recovery path.
        optimizer_resume = resume and (workspace / ".automl").exists()
        automl = IsolatedOptimizer(
            AutoML,
            workspace=str(workspace),
            network=f"discovery_{bundle.recipe_id.replace('-', '_')}",
            train_specs=_deep_copy(schema["default"]),
            settings=settings,
            automl_hyperparameters=names,
            search_schema=schema,
            resume=optimizer_resume,
            llm_attempt_lifecycle=trial_lifecycle,
        )
        if optimizer_resume:
            self._validate_restored_hpo_state(
                automl,
                bundle,
                run_kind=run_kind,
                primary_metric=primary.name,
                trials=previous_trials,
                pending=pending_trial,
                issued_queue=issued_queue,
            )
        trials: list[dict[str, Any]] = previous_trials
        idle_cycles = 0
        completed_count = len(previous_trials)
        # Give each optimizer/run kind its own output namespace.  Reusing a
        # recipe-level ``trial-000000`` directory would otherwise make full
        # HPO silently consume a micro-HPO result with the same recommendation
        # id.
        execution_bundle = replace(
            bundle,
            output_root=str(workspace / "trial-outputs"),
            content_hash="",
        )

        def acknowledge_llm_responses() -> None:
            """Commit response adoption only after AutoML saved its state."""
            if selected not in self.LLM_BACKED_OPTIMIZERS:
                return
            acknowledge = getattr(
                trial_lifecycle, "acknowledge_llm_responses", None
            )
            try:
                acknowledge()
            except Exception as exc:
                raise RetryableLLMControlPlaneError(
                    "AutoML state is durable, but LLM response adoption "
                    "persistence failed; resume the optimizer"
                ) from exc

        def execute_recommendation(
            recommendation,
            config: Mapping[str, Any],
            context: TrialExecutionContext,
            started_at: str,
            persisted_pending: Mapping[str, Any] | None = None,
        ) -> None:
            nonlocal completed_count, issued_queue
            recommendation.assign_job_id(context.execution_id)
            pending = dict(persisted_pending or {})
            pending.update({
                "context": context.to_dict(),
                "configuration": _deep_copy(config),
                "recommendation": dict(recommendation.specs),
                "started_at": started_at,
            })
            if persisted_pending is None:
                if not issued_queue or canonical_hash(
                    issued_queue[0].get("context")
                ) != canonical_hash(context.to_dict()):
                    raise HPOBridgeError(
                        "issued recommendation queue disagrees with the next execution"
                    )
                issued_queue = issued_queue[1:]
            self._write_trial_journal(
                journal_path,
                bundle,
                run_identity,
                trials,
                pending=pending,
                issued_queue=issued_queue,
            )
            lifecycle_id = self._lifecycle_rec_id(context)
            outcome_was_persisted = "outcome" in pending
            if trial_lifecycle is not None and not outcome_was_persisted:
                logical_attempt_id = trial_lifecycle.before_trial(
                    execution_bundle, lifecycle_id, context.faithful
                )
                if logical_attempt_id is not None:
                    if not isinstance(logical_attempt_id, str):
                        raise HPOBridgeError(
                            "trial lifecycle returned a non-string logical attempt ID"
                        )
                    context = replace(
                        context, logical_attempt_id=logical_attempt_id
                    )
                    pending["context"] = context.to_dict()
                    # Persist the allocation-bound identity before the
                    # evaluator can launch either training or evaluation.
                    self._write_trial_journal(
                        journal_path,
                        bundle,
                        run_identity,
                        trials,
                        pending=pending,
                        issued_queue=issued_queue,
                    )
            if outcome_was_persisted:
                if not isinstance(pending["outcome"], Mapping):
                    raise HPOBridgeError("persisted pending trial outcome is malformed")
                outcome = _trial_outcome_from_dict(pending["outcome"])
            else:
                try:
                    outcome = self._invoke_evaluator(
                        evaluator, execution_bundle, config, context
                    )
                except (RetryableTrialError, ExecutionControlPlaneError):
                    # Leave both AutoML recommendation and journal pending.  The
                    # controller's orphan-budget reconciliation charges the
                    # interrupted allocation; resume re-enters this exact run.
                    raise
                except Exception as exc:  # Terminal evaluator/contract failure.
                    outcome = TrialOutcome(
                        metrics={},
                        status="failure",
                        failure_reason=f"{type(exc).__name__}: {exc}",
                    )
            if outcome.status == "success" and primary.name not in outcome.metrics:
                outcome = TrialOutcome(
                    metrics={},
                    status="failure",
                    failure_reason=(
                        f"trial evaluator omitted primary metric {primary.name!r}"
                    ),
                    resource_usage=outcome.resource_usage,
                    resource_provenance=outcome.resource_provenance,
                    execution_evidence=outcome.execution_evidence,
                    checkpoint_best=outcome.checkpoint_best,
                    checkpoint_latest=outcome.checkpoint_latest,
                    checkpoint_best_identity=outcome.checkpoint_best_identity,
                    checkpoint_latest_identity=outcome.checkpoint_latest_identity,
                    slice_metrics=outcome.slice_metrics,
                    learning_curve=outcome.learning_curve,
                )
            try:
                outcome = attest_trial_outcome_checkpoints(outcome)
            except HPOBridgeError as exc:
                # Checkpoint publication is part of the physical trial. Keep
                # the exact negative result and reconcile its resources rather
                # than stranding the lifecycle reservation or accepting an
                # unauthenticated path.
                outcome = TrialOutcome(
                    metrics={},
                    status="failure",
                    failure_reason=f"checkpoint attestation failed: {exc}",
                    resource_usage=outcome.resource_usage,
                    resource_provenance=outcome.resource_provenance,
                    execution_evidence=outcome.execution_evidence,
                    slice_metrics=outcome.slice_metrics,
                    learning_curve=outcome.learning_curve,
                )
            try:
                self._assert_selection_safe_outcome(
                    outcome, label="trial evaluator outcome"
                )
            except HPOBridgeError as exc:
                # Never journal or report selection-tainted values.  Preserve
                # only numeric cost accounting and retain a terminal negative
                # result so the physical attempt cannot disappear or be
                # retried for free.
                outcome = TrialOutcome(
                    metrics={},
                    status="failure",
                    failure_reason=(
                        "trial outcome rejected by the pre-selection leakage "
                        f"and metric-contract firewall: {exc}"
                    ),
                    resource_usage=outcome.resource_usage,
                )
            pending["outcome"] = _trial_outcome_to_dict(outcome)
            pending["evaluation_completed_at"] = dt.datetime.now(
                dt.timezone.utc
            ).isoformat()
            self._write_trial_journal(
                journal_path,
                bundle,
                run_identity,
                trials,
                pending=pending,
                issued_queue=issued_queue,
            )
            if (
                trial_lifecycle is not None
                and pending.get("lifecycle_reconciled") is not True
            ):
                trial_lifecycle.after_trial(
                    execution_bundle, lifecycle_id, context.faithful, outcome
                )
                pending["lifecycle_reconciled"] = True
                self._write_trial_journal(
                    journal_path,
                    bundle,
                    run_identity,
                    trials,
                    pending=pending,
                    issued_queue=issued_queue,
                )
            already_reported = getattr(recommendation, "status", "") in {
                "success", "failure", "done", "error",
            }
            if not already_reported:
                if outcome.status == "success":
                    reported: float | Mapping[str, float]
                    reported = (
                        float(outcome.metrics[primary.name])
                        if len(outcome.metrics) == 1 else dict(outcome.metrics)
                    )
                    automl.report_result(recommendation.id, reported, status="success")
                else:
                    # Existing controller records failure without feeding a fake
                    # value to the optimizer's successful observations.
                    automl.report_result(recommendation.id, 0.0, status="failure")
            elif (
                outcome.status == "success"
                and getattr(recommendation, "status", "") not in {"success", "done"}
            ) or (
                outcome.status == "failure"
                and getattr(recommendation, "status", "") not in {"failure", "error"}
            ):
                raise HPOBridgeError("pending trial outcome disagrees with AutoML state")
            pending["automl_reported"] = True
            self._write_trial_journal(
                journal_path,
                bundle,
                run_identity,
                trials,
                pending=pending,
                issued_queue=issued_queue,
            )
            completed = dt.datetime.now(dt.timezone.utc)
            trials.append({
                "rec_id": context.rec_id,
                "execution_id": context.execution_id,
                "checkpoint_window": context.checkpoint_window,
                "resume_from_job_id": context.resume_from_job_id,
                "resume_from_epoch": context.resume_from_epoch,
                "resume_from_step": context.resume_from_step,
                "early_stop_epoch": context.early_stop_epoch,
                "fidelity": dict(context.fidelity),
                "configuration": _deep_copy(config),
                "recommendation": dict(recommendation.specs),
                "status": outcome.status,
                "failure_reason": outcome.failure_reason,
                "metrics": dict(outcome.metrics),
                **({"split_metrics": {key: dict(value) for key, value in outcome.split_metrics.items()}}
                   if outcome.split_metrics else {}),
                "slice_metrics": {
                    key: dict(value) for key, value in outcome.slice_metrics.items()
                },
                "learning_curve": [dict(point) for point in outcome.learning_curve],
                "resource_usage": outcome.resource_usage.to_dict(),
                "resource_provenance": dict(outcome.resource_provenance),
                "execution_evidence": dict(outcome.execution_evidence),
                "checkpoint_best": outcome.checkpoint_best,
                "checkpoint_latest": outcome.checkpoint_latest,
                "checkpoint_best_identity": (
                    dict(outcome.checkpoint_best_identity)
                    if outcome.checkpoint_best_identity is not None else None
                ),
                "checkpoint_latest_identity": (
                    dict(outcome.checkpoint_latest_identity)
                    if outcome.checkpoint_latest_identity is not None else None
                ),
                "faithful": context.faithful,
                "started_at": started_at,
                "completed_at": completed.isoformat(),
            })
            self._write_trial_journal(
                journal_path,
                bundle,
                run_identity,
                trials,
                pending=None,
                issued_queue=issued_queue,
            )
            # ``previous_trials`` excludes the pending entry.  Finishing that
            # entry consumes one physical-execution slot even when AutoML was
            # already updated immediately before the prior process stopped.
            completed_count += 1

        def prepare_issued(
            recommendations: Sequence[Any], *, started_at: str
        ) -> list[dict[str, Any]]:
            prepared = []
            for recommendation in recommendations:
                # A single-fidelity optimizer evaluates every recommendation at
                # the recipe's resolved training horizon.  Treating only an
                # arbitrary index as faithful would make recipe-specific
                # micro-HPO discard the other tuned configurations.  Promotion
                # engines are marked from their *observed adapter-declared*
                # fidelity after all rungs complete below.
                faithful = selected not in promotion_algorithms
                config = materialize_recipe_recommendation(
                    bundle, recommendation.specs
                )
                context = self._execution_context(
                    recommendation,
                    run_kind,
                    faithful,
                    fidelity_parameter=fidelity_parameter,
                    execution_namespace=self.full_hpo_execution_namespace if run_kind == "full_hpo" else None,
                )
                if selected in promotion_algorithms and (
                    fidelity_parameter not in context.fidelity
                ):
                    raise HPOBridgeError(
                        f"optimizer {selected!r} issued a recommendation without an "
                        "observable trainer fidelity parameter"
                    )
                recommendation.assign_job_id(context.execution_id)
                prepared.append({
                    "context": context.to_dict(),
                    "configuration": _deep_copy(config),
                    "recommendation": dict(recommendation.specs),
                    "started_at": started_at,
                })
            return prepared

        def execute_persisted(
            persisted: Mapping[str, Any], *, is_pending: bool
        ) -> None:
            try:
                context = TrialExecutionContext.from_dict(persisted["context"])
                config = persisted["configuration"]
                recommendation_specs = persisted["recommendation"]
                started_at = str(persisted["started_at"])
            except (KeyError, TypeError, ValueError) as exc:
                raise HPOBridgeError(
                    f"persisted issued trial is invalid: {exc}"
                ) from exc
            if context.phase != run_kind or not isinstance(config, Mapping):
                raise HPOBridgeError("persisted issued trial belongs to another run")
            if selected in promotion_algorithms and (
                fidelity_parameter not in context.fidelity
            ):
                raise HPOBridgeError(
                    f"optimizer {selected!r} issued a recommendation without an "
                    "observable trainer fidelity parameter"
                )
            recommendation = next(
                (item for item in automl.get_history() if int(item.id) == context.rec_id),
                None,
            )
            if recommendation is None:
                raise HPOBridgeError(
                    "issued trial recommendation is absent from AutoML state"
                )
            if canonical_hash(recommendation.specs) != canonical_hash(recommendation_specs):
                raise HPOBridgeError("issued recommendation changed in AutoML state")
            expected_config = materialize_recipe_recommendation(
                bundle, recommendation.specs
            )
            if canonical_hash(expected_config) != canonical_hash(config):
                raise HPOBridgeError("issued trial configuration changed")
            execute_recommendation(
                recommendation, config, context, started_at,
                persisted_pending=persisted if is_pending else None,
            )

        if resume and pending_trial is None and not issued_queue:
            represented = {
                (int(item["rec_id"]), int(item.get("checkpoint_window", 0)))
                for item in trials
            }
            recoverable = [
                item for item in automl.get_history()
                if getattr(item, "status", "pending")
                not in {"success", "failure", "done", "error"}
                and (
                    int(item.id),
                    int(getattr(item, "checkpoint_window", 0) or 0),
                ) not in represented
            ]
            if recoverable:
                remaining = maximum_trials - completed_count
                if len(recoverable) > remaining:
                    raise HPOBridgeError(
                        "persisted optimizer has more pending recommendations than "
                        "the remaining physical-execution budget"
                    )
                issued_queue = prepare_issued(
                    recoverable,
                    started_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                )
                self._write_trial_journal(
                    journal_path,
                    bundle,
                    run_identity,
                    trials,
                    pending=None,
                    issued_queue=issued_queue,
                )

        if pending_trial is not None:
            execute_persisted(pending_trial, is_pending=True)
        while issued_queue:
            execute_persisted(issued_queue[0], is_pending=False)

        while not automl.is_complete():
            if completed_count >= maximum_trials:
                break
            try:
                recs = automl.next_recommendation()
            except LLMAttemptLifecycleError as exc:
                raise RetryableLLMControlPlaneError(
                    "the LLM budget control plane failed around a physical "
                    "request; resume the optimizer"
                ) from exc
            acknowledge_llm_responses()
            if not recs:
                idle_cycles += 1
                if idle_cycles > max(50, maximum_trials * 10):
                    raise HPOBridgeError(
                        f"existing optimizer {selected} made no progress for {idle_cycles} cycles"
                    )
                continue
            idle_cycles = 0
            remaining = maximum_trials - completed_count
            if len(recs) > remaining:
                raise HPOBridgeError(
                    f"optimizer {selected!r} requested {len(recs)} physical runs "
                    f"with only {remaining} execution slots remaining"
                )
            new_entries = prepare_issued(
                recs, started_at=dt.datetime.now(dt.timezone.utc).isoformat()
            )
            issued_queue.extend(new_entries)
            self._write_trial_journal(
                journal_path,
                bundle,
                run_identity,
                trials,
                pending=None,
                issued_queue=issued_queue,
            )
            while issued_queue:
                execute_persisted(issued_queue[0], is_pending=False)
        if not automl.is_complete():
            if completed_count < maximum_trials:
                raise HPOBridgeError(
                    f"optimizer {selected!r} stopped before completion with unused "
                    "physical-execution capacity"
                )
            # Some population/multi-fidelity brains advance their terminal
            # generation only on the next scheduling poll.  Permit exactly
            # one no-work poll at the cap; never execute or hide extra work.
            try:
                excess = automl.next_recommendation()
            except LLMAttemptLifecycleError as exc:
                raise RetryableLLMControlPlaneError(
                    "the LLM budget control plane failed around a physical "
                    "request; resume the optimizer"
                ) from exc
            acknowledge_llm_responses()
            if excess:
                raise HPOBridgeError(
                    f"optimizer {selected!r} requested work beyond the approved "
                    f"{maximum_trials} physical executions"
                )
            if not automl.is_complete():
                raise HPOBridgeError(
                    f"optimizer {selected!r} remained incomplete at the approved "
                    "physical-execution cap"
                )
        if selected in promotion_algorithms:
            self._mark_largest_fidelity_trials(
                trials,
                fidelity_parameter=str(fidelity_parameter),
                target_fidelity=faithful_target,
            )
            self._write_trial_journal(
                journal_path,
                bundle,
                run_identity,
                trials,
                pending=None,
                issued_queue=issued_queue,
            )
        automl.finish()
        for trial in trials:
            if trial.get("checkpoint_best") is not None or trial.get(
                "checkpoint_latest"
            ) is not None:
                authenticate_hpo_trial_checkpoints(trial)
        best_metrics: dict[str, float] = {}
        best_config: dict[str, Any] = {}
        best_id = None
        faithful_trials = sorted(
            (
                trial for trial in trials
                if trial.get("faithful")
                and trial.get("status") == "success"
                and isinstance(trial.get("metrics"), Mapping)
                and primary.name in trial["metrics"]
                and not isinstance(trial["metrics"][primary.name], bool)
                and isinstance(trial["metrics"][primary.name], (int, float))
                and math.isfinite(float(trial["metrics"][primary.name]))
            ),
            key=lambda trial: (
                int(trial["rec_id"]),
                int(trial.get("checkpoint_window", 0)),
                str(trial.get("execution_id", "")),
            ),
        )
        if faithful_trials:
            if trial_selector is None:
                choose = max if primary.direction == MetricDirection.MAXIMIZE else min
                best_trial = choose(
                    faithful_trials,
                    key=lambda trial: float(trial["metrics"][primary.name]),
                )
            else:
                no_eligible_trial = False
                try:
                    selected_trial = trial_selector(tuple(faithful_trials))
                except NoEligibleHPOTrialError:
                    no_eligible_trial = True
                except Exception as exc:
                    raise HPOBridgeError(
                        f"Discovery objective policy could not select an HPO trial: {exc}"
                    ) from exc
                best_trial = None
                if not no_eligible_trial:
                    matches = [
                        trial for trial in faithful_trials
                        if canonical_hash(trial) == canonical_hash(selected_trial)
                    ]
                    if len(matches) != 1:
                        raise HPOBridgeError(
                            "Discovery objective policy returned a trial outside the "
                            "faithful measured candidate set"
                        )
                    best_trial = matches[0]
            if best_trial is not None:
                best_metrics = dict(best_trial["metrics"])
                best_config = _deep_copy(best_trial["configuration"])
                best_id = int(best_trial["rec_id"])
        result = HPORunResult(
            recipe_id=bundle.recipe_id,
            algorithm=selected,
            workspace=str(workspace),
            run_kind=run_kind,
            trials=tuple(trials),
            best_metrics=best_metrics,
            best_config=best_config,
            best_rec_id=best_id,
            completed=automl.is_complete(),
            sufficiently_faithful_runs=sum(
                item["faithful"] and item["status"] == "success" for item in trials
            ),
            state_fingerprint=canonical_hash({
                "algorithm_state": automl.get_algorithm_state(),
                "status": automl.get_status(),
            }),
        )
        after_run = getattr(trial_lifecycle, "after_run", None)
        if callable(after_run):
            # Budget/resource accounting must become durable before the
            # terminal cache is published.  A takeover may then authenticate
            # and reconstruct a missing file from that durable completion
            # record, while a visible result file can never outrun accounting.
            after_run(bundle, result)
        self._persist_authenticated_hpo_result(
            result_path,
            result,
            bundle=bundle,
            identity=run_identity,
        )
        return result

    @staticmethod
    def _write_result(path: Path, result: HPORunResult) -> None:
        try:
            serialized = json.dumps(
                result.to_dict(), indent=2, sort_keys=True, allow_nan=False,
            ) + "\n"
            atomic_write_text(path, serialized)
        except (OSError, TypeError, ValueError) as exc:
            raise HPOBridgeError("could not publish HPO result mirror") from exc

    def _write_trial_journal(
        self,
        path: Path,
        bundle: RecipeBundle,
        identity: Mapping[str, Any],
        trials: Sequence[Mapping[str, Any]],
        *,
        pending: Mapping[str, Any] | None,
        issued_queue: Sequence[Mapping[str, Any]],
    ) -> None:
        key = _controller_authentication_key(bundle, create=True)
        assert key is not None
        unsigned = {
            "version": 2,
            "state_kind": "trial journal",
            "identity": dict(identity),
            "trials": [dict(item) for item in trials],
            "pending": dict(pending) if pending is not None else None,
            "issued_queue": [dict(item) for item in issued_queue],
        }
        self._atomic_write_state_json(
            path,
            self._authenticated_envelope(unsigned, key),
            description="trial journal",
        )


class CommandRecipeTrialEvaluator:
    """Small shell-free evaluator for a generic command trainer adapter."""

    def __init__(
        self,
        adapter: TrainerAdapter,
        *,
        problem: ProblemSpec | None = None,
        seed: int = 0,
        timeout_seconds: float | None = None,
        max_output_bytes: int = DEFAULT_MAX_CAPTURE_BYTES,
        environment_allowlist: Sequence[str] = (
            "PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "LANG", "LC_ALL",
        ),
        command_runner: TrustedCommandRunner | Callable[[CommandRunRequest], CommandRunResult] | None = None,
        controller_queue_wait_seconds: float = 0.0,
    ) -> None:
        """Bind a trainer contract and an optional trusted execution provider."""
        timeout_was_explicit = timeout_seconds is not None
        if timeout_seconds is None:
            # Preserve the direct Python API's historical default for planning
            # and inspection. DiscoveryController.execute() rejects this
            # implicit value before any physical work or durable mutation.
            timeout_seconds = 3600.0
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(float(timeout_seconds))
            or timeout_seconds <= 0
        ):
            raise ValueError("trial timeout must be finite and positive")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("trial seed must be a non-negative integer")
        validate_capture_limit(max_output_bytes)
        self.adapter = adapter
        self.problem = problem
        self.seed = seed
        self.timeout_seconds = float(timeout_seconds)
        self.max_output_bytes = max_output_bytes
        self.execution_envelope = TrainerExecutionEnvelope(
            total_wall_time_seconds=self.timeout_seconds,
            operator_authored=timeout_was_explicit,
        )
        self.environment_allowlist = tuple(environment_allowlist)
        if command_runner is not None and not (
            callable(command_runner) or callable(getattr(command_runner, "run", None))
        ):
            raise TypeError("command_runner must be callable or expose run(request)")
        self.command_runner = command_runner or LocalCommandRunner()
        if (isinstance(controller_queue_wait_seconds, bool)
                or not isinstance(controller_queue_wait_seconds, (int, float))
                or not math.isfinite(controller_queue_wait_seconds)
                or not 0 <= controller_queue_wait_seconds <= 86400):
            raise ValueError("controller queue allowance must be finite and within zero to one day")
        if (controller_queue_wait_seconds and getattr(
                self.command_runner, "supports_shared_execution_budget", False) is not True):
            raise ValueError("queue allowance requires a durable shared-execution-budget runner")
        self.controller_queue_wait_seconds = float(controller_queue_wait_seconds)

    @property
    def fidelity_parameter(self) -> str | None:
        """Return the trainer's explicit, never-guessed fidelity config path."""
        paths = self.adapter.spec.training_budget_config_paths
        return paths.get("max_epochs") or paths.get("max_steps")

    def resource_upper_bound_seconds(self, *, command_count: int) -> float:
        """Return the trusted runner's pre-reservation wall-time envelope."""
        provider_bound = getattr(
            self.command_runner, "resource_upper_bound_seconds", None
        )
        if callable(provider_bound):
            return provider_bound(
                time_limit_seconds=self.execution_envelope.total_wall_time_seconds,
                command_count=command_count,
            )
        return self.execution_envelope.total_wall_time_seconds

    def _exploration_target(self, bundle: RecipeBundle) -> tuple[str, SplitPurpose]:
        dataset = bundle.dataset_contract
        if self.problem is not None:
            if self.problem.dataset is None or self.problem.validation_policy is None:
                raise HPOBridgeError("problem lacks an executable exploration contract")
            if self.problem.dataset.to_dict() != dataset.to_dict():
                raise HPOBridgeError("trial bundle dataset differs from the evaluator problem")
            split_name = self.problem.validation_policy.exploration_split_names[0]
            split = dataset.split(split_name)
            return split.name, split.purpose
        candidates = tuple(
            split for split in dataset.splits
            if split.purpose == SplitPurpose.EXPLORATION_VALIDATION
        ) or tuple(
            split for split in dataset.splits if split.purpose == SplitPurpose.VALIDATION
        )
        if not candidates:
            raise HPOBridgeError(
                "trial evaluator cannot infer an exploration-validation split; pass ProblemSpec"
            )
        return candidates[0].name, candidates[0].purpose

    @staticmethod
    def _serialized_config(config: Mapping[str, Any], format_name: str) -> str:
        if format_name == "json":
            return json.dumps(
                _deep_copy(config), indent=2, sort_keys=True, allow_nan=False
            ) + "\n"
        if format_name == "yaml":
            import yaml

            return yaml.safe_dump(_deep_copy(config), sort_keys=True)
        raise HPOBridgeError(f"unsupported trainer config format: {format_name!r}")

    @staticmethod
    def _trusted_runner_accounting(
        runner_results: Sequence[tuple[str, CommandRunResult]],
    ) -> tuple[
        ResourceProfile,
        Mapping[str, str],
        Mapping[str, str],
        frozenset[str],
        frozenset[str],
    ]:
        """Aggregate authenticated provider facts without trainer substitution."""
        labels = [label for label, _ in runner_results]
        if len(labels) != len(set(labels)) or any(
            not isinstance(label, str)
            or not label
            or any(
                character
                not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
                for character in label
            )
            for label in labels
        ):
            raise HPOBridgeError(
                "trusted command accounting labels must be unique portable identifiers"
            )
        defaults = ResourceProfile().to_dict()
        observations: dict[str, list[tuple[str, Any, str]]] = {}
        execution_evidence: dict[str, str] = {}
        for label, result in runner_results:
            if not isinstance(result, CommandRunResult):
                raise HPOBridgeError(
                    "trusted command accounting requires CommandRunResult values"
                )
            resource_payload = result.resource_usage.to_dict()
            for name, provenance in result.resource_provenance.items():
                observations.setdefault(name, []).append(
                    (label, resource_payload[name], provenance)
                )
            accounting_name = f"trusted_runner.{label}.accounting_sha256"
            if {"accounting_sha256", "accounting_json"} & set(result.execution_evidence):
                raise HPOBridgeError(
                    "trusted command runner execution evidence uses a reserved field"
                )
            for name, value in result.execution_evidence.items():
                execution_evidence[f"trusted_runner.{label}.{name}"] = value
            if result.resource_provenance or result.execution_evidence:
                accounting = {
                    "resource_usage": resource_payload,
                    "resource_provenance": dict(result.resource_provenance),
                    "execution_evidence": dict(result.execution_evidence),
                }
                execution_evidence[accounting_name] = canonical_hash(accounting)
                # Retain the phase facts as well as their digest. Aggregate
                # costs cannot later be split into fitting and evaluation.
                execution_evidence[f"trusted_runner.{label}.accounting_json"] = canonical_json(accounting)

        cumulative = {
            "gpu_hours", "cpu_hours", "wall_time_seconds", "inference_latency_ms",
        }
        maximum = {
            "peak_gpu_memory_bytes", "peak_cpu_memory_bytes", "checkpoint_bytes",
            "inference_memory_bytes", "accelerator_count", "cpu_count", "disk_bytes",
        }
        minimum = {"throughput_per_second"}
        identity = {"accelerator_type"}
        values = dict(defaults)
        provenance: dict[str, str] = {}
        for name, records in observations.items():
            observed_values = [record[1] for record in records]
            if name in cumulative:
                values[name] = sum(
                    float(value) for value in observed_values if value is not None
                )
            elif name in maximum:
                values[name] = max(
                    (value for value in observed_values if value is not None),
                    default=None,
                )
            elif name in minimum:
                values[name] = min(
                    (value for value in observed_values if value is not None),
                    default=None,
                )
            elif name in identity:
                distinct = {value for value in observed_values if value is not None}
                if len(distinct) > 1:
                    raise HPOBridgeError(
                        f"trusted command runner reported conflicting {name} identities"
                    )
                values[name] = next(iter(distinct), None)
            else:  # Defensive if ResourceProfile gains a field without merge semantics.
                raise HPOBridgeError(
                    f"trusted command accounting has no merge rule for {name!r}"
                )
            sources = [record[2] for record in records]
            provenance[name] = (
                sources[0]
                if len(records) == 1
                else "trusted_runner_aggregate:" + canonical_hash([
                    {"stage": stage, "value": value, "provenance": source}
                    for stage, value, source in records
                ])
            )
        complete_fields = frozenset(
            name
            for name, records in observations.items()
            if len(records) == len(runner_results)
        )
        # A partial observation is not a measured total. Keep it in its exact
        # per-command receipt above, not as an unproven aggregate value. This
        # also makes the returned pair valid when another retry layer wraps it
        # in CommandRunResult (which correctly requires matching provenance).
        values = {
            name: value if name in complete_fields else defaults[name]
            for name, value in values.items()
        }
        return (
            ResourceProfile(**values),
            MappingProxyType({
                name: source
                for name, source in provenance.items()
                if name in complete_fields
            }),
            MappingProxyType(execution_evidence),
            complete_fields,
            frozenset(observations),
        )

    @staticmethod
    def _resource_evidence(
        wall_time_seconds: float,
        *checkpoints: str | None,
        trainer_profile: ResourceProfile | None = None,
        trainer_provenance: Mapping[str, str] | None = None,
        runner_results: Sequence[tuple[str, CommandRunResult]] = (),
    ) -> tuple[ResourceProfile, Mapping[str, str], Mapping[str, str]]:
        """Measure the first, selected checkpoint separately from retained ones."""
        trainer_profile = trainer_profile or ResourceProfile()
        trainer_provenance = dict(trainer_provenance or {})
        known_fields = frozenset(trainer_profile.to_dict())
        if any(name not in known_fields for name in trainer_provenance):
            raise HPOBridgeError("trainer resource provenance names an unknown field")
        values = {
            name: getattr(trainer_profile, name)
            for name in trainer_provenance
        }
        selected_checkpoint = checkpoints[0] if checkpoints else None
        selected_path = Path(selected_checkpoint).resolve() if selected_checkpoint else None
        checkpoint_sizes: dict[Path, int] = {}
        for value in checkpoints:
            if not value:
                continue
            path = Path(value).resolve()
            if path in checkpoint_sizes:
                continue
            if path.is_file():
                checkpoint_sizes[path] = path.stat().st_size
            elif path.is_dir():
                checkpoint_sizes[path] = sum(
                    item.stat().st_size for item in path.rglob("*") if item.is_file()
                )
        values["wall_time_seconds"] = wall_time_seconds
        # A deployment cap applies to the selected artifact, not the separate
        # latest-progress checkpoint required for safe training resume. Missing
        # selection is unknown, even if a trainer reports a zero-size artifact.
        values.pop("checkpoint_bytes", None)
        provenance = {
            **{name: source for name, source in trainer_provenance.items()
               if name != "checkpoint_bytes"},
            "wall_time_seconds": "controller_measured:monotonic_clock",
        }
        if selected_path in checkpoint_sizes:
            values["checkpoint_bytes"] = checkpoint_sizes[selected_path]
            provenance["checkpoint_bytes"] = "controller_measured:filesystem_stat"
        (
            trusted_profile,
            trusted_provenance,
            execution_evidence,
            authoritative_fields,
            observed_runner_fields,
        ) = CommandRecipeTrialEvaluator._trusted_runner_accounting(runner_results)
        for name in observed_runner_fields - authoritative_fields:
            # A partial runner observation cannot authorize release of the
            # unobserved command's reservation. Preserve independent
            # controller measurements, but discard lower-authority trainer
            # claims for every other incomplete resource dimension.
            if name not in {"wall_time_seconds", "checkpoint_bytes"}:
                values.pop(name, None)
                provenance.pop(name, None)
        trusted_values = trusted_profile.to_dict()
        # The runner authenticates allocation costs, but its aggregate artifact
        # observation cannot replace the controller's selected-checkpoint size.
        for name in authoritative_fields - {"checkpoint_bytes"}:
            values[name] = trusted_values[name]
            provenance[name] = trusted_provenance[name]
        # Controller measurements supersede trainer-reported values, while a
        # trusted execution provider's authenticated scheduler accounting is
        # authoritative even when the measured value is exactly zero.
        execution_evidence = CommandRecipeTrialEvaluator._merge_execution_evidence(
            execution_evidence,
            {"controller_checkpoint_size_scope": canonical_json({
                "version": 1,
                "selected_checkpoint_bytes": checkpoint_sizes.get(selected_path),
                "reported_checkpoint_role_bytes": sum(checkpoint_sizes.values()),
                "distinct_reported_paths": len(checkpoint_sizes),
                "basis": "logical_file_sizes_not_physical_disk_usage",
            })},
        )
        return (
            ResourceProfile(**values),
            MappingProxyType(provenance),
            execution_evidence,
        )

    @staticmethod
    def _merge_execution_evidence(
        *sources: Mapping[str, str],
    ) -> Mapping[str, str]:
        """Combine independently authenticated evidence without ambiguity."""
        merged: dict[str, str] = {}
        for source in sources:
            for name, value in source.items():
                if name in merged and merged[name] != value:
                    raise HPOBridgeError(
                        f"execution evidence field {name!r} has conflicting values"
                    )
                merged[name] = value
        return MappingProxyType(merged)

    @staticmethod
    def _authenticated_source_root(bundle: RecipeBundle) -> Path:
        """Return the lexical recipe source after rejecting every symlink."""
        try:
            source = Path(
                os.path.abspath(
                    os.fspath(Path(bundle.isolated_source_path).expanduser())
                )
            )
            descriptor = open_directory_nofollow(source)
        except (OSError, TypeError, ValueError) as exc:
            raise HPOBridgeError("isolated recipe source is unsafe") from exc
        try:
            metadata = os.fstat(descriptor)
            if (
                not stat.S_ISDIR(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
            ):
                raise HPOBridgeError(
                    "isolated recipe source ownership is unsafe"
                )
        finally:
            os.close(descriptor)
        return source

    def _verify_materialized_source(self, bundle: RecipeBundle) -> None:
        source = self._authenticated_source_root(bundle)
        if source == self.adapter.source_root.resolve():
            raise HPOBridgeError(
                "recipe execution cannot use the mutable original trainer source"
            )
        plan_path = source.parent / "experiment_plan.json"
        if not plan_path.is_file():
            raise HPOBridgeError("isolated recipe is missing its typed experiment plan")
        plan = ExperimentPlan.from_dict(json.loads(plan_path.read_text(encoding="utf-8")))
        if compiled_source_identity(plan, source) != bundle.source_patch_plugin_hash:
            raise HPOBridgeError("isolated recipe source changed after feasibility gates")

    def _adapter_for_bundle(
        self,
        bundle: RecipeBundle,
        *,
        model_fingerprint: str | None = None,
    ) -> TrainerAdapter:
        """Return an adapter proven to operate the compiled recipe checkout."""
        expected_root = self._authenticated_source_root(bundle)
        source_adapter = self.adapter.clone_for_source(
            expected_root,
            source_revision=bundle.base_source_revision,
            model_fingerprint=model_fingerprint or bundle.resulting_model_fingerprint,
        )
        if source_adapter.source_root.expanduser().resolve() != expected_root:
            raise HPOBridgeError("recipe adapter is not bound to its isolated source")
        return source_adapter

    def _verify_runtime_contract(
        self,
        bundle: RecipeBundle,
        source_adapter: TrainerAdapter,
        accessible_splits: Sequence[str],
    ) -> Mapping[str, Any]:
        """Recompute immutable identities from the exact source about to run."""
        expected_root = self._authenticated_source_root(bundle)
        if source_adapter.source_root.expanduser().resolve() != expected_root:
            raise HPOBridgeError("runtime contract adapter is not recipe-source-bound")

        selected = tuple(dict.fromkeys(accessible_splits))
        expected_splits = {
            name: bundle.dataset_contract.split(name).fingerprint for name in selected
        }
        # Dataset bytes are intentionally absent from the recipe projection.
        # Recompute their identities through the pinned operator adapter, then
        # mount only this phase's exact inputs into the empty-root namespace.
        observed_splits = dict(self.adapter.dataset_split_fingerprints(selected))
        if observed_splits != expected_splits:
            changed = sorted(
                name for name in set(expected_splits) | set(observed_splits)
                if expected_splits.get(name) != observed_splits.get(name)
            )
            raise HPOBridgeError(
                "dataset split fingerprint changed before trial execution: "
                + ", ".join(changed)
            )
        observed_evaluator = source_adapter.evaluator_fingerprint()
        if observed_evaluator != bundle.evaluator_contract.fingerprint:
            raise HPOBridgeError("evaluator fingerprint changed before trial execution")
        try:
            source_manifest = source_adapter.source_manifest_hash()
        except (OSError, RuntimeError, ValueError) as exc:
            raise HPOBridgeError(
                f"could not fingerprint recipe-bound trainer source: {exc}"
            ) from exc
        try:
            dependency_environment = authenticate_dependency_environment(bundle)
        except DependencyResolutionError as exc:
            raise HPOBridgeError(
                f"recipe dependency environment failed authentication: {exc}"
            ) from exc
        return {
            "isolated_source_path": str(expected_root),
            "adapter_contract_fingerprint": source_adapter.spec.canonical_fingerprint,
            "source_manifest_fingerprint": source_manifest,
            "dataset_split_fingerprints": observed_splits,
            "evaluator_fingerprint": observed_evaluator,
            **({"exploration_comparison_protocol": {
                "split_names": self.problem.validation_policy.exploration_split_names,
                "aggregation": self.problem.validation_policy.exploration_aggregation.value,
            }} if self.problem is not None and len(self.problem.validation_policy.exploration_split_names) > 1 else {}),
            "dependency_environment_identity": (
                dependency_environment.execution_identity
                if dependency_environment is not None
                else canonical_hash(())
            ),
        }

    def _holdout_boundary(self, bundle: RecipeBundle) -> HoldoutBoundary:
        try:
            if bundle.disabled_final_test_policy is not None:
                if self.problem is None or self.problem.final_test_policy != bundle.disabled_final_test_policy:
                    raise IsolationError("disabled final recipe requires its authoritative problem policy")
            elif self.problem is not None and self.problem.final_test_policy is not None and self.problem.final_test_policy.disabled:
                raise IsolationError("recipe is missing its compiled disabled final policy")
            boundary = (
                HoldoutBoundary.from_problem(self.problem, self.adapter)
                if self.problem is not None
                else HoldoutBoundary.from_dataset(bundle.dataset_contract, self.adapter)
            )
            if boundary.dataset.to_dict() != bundle.dataset_contract.to_dict():
                raise IsolationError("recipe dataset differs from the holdout boundary")
            boundary.assert_projection_excludes_datasets(
                Path(bundle.isolated_source_path)
            )
            return boundary
        except (IsolationError, KeyError, OSError, ValueError) as exc:
            raise HPOBridgeError(f"holdout boundary validation failed: {exc}") from exc

    @staticmethod
    def _base_training_split_names(bundle: RecipeBundle) -> tuple[str, ...]:
        train = tuple(
            split.name for split in bundle.dataset_contract.splits
            if split.purpose == SplitPurpose.TRAIN
        )
        if not train:
            raise HPOBridgeError("dataset contract has no training-purpose split")
        return train

    def _training_split_names(self, bundle: RecipeBundle) -> tuple[str, ...]:
        train = self._base_training_split_names(bundle)
        # A fixed endpoint is selected by training progress, not by observing
        # validation during fitting. Its independent evaluator receives the
        # exploration inputs later. Do not inherit the legacy metric-best
        # training grants for baseline verification, micro-HPO or full HPO.
        if self.adapter.spec.checkpoint_policy.selection_checkpoint_role == "fixed_endpoint":
            return train
        if self.adapter.spec.training_validation_inputs:
            exploration = self._holdout_boundary(bundle).training_validation_split_names
        elif self.problem is not None:
            assert self.problem.validation_policy is not None
            exploration = self.problem.validation_policy.exploration_split_names
        else:
            exploration = tuple(
                split.name for split in bundle.dataset_contract.splits
                if split.purpose in {
                    SplitPurpose.EXPLORATION_VALIDATION, SplitPurpose.VALIDATION,
                }
            )
        if not exploration:
            raise HPOBridgeError("dataset contract has no exploration-validation split")
        return tuple(dict.fromkeys((*train, *exploration)))

    def _confirmation_training_split_names(
        self,
        bundle: RecipeBundle,
        *,
        split_name: str,
        generated_confirmation_fold: bool,
    ) -> tuple[str, ...]:
        """Expose only inputs authorized for an independent confirmation fit.

        Ordinary confirmation retrains from the declared training split(s) and
        evaluates on the separately mounted confirmation split.  It must not
        silently inherit the exploration-validation inputs used by HPO.  A
        generated confirmation fold is different: the trusted partitioner's
        complement of ``split_name`` is itself an authorized training input.
        """
        train = self._base_training_split_names(bundle)
        if generated_confirmation_fold:
            return tuple(dict.fromkeys((*train, split_name)))
        return train

    def _command_environment(self, declared: Mapping[str, str]) -> dict[str, str]:
        environment = {
            name: os.environ[name]
            for name in self.environment_allowlist
            if name in os.environ
        }
        environment.update({str(key): str(value) for key, value in declared.items()})
        return environment

    @staticmethod
    def _sandbox_manifest_path(
        bundle: RecipeBundle, *, label: str, identity: Mapping[str, Any],
    ) -> Path:
        token = canonical_hash({"label": label, "identity": dict(identity)})[:24]
        return (
            Path(bundle.output_root).parent
            / "sandbox-manifests"
            / f"{label}-{token}.json"
        )

    def _sandbox_command(
        self,
        bundle: RecipeBundle,
        source_adapter: TrainerAdapter,
        argv: Sequence[str],
        *,
        cwd: Path,
        declared_environment: Mapping[str, str],
        accessible_splits: Sequence[str],
        writable_paths: Sequence[Path],
        dataset_source_overrides: Mapping[str, Sequence[Path]] | None = None,
        read_only_paths: Sequence[Path] = (),
        trusted_files: Sequence[Path] = (),
        label: str,
        identity: Mapping[str, Any],
        allow_final_splits: Sequence[str] = (),
        reference_evaluation_split: str | None = None,
        fit_with_exploration_validation: bool = False,
    ) -> tuple[tuple[str, ...], Mapping[str, str]]:
        boundary = self._holdout_boundary(bundle)
        environment = self._command_environment(declared_environment)
        dependency_read_only: tuple[Path, ...] = ()
        dependency_runtime_roots: tuple[Path, ...] = ()
        try:
            dependency_environment = authenticate_dependency_environment(bundle)
            if dependency_environment is not None:
                prepared = prepare_dependency_runtime_command(
                    dependency_environment,
                    argv,
                    inherited_environment=environment,
                )
        except DependencyResolutionError as exc:
            raise HPOBridgeError(
                f"recipe dependency environment failed authentication: {exc}"
            ) from exc
        if dependency_environment is not None:
            argv = prepared.argv
            environment = dict(prepared.environment)
            dependency_read_only = (
                dependency_environment.environment_root,
                dependency_environment.manifest_path,
                dependency_environment.receipt_path,
            )
            dependency_runtime_roots = (
                dependency_environment.environment_root,
            )
        if allow_final_splits:
            boundary.assert_no_withheld_final_tokens(
                {"argv": tuple(argv), "environment": environment},
                allowed_final_splits=allow_final_splits,
                label=f"{label} command",
            )
        else:
            boundary.assert_no_final_tokens(
                {"argv": tuple(argv), "environment": environment},
                label=f"{label} command",
            )
        try:
            manifest_path = self._sandbox_manifest_path(bundle, label=label, identity=identity)
            sandbox = build_empty_root_sandbox(
                argv,
                cwd=cwd,
                environment=environment,
                boundary=boundary,
                projected_source=Path(bundle.isolated_source_path),
                writable_paths=writable_paths,
                read_only_paths=(*read_only_paths, *dependency_read_only),
                trusted_files=trusted_files,
                accessible_splits=accessible_splits,
                reference_evaluation_split=reference_evaluation_split,
                fit_with_exploration_validation=fit_with_exploration_validation,
                dataset_source_overrides=dataset_source_overrides,
                declared_runtime_roots=(
                    *(Path(path) for path in source_adapter.spec.runtime_roots),
                    *dependency_runtime_roots,
                ),
                device_paths=(Path(path) for path in source_adapter.spec.device_paths),
                remote_namespace=getattr(self.command_runner, "remote_namespace", None),
                local_runtime=getattr(self.command_runner, "local_runtime", None),
                local_inputs=getattr(self.command_runner, "local_inputs", None),
                remote_control_path=manifest_path.with_suffix(".remote.json"),
                recipe_identity={"recipe_id": bundle.recipe_id, "content_hash": bundle.content_hash,
                                 "source_revision": bundle.base_source_revision},
            )
            write_sandbox_manifest(
                manifest_path,
                sandbox.manifest,
            )
        except (IsolationError, OSError, ValueError) as exc:
            raise HPOBridgeError(f"could not isolate {label} command: {exc}") from exc
        return sandbox.argv, environment

    def _prepared_remote_training(self, bundle, *, label, identity) -> bool:
        """Replay a prepared command before interpreting newly collected outputs.

        A controller can die after the worker completes but before the HPO
        completion receipt is committed. Reconciliation then restores checkpoint
        files. Those files must not turn the original command into a different
        checkpoint-resume command: its immutable scheduler identity already
        exists. Rebuild the original command; sandbox preparation authenticates
        all bytes again and the trusted runner adopts its existing allocation.
        Local in-process checkpoint resume retains its existing behavior.
        """
        if getattr(self.command_runner, "remote_namespace", None) is None:
            return False
        path = self._sandbox_manifest_path(bundle, label=label, identity=identity).with_suffix(".remote.json")
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise HPOBridgeError("prepared remote training control is unsafe")
        return path.is_file()

    def _trusted_base_config(self) -> Mapping[str, Any]:
        # The base config is a trusted controller input.  Revalidate the
        # adapter source before reading it so an installed-source mutation
        # cannot be smuggled into final-only config restoration.
        self.adapter.verify_source_revision()
        overrides = None
        if self.problem is not None and isinstance(
            self.problem.base_configuration, Mapping
        ):
            overrides = self.problem.base_configuration
        return self.adapter.resolve_base_config(overrides)

    @staticmethod
    def _prepare_output_directory(
        bundle: RecipeBundle,
        *components: str,
        create: bool = True,
    ) -> Path | None:
        """Open or create one recipe-output descendant without following links."""
        if any(
            not component
            or component in {".", ".."}
            or "/" in component
            or "\\" in component
            for component in components
        ):
            raise HPOBridgeError("recipe output path contains an unsafe component")
        output_root = Path(os.path.abspath(
            os.fspath(Path(bundle.output_root).expanduser())
        ))
        if (
            not output_root.is_absolute()
            or output_root.name in {"", ".", ".."}
            or output_root.parent == output_root
        ):
            raise HPOBridgeError("recipe output root is unsafe")
        directory_flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        try:
            descriptor = open_directory_nofollow(output_root.parent)
        except OSError as exc:
            raise HPOBridgeError("recipe output parent is unsafe") from exc
        current = output_root.parent
        try:
            parent_metadata = os.fstat(descriptor)
            if (
                not stat.S_ISDIR(parent_metadata.st_mode)
                or parent_metadata.st_uid != os.geteuid()
                or stat.S_IMODE(parent_metadata.st_mode)
                & (stat.S_IWGRP | stat.S_IWOTH)
            ):
                raise HPOBridgeError(
                    "recipe output parent ownership or permissions are unsafe"
                )
            for component in (output_root.name, *components):
                try:
                    child = os.open(component, directory_flags, dir_fd=descriptor)
                except FileNotFoundError:
                    if not create:
                        return None
                    try:
                        os.mkdir(component, mode=0o700, dir_fd=descriptor)
                    except FileExistsError:
                        # A concurrent creator still has to pass the no-follow
                        # descriptor and ownership checks below.
                        pass
                    except OSError as exc:
                        raise HPOBridgeError(
                            f"recipe output directory could not be created: {component}"
                        ) from exc
                    os.fsync(descriptor)
                    try:
                        child = os.open(
                            component, directory_flags, dir_fd=descriptor
                        )
                    except OSError as exc:
                        raise HPOBridgeError(
                            f"recipe output path component is unsafe: {component}"
                        ) from exc
                except OSError as exc:
                    raise HPOBridgeError(
                        f"recipe output path component is unsafe: {component}"
                    ) from exc
                metadata = os.fstat(child)
                if (
                    not stat.S_ISDIR(metadata.st_mode)
                    or metadata.st_uid != os.geteuid()
                    or stat.S_IMODE(metadata.st_mode)
                    & (stat.S_IWGRP | stat.S_IWOTH)
                ):
                    os.close(child)
                    raise HPOBridgeError(
                        "recipe output path component ownership or permissions "
                        f"are unsafe: {component}"
                    )
                os.close(descriptor)
                descriptor = child
                current /= component
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return current

    @staticmethod
    def _trial_directory(bundle: RecipeBundle, execution_id: str) -> Path:
        if not execution_id or any(
            character
            not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
            for character in execution_id
        ):
            raise HPOBridgeError(
                "trial execution identity must be a portable path component"
            )
        candidate = CommandRecipeTrialEvaluator._prepare_output_directory(
            bundle, "hpo-trials", execution_id
        )
        assert candidate is not None
        return candidate

    @staticmethod
    def _write_text(
        path: Path,
        content: str,
        *,
        mode: int = stat.S_IRUSR | stat.S_IWUSR,
        description: str = "controller file",
    ) -> None:
        """Atomically publish controller text without following planted links."""
        if not isinstance(content, str):
            raise HPOBridgeError(f"{description} content must be text")
        if mode not in {
            stat.S_IRUSR,
            stat.S_IRUSR | stat.S_IWUSR,
        }:
            raise HPOBridgeError(f"{description} mode is unsafe")
        if path.name in {"", ".", ".."}:
            raise HPOBridgeError(f"{description} target is unsafe")
        try:
            parent_descriptor = open_directory_nofollow(path.parent)
        except OSError as exc:
            raise HPOBridgeError(f"{description} parent is unsafe") from exc
        temporary_name = (
            f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
        )
        temporary_created = False
        try:
            parent_metadata = os.fstat(parent_descriptor)
            if (
                not stat.S_ISDIR(parent_metadata.st_mode)
                or parent_metadata.st_uid != os.geteuid()
                or stat.S_IMODE(parent_metadata.st_mode)
                & (stat.S_IWGRP | stat.S_IWOTH)
            ):
                raise HPOBridgeError(
                    f"{description} parent ownership or permissions are unsafe"
                )
            try:
                target_metadata = os.stat(
                    path.name,
                    dir_fd=parent_descriptor,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                target_metadata = None
            if target_metadata is not None and not stat.S_ISREG(
                target_metadata.st_mode
            ):
                raise HPOBridgeError(f"{description} target is unsafe")
            flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0)
            )
            descriptor = os.open(
                temporary_name,
                flags,
                stat.S_IRUSR | stat.S_IWUSR,
                dir_fd=parent_descriptor,
            )
            temporary_created = True
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                    descriptor = -1
                    stream.write(content)
                    stream.flush()
                    os.fchmod(stream.fileno(), mode)
                    os.fsync(stream.fileno())
            finally:
                if descriptor >= 0:
                    os.close(descriptor)
            os.replace(
                temporary_name,
                path.name,
                src_dir_fd=parent_descriptor,
                dst_dir_fd=parent_descriptor,
            )
            temporary_created = False
            os.fsync(parent_descriptor)
        except OSError as exc:
            raise HPOBridgeError(f"could not publish {description}") from exc
        finally:
            if temporary_created:
                try:
                    os.unlink(temporary_name, dir_fd=parent_descriptor)
                except FileNotFoundError:
                    pass
            os.close(parent_descriptor)

    @staticmethod
    def _write_json(
        path: Path,
        payload: Mapping[str, Any],
        *,
        mode: int = stat.S_IRUSR | stat.S_IWUSR,
    ) -> None:
        """Atomically publish JSON without following worker-planted links."""
        try:
            serialized = (
                json.dumps(
                    dict(payload), indent=2, sort_keys=True, allow_nan=False
                )
                + "\n"
            )
        except (TypeError, ValueError) as exc:
            raise HPOBridgeError("could not serialize controller JSON") from exc
        CommandRecipeTrialEvaluator._write_text(
            path,
            serialized,
            mode=mode,
            description="controller JSON",
        )

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def _local_authentication_key(bundle: RecipeBundle, *, create: bool) -> bytes | None:
        """Load a restart-stable key outside every generated-code mount."""
        return _controller_authentication_key(bundle, create=create)

    @staticmethod
    def _attempt_deadline_receipt_path(
        bundle: RecipeBundle,
        root: Path,
        *,
        attempt_id: str,
        input_identity_hash: str,
    ) -> Path:
        recipe_root = Path(bundle.isolated_source_path).expanduser().resolve().parent
        token = canonical_hash({
            "attempt_id": attempt_id,
            "result_root": str(root.resolve()),
            "input_identity_hash": input_identity_hash,
            "runtime_bundle_hash": bundle.content_hash,
        })
        return (
            recipe_root
            / ".controller-auth"
            / "attempt-deadlines"
            / f"{token}.json"
        )

    def _prepare_logical_attempt_deadline(
        self,
        bundle: RecipeBundle,
        root: Path,
        *,
        input_identity_hash: str,
        logical_attempt_id: str | None,
        allow_completed_lookup: bool = False,
    ) -> LogicalAttemptDeadline:
        """Create or authenticate one restart-stable absolute deadline."""
        attempt_id = logical_attempt_id or (
            f"attempt-{input_identity_hash[:24]}-000000"
        )
        # Typed validation is shared with the runner request boundary.
        if not attempt_id or any(
            character
            not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
            for character in attempt_id
        ):
            raise HPOBridgeError("logical attempt ID must be a portable path component")
        receipt_path = self._attempt_deadline_receipt_path(
            bundle,
            root,
            attempt_id=attempt_id,
            input_identity_hash=input_identity_hash,
        )
        stable = {
            "version": 1,
            "attempt_id": attempt_id,
            "input_identity_hash": input_identity_hash,
            "runtime_bundle_hash": bundle.content_hash,
            "result_root": str(root.resolve()),
            "total_wall_time_seconds": (
                self.execution_envelope.total_wall_time_seconds
            ),
        }
        debit_lookup = getattr(self.command_runner, "continuation_execution_debit", None)
        debit = debit_lookup(attempt_id) if callable(debit_lookup) else 0.0
        if type(debit) not in (int, float) or not math.isfinite(debit) or not 0 <= debit < self.execution_envelope.total_wall_time_seconds:
            raise HPOBridgeError("invalid authenticated continuation compute debit")
        if debit:
            stable["prior_execution_seconds"] = debit
        controller_duration = self.execution_envelope.total_wall_time_seconds - debit + self.controller_queue_wait_seconds
        if self.controller_queue_wait_seconds:
            stable.update(version=2, controller_queue_wait_seconds=self.controller_queue_wait_seconds)
        if receipt_path.is_file() and not receipt_path.is_symlink():
            key = self._local_authentication_key(bundle, create=False)
            if key is None:
                raise HPOBridgeError(
                    "logical-attempt deadline receipt has no authentication key"
                )
            try:
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise HPOBridgeError(
                    "logical-attempt deadline receipt is unreadable"
                ) from exc
            expected_fields = {
                *stable,
                "created_epoch_seconds",
                "deadline_epoch_seconds",
                "authenticator",
            }
            if not isinstance(receipt, dict) or set(receipt) != expected_fields:
                raise HPOBridgeError(
                    "logical-attempt deadline receipt has an invalid schema"
                )
            unsigned = dict(receipt)
            authenticator = unsigned.pop("authenticator")
            expected_authenticator = hmac.new(
                key,
                canonical_json(unsigned).encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
            if not isinstance(authenticator, str) or not hmac.compare_digest(
                authenticator, expected_authenticator
            ):
                raise HPOBridgeError(
                    "logical-attempt deadline receipt authentication failed"
                )
            if any(receipt.get(name) != value for name, value in stable.items()):
                raise HPOBridgeError(
                    "logical-attempt deadline receipt changed its execution binding"
                )
        elif receipt_path.exists() or receipt_path.is_symlink():
            raise HPOBridgeError("logical-attempt deadline receipt path is unsafe")
        else:
            key = self._local_authentication_key(bundle, create=True)
            assert key is not None
            created = time.time()
            unsigned = {
                **stable,
                "created_epoch_seconds": created,
                "deadline_epoch_seconds": (
                    created + controller_duration
                ),
            }
            receipt = {
                **unsigned,
                "authenticator": hmac.new(
                    key,
                    canonical_json(unsigned).encode("utf-8"),
                    hashlib.sha256,
                ).hexdigest(),
            }
            try:
                ensure_directory_nofollow(receipt_path.parent, mode=0o700)
            except OSError as exc:
                raise HPOBridgeError(
                    "logical-attempt deadline receipt parent is unsafe"
                ) from exc
            self._write_json(receipt_path, receipt, mode=stat.S_IRUSR)

        mirror_root = root / "logical-attempts"
        if mirror_root.is_symlink() or (
            mirror_root.exists() and not mirror_root.is_dir()
        ):
            raise HPOBridgeError("logical-attempt deadline mirror directory is unsafe")
        try:
            ensure_directory_nofollow(mirror_root, mode=0o700)
        except OSError as exc:
            raise HPOBridgeError(
                "logical-attempt deadline mirror directory is unsafe"
            ) from exc
        mirror_path = mirror_root / f"{canonical_hash(attempt_id)}.json"
        serialized = json.dumps(
            receipt, indent=2, sort_keys=True, allow_nan=False
        ) + "\n"
        if mirror_path.is_file() and not mirror_path.is_symlink():
            if mirror_path.read_text(encoding="utf-8") != serialized:
                raise HPOBridgeError(
                    "logical-attempt deadline mirror differs from its authenticated receipt"
                )
        elif mirror_path.exists() or mirror_path.is_symlink():
            raise HPOBridgeError("logical-attempt deadline mirror path is unsafe")
        else:
            self._write_json(mirror_path, receipt, mode=stat.S_IRUSR)

        deadline_epoch = receipt["deadline_epoch_seconds"]
        if (
            isinstance(deadline_epoch, bool)
            or not isinstance(deadline_epoch, (int, float))
            or not math.isfinite(float(deadline_epoch))
        ):
            raise HPOBridgeError(
                "logical-attempt deadline receipt contains an invalid deadline"
            )
        remaining = float(deadline_epoch) - time.time()
        if remaining <= 0 and not allow_completed_lookup:
            raise RetryableTrialError(
                f"logical trainer attempt {attempt_id!r} exhausted its durable deadline"
            )
        # Monotonic time enforces the remainder within this process. Limiting
        # it to the configured total also fails closed across a wall-clock
        # rollback or a host restart.
        remaining = min(
            remaining, controller_duration
        )
        return LogicalAttemptDeadline(
            attempt_id=attempt_id,
            deadline_epoch_seconds=float(deadline_epoch),
            monotonic_deadline=time.monotonic() + remaining,
        )

    @staticmethod
    def _result_receipt_path(
        bundle: RecipeBundle,
        root: Path,
        *,
        cache_kind: str,
        input_identity_hash: str,
    ) -> Path:
        recipe_root = Path(bundle.isolated_source_path).expanduser().resolve().parent
        token = canonical_hash({
            "cache_kind": cache_kind,
            "result_root": str(root.resolve()),
            "input_identity_hash": input_identity_hash,
            "runtime_bundle_hash": bundle.content_hash,
        })
        return recipe_root / ".controller-auth" / "outcome-receipts" / f"{token}.json"

    @staticmethod
    def _training_command_receipt_path(
        bundle: RecipeBundle,
        root: Path,
        *,
        receipt_kind: str,
        input_identity_hash: str,
    ) -> Path:
        """Return an authority-only path outside every worker-writable mount."""
        recipe_root = Path(bundle.isolated_source_path).expanduser().resolve().parent
        token = canonical_hash({
            "receipt_kind": receipt_kind,
            "result_root": str(root.resolve()),
            "input_identity_hash": input_identity_hash,
            "runtime_bundle_hash": bundle.content_hash,
        })
        return (
            recipe_root
            / ".controller-auth"
            / "training-command-receipts"
            / f"{token}.json"
        )

    @staticmethod
    def _training_command_payload(result: CommandRunResult) -> Mapping[str, Any]:
        if result.returncode != 0:
            raise HPOBridgeError(
                "only a successful training command can receive a completion receipt"
            )
        return {
            "resource_usage": result.resource_usage.to_dict(),
            "resource_provenance": dict(result.resource_provenance),
            "execution_evidence": dict(result.execution_evidence),
        }

    def _load_authenticated_training_completion(
        self,
        bundle: RecipeBundle,
        root: Path,
        *,
        receipt_kind: str,
        input_identity_hash: str,
    ) -> tuple[Mapping[str, Any], CommandRunResult] | None:
        """Load controller-authenticated training completion and resource facts."""
        receipt_path = self._training_command_receipt_path(
            bundle,
            root,
            receipt_kind=receipt_kind,
            input_identity_hash=input_identity_hash,
        )
        if not receipt_path.exists() and not receipt_path.is_symlink():
            return None
        if receipt_path.is_symlink() or not receipt_path.is_file():
            raise HPOBridgeError("training command receipt is unsafe")
        if stat.S_IMODE(receipt_path.stat().st_mode) & (
            stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
        ):
            raise HPOBridgeError("training command receipt is writable")
        key = self._local_authentication_key(bundle, create=False)
        if key is None:
            raise HPOBridgeError(
                "training command receipt has no authentication key"
            )
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HPOBridgeError("training command receipt is unreadable") from exc
        expected_fields = {
            "version",
            "receipt_kind",
            "recipe_id",
            "runtime_bundle_hash",
            "result_root",
            "input_identity_hash",
            "completion",
            "completion_hash",
            "command_result",
            "command_result_hash",
            "authenticator",
        }
        if not isinstance(receipt, dict) or set(receipt) != expected_fields:
            raise HPOBridgeError("training command receipt has an invalid schema")
        unsigned = dict(receipt)
        authenticator = unsigned.pop("authenticator")
        expected_authenticator = hmac.new(
            key,
            canonical_json(unsigned).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        if not isinstance(authenticator, str) or not hmac.compare_digest(
            authenticator, expected_authenticator
        ):
            raise HPOBridgeError("training command receipt authentication failed")
        expected = {
            "version": 1,
            "receipt_kind": receipt_kind,
            "recipe_id": bundle.recipe_id,
            "runtime_bundle_hash": bundle.content_hash,
            "result_root": str(root.resolve()),
            "input_identity_hash": input_identity_hash,
        }
        changed = [
            name for name, value in expected.items() if unsigned.get(name) != value
        ]
        completion = unsigned.get("completion")
        command_payload = unsigned.get("command_result")
        if changed or not isinstance(completion, Mapping) or not isinstance(
            command_payload, Mapping
        ):
            raise HPOBridgeError(
                f"training command receipt identity changed: {changed}"
            )
        if unsigned.get("completion_hash") != canonical_hash(completion):
            raise HPOBridgeError("training command completion receipt hash changed")
        if unsigned.get("command_result_hash") != canonical_hash(command_payload):
            raise HPOBridgeError("training command resource receipt hash changed")
        if set(command_payload) != {
            "resource_usage", "resource_provenance", "execution_evidence",
        }:
            raise HPOBridgeError("training command resource receipt is malformed")
        try:
            result = CommandRunResult(
                returncode=0,
                resource_usage=ResourceProfile.from_dict(
                    command_payload["resource_usage"]
                ),
                resource_provenance=command_payload["resource_provenance"],
                execution_evidence=command_payload["execution_evidence"],
            )
        except (TypeError, ValueError, HPOBridgeError) as exc:
            raise HPOBridgeError(
                "training command resource receipt is invalid"
            ) from exc
        return MappingProxyType(dict(completion)), result

    def _persist_authenticated_training_completion(
        self,
        bundle: RecipeBundle,
        root: Path,
        completion: Mapping[str, Any],
        result: CommandRunResult,
        *,
        receipt_kind: str,
        input_identity_hash: str,
    ) -> None:
        """Commit training accounting before publishing its writable marker."""
        completion_payload = _deep_copy(completion)
        command_payload = self._training_command_payload(result)
        key = self._local_authentication_key(bundle, create=True)
        assert key is not None
        unsigned = {
            "version": 1,
            "receipt_kind": receipt_kind,
            "recipe_id": bundle.recipe_id,
            "runtime_bundle_hash": bundle.content_hash,
            "result_root": str(root.resolve()),
            "input_identity_hash": input_identity_hash,
            "completion": completion_payload,
            "completion_hash": canonical_hash(completion_payload),
            "command_result": command_payload,
            "command_result_hash": canonical_hash(command_payload),
        }
        receipt = {
            **unsigned,
            "authenticator": hmac.new(
                key,
                canonical_json(unsigned).encode("utf-8"),
                hashlib.sha256,
            ).hexdigest(),
        }
        receipt_path = self._training_command_receipt_path(
            bundle,
            root,
            receipt_kind=receipt_kind,
            input_identity_hash=input_identity_hash,
        )
        try:
            ensure_directory_nofollow(receipt_path.parent, mode=0o700)
        except OSError as exc:
            raise HPOBridgeError(
                "training command receipt directory is unsafe"
            ) from exc
        if receipt_path.parent.is_symlink() or not receipt_path.parent.is_dir():
            raise HPOBridgeError("training command receipt directory is unsafe")
        if stat.S_IMODE(receipt_path.parent.stat().st_mode) & (
            stat.S_IRWXG | stat.S_IRWXO
        ):
            raise HPOBridgeError(
                "training command receipt directory permissions are unsafe"
            )
        if receipt_path.exists() or receipt_path.is_symlink():
            loaded = self._load_authenticated_training_completion(
                bundle,
                root,
                receipt_kind=receipt_kind,
                input_identity_hash=input_identity_hash,
            )
            if loaded is None:
                raise HPOBridgeError("training command receipt disappeared")
            recorded_completion, recorded_result = loaded
            if (
                dict(recorded_completion) != completion_payload
                or self._training_command_payload(recorded_result) != command_payload
            ):
                raise HPOBridgeError(
                    "training command accounting changed after receipt commit"
                )
            return
        self._write_json(receipt_path, receipt, mode=stat.S_IRUSR)

    def _prepare_local_identity(
        self,
        root: Path,
        payload: Mapping[str, Any],
        *,
        label: str,
    ) -> Mapping[str, Any]:
        identity = dict(payload)
        identity["identity_hash"] = canonical_hash(identity)
        path = root / "execution_identity.json"
        if path.is_file() and not path.is_symlink():
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise HPOBridgeError(f"persisted {label} identity is unreadable") from exc
            if canonical_hash(previous) != canonical_hash(identity):
                raise HPOBridgeError(f"persisted {label} identity changed")
            return identity
        if path.exists() or path.is_symlink():
            raise HPOBridgeError(f"persisted {label} identity is unsafe")
        if any(root.iterdir()):
            raise HPOBridgeError(f"partial {label} lacks an immutable identity")
        self._write_json(path, identity)
        return identity

    def _load_authenticated_outcome(
        self,
        bundle: RecipeBundle,
        root: Path,
        *,
        cache_kind: str,
        input_identity_hash: str,
    ) -> TrialOutcome | None:
        mirror = root / "trial_result.json"
        receipt_path = self._result_receipt_path(
            bundle,
            root,
            cache_kind=cache_kind,
            input_identity_hash=input_identity_hash,
        )
        if not receipt_path.exists() and not receipt_path.is_symlink():
            if mirror.exists() or mirror.is_symlink():
                raise HPOBridgeError(
                    f"{cache_kind} result mirror has no authenticated receipt"
                )
            return None
        unsigned, outcome = self._authenticated_outcome_receipt(
            bundle, root, receipt_path,
            cache_kind=cache_kind, input_identity_hash=input_identity_hash,
        )
        outcome_payload = unsigned["outcome"]
        if mirror.exists() or mirror.is_symlink():
            if mirror.is_symlink() or not mirror.is_file():
                raise HPOBridgeError(f"{cache_kind} result mirror is unsafe")
            try:
                mirrored = json.loads(mirror.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise HPOBridgeError(f"{cache_kind} result mirror is unreadable") from exc
            if canonical_hash(mirrored) != canonical_hash(outcome_payload):
                raise HPOBridgeError(
                    f"{cache_kind} result mirror differs from authenticated receipt"
                )
        else:
            self._write_json(mirror, outcome_payload)
        return outcome

    def _authenticated_outcome_receipt(
        self,
        bundle: RecipeBundle,
        root: Path,
        receipt_path: Path,
        *,
        cache_kind: str,
        input_identity_hash: str,
    ) -> tuple[Mapping[str, Any], TrialOutcome]:
        """Authenticate one receipt file, including an operator-archived one."""
        if receipt_path.is_symlink() or not receipt_path.is_file():
            raise HPOBridgeError(f"{cache_kind} outcome receipt is unsafe")
        if stat.S_IMODE(receipt_path.stat().st_mode) & (
            stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
        ):
            raise HPOBridgeError(f"{cache_kind} outcome receipt is writable")
        key = self._local_authentication_key(bundle, create=False)
        if key is None:
            raise HPOBridgeError(f"{cache_kind} outcome receipt has no authentication key")
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HPOBridgeError(f"{cache_kind} outcome receipt is unreadable") from exc
        if not isinstance(receipt, Mapping):
            raise HPOBridgeError(f"{cache_kind} outcome receipt is malformed")
        authenticator = receipt.get("authenticator")
        unsigned = {key: value for key, value in receipt.items() if key != "authenticator"}
        expected_authenticator = hmac.new(
            key,
            canonical_json(unsigned).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        if not isinstance(authenticator, str) or not hmac.compare_digest(
            authenticator, expected_authenticator
        ):
            raise HPOBridgeError(f"{cache_kind} outcome receipt authentication failed")
        expected = {
            "version": 1,
            "cache_kind": cache_kind,
            "recipe_id": bundle.recipe_id,
            "runtime_bundle_hash": bundle.content_hash,
            "result_root": str(root.resolve()),
            "input_identity_hash": input_identity_hash,
        }
        changed = [
            name for name, value in expected.items() if unsigned.get(name) != value
        ]
        outcome_payload = unsigned.get("outcome")
        if changed or not isinstance(outcome_payload, Mapping):
            raise HPOBridgeError(
                f"{cache_kind} outcome receipt identity changed: {changed}"
            )
        if unsigned.get("outcome_hash") != canonical_hash(outcome_payload):
            raise HPOBridgeError(f"{cache_kind} outcome receipt hash changed")
        try:
            outcome = _trial_outcome_from_dict(outcome_payload)
        except (TypeError, ValueError) as exc:
            raise HPOBridgeError(f"{cache_kind} authenticated outcome is invalid") from exc
        return unsigned, outcome

    def _persist_authenticated_outcome(
        self,
        bundle: RecipeBundle,
        root: Path,
        outcome: TrialOutcome,
        *,
        cache_kind: str,
        input_identity_hash: str,
    ) -> None:
        payload = _trial_outcome_to_dict(outcome)
        if (
            cache_kind != "phase_final_evaluation"
            and contains_pre_final_test_measurement(payload)
        ):
            raise HPOBridgeError(
                f"{cache_kind} outcome contains final-test-derived fields"
            )
        if contains_high_confidence_credential(payload):
            raise HPOBridgeError(
                f"{cache_kind} outcome contains high-confidence credential material"
            )
        key = self._local_authentication_key(bundle, create=True)
        assert key is not None
        unsigned = {
            "version": 1,
            "cache_kind": cache_kind,
            "recipe_id": bundle.recipe_id,
            "runtime_bundle_hash": bundle.content_hash,
            "result_root": str(root.resolve()),
            "input_identity_hash": input_identity_hash,
            "outcome_hash": canonical_hash(payload),
            "outcome": payload,
        }
        receipt = {
            **unsigned,
            "authenticator": hmac.new(
                key,
                canonical_json(unsigned).encode("utf-8"),
                hashlib.sha256,
            ).hexdigest(),
        }
        receipt_path = self._result_receipt_path(
            bundle,
            root,
            cache_kind=cache_kind,
            input_identity_hash=input_identity_hash,
        )
        try:
            ensure_directory_nofollow(receipt_path.parent, mode=0o700)
        except OSError as exc:
            raise HPOBridgeError(
                f"{cache_kind} outcome receipt directory is unsafe"
            ) from exc
        if receipt_path.parent.is_symlink() or not receipt_path.parent.is_dir():
            raise HPOBridgeError(f"{cache_kind} outcome receipt directory is unsafe")
        if stat.S_IMODE(receipt_path.parent.stat().st_mode) & (
            stat.S_IRWXG | stat.S_IRWXO
        ):
            raise HPOBridgeError(
                f"{cache_kind} outcome receipt directory permissions are unsafe"
            )
        if receipt_path.exists() or receipt_path.is_symlink():
            loaded = self._load_authenticated_outcome(
                bundle,
                root,
                cache_kind=cache_kind,
                input_identity_hash=input_identity_hash,
            )
            if loaded != outcome:
                raise HPOBridgeError(f"{cache_kind} outcome changed after receipt commit")
            return
        self._write_json(receipt_path, receipt, mode=stat.S_IRUSR)
        # Artifact first; the display mirror is reconstructible and never an
        # authority for resume/adoption.
        self._write_json(root / "trial_result.json", payload)

    def _prepare_execution_identity(
        self,
        bundle: RecipeBundle,
        config: Mapping[str, Any],
        context: TrialExecutionContext,
        trial_root: Path,
        runtime_identity: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        context_identity = context.to_dict()
        # The result/trial identity remains stable across explicitly charged
        # retries. The allocation-bound attempt ID is authenticated by its
        # separate absolute-deadline receipt.
        context_identity.pop("logical_attempt_id", None)
        payload = {
            "recipe_id": bundle.recipe_id,
            "recipe_content_hash": bundle.content_hash,
            "base_source_revision": bundle.base_source_revision,
            "source_patch_plugin_hash": bundle.source_patch_plugin_hash,
            "configuration_hash": canonical_hash(config),
            "dataset_fingerprint": canonical_hash({
                "dataset_identity": bundle.dataset_contract.identity,
                "dataset_revision": bundle.dataset_contract.revision,
                "visible_split_fingerprints": runtime_identity.get(
                    "dataset_split_fingerprints", {}
                ),
            }),
            "evaluator_fingerprint": bundle.evaluator_contract.fingerprint,
            "runtime_identity": dict(runtime_identity),
            "context": context_identity,
        }
        return self._prepare_local_identity(
            trial_root, payload, label="trial execution"
        )

    @staticmethod
    def _checkpoint_roles(source_adapter: TrainerAdapter, train_output: Path):
        artifacts = source_adapter.discover_checkpoints(train_output, hash_files=True)
        if any(item.role == "confirmation_selected" for item in artifacts):
            raise HPOBridgeError("terminal confirmation checkpoints cannot stand in for HPO best/progress")
        selection_role = source_adapter.spec.checkpoint_policy.selection_checkpoint_role
        unexpected_role = "metric_best" if selection_role == "fixed_endpoint" else "fixed_endpoint"
        if any(item.role == unexpected_role for item in artifacts):
            raise HPOBridgeError("checkpoint selection role differs from the declared policy")
        by_role = {
            role: tuple(item for item in artifacts if item.role == role)
            for role in (selection_role, "latest_progress")
        }
        ambiguous = {
            role: tuple(item.path for item in matches)
            for role, matches in by_role.items()
            if len(matches) > 1
        }
        if ambiguous:
            raise HPOBridgeError(
                "checkpoint discovery is ambiguous; each role must match at most "
                f"one artifact: {ambiguous}"
            )
        return (
            by_role[selection_role][0] if by_role[selection_role] else None,
            by_role["latest_progress"][0] if by_role["latest_progress"] else None,
        )

    @staticmethod
    def _checkpoint_evaluation_inputs(source_adapter: TrainerAdapter, checkpoint: Path) -> tuple[Path, ...]:
        """Expose a file checkpoint's declared metadata, never its whole parent.

        Directory checkpoints already include their metadata. Single-file
        checkpoints may use a separately declared sidecar for compatibility or
        scheduler coordinates; mounting only the model file hides that contract
        from an otherwise valid standalone evaluator.
        """
        paths = (checkpoint,)
        name = source_adapter.spec.checkpoint_policy.metadata_filename
        if checkpoint.is_dir() or name is None:
            return paths
        metadata = checkpoint.parent / name
        if metadata == checkpoint:
            return paths  # Embedded metadata are already covered by the checkpoint identity.
        if metadata.is_symlink():
            raise HPOBridgeError("evaluation checkpoint metadata cannot be a symlink")
        if not metadata.exists():
            return paths
        if (metadata.resolve() != metadata.absolute() or not metadata.is_file()
                or metadata.stat().st_size > 2**20):
            raise HPOBridgeError("evaluation checkpoint metadata must be a bounded regular file")
        return (*paths, metadata)

    def _snapshot_resume_checkpoint(
        self,
        source_adapter: TrainerAdapter,
        checkpoint: Path,
        snapshot_parent: Path,
    ) -> tuple[Path, Path]:
        """Copy mutable progress state to a hash-addressed, read-only input."""
        identity = _checkpoint_path_identity(checkpoint)
        if snapshot_parent.is_symlink():
            raise HPOBridgeError("resume checkpoint snapshot parent is unsafe")
        if snapshot_parent.exists():
            if not snapshot_parent.is_dir():
                raise HPOBridgeError("resume checkpoint snapshot parent is unsafe")
        else:
            try:
                ensure_directory_nofollow(snapshot_parent, mode=0o700)
            except OSError as exc:
                raise HPOBridgeError(
                    "resume checkpoint snapshot parent could not be created"
                ) from exc
        parent_metadata = snapshot_parent.stat()
        if (
            parent_metadata.st_uid != os.geteuid()
            or stat.S_IMODE(parent_metadata.st_mode)
            & (stat.S_IWGRP | stat.S_IWOTH)
        ):
            raise HPOBridgeError(
                "resume checkpoint snapshot parent ownership or permissions are unsafe"
            )
        snapshot_root = snapshot_parent / str(identity["sha256"])
        marker = snapshot_root / "snapshot_identity.json"
        destination = snapshot_root / checkpoint.name
        if snapshot_root.is_symlink():
            raise HPOBridgeError("resume checkpoint snapshot root is unsafe")
        if marker.exists() or marker.is_symlink():
            if marker.is_symlink() or not marker.is_file():
                raise HPOBridgeError("resume checkpoint snapshot identity is unsafe")
            try:
                recorded = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise HPOBridgeError("resume checkpoint snapshot is unreadable") from exc
            if (
                recorded != dict(identity)
                or destination.is_symlink()
                or not destination.exists()
            ):
                raise HPOBridgeError("resume checkpoint snapshot identity changed")
            if _checkpoint_path_identity(destination)["sha256"] != identity["sha256"]:
                raise HPOBridgeError("resume checkpoint snapshot content changed")
            return destination, snapshot_root

        if snapshot_root.exists() or snapshot_root.is_symlink():
            raise HPOBridgeError("partial resume checkpoint snapshot lacks identity")
        staging = snapshot_parent / (
            f".{identity['sha256']}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
        )
        try:
            staging.mkdir(mode=0o700)
        except OSError as exc:
            raise HPOBridgeError(
                "resume checkpoint snapshot staging directory could not be created"
            ) from exc
        staged_checkpoint = staging / checkpoint.name
        if checkpoint.is_dir():
            shutil.copytree(checkpoint, staged_checkpoint, symlinks=False)
        else:
            shutil.copy2(checkpoint, staged_checkpoint, follow_symlinks=False)
            metadata = checkpoint.parent / source_adapter.spec.checkpoint_policy.metadata_filename
            if metadata.is_file() and not metadata.is_symlink():
                shutil.copy2(metadata, staging / metadata.name, follow_symlinks=False)
        if _checkpoint_path_identity(staged_checkpoint)["sha256"] != identity["sha256"]:
            raise HPOBridgeError("resume checkpoint changed while it was snapshotted")
        self._write_json(
            staging / "snapshot_identity.json",
            dict(identity),
            mode=stat.S_IRUSR,
        )
        try:
            os.replace(staging, snapshot_root)
            self._fsync_directory(snapshot_parent)
        except OSError as exc:
            raise HPOBridgeError(
                "resume checkpoint snapshot could not be published"
            ) from exc
        return destination, snapshot_root

    def _validate_training_completion(
        self,
        source_adapter: TrainerAdapter,
        train_output: Path,
        marker: Path,
        *, confirmation_context=None, confirmation_seed=None,
    ):
        if marker.is_symlink() or not marker.is_file():
            raise HPOBridgeError("training completion marker is unsafe")
        try:
            recorded = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HPOBridgeError("training completion marker is unreadable") from exc
        return self._validate_training_completion_payload(
            source_adapter, train_output, recorded,
            confirmation_context=confirmation_context, confirmation_seed=confirmation_seed,
        )

    def _validate_training_completion_payload(
        self,
        source_adapter: TrainerAdapter,
        train_output: Path,
        recorded: Mapping[str, Any],
        *, confirmation_context=None, confirmation_seed=None,
    ):
        """Validate signed or mirrored completion data against checkpoint bytes."""
        if not isinstance(recorded, Mapping):
            raise HPOBridgeError("training completion marker is malformed")
        if confirmation_context is not None:
            from tao_automl.discovery.confirmation_checkpoint import confirmation_completion
            selected, expected = confirmation_completion(
                source_adapter, train_output, confirmation_context, confirmation_seed,
            )
            if any(recorded.get(key) != value for key, value in expected.items()):
                raise HPOBridgeError("completed terminal confirmation identity changed")
            return selected, None
        best, latest = self._checkpoint_roles(source_adapter, train_output)
        if best is None or latest is None:
            raise HPOBridgeError("completed training is missing best/progress checkpoints")
        expected = recorded.get("checkpoints")
        observed = {
            best.role: dict(_checkpoint_path_identity(Path(best.path))),
            "latest_progress": dict(_checkpoint_path_identity(Path(latest.path))),
        }
        if expected != observed:
            raise HPOBridgeError("completed training checkpoint identity changed")
        return best, latest

    def _resume_authenticated_training_completion(
        self,
        bundle: RecipeBundle,
        source_adapter: TrainerAdapter,
        root: Path,
        train_output: Path,
        marker: Path,
        *,
        receipt_kind: str,
        input_identity_hash: str,
        confirmation_context=None,
        confirmation_seed=None,
    ) -> tuple[Any, Any, CommandRunResult] | None:
        """Authenticate a completion marker or reconstruct it from authority state."""
        if confirmation_context is not None and receipt_kind != "phase_confirmation_training":
            raise HPOBridgeError("terminal confirmation completion is not an ordinary HPO resume policy")
        authenticated = self._load_authenticated_training_completion(
            bundle,
            root,
            receipt_kind=receipt_kind,
            input_identity_hash=input_identity_hash,
        )
        if authenticated is not None:
            from tao_automl.discovery.training_continuation import completed_output
            train_output = completed_output(root, authenticated[0], train_output)
        if marker.exists() or marker.is_symlink():
            if authenticated is None:
                raise HPOBridgeError(
                    "training completion marker has no authenticated command receipt"
                )
            best, latest = self._validate_training_completion(
                source_adapter, train_output, marker,
                confirmation_context=confirmation_context, confirmation_seed=confirmation_seed,
            )
            try:
                mirrored = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise HPOBridgeError("training completion marker is unreadable") from exc
            completion, result = authenticated
            if canonical_hash(mirrored) != canonical_hash(completion):
                raise HPOBridgeError(
                    "training completion marker differs from authenticated receipt"
                )
            return best, latest, result
        if authenticated is None:
            return None
        completion, result = authenticated
        best, latest = self._validate_training_completion_payload(
            source_adapter, train_output, completion,
            confirmation_context=confirmation_context, confirmation_seed=confirmation_seed,
        )
        # The worker-writable marker is only a reconstructible mirror.  The
        # receipt outside the sandbox remains the authority on every resume.
        self._write_json(marker, completion)
        return best, latest, result

    def _parent_resume_checkpoint(
        self,
        bundle: RecipeBundle,
        source_adapter: TrainerAdapter,
        context: TrialExecutionContext,
    ) -> Path | None:
        if context.resume_from_job_id is None:
            if context.resume_from_epoch is not None or context.resume_from_step is not None:
                raise HPOBridgeError("promotion resume offset has no parent job identity")
            return None
        fidelity_parameter = self.fidelity_parameter
        target = context.fidelity.get(fidelity_parameter) if fidelity_parameter else None
        budget_paths = source_adapter.spec.training_budget_config_paths
        offset = None
        offset_name = None
        if fidelity_parameter == budget_paths.get("max_epochs"):
            offset, offset_name = context.resume_from_epoch, "epoch"
        elif fidelity_parameter == budget_paths.get("max_steps"):
            offset, offset_name = context.resume_from_step, "step"
        if target is None or isinstance(target, bool) or not isinstance(target, (int, float)):
            raise HPOBridgeError(
                "promotion target omits a numeric adapter-declared fidelity"
            )
        if offset is not None and float(target) <= offset:
            raise HPOBridgeError(
                f"promotion target fidelity {target} does not advance past resume "
                f"{offset_name} {offset}"
            )
        parent_id = str(context.resume_from_job_id)
        if not parent_id or any(
            character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
            for character in parent_id
        ):
            raise HPOBridgeError("promotion parent job identity is not portable")
        parent_root = self._trial_directory(bundle, parent_id)
        marker = parent_root / "training_complete.json"
        identity = parent_root / "execution_identity.json"
        if identity.is_symlink() or not identity.is_file():
            raise HPOBridgeError(
                f"promotion parent {parent_id!r} has no completed training state"
            )
        try:
            parent_identity = json.loads(identity.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HPOBridgeError("promotion parent identity is unreadable") from exc
        if not isinstance(parent_identity, Mapping):
            raise HPOBridgeError("promotion parent identity is malformed")
        identity_hash = parent_identity.get("identity_hash")
        unsigned_identity = {
            name: value for name, value in parent_identity.items()
            if name != "identity_hash"
        }
        if (
            not isinstance(identity_hash, str)
            or canonical_hash(unsigned_identity) != identity_hash
        ):
            raise HPOBridgeError("promotion parent identity hash changed")
        completed = self._resume_authenticated_training_completion(
            bundle,
            source_adapter,
            parent_root,
            parent_root / "train",
            marker,
            receipt_kind="recipe_training",
            input_identity_hash=identity_hash,
        )
        if completed is None:
            raise HPOBridgeError(
                f"promotion parent {parent_id!r} has no authenticated training state"
            )
        _, latest, _ = completed
        compatibility = source_adapter.check_checkpoint_compatibility(Path(latest.path))
        if not compatibility.compatible:
            raise HPOBridgeError(
                f"promotion checkpoint is incompatible: {compatibility.reason}"
            )
        return Path(latest.path)

    def with_seed(self, seed: int) -> "CommandRecipeTrialEvaluator":
        """Return this evaluator bound to another training seed.

        Everything else is shared, so the copy runs the same commands under the
        same execution envelope. The controller uses it to train the unchanged
        baseline again and measure how much repeated runs differ.
        """
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("trial seed must be a non-negative integer")
        import copy

        clone = copy.copy(self)
        clone.seed = seed
        return clone

    def __call__(
        self,
        bundle: RecipeBundle,
        config: Mapping[str, Any],
        rec_id: int,
        faithful: bool,
    ) -> TrialOutcome:
        """Evaluate one micro-HPO recommendation through the command adapter."""
        return self.evaluate_for_phase(
            bundle, config, rec_id, faithful, phase="micro_hpo"
        )

    def interrupted_training_cost_evidence(self, bundle, workspace, trial):
        """Project sealed retry usage for research, without changing execution accounting."""
        from tao_automl.discovery.trial_costs import interrupted_training_costs

        return interrupted_training_costs(self, bundle, workspace, trial)

    def evaluate_for_phase(
        self,
        bundle: RecipeBundle,
        config: Mapping[str, Any],
        rec_id: int,
        faithful: bool,
        *,
        phase: str,
        logical_attempt_id: str | None = None,
    ) -> TrialOutcome:
        """Evaluate one recommendation under an explicit HPO phase label."""
        context = TrialExecutionContext(
            rec_id=rec_id,
            execution_id=f"{phase}-rec-{rec_id:06d}-window-000000",
            phase=phase,
            faithful=faithful,
            checkpoint_window=0,
            logical_attempt_id=logical_attempt_id,
        )
        return self.evaluate_recommendation(bundle, config, context)

    def evaluate_recommendation(
        self,
        bundle: RecipeBundle,
        config: Mapping[str, Any],
        context: TrialExecutionContext,
    ) -> TrialOutcome:
        """Execute one uniquely identified recommendation, including promotions."""
        if context.phase not in {"baseline_verification", "micro_hpo", "full_hpo"}:
            raise HPOBridgeError(f"unsupported recipe trial phase: {context.phase!r}")
        self._verify_materialized_source(bundle)
        execution_config, expected_model_fingerprint = _materialize_trial_model_identity(
            bundle, config,
        )
        boundary = self._holdout_boundary(bundle)
        try:
            boundary.assert_protected_config(
                bundle.resolved_base_config, execution_config
            )
            boundary.assert_training_validation_values(execution_config, label="trial fit configuration")
        except IsolationError as exc:
            raise HPOBridgeError(str(exc)) from exc
        source_adapter = self._adapter_for_bundle(
            bundle, model_fingerprint=expected_model_fingerprint,
        )
        accessible_training_splits = self._training_split_names(bundle)
        runtime_identity = self._verify_runtime_contract(
            bundle, source_adapter, accessible_training_splits
        )
        split_name, split_purpose = self._exploration_target(bundle)
        trial_root = self._trial_directory(bundle, context.execution_id)
        execution_identity = self._prepare_execution_identity(
            bundle, execution_config, context, trial_root, runtime_identity,
        )
        cached = self._load_authenticated_outcome(
            bundle,
            trial_root,
            cache_kind="recipe_trial",
            input_identity_hash=str(execution_identity["identity_hash"]),
        )
        if cached is not None:
            marker = trial_root / "training_complete.json"
            if cached.checkpoint_best or cached.checkpoint_latest or cached.status == "success":
                completed = self._resume_authenticated_training_completion(
                    bundle,
                    source_adapter,
                    trial_root,
                    trial_root / "train",
                    marker,
                    receipt_kind="recipe_training",
                    input_identity_hash=str(execution_identity["identity_hash"]),
                )
                if completed is None:
                    raise HPOBridgeError(
                        "authenticated trial outcome lacks authenticated training completion"
                    )
                best, latest, _ = completed
                if (
                    cached.checkpoint_best != best.path
                    or cached.checkpoint_latest != latest.path
                ):
                    raise HPOBridgeError(
                        "authenticated trial outcome checkpoint identity changed"
                    )
                if (
                    cached.checkpoint_best_identity is None
                    or cached.checkpoint_latest_identity is None
                ):
                    raise HPOBridgeError(
                        "authenticated trial outcome lacks checkpoint content attestations"
                    )
                return attest_trial_outcome_checkpoints(cached)
            return cached
        config_format = source_adapter.spec.config_format
        if config_format == "auto":
            suffix = Path(source_adapter.spec.base_config).suffix.lower()
            config_format = "json" if suffix == ".json" else "yaml"
        config_path = trial_root / f"config.{config_format}"
        serialized = self._serialized_config(execution_config, config_format)
        if config_path.exists() or config_path.is_symlink():
            if config_path.is_symlink() or not config_path.is_file():
                raise HPOBridgeError(
                    f"partial trial configuration is unsafe: {trial_root}"
                )
            if config_path.read_text(encoding="utf-8") != serialized:
                raise HPOBridgeError(f"partial trial configuration changed: {trial_root}")
        else:
            self._write_text(
                config_path, serialized, description="trial configuration"
            )
        attempt = self._prepare_logical_attempt_deadline(
            bundle,
            trial_root,
            input_identity_hash=str(execution_identity["identity_hash"]),
            logical_attempt_id=context.logical_attempt_id,
            allow_completed_lookup=callable(getattr(self.command_runner, "completed_result", None)),
        )
        started = time.monotonic()
        completion_marker = trial_root / "training_complete.json"
        completed_training = self._resume_authenticated_training_completion(
            bundle,
            source_adapter,
            trial_root,
            trial_root / "train",
            completion_marker,
            receipt_kind="recipe_training",
            input_identity_hash=str(execution_identity["identity_hash"]),
        )
        training_result: CommandRunResult
        debit_lookup = getattr(self.command_runner, "continuation_execution_debit", None)
        if (completed_training is None and callable(debit_lookup)
                and debit_lookup(attempt.attempt_id)):
            raise HPOBridgeError("evaluation continuation requires its authenticated completed-training receipt")
        if completed_training is not None:
            best, latest, training_result = completed_training
        else:
            from tao_automl.discovery.training_continuation import TrainingContinuation, TrainingAttemptLayout
            continuation = TrainingContinuation(self, bundle, trial_root, str(execution_identity["identity_hash"]))
            layout, attempt, recovery_only, pending = continuation.prepare(source_adapter, attempt)
            train_output = layout.output
            try:
                ensure_directory_nofollow(train_output, mode=0o700)
            except OSError as exc:
                raise HPOBridgeError("trial training output is unsafe") from exc
            prepared_training = self._prepared_remote_training(
                bundle, label=layout.label, identity={
                    "execution_id": context.execution_id,
                    "configuration_hash": canonical_hash(execution_config),
                })
            own_latest = (None if prepared_training or pending
                          else self._checkpoint_roles(source_adapter, train_output)[1])
            if own_latest is not None:
                compatibility = source_adapter.check_checkpoint_compatibility(
                    Path(own_latest.path)
                )
                if not compatibility.compatible:
                    raise HPOBridgeError(
                        "partial trial checkpoint is incompatible: "
                        f"{compatibility.reason}"
                    )
            resume_checkpoint = (
                layout.checkpoint if layout.checkpoint is not None
                else Path(own_latest.path) if own_latest is not None
                else self._parent_resume_checkpoint(bundle, source_adapter, context)
            )
            resume_mount: Path | None = layout.checkpoint_mount
            if resume_checkpoint is not None and layout.checkpoint is None:
                resume_checkpoint, resume_mount = self._snapshot_resume_checkpoint(
                    source_adapter,
                    resume_checkpoint,
                    trial_root / "resume-inputs",
                )
            command_context = {
                "faithful": int(context.faithful),
                "trial_id": context.rec_id,
                "execution_id": context.execution_id,
                "phase": context.phase,
                "split_name": split_name,
                "split_purpose": split_purpose.value,
                "seed": self.seed,
                "fold": -1,
                "resume_from_epoch": context.resume_from_epoch or 0,
                "resume_from_step": context.resume_from_step or 0,
                "early_stop_epoch": context.early_stop_epoch or 0,
            }
            invocation = source_adapter.build_training_command(
                config_path=config_path,
                output_dir=train_output,
                checkpoint=resume_checkpoint,
                extra_context=command_context,
            )
            read_only = [config_path]
            if resume_mount is not None:
                read_only.append(resume_mount)
            sandbox_argv, sandbox_environment = self._sandbox_command(
                bundle,
                source_adapter,
                invocation.argv,
                cwd=Path(invocation.cwd),
                declared_environment=invocation.environment,
                accessible_splits=accessible_training_splits,
                fit_with_exploration_validation=bool(source_adapter.spec.training_validation_inputs),
                writable_paths=(train_output,),
                read_only_paths=tuple(read_only),
                label=layout.label,
                identity={
                    "execution_id": context.execution_id,
                    "configuration_hash": canonical_hash(execution_config),
                },
            )
            train = continuation.execute(
                source_adapter, attempt, TrainingAttemptLayout(train_output, layout.label, resume_checkpoint, resume_mount),
                sandbox_argv, Path(invocation.cwd), sandbox_environment,
                prepared=prepared_training, recovery_only=recovery_only)
            wall = time.monotonic() - started
            if train.returncode != 0:
                (
                    resources,
                    resource_provenance,
                    execution_evidence,
                ) = self._resource_evidence(
                    wall, runner_results=(("training", train),)
                )
                outcome = TrialOutcome(
                    metrics={},
                    status="failure",
                    failure_reason=(
                        f"training command exited {train.returncode}: "
                        f"{(train.stderr or train.stdout)[-2000:]}"
                    ),
                    resource_usage=resources,
                    resource_provenance=resource_provenance,
                    execution_evidence=execution_evidence,
                )
                self._persist_authenticated_outcome(
                    bundle, trial_root, outcome,
                    cache_kind="recipe_trial",
                    input_identity_hash=str(execution_identity["identity_hash"]),
                )
                return outcome
            best, latest = self._checkpoint_roles(source_adapter, train_output)
            if best is None or latest is None:
                (
                    resources,
                    resource_provenance,
                    execution_evidence,
                ) = self._resource_evidence(
                    wall, runner_results=(("training", train),)
                )
                outcome = TrialOutcome(
                    metrics={}, status="failure",
                    failure_reason="training did not emit separate best/progress checkpoints",
                    resource_usage=resources,
                    resource_provenance=resource_provenance,
                    execution_evidence=execution_evidence,
                )
                self._persist_authenticated_outcome(
                    bundle, trial_root, outcome,
                    cache_kind="recipe_trial",
                    input_identity_hash=str(execution_identity["identity_hash"]),
                )
                return outcome
            best_identity = _checkpoint_path_identity(Path(best.path))
            latest_identity = _checkpoint_path_identity(Path(latest.path))
            completion_payload = {
                "execution_id": context.execution_id,
                "configuration_hash": canonical_hash(execution_config),
                "checkpoints": {
                    best.role: dict(best_identity),
                    "latest_progress": dict(latest_identity),
                },
            }
            if train_output != trial_root / "train":
                completion_payload["training_output_relative"] = train_output.relative_to(trial_root).as_posix()
            self._persist_authenticated_training_completion(
                bundle,
                trial_root,
                completion_payload,
                train,
                receipt_kind="recipe_training",
                input_identity_hash=str(execution_identity["identity_hash"]),
            )
            self._write_json(completion_marker, completion_payload)
            training_result = train
        if completed_training is not None:
            best_identity = _checkpoint_path_identity(Path(best.path))
            latest_identity = _checkpoint_path_identity(Path(latest.path))
        if attempt.monotonic_deadline <= time.monotonic():
            retire = getattr(self.command_runner, "retire_completed_training_attempt", None)
            if callable(retire):
                retire(attempt.attempt_id, training_result.execution_evidence,
                       self.execution_envelope.total_wall_time_seconds)
                from tao_automl.discovery.recovery import DeferredEvaluationError
                raise DeferredEvaluationError(
                    "completed training retained; a distinct budget-bound evaluation attempt is required"
                )
        if self.problem is not None and len(self.problem.validation_policy.exploration_split_names) > 1:
            outcome = self._evaluate_exploration_splits(
                bundle, source_adapter, config_path, trial_root, best.path,
                latest.path, attempt, execution_identity, context.phase,
                training_result=training_result, started=started,
                extra_context={"faithful": int(context.faithful), "trial_id": context.rec_id,
                               "execution_id": context.execution_id},
            )
            self._persist_authenticated_outcome(
                bundle, trial_root, outcome, cache_kind="recipe_trial",
                input_identity_hash=str(execution_identity["identity_hash"]),
            )
            return outcome
        from tao_automl.discovery.evaluation_attempts import EvaluationAttempts
        evaluation_attempts = EvaluationAttempts(
            self, bundle, trial_root, str(execution_identity["identity_hash"]), best_identity,
            output=trial_root / "evaluation", label="recipe-evaluation", training_result=training_result)
        evaluation_layout, evaluation_attempt, recovery_only, prepared = evaluation_attempts.prepare(attempt)
        eval_output = evaluation_layout.output
        try:
            ensure_directory_nofollow(eval_output, mode=0o700)
        except OSError as exc:
            raise HPOBridgeError("trial evaluation output is unsafe") from exc
        from tao_automl.discovery.evaluation_config_repair import prepare_config as prepare_evaluation_config
        evaluation_config_path = prepare_evaluation_config(
            self, bundle, source_adapter, execution_config, config_path, best.path, best_identity,
            training_result, context, evaluation_attempts)
        from .evaluation_config_repair import prepare_training_only_config
        evaluation_config_path = prepare_training_only_config(
            self, bundle, source_adapter, evaluation_config_path)
        evaluation = source_adapter.build_evaluation_command(
            config_path=evaluation_config_path,
            output_dir=eval_output,
            checkpoint=Path(best.path),
            extra_context={
                "faithful": int(context.faithful), "trial_id": context.rec_id,
                "execution_id": context.execution_id,
                "phase": context.phase, "split_name": split_name,
                "split_purpose": split_purpose.value,
                "seed": self.seed, "fold": -1,
                "resume_from_epoch": context.resume_from_epoch or 0,
                "resume_from_step": context.resume_from_step or 0,
                "early_stop_epoch": context.early_stop_epoch or 0,
            },
        )
        sandbox_argv, sandbox_environment = self._sandbox_command(
            bundle,
            source_adapter,
            evaluation.argv,
            cwd=Path(evaluation.cwd),
            declared_environment=evaluation.environment,
            accessible_splits=(split_name,),
            reference_evaluation_split=split_name,
            writable_paths=(eval_output,),
            read_only_paths=(evaluation_config_path, *self._checkpoint_evaluation_inputs(
                source_adapter, Path(best.path))),
            label=evaluation_layout.label,
            identity={
                "execution_id": context.execution_id,
                "checkpoint_sha256": best_identity["sha256"],
                "split_name": split_name,
            },
        )
        evaluated = evaluation_attempts.execute(
            evaluation_attempt, evaluation_layout,
            sandbox_argv,
            Path(evaluation.cwd),
            sandbox_environment,
            recovery_only=recovery_only, prepared=prepared,
        )
        wall = time.monotonic() - started
        authenticate_checkpoint_content(
            best.path, best_identity, label="metric-best post-evaluation",
        )
        authenticate_checkpoint_content(
            latest.path, latest_identity, label="latest-progress post-evaluation",
        )
        if evaluated.returncode != 0:
            (
                resources,
                resource_provenance,
                execution_evidence,
            ) = self._resource_evidence(
                wall,
                best.path,
                latest.path,
                runner_results=(
                    ("training", training_result),
                    ("evaluation", evaluated),
                ),
            )
            outcome = TrialOutcome(
                metrics={}, status="failure",
                failure_reason=f"evaluation command exited {evaluated.returncode}: {(evaluated.stderr or evaluated.stdout)[-2000:]}",
                resource_usage=resources,
                resource_provenance=resource_provenance,
                execution_evidence=execution_evidence,
                checkpoint_best=best.path,
                checkpoint_latest=latest.path,
                checkpoint_best_identity=best_identity,
                checkpoint_latest_identity=latest_identity,
            )
            self._persist_authenticated_outcome(
                bundle, trial_root, outcome,
                cache_kind="recipe_trial",
                input_identity_hash=str(execution_identity["identity_hash"]),
            )
            return outcome
        parsed = source_adapter.parse_result(
            stdout=evaluated.stdout,
            stderr=evaluated.stderr,
            output_dir=eval_output,
        )
        resources, resource_provenance, execution_evidence = self._resource_evidence(
            wall,
            best.path,
            latest.path,
            trainer_profile=parsed.resource_usage,
            trainer_provenance=parsed.resource_provenance,
            runner_results=(
                ("training", training_result),
                ("evaluation", evaluated),
            ),
        )
        outcome = TrialOutcome(
            metrics=dict(parsed.metrics),
            resource_usage=resources,
            resource_provenance=resource_provenance,
            checkpoint_best=best.path,
            checkpoint_latest=latest.path,
            checkpoint_best_identity=best_identity,
            checkpoint_latest_identity=latest_identity,
            slice_metrics=parsed.slice_metrics,
            learning_curve=tuple(point.to_dict() for point in parsed.learning_curve),
            execution_evidence=execution_evidence,
        )
        self._persist_authenticated_outcome(
            bundle, trial_root, outcome,
            cache_kind="recipe_trial",
            input_identity_hash=str(execution_identity["identity_hash"]),
        )
        return outcome

    def evaluate_checkpoint(
        self,
        bundle: RecipeBundle,
        config: Mapping[str, Any],
        checkpoint: str | Path,
        *,
        phase: str = "baseline_verification",
        logical_attempt_id: str | None = None,
        _recovery=None,
    ) -> TrialOutcome:
        """Evaluate a supplied compatible checkpoint without retraining it."""
        if phase != "baseline_verification" and (phase != "full_hpo_checkpoint_recovery" or _recovery is None):
            raise HPOBridgeError(
                "direct checkpoint evaluation is restricted to baseline verification"
            )
        if _recovery is not None and phase != "full_hpo_checkpoint_recovery":
            raise HPOBridgeError("completed-fit authority cannot be used for baseline or final evaluation")
        self._verify_materialized_source(bundle)
        execution_config, expected_model_fingerprint = _materialize_trial_model_identity(
            bundle, config,
        )
        boundary = self._holdout_boundary(bundle)
        try:
            boundary.assert_protected_config(
                bundle.resolved_base_config, execution_config
            )
        except IsolationError as exc:
            raise HPOBridgeError(str(exc)) from exc
        source_adapter = self._adapter_for_bundle(
            bundle, model_fingerprint=expected_model_fingerprint,
        )
        split_name, split_purpose = self._exploration_target(bundle)
        runtime_identity = self._verify_runtime_contract(
            bundle, source_adapter, (
                self.problem.validation_policy.exploration_split_names
                if self.problem is not None else (split_name,)
            )
        )
        checkpoint_path = Path(checkpoint).expanduser().resolve()
        compatibility = source_adapter.check_checkpoint_compatibility(checkpoint_path)
        if not compatibility.compatible:
            raise HPOBridgeError(
                f"baseline checkpoint is incompatible: {compatibility.reason}"
            )
        root = self._prepare_output_directory(
            bundle, "checkpoint-evaluations", phase
        )
        assert root is not None
        checkpoint_identity = _checkpoint_path_identity(checkpoint_path)
        evaluation_config = execution_config
        if _recovery is not None:
            from .completed_fit_recovery import validate_recovery_authority
            evaluation_config = validate_recovery_authority(
                self, _recovery, bundle, execution_config, checkpoint_path)
        execution_identity = self._prepare_local_identity(
            root,
            {
                "recipe_id": bundle.recipe_id,
                "recipe_content_hash": bundle.content_hash,
                "configuration_hash": canonical_hash(execution_config),
                "runtime_identity": dict(runtime_identity),
                "phase": phase,
                "split_name": split_name,
                "split_purpose": split_purpose.value,
                "checkpoint": dict(checkpoint_identity),
                **({"completed_fit_recovery": _recovery.policy_hash,
                    "evaluation_configuration_hash": canonical_hash(evaluation_config)} if _recovery is not None else {}),
            },
            label="baseline checkpoint evaluation",
        )
        cached = self._load_authenticated_outcome(
            bundle,
            root,
            cache_kind="baseline_checkpoint_evaluation",
            input_identity_hash=str(execution_identity["identity_hash"]),
        )
        if cached is not None:
            if (
                cached.checkpoint_best != checkpoint_identity["path"]
                or cached.checkpoint_latest is not None
            ):
                raise HPOBridgeError(
                    "authenticated baseline outcome checkpoint identity changed"
                )
            return cached
        serialized_format = source_adapter.spec.config_format
        if serialized_format == "auto":
            serialized_format = (
                "json"
                if Path(source_adapter.spec.base_config).suffix.lower() == ".json"
                else "yaml"
            )
        serialized = self._serialized_config(evaluation_config, serialized_format)
        config_path = root / f"config.{serialized_format}"
        if config_path.exists() or config_path.is_symlink():
            if config_path.is_symlink() or not config_path.is_file():
                raise HPOBridgeError(
                    "persisted baseline checkpoint evaluation config is unsafe"
                )
            if config_path.read_text(encoding="utf-8") != serialized:
                raise HPOBridgeError(
                    "persisted baseline checkpoint evaluation config changed"
                )
        else:
            self._write_text(
                config_path,
                serialized,
                description="baseline checkpoint evaluation configuration",
            )
        attempt = self._prepare_logical_attempt_deadline(
            bundle, root,
            input_identity_hash=str(execution_identity["identity_hash"]),
            logical_attempt_id=logical_attempt_id,
            allow_completed_lookup=callable(getattr(self.command_runner, "completed_result", None)),
        )
        started = time.monotonic()
        if self.problem is not None and len(self.problem.validation_policy.exploration_split_names) > 1:
            outcome = self._evaluate_exploration_splits(
                bundle, source_adapter, config_path, root, str(checkpoint_path),
                None, attempt, execution_identity, phase, started=started,
            )
            self._persist_authenticated_outcome(
                bundle, root, outcome, cache_kind="baseline_checkpoint_evaluation",
                input_identity_hash=str(execution_identity["identity_hash"]),
            )
            return outcome
        from tao_automl.discovery.evaluation_attempts import EvaluationAttempts
        evaluation_attempts = EvaluationAttempts(
            self, bundle, root, str(execution_identity["identity_hash"]), checkpoint_identity,
            output=root / "evaluation", label="baseline-checkpoint-evaluation")
        evaluation_layout, evaluation_attempt, recovery_only, prepared = evaluation_attempts.prepare(attempt)
        output = evaluation_layout.output
        try:
            ensure_directory_nofollow(output, mode=0o700)
        except OSError as exc:
            raise HPOBridgeError(
                "baseline checkpoint evaluation output is unsafe"
            ) from exc
        invocation = source_adapter.build_evaluation_command(
            config_path=config_path,
            output_dir=output,
            checkpoint=checkpoint_path,
            extra_context={
                "faithful": 1,
                "trial_id": 0,
                "phase": phase,
                "split_name": split_name,
                "split_purpose": split_purpose.value,
                "seed": self.seed,
                "fold": -1,
            },
        )
        sandbox_argv, sandbox_environment = self._sandbox_command(
            bundle,
            source_adapter,
            invocation.argv,
            cwd=Path(invocation.cwd),
            declared_environment=invocation.environment,
            accessible_splits=(split_name,),
            reference_evaluation_split=split_name,
            writable_paths=(output,),
            read_only_paths=(config_path, *self._checkpoint_evaluation_inputs(source_adapter, checkpoint_path)),
            label=evaluation_layout.label,
            identity={
                "checkpoint_path": str(checkpoint_path),
                "runtime_identity": dict(runtime_identity),
            },
        )
        evaluated = evaluation_attempts.execute(
            evaluation_attempt, evaluation_layout,
            sandbox_argv,
            Path(invocation.cwd),
            sandbox_environment,
            recovery_only=recovery_only, prepared=prepared,
        )
        wall = time.monotonic() - started
        if evaluated.returncode != 0:
            (
                resources,
                resource_provenance,
                execution_evidence,
            ) = self._resource_evidence(
                wall,
                str(checkpoint_path),
                runner_results=(("evaluation", evaluated),),
            )
            outcome = TrialOutcome(
                metrics={},
                status="failure",
                failure_reason=(
                    f"baseline evaluation command exited {evaluated.returncode}: "
                    f"{(evaluated.stderr or evaluated.stdout)[-2000:]}"
                ),
                resource_usage=resources,
                resource_provenance=resource_provenance,
                execution_evidence=execution_evidence,
                checkpoint_best=str(checkpoint_path),
            )
        else:
            parsed = source_adapter.parse_result(
                stdout=evaluated.stdout,
                stderr=evaluated.stderr,
                output_dir=output,
            )
            (
                resources,
                resource_provenance,
                execution_evidence,
            ) = self._resource_evidence(
                wall,
                str(checkpoint_path),
                trainer_profile=parsed.resource_usage,
                trainer_provenance=parsed.resource_provenance,
                runner_results=(("evaluation", evaluated),),
            )
            outcome = TrialOutcome(
                metrics=dict(parsed.metrics),
                resource_usage=resources,
                resource_provenance=resource_provenance,
                checkpoint_best=str(checkpoint_path),
                slice_metrics=parsed.slice_metrics,
                learning_curve=tuple(
                    point.to_dict() for point in parsed.learning_curve
                ),
                execution_evidence=execution_evidence,
            )
        self._persist_authenticated_outcome(
            bundle, root, outcome,
            cache_kind="baseline_checkpoint_evaluation",
            input_identity_hash=str(execution_identity["identity_hash"]),
        )
        return outcome

    def _evaluate_exploration_splits(
        self, bundle, source_adapter, config_path, root, checkpoint, latest,
        attempt, execution_identity, phase, *, started, training_result=None,
        extra_context=None,
    ) -> TrialOutcome:
        """Evaluate every declared fold on one checkpoint under one deadline.

        Each physical evaluation has a split-bound authenticated receipt. A
        preemption between folds therefore reuses completed folds without
        retraining or spending their evaluation budget twice.
        """
        policy = self.problem.validation_policy
        best_identity = _checkpoint_path_identity(Path(checkpoint))
        latest_identity = _checkpoint_path_identity(Path(latest)) if latest else None
        runner_results = [("training", training_result)] if training_result else []
        observations = {}
        split_outcomes = []
        slices = {}
        curves = ()
        failure = None
        for split_name in policy.exploration_split_names:
            split = bundle.dataset_contract.split(split_name)
            if split.purpose.is_test or split.purpose == SplitPurpose.CONFIRMATION_VALIDATION:
                raise HPOBridgeError("exploration protocol contains a forbidden holdout")
            self._verify_runtime_contract(bundle, source_adapter, (split_name,))
            output = self._prepare_output_directory(
                bundle, *root.relative_to(Path(bundle.output_root)).parts,
                f"evaluation-{split_name}",
            )
            split_identity = canonical_hash({
                "execution_identity": execution_identity["identity_hash"],
                "split_name": split_name, "split_fingerprint": split.fingerprint,
                "aggregation": policy.exploration_aggregation.value,
                "checkpoint": best_identity,
            })
            cached = self._load_authenticated_outcome(
                bundle, output, cache_kind="exploration_split_evaluation",
                input_identity_hash=split_identity,
            )
            if cached is None:
                from tao_automl.discovery.evaluation_attempts import EvaluationAttempts
                evaluation_attempts = EvaluationAttempts(
                    self, bundle, root, str(execution_identity["identity_hash"]), best_identity,
                    output=output, label=f"exploration-{split_name}")
                evaluation_layout, evaluation_attempt, recovery_only, prepared = evaluation_attempts.prepare(attempt)
                physical_output = evaluation_layout.output
                ensure_directory_nofollow(physical_output, mode=0o700)
                invocation = source_adapter.build_evaluation_command(
                    config_path=config_path, output_dir=physical_output, checkpoint=Path(checkpoint),
                    extra_context={"phase": phase, "split_name": split_name,
                                   "split_purpose": split.purpose.value, "seed": self.seed,
                                   "fold": -1, "faithful": 1, "trial_id": 0,
                                   **(extra_context or {})},
                )
                argv, environment = self._sandbox_command(
                    bundle, source_adapter, invocation.argv, cwd=Path(invocation.cwd),
                    declared_environment=invocation.environment,
                    accessible_splits=(split_name,), writable_paths=(physical_output,),
                    reference_evaluation_split=split_name,
                    read_only_paths=(config_path, *self._checkpoint_evaluation_inputs(
                        source_adapter, Path(checkpoint))),
                    label=evaluation_layout.label, identity={"split_identity": split_identity},
                )
                split_started = time.monotonic()
                evaluated = evaluation_attempts.execute(
                    evaluation_attempt, evaluation_layout, argv, Path(invocation.cwd), environment,
                    recovery_only=recovery_only, prepared=prepared)
                parse_failure = None
                parsed = None
                if evaluated.returncode == 0:
                    try:
                        parsed = source_adapter.parse_result(
                            stdout=evaluated.stdout, stderr=evaluated.stderr, output_dir=physical_output,
                        )
                    except (ValueError, OSError) as exc:
                        parse_failure = f"split {split_name} metric parsing failed: {exc}"
                resources, provenance, evidence = self._resource_evidence(
                    time.monotonic() - split_started, checkpoint,
                    trainer_profile=parsed.resource_usage if parsed else None,
                    trainer_provenance=parsed.resource_provenance if parsed else None,
                    runner_results=(("evaluation", evaluated),),
                )
                split_failure = parse_failure or (
                    f"split {split_name} evaluation exited {evaluated.returncode}"
                    if evaluated.returncode else None
                )
                cached = TrialOutcome(
                    metrics=dict(parsed.metrics) if parsed else {},
                    status="failure" if split_failure else "success", failure_reason=split_failure,
                    resource_usage=resources, resource_provenance=provenance,
                    execution_evidence={**evidence, "split_command_resource_receipt": canonical_json({
                        "resource_usage": evaluated.resource_usage.to_dict(),
                        "resource_provenance": dict(evaluated.resource_provenance),
                        "execution_evidence": dict(evaluated.execution_evidence),
                    })}, checkpoint_best=checkpoint,
                    checkpoint_best_identity=best_identity,
                    slice_metrics=parsed.slice_metrics if parsed else {},
                    learning_curve=tuple(point.to_dict() for point in parsed.learning_curve) if parsed else (),
                )
                authenticate_checkpoint_content(checkpoint, best_identity, label="split evaluation")
                self._persist_authenticated_outcome(
                    bundle, output, cached, cache_kind="exploration_split_evaluation",
                    input_identity_hash=split_identity,
                )
            authenticate_checkpoint_content(checkpoint, best_identity, label="cached split evaluation")
            command_receipt = json.loads(cached.execution_evidence["split_command_resource_receipt"])
            split_outcomes.append(cached)
            runner_results.append((f"evaluation.{split_name}", CommandRunResult(
                returncode=0 if cached.status == "success" else 1,
                resource_usage=ResourceProfile.from_dict(command_receipt["resource_usage"]),
                resource_provenance=command_receipt["resource_provenance"],
                execution_evidence=command_receipt["execution_evidence"],
            )))
            if cached.status != "success":
                failure = cached.failure_reason
                break
            observations[split_name] = dict(cached.metrics)
            slices.update({f"{split_name}.{name}": values for name, values in cached.slice_metrics.items()})
            # Do not average incompatible curves; keep the first curve labeled
            # by its declared split and preserve all endpoint observations.
            if not curves:
                curves = cached.learning_curve
        metrics = {}
        if failure is None:
            try:
                metrics = aggregate_exploration_metrics(
                    observations, (self.problem.primary_metric, *self.problem.secondary_metrics),
                    policy.exploration_aggregation,
                )
            except ValueError as exc:
                failure = str(exc)
        profile = ResourceProfile()
        complete_fields = set(split_outcomes[0].resource_provenance) if split_outcomes else set()
        for measured in split_outcomes:
            profile = profile.plus(measured.resource_usage)
            complete_fields.intersection_update(measured.resource_provenance)
        # These commands are sequential evaluations, not a composition that
        # simultaneously requires the sum of each recipe's device count.
        profile = replace(profile, **{
            name: max((getattr(item.resource_usage, name) for item in split_outcomes
                       if getattr(item.resource_usage, name) is not None), default=None)
            for name in ("accelerator_count", "cpu_count")
        })
        resources, provenance, evidence = self._resource_evidence(
            time.monotonic() - started, checkpoint, latest, runner_results=runner_results,
            trainer_profile=profile,
            trainer_provenance={name: "authenticated_split_aggregation:" + canonical_hash([
                measured.resource_provenance[name] for measured in split_outcomes
            ]) for name in complete_fields},
        )
        if latest:
            authenticate_checkpoint_content(latest, latest_identity, label="latest post-fold evaluation")
        return TrialOutcome(
            metrics=metrics, split_metrics=observations,
            status="failure" if failure else "success", failure_reason=failure,
            resource_usage=resources, resource_provenance=provenance, execution_evidence=evidence,
            checkpoint_best=checkpoint, checkpoint_latest=latest,
            checkpoint_best_identity=best_identity, checkpoint_latest_identity=latest_identity,
            slice_metrics=slices, learning_curve=curves,
        )

    def _run(
        self,
        argv: Sequence[str],
        cwd: Path,
        declared_environment: Mapping[str, str],
        *,
        attempt: LogicalAttemptDeadline | None = None,
        completed_only: bool = False,
        terminal_only: bool = False,
        retired_pending_only: bool = False,
        evaluation_recovery: Mapping[str, Any] | None = None,
        training_recovery: bool = False,
    ) -> CommandRunResult | None:
        """Dispatch the exact sandbox argv through the trusted runner boundary."""
        command_timeout = self.timeout_seconds
        if sum((completed_only, terminal_only, retired_pending_only)) > 1:
            raise HPOBridgeError("command observation requires one exact lookup mode")
        lookup_only = completed_only or terminal_only or retired_pending_only
        method = ("retired_pending_result" if retired_pending_only
                  else "terminal_result" if terminal_only else "completed_result")
        completed_lookup = getattr(self.command_runner, method, None)
        if lookup_only and not callable(completed_lookup):
            return None
        if attempt is not None and not lookup_only:
            command_timeout = attempt.monotonic_deadline - time.monotonic()
            if command_timeout <= 0:
                raise RetryableTrialError(
                    "trainer execution envelope was exhausted before the next command"
                )
            command_timeout = min(command_timeout, self.timeout_seconds)
        environment = {
            name: os.environ[name] for name in self.environment_allowlist if name in os.environ
        }
        environment.update({str(key): str(value) for key, value in declared_environment.items()})
        request = CommandRunRequest(
            argv=tuple(argv),
            cwd=cwd.resolve(),
            environment=environment,
            timeout_seconds=command_timeout,
            max_output_bytes=self.max_output_bytes,
            logical_attempt_id=(attempt.attempt_id if attempt is not None else None),
            logical_deadline_epoch_seconds=(
                attempt.deadline_epoch_seconds if attempt is not None else None
            ),
            logical_time_limit_seconds=(
                self.execution_envelope.total_wall_time_seconds
                if attempt is not None else None
            ),
            logical_execution_budget_seconds=(
                self.execution_envelope.total_wall_time_seconds
                if attempt is not None and self.controller_queue_wait_seconds else None
            ),
        )
        try:
            runner_method = completed_lookup if lookup_only else getattr(self.command_runner, "run", None)
            evaluation_runner = getattr(self.command_runner, "run_evaluation", None)
            training_runner = getattr(self.command_runner, "run_training", None)
            if not lookup_only and evaluation_recovery is not None and callable(evaluation_runner):
                result = evaluation_runner(request, **evaluation_recovery)
            elif not lookup_only and training_recovery and callable(training_runner):
                result = training_runner(request)
            else:
                result = (
                    runner_method(request)
                    if callable(runner_method)
                    else self.command_runner(request)
                )
        except subprocess.TimeoutExpired as exc:
            raise RetryableTrialError(
                "trainer command exhausted the shared logical-attempt deadline "
                f"after at most {command_timeout:g} seconds"
            ) from exc
        except SubprocessOutputLimitExceeded as exc:
            raise HPOBridgeError(
                "trainer command exceeded the trusted runner's bounded "
                f"{exc.stream} capture limit of {exc.limit_bytes} bytes"
            ) from exc
        if result is None and lookup_only:
            return None
        if not isinstance(result, CommandRunResult):
            raise HPOBridgeError(
                "trusted command runner must return CommandRunResult"
            )
        overflow = text_output_overflow(
            result.stdout,
            result.stderr,
            request.max_output_bytes,
        )
        if overflow is not None:
            stream, size = overflow
            raise HPOBridgeError(
                "trusted command runner violated the authenticated output "
                f"limit: {stream} returned {size} bytes, limit "
                f"{request.max_output_bytes}"
            )
        # Receipt-only lookup does not execute or renew the original request,
        # so a completed result remains readable after its original deadline.
        if (
            attempt is not None
            and not lookup_only
            and time.monotonic() > attempt.monotonic_deadline
        ):
            raise RetryableTrialError(
                "trusted command runner returned after the shared logical-attempt deadline"
            )
        return result


class CommandRecipePhaseEvaluator(CommandRecipeTrialEvaluator):
    """Trusted command-adapter evaluator for confirmation and frozen final phases.

    Confirmation launches a fresh seeded training run. Final evaluation accepts
    only the metric-best checkpoint frozen in the selection manifest. Trainers
    opt in by placing the typed context placeholders in their command templates.
    """

    supports_selected_training_context = True

    _FOLD_PARTITION_MANIFEST = "partition_manifest.json"
    _FOLD_PARTITION_FIELDS = frozenset({
        "version",
        "request_identity",
        "membership_algorithm",
        "source_membership_fingerprint",
        "source_count",
        "training_membership_fingerprint",
        "training_count",
        "confirmation_membership_fingerprint",
        "confirmation_count",
    })
    _FOLD_PARTITION_EVIDENCE = "trusted_fold_partition_identity"
    _TRAINING_FOLD_EVIDENCE = "trusted_fold_training_artifacts_sha256"
    _EVALUATION_FOLD_EVIDENCE = "trusted_fold_confirmation_artifacts_sha256"

    @staticmethod
    def _declares(template, field: str) -> bool:
        marker = "{" + field + "}"
        return any(marker in value for value in (
            *template.argv, template.cwd, *template.environment.values(),
        ))

    @classmethod
    def _declares_generated_fold_contract(cls, template) -> bool:
        return cls._declares(template, "fold_manifest") or all(
            cls._declares(template, field)
            for field in ("fold", "fold_seed", "fold_count")
        )

    def _generated_fold_contract(
        self,
        bundle: RecipeBundle,
        *,
        split_name: str,
        split_fingerprint: str,
        fold: int | None,
        fold_seed: int | None,
        fold_count: int | None,
    ) -> Mapping[str, Any] | None:
        policy = self.problem.validation_policy if self.problem is not None else None
        generated = bool(
            policy is not None
            and policy.generate_confirmation_folds
            and fold is not None
            and split_name in policy.exploration_split_names
        )
        if not generated:
            if fold_seed is not None or fold_count is not None:
                raise HPOBridgeError(
                    "fold seed/count are valid only for generated confirmation folds"
                )
            return None
        assert policy is not None and fold is not None
        expected_seed = policy.deterministic_fold_seed
        expected_count = policy.folds
        supplied_seed = expected_seed if fold_seed is None else fold_seed
        supplied_count = expected_count if fold_count is None else fold_count
        if supplied_seed != expected_seed or supplied_count != expected_count:
            raise HPOBridgeError(
                "generated confirmation fold parameters differ from ValidationPolicy"
            )
        if not 0 <= fold < expected_count:
            raise HPOBridgeError(
                f"generated confirmation fold {fold} is outside [0, {expected_count})"
            )
        assignment = {
            "dataset_identity": bundle.dataset_contract.identity,
            "dataset_revision": bundle.dataset_contract.revision,
            "source_split_name": split_name,
            "source_split_fingerprint": split_fingerprint,
            "fold_seed": expected_seed,
            "fold_count": expected_count,
            "fold_index": fold,
        }
        return {
            "version": 1,
            "generated": True,
            "partition_algorithm": "trainer_adapter_deterministic_fold_v1",
            **assignment,
            "assignment_identity": canonical_hash(assignment),
        }

    @staticmethod
    def _generated_fold_artifact_paths(
        root: Path, role: str, artifact_count: int,
    ) -> tuple[Path, ...]:
        return tuple(
            root / "fold-partitions" / role / f"artifact-{index:04d}"
            for index in range(artifact_count)
        )

    @staticmethod
    def _generated_fold_storage_root(
        bundle: RecipeBundle,
        fold_contract: Mapping[str, Any],
        phase_identity_hash: str,
    ) -> Path:
        token = canonical_hash({
            "assignment_identity": fold_contract["assignment_identity"],
            "phase_identity_hash": phase_identity_hash,
        })
        root = CommandRecipeTrialEvaluator._prepare_output_directory(
            bundle, "trusted-generated-folds", token
        )
        assert root is not None
        return root

    @staticmethod
    def _fold_artifact_identity(path: Path, *, expected_kind: str) -> Mapping[str, Any]:
        if path.is_symlink():
            raise HPOBridgeError("trusted fold partition artifact cannot be a symlink")
        if expected_kind == "file" and not path.is_file():
            raise HPOBridgeError("trusted fold partition artifact kind changed")
        if expected_kind == "directory" and not path.is_dir():
            raise HPOBridgeError("trusted fold partition artifact kind changed")
        identity = _checkpoint_path_identity(path)
        return MappingProxyType({
            "kind": expected_kind,
            "sha256": identity["sha256"],
            "size_bytes": identity["size_bytes"],
        })

    @classmethod
    def _load_fold_partition_manifest(
        cls, partition_root: Path, *, request_identity: str, require_read_only: bool = True,
    ) -> Mapping[str, Any]:
        path = partition_root / cls._FOLD_PARTITION_MANIFEST
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024:
            raise HPOBridgeError("trusted fold partition manifest is absent or unsafe")
        if require_read_only and stat.S_IMODE(path.stat().st_mode) & (
            stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
        ):
            raise HPOBridgeError("trusted fold partition manifest is writable")

        def exact_object(pairs):
            value: dict[str, Any] = {}
            for name, item in pairs:
                if name in value:
                    raise ValueError(f"duplicate partition manifest field: {name}")
                value[name] = item
            return value

        try:
            manifest = json.loads(
                path.read_text(encoding="utf-8"), object_pairs_hook=exact_object
            )
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            raise HPOBridgeError(f"trusted fold partition manifest is invalid: {exc}") from exc
        if not isinstance(manifest, Mapping) or set(manifest) != cls._FOLD_PARTITION_FIELDS:
            raise HPOBridgeError(
                "trusted fold partition manifest has missing or unknown fields"
            )
        if manifest["version"] != 1 or isinstance(manifest["version"], bool):
            raise HPOBridgeError("trusted fold partition manifest version must be 1")
        if manifest["request_identity"] != request_identity:
            raise HPOBridgeError("trusted fold partition belongs to another request")
        if not isinstance(manifest["membership_algorithm"], str) or not manifest[
            "membership_algorithm"
        ]:
            raise HPOBridgeError("trusted fold membership algorithm is absent")
        for name in (
            "source_membership_fingerprint",
            "training_membership_fingerprint",
            "confirmation_membership_fingerprint",
        ):
            value = manifest[name]
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise HPOBridgeError(f"trusted fold {name} must be lowercase sha256")
        for name in ("source_count", "training_count", "confirmation_count"):
            value = manifest[name]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise HPOBridgeError(f"trusted fold {name} must be a positive integer")
        if manifest["training_count"] + manifest["confirmation_count"] != manifest[
            "source_count"
        ]:
            raise HPOBridgeError("trusted fold partitions do not cover the source count")
        if manifest["training_membership_fingerprint"] == manifest[
            "confirmation_membership_fingerprint"
        ]:
            raise HPOBridgeError("trusted fold partitions are not distinct")
        return MappingProxyType(dict(manifest))

    def _validate_generated_fold_partitions(
        self,
        bundle: RecipeBundle,
        root: Path,
        fold_contract: Mapping[str, Any],
        *,
        expected: Mapping[str, str] | None = None,
        require_read_only: bool = True,
    ) -> tuple[Mapping[str, str], Mapping[str, tuple[Path, ...]]]:
        """Authenticate trusted, physical train/confirmation partition artifacts."""
        boundary = self._holdout_boundary(bundle)
        split_name = str(fold_contract["source_split_name"])
        artifacts = boundary.inputs[split_name]
        partition_root = root / "fold-partitions"
        manifest = self._load_fold_partition_manifest(
            partition_root,
            request_identity=str(fold_contract["partition_request_identity"]),
            require_read_only=require_read_only,
        )
        expected_entries = {
            self._FOLD_PARTITION_MANIFEST, "training", "confirmation",
        }
        if {path.name for path in partition_root.iterdir()} != expected_entries:
            raise HPOBridgeError("trusted fold partition output contains unexpected entries")
        identities: dict[str, tuple[Mapping[str, Any], ...]] = {}
        paths: dict[str, tuple[Path, ...]] = {}
        for role in ("training", "confirmation"):
            role_paths = self._generated_fold_artifact_paths(
                root, role, len(artifacts)
            )
            role_root = partition_root / role
            if role_root.is_symlink() or not role_root.is_dir():
                raise HPOBridgeError("trusted fold partition role directory is unsafe")
            if require_read_only and stat.S_IMODE(role_root.stat().st_mode) & (
                stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
            ):
                raise HPOBridgeError("trusted fold partition role directory is writable")
            if {path.name for path in role_root.iterdir()} != {
                path.name for path in role_paths
            }:
                raise HPOBridgeError("trusted fold partition artifact set changed")
            paths[role] = role_paths
            if require_read_only:
                for artifact_path in role_paths:
                    candidates = (
                        (artifact_path,)
                        if artifact_path.is_file()
                        else (artifact_path, *artifact_path.rglob("*"))
                    )
                    if any(
                        stat.S_IMODE(candidate.stat().st_mode)
                        & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
                        for candidate in candidates
                    ):
                        raise HPOBridgeError(
                            "trusted fold partition artifact is writable"
                        )
            identities[role] = tuple(
                self._fold_artifact_identity(path, expected_kind=artifact.kind)
                for path, artifact in zip(role_paths, artifacts, strict=True)
            )
        evidence = {
            self._FOLD_PARTITION_EVIDENCE: canonical_hash({
                "manifest": manifest,
                "training_artifacts": identities["training"],
                "confirmation_artifacts": identities["confirmation"],
            }),
            self._TRAINING_FOLD_EVIDENCE: canonical_hash(identities["training"]),
            self._EVALUATION_FOLD_EVIDENCE: canonical_hash(identities["confirmation"]),
        }
        for name, value in evidence.items():
            contract_value = fold_contract.get(name)
            if contract_value is not None and contract_value != value:
                raise HPOBridgeError("trusted fold partition content changed")
        if expected is not None and any(expected.get(name) != value for name, value in evidence.items()):
            raise HPOBridgeError(
                "trusted fold partition hashes differ from authenticated trial evidence"
            )
        return MappingProxyType(evidence), MappingProxyType(paths)

    def _load_fold_partition_receipt(
        self,
        bundle: RecipeBundle,
        root: Path,
        fold_contract: Mapping[str, Any],
    ) -> tuple[Mapping[str, str], CommandRunResult] | None:
        loaded = self._load_authenticated_training_completion(
            bundle,
            root,
            receipt_kind="trusted_fold_partition",
            input_identity_hash=str(fold_contract["partition_request_identity"]),
        )
        if loaded is None:
            return None
        completion, result = loaded
        expected = {
            "assignment_identity": fold_contract["assignment_identity"],
            "partition_request_identity": fold_contract["partition_request_identity"],
        }
        if any(completion.get(name) != value for name, value in expected.items()):
            raise HPOBridgeError("trusted fold partition receipt identity changed")
        evidence = completion.get("evidence")
        if (
            not isinstance(evidence, Mapping)
            or set(evidence) != {
                self._FOLD_PARTITION_EVIDENCE,
                self._TRAINING_FOLD_EVIDENCE,
                self._EVALUATION_FOLD_EVIDENCE,
            }
        ):
            raise HPOBridgeError("trusted fold partition receipt evidence is invalid")
        return (
            MappingProxyType({str(name): str(value) for name, value in evidence.items()}),
            result,
        )

    def _persist_fold_partition_receipt(
        self,
        bundle: RecipeBundle,
        root: Path,
        fold_contract: Mapping[str, Any],
        evidence: Mapping[str, str],
        result: CommandRunResult,
    ) -> None:
        completion = {
            "assignment_identity": fold_contract["assignment_identity"],
            "partition_request_identity": fold_contract["partition_request_identity"],
            "evidence": dict(evidence),
        }
        self._persist_authenticated_training_completion(
            bundle,
            root,
            completion,
            result,
            receipt_kind="trusted_fold_partition",
            input_identity_hash=str(fold_contract["partition_request_identity"]),
        )

    def _materialize_generated_fold_partitions(
        self,
        bundle: RecipeBundle,
        source_adapter: TrainerAdapter,
        root: Path,
        fold_contract: Mapping[str, Any],
        *,
        attempt: LogicalAttemptDeadline,
    ) -> tuple[Mapping[str, Any], CommandRunResult]:
        """Create fold artifacts with hash-pinned code outside recipe control."""
        if self.adapter.spec.trusted_fold_partitioner is None:
            raise HPOBridgeError(
                "generated confirmation folds require an adapter-declared, "
                "hash-pinned trusted_fold_partitioner"
            )
        boundary = self._holdout_boundary(bundle)
        split_name = str(fold_contract["source_split_name"])
        artifacts = boundary.inputs[split_name]
        partition_root = root / "fold-partitions"
        request_path = root / "fold_partition_request.json"
        training_paths = self._generated_fold_artifact_paths(
            root, "training", len(artifacts)
        )
        confirmation_paths = self._generated_fold_artifact_paths(
            root, "confirmation", len(artifacts)
        )
        request_artifacts = []
        projected = Path(bundle.isolated_source_path).resolve()
        for index, artifact in enumerate(artifacts):
            declared = Path(artifact.declared_path).expanduser()
            source_path = (
                Path(artifact.resolved_path)
                if declared.is_absolute()
                else projected / declared
            )
            request_artifacts.append({
                "index": index,
                "kind": artifact.kind,
                "source_path": str(source_path),
                "training_output": str(training_paths[index]),
                "confirmation_output": str(confirmation_paths[index]),
            })
        unsigned_request = {
            "version": 1,
            "assignment_identity": fold_contract["assignment_identity"],
            "source_split_fingerprint": fold_contract["source_split_fingerprint"],
            "fold_seed": fold_contract["fold_seed"],
            "fold_count": fold_contract["fold_count"],
            "fold_index": fold_contract["fold_index"],
            "artifacts": request_artifacts,
        }
        request = {
            **unsigned_request,
            "request_identity": canonical_hash(unsigned_request),
        }
        serialized_request = (
            json.dumps(request, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        if request_path.exists() or request_path.is_symlink():
            if request_path.is_symlink() or not request_path.is_file():
                raise HPOBridgeError("trusted fold partition request is unsafe")
            if request_path.read_text(encoding="utf-8") != serialized_request:
                raise HPOBridgeError("trusted fold partition request changed on resume")
        else:
            self._write_json(request_path, request, mode=stat.S_IRUSR)

        contract = {
            **dict(fold_contract),
            "materialized_by_trusted_partitioner": True,
            "partition_request_identity": request["request_identity"],
        }
        manifest_path = partition_root / self._FOLD_PARTITION_MANIFEST
        created_partition = False
        if not manifest_path.exists() and not manifest_path.is_symlink():
            if partition_root.exists():
                if partition_root.is_symlink() or not partition_root.is_dir():
                    raise HPOBridgeError("trusted fold partition output root is unsafe")
                if any(partition_root.iterdir()):
                    raise HPOBridgeError(
                        "partial trusted fold partition output cannot be resumed"
                    )
            else:
                try:
                    ensure_directory_nofollow(partition_root, mode=0o700)
                except OSError as exc:
                    raise HPOBridgeError(
                        "trusted fold partition output root is unsafe"
                    ) from exc
            try:
                invocation = self.adapter.build_trusted_fold_partitioner_command(
                    partition_request=request_path,
                    output_dir=partition_root,
                )
                trusted_files = tuple(
                    self.adapter.trusted_fold_partitioner_files().values()
                )
            except (OSError, RuntimeError, ValueError) as exc:
                raise HPOBridgeError(
                    f"trusted fold partitioner contract is invalid: {exc}"
                ) from exc
            sandbox_argv, sandbox_environment = self._sandbox_command(
                bundle,
                source_adapter,
                invocation.argv,
                cwd=Path(invocation.cwd),
                declared_environment=invocation.environment,
                accessible_splits=(split_name,),
                writable_paths=(partition_root,),
                read_only_paths=(request_path,),
                trusted_files=trusted_files,
                label="trusted-fold-partitioner",
                identity={
                    "assignment_identity": fold_contract["assignment_identity"],
                    "partition_request_identity": request["request_identity"],
                },
            )
            partitioned = self._run(
                sandbox_argv,
                Path(invocation.cwd),
                sandbox_environment,
                attempt=attempt,
            )
            if partitioned.returncode != 0:
                raise _TrustedFoldPartitioningError(
                    "trusted fold partitioner failed: "
                    f"{(partitioned.stderr or partitioned.stdout)[-2000:]}",
                    partitioned,
                )

            # Validate before freezing, then make every generated artifact
            # immutable to the subsequently launched recipe processes.
            self._validate_generated_fold_partitions(
                bundle, root, contract, require_read_only=False
            )
            for path in sorted(
                partition_root.rglob("*"), key=lambda item: len(item.parts), reverse=True
            ):
                os.chmod(path, stat.S_IRUSR | (stat.S_IXUSR if path.is_dir() else 0))
            os.chmod(partition_root, stat.S_IRUSR | stat.S_IXUSR)
            self._fsync_directory(root)
            created_partition = True
        recorded = self._load_fold_partition_receipt(bundle, root, contract)
        if not created_partition and recorded is None:
            raise HPOBridgeError(
                "trusted fold partition output has no authenticated receipt"
            )
        recorded_evidence = recorded[0] if recorded is not None else None
        evidence, _paths = self._validate_generated_fold_partitions(
            bundle, root, contract, expected=recorded_evidence
        )
        if created_partition:
            self._persist_fold_partition_receipt(
                bundle, root, contract, evidence, partitioned
            )
            command_result = partitioned
        else:
            assert recorded is not None
            command_result = recorded[1]
        return {**contract, **dict(evidence)}, command_result

    @classmethod
    def _load_runtime_fold_contract(
        cls,
        root: Path,
        base_contract: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Load a materialized contract while preserving the pure phase identity."""
        path = root / "fold_contract.json"
        if path.is_symlink() or not path.is_file():
            raise HPOBridgeError("generated fold runtime contract is absent or unsafe")
        if stat.S_IMODE(path.stat().st_mode) & (
            stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
        ):
            raise HPOBridgeError("generated fold runtime contract is writable")
        try:
            runtime = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HPOBridgeError("generated fold runtime contract is unreadable") from exc
        if not isinstance(runtime, Mapping) or any(
            runtime.get(name) != value for name, value in base_contract.items()
        ):
            raise HPOBridgeError("generated fold runtime contract changed its assignment")
        required = {
            "materialized_by_trusted_partitioner": True,
            "partition_request_identity": runtime.get("partition_request_identity"),
            cls._FOLD_PARTITION_EVIDENCE: runtime.get(cls._FOLD_PARTITION_EVIDENCE),
            cls._TRAINING_FOLD_EVIDENCE: runtime.get(cls._TRAINING_FOLD_EVIDENCE),
            cls._EVALUATION_FOLD_EVIDENCE: runtime.get(cls._EVALUATION_FOLD_EVIDENCE),
        }
        if any(
            value is not True and (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            )
            for value in required.values()
        ):
            raise HPOBridgeError("generated fold runtime contract is incomplete")
        if set(runtime) != set(base_contract) | set(required):
            raise HPOBridgeError("generated fold runtime contract has unknown fields")
        return MappingProxyType(dict(runtime))

    @staticmethod
    def _phase_root(
        bundle: RecipeBundle,
        phase: str,
        split_name: str,
        seed: int,
        fold: int | None,
        *,
        create: bool,
    ) -> Path | None:
        fold_token = "none" if fold is None else str(fold)
        return CommandRecipeTrialEvaluator._prepare_output_directory(
            bundle,
            "phase-runs",
            f"{phase}-{split_name}-seed-{seed}-fold-{fold_token}",
            create=create,
        )

    @staticmethod
    def _checkpoint_identity(checkpoint: Path) -> Mapping[str, Any]:
        return _checkpoint_path_identity(checkpoint)

    def request_identity(
        self,
        bundle: RecipeBundle,
        config: Mapping[str, Any],
        *,
        phase: str,
        split_name: str,
        split_purpose: SplitPurpose,
        seed: int,
        fold: int | None,
        checkpoint: str | None,
        fold_seed: int | None = None,
        fold_count: int | None = None,
        authorization: FinalEvaluationAuthorization | None = None,
        selected_training_context: SelectedTrainingContext | None = None,
    ) -> Mapping[str, Any]:
        """Validate and fingerprint every input that may authorize cache reuse."""
        if phase == "final_evaluation" and (
            bundle.disabled_final_test_policy is not None
            or self.problem is not None and self.problem.final_test_policy is not None and self.problem.final_test_policy.disabled
        ):
            raise HPOBridgeError("final evaluation is explicitly disabled by the immutable policy")
        if phase not in {"confirmation", "final_evaluation"}:
            raise HPOBridgeError(f"unsupported evaluation phase: {phase!r}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise HPOBridgeError("phase seed must be a non-negative integer")
        if fold is not None and (
            isinstance(fold, bool) or not isinstance(fold, int) or fold < 0
        ):
            raise HPOBridgeError("phase fold must be a non-negative integer when supplied")
        if (phase == "final_evaluation") != split_purpose.is_test:
            raise HPOBridgeError("phase and immutable split purpose disagree")
        try:
            declared_split = bundle.dataset_contract.split(split_name)
        except KeyError as exc:
            raise HPOBridgeError(
                f"phase split is absent from the immutable dataset contract: {split_name!r}"
            ) from exc
        requested_generated_confirmation_fold = bool(
            phase == "confirmation"
            and fold is not None
            and split_purpose == SplitPurpose.CONFIRMATION_VALIDATION
            and declared_split.purpose in {
                SplitPurpose.EXPLORATION_VALIDATION,
                SplitPurpose.VALIDATION,
            }
        )
        fold_contract = self._generated_fold_contract(
            bundle,
            split_name=split_name,
            split_fingerprint=declared_split.fingerprint,
            fold=fold,
            fold_seed=fold_seed,
            fold_count=fold_count,
        )
        generated_confirmation_fold = fold_contract is not None
        if requested_generated_confirmation_fold and not generated_confirmation_fold:
            raise HPOBridgeError(
                "generated confirmation fold is not authorized by ValidationPolicy"
            )
        if declared_split.purpose != split_purpose and not generated_confirmation_fold:
            raise HPOBridgeError("phase split purpose differs from the immutable dataset contract")
        if phase == "confirmation" and checkpoint is not None:
            raise HPOBridgeError("confirmation must train independently without an input checkpoint")
        if phase == "final_evaluation" and checkpoint is None:
            raise HPOBridgeError("final evaluation requires the frozen selected checkpoint")
        if phase != "final_evaluation" and authorization is not None:
            raise HPOBridgeError("final-evaluation authorization cannot be used for confirmation")
        operator_fields = self.adapter.spec.checkpoint_policy.selected_training_metadata_fields
        if (phase == "confirmation" and (operator_fields or selected_training_context is not None)
                and bundle.checkpoint_policy != self.adapter.spec.checkpoint_policy):
            raise HPOBridgeError("selected training context policy differs from the operator adapter")
        selected_document = None
        if phase == "confirmation" and bundle.checkpoint_policy.selected_training_metadata_fields:
            if self.problem is None:
                raise HPOBridgeError("selected training context requires the authoritative ProblemSpec")
            selected_document = validate_selected_training_context(
                selected_training_context, bundle, config, self.problem,
            )
        elif selected_training_context is not None:
            raise HPOBridgeError("selected training context is only supported for opted-in confirmation")
        if phase == "confirmation" and bundle.checkpoint_policy.confirmation_selected_patterns:
            from tao_automl.discovery.confirmation_checkpoint import validate_confirmation_context
            try:
                validate_confirmation_context(
                    selected_training_context, checkpoint_policy=bundle.checkpoint_policy,
                )
            except ValueError as exc:
                raise HPOBridgeError(str(exc)) from exc

        self._verify_materialized_source(bundle)
        execution_config, expected_model_fingerprint = _materialize_trial_model_identity(
            bundle, config,
        )
        boundary = self._holdout_boundary(bundle)
        try:
            if selected_document is not None:
                boundary.assert_no_final_tokens(selected_document, label="selected training context")
            boundary.assert_protected_config(
                bundle.resolved_base_config, execution_config
            )
        except IsolationError as exc:
            raise HPOBridgeError(str(exc)) from exc
        source_adapter = self._adapter_for_bundle(
            bundle, model_fingerprint=expected_model_fingerprint,
        )
        if selected_document is not None and not self._declares(
            source_adapter.spec.train_command, "selected_training_context"
        ):
            raise HPOBridgeError("opted-in confirmation command must declare {selected_training_context}")
        if not self._declares(source_adapter.spec.evaluation_command, "split_name"):
            raise HPOBridgeError(
                "confirmation/final evaluation command must declare {split_name}"
            )
        if phase == "confirmation" and not self._declares(
            source_adapter.spec.train_command, "seed"
        ):
            raise HPOBridgeError("confirmation training command must declare {seed}")
        if fold is not None and phase == "confirmation" and not self._declares(
            source_adapter.spec.train_command, "fold"
        ):
            raise HPOBridgeError("fold confirmation training command must declare {fold}")
        if generated_confirmation_fold:
            for command_name, template in (
                ("training", source_adapter.spec.train_command),
                ("evaluation", source_adapter.spec.evaluation_command),
            ):
                if not self._declares_generated_fold_contract(template):
                    raise HPOBridgeError(
                        f"generated-fold {command_name} command must consume either "
                        "{fold_manifest} or {fold}, {fold_seed}, and {fold_count}"
                    )

        checkpoint_identity = None
        if checkpoint is not None:
            checkpoint_path = Path(checkpoint).expanduser()
            compatibility = source_adapter.check_checkpoint_compatibility(checkpoint_path)
            if not compatibility.compatible:
                raise HPOBridgeError(
                    f"frozen checkpoint is incompatible: {compatibility.reason}"
                )
            checkpoint_identity = self._checkpoint_identity(checkpoint_path)
        if phase == "final_evaluation":
            if self.problem is None or self.problem.final_test_policy is None:
                raise HPOBridgeError(
                    "final evaluation requires the authoritative ProblemSpec"
                )
            if split_name not in self.problem.final_test_policy.split_names:
                raise HPOBridgeError(
                    "final evaluation requested a split outside final_test_policy"
                )
            if authorization is not None:
                assert checkpoint_identity is not None
                _validate_final_evaluation_authorization(
                    authorization,
                    problem_fingerprint=self.problem.canonical_fingerprint,
                    bundle=bundle,
                    checkpoint_sha256=str(checkpoint_identity["sha256"]),
                )
                runtime_identity = self._verify_runtime_contract(
                    bundle, source_adapter, (split_name,)
                )
            else:
                # The controller builds a deterministic stage identity before
                # minting its live post-seal capability.  Do not open/read the
                # final input in that preauthorization step.
                runtime_identity = self._verify_runtime_contract(
                    bundle, source_adapter, ()
                )
                runtime_identity = {
                    **dict(runtime_identity),
                    "dataset_split_fingerprints": {
                        split_name: declared_split.fingerprint,
                    },
                }
        else:
            confirmation_training_splits = self._confirmation_training_split_names(
                bundle,
                split_name=split_name,
                generated_confirmation_fold=generated_confirmation_fold,
            )
            runtime_identity = self._verify_runtime_contract(
                bundle,
                source_adapter,
                tuple(dict.fromkeys((
                    *confirmation_training_splits,
                    split_name,
                ))),
            )
        payload = {
            "recipe_id": bundle.recipe_id,
            "recipe_content_hash": bundle.content_hash,
            "base_source_revision": bundle.base_source_revision,
            "source_patch_plugin_hash": bundle.source_patch_plugin_hash,
            "isolated_source_path": str(Path(bundle.isolated_source_path).resolve()),
            "adapter_contract_hash": canonical_hash(source_adapter.spec),
            "configuration_hash": canonical_hash(execution_config),
            "dataset_fingerprint": canonical_hash({
                "dataset_identity": bundle.dataset_contract.identity,
                "dataset_revision": bundle.dataset_contract.revision,
                "phase_split_fingerprints": runtime_identity[
                    "dataset_split_fingerprints"
                ],
            }),
            "split_fingerprint": declared_split.fingerprint,
            "evaluator_fingerprint": bundle.evaluator_contract.fingerprint,
            "runtime_identity": dict(runtime_identity),
            "phase": phase,
            "split_name": split_name,
            "split_purpose": split_purpose.value,
            "seed": seed,
            "fold": fold,
            "fold_contract": fold_contract,
            "checkpoint": checkpoint_identity,
        }
        if selected_document is not None:
            payload["selected_training_context"] = canonical_hash(selected_document)
        payload["identity_hash"] = canonical_hash(payload)
        return payload

    def _selected_training_manifest(
        self, root: Path, context: SelectedTrainingContext | None, *, create: bool,
        expected_receipts: Sequence[Path] = (), required: bool = False,
    ) -> Path | None:
        """Publish or verify the exact read-only projection before any worker runs."""
        if context is None:
            return None
        path = root / "selected_training_context.json"
        if path.exists() or path.is_symlink():
            if (path.is_symlink() or not path.is_file()
                    or stat.S_IMODE(path.stat().st_mode) & 0o222):
                raise HPOBridgeError("selected training context manifest is unsafe or writable")
            try:
                observed = path.read_text(encoding="utf-8")
            except (OSError, ValueError) as exc:
                raise HPOBridgeError("selected training context manifest is unreadable") from exc
            expected = json.dumps(context.document, indent=2, sort_keys=True, allow_nan=False) + "\n"
            if observed != expected:
                raise HPOBridgeError("selected training context manifest changed")
            return path
        if (required or any(path.exists() or path.is_symlink() for path in expected_receipts)
                or any((root / name).exists() for name in
                       ("trial_result.json", "training_complete.json", "logical-attempts"))):
            raise HPOBridgeError("completed phase omitted its selected training context manifest")
        if not create:
            return None
        self._write_json(path, context.document, mode=stat.S_IRUSR)
        return path

    def _phase_selected_training_manifest(self, bundle, root, identity, context, *, create):
        """Refuse lost snapshots even when only protected completion receipts remain."""
        receipts = () if context is None else (
            self._result_receipt_path(bundle, root, cache_kind="phase_confirmation",
                                      input_identity_hash=str(identity["identity_hash"])),
            self._training_command_receipt_path(bundle, root, receipt_kind="phase_confirmation_training",
                                                input_identity_hash=str(identity["identity_hash"])),
        )
        return self._selected_training_manifest(root, context, create=create, expected_receipts=receipts)

    def _prepare_phase_identity(
        self, root: Path, identity: Mapping[str, Any]
    ) -> None:
        path = root / "execution_identity.json"
        if path.exists() or path.is_symlink():
            if path.is_symlink() or not path.is_file():
                raise HPOBridgeError(
                    "persisted phase execution identity is unsafe"
                )
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise HPOBridgeError("persisted phase execution identity is unreadable") from exc
            if canonical_hash(previous) != canonical_hash(identity):
                raise HPOBridgeError("persisted phase execution identity changed")
            return
        if any(root.iterdir()):
            raise HPOBridgeError("partial phase execution lacks an immutable identity")
        self._write_json(path, identity)

    def _load_cached_outcome(
        self,
        bundle: RecipeBundle,
        root: Path,
        identity: Mapping[str, Any],
        source_adapter: TrainerAdapter,
        selected_training_context: SelectedTrainingContext | None = None,
    ) -> TrialOutcome | None:
        identity_path = root / "execution_identity.json"
        if identity_path.is_symlink():
            raise HPOBridgeError("cached phase execution identity is unsafe")
        if not identity_path.is_file():
            receipt_path = self._result_receipt_path(
                bundle,
                root,
                cache_kind=f"phase_{identity['phase']}",
                input_identity_hash=str(identity["identity_hash"]),
            )
            if receipt_path.exists() or receipt_path.is_symlink():
                raise HPOBridgeError(
                    "cached phase receipt has no immutable execution identity"
                )
            result_file = root / "trial_result.json"
            if result_file.exists() or result_file.is_symlink():
                raise HPOBridgeError(
                    "cached phase result has no immutable execution identity"
                )
            return None
        try:
            previous_identity = json.loads(identity_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HPOBridgeError("cached phase identity is unreadable or malformed") from exc
        if canonical_hash(previous_identity) != canonical_hash(identity):
            raise HPOBridgeError("cached phase result belongs to different inputs")
        outcome = self._load_authenticated_outcome(
            bundle,
            root,
            cache_kind=f"phase_{identity['phase']}",
            input_identity_hash=str(identity["identity_hash"]),
        )
        if outcome is None:
            return None

        if identity["phase"] == "confirmation":
            marker = root / "training_complete.json"
            completed = self._resume_authenticated_training_completion(
                bundle,
                source_adapter,
                root,
                root / "train",
                marker,
                receipt_kind="phase_confirmation_training",
                input_identity_hash=str(identity["identity_hash"]),
                confirmation_context=(selected_training_context
                                      if bundle.checkpoint_policy.confirmation_selected_patterns else None),
                confirmation_seed=identity["seed"],
            )
            if completed is not None:
                best, latest, _ = completed
                recorded = json.loads(marker.read_text(encoding="utf-8"))
                if recorded.get("phase_identity_hash") != identity["identity_hash"]:
                    raise HPOBridgeError("confirmation completion identity changed")
                if (outcome.checkpoint_best != best.path
                        or outcome.checkpoint_latest != (latest.path if latest is not None else None)):
                    raise HPOBridgeError("cached confirmation checkpoint identity changed")
                if (
                    outcome.checkpoint_best_identity is None
                    or (latest is not None and outcome.checkpoint_latest_identity is None)
                    or (latest is None and outcome.checkpoint_latest_identity is not None)
                ):
                    raise HPOBridgeError(
                        "cached confirmation lacks checkpoint content attestations"
                    )
                fold_contract = identity.get("fold_contract")
                if fold_contract is not None:
                    if not isinstance(fold_contract, Mapping):
                        raise HPOBridgeError("cached generated-fold contract is malformed")
                    runtime_fold_contract = self._load_runtime_fold_contract(
                        root, fold_contract
                    )
                    if recorded.get("fold_partition_identity") != runtime_fold_contract.get(
                        self._FOLD_PARTITION_EVIDENCE
                    ):
                        raise HPOBridgeError(
                            "confirmation completion fold partition identity changed"
                        )
                    self._validate_generated_fold_partitions(
                        bundle,
                        self._generated_fold_storage_root(
                            bundle,
                            runtime_fold_contract,
                            str(identity["identity_hash"]),
                        ),
                        runtime_fold_contract,
                        expected=outcome.execution_evidence,
                    )
            elif outcome.status == "success" or outcome.checkpoint_best or outcome.checkpoint_latest:
                raise HPOBridgeError(
                    "cached confirmation result lacks authenticated training completion"
                )
        else:
            checkpoint_identity = identity.get("checkpoint")
            expected = (
                checkpoint_identity.get("path")
                if isinstance(checkpoint_identity, Mapping) else None
            )
            if outcome.checkpoint_best != expected or outcome.checkpoint_latest is not None:
                raise HPOBridgeError("cached final result used a different frozen checkpoint")
            if (
                not isinstance(checkpoint_identity, Mapping)
                or outcome.checkpoint_best_identity is None
                or dict(outcome.checkpoint_best_identity) != dict(checkpoint_identity)
            ):
                raise HPOBridgeError(
                    "cached final result checkpoint attestation changed"
                )
        if outcome.checkpoint_best is not None or outcome.checkpoint_latest is not None:
            return attest_trial_outcome_checkpoints(outcome)
        return outcome

    def load_cached_result(
        self,
        bundle: RecipeBundle,
        config: Mapping[str, Any],
        *,
        phase: str,
        split_name: str,
        split_purpose: SplitPurpose,
        seed: int,
        fold: int | None,
        checkpoint: str | None,
        fold_seed: int | None = None,
        fold_count: int | None = None,
        authorization: FinalEvaluationAuthorization | None = None,
        selected_training_context: SelectedTrainingContext | None = None,
    ) -> TrialOutcome | None:
        """Return a validated durable result without launching trainer work."""
        if phase == "final_evaluation" and authorization is None:
            raise HPOBridgeError(
                "final evaluation cache requires post-seal controller authorization"
            )

        identity = self.request_identity(
            bundle, config, phase=phase, split_name=split_name,
            split_purpose=split_purpose, seed=seed, fold=fold,
            checkpoint=checkpoint,
            fold_seed=fold_seed, fold_count=fold_count,
            authorization=authorization,
            **({"selected_training_context": selected_training_context}
               if selected_training_context is not None else {}),
        )
        root = self._phase_root(
            bundle, phase, split_name, seed, fold, create=False
        )
        if root is None:
            return None
        self._phase_selected_training_manifest(bundle, root, identity, selected_training_context, create=False)
        _, expected_model_fingerprint = _materialize_trial_model_identity(bundle, config)
        source_adapter = self._adapter_for_bundle(
            bundle, model_fingerprint=expected_model_fingerprint,
        )
        return self._load_cached_outcome(bundle, root, identity, source_adapter, selected_training_context)

    def reopen_failed_confirmation(
        self,
        bundle: RecipeBundle,
        config: Mapping[str, Any],
        *,
        phase: str,
        split_name: str,
        split_purpose: SplitPurpose,
        seed: int,
        fold: int | None,
        checkpoint: str | None,
        target: Mapping[str, Any],
        authorization_sha256: str,
        action: str,
        fold_seed: int | None = None,
        fold_count: int | None = None,
        selected_training_context: SelectedTrainingContext | None = None,
    ) -> Mapping[str, Any]:
        """Operator-only: seal an interrupted confirmation fit; see confirmation_retry."""
        from tao_automl.discovery.confirmation_retry import reopen_evaluator_scope
        if phase != "confirmation" or checkpoint is not None:
            raise HPOBridgeError("confirmation retry applies only to confirmation training")
        if bundle.checkpoint_policy.confirmation_selected_patterns:
            raise HPOBridgeError("fixed-duration confirmation has no resumable progress lineage")
        identity = self.request_identity(
            bundle, config, phase=phase, split_name=split_name,
            split_purpose=split_purpose, seed=seed, fold=fold, checkpoint=None,
            fold_seed=fold_seed, fold_count=fold_count,
            **({"selected_training_context": selected_training_context}
               if selected_training_context is not None else {}),
        )
        if identity.get("fold_contract") is not None:
            raise HPOBridgeError("generated-fold confirmation has no resumable progress lineage")
        root = self._phase_root(bundle, phase, split_name, seed, fold, create=False)
        identity_path = None if root is None else root / "execution_identity.json"
        if identity_path is None or identity_path.is_symlink() or not identity_path.is_file():
            raise HPOBridgeError("confirmation retry requires the original phase execution identity")
        try:
            persisted = json.loads(identity_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HPOBridgeError("confirmation retry phase identity is unreadable") from exc
        if canonical_hash(persisted) != canonical_hash(identity):
            raise HPOBridgeError("confirmation retry phase identity changed")
        self._phase_selected_training_manifest(bundle, root, identity, selected_training_context, create=False)
        _, expected_model_fingerprint = _materialize_trial_model_identity(bundle, config)
        source_adapter = self._adapter_for_bundle(bundle, model_fingerprint=expected_model_fingerprint)
        return reopen_evaluator_scope(self, bundle, root, identity, source_adapter, target,
                                      authorization_sha256, action=action)

    def __call__(
        self,
        bundle: RecipeBundle,
        config: Mapping[str, Any],
        *,
        phase: str,
        split_name: str,
        split_purpose: SplitPurpose,
        seed: int,
        fold: int | None,
        checkpoint: str | None,
        fold_seed: int | None = None,
        fold_count: int | None = None,
        authorization: FinalEvaluationAuthorization | None = None,
        logical_attempt_id: str | None = None,
        selected_training_context: SelectedTrainingContext | None = None,
    ) -> TrialOutcome:
        """Execute or resume one confirmation or authorized final evaluation."""
        if phase == "final_evaluation" and authorization is None:
            raise HPOBridgeError(
                "final evaluation requires post-seal controller authorization"
            )
        redacted_config, expected_model_fingerprint = _materialize_trial_model_identity(
            bundle, config,
        )
        identity = self.request_identity(
            bundle, redacted_config, phase=phase, split_name=split_name,
            split_purpose=split_purpose, seed=seed, fold=fold,
            checkpoint=checkpoint,
            fold_seed=fold_seed, fold_count=fold_count,
            authorization=authorization,
            **({"selected_training_context": selected_training_context}
               if selected_training_context is not None else {}),
        )
        boundary = self._holdout_boundary(bundle)
        execution_config = redacted_config
        if phase == "final_evaluation":
            # This is the first point at which a final path is reconstructed.
            # It comes only from the pinned base config after the post-seal
            # capability and checkpoint binding have been validated above.
            try:
                execution_config = boundary.restore_selected_config(
                    redacted_config,
                    self._trusted_base_config(),
                    (split_name,),
                )
                boundary.assert_no_withheld_final_tokens(
                    execution_config,
                    allowed_final_splits=(split_name,),
                    label="final evaluation configuration",
                )
            except IsolationError as exc:
                raise HPOBridgeError(str(exc)) from exc
        root = self._phase_root(
            bundle, phase, split_name, seed, fold, create=True
        )
        assert root is not None
        self._prepare_phase_identity(root, identity)
        selected_manifest = self._phase_selected_training_manifest(
            bundle, root, identity, selected_training_context, create=True,
        )
        source_adapter = self._adapter_for_bundle(
            bundle, model_fingerprint=expected_model_fingerprint,
        )
        cached = self._load_cached_outcome(bundle, root, identity, source_adapter, selected_training_context)
        if cached is not None:
            return cached
        attempt = self._prepare_logical_attempt_deadline(
            bundle,
            root,
            input_identity_hash=str(identity["identity_hash"]),
            logical_attempt_id=logical_attempt_id,
            allow_completed_lookup=phase == "confirmation" and callable(
                getattr(self.command_runner, "completed_result", None)),
        )
        started = time.monotonic()
        fold_manifest: Path | None = None
        fold_contract = identity.get("fold_contract")
        fold_execution_evidence: Mapping[str, str] = {}
        fold_partition_paths: Mapping[str, tuple[Path, ...]] = {}
        partition_result: CommandRunResult | None = None
        if fold_contract is not None:
            if not isinstance(fold_contract, Mapping):
                raise HPOBridgeError("generated fold contract is malformed")
            try:
                fold_contract, partition_result = (
                    self._materialize_generated_fold_partitions(
                        bundle,
                        source_adapter,
                        self._generated_fold_storage_root(
                            bundle, fold_contract, str(identity["identity_hash"])
                        ),
                        fold_contract,
                        attempt=attempt,
                    )
                )
            except _TrustedFoldPartitioningError as exc:
                wall = time.monotonic() - started
                resources, provenance, evidence = self._resource_evidence(
                    wall, runner_results=(("fold_partitioning", exc.result),)
                )
                outcome = TrialOutcome(
                    metrics={},
                    status="failure",
                    failure_reason=str(exc),
                    resource_usage=resources,
                    resource_provenance=provenance,
                    execution_evidence=evidence,
                )
                self._persist_authenticated_outcome(
                    bundle,
                    root,
                    outcome,
                    cache_kind="phase_confirmation",
                    input_identity_hash=str(identity["identity_hash"]),
                )
                return outcome
            fold_execution_evidence, fold_partition_paths = (
                self._validate_generated_fold_partitions(
                    bundle,
                    self._generated_fold_storage_root(
                        bundle, fold_contract, str(identity["identity_hash"])
                    ),
                    fold_contract,
                )
            )
            fold_manifest = root / "fold_contract.json"
            serialized_fold = (
                json.dumps(
                    dict(fold_contract), indent=2, sort_keys=True, allow_nan=False
                )
                + "\n"
            )
            if fold_manifest.exists() or fold_manifest.is_symlink():
                if fold_manifest.is_symlink() or not fold_manifest.is_file():
                    raise HPOBridgeError("generated fold manifest is unsafe")
                if stat.S_IMODE(fold_manifest.stat().st_mode) & (
                    stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
                ):
                    raise HPOBridgeError("generated fold manifest is writable")
                if fold_manifest.read_text(encoding="utf-8") != serialized_fold:
                    raise HPOBridgeError("generated fold manifest changed on resume")
            else:
                self._write_json(
                    fold_manifest, dict(fold_contract), mode=stat.S_IRUSR
                )
        config_format = source_adapter.spec.config_format
        if config_format == "auto":
            config_format = (
                "json" if Path(source_adapter.spec.base_config).suffix.lower() == ".json"
                else "yaml"
            )
        config_path = root / f"config.{config_format}"
        serialized = self._serialized_config(execution_config, config_format)
        if config_path.exists() or config_path.is_symlink():
            if config_path.is_symlink() or not config_path.is_file():
                raise HPOBridgeError("phase evaluation configuration is unsafe")
            if config_path.read_text(encoding="utf-8") != serialized:
                raise HPOBridgeError("phase evaluation configuration changed on resume")
        else:
            self._write_text(
                config_path, serialized, description="phase evaluation configuration"
            )
        context = {
            "phase": phase,
            "split_name": split_name,
            "split_purpose": split_purpose.value,
            "seed": seed,
            "fold": -1 if fold is None else fold,
            "faithful": 1,
            "trial_id": 0,
        }
        if selected_manifest is not None:
            context["selected_training_context"] = selected_manifest
        if fold_contract is not None:
            assert fold_manifest is not None
            context.update({
                "fold_seed": int(fold_contract["fold_seed"]),
                "fold_count": int(fold_contract["fold_count"]),
                "fold_manifest": fold_manifest,
            })
        best_path: str
        latest_path: str | None = None
        training_result: CommandRunResult | None = None
        if phase == "confirmation":
            terminal_confirmation = bool(bundle.checkpoint_policy.confirmation_selected_patterns)
            train_output = root / "train"
            try:
                ensure_directory_nofollow(train_output, mode=0o700)
            except OSError as exc:
                raise HPOBridgeError(
                    "confirmation training output is unsafe"
                ) from exc
            completion_marker = root / "training_complete.json"
            completed_training = self._resume_authenticated_training_completion(
                bundle,
                source_adapter,
                root,
                train_output,
                completion_marker,
                receipt_kind="phase_confirmation_training",
                input_identity_hash=str(identity["identity_hash"]),
                confirmation_context=selected_training_context if terminal_confirmation else None,
                confirmation_seed=seed,
            )
            if completed_training is not None:
                best, latest, training_result = completed_training
                recorded = json.loads(
                    completion_marker.read_text(encoding="utf-8")
                )
                if recorded.get("phase_identity_hash") != identity["identity_hash"]:
                    raise HPOBridgeError("confirmation completion identity changed")
                if fold_contract is not None:
                    assert isinstance(fold_contract, Mapping)
                    if recorded.get("fold_partition_identity") != fold_contract.get(
                        self._FOLD_PARTITION_EVIDENCE
                    ):
                        raise HPOBridgeError(
                            "confirmation completion omitted its fold partition identity"
                        )
            else:
                from tao_automl.discovery.training_continuation import TrainingContinuation, TrainingAttemptLayout
                continuation = None
                layout = TrainingAttemptLayout(train_output, "confirmation-training")
                recovery_only, pending = False, False
                # Generated-fold partitioning has a separate resource lineage;
                # terminal-only selection policies do not prove resumable state.
                # Neither may silently inherit ordinary fit continuation rights.
                if not terminal_confirmation and fold_contract is None:
                    continuation = TrainingContinuation(
                        self, bundle, root, str(identity["identity_hash"]), label="confirmation-training")
                    layout, attempt, recovery_only, pending = continuation.prepare(source_adapter, attempt)
                    train_output = layout.output
                    ensure_directory_nofollow(train_output, mode=0o700)
                prepared_training = self._prepared_remote_training(
                    bundle, label=layout.label, identity={
                        "phase_identity_hash": identity["identity_hash"],
                        "split_name": split_name, "seed": seed, "fold": fold,
                    })
                if (not prepared_training and terminal_confirmation
                        and source_adapter.discover_checkpoints(train_output, hash_files=True)):
                    raise HPOBridgeError("partial fixed-duration confirmation cannot adopt or resume a worker artifact")
                own_latest = (None if prepared_training or pending or layout.checkpoint is not None
                              else self._checkpoint_roles(source_adapter, train_output)[1])
                resume_checkpoint = layout.checkpoint
                if own_latest is not None:
                    compatibility = source_adapter.check_checkpoint_compatibility(
                        Path(own_latest.path)
                    )
                    if not compatibility.compatible:
                        raise HPOBridgeError(
                            "partial confirmation checkpoint is incompatible: "
                            f"{compatibility.reason}"
                        )
                    policy = source_adapter.spec.checkpoint_policy
                    if not policy.supports_full_state_resume or not policy.resume_argv:
                        raise HPOBridgeError(
                            "partial confirmation has a checkpoint but the adapter does not "
                            "declare full-state resume arguments"
                        )
                    resume_checkpoint = Path(own_latest.path)
                resume_mount: Path | None = layout.checkpoint_mount
                if resume_checkpoint is not None and layout.checkpoint is None:
                    resume_checkpoint, resume_mount = self._snapshot_resume_checkpoint(
                        source_adapter,
                        resume_checkpoint,
                        root / "resume-inputs",
                    )
                invocation = source_adapter.build_training_command(
                    config_path=config_path, output_dir=train_output,
                    checkpoint=resume_checkpoint, extra_context=context,
                )
                training_splits = self._confirmation_training_split_names(
                    bundle,
                    split_name=split_name,
                    generated_confirmation_fold=fold_contract is not None,
                )
                read_only = [config_path]
                if selected_manifest is not None:
                    read_only.append(selected_manifest)
                if fold_manifest is not None:
                    read_only.append(fold_manifest)
                if resume_mount is not None:
                    read_only.append(resume_mount)
                sandbox_argv, sandbox_environment = self._sandbox_command(
                    bundle,
                    source_adapter,
                    invocation.argv,
                    cwd=Path(invocation.cwd),
                    declared_environment=invocation.environment,
                    accessible_splits=training_splits,
                    writable_paths=(train_output,),
                    dataset_source_overrides=(
                        {split_name: fold_partition_paths["training"]}
                        if fold_contract is not None else None
                    ),
                    read_only_paths=tuple(read_only),
                    label=layout.label,
                    identity={
                        "phase_identity_hash": identity["identity_hash"],
                        "split_name": split_name,
                        "seed": seed,
                        "fold": fold,
                    },
                )
                if continuation is not None:
                    trained = continuation.execute(
                        source_adapter, attempt, TrainingAttemptLayout(train_output, layout.label, resume_checkpoint, resume_mount),
                        sandbox_argv, Path(invocation.cwd), sandbox_environment,
                        prepared=prepared_training, recovery_only=recovery_only)
                else:
                    trained = self._run(sandbox_argv, Path(invocation.cwd), sandbox_environment,
                                        attempt=attempt, completed_only=True) if prepared_training else None
                    if trained is None:
                        trained = self._run(sandbox_argv, Path(invocation.cwd), sandbox_environment, attempt=attempt)
                self._selected_training_manifest(root, selected_training_context, create=False, required=True)
                if trained.returncode != 0:
                    wall = time.monotonic() - started
                    (
                        resources,
                        resource_provenance,
                        execution_evidence,
                    ) = self._resource_evidence(
                        wall,
                        runner_results=tuple(
                            (name, result)
                            for name, result in (
                                ("fold_partitioning", partition_result),
                                ("training", trained),
                            )
                            if result is not None
                        ),
                    )
                    outcome = TrialOutcome(
                        metrics={}, status="failure",
                        failure_reason=(
                            f"confirmation training exited {trained.returncode}: "
                            f"{(trained.stderr or trained.stdout)[-2000:]}"
                        ),
                        resource_usage=resources,
                        resource_provenance=resource_provenance,
                        execution_evidence=self._merge_execution_evidence(
                            fold_execution_evidence, execution_evidence
                        ),
                    )
                    self._persist_authenticated_outcome(
                        bundle,
                        root,
                        outcome,
                        cache_kind="phase_confirmation",
                        input_identity_hash=str(identity["identity_hash"]),
                    )
                    return outcome
                if terminal_confirmation:
                    from tao_automl.discovery.confirmation_checkpoint import confirmation_completion
                    best, checkpoint_completion = confirmation_completion(
                        source_adapter, train_output, selected_training_context, seed,
                    )
                    latest, latest_identity = None, None
                    best_identity = checkpoint_completion["checkpoints"]["confirmation_selected"]
                else:
                    best, latest = self._checkpoint_roles(source_adapter, train_output)
                    if best is None or latest is None:
                        raise HPOBridgeError(
                            "confirmation training omitted separate metric-best/latest checkpoints"
                        )
                    best_identity = _checkpoint_path_identity(Path(best.path))
                    latest_identity = _checkpoint_path_identity(Path(latest.path))
                    checkpoint_completion = {"checkpoints": {
                        best.role: dict(best_identity), "latest_progress": dict(latest_identity),
                    }}
                completion_payload = {
                    "phase_identity_hash": identity["identity_hash"],
                    "configuration_hash": canonical_hash(execution_config),
                    **checkpoint_completion,
                }
                if train_output != root / "train":
                    completion_payload["training_output_relative"] = train_output.relative_to(root).as_posix()
                if fold_contract is not None:
                    completion_payload["fold_partition_identity"] = fold_contract[
                        self._FOLD_PARTITION_EVIDENCE
                    ]
                self._persist_authenticated_training_completion(
                    bundle,
                    root,
                    completion_payload,
                    trained,
                    receipt_kind="phase_confirmation_training",
                    input_identity_hash=str(identity["identity_hash"]),
                )
                self._write_json(completion_marker, completion_payload)
                training_result = trained
            if completed_training is not None:
                best_identity = _checkpoint_path_identity(Path(best.path))
                latest_identity = _checkpoint_path_identity(Path(latest.path)) if latest is not None else None
            best_path, latest_path = best.path, latest.path if latest is not None else None
        else:
            checkpoint_identity = identity["checkpoint"]
            if not isinstance(checkpoint_identity, Mapping):  # Defensive after validation.
                raise HPOBridgeError("final evaluation checkpoint identity is absent")
            best_path = str(checkpoint_identity["path"])
            best_identity = authenticate_checkpoint_content(
                best_path, checkpoint_identity, label="selected final-evaluation",
            )
            latest_identity = None

        from tao_automl.discovery.evaluation_attempts import EvaluationAttempts
        evaluation_attempts = EvaluationAttempts(
            self, bundle, root, str(identity["identity_hash"]), best_identity,
            output=root / "evaluation", label=(
                "final-evaluation" if phase == "final_evaluation" else "confirmation-evaluation"),
            training_result=(training_result if phase == "confirmation" and fold_contract is None
                             and not terminal_confirmation else None))
        evaluation_layout, evaluation_attempt, recovery_only, prepared = evaluation_attempts.prepare(attempt)
        eval_output = evaluation_layout.output
        try:
            ensure_directory_nofollow(eval_output, mode=0o700)
        except OSError as exc:
            raise HPOBridgeError(f"{phase} evaluation output is unsafe") from exc
        from .evaluation_config_repair import prepare_training_only_config
        config_path = prepare_training_only_config(self, bundle, source_adapter, config_path)
        invocation = source_adapter.build_evaluation_command(
            config_path=config_path,
            output_dir=eval_output,
            checkpoint=Path(best_path),
            extra_context=context,
        )
        sandbox_argv, sandbox_environment = self._sandbox_command(
            bundle,
            source_adapter,
            invocation.argv,
            cwd=Path(invocation.cwd),
            declared_environment=invocation.environment,
            accessible_splits=(split_name,),
            writable_paths=(eval_output,),
            dataset_source_overrides=(
                {split_name: fold_partition_paths["confirmation"]}
                if fold_contract is not None else None
            ),
            read_only_paths=tuple(
                path for path in (config_path, *self._checkpoint_evaluation_inputs(
                    source_adapter, Path(best_path)), fold_manifest, selected_manifest)
                if path is not None
            ),
            label=evaluation_layout.label,
            identity={
                "phase_identity_hash": identity["identity_hash"],
                "split_name": split_name,
                "checkpoint_sha256": identity["checkpoint"]["sha256"]
                if phase == "final_evaluation" else canonical_hash(best_path),
            },
            allow_final_splits=(split_name,) if phase == "final_evaluation" else (),
            reference_evaluation_split=split_name,
        )
        evaluated = evaluation_attempts.execute(
            evaluation_attempt, evaluation_layout,
            sandbox_argv,
            Path(invocation.cwd),
            sandbox_environment,
            recovery_only=recovery_only, prepared=prepared,
        )
        self._selected_training_manifest(root, selected_training_context, create=False, required=True)
        wall = time.monotonic() - started
        authenticate_checkpoint_content(
            best_path, best_identity, label=f"{phase} selected checkpoint post-evaluation",
        )
        if latest_path is not None:
            assert latest_identity is not None
            authenticate_checkpoint_content(
                latest_path,
                latest_identity,
                label=f"{phase} latest-progress post-evaluation",
            )
        trusted_results = tuple(
            (name, result)
            for name, result in (
                ("fold_partitioning", partition_result),
                ("training", training_result),
                ("evaluation", evaluated),
            )
            if result is not None
        )
        if phase == "confirmation" and terminal_confirmation:
            fold_execution_evidence = {
                **dict(fold_execution_evidence), "checkpoint_selection_role": "confirmation_selected",
            }
        if evaluated.returncode != 0:
            (
                resources,
                resource_provenance,
                execution_evidence,
            ) = self._resource_evidence(
                wall,
                best_path,
                latest_path,
                runner_results=trusted_results,
            )
            outcome = TrialOutcome(
                metrics={}, status="failure",
                failure_reason=(
                    f"{phase} evaluation exited {evaluated.returncode}: "
                    f"{(evaluated.stderr or evaluated.stdout)[-2000:]}"
                ),
                resource_usage=resources,
                resource_provenance=resource_provenance,
                execution_evidence=self._merge_execution_evidence(
                    fold_execution_evidence, execution_evidence
                ),
                checkpoint_best=best_path,
                checkpoint_latest=latest_path,
                checkpoint_best_identity=best_identity,
                checkpoint_latest_identity=latest_identity,
            )
        else:
            parsed = source_adapter.parse_result(
                stdout=evaluated.stdout,
                stderr=evaluated.stderr,
                output_dir=eval_output,
            )
            (
                resources,
                resource_provenance,
                runner_execution_evidence,
            ) = self._resource_evidence(
                wall,
                best_path,
                latest_path,
                trainer_profile=parsed.resource_usage,
                trainer_provenance=parsed.resource_provenance,
                runner_results=trusted_results,
            )
            outcome = TrialOutcome(
                metrics=dict(parsed.metrics),
                resource_usage=resources,
                resource_provenance=resource_provenance,
                checkpoint_best=best_path,
                checkpoint_latest=latest_path,
                checkpoint_best_identity=best_identity,
                checkpoint_latest_identity=latest_identity,
                slice_metrics=parsed.slice_metrics,
                learning_curve=tuple(
                    point.to_dict() for point in parsed.learning_curve
                ),
                execution_evidence=self._merge_execution_evidence(
                    fold_execution_evidence, runner_execution_evidence
                ),
            )
        self._persist_authenticated_outcome(
            bundle,
            root,
            outcome,
            cache_kind=f"phase_{phase}",
            input_identity_hash=str(identity["identity_hash"]),
        )
        return outcome


def _trial_outcome_to_dict(outcome: TrialOutcome) -> dict[str, Any]:
    return {
        "metrics": dict(outcome.metrics),
        **({"split_metrics": {key: dict(value) for key, value in outcome.split_metrics.items()}}
           if outcome.split_metrics else {}),
        "status": outcome.status,
        "failure_reason": outcome.failure_reason,
        "resource_usage": outcome.resource_usage.to_dict(),
        "resource_provenance": dict(outcome.resource_provenance),
        "execution_evidence": dict(outcome.execution_evidence),
        "checkpoint_best": outcome.checkpoint_best,
        "checkpoint_latest": outcome.checkpoint_latest,
        "checkpoint_best_identity": (
            dict(outcome.checkpoint_best_identity)
            if outcome.checkpoint_best_identity is not None else None
        ),
        "checkpoint_latest_identity": (
            dict(outcome.checkpoint_latest_identity)
            if outcome.checkpoint_latest_identity is not None else None
        ),
        "slice_metrics": {
            key: dict(value) for key, value in outcome.slice_metrics.items()
        },
        "learning_curve": [dict(point) for point in outcome.learning_curve],
    }


def _trial_outcome_from_dict(raw: Mapping[str, Any]) -> TrialOutcome:
    return TrialOutcome(
        metrics=raw.get("metrics", {}),
        split_metrics=raw.get("split_metrics", {}),
        status=raw.get("status", "failure"),
        failure_reason=raw.get("failure_reason"),
        resource_usage=ResourceProfile.from_dict(raw.get("resource_usage", {})),
        resource_provenance=raw.get("resource_provenance", {}),
        execution_evidence=raw.get("execution_evidence", {}),
        checkpoint_best=raw.get("checkpoint_best"),
        checkpoint_latest=raw.get("checkpoint_latest"),
        checkpoint_best_identity=raw.get("checkpoint_best_identity"),
        checkpoint_latest_identity=raw.get("checkpoint_latest_identity"),
        slice_metrics=raw.get("slice_metrics", {}),
        learning_curve=tuple(raw.get("learning_curve", ())),
    )


__all__ = [
    "CHECKPOINT_CONTENT_IDENTITY_SCHEME",
    "CommandRunRequest",
    "CommandRunResult",
    "CommandRecipePhaseEvaluator",
    "CommandRecipeTrialEvaluator",
    "ExistingAutoMLBridge",
    "HPOBridgeError",
    "HPORunResult",
    "InnerOptimizerContext",
    "InnerOptimizerSelector",
    "LocalCommandRunner",
    "LogicalAttemptDeadline",
    "RetryableTrialError",
    "RetryableLLMControlPlaneError",
    "TrainerExecutionEnvelope",
    "TrialEvaluator",
    "TrialExecutionContext",
    "TrialLifecycle",
    "TrialOutcome",
    "TrustedCommandRunner",
    "authenticate_checkpoint_content",
    "authenticate_hpo_trial_checkpoints",
    "attest_trial_outcome_checkpoints",
    "build_external_search_schema",
    "command_phase_resource_evidence",
    "materialize_recipe_recommendation",
    "merge_recommendation",
]
