# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generic, declarative trainer adapter for Discovery Mode.

The adapter describes *how* to inspect and operate a trainer.  It deliberately
contains no catalog of research techniques.  Commands are rendered as argv
vectors and metrics are parsed from bounded structured data; neither path
invokes a shell or evaluates trainer-controlled Python expressions.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import stat
import string
import subprocess
from contextlib import ExitStack
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

import yaml

from tao_automl.discovery.secure_io import open_directory_nofollow
from tao_automl.discovery.bounded_subprocess import (
    DEFAULT_MAX_CAPTURE_BYTES,
    SubprocessOutputLimitExceeded,
    run_bounded_subprocess,
)
from tao_automl.discovery.schema import (
    CheckpointPolicy,
    CommandInvocation,
    CommandTemplate,
    ConfigFieldBinding,
    LearningCurvePoint,
    ParsedTrainerResult,
    ProblemSpec,
    RemoteInputManifest,
    ResourceProfile,
    SchemaValidationError,
    SourceEvidenceAttestation,
    SourceEvidenceIdentityKind,
    StrictSchema,
    TrainerAdapterSpec,
    canonical_hash,
)


class AdapterError(RuntimeError):
    """The adapter contract or the trainer's emitted data is unsafe/invalid."""


class BatchSourceNotApplicable(AdapterError):
    """A known excluded selection requires the unchanged singular source API."""


def validate_discovery_search_authority(adapter: "TrainerAdapter") -> None:
    """Refuse executable Discovery without operator-owned mutation/search scope.

    This is deliberately not a schema or research-only restriction. Every
    executable recipe needs nonempty recipe-local HPO, including source-changing
    recipes; source edits cannot create trusted configuration-field authority.
    Individual paths remain subject to the compiler's existing binding checks.
    """
    if not adapter.spec.config_field_bindings:
        raise AdapterError(
            "unresolved configuration-mutation/search authority: "
            "trainer_adapter.config_field_bindings is empty; executable Discovery "
            "requires operator-authored bindings for mutable/searchable configuration "
            "families before metered research or training; source edits cannot grant "
            "this authority"
        )


def _run_source_git(
    source_root: Path,
    arguments: tuple[str, ...],
    *,
    timeout_seconds: float,
    input_bytes: bytes | None = None,
) -> str:
    """Run source-authentication Git under a hard per-stream output ceiling."""
    argv = ("git", "-C", str(source_root), *arguments)
    try:
        result = run_bounded_subprocess(
            argv,
            cwd=source_root,
            environment=os.environ,
            timeout_seconds=timeout_seconds,
            max_output_bytes=DEFAULT_MAX_CAPTURE_BYTES,
            input_bytes=input_bytes,
        )
    except SubprocessOutputLimitExceeded as exc:
        raise AdapterError(
            "trainer source Git verification exceeded its bounded "
            f"{exc.stream} capture limit"
        ) from exc
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise AdapterError(
            f"trainer source Git verification could not complete: {exc}"
        ) from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[-2000:]
        raise AdapterError(
            "trainer source Git verification exited with status "
            f"{result.returncode}: {detail}"
        )
    return result.stdout.strip()


def validate_problem_adapter_contract(
    problem: ProblemSpec, adapter: "TrainerAdapter",
) -> None:
    """Bind immutable problem inputs to exact adapter-owned identities."""
    from .config_extensions import validate_recipe_config_extension_points

    try:
        validate_recipe_config_extension_points(adapter)
    except ValueError as exc:
        raise AdapterError(str(exc)) from exc
    validate_base_configuration_identity(
        problem.base_configuration,
        adapter,
        path="problem.base_configuration",
    )
    metrics = tuple(
        metric
        for metric in (problem.primary_metric, *problem.secondary_metrics)
        if metric is not None
    )
    parser_paths = adapter.spec.metric_parser.metric_paths
    failures = []
    reference_split = adapter.spec.trusted_feasibility_harness.reference_evaluation_split
    if reference_split is not None:
        purposes = {item.name: item.purpose.value for item in problem.dataset.splits}
        if (reference_split not in problem.validation_policy.exploration_split_names
                or purposes.get(reference_split) != "exploration_validation"
                or not any(reference_split in item.evaluation_split_names
                           for item in adapter.spec.shared_reference_inputs)):
            failures.append("trusted feasibility reference requires an explicitly declared exploration reference")
    for metric in metrics:
        observed = parser_paths.get(metric.name)
        if observed is None:
            failures.append(f"metric {metric.name!r} has no adapter parser path")
        elif observed != metric.evaluator_key:
            failures.append(
                f"metric {metric.name!r} evaluator_key {metric.evaluator_key!r} "
                f"differs from adapter parser path {observed!r}"
            )
    if failures:
        raise AdapterError("; ".join(failures))


def validate_base_configuration_identity(
    declared: str | Mapping[str, Any] | None,
    adapter: "TrainerAdapter",
    *,
    path: str = "base_configuration",
) -> None:
    """Reject a path-backed base config that is not the adapter's exact file.

    Relative problem paths are source-root relative, matching adapter paths.
    Mapping values remain supported as explicit overrides of the authenticated
    adapter base.  Comparing resolved full paths avoids accepting a different
    file merely because it has the same basename.
    """
    if declared is None or isinstance(declared, Mapping):
        return
    if not isinstance(declared, str) or not declared.strip():
        raise AdapterError(f"{path} must be a non-empty path string or object")
    try:
        candidate = Path(declared).expanduser()
        if not candidate.is_absolute():
            candidate = adapter.source_root / candidate
        candidate = candidate.resolve()
        expected = (adapter.source_root / adapter.spec.base_config).resolve()
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise AdapterError(f"{path} cannot be resolved safely") from exc
    if candidate != expected:
        raise AdapterError(
            f"{path} path disagrees with the trainer adapter: "
            f"declared {candidate}, expected {expected}"
        )


_IGNORED_EXECUTION_DIRECTORIES = frozenset({
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
})
_IGNORED_EXECUTION_SUFFIXES = (".pyc", ".pyo")
_ADAPTER_DESCRIPTOR_KEYS = frozenset({
    "adapter_id",
    "source_root",
    "source_revision",
    "base_config",
    "train_command",
    "evaluation_command",
})


def _is_within_exclusion(relative: Path, exclusions: set[Path]) -> bool:
    return any(relative == excluded or excluded in relative.parents for excluded in exclusions)


def _normalized_adapter_descriptor(path: Path, *, source_bytes: bytes | None = None) -> str | None:
    """Hash adapter semantics without the self-referential revision value."""
    if path.suffix.casefold() not in {".json", ".yaml", ".yml"}:
        return None
    try:
        value = _load_mapping(path, source_bytes=source_bytes)
    except AdapterError:
        return None
    if not _ADAPTER_DESCRIPTOR_KEYS.issubset(value):
        return None
    normalized = dict(value)
    normalized["source_revision"] = "<normalized-installed-source-revision>"
    return canonical_hash(normalized)


def _source_entry_identity(metadata: os.stat_result, *, directory: bool = False) -> tuple[int, ...]:
    """Ignore access times and directory cache churn, but retain file mutation identity."""
    stable = (metadata.st_dev, metadata.st_ino, metadata.st_mode, metadata.st_uid, metadata.st_gid)
    if directory:
        return stable
    return (*stable, metadata.st_nlink, metadata.st_size, metadata.st_mtime_ns, metadata.st_ctime_ns)


def _source_root_identity(root: Path) -> tuple[tuple[int, ...], ...]:
    """Bind every lexical ancestor, not just the final opened directory."""
    identities = []
    for path in (*reversed(root.parents), root):
        descriptor = open_directory_nofollow(path)
        try:
            identities.append(_source_entry_identity(os.fstat(descriptor), directory=True))
        finally:
            os.close(descriptor)
    return tuple(identities)


def _read_source_entry(parent: int, name: str, *, maximum: int) -> tuple[bytes, tuple[int, ...]]:
    """Read one bounded regular file relative to an already authenticated directory."""
    metadata = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > maximum:
        raise AdapterError("source evidence must be a bounded regular file")
    descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=parent)
    try:
        identity = _source_entry_identity(metadata)
        if _source_entry_identity(os.fstat(descriptor)) != identity:
            raise AdapterError("source evidence identity changed before read")
        raw = bytearray()
        while len(raw) <= metadata.st_size:
            chunk = os.read(descriptor, min(1024 * 1024, metadata.st_size + 1 - len(raw)))
            if not chunk:
                break
            raw.extend(chunk)
        if (len(raw) != metadata.st_size or _source_entry_identity(os.fstat(descriptor)) != identity
                or _source_entry_identity(os.stat(name, dir_fd=parent, follow_symlinks=False)) != identity):
            raise AdapterError("source evidence identity or length changed while reading")
        return bytes(raw), identity
    finally:
        os.close(descriptor)


@dataclass(frozen=True, slots=True)
class DataclassFieldDescription(StrictSchema):
    """Describe one trainer dataclass field without importing trainer code."""

    name: str
    annotation: str
    has_default: bool


@dataclass(frozen=True, slots=True)
class DataclassDescription(StrictSchema):
    """Describe an inspected trainer dataclass and its source location."""

    qualified_name: str
    source_path: str
    fields: tuple[DataclassFieldDescription, ...]


@dataclass(frozen=True, slots=True)
class SourceFileDescription(StrictSchema):
    """Record the immutable identity and behavioral surfaces of a source file."""

    relative_path: str
    sha256: str
    size_bytes: int
    surfaces: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TrainerInspection(StrictSchema):
    """Collect bounded source, schema, and dataclass inspection findings."""

    source_revision: str
    config_schema: Mapping[str, str]
    dataclasses: tuple[DataclassDescription, ...]
    source_files: tuple[SourceFileDescription, ...]
    plugin_locations: tuple[str, ...]

    def __post_init__(self) -> None:
        """Freeze the inspected configuration schema."""
        object.__setattr__(self, "config_schema", MappingProxyType(dict(self.config_schema)))


@dataclass(frozen=True, slots=True)
class CheckpointArtifact(StrictSchema):
    """Identify one discovered checkpoint and its semantic role."""

    path: str
    role: str
    size_bytes: int
    modified_ns: int
    sha256: str | None = None

    def __post_init__(self) -> None:
        """Reject checkpoint roles that cannot support safe resume or selection."""
        if self.role not in {"metric_best", "fixed_endpoint", "latest_progress", "confirmation_selected"}:
            raise SchemaValidationError(
                "checkpoint.role must be metric_best, fixed_endpoint, latest_progress or confirmation_selected"
            )


@dataclass(frozen=True, slots=True)
class CheckpointCompatibility(StrictSchema):
    """Report whether a checkpoint matches the expected model identity."""

    compatible: bool
    checkpoint_model_fingerprint: str | None
    expected_model_fingerprint: str
    reason: str


@dataclass(frozen=True, slots=True)
class DatasetInputArtifact(StrictSchema):
    """One operator-declared dataset input and both of its path identities.

    ``lexical_path`` preserves the path named by the adapter while
    ``resolved_path`` follows symlinks.  Runtime isolation must protect both:
    masking only one of them leaves a generic generated trainer able to reach
    the same holdout through the other. For ``remote_input`` both fields retain
    the declared logical target, not a locally resolved or observed path. The
    separately pinned physical source must be authenticated by remote staging.
    """

    declared_path: str
    lexical_path: str
    resolved_path: str
    kind: str
    remote_input: RemoteInputManifest | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True},
    )

    def __post_init__(self) -> None:
        """Validate the dataset artifact kind."""
        if self.kind not in {"file", "directory"}:
            raise SchemaValidationError("dataset input kind must be file or directory")
        if self.remote_input is not None:
            if (not isinstance(self.remote_input, RemoteInputManifest)
                    or self.kind != self.remote_input.kind
                    or any(value != self.remote_input.target_path for value in
                           (self.declared_path, self.lexical_path, self.resolved_path))):
                raise SchemaValidationError("remote dataset identities must retain the exact declared logical target")


@runtime_checkable
class TrainerAdapter(Protocol):
    """Operations Discovery requires from an arbitrary trainer integration."""

    @property
    def spec(self) -> TrainerAdapterSpec:
        """Return the immutable declarative adapter contract."""
        raise NotImplementedError

    @property
    def source_root(self) -> Path:
        """Return the resolved trainer source root."""
        raise NotImplementedError

    @property
    def source_revision(self) -> str:
        """Return the pinned trainer source revision."""
        raise NotImplementedError

    def verify_source_revision(self) -> None:
        """Fail unless the source tree matches its pinned revision."""
        raise NotImplementedError

    def source_manifest_hash(self) -> str:
        """Fingerprint the complete sanitized installed-source tree."""
        raise NotImplementedError

    def read_authenticated_source(
        self, relative_path: str,
    ) -> tuple[bytes, SourceEvidenceAttestation]:
        """Read one exact pinned source blob and attest its adapter identity."""
        raise NotImplementedError

    def verify_source_evidence(
        self,
        attestation: SourceEvidenceAttestation,
        content: bytes,
    ) -> None:
        """Fail unless content is the exact currently pinned adapter source."""
        raise NotImplementedError

    def clone_for_source(
        self,
        source_root: Path,
        *,
        source_revision: str | None = None,
        model_fingerprint: str | None = None,
    ) -> "TrainerAdapter":
        """Create an equivalent adapter bound to an isolated source root."""
        raise NotImplementedError

    def resolve_base_config(
        self, overrides: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        """Resolve typed overrides against the pinned base configuration."""
        raise NotImplementedError

    def inspect(self) -> TrainerInspection:
        """Inspect bounded trainer source and configuration metadata."""
        raise NotImplementedError

    def inspect_trainer_schema(self) -> Mapping[str, str]:
        """Return flattened trainer configuration field types."""
        raise NotImplementedError

    def inspect_dataclasses(self) -> tuple[DataclassDescription, ...]:
        """Return statically inspected trainer dataclass descriptions."""
        raise NotImplementedError

    def build_training_command(
        self, *, config_path: Path, output_dir: Path, checkpoint: Path | None = None,
        extra_context: Mapping[str, str | int | float | Path] | None = None,
    ) -> CommandInvocation:
        """Build a shell-free training invocation."""
        raise NotImplementedError

    def build_evaluation_command(
        self, *, config_path: Path, output_dir: Path, checkpoint: Path,
        extra_context: Mapping[str, str | int | float | Path] | None = None,
    ) -> CommandInvocation:
        """Build a shell-free evaluation invocation."""
        raise NotImplementedError

    def build_smoke_command(
        self, *, config_path: Path, output_dir: Path,
        extra_context: Mapping[str, str | int | float | Path] | None = None,
    ) -> CommandInvocation:
        """Build the adapter-declared smoke invocation."""
        raise NotImplementedError

    def build_one_batch_smoke_command(
        self, *, config_path: Path, output_dir: Path,
        extra_context: Mapping[str, str | int | float | Path] | None = None,
    ) -> CommandInvocation:
        """Build the bounded one-batch smoke invocation."""
        raise NotImplementedError

    def trusted_feasibility_files(self) -> Mapping[str, Path]:
        """Return hash-verified feasibility harness files."""
        raise NotImplementedError

    def build_trusted_feasibility_command(
        self, *, isolated_source_root: Path, config_path: Path, output_dir: Path,
    ) -> CommandInvocation:
        """Build a trusted harness invocation outside candidate control."""
        raise NotImplementedError

    def trusted_fold_partitioner_files(self) -> Mapping[str, Path]:
        """Return hash-verified deterministic fold-partitioner files."""
        raise NotImplementedError

    def build_trusted_fold_partitioner_command(
        self, *, partition_request: Path, output_dir: Path,
    ) -> CommandInvocation:
        """Build the trusted command that materializes disjoint fold views."""
        raise NotImplementedError

    def parse_metrics(
        self, *, stdout: str = "", stderr: str = "", output_dir: Path | None = None,
    ) -> Mapping[str, float]:
        """Parse finite scalar metrics from bounded structured output."""
        raise NotImplementedError

    def parse_result(
        self, *, stdout: str = "", stderr: str = "", output_dir: Path | None = None,
    ) -> ParsedTrainerResult:
        """Parse metrics, slices, curves, and measured resource evidence."""
        raise NotImplementedError

    def discover_checkpoints(
        self, output_dir: Path, *, hash_files: bool = False,
    ) -> tuple[CheckpointArtifact, ...]:
        """Discover semantically distinct best and progress checkpoints."""
        raise NotImplementedError

    def dataset_split_inputs(
        self, split_names: Iterable[str] | None = None,
    ) -> Mapping[str, tuple[DatasetInputArtifact, ...]]:
        """Resolve selected split inputs and preserve their path aliases."""
        raise NotImplementedError

    def dataset_split_fingerprints(
        self, split_names: Iterable[str] | None = None,
    ) -> Mapping[str, str]:
        """Fingerprint selected immutable dataset splits."""
        raise NotImplementedError

    def evaluator_fingerprint(self) -> str:
        """Fingerprint evaluator commands, parsing, and source semantics."""
        raise NotImplementedError

    def relevant_source_files(self) -> Mapping[str, tuple[Path, ...]]:
        """Resolve operator-declared files by behavioral surface."""
        raise NotImplementedError

    def source_surface_bindings(
        self, relative_paths: Iterable[str],
    ) -> Mapping[str, tuple[str, ...]]:
        """Bind source paths to trusted behavioral surfaces."""
        raise NotImplementedError

    def config_path_bindings(
        self, dotted_paths: Iterable[str],
    ) -> Mapping[str, tuple[ConfigFieldBinding, ...]]:
        """Bind configuration paths to trusted field declarations."""
        raise NotImplementedError

    def plugin_locations(self) -> tuple[Path, ...]:
        """Return resolved registered recipe-plugin locations."""
        raise NotImplementedError

    def estimate_resources(self, resolved_config: Mapping[str, Any]) -> ResourceProfile:
        """Return the adapter-declared resource estimate for a configuration."""
        raise NotImplementedError

    def training_budget_values(
        self, resolved_config: Mapping[str, Any], *, limit_names: Iterable[str] | None = None,
    ) -> Mapping[str, int]:
        """Resolve configured epoch or step budget controls."""
        raise NotImplementedError

    def check_checkpoint_compatibility(
        self, checkpoint: Path,
    ) -> CheckpointCompatibility:
        """Check checkpoint metadata against the expected model identity."""
        raise NotImplementedError


class CommandTrainerAdapter:
    """Operate a trainer from a strict JSON/YAML declarative adapter spec."""

    _MAX_SOURCE_FILES = 10_000
    _MAX_SOURCE_BYTES = 64 * 1024 * 1024
    _MAX_FINGERPRINT_FILES = 100_000
    _MAX_FINGERPRINT_BYTES = 20 * 1024 * 1024 * 1024
    _MAX_SOURCE_EVIDENCE_BYTES = 16 * 1024 * 1024

    def __init__(self, spec: TrainerAdapterSpec):
        self._spec = spec
        self._source_root = Path(spec.source_root).expanduser().resolve()
        if not self._source_root.is_dir():
            raise AdapterError(f"trainer source root is not a directory: {self._source_root}")
        # A syntactically complete surface map is not useful if a typo or a
        # directory-only glob leaves one of its declared surfaces uncovered.
        # Validate this at the adapter boundary so repository inspection,
        # evidence construction, and recipe compilation cannot proceed with
        # silently incomplete trainer evidence.
        self.relevant_source_files()

    @classmethod
    def from_file(cls, path: str | Path) -> "CommandTrainerAdapter":
        """Load a strict adapter descriptor relative to its own directory."""
        spec_path = Path(path).expanduser().resolve()
        raw = _load_mapping(spec_path)
        spec = TrainerAdapterSpec.from_dict(raw, path=str(spec_path))
        source_root = Path(spec.source_root).expanduser()
        if not source_root.is_absolute():
            spec = replace(spec, source_root=str((spec_path.parent / source_root).resolve()))
        return cls(spec)

    @property
    def spec(self) -> TrainerAdapterSpec:
        """Return the immutable declarative adapter contract."""
        return self._spec

    @property
    def source_root(self) -> Path:
        """Return the resolved trainer source root."""
        return self._source_root

    @property
    def source_revision(self) -> str:
        """Return the pinned trainer source revision."""
        return self._spec.source_revision

    @property
    def immutable_config_fields(self) -> tuple[str, ...]:
        """Return configuration paths excluded from recipe mutation."""
        return self._spec.immutable_config_fields

    @property
    def checkpoint_policy(self) -> CheckpointPolicy:
        """Return declared best, latest, and full-resume semantics."""
        return self._spec.checkpoint_policy

    @property
    def capabilities(self):
        """Return adapter-declared runtime capabilities."""
        return self._spec.capabilities

    def verify_source_revision(self) -> None:
        """Fail unless the complete trainer tree matches its pinned revision."""
        declared = self.source_revision
        if declared.startswith("sha256:"):
            expected = declared.removeprefix("sha256:")
            if len(expected) != 64 or any(character not in "0123456789abcdef" for character in expected):
                raise AdapterError("installed-source revision must be sha256:<lowercase digest>")
            actual = self.source_manifest_hash()
            if actual != expected:
                raise AdapterError(
                    f"trainer source manifest mismatch: declared {expected!r}, found {actual!r}"
                )
            return
        try:
            actual = _run_source_git(
                self.source_root,
                ("rev-parse", "HEAD"),
                timeout_seconds=10,
            )
            resolved_declared = _run_source_git(
                self.source_root,
                ("rev-parse", f"{declared}^{{commit}}"),
                timeout_seconds=10,
            )
            source_status = _run_source_git(
                self.source_root,
                ("status", "--porcelain", "--untracked-files=normal"),
                timeout_seconds=10,
            )
        except AdapterError as exc:
            raise AdapterError(f"cannot verify trainer source revision: {exc}") from exc
        if actual != resolved_declared:
            raise AdapterError(
                f"trainer source revision mismatch: declared {declared!r} ({resolved_declared}), found {actual!r}"
            )
        if source_status:
            raise AdapterError("trainer source tree has uncommitted or untracked changes")

    def source_manifest_hash(self) -> str:
        """Hash the complete sanitized tree copied for installed-source recipes.

        A declared-file allowlist cannot authenticate imported helpers that an
        adapter author forgot to enumerate.  This manifest therefore walks
        every execution-tree entry that the compiler would copy, excluding
        only deterministic runtime caches and dataset inputs that are mounted
        independently under their own split fingerprints.  Adapter descriptor
        semantics are retained with ``source_revision`` normalized to avoid a
        self-referential digest.
        """
        exclusions: set[Path] = set()
        for artifacts in self.dataset_split_inputs().values():
            for artifact in artifacts:
                for candidate in (artifact.lexical_path, artifact.resolved_path):
                    try:
                        relative = Path(candidate).relative_to(self.source_root)
                    except ValueError:
                        continue
                    if not relative.parts or ".." in relative.parts:
                        raise AdapterError("dataset input encompasses trainer source")
                    exclusions.add(relative)

        manifest: list[dict[str, Any]] = []
        total_bytes = 0
        for directory, directory_names, file_names in os.walk(
            self.source_root, topdown=True, followlinks=False
        ):
            current = Path(directory)
            retained_directories: list[str] = []
            for name in sorted(directory_names):
                path = current / name
                relative = path.relative_to(self.source_root)
                if (
                    name in _IGNORED_EXECUTION_DIRECTORIES
                    or _is_within_exclusion(relative, exclusions)
                ):
                    continue
                if path.is_symlink():
                    _confined(path, self.source_root, must_exist=True)
                    manifest.append({
                        "relative_path": relative.as_posix(),
                        "kind": "symlink",
                        "target": os.readlink(path),
                    })
                else:
                    retained_directories.append(name)
            directory_names[:] = retained_directories

            for name in sorted(file_names):
                path = current / name
                relative = path.relative_to(self.source_root)
                if (
                    name in _IGNORED_EXECUTION_DIRECTORIES
                    or name.endswith(_IGNORED_EXECUTION_SUFFIXES)
                    or _is_within_exclusion(relative, exclusions)
                ):
                    continue
                if path.is_symlink():
                    _confined(path, self.source_root, must_exist=True)
                    manifest.append({
                        "relative_path": relative.as_posix(),
                        "kind": "symlink",
                        "target": os.readlink(path),
                    })
                    continue
                mode = path.stat().st_mode
                if not stat.S_ISREG(mode):
                    raise AdapterError(
                        f"installed-source tree contains unsupported entry: {relative}"
                    )
                total_bytes += path.stat().st_size
                descriptor_hash = _normalized_adapter_descriptor(path)
                if descriptor_hash is not None:
                    manifest.append({
                        "relative_path": relative.as_posix(),
                        "kind": "adapter_descriptor",
                        "semantic_sha256": descriptor_hash,
                        "executable": bool(mode & stat.S_IXUSR),
                    })
                else:
                    manifest.append({
                        "relative_path": relative.as_posix(),
                        "kind": "file",
                        "sha256": _hash_file(path),
                        "executable": bool(mode & stat.S_IXUSR),
                    })
                if len(manifest) > self._MAX_SOURCE_FILES:
                    raise AdapterError("installed-source manifest exceeded the file limit")
                if total_bytes > self._MAX_SOURCE_BYTES:
                    raise AdapterError("installed-source manifest exceeded the byte limit")
        if not manifest:
            raise AdapterError("installed-source manifest is empty")
        return canonical_hash({
            "manifest_version": 2,
            "entries": sorted(
                manifest, key=lambda item: (item["relative_path"], item["kind"])
            ),
        })

    def _source_batch_exclusions(self) -> set[Path]:
        exclusions: set[Path] = set()
        for artifacts in self.dataset_split_inputs().values():
            for artifact in artifacts:
                for candidate in (artifact.lexical_path, artifact.resolved_path):
                    try:
                        relative = Path(candidate).relative_to(self.source_root)
                    except ValueError:
                        continue
                    if not relative.parts or ".." in relative.parts:
                        raise AdapterError("dataset input encompasses trainer source")
                    exclusions.add(relative)
        return exclusions

    def _installed_source_snapshot(
        self, root_descriptor: int, exclusions: set[Path],
    ) -> tuple[str, dict[str, tuple[int, ...]], dict[str, str]]:
        """Hash manifest-v2 semantics with fail-closed descriptor-relative traversal."""
        manifest: list[dict[str, Any]] = []
        identities: dict[str, tuple[int, ...]] = {}
        raw_digests: dict[str, str] = {}
        total_bytes = 0
        scanned_entries = 0

        def retained_names(directory: int, relative_directory: Path):
            nonlocal scanned_entries
            retained = []
            with os.scandir(directory) as iterator:
                for entry in iterator:
                    scanned_entries += 1
                    if scanned_entries > 2 * self._MAX_FINGERPRINT_FILES:
                        raise AdapterError("installed-source traversal exceeded the entry limit")
                    name = entry.name
                    relative = relative_directory / name
                    if name in _IGNORED_EXECUTION_DIRECTORIES or _is_within_exclusion(relative, exclusions):
                        continue
                    metadata = os.stat(name, dir_fd=directory, follow_symlinks=False)
                    is_directory = stat.S_ISDIR(metadata.st_mode)
                    if stat.S_ISLNK(metadata.st_mode):
                        is_directory = (self.source_root / relative).is_dir()
                    if not is_directory and name.endswith(_IGNORED_EXECUTION_SUFFIXES):
                        continue
                    retained.append((name, metadata))
            return sorted(retained, key=lambda item: item[0])

        def visit(directory: int, relative_directory: Path) -> None:
            nonlocal total_bytes
            identities[relative_directory.as_posix()] = _source_entry_identity(
                os.fstat(directory), directory=True,
            )
            if len(identities) > self._MAX_FINGERPRINT_FILES:
                raise AdapterError("installed-source traversal exceeded the entry limit")
            names = retained_names(directory, relative_directory)
            for name, metadata in names:
                relative = relative_directory / name
                if stat.S_ISDIR(metadata.st_mode):
                    child = os.open(
                        name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                        dir_fd=directory,
                    )
                    try:
                        identity = _source_entry_identity(metadata, directory=True)
                        if _source_entry_identity(os.fstat(child), directory=True) != identity:
                            raise AdapterError("installed-source directory changed before traversal")
                        visit(child, relative)
                        if _source_entry_identity(os.stat(name, dir_fd=directory, follow_symlinks=False), directory=True) != identity:
                            raise AdapterError("installed-source directory changed during traversal")
                    finally:
                        os.close(child)
                    continue
                path = self.source_root / relative
                if stat.S_ISLNK(metadata.st_mode):
                    _confined(path, self.source_root, must_exist=True)
                    target = os.readlink(name, dir_fd=directory)
                    if _source_entry_identity(os.stat(name, dir_fd=directory, follow_symlinks=False)) != _source_entry_identity(metadata):
                        raise AdapterError("installed-source symlink changed during traversal")
                    identities[relative.as_posix()] = _source_entry_identity(metadata)
                    manifest.append({"relative_path": relative.as_posix(), "kind": "symlink", "target": target})
                else:
                    raw, identity = _read_source_entry(directory, name, maximum=self._MAX_SOURCE_BYTES - total_bytes)
                    if identity != _source_entry_identity(metadata):
                        raise AdapterError("installed-source entry changed after enumeration")
                    total_bytes += len(raw)
                    identities[relative.as_posix()] = identity
                    raw_digests[relative.as_posix()] = hashlib.sha256(raw).hexdigest()
                    descriptor_hash = _normalized_adapter_descriptor(path, source_bytes=raw)
                    entry = {"relative_path": relative.as_posix(), "executable": bool(identity[2] & stat.S_IXUSR)}
                    if descriptor_hash is None:
                        entry.update(kind="file", sha256=raw_digests[relative.as_posix()])
                    else:
                        entry.update(kind="adapter_descriptor", semantic_sha256=descriptor_hash)
                    manifest.append(entry)
                if len(manifest) > self._MAX_SOURCE_FILES:
                    raise AdapterError("installed-source manifest exceeded the file limit")
                if len(identities) > self._MAX_FINGERPRINT_FILES:
                    raise AdapterError("installed-source traversal exceeded the entry limit")
            # Directory times change for ignored caches too. Compare retained
            # membership and direct-entry identities instead; a late execution
            # member may not disappear from the closing scan's inventory.
            closing = retained_names(directory, relative_directory)
            if [name for name, _ in closing] != [name for name, _ in names]:
                raise AdapterError("installed-source membership changed during traversal")
            for name, metadata in closing:
                relative = (relative_directory / name).as_posix()
                identity = _source_entry_identity(metadata, directory=stat.S_ISDIR(metadata.st_mode))
                if identity != identities[relative]:
                    raise AdapterError("installed-source entry changed during traversal")

        visit(root_descriptor, Path("."))
        if not manifest:
            raise AdapterError("installed-source manifest is empty")
        return canonical_hash({
            "manifest_version": 2,
            "entries": sorted(manifest, key=lambda item: (item["relative_path"], item["kind"])),
        }), identities, raw_digests

    def read_authenticated_sources(
        self, relative_paths: Iterable[str],
    ) -> tuple[tuple[bytes, SourceEvidenceAttestation], ...]:
        """Authenticate one finite batch without retaining authority across calls.

        Eligible installed-source batches have exactly two complete tree scans.
        Git uses the unchanged singular path. Known dataset/cache exclusions
        raise BatchSourceNotApplicable before source reads; this is not an
        integrity-error fallback. No result escapes until the final bracket.
        """
        paths = []
        for relative in relative_paths:
            if len(paths) >= self._MAX_SOURCE_FILES:
                raise AdapterError("source evidence batch exceeded the file limit")
            if not isinstance(relative, str) or not relative:
                raise AdapterError("source evidence path must be a non-empty string")
            portable = PurePosixPath(relative)
            if portable.is_absolute() or not portable.parts or ".." in portable.parts:
                raise AdapterError("source evidence path must be normalized and relative")
            paths.append(portable.as_posix())
        if not self.source_revision.startswith("sha256:"):
            return tuple(self.read_authenticated_source(path) for path in paths)
        expected = self.source_revision.removeprefix("sha256:")
        if len(expected) != 64 or any(character not in "0123456789abcdef" for character in expected):
            raise AdapterError("installed-source revision must be sha256:<lowercase digest>")
        try:
            return self._read_installed_source_batch(tuple(paths), expected)
        except (OSError, UnicodeError, RecursionError) as exc:
            raise AdapterError(f"installed-source batch authentication failed: {exc}") from exc

    def _read_installed_source_batch(
        self, paths: tuple[str, ...], expected: str,
    ) -> tuple[tuple[bytes, SourceEvidenceAttestation], ...]:
        binding = (self.spec.canonical_fingerprint, self.source_revision, self.source_root)
        exclusions = self._source_batch_exclusions()
        for path in paths:
            relative = Path(path)
            if (_is_within_exclusion(relative, exclusions)
                    or any(part in _IGNORED_EXECUTION_DIRECTORIES for part in relative.parts)
                    or relative.name.endswith(_IGNORED_EXECUTION_SUFFIXES)):
                raise BatchSourceNotApplicable("selected source is excluded from the execution manifest")
        ancestors = _source_root_identity(self.source_root)
        with ExitStack() as stack:
            root = open_directory_nofollow(self.source_root)
            stack.callback(os.close, root)
            before, identities, raw_digests = self._installed_source_snapshot(root, exclusions)
            if before != expected:
                raise AdapterError("trainer source manifest mismatch before batch read")
            authenticated = {}
            selected_bytes = 0
            for path in dict.fromkeys(paths):
                portable = PurePosixPath(path)
                with ExitStack() as parents:
                    parent = root
                    prefix = Path(".")
                    for component in portable.parts[:-1]:
                        parent = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=parent)
                        parents.callback(os.close, parent)
                        prefix /= component
                        if _source_entry_identity(os.fstat(parent), directory=True) != identities.get(prefix.as_posix()):
                            raise AdapterError("source evidence parent identity changed")
                    raw, identity = _read_source_entry(parent, portable.name, maximum=self._MAX_SOURCE_EVIDENCE_BYTES)
                    if identity != identities.get(path) or hashlib.sha256(raw).hexdigest() != raw_digests.get(path):
                        raise AdapterError("selected source is not the authenticated manifest member")
                selected_bytes += len(raw)
                if selected_bytes > self._MAX_SOURCE_BYTES:
                    raise AdapterError("source evidence batch exceeded the byte limit")
                authenticated[path] = (raw, SourceEvidenceAttestation(
                    identity_kind=SourceEvidenceIdentityKind.INSTALLED_SOURCE_MANIFEST,
                    adapter_fingerprint=binding[0], source_root=str(binding[2]),
                    source_revision=binding[1], resolved_source_revision=before,
                    relative_path=path, blob_sha256=hashlib.sha256(raw).hexdigest(),
                    size_bytes=len(raw), source_manifest_sha256=before,
                ))
            after, final_identities, final_digests = self._installed_source_snapshot(root, exclusions)
            if after != before or final_identities != identities or final_digests != raw_digests:
                raise AdapterError("installed source identity changed during batch authentication")
            if (_source_root_identity(self.source_root) != ancestors
                    or self._source_batch_exclusions() != exclusions
                    or (self.spec.canonical_fingerprint, self.source_revision, self.source_root) != binding):
                raise AdapterError("installed source identity changed during batch authentication")
        return tuple(authenticated[path] for path in paths)

    def verify_source_evidence_batch(
        self, pairs: Iterable[tuple[SourceEvidenceAttestation, bytes]],
    ) -> None:
        """Reauthenticate every claim, including duplicate paths, in one finite batch."""
        claims = []
        for attestation, content in pairs:
            if len(claims) >= self._MAX_SOURCE_FILES:
                raise AdapterError("source evidence batch exceeded the file limit")
            if not isinstance(attestation, SourceEvidenceAttestation) or not isinstance(content, bytes):
                raise AdapterError("source evidence needs typed attestation and bytes")
            if attestation.adapter_fingerprint != self.spec.canonical_fingerprint:
                raise AdapterError("source evidence adapter fingerprint mismatch")
            if attestation.blob_sha256 != hashlib.sha256(content).hexdigest():
                raise AdapterError("source evidence content digest mismatch")
            if attestation.size_bytes != len(content):
                raise AdapterError("source evidence byte size mismatch")
            claims.append((attestation, content))
        current = self.read_authenticated_sources(item.relative_path for item, _ in claims)
        for (attestation, content), (raw, expected_attestation) in zip(claims, current):
            if content != raw or attestation != expected_attestation:
                raise AdapterError("source evidence attestation or content differs from pinned source")

    def read_authenticated_source(
        self, relative_path: str,
    ) -> tuple[bytes, SourceEvidenceAttestation]:
        """Return bytes authenticated by a pinned Git blob or source manifest.

        Evidence is read only after the full adapter source identity succeeds,
        and the identity is checked again after reading.  Git-backed trainers
        additionally bind the exact bytes to the blob at the resolved commit;
        installed trainers bind them to the complete declared source manifest.
        Symlinked paths are rejected so the attested relative path cannot name
        a different object than the bytes inspected by Discovery.
        """
        if not isinstance(relative_path, str) or not relative_path:
            raise AdapterError("source evidence path must be a non-empty string")
        portable = PurePosixPath(relative_path)
        if (
            portable.is_absolute()
            or not portable.parts
            or any(part in {"", ".", ".."} for part in portable.parts)
        ):
            raise AdapterError(
                f"source evidence path must be normalized and relative: {relative_path!r}"
            )
        lexical = self.source_root.joinpath(*portable.parts)
        resolved = self._source_path(portable.as_posix(), must_exist=True)
        if resolved != lexical:
            raise AdapterError(
                f"source evidence path must not traverse a symlink: {relative_path!r}"
            )
        try:
            file_stat = resolved.stat()
        except OSError as exc:
            raise AdapterError(
                f"cannot stat source evidence path {relative_path!r}: {exc}"
            ) from exc
        if not stat.S_ISREG(file_stat.st_mode):
            raise AdapterError(
                f"source evidence path is not a regular file: {relative_path!r}"
            )
        if file_stat.st_size > self._MAX_SOURCE_EVIDENCE_BYTES:
            raise AdapterError("source evidence file exceeded the byte limit")

        self.verify_source_revision()
        if self.source_revision.startswith("sha256:"):
            manifest_before = self.source_manifest_hash()
            expected_manifest = self.source_revision.removeprefix("sha256:")
            if manifest_before != expected_manifest:
                raise AdapterError("installed source changed before evidence read")
            raw = resolved.read_bytes()
            manifest_after = self.source_manifest_hash()
            if manifest_after != manifest_before:
                raise AdapterError("installed source changed while evidence was read")
            attestation = SourceEvidenceAttestation(
                identity_kind=SourceEvidenceIdentityKind.INSTALLED_SOURCE_MANIFEST,
                adapter_fingerprint=self.spec.canonical_fingerprint,
                source_root=str(self.source_root),
                source_revision=self.source_revision,
                resolved_source_revision=manifest_before,
                relative_path=portable.as_posix(),
                blob_sha256=hashlib.sha256(raw).hexdigest(),
                size_bytes=len(raw),
                source_manifest_sha256=manifest_before,
            )
            return raw, attestation

        resolved_revision = _run_source_git(
            self.source_root,
            ("rev-parse", f"{self.source_revision}^{{commit}}"),
            timeout_seconds=10,
        )
        blob_oid = _run_source_git(
            self.source_root,
            ("rev-parse", f"{resolved_revision}:{portable.as_posix()}"),
            timeout_seconds=10,
        )
        object_type = _run_source_git(
            self.source_root,
            ("cat-file", "-t", blob_oid),
            timeout_seconds=10,
        )
        if object_type != "blob":
            raise AdapterError(
                f"pinned source evidence object is not a blob: {relative_path!r}"
            )
        raw = resolved.read_bytes()
        live_blob_oid = _run_source_git(
            self.source_root,
            ("hash-object", "--no-filters", "--stdin"),
            timeout_seconds=10,
            input_bytes=raw,
        )
        if live_blob_oid != blob_oid:
            raise AdapterError(
                f"working-tree bytes differ from pinned Git blob: {relative_path!r}"
            )
        self.verify_source_revision()
        attestation = SourceEvidenceAttestation(
            identity_kind=SourceEvidenceIdentityKind.GIT_BLOB,
            adapter_fingerprint=self.spec.canonical_fingerprint,
            source_root=str(self.source_root),
            source_revision=self.source_revision,
            resolved_source_revision=resolved_revision,
            relative_path=portable.as_posix(),
            blob_sha256=hashlib.sha256(raw).hexdigest(),
            size_bytes=len(raw),
            git_blob_oid=blob_oid,
        )
        return raw, attestation

    def verify_source_evidence(
        self,
        attestation: SourceEvidenceAttestation,
        content: bytes,
    ) -> None:
        """Re-authenticate a source attestation against this exact adapter."""
        if not isinstance(attestation, SourceEvidenceAttestation):
            raise AdapterError("source evidence has no typed attestation")
        if not isinstance(content, bytes):
            raise AdapterError("source evidence content must be bytes")
        if attestation.adapter_fingerprint != self.spec.canonical_fingerprint:
            raise AdapterError("source evidence adapter fingerprint mismatch")
        if Path(attestation.source_root).expanduser().resolve() != self.source_root:
            raise AdapterError("source evidence root does not match the trainer adapter")
        if attestation.source_revision != self.source_revision:
            raise AdapterError("source evidence revision does not match the trainer adapter")
        if attestation.blob_sha256 != hashlib.sha256(content).hexdigest():
            raise AdapterError("source evidence content digest mismatch")
        if attestation.size_bytes != len(content):
            raise AdapterError("source evidence byte size mismatch")
        current, expected = self.read_authenticated_source(attestation.relative_path)
        if current != content:
            raise AdapterError("source evidence content differs from pinned source")
        if expected != attestation:
            raise AdapterError("source evidence attestation differs from pinned source")

    def clone_for_source(
        self,
        source_root: Path,
        *,
        source_revision: str | None = None,
        model_fingerprint: str | None = None,
    ) -> "CommandTrainerAdapter":
        """Rebind this declarative adapter to one isolated recipe checkout."""
        cloned_spec = replace(
            self._spec,
            source_root=str(source_root.expanduser().resolve()),
            source_revision=source_revision or self.source_revision,
            model_fingerprint=model_fingerprint or self._spec.model_fingerprint,
        )
        return type(self)(cloned_spec)

    def resolve_base_config(
        self, overrides: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        """Resolve bounded overrides without changing immutable config fields."""
        config_path = self._source_path(self._spec.base_config, must_exist=True)
        base = dict(_load_mapping(config_path, format_hint=self._spec.config_format))
        if overrides is None:
            return _immutable_mapping(base)
        if not isinstance(overrides, Mapping):
            raise AdapterError("configuration overrides must be an object")
        merged = _deep_merge(base, overrides)
        for dotted_path in self._spec.immutable_config_fields:
            before = _get_config_path(base, dotted_path)
            after = _get_config_path(merged, dotted_path)
            if before != after:
                raise AdapterError(f"immutable configuration field was changed: {dotted_path}")
        # Canonical hashing is also a bounded JSON-type/finite-number check.
        canonical_hash(merged)
        return _immutable_mapping(merged)

    def inspect(self) -> TrainerInspection:
        """Return bounded static inspection evidence for the trainer."""
        source_by_path: dict[Path, set[str]] = {}
        for surface, paths in self.relevant_source_files().items():
            for path in paths:
                source_by_path.setdefault(path, set()).add(surface)
        if len(source_by_path) > self._MAX_SOURCE_FILES:
            raise AdapterError("trainer source inspection exceeded the file limit")
        total_bytes = sum(path.stat().st_size for path in source_by_path)
        if total_bytes > self._MAX_SOURCE_BYTES:
            raise AdapterError("trainer source inspection exceeded the byte limit")

        descriptions: list[SourceFileDescription] = []
        dataclasses: list[DataclassDescription] = []
        for path in sorted(source_by_path):
            relative = path.relative_to(self.source_root).as_posix()
            raw = path.read_bytes()
            descriptions.append(SourceFileDescription(
                relative_path=relative,
                sha256=hashlib.sha256(raw).hexdigest(),
                size_bytes=len(raw),
                surfaces=tuple(sorted(source_by_path[path])),
            ))
            if path.suffix == ".py":
                dataclasses.extend(_inspect_dataclasses(path, raw, relative))

        config_schema: dict[str, str] = {}
        schema_paths = self._spec.schema_paths or (self._spec.base_config,)
        for relative in schema_paths:
            schema_path = self._source_path(relative, must_exist=True)
            if schema_path.suffix.lower() == ".py":
                raw = schema_path.read_bytes()
                dataclasses.extend(
                    _inspect_dataclasses(schema_path, raw, schema_path.relative_to(self.source_root).as_posix())
                )
            else:
                config = _load_mapping(schema_path)
                _flatten_schema(config, "", config_schema)
        unique_dataclasses = {
            (item.source_path, item.qualified_name): item for item in dataclasses
        }
        return TrainerInspection(
            source_revision=self.source_revision,
            config_schema=config_schema,
            dataclasses=tuple(unique_dataclasses[key] for key in sorted(unique_dataclasses)),
            source_files=tuple(descriptions),
            plugin_locations=tuple(str(path) for path in self.plugin_locations()),
        )

    def inspect_trainer_schema(self) -> Mapping[str, str]:
        """Return flattened configuration field types."""
        return self.inspect().config_schema

    def inspect_dataclasses(self) -> tuple[DataclassDescription, ...]:
        """Return trainer dataclasses found through static syntax inspection."""
        return self.inspect().dataclasses

    def build_training_command(
        self,
        *,
        config_path: Path,
        output_dir: Path,
        checkpoint: Path | None = None,
        extra_context: Mapping[str, str | int | float | Path] | None = None,
    ) -> CommandInvocation:
        """Render a shell-free training command and optional resume arguments."""
        context = self._command_context(config_path, output_dir, checkpoint, extra_context)
        invocation = _render_command(self._spec.train_command, context, "training")
        if checkpoint is not None:
            resume_tokens = tuple(
                _render_token(token, context, "checkpoint_policy.resume_argv")
                for token in self._spec.checkpoint_policy.resume_argv
            )
            invocation = CommandInvocation(
                argv=invocation.argv + resume_tokens,
                cwd=invocation.cwd,
                environment=invocation.environment,
                intention=invocation.intention,
            )
        return invocation

    def build_evaluation_command(
        self,
        *,
        config_path: Path,
        output_dir: Path,
        checkpoint: Path,
        extra_context: Mapping[str, str | int | float | Path] | None = None,
    ) -> CommandInvocation:
        """Render a shell-free standalone evaluation command."""
        context = self._command_context(config_path, output_dir, checkpoint, extra_context)
        return _render_command(self._spec.evaluation_command, context, "evaluation")

    def build_smoke_command(
        self,
        *,
        config_path: Path,
        output_dir: Path,
        extra_context: Mapping[str, str | int | float | Path] | None = None,
    ) -> CommandInvocation:
        """Render the adapter-declared bounded smoke command."""
        if not self._spec.capabilities.one_batch_smoke or self._spec.smoke_command is None:
            raise AdapterError("trainer adapter does not declare a one-batch smoke command")
        context = self._command_context(config_path, output_dir, None, extra_context)
        return _render_command(self._spec.smoke_command, context, "one_batch_smoke")

    def build_one_batch_smoke_command(
        self,
        *,
        config_path: Path,
        output_dir: Path,
        extra_context: Mapping[str, str | int | float | Path] | None = None,
    ) -> CommandInvocation:
        """Render the adapter-declared one-batch smoke command."""
        return self.build_smoke_command(
            config_path=config_path, output_dir=output_dir, extra_context=extra_context
        )

    def trusted_feasibility_files(self) -> Mapping[str, Path]:
        """Return original, hash-verified files outside the patch trust domain."""
        result: dict[str, Path] = {}
        harness = self._spec.trusted_feasibility_harness
        for relative, expected in harness.files.items():
            path = self._source_path(relative, must_exist=True)
            observed = _hash_file(path)
            if observed != expected:
                raise AdapterError(
                    "trusted feasibility harness hash mismatch for "
                    f"{relative}: expected {expected}, found {observed}"
                )
            result[relative] = path
        return MappingProxyType(result)

    def build_trusted_feasibility_command(
        self,
        *,
        isolated_source_root: Path,
        config_path: Path,
        output_dir: Path,
    ) -> CommandInvocation:
        """Render the immutable, hash-verified feasibility harness command."""
        files = self.trusted_feasibility_files()
        harness = self._spec.trusted_feasibility_harness
        entrypoint = files[harness.entrypoint]
        context = self._command_context(config_path, output_dir, None, None)
        context.update({
            "source_root": isolated_source_root.expanduser().resolve(),
            "trusted_harness": entrypoint,
        })
        return _render_command(
            harness.command, context, "trusted feasibility harness"
        )

    def trusted_fold_partitioner_files(self) -> Mapping[str, Path]:
        """Return original, hash-verified fold-partitioner files."""
        partitioner = self._spec.trusted_fold_partitioner
        if partitioner is None:
            raise AdapterError(
                "generated confirmation folds require a trusted_fold_partitioner"
            )
        result: dict[str, Path] = {}
        for relative, expected in partitioner.files.items():
            path = self._source_path(relative, must_exist=True)
            observed = _hash_file(path)
            if observed != expected:
                raise AdapterError(
                    "trusted fold partitioner hash mismatch for "
                    f"{relative}: expected {expected}, found {observed}"
                )
            result[relative] = path
        return MappingProxyType(result)

    def build_trusted_fold_partitioner_command(
        self,
        *,
        partition_request: Path,
        output_dir: Path,
    ) -> CommandInvocation:
        """Render the immutable partitioner command outside recipe control."""
        files = self.trusted_fold_partitioner_files()
        partitioner = self._spec.trusted_fold_partitioner
        assert partitioner is not None
        context = self._command_context(
            partition_request, output_dir, None, None
        )
        context.update({
            "trusted_fold_partitioner": files[partitioner.entrypoint],
            "partition_request": partition_request.expanduser().resolve(),
        })
        return _render_command(
            partitioner.command, context, "trusted fold partitioner"
        )

    def parse_metrics(
        self,
        *,
        stdout: str = "",
        stderr: str = "",
        output_dir: Path | None = None,
    ) -> Mapping[str, float]:
        """Preserve the scalar-only adapter API over the typed result parser."""
        return self.parse_result(
            stdout=stdout, stderr=stderr, output_dir=output_dir
        ).metrics

    def parse_result(
        self,
        *,
        stdout: str = "",
        stderr: str = "",
        output_dir: Path | None = None,
    ) -> ParsedTrainerResult:
        """Parse one bounded, structured, fully typed evaluation result."""
        parser = self._spec.metric_parser
        if parser.source == "stdout":
            raw = stdout
        elif parser.source == "stderr":
            raw = stderr
        else:
            if output_dir is None:
                raise AdapterError("metric parser requires output_dir for a file source")
            rendered = _render_token(
                parser.file_path or "", {"output_dir": output_dir}, "metric_parser.file_path"
            )
            metric_path = Path(rendered)
            if not metric_path.is_absolute():
                metric_path = output_dir / metric_path
            metric_path = _confined(metric_path, output_dir.resolve(), must_exist=True)
            if metric_path.stat().st_size > parser.maximum_bytes:
                raise AdapterError("metric file exceeds configured maximum_bytes")
            raw = metric_path.read_text(encoding="utf-8")
        if len(raw.encode("utf-8")) > parser.maximum_bytes:
            raise AdapterError("metric output exceeds configured maximum_bytes")
        payloads = _parse_structured_output(raw, parser.format)
        selected: Mapping[str, Any] | None = None
        for payload in reversed(payloads):
            if all(
                _lookup_metric(payload, path, missing_ok=True) is not _MISSING
                for path in parser.metric_paths.values()
            ):
                selected = payload
                break
        if selected is None:
            raise AdapterError("no structured metric record contained every declared metric path")
        metrics: dict[str, float] = {}
        for name, path in parser.metric_paths.items():
            value = _lookup_metric(selected, path)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise AdapterError(f"metric {name!r} is not numeric")
            normalized = float(value)
            if not math.isfinite(normalized):
                raise AdapterError(f"metric {name!r} is non-finite")
            metrics[name] = normalized
        missing = set(parser.required_metrics) - set(metrics)
        if missing:
            raise AdapterError(f"required metrics were not emitted: {sorted(missing)}")
        slice_metrics = _parse_slice_metrics(selected, parser.slice_metrics_path)
        learning_curve = _parse_learning_curve(
            selected,
            curve_path=parser.learning_curve_path,
            step_path=parser.learning_curve_step_path,
            metric_paths=parser.learning_curve_metric_paths,
            wall_time_path=parser.learning_curve_wall_time_path,
        )
        resource_values: dict[str, Any] = {}
        resource_provenance: dict[str, str] = {}
        for name, path in parser.resource_paths.items():
            resource_values[name] = _lookup_metric(selected, path)
            resource_provenance[name] = (
                f"trainer_reported:{parser.source}:{parser.format}:{path}"
            )
        try:
            resource_usage = ResourceProfile.from_dict(
                resource_values, path="trainer_result.resource_usage"
            )
            return ParsedTrainerResult(
                metrics=metrics,
                slice_metrics=slice_metrics,
                learning_curve=learning_curve,
                resource_usage=resource_usage,
                resource_provenance=resource_provenance,
            )
        except SchemaValidationError as exc:
            raise AdapterError(f"invalid typed trainer result: {exc}") from exc

    def discover_checkpoints(
        self, output_dir: Path, *, hash_files: bool = False,
    ) -> tuple[CheckpointArtifact, ...]:
        """Discover distinct best/latest checkpoints under the output root."""
        output_root = output_dir.expanduser().resolve()
        if not output_root.is_dir():
            raise AdapterError(f"checkpoint output directory does not exist: {output_root}")
        pointer = self._read_latest_checkpoint_pointer(output_root)
        found: dict[Path, str] = {}
        for role, patterns in (
            ("metric_best", self._spec.checkpoint_policy.best_patterns),
            ("fixed_endpoint", self._spec.checkpoint_policy.fixed_endpoint_patterns),
            ("latest_progress", self._spec.checkpoint_policy.latest_patterns),
            ("confirmation_selected", self._spec.checkpoint_policy.confirmation_selected_patterns),
        ):
            for pattern in patterns:
                for candidate in output_root.glob(pattern):
                    try:
                        resolved = _confined(candidate, output_root, must_exist=True)
                    except (AdapterError, RuntimeError, OSError) as exc:
                        raise AdapterError(f"unsafe checkpoint path {candidate}: {exc}") from exc
                    if not (resolved.is_file() or resolved.is_dir()):
                        continue
                    existing = found.get(resolved)
                    if existing and existing != role:
                        raise AdapterError(f"checkpoint is ambiguously both best and latest: {resolved}")
                    found[resolved] = role
        if self._spec.checkpoint_policy.latest_pointer_filename is not None:
            latest = {path for path, role in found.items() if role == "latest_progress"}
            if pointer is None:
                if latest:
                    raise AdapterError("latest checkpoint pointer is absent despite matching artifacts")
            else:
                selected = pointer[0]
                if selected not in latest:
                    raise AdapterError("latest checkpoint pointer must name an existing latest-pattern artifact")
                found = {path: role for path, role in found.items()
                         if role != "latest_progress" or path == selected}
        artifacts = []
        for path, role in sorted(found.items(), key=lambda item: str(item[0])):
            stat = path.stat()
            artifacts.append(CheckpointArtifact(
                path=str(path),
                role=role,
                size_bytes=_path_size(path),
                modified_ns=stat.st_mtime_ns,
                sha256=_hash_path(path) if hash_files else None,
            ))
        if self._read_latest_checkpoint_pointer(output_root) != pointer:
            raise AdapterError("latest checkpoint pointer changed during discovery")
        return tuple(artifacts)

    def _read_latest_checkpoint_pointer(
        self, output_root: Path,
    ) -> tuple[Path, bytes, tuple[int, ...]] | None:
        """Read an explicit atomic pointer, never guess from names or mtimes.

        Retained generations can match latest_patterns, but only the published
        relative_path is resumable. Content hashes and compatibility are still
        checked by the ordinary checkpoint path; pointer metadata is not proof
        of checkpoint contents or training progress.
        """
        name = self._spec.checkpoint_policy.latest_pointer_filename
        if name is None:
            return None
        pointer = output_root / name
        parent = None
        try:
            parent = open_directory_nofollow(pointer.parent)
            try:
                descriptor = os.open(
                    pointer.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                    dir_fd=parent,
                )
            except FileNotFoundError:
                return None
            with os.fdopen(descriptor, "rb") as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > 65536:
                    raise AdapterError("latest checkpoint pointer must be a small regular unaliased file")
                raw = stream.read(65537)
                after = os.fstat(stream.fileno())
                current = os.stat(pointer.name, dir_fd=parent, follow_symlinks=False)

            def identity(info):
                return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

            if len(raw) > 65536 or identity(before) != identity(after) or identity(after) != identity(current):
                raise AdapterError("latest checkpoint pointer changed while reading")
            value = _load_mapping(pointer, format_hint="json", source_bytes=raw)
            relative = value.get("relative_path")
            if not isinstance(relative, str) or any(character in relative for character in "\\\x00*?[]"):
                raise AdapterError("latest checkpoint pointer requires a literal relative_path")
            portable = PurePosixPath(relative)
            if (portable.is_absolute() or not portable.parts or portable.as_posix() != relative
                    or any(part in {".", ".."} for part in portable.parts)):
                raise AdapterError("latest checkpoint pointer relative_path is not normalized and confined")
            selected = output_root / relative
            if selected == pointer or _confined(selected, output_root, must_exist=True) != selected:
                raise AdapterError("latest checkpoint pointer target must not traverse an alias")
            return selected, raw, identity(after)
        except FileNotFoundError as exc:
            # A missing pointer-parent is only an unpublished state. A pointer
            # whose target disappeared must not silently fall back to history.
            if parent is None:
                return None
            raise AdapterError("latest checkpoint pointer names an absent artifact") from exc
        except (OSError, RuntimeError, UnicodeError) as exc:
            raise AdapterError(f"unsafe latest checkpoint pointer: {exc}") from exc
        finally:
            if parent is not None:
                os.close(parent)

    def dataset_split_inputs(
        self, split_names: Iterable[str] | None = None,
    ) -> Mapping[str, tuple[DatasetInputArtifact, ...]]:
        """Resolve selected dataset declarations without discarding aliases."""
        available = self._spec.dataset_fingerprint_inputs
        selected = tuple(available) if split_names is None else tuple(dict.fromkeys(split_names))
        unknown = sorted(set(selected) - set(available))
        if unknown:
            raise AdapterError(f"dataset split inputs are not declared for: {unknown}")
        result: dict[str, tuple[DatasetInputArtifact, ...]] = {}
        for split_name in selected:
            remote = self._spec.remote_dataset_inputs.get(split_name)
            if remote:
                result[split_name] = tuple(DatasetInputArtifact(
                    declared_path=item.target_path, lexical_path=item.target_path,
                    resolved_path=item.target_path, kind=item.kind, remote_input=item,
                ) for item in remote)
                continue
            artifacts = []
            for declared in available[split_name]:
                declared_path = Path(declared).expanduser()
                if declared_path.is_absolute():
                    lexical = Path(os.path.abspath(str(declared_path)))
                    try:
                        resolved = lexical.resolve(strict=True)
                    except OSError as exc:
                        raise AdapterError(
                            f"dataset input does not exist for split {split_name!r}: "
                            f"{declared}"
                        ) from exc
                else:
                    # _source_path supplies the confinement check.  Keep a
                    # separate absolute lexical identity before resolving it.
                    lexical = Path(os.path.abspath(str(self.source_root / declared_path)))
                    resolved = self._source_path(declared, must_exist=True)
                if resolved.is_file():
                    kind = "file"
                elif resolved.is_dir():
                    kind = "directory"
                else:
                    raise AdapterError(
                        f"dataset input is not a file or directory for split "
                        f"{split_name!r}: {declared}"
                    )
                artifacts.append(DatasetInputArtifact(
                    declared_path=declared,
                    lexical_path=str(lexical),
                    resolved_path=str(resolved),
                    kind=kind,
                ))
            result[split_name] = tuple(artifacts)
        return MappingProxyType(result)

    def dataset_split_fingerprints(
        self, split_names: Iterable[str] | None = None,
    ) -> Mapping[str, str]:
        """Fingerprint each selected split over its immutable declared inputs."""
        result: dict[str, str] = {}
        inputs = self.dataset_split_inputs(split_names)
        for split_name, artifacts in inputs.items():
            remote = self._spec.remote_dataset_inputs.get(split_name)
            if remote:
                # This authenticates the operator's declared byte contract,
                # not the remote filesystem. SDK staging must check the bytes.
                result[split_name] = canonical_hash({
                    "profile": "remote_dataset_manifest_v1", "inputs": remote,
                })
                continue
            files: set[Path] = set()
            for artifact in artifacts:
                base = Path(artifact.resolved_path)
                if base.is_dir():
                    files.update(path for path in base.rglob("*") if path.is_file())
                else:
                    files.add(base)
            if len(files) > self._MAX_FINGERPRINT_FILES:
                raise AdapterError(f"dataset split {split_name!r} exceeds fingerprint file limit")
            total = sum(path.stat().st_size for path in files)
            if total > self._MAX_FINGERPRINT_BYTES:
                raise AdapterError(f"dataset split {split_name!r} exceeds fingerprint byte limit")
            digest = hashlib.sha256()
            for path in sorted(files):
                resolved = path.resolve(strict=True)
                # Absolute inputs are intentionally declared by the user.  The
                # normalized absolute identity prevents two external datasets
                # with identical basenames from colliding.
                try:
                    identity = resolved.relative_to(self.source_root).as_posix()
                except ValueError:
                    identity = str(resolved)
                digest.update(identity.encode("utf-8"))
                digest.update(b"\0")
                with resolved.open("rb") as stream:
                    while chunk := stream.read(1024 * 1024):
                        digest.update(chunk)
                digest.update(b"\0")
            result[split_name] = digest.hexdigest()
        return MappingProxyType(result)

    def evaluator_fingerprint(self) -> str:
        """Fingerprint the executable evaluator contract from pinned inputs.

        The problem file and adapter are separate trust boundaries.  Hashing
        the command/parser contract and every source file declared on the
        ``evaluation`` surface lets feasibility gates compare the user's
        immutable evaluator fingerprint with independently inspected trainer
        state instead of comparing a bundle to its own copied metadata.
        """
        sources = []
        for path in self.relevant_source_files().get("evaluation", ()):
            sources.append({
                "path": path.relative_to(self.source_root).as_posix(),
                "sha256": _hash_file(path),
            })
        return canonical_hash({
            "source_revision": self.source_revision,
            "evaluation_command": self._spec.evaluation_command.to_dict(),
            "metric_parser": self._spec.metric_parser.to_dict(),
            "evaluation_sources": sources,
        })

    def relevant_source_files(self) -> Mapping[str, tuple[Path, ...]]:
        """Resolve source files grouped by operator-declared behavior surface."""
        result: dict[str, tuple[Path, ...]] = {}
        unresolved: dict[str, tuple[str, ...]] = {}
        for surface, patterns in self._spec.relevant_source_files.items():
            paths: set[Path] = set()
            for pattern in patterns:
                for candidate in self.source_root.glob(pattern):
                    resolved = _confined(candidate, self.source_root, must_exist=True)
                    if resolved.is_file():
                        paths.add(resolved)
            result[surface] = tuple(sorted(paths))
            if not paths:
                unresolved[surface] = tuple(patterns)
        if unresolved:
            details = "; ".join(
                f"{surface}={list(patterns)!r}"
                for surface, patterns in sorted(unresolved.items())
            )
            raise AdapterError(
                "trainer adapter source-surface patterns resolved to no regular "
                f"files: {details}"
            )
        return MappingProxyType(result)

    def source_surface_bindings(
        self, relative_paths: Iterable[str],
    ) -> Mapping[str, tuple[str, ...]]:
        """Map materialized destinations to trusted adapter-declared surfaces.

        A proposal's ``changed_surfaces`` field is LLM-authored and therefore
        cannot be the authority for compatibility.  This mapping is derived
        only from the operator-authored adapter manifest: relevant-source glob
        declarations, dataset fingerprint inputs, configuration/schema files,
        and registered plugin locations.  A path may deliberately map to more
        than one surface; callers must treat that ambiguity conservatively.
        """
        normalized_paths: list[PurePosixPath] = []
        for value in sorted(set(relative_paths)):
            if not isinstance(value, str):
                raise AdapterError("source surface path must be a string")
            path = PurePosixPath(value)
            if (
                path.is_absolute()
                or not path.parts
                or any(part in {"", ".", ".."} for part in path.parts)
            ):
                raise AdapterError(
                    f"source surface path must be normalized and relative: {value!r}"
                )
            normalized_paths.append(path)

        configuration_paths = {
            PurePosixPath(value)
            for value in (self._spec.base_config, *self._spec.schema_paths)
        }
        dataset_roots = []
        for declared_paths in self._spec.dataset_fingerprint_inputs.values():
            for value in declared_paths:
                path = PurePosixPath(value)
                if not path.is_absolute():
                    dataset_roots.append(path)
        plugin_roots = tuple(PurePosixPath(value) for value in self._spec.plugin_locations)

        result: dict[str, tuple[str, ...]] = {}
        for path in normalized_paths:
            surfaces: set[str] = set()
            for surface, patterns in self._spec.relevant_source_files.items():
                if any(path.match(pattern) for pattern in patterns):
                    surfaces.add(surface)
            if any(path == root or root in path.parents for root in dataset_roots):
                surfaces.add("data")
            if path in configuration_paths:
                surfaces.add("configuration")
            if any(path == root or root in path.parents for root in plugin_roots):
                surfaces.add("plugin")
            result[path.as_posix()] = tuple(sorted(surfaces))
        return MappingProxyType(result)

    def config_path_bindings(
        self, dotted_paths: Iterable[str],
    ) -> Mapping[str, tuple[ConfigFieldBinding, ...]]:
        """Resolve config paths against operator-authored behavior bindings.

        The returned mapping includes every requested path. An empty tuple is
        an explicit unknown binding and must be handled fail-closed by recipe
        compilation and feasibility gates.
        """
        normalized: list[str] = []
        for value in sorted(set(dotted_paths)):
            if not isinstance(value, str) or not value:
                raise AdapterError("config binding path must be a non-empty string")
            parts = value.split(".")
            if any(
                not part
                or part[0] not in string.ascii_letters + string.digits
                or any(character not in string.ascii_letters + string.digits + "_:-" for character in part)
                for part in parts
            ):
                raise AdapterError(
                    f"config binding path must be a portable dotted path: {value!r}"
                )
            normalized.append(value)
        result = {
            path: tuple(
                binding
                for binding in self._spec.config_field_bindings
                if _config_pattern_matches(binding.path_pattern, path)
            )
            for path in normalized
        }
        return MappingProxyType(result)

    def plugin_locations(self) -> tuple[Path, ...]:
        """Return confined registered recipe-plugin locations."""
        return tuple(self._source_path(path, must_exist=True) for path in self._spec.plugin_locations)

    def estimate_resources(self, resolved_config: Mapping[str, Any]) -> ResourceProfile:
        """Return only the adapter-declared pre-execution resource estimate."""
        # The generic adapter must not invent a scaling law from arbitrary
        # config keys.  Trainers may update the declared profile after an
        # explicit profiling gate.
        canonical_hash(resolved_config)
        return self._spec.default_resource_profile

    def training_budget_values(
        self,
        resolved_config: Mapping[str, Any],
        *,
        limit_names: Iterable[str] | None = None,
    ) -> Mapping[str, int]:
        """Resolve operator-declared epoch/step controls from a recipe config.

        Discovery never guesses trainer-specific key names.  A user constraint
        is verifiable only when the adapter maps it to the trainer's exact
        configuration path; absent, missing, or non-integral values remain a
        fail-closed gate concern.
        """
        canonical_hash(resolved_config)
        selected = (
            set(self._spec.training_budget_config_paths)
            if limit_names is None else set(limit_names)
        )
        unknown = sorted(selected - set(self._spec.training_budget_config_paths))
        if unknown:
            raise AdapterError(
                f"training budget config paths are not declared for: {unknown}"
            )
        result: dict[str, int] = {}
        for limit_name, dotted_path in self._spec.training_budget_config_paths.items():
            if limit_name not in selected:
                continue
            value = _get_config_path(resolved_config, dotted_path)
            if value is _ABSENT:
                raise AdapterError(
                    f"declared {limit_name} config path is absent: {dotted_path}"
                )
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise AdapterError(
                    f"declared {limit_name} config path must resolve to a "
                    f"non-negative integer: {dotted_path}"
                )
            result[limit_name] = value
        return MappingProxyType(result)

    def check_checkpoint_compatibility(self, checkpoint: Path) -> CheckpointCompatibility:
        """Compare checkpoint metadata with the adapter's model fingerprint."""
        checkpoint_path = checkpoint.expanduser().resolve()
        if not checkpoint_path.exists() or not (checkpoint_path.is_file() or checkpoint_path.is_dir()):
            raise AdapterError(f"checkpoint does not exist: {checkpoint_path}")
        expected = self._spec.model_fingerprint
        metadata_name = self._spec.checkpoint_policy.metadata_filename
        if not expected:
            return CheckpointCompatibility(
                compatible=False,
                checkpoint_model_fingerprint=None,
                expected_model_fingerprint="",
                reason="adapter does not declare a model fingerprint",
            )
        if not metadata_name:
            return CheckpointCompatibility(
                compatible=False,
                checkpoint_model_fingerprint=None,
                expected_model_fingerprint=expected,
                reason="adapter does not declare checkpoint metadata semantics",
            )
        if checkpoint_path.is_dir():
            metadata_path = checkpoint_path / metadata_name
        else:
            metadata_path = checkpoint_path.parent / metadata_name
        if not metadata_path.is_file():
            return CheckpointCompatibility(
                compatible=False,
                checkpoint_model_fingerprint=None,
                expected_model_fingerprint=expected,
                reason=f"checkpoint metadata is absent: {metadata_name}",
            )
        metadata = _load_mapping(metadata_path, format_hint="json")
        observed = metadata.get(self._spec.checkpoint_policy.model_fingerprint_key)
        if not isinstance(observed, str):
            return CheckpointCompatibility(
                compatible=False,
                checkpoint_model_fingerprint=None,
                expected_model_fingerprint=expected,
                reason="checkpoint metadata has no string model fingerprint",
            )
        return CheckpointCompatibility(
            compatible=observed == expected,
            checkpoint_model_fingerprint=observed,
            expected_model_fingerprint=expected,
            reason="model fingerprints match" if observed == expected else "model fingerprints differ",
        )

    def _source_path(self, relative: str, *, must_exist: bool) -> Path:
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise AdapterError(f"adapter source path must be relative: {relative!r}")
        return _confined(self.source_root / path, self.source_root, must_exist=must_exist)

    def _command_context(
        self,
        config_path: Path,
        output_dir: Path,
        checkpoint: Path | None,
        extra: Mapping[str, str | int | float | Path] | None,
    ) -> dict[str, str | int | float | Path]:
        context: dict[str, str | int | float | Path] = {
            "source_root": self.source_root,
            "config": config_path.expanduser().resolve(),
            "output_dir": output_dir.expanduser().resolve(),
            "source_revision": self.source_revision,
            # Typed phase fields have safe planning defaults and are replaced
            # by the trusted controller at runtime. This lets one declarative
            # command template serve screening, confirmation, and final use.
            "phase": "planning",
            "split_name": "exploration",
            "split_purpose": "exploration_validation",
            "seed": 0,
            "fold": -1,
            "fold_seed": 0,
            "fold_count": 1,
            "fold_manifest": output_dir.expanduser().resolve() / "planning-folds.json",
            "faithful": 1,
            "trial_id": 0,
            "execution_id": "planning",
            "resume_from_epoch": 0,
            "resume_from_step": 0,
            "early_stop_epoch": 0,
            # Empty outside opted-in confirmation; never a resume checkpoint.
            "selected_training_context": "",
        }
        if checkpoint is not None:
            context["checkpoint"] = checkpoint.expanduser().resolve()
        if extra:
            reserved = {
                "source_root", "config", "output_dir", "source_revision", "checkpoint",
            } & set(extra)
            if reserved:
                raise AdapterError(f"extra command context shadows reserved fields: {sorted(reserved)}")
            context.update(extra)
        return context


def _immutable_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    result: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise AdapterError("configuration keys must be strings")
        if isinstance(item, Mapping):
            result[key] = _immutable_mapping(item)
        elif isinstance(item, list):
            result[key] = tuple(
                _immutable_mapping(element) if isinstance(element, Mapping) else element
                for element in item
            )
        else:
            result[key] = item
    canonical_hash(result)
    return MappingProxyType(result)


def _deep_merge(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in overrides.items():
        if not isinstance(key, str):
            raise AdapterError("configuration keys must be strings")
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


_ABSENT = object()


def _get_config_path(config: Mapping[str, Any], dotted_path: str) -> Any:
    current: Any = config
    for component in dotted_path.split("."):
        if not isinstance(current, Mapping) or component not in current:
            return _ABSENT
        current = current[component]
    return current


def _load_mapping(
    path: Path, *, format_hint: str = "auto", source_bytes: bytes | None = None,
) -> Mapping[str, Any]:
    if source_bytes is None and not path.is_file():
        raise AdapterError(f"structured file does not exist: {path}")
    raw = (path.read_text(encoding="utf-8") if source_bytes is None
           else source_bytes.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n"))
    selected = format_hint
    if selected == "auto":
        selected = "json" if path.suffix.lower() == ".json" else "yaml"
    try:
        if selected == "json":
            value = json.loads(raw, parse_constant=_reject_json_constant, object_pairs_hook=_unique_object)
        elif selected == "yaml":
            class UniqueSafeLoader(yaml.SafeLoader):
                pass

            def construct_mapping(loader, node, deep=False):
                loader.flatten_mapping(node)
                result = {}
                for key_node, value_node in node.value:
                    key = loader.construct_object(key_node, deep=deep)
                    if key in result:
                        raise AdapterError(f"duplicate YAML key: {key!r}")
                    result[key] = loader.construct_object(value_node, deep=deep)
                return result

            UniqueSafeLoader.add_constructor(
                yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping
            )
            value = yaml.load(raw, Loader=UniqueSafeLoader)
        else:
            raise AdapterError(f"unsupported structured format: {selected}")
    except (json.JSONDecodeError, yaml.YAMLError, ValueError, TypeError) as exc:
        raise AdapterError(f"invalid {selected} in {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise AdapterError(f"structured file must contain an object: {path}")
    canonical_hash(value)
    return value


def _reject_json_constant(value: str):
    raise ValueError(f"non-finite JSON number {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _render_token(token: str, context: Mapping[str, Any], path: str) -> str:
    formatter = string.Formatter()
    for _, field_name, format_spec, conversion in formatter.parse(token):
        if field_name is None:
            continue
        if not field_name or not field_name.replace("_", "a").isalnum() or field_name[0].isdigit():
            raise AdapterError(f"{path} contains an unsafe placeholder {field_name!r}")
        if format_spec or conversion:
            raise AdapterError(f"{path} placeholders cannot use conversions or format specs")
        if field_name not in context:
            raise AdapterError(f"{path} references unknown placeholder {field_name!r}")
        value = context[field_name]
        if isinstance(value, bool) or not isinstance(value, (str, int, float, Path)):
            raise AdapterError(f"{path} placeholder {field_name!r} is not scalar")
    try:
        rendered = token.format_map(context)
    except (KeyError, ValueError) as exc:
        raise AdapterError(f"cannot render {path}: {exc}") from exc
    if "\x00" in rendered or "\n" in rendered or "\r" in rendered:
        raise AdapterError(f"{path} rendered unsafe control characters")
    return rendered


def _render_command(
    template: CommandTemplate, context: Mapping[str, Any], intention: str,
) -> CommandInvocation:
    argv = tuple(
        _render_token(token, context, f"{intention}.argv[{index}]")
        for index, token in enumerate(template.argv)
    )
    cwd = _render_token(template.cwd, context, f"{intention}.cwd")
    environment = {
        key: _render_token(value, context, f"{intention}.environment.{key}")
        for key, value in template.environment.items()
    }
    return CommandInvocation(argv=argv, cwd=cwd, environment=environment, intention=intention)


def _confined(path: Path, root: Path, *, must_exist: bool) -> Path:
    try:
        resolved = path.resolve(strict=must_exist)
    except (OSError, RuntimeError) as exc:
        raise AdapterError(f"cannot resolve path {path}: {exc}") from exc
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise AdapterError(f"path escapes declared root: {path}") from exc
    return resolved


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _hash_path(path: Path) -> str:
    if path.is_file():
        return _hash_file(path)
    digest = hashlib.sha256()
    for item in sorted(item for item in path.rglob("*") if item.is_file()):
        resolved = _confined(item, path.resolve(), must_exist=True)
        digest.update(resolved.relative_to(path).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(_hash_file(resolved).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def _flatten_schema(value: Any, prefix: str, result: dict[str, str]) -> None:
    if isinstance(value, Mapping):
        for key in sorted(value):
            path = f"{prefix}.{key}" if prefix else key
            _flatten_schema(value[key], path, result)
    elif isinstance(value, list):
        result[prefix] = "array"
        for item in value[:1]:
            _flatten_schema(item, f"{prefix}[]", result)
    else:
        result[prefix] = "null" if value is None else type(value).__name__


def _inspect_dataclasses(path: Path, raw: bytes, relative: str) -> list[DataclassDescription]:
    try:
        tree = ast.parse(raw.decode("utf-8"), filename=str(path))
    except (UnicodeDecodeError, SyntaxError) as exc:
        raise AdapterError(f"cannot statically inspect Python source {path}: {exc}") from exc
    result: list[DataclassDescription] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or not any(_is_dataclass_decorator(item) for item in node.decorator_list):
            continue
        class_fields: list[DataclassFieldDescription] = []
        for statement in node.body:
            if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
                class_fields.append(DataclassFieldDescription(
                    name=statement.target.id,
                    annotation=ast.unparse(statement.annotation),
                    has_default=statement.value is not None,
                ))
        result.append(DataclassDescription(
            qualified_name=node.name,
            source_path=relative,
            fields=tuple(class_fields),
        ))
    return result


def _is_dataclass_decorator(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "dataclass"
    if isinstance(node, ast.Attribute):
        return node.attr == "dataclass"
    if isinstance(node, ast.Call):
        return _is_dataclass_decorator(node.func)
    return False


def _parse_structured_output(raw: str, format_name: str) -> list[Mapping[str, Any]]:
    if format_name == "json":
        try:
            payload = json.loads(
                raw, parse_constant=_reject_json_constant, object_pairs_hook=_unique_object
            )
        except (json.JSONDecodeError, ValueError) as exc:
            raise AdapterError(f"invalid JSON metric output: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise AdapterError("JSON metric output must be an object")
        return [payload]
    payloads: list[Mapping[str, Any]] = []
    for line_number, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(
                line, parse_constant=_reject_json_constant, object_pairs_hook=_unique_object
            )
        except (json.JSONDecodeError, ValueError) as exc:
            # Trainers often interleave human logs and JSONL records.  Only a
            # syntactically complete object can become metric evidence.
            if line.lstrip().startswith(("{", "[")):
                raise AdapterError(
                    f"invalid structured metric record on line {line_number}: {exc}"
                ) from exc
            continue
        if not isinstance(payload, Mapping):
            raise AdapterError(f"JSONL metric record on line {line_number} is not an object")
        payloads.append(payload)
    if not payloads:
        raise AdapterError("metric output contained no JSON object records")
    return payloads


_MISSING = object()


def _lookup_metric(payload: Mapping[str, Any], path: str, *, missing_ok: bool = False) -> Any:
    if path.startswith("/"):
        components = [part.replace("~1", "/").replace("~0", "~") for part in path[1:].split("/")]
    else:
        components = path.split(".") if path else []
    current: Any = payload
    for component in components:
        if not isinstance(current, Mapping) or component not in current:
            if missing_ok:
                return _MISSING
            raise AdapterError(f"metric path {path!r} is absent")
        current = current[component]
    return current


def _finite_metric(value: Any, *, label: str) -> float:
    """Normalize one trainer-emitted metric while rejecting booleans and NaN."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AdapterError(f"{label} is not numeric")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise AdapterError(f"{label} is non-finite")
    return normalized


def _parse_slice_metrics(
    payload: Mapping[str, Any], path: str | None,
) -> Mapping[str, Mapping[str, float]]:
    """Parse an optional two-level slice-name to metric mapping."""
    if path is None:
        return MappingProxyType({})
    raw_slices = _lookup_metric(payload, path)
    if not isinstance(raw_slices, Mapping):
        raise AdapterError(f"slice metrics path {path!r} is not an object")
    slices: dict[str, Mapping[str, float]] = {}
    for slice_name, raw_metrics in raw_slices.items():
        if not isinstance(slice_name, str) or not slice_name.strip():
            raise AdapterError("slice metric names must be non-empty strings")
        if not isinstance(raw_metrics, Mapping) or not raw_metrics:
            raise AdapterError(f"slice {slice_name!r} metrics must be a non-empty object")
        normalized: dict[str, float] = {}
        for metric_name, value in raw_metrics.items():
            if not isinstance(metric_name, str) or not metric_name.strip():
                raise AdapterError(
                    f"slice {slice_name!r} metric names must be non-empty strings"
                )
            normalized[metric_name] = _finite_metric(
                value, label=f"slice metric {slice_name!r}/{metric_name!r}"
            )
        slices[slice_name] = MappingProxyType(normalized)
    return MappingProxyType(slices)


def _parse_learning_curve(
    payload: Mapping[str, Any],
    *,
    curve_path: str | None,
    step_path: str,
    metric_paths: Mapping[str, str],
    wall_time_path: str | None,
) -> tuple[LearningCurvePoint, ...]:
    """Parse curve records in emitted order; schema validation rejects reordering."""
    if curve_path is None:
        return ()
    raw_points = _lookup_metric(payload, curve_path)
    if not isinstance(raw_points, list):
        raise AdapterError(f"learning curve path {curve_path!r} is not an array")
    points: list[LearningCurvePoint] = []
    for index, raw_point in enumerate(raw_points):
        if not isinstance(raw_point, Mapping):
            raise AdapterError(f"learning curve record {index} is not an object")
        step = _lookup_metric(raw_point, step_path)
        if isinstance(step, bool) or not isinstance(step, int):
            raise AdapterError(f"learning curve record {index} step is not an integer")
        metrics = {
            name: _finite_metric(
                _lookup_metric(raw_point, path),
                label=f"learning curve record {index} metric {name!r}",
            )
            for name, path in metric_paths.items()
        }
        wall_time = 0.0
        if wall_time_path is not None:
            wall_time = _finite_metric(
                _lookup_metric(raw_point, wall_time_path),
                label=f"learning curve record {index} wall time",
            )
        try:
            points.append(
                LearningCurvePoint(
                    step=step,
                    metrics=metrics,
                    wall_time_seconds=wall_time,
                )
            )
        except SchemaValidationError as exc:
            raise AdapterError(f"invalid learning curve record {index}: {exc}") from exc
    return tuple(points)


def _config_pattern_matches(pattern: str, dotted_path: str) -> bool:
    """Return whether an adapter binding authoritatively covers a path.

    A fully consumed literal or ``*`` pattern covers descendants, so a binding
    for ``optimizer`` (or ``optimizer.*``) protects nested optimizer fields.
    A shorter requested path never matches only a more-specific binding: a
    mutation replacing ``optimizer`` cannot be authenticated solely by a
    declaration for ``optimizer.learning_rate``.
    """
    pattern_parts = pattern.split(".")
    path_parts = dotted_path.split(".")
    for index, component in enumerate(pattern_parts):
        if component == "**":
            return True
        if index >= len(path_parts):
            return False
        if component not in ("*", path_parts[index]):
            return False
    return True


__all__ = [
    "AdapterError", "BatchSourceNotApplicable", "CheckpointArtifact", "CheckpointCompatibility",
    "CommandTrainerAdapter", "DataclassDescription", "DataclassFieldDescription",
    "DatasetInputArtifact",
    "SourceFileDescription", "TrainerAdapter", "TrainerInspection",
    "validate_base_configuration_identity",
    "validate_problem_adapter_contract",
]
