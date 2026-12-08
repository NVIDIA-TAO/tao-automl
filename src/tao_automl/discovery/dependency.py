# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Authenticated, isolated dependency environments for Discovery recipes.

Dependency integration is an operator trust boundary.  An LLM may describe a
dependency intent, but only a configured resolver may materialize it.  The
resolver must emit the typed manifest in this module.  We then independently
hash the complete environment, bind every resolved artifact to the immutable
recipe and intent, and issue a receipt.  Every later command authenticates the
manifest, receipt, and environment tree before it is launched.

The manifest deliberately contains no installer command.  Resolution and
installation happen in the trusted resolver; runtime receives only a
shell-free launcher and an explicit environment map.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from enum import Enum
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from tao_automl.discovery.schema import (
    DependencyAction,
    DependencyChange,
    ExperimentPlan,
    RecipeBundle,
    SchemaValidationError,
    StrictSchema,
    canonical_hash,
)
from tao_automl.discovery.secure_io import atomic_write_text


RESOLVED_ENVIRONMENT_FILENAME = "resolved_environment.json"
RESOLUTION_RECEIPT_FILENAME = "resolved_environment.receipt.json"
RESOLVED_ENVIRONMENT_DIRECTORY = "environment"
_MAX_MANIFEST_BYTES = 4 * 1024 * 1024
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_IMMUTABLE_REVISION_RE = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
_EXACT_VERSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+!-]{0,127}")
_ENVIRONMENT_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SHELL_NAMES = frozenset({
    "sh", "bash", "dash", "zsh", "fish", "ksh", "mksh", "csh", "tcsh",
    "cmd", "cmd.exe", "powershell", "powershell.exe", "pwsh", "pwsh.exe",
})
_PACKAGE_DISCOVERY_ENVIRONMENT = frozenset({
    "CONDA_DEFAULT_ENV", "CONDA_PREFIX", "PIP_CONFIG_FILE", "PIP_INDEX_URL",
    "PIP_EXTRA_INDEX_URL", "PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV",
})
_PATH_ENVIRONMENT = frozenset({
    "PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "PYTHONHOME",
})
_SECRET_NAME_RE = re.compile(
    r"(?i)(?:^|_)(?:api_?key|access_?token|auth_?token|client_?secret|password|private_?key)(?:$|_)"
)
_SECRET_VALUE_PATTERNS = (
    re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(
        rb"(?i)\b(?:api[_-]?key|access[_-]?token|client[_-]?secret|password)"
        rb"\s*[:=]\s*['\"]?[A-Za-z0-9+/_.=-]{12,}"
    ),
    re.compile(rb"\bgh[opusr]_[A-Za-z0-9]{20,}\b"),
    re.compile(rb"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(rb"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{16,}"),
    re.compile(rb"(?i)https?://[^/@:\s]+:[^/@\s]+@"),
)


class DependencyResolutionError(RuntimeError):
    """A resolved dependency environment is absent, unsafe, or changed."""


class ArtifactKind(str, Enum):
    """Filesystem object kind authenticated in a dependency environment."""

    FILE = "file"
    TREE = "tree"


class LauncherMode(str, Enum):
    """How an authenticated launcher is combined with a trainer argv."""

    PREFIX = "prefix"
    REPLACE = "replace"
    DIRECT = "direct"


class RuntimeIsolation(str, Enum):
    """Import-isolation guarantee made by the trusted launcher."""

    PYTHON_NO_SITE = "python_no_site"
    SELF_CONTAINED = "self_contained"


def _require_digest(value: str, path: str) -> None:
    if not isinstance(value, str) or _DIGEST_RE.fullmatch(value) is None:
        raise SchemaValidationError(f"{path}: must be a lowercase SHA-256 digest")


def _require_relative_path(value: str, path: str) -> None:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise SchemaValidationError(f"{path}: must be a normalized relative path")
    parsed = PurePosixPath(value)
    if parsed.is_absolute() or any(part in {"", ".", ".."} for part in parsed.parts):
        raise SchemaValidationError(f"{path}: must be a normalized relative path")


def _hash_payload(value: Any, *, omitted: frozenset[str] = frozenset()) -> str:
    return canonical_hash({
        field.name: getattr(value, field.name)
        for field in fields(value)
        if field.name not in omitted
    })


@dataclass(frozen=True, slots=True)
class ResolvedArtifact(StrictSchema):
    """One immutable file or subtree supplied by a resolved dependency."""

    relative_path: str
    kind: ArtifactKind
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        """Validate an artifact's normalized path and content identity."""
        _require_relative_path(self.relative_path, "resolved_artifact.relative_path")
        if not isinstance(self.kind, ArtifactKind):
            raise SchemaValidationError("resolved_artifact.kind: invalid artifact kind")
        _require_digest(self.sha256, "resolved_artifact.sha256")
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            raise SchemaValidationError("resolved_artifact.size_bytes: must be an integer")
        if self.size_bytes < 0:
            raise SchemaValidationError("resolved_artifact.size_bytes: must be non-negative")


@dataclass(frozen=True, slots=True)
class ResolvedDependency(StrictSchema):
    """Exact resolution of one immutable :class:`DependencyChange` intent."""

    name: str
    action: DependencyAction
    requested_version_constraint: str | None
    requested_source_location: str | None
    requested_revision: str | None
    requested_license: str | None
    resolved_version: str | None
    resolved_source_location: str | None
    resolved_revision: str | None
    resolved_license: str | None
    artifacts: tuple[ResolvedArtifact, ...]
    removed: bool = False

    def __post_init__(self) -> None:
        """Validate one exact dependency resolution and its artifact set."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise SchemaValidationError("resolved_dependency.name: must not be empty")
        if not isinstance(self.action, DependencyAction):
            raise SchemaValidationError("resolved_dependency.action: invalid dependency action")
        paths = [artifact.relative_path for artifact in self.artifacts]
        if len(paths) != len(set(paths)):
            raise SchemaValidationError(
                "resolved_dependency.artifacts: artifact paths must be unique"
            )


@dataclass(frozen=True, slots=True)
class EnvironmentLauncher(StrictSchema):
    """Content-addressed, shell-free launcher inside the environment root."""

    executable: str
    executable_sha256: str
    mode: LauncherMode
    runtime_isolation: RuntimeIsolation
    arguments: tuple[str, ...] = ()
    accepted_argv0: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate the content-addressed shell-free launcher contract."""
        _require_relative_path(self.executable, "environment_launcher.executable")
        _require_digest(self.executable_sha256, "environment_launcher.executable_sha256")
        if not isinstance(self.mode, LauncherMode):
            raise SchemaValidationError("environment_launcher.mode: invalid launcher mode")
        if not isinstance(self.runtime_isolation, RuntimeIsolation):
            raise SchemaValidationError(
                "environment_launcher.runtime_isolation: invalid isolation kind"
            )
        for field_name, values in (
            ("arguments", self.arguments), ("accepted_argv0", self.accepted_argv0),
        ):
            if any(
                not isinstance(item, str) or not item or "\x00" in item or "\n" in item
                for item in values
            ):
                raise SchemaValidationError(
                    f"environment_launcher.{field_name}: values must be non-empty single-line strings"
                )
        if self.mode == LauncherMode.REPLACE and not self.accepted_argv0:
            raise SchemaValidationError(
                "environment_launcher.accepted_argv0: replace mode requires an allowlist"
            )
        if self.mode != LauncherMode.REPLACE and self.accepted_argv0:
            raise SchemaValidationError(
                "environment_launcher.accepted_argv0: only replace mode accepts an argv0 allowlist"
            )
        if self.runtime_isolation == RuntimeIsolation.PYTHON_NO_SITE and "-S" not in self.arguments:
            raise SchemaValidationError(
                "environment_launcher.arguments: python_no_site launchers must pass -S"
            )
        if self.runtime_isolation == RuntimeIsolation.PYTHON_NO_SITE:
            unsafe = sorted(set(self.arguments) - {"-S", "-s", "-B", "-u"})
            if unsafe:
                raise SchemaValidationError(
                    "environment_launcher.arguments: python_no_site launcher contains "
                    f"an execution-changing flag: {unsafe}"
                )
            invalid_argv0 = [
                item for item in self.accepted_argv0
                if re.fullmatch(r"python(?:3(?:\.\d+)?)?", item) is None
            ]
            if invalid_argv0:
                raise SchemaValidationError(
                    "environment_launcher.accepted_argv0: python_no_site may replace "
                    f"only Python executable names: {invalid_argv0}"
                )


@dataclass(frozen=True, slots=True)
class ResolvedEnvironmentManifest(StrictSchema):
    """Typed resolver output authenticated before every recipe command."""

    format_version: int
    recipe_id: str
    recipe_content_hash: str
    dependency_intent_hash: str
    dependencies: tuple[ResolvedDependency, ...]
    environment_root: str
    environment_tree_hash: str
    launcher: EnvironmentLauncher
    environment: Mapping[str, str]
    environment_allowlist: tuple[str, ...]
    network_allowed: bool = False
    content_hash: str = ""

    def __post_init__(self) -> None:
        """Validate and content-address the complete environment manifest."""
        if self.format_version != 1:
            raise SchemaValidationError("resolved_environment.format_version: expected 1")
        if not isinstance(self.recipe_id, str) or not self.recipe_id:
            raise SchemaValidationError("resolved_environment.recipe_id: must not be empty")
        for name in (
            "recipe_content_hash", "dependency_intent_hash", "environment_tree_hash",
        ):
            _require_digest(getattr(self, name), f"resolved_environment.{name}")
        root = Path(self.environment_root)
        if not root.is_absolute() or "\x00" in self.environment_root:
            raise SchemaValidationError(
                "resolved_environment.environment_root: must be an absolute path"
            )
        names = [dependency.name.casefold() for dependency in self.dependencies]
        if len(names) != len(set(names)):
            raise SchemaValidationError(
                "resolved_environment.dependencies: dependency names must be unique"
            )
        environment = dict(self.environment)
        for name, value in environment.items():
            if _ENVIRONMENT_NAME_RE.fullmatch(name) is None:
                raise SchemaValidationError(
                    f"resolved_environment.environment.{name}: invalid variable name"
                )
            if not isinstance(value, str) or "\x00" in value or "\n" in value:
                raise SchemaValidationError(
                    f"resolved_environment.environment.{name}: invalid variable value"
                )
        expected_allowlist = tuple(sorted(environment))
        if self.environment_allowlist != expected_allowlist:
            raise SchemaValidationError(
                "resolved_environment.environment_allowlist: must exactly list the declared environment"
            )
        if self.network_allowed is not False:
            raise SchemaValidationError(
                "resolved_environment.network_allowed: recipe runtime network must be disabled"
            )
        object.__setattr__(self, "environment", MappingProxyType(environment))
        actual = _hash_payload(self, omitted=frozenset({"content_hash"}))
        if self.content_hash and self.content_hash != actual:
            raise SchemaValidationError(
                "resolved_environment.content_hash: does not match manifest content"
            )
        object.__setattr__(self, "content_hash", actual)


@dataclass(frozen=True, slots=True)
class DependencyResolutionReceipt(StrictSchema):
    """Controller-issued authentication receipt for a resolver manifest."""

    format_version: int
    recipe_id: str
    recipe_content_hash: str
    dependency_intent_hash: str
    manifest_file_sha256: str
    resolved_environment_identity: str
    verified_environment_tree_hash: str
    gate_input_hash: str
    content_hash: str = ""

    def __post_init__(self) -> None:
        """Validate and content-address a controller-issued receipt."""
        if self.format_version != 1:
            raise SchemaValidationError("dependency_receipt.format_version: expected 1")
        for name in (
            "recipe_content_hash", "dependency_intent_hash", "manifest_file_sha256",
            "resolved_environment_identity", "verified_environment_tree_hash",
            "gate_input_hash",
        ):
            _require_digest(getattr(self, name), f"dependency_receipt.{name}")
        actual = _hash_payload(self, omitted=frozenset({"content_hash"}))
        if self.content_hash and self.content_hash != actual:
            raise SchemaValidationError(
                "dependency_receipt.content_hash: does not match receipt content"
            )
        object.__setattr__(self, "content_hash", actual)


@dataclass(frozen=True, slots=True)
class EnvironmentTree:
    """Content identity and inventory of a resolved environment directory."""

    entries: tuple[Mapping[str, Any], ...]
    sha256: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class AuthenticatedDependencyEnvironment:
    """A manifest and receipt revalidated against the current filesystem."""

    manifest: ResolvedEnvironmentManifest
    receipt: DependencyResolutionReceipt
    manifest_path: Path
    receipt_path: Path
    environment_root: Path

    @property
    def execution_identity(self) -> str:
        """Return the identity authenticated before each trainer launch."""
        return canonical_hash({
            "manifest_identity": self.manifest.content_hash,
            "receipt_identity": self.receipt.content_hash,
            "environment_tree_hash": self.manifest.environment_tree_hash,
            "launcher_sha256": self.manifest.launcher.executable_sha256,
        })


@dataclass(frozen=True, slots=True)
class DependencyRuntimeCommand:
    """Shell-free command and environment prepared from an authenticated tree."""

    argv: tuple[str, ...]
    environment: Mapping[str, str]
    resolution_identity: str


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return digest.hexdigest(), size


def inspect_environment_tree(root: str | Path) -> EnvironmentTree:
    """Hash a complete dependency tree, rejecting links and special files."""
    lexical = Path(root).expanduser().absolute()
    if lexical.is_symlink() or not lexical.is_dir():
        raise DependencyResolutionError(
            f"dependency environment root is absent or a symlink: {lexical}"
        )
    entries: list[Mapping[str, Any]] = []
    total_size = 0
    for directory, directory_names, file_names in os.walk(lexical, topdown=True, followlinks=False):
        current = Path(directory)
        directory_names.sort()
        file_names.sort()
        for name in directory_names:
            path = current / name
            relative = path.relative_to(lexical).as_posix()
            if path.is_symlink():
                raise DependencyResolutionError(
                    f"dependency environment contains a symlink: {relative}"
                )
            mode = path.stat().st_mode
            if not stat.S_ISDIR(mode):
                raise DependencyResolutionError(
                    f"dependency environment contains a non-directory entry: {relative}"
                )
            entries.append({"kind": "directory", "relative_path": relative})
        for name in file_names:
            path = current / name
            relative = path.relative_to(lexical).as_posix()
            if path.is_symlink():
                raise DependencyResolutionError(
                    f"dependency environment contains a symlink: {relative}"
                )
            mode = path.stat().st_mode
            if not stat.S_ISREG(mode):
                raise DependencyResolutionError(
                    f"dependency environment contains a special file: {relative}"
                )
            digest, size = _sha256_file(path)
            total_size += size
            entries.append({
                "kind": "file",
                "relative_path": relative,
                "sha256": digest,
                "size_bytes": size,
                "executable": bool(mode & stat.S_IXUSR),
            })
    entries.sort(key=lambda item: (str(item["relative_path"]), str(item["kind"])))
    frozen_entries = tuple(MappingProxyType(dict(item)) for item in entries)
    return EnvironmentTree(
        entries=frozen_entries,
        sha256=canonical_hash(entries),
        size_bytes=total_size,
    )


def _immutable_recipe_root(bundle: RecipeBundle) -> Path:
    """Derive sidecar ownership from source identity, never mutable run output."""
    source = Path(bundle.isolated_source_path).expanduser().absolute()
    if source.is_symlink() or source.name != "source" or not source.is_dir():
        raise DependencyResolutionError(
            "recipe source is not a compiler-owned source directory"
        )
    root = source.parent
    if root.is_symlink():
        raise DependencyResolutionError("immutable recipe root cannot be a symlink")
    return root


def resolved_environment_paths(bundle: RecipeBundle) -> tuple[Path, Path, Path]:
    """Return the environment, manifest, and receipt paths owned by a recipe."""
    output = _immutable_recipe_root(bundle) / "outputs"
    resolution_root = output / "feasibility" / "dependency-check"
    return (
        resolution_root / RESOLVED_ENVIRONMENT_DIRECTORY,
        resolution_root / RESOLVED_ENVIRONMENT_FILENAME,
        resolution_root / RESOLUTION_RECEIPT_FILENAME,
    )


def _read_json(path: Path, *, description: str) -> tuple[Mapping[str, Any], str]:
    if path.is_symlink() or not path.is_file():
        raise DependencyResolutionError(f"{description} is absent or a symlink: {path}")
    raw = path.read_bytes()
    if len(raw) > _MAX_MANIFEST_BYTES:
        raise DependencyResolutionError(f"{description} exceeds {_MAX_MANIFEST_BYTES} bytes")
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DependencyResolutionError(f"{description} is not valid JSON: {exc}") from exc
    if not isinstance(value, Mapping):
        raise DependencyResolutionError(f"{description} must contain a JSON object")
    return value, hashlib.sha256(raw).hexdigest()


def _safe_environment_path(root: Path, relative: str, *, description: str) -> Path:
    _require_relative_path(relative, description)
    candidate = root.joinpath(*PurePosixPath(relative).parts)
    if candidate.is_symlink():
        raise DependencyResolutionError(f"{description} is a symlink: {relative}")
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(root.resolve(strict=True))
    except (OSError, ValueError, RuntimeError) as exc:
        raise DependencyResolutionError(
            f"{description} escapes or is absent from the dependency environment: {relative}"
        ) from exc
    return candidate


def _validate_exact_pin(intent: DependencyChange, resolved: ResolvedDependency) -> None:
    expected = {
        "name": intent.name,
        "action": intent.action,
        "requested_version_constraint": intent.version_constraint,
        "requested_source_location": intent.source_location,
        "requested_revision": intent.revision,
        "requested_license": intent.license,
    }
    observed = {name: getattr(resolved, name) for name in expected}
    if observed != expected:
        raise DependencyResolutionError(
            f"resolved dependency {intent.name!r} does not match its immutable intent"
        )
    if intent.action == DependencyAction.REMOVE:
        if not resolved.removed or resolved.artifacts:
            raise DependencyResolutionError(
                f"removed dependency {intent.name!r} must attest absence and no artifacts"
            )
        if any((resolved.resolved_version, resolved.resolved_revision)):
            raise DependencyResolutionError(
                f"removed dependency {intent.name!r} cannot retain a version or revision"
            )
        return
    if resolved.removed:
        raise DependencyResolutionError(
            f"added/updated dependency {intent.name!r} cannot be marked removed"
        )
    if not resolved.artifacts:
        raise DependencyResolutionError(
            f"resolved dependency {intent.name!r} has no content-addressed artifact"
        )
    if not resolved.resolved_license or resolved.resolved_license != intent.license:
        raise DependencyResolutionError(
            f"resolved dependency {intent.name!r} changed or omitted its reviewed license"
        )
    if intent.version_constraint:
        requested = intent.version_constraint
        if not requested.startswith("==") or _EXACT_VERSION_RE.fullmatch(requested[2:]) is None:
            raise DependencyResolutionError(
                f"dependency {intent.name!r} version intent is not an exact == pin"
            )
        if resolved.resolved_version != requested[2:]:
            raise DependencyResolutionError(
                f"dependency {intent.name!r} resolved to a different version"
            )
    elif resolved.resolved_version is not None and _EXACT_VERSION_RE.fullmatch(
        resolved.resolved_version
    ) is None:
        raise DependencyResolutionError(
            f"dependency {intent.name!r} has a non-exact resolved version"
        )
    if intent.revision:
        if _IMMUTABLE_REVISION_RE.fullmatch(intent.revision) is None:
            raise DependencyResolutionError(
                f"dependency {intent.name!r} revision is not a full immutable digest"
            )
        if resolved.resolved_revision != intent.revision:
            raise DependencyResolutionError(
                f"dependency {intent.name!r} resolved to a different revision"
            )
    elif resolved.resolved_revision is not None and _IMMUTABLE_REVISION_RE.fullmatch(
        resolved.resolved_revision
    ) is None:
        raise DependencyResolutionError(
            f"dependency {intent.name!r} has a non-immutable resolved revision"
        )
    if intent.source_location and resolved.resolved_source_location != intent.source_location:
        raise DependencyResolutionError(
            f"dependency {intent.name!r} resolved from an unreviewed source"
        )
    if resolved.resolved_source_location and (
        not resolved.resolved_revision
        or _IMMUTABLE_REVISION_RE.fullmatch(resolved.resolved_revision) is None
    ):
        raise DependencyResolutionError(
            f"dependency {intent.name!r} source has no immutable resolved revision"
        )


def _artifact_identity(root: Path, artifact: ResolvedArtifact) -> tuple[str, int, set[str]]:
    path = _safe_environment_path(
        root, artifact.relative_path, description="resolved artifact path"
    )
    covered: set[str] = set()
    if artifact.kind == ArtifactKind.FILE:
        if not path.is_file():
            raise DependencyResolutionError(
                f"resolved artifact is not a file: {artifact.relative_path}"
            )
        digest, size = _sha256_file(path)
        covered.add(artifact.relative_path)
    else:
        if not path.is_dir():
            raise DependencyResolutionError(
                f"resolved artifact is not a tree: {artifact.relative_path}"
            )
        tree = inspect_environment_tree(path)
        digest, size = tree.sha256, tree.size_bytes
        prefix = artifact.relative_path.rstrip("/") + "/"
        covered.update(
            prefix + str(entry["relative_path"])
            for entry in tree.entries
            if entry["kind"] == "file"
        )
        if not covered:
            raise DependencyResolutionError(
                f"resolved tree artifact is empty: {artifact.relative_path}"
            )
    if digest != artifact.sha256 or size != artifact.size_bytes:
        raise DependencyResolutionError(
            f"resolved artifact identity changed: {artifact.relative_path}"
        )
    return digest, size, covered


def _contains_secret(value: bytes) -> bool:
    return any(pattern.search(value) for pattern in _SECRET_VALUE_PATTERNS)


def _validate_environment_values(manifest: ResolvedEnvironmentManifest, root: Path) -> None:
    for name, value in manifest.environment.items():
        if _SECRET_NAME_RE.search(name) or _contains_secret(value.encode("utf-8")):
            raise DependencyResolutionError(
                f"resolved environment contains secret-like variable {name!r}"
            )
        if name not in _PATH_ENVIRONMENT:
            continue
        for component in value.split(os.pathsep):
            if not component:
                raise DependencyResolutionError(
                    f"resolved environment path variable {name!r} contains an empty entry"
                )
            path = Path(component)
            try:
                path.resolve(strict=True).relative_to(root.resolve(strict=True))
            except (OSError, ValueError, RuntimeError) as exc:
                raise DependencyResolutionError(
                    f"resolved environment path variable {name!r} escapes the isolated environment"
                ) from exc
    if manifest.launcher.runtime_isolation == RuntimeIsolation.PYTHON_NO_SITE:
        required = {
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        for name, value in required.items():
            if manifest.environment.get(name) != value:
                raise DependencyResolutionError(
                    f"python_no_site environment must set {name}={value}"
                )


def _validate_no_secrets(root: Path, tree: EnvironmentTree) -> None:
    for entry in tree.entries:
        if entry["kind"] != "file" or int(entry["size_bytes"]) > 2 * 1024 * 1024:
            continue
        path = root / str(entry["relative_path"])
        if _contains_secret(path.read_bytes()):
            raise DependencyResolutionError(
                f"dependency environment contains secret-like material: {entry['relative_path']}"
            )


def _expected_receipt(
    bundle: RecipeBundle,
    manifest: ResolvedEnvironmentManifest,
    manifest_file_sha256: str,
) -> DependencyResolutionReceipt:
    gate_input_hash = canonical_hash({
        "recipe_id": bundle.recipe_id,
        "recipe_content_hash": bundle.content_hash,
        "dependency_intent_hash": bundle.dependency_identity,
    })
    return DependencyResolutionReceipt(
        format_version=1,
        recipe_id=bundle.recipe_id,
        recipe_content_hash=bundle.content_hash,
        dependency_intent_hash=bundle.dependency_identity,
        manifest_file_sha256=manifest_file_sha256,
        resolved_environment_identity=manifest.content_hash,
        verified_environment_tree_hash=manifest.environment_tree_hash,
        gate_input_hash=gate_input_hash,
    )


def _validate_manifest(
    bundle: RecipeBundle,
    plan: ExperimentPlan,
    *,
    require_receipt: bool,
) -> AuthenticatedDependencyEnvironment:
    environment_root, manifest_path, receipt_path = resolved_environment_paths(bundle)
    recipe_root = _immutable_recipe_root(bundle)
    persisted_bundle_path = recipe_root / "recipe_bundle.json"
    try:
        persisted_raw, _ = _read_json(
            persisted_bundle_path, description="persisted recipe bundle"
        )
        persisted_bundle = RecipeBundle.from_dict(persisted_raw)
    except (SchemaValidationError, TypeError, ValueError) as exc:
        raise DependencyResolutionError(f"persisted recipe bundle is invalid: {exc}") from exc
    expected_output = recipe_root / "outputs"
    if Path(persisted_bundle.output_root).expanduser().absolute() != expected_output:
        raise DependencyResolutionError(
            "persisted recipe output is not rooted in its immutable recipe directory"
        )
    persisted_view = persisted_bundle.to_dict()
    runtime_view = bundle.to_dict()
    # Existing AutoML creates a per-engine execution view by changing only the
    # writable output root, which necessarily changes RecipeBundle.content_hash.
    # Dependency authority remains bound to the compiler-persisted recipe.
    for field_name in ("output_root", "content_hash"):
        persisted_view.pop(field_name, None)
        runtime_view.pop(field_name, None)
    if persisted_view != runtime_view:
        raise DependencyResolutionError(
            "persisted recipe bundle differs from the runtime recipe identity"
        )
    try:
        manifest_raw, manifest_file_sha256 = _read_json(
            manifest_path, description="resolved dependency environment manifest"
        )
        manifest = ResolvedEnvironmentManifest.from_dict(manifest_raw)
    except (SchemaValidationError, TypeError, ValueError) as exc:
        raise DependencyResolutionError(
            f"resolved dependency environment manifest is invalid: {exc}"
        ) from exc
    expected_intent = canonical_hash(plan.dependency_changes)
    if expected_intent != persisted_bundle.dependency_identity:
        raise DependencyResolutionError(
            "bundle dependency identity does not match its persisted experiment plan"
        )
    if (
        manifest.recipe_id != persisted_bundle.recipe_id
        or manifest.recipe_content_hash != persisted_bundle.content_hash
        or manifest.dependency_intent_hash != expected_intent
    ):
        raise DependencyResolutionError(
            "resolved dependency environment is bound to a different recipe or intent"
        )
    expected_root = environment_root.absolute()
    if Path(manifest.environment_root).absolute() != expected_root:
        raise DependencyResolutionError(
            "resolved dependency environment root is not the compiler-owned location"
        )
    for path in (manifest_path.parent, expected_root):
        current = path
        while current != recipe_root:
            if current.is_symlink():
                raise DependencyResolutionError(
                    f"dependency resolution path contains a symlink: {current}"
                )
            if recipe_root not in current.parents:
                raise DependencyResolutionError(
                    f"dependency resolution path escapes its recipe root: {current}"
                )
            current = current.parent
    tree = inspect_environment_tree(expected_root)
    if tree.sha256 != manifest.environment_tree_hash:
        raise DependencyResolutionError("resolved dependency environment tree changed")
    _validate_environment_values(manifest, expected_root)
    if _contains_secret(json.dumps(
        manifest.to_dict(), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")):
        raise DependencyResolutionError(
            "resolved dependency manifest contains secret-like material"
        )
    _validate_no_secrets(expected_root, tree)

    intents = {item.name.casefold(): item for item in plan.dependency_changes}
    resolved = {item.name.casefold(): item for item in manifest.dependencies}
    if set(intents) != set(resolved):
        raise DependencyResolutionError(
            "resolved dependency names do not exactly match the immutable intent"
        )
    covered_files: set[str] = set()
    artifact_paths: set[str] = set()
    for name in sorted(intents):
        item = resolved[name]
        _validate_exact_pin(intents[name], item)
        for artifact in item.artifacts:
            path = PurePosixPath(artifact.relative_path)
            if any(
                path == PurePosixPath(other)
                or path in PurePosixPath(other).parents
                or PurePosixPath(other) in path.parents
                for other in artifact_paths
            ):
                raise DependencyResolutionError(
                    "artifact paths overlap across dependency identities: "
                    f"{artifact.relative_path}"
                )
            artifact_paths.add(artifact.relative_path)
            _, _, covered = _artifact_identity(expected_root, artifact)
            covered_files.update(covered)

    launcher_path = _safe_environment_path(
        expected_root,
        manifest.launcher.executable,
        description="resolved environment launcher",
    )
    if not launcher_path.is_file() or not os.access(launcher_path, os.X_OK):
        raise DependencyResolutionError("resolved environment launcher is not executable")
    if launcher_path.name.casefold() in _SHELL_NAMES:
        raise DependencyResolutionError("resolved environment launcher cannot be a shell")
    launcher_hash, _ = _sha256_file(launcher_path)
    if launcher_hash != manifest.launcher.executable_sha256:
        raise DependencyResolutionError("resolved environment launcher identity changed")
    environment_files = {
        str(entry["relative_path"])
        for entry in tree.entries
        if entry["kind"] == "file"
    }
    uncovered = environment_files - covered_files - {manifest.launcher.executable}
    if uncovered:
        raise DependencyResolutionError(
            "dependency environment contains files not owned by an artifact or launcher: "
            f"{sorted(uncovered)[:20]}"
        )

    expected_receipt = _expected_receipt(
        persisted_bundle, manifest, manifest_file_sha256
    )
    receipt = expected_receipt
    if require_receipt:
        try:
            receipt_raw, _ = _read_json(
                receipt_path, description="dependency resolution receipt"
            )
            receipt = DependencyResolutionReceipt.from_dict(receipt_raw)
        except (SchemaValidationError, TypeError, ValueError) as exc:
            raise DependencyResolutionError(
                f"dependency resolution receipt is invalid: {exc}"
            ) from exc
        if receipt.to_dict() != expected_receipt.to_dict():
            raise DependencyResolutionError(
                "dependency resolution receipt does not authenticate the current manifest"
            )
    return AuthenticatedDependencyEnvironment(
        manifest=manifest,
        receipt=receipt,
        manifest_path=manifest_path,
        receipt_path=receipt_path,
        environment_root=expected_root,
    )


def validate_and_issue_resolution_receipt(
    bundle: RecipeBundle,
    plan: ExperimentPlan,
) -> AuthenticatedDependencyEnvironment:
    """Validate trusted resolver output and atomically issue an immutable receipt."""
    if not plan.dependency_changes:
        raise DependencyResolutionError(
            "a dependency resolution receipt is not applicable to an unchanged environment"
        )
    authenticated = _validate_manifest(bundle, plan, require_receipt=False)
    path = authenticated.receipt_path
    payload = authenticated.receipt.to_dict()
    if path.exists() or path.is_symlink():
        existing, _ = _read_json(path, description="dependency resolution receipt")
        if existing != payload:
            raise DependencyResolutionError(
                "an existing dependency resolution receipt has different content"
            )
    else:
        try:
            atomic_write_text(
                path,
                json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
                + "\n",
                mode=stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH,
            )
        except OSError as exc:
            raise DependencyResolutionError(
                "dependency resolution receipt could not be published safely"
            ) from exc
    return _validate_manifest(bundle, plan, require_receipt=True)


def _load_persisted_plan(bundle: RecipeBundle) -> ExperimentPlan:
    recipe_root = _immutable_recipe_root(bundle)
    plan_path = recipe_root / "experiment_plan.json"
    try:
        raw, _ = _read_json(plan_path, description="persisted experiment plan")
        plan = ExperimentPlan.from_dict(raw)
    except (SchemaValidationError, TypeError, ValueError) as exc:
        raise DependencyResolutionError(f"persisted experiment plan is invalid: {exc}") from exc
    expected_recipe_id = f"recipe-{canonical_hash(plan)[:20]}"
    if expected_recipe_id != bundle.recipe_id:
        raise DependencyResolutionError(
            "persisted experiment plan hash does not identify the current recipe"
        )
    manifest_path = recipe_root / "compilation_manifest.json"
    manifest_raw, _ = _read_json(
        manifest_path, description="persisted compilation manifest"
    )
    if (
        manifest_raw.get("recipe_id") != bundle.recipe_id
        or manifest_raw.get("plan_hash") != canonical_hash(plan)
    ):
        raise DependencyResolutionError(
            "persisted compilation manifest does not authenticate the experiment plan"
        )
    return plan


def authenticate_dependency_environment(
    bundle: RecipeBundle,
    plan: ExperimentPlan | None = None,
) -> AuthenticatedDependencyEnvironment | None:
    """Revalidate a recipe environment before launch or cached-result resume."""
    empty_identity = canonical_hash(())
    if plan is None and bundle.dependency_identity == empty_identity:
        # Baseline/config-only bundles preserve the pre-Discovery execution
        # contract and need not have dependency sidecars or even a persisted
        # ExperimentPlan (the synthetic baseline bundle intentionally does not).
        return None
    selected_plan = plan or _load_persisted_plan(bundle)
    if not selected_plan.dependency_changes:
        if bundle.dependency_identity != empty_identity:
            raise DependencyResolutionError(
                "dependency-free recipe carries a non-empty dependency identity"
            )
        return None
    return _validate_manifest(bundle, selected_plan, require_receipt=True)


def prepare_dependency_runtime_command(
    authenticated: AuthenticatedDependencyEnvironment,
    argv: Sequence[str],
    *,
    declared_environment: Mapping[str, str] | None = None,
    inherited_environment: Mapping[str, str] | None = None,
) -> DependencyRuntimeCommand:
    """Apply an authenticated launcher without inheriting package-discovery state."""
    original = tuple(str(item) for item in argv)
    if not original or any(not item or "\x00" in item or "\n" in item for item in original):
        raise DependencyResolutionError("trainer command argv is empty or malformed")
    manifest = authenticated.manifest
    launcher = authenticated.environment_root / manifest.launcher.executable
    prefix = (str(launcher), *manifest.launcher.arguments)
    mode = manifest.launcher.mode
    if mode == LauncherMode.PREFIX:
        resolved_argv = (*prefix, *original)
    elif mode == LauncherMode.REPLACE:
        candidate = original[0].replace("\\", "/").rsplit("/", 1)[-1]
        accepted = set(manifest.launcher.accepted_argv0)
        if original[0] not in accepted and candidate not in accepted:
            raise DependencyResolutionError(
                f"trainer executable {original[0]!r} is not accepted by the resolved launcher"
            )
        resolved_argv = (*prefix, *original[1:])
    else:
        try:
            direct = Path(original[0]).expanduser().resolve(strict=True)
        except OSError as exc:
            raise DependencyResolutionError("direct trainer executable is unavailable") from exc
        if direct != launcher.resolve(strict=True):
            raise DependencyResolutionError(
                "direct trainer command does not use the authenticated environment launcher"
            )
        resolved_argv = original

    environment = {str(key): str(value) for key, value in (inherited_environment or {}).items()}
    for name in (*_PACKAGE_DISCOVERY_ENVIRONMENT, "PATH"):
        environment.pop(name, None)
    for key, value in (declared_environment or {}).items():
        name = str(key)
        if name in _PACKAGE_DISCOVERY_ENVIRONMENT or name == "PATH":
            continue
        environment[name] = str(value)
    environment.update(dict(manifest.environment))
    return DependencyRuntimeCommand(
        argv=tuple(resolved_argv),
        environment=MappingProxyType(environment),
        resolution_identity=authenticated.execution_identity,
    )


__all__ = [
    "ArtifactKind", "AuthenticatedDependencyEnvironment", "DependencyResolutionError",
    "DependencyResolutionReceipt", "DependencyRuntimeCommand", "EnvironmentLauncher",
    "EnvironmentTree", "LauncherMode", "RESOLUTION_RECEIPT_FILENAME",
    "RESOLVED_ENVIRONMENT_DIRECTORY", "RESOLVED_ENVIRONMENT_FILENAME",
    "ResolvedArtifact", "ResolvedDependency", "ResolvedEnvironmentManifest",
    "RuntimeIsolation", "authenticate_dependency_environment", "inspect_environment_tree",
    "prepare_dependency_runtime_command", "resolved_environment_paths",
    "validate_and_issue_resolution_receipt",
]
