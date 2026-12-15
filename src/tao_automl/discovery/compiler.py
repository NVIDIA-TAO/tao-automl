# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic compilation of typed experiment plans into recipe bundles."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import shutil
import stat
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

from tao_automl.discovery.adapter import (
    AdapterError,
    TrainerAdapter,
    validate_problem_adapter_contract,
)
from tao_automl.discovery.bounded_subprocess import (
    ABSOLUTE_MAX_CAPTURE_BYTES,
    DEFAULT_MAX_CAPTURE_BYTES,
    BoundedSubprocessResult,
    BoundedByteTail,
    SubprocessOutputLimitExceeded,
    run_bounded_subprocess,
    terminate_process_tree,
)
from tao_automl.discovery.compatibility import RecipeOperationFootprint
from tao_automl.discovery.config_extensions import resolve_recipe_parameter_extensions
from tao_automl.discovery.isolation import (
    HoldoutBoundary,
    IsolationError,
    validate_discovery_workspace,
)
from tao_automl.discovery.schema import (
    CheckpointShapeEffect,
    CompatibilityMetadata,
    CommandInvocation,
    ConfigMutation,
    ConfigMutationKind,
    ExperimentPlan,
    ImplementationKind,
    MaturityLevel,
    NON_BASELINE_SEARCH_SPACE_REQUIRED,
    ProblemSpec,
    RecipeBundle,
    RegisteredRecipePlugin,
    ResearchProposal,
    canonical_hash,
    canonical_json,
    resource_requirement_shortfalls,
    validate_implementation_mechanism,
    validate_inherited_search_space,
    validate_recipe_parameter_value,
)
from tao_automl.discovery.secure_io import (
    atomic_write_text,
    ensure_directory_nofollow,
    open_directory_nofollow,
)


class RecipeCompilationError(RuntimeError):
    """A typed plan could not be safely or deterministically materialized."""


_GIT_CONTROL_MAX_CAPTURE_BYTES = DEFAULT_MAX_CAPTURE_BYTES
_GIT_TREE_MAX_CAPTURE_BYTES = ABSOLUTE_MAX_CAPTURE_BYTES
_GIT_BATCH_HEADER_MAX_BYTES = 4096
_GIT_SYMLINK_MAX_BYTES = 4096
_GIT_BATCH_TIMEOUT_SECONDS = 30.0
_COMPILER_CONTROL_MAX_BYTES = 16 * 1024 * 1024
_COMPILER_RECEIPT_VERSION = 1
_COMPILER_KEY_BYTES = 32


def _compiler_authentication_key(
    workspace_root: Path,
    *,
    create: bool,
    expected_root_identity: tuple[int, int] | None = None,
    retained_root_descriptor: int | None = None,
) -> bytes:
    """Load a private restart-stable compiler key outside recipe sandboxes."""
    root_descriptor = -1
    authority_descriptor = -1
    key_descriptor = -1
    try:
        if retained_root_descriptor is None:
            root_descriptor = open_directory_nofollow(
                workspace_root,
                create=create,
                mode=stat.S_IRWXU,
            )
        else:
            root_descriptor = os.dup(retained_root_descriptor)
        root_metadata = os.fstat(root_descriptor)
        if (
            expected_root_identity is not None
            and (root_metadata.st_dev, root_metadata.st_ino)
            != expected_root_identity
        ):
            raise OSError("recipe compiler workspace identity changed")
        if (
            not stat.S_ISDIR(root_metadata.st_mode)
            or root_metadata.st_uid != os.geteuid()
            or stat.S_IMODE(root_metadata.st_mode) & 0o022
        ):
            raise OSError("recipe compiler workspace is not owner controlled")
        directory_flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            authority_descriptor = os.open(
                ".recipe-compiler-auth",
                directory_flags,
                dir_fd=root_descriptor,
            )
        except FileNotFoundError as exc:
            if not create:
                raise OSError(
                    "recipe compiler authentication directory is missing"
                ) from exc
            try:
                os.mkdir(
                    ".recipe-compiler-auth",
                    mode=stat.S_IRWXU,
                    dir_fd=root_descriptor,
                )
            except FileExistsError:
                pass
            os.fsync(root_descriptor)
            authority_descriptor = os.open(
                ".recipe-compiler-auth",
                directory_flags,
                dir_fd=root_descriptor,
            )
        authority = os.fstat(authority_descriptor)
        if (
            not stat.S_ISDIR(authority.st_mode)
            or authority.st_uid != os.geteuid()
            or stat.S_IMODE(authority.st_mode) != stat.S_IRWXU
        ):
            raise OSError("recipe compiler authentication directory is unsafe")

        key_flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        try:
            key_descriptor = os.open(
                "compiler.key",
                key_flags,
                dir_fd=authority_descriptor,
            )
        except FileNotFoundError as exc:
            if not create:
                raise OSError(
                    "recipe compiler authentication key is missing"
                ) from exc
            temporary_name = (
                f".compiler.key.{os.getpid()}.{secrets.token_hex(8)}.tmp"
            )
            temporary_descriptor = -1
            try:
                temporary_descriptor = os.open(
                    temporary_name,
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_CLOEXEC", 0),
                    stat.S_IRUSR | stat.S_IWUSR,
                    dir_fd=authority_descriptor,
                )
                key = secrets.token_bytes(_COMPILER_KEY_BYTES)
                written = os.write(temporary_descriptor, key)
                if written != len(key):
                    raise OSError(
                        "recipe compiler authentication key write was incomplete"
                    ) from None
                os.fsync(temporary_descriptor)
                os.close(temporary_descriptor)
                temporary_descriptor = -1
                try:
                    os.link(
                        temporary_name,
                        "compiler.key",
                        src_dir_fd=authority_descriptor,
                        dst_dir_fd=authority_descriptor,
                        follow_symlinks=False,
                    )
                except FileExistsError:
                    pass
                os.unlink(temporary_name, dir_fd=authority_descriptor)
                os.fsync(authority_descriptor)
            finally:
                if temporary_descriptor >= 0:
                    os.close(temporary_descriptor)
                try:
                    os.unlink(temporary_name, dir_fd=authority_descriptor)
                except FileNotFoundError:
                    pass
            key_descriptor = os.open(
                "compiler.key",
                key_flags,
                dir_fd=authority_descriptor,
            )
        before = os.fstat(key_descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_uid != os.geteuid()
            or before.st_nlink != 1
            or stat.S_IMODE(before.st_mode)
            != (stat.S_IRUSR | stat.S_IWUSR)
            or before.st_size != _COMPILER_KEY_BYTES
        ):
            raise OSError("recipe compiler authentication key is unsafe")
        key = b""
        while len(key) < _COMPILER_KEY_BYTES:
            block = os.read(key_descriptor, _COMPILER_KEY_BYTES - len(key))
            if not block:
                break
            key += block
        if os.read(key_descriptor, 1) or len(key) != _COMPILER_KEY_BYTES:
            raise OSError("recipe compiler authentication key is invalid")
        after = os.fstat(key_descriptor)
        if (
            before.st_dev,
            before.st_ino,
            before.st_mode,
            before.st_uid,
            before.st_nlink,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_mode,
            after.st_uid,
            after.st_nlink,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise OSError("recipe compiler authentication key changed while read")
        return key
    finally:
        if key_descriptor >= 0:
            os.close(key_descriptor)
        if authority_descriptor >= 0:
            os.close(authority_descriptor)
        if root_descriptor >= 0:
            os.close(root_descriptor)


def _descriptor_directory_alias(descriptor: int) -> Path:
    """Return a verified Linux path that remains bound to an open directory fd.

    Recipe materialization APIs use :class:`Path` and subprocess ``cwd``
    arguments.  A normal workspace pathname can be renamed and replaced after
    its inode has been authenticated.  ``/proc/<pid>/fd/<fd>`` lets those APIs
    resolve through the retained capability instead.  The process-specific
    form, rather than ``/proc/self``, also remains valid when a child process
    resolves a Git ``cwd`` after ``exec`` closes the descriptor.
    """
    try:
        expected = os.fstat(descriptor)
        alias = Path("/proc") / str(os.getpid()) / "fd" / str(descriptor)
        observed = os.stat(alias)
    except OSError as exc:
        raise OSError(
            "recipe compilation requires a descriptor-backed staging path"
        ) from exc
    if (
        not stat.S_ISDIR(expected.st_mode)
        or (expected.st_dev, expected.st_ino) != (observed.st_dev, observed.st_ino)
    ):
        raise OSError("recipe compiler staging descriptor alias is invalid")
    return alias


def _open_compiler_path_parent(path: Path, *, create: bool = False) -> int | None:
    """Open a compiler descriptor-alias parent, or return ``None`` otherwise."""
    try:
        candidate = Path(os.path.abspath(os.fspath(path)))
    except (OSError, TypeError, ValueError) as exc:
        raise OSError("recipe compiler output path is invalid") from exc
    parts = candidate.parts
    prefix = (os.sep, "proc", str(os.getpid()), "fd")
    if len(parts) < 5 or parts[:4] != prefix:
        return None
    descriptor_token = parts[4]
    if not descriptor_token.isascii() or not descriptor_token.isdecimal():
        raise OSError("recipe compiler descriptor alias is malformed")
    source_descriptor = int(descriptor_token)
    descriptor = os.dup(source_descriptor)
    try:
        expected = os.fstat(source_descriptor)
        observed = os.stat(
            Path("/proc") / str(os.getpid()) / "fd" / descriptor_token
        )
        if (
            not stat.S_ISDIR(expected.st_mode)
            or (expected.st_dev, expected.st_ino)
            != (observed.st_dev, observed.st_ino)
        ):
            raise OSError("recipe compiler descriptor alias changed")
        flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        for component in parts[5:-1]:
            if component in {"", ".", ".."}:
                raise OSError("recipe compiler path contains an unsafe component")
            if create:
                try:
                    os.mkdir(component, mode=0o700, dir_fd=descriptor)
                    os.fsync(descriptor)
                except FileExistsError:
                    pass
            child = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or stat.S_IMODE(metadata.st_mode) & 0o022
        ):
            raise OSError("recipe compiler output parent is not owner controlled")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _ensure_compiler_directory(path: Path) -> None:
    """Create private components through the retained staging capability."""
    descriptor = _open_compiler_path_parent(path / ".directory", create=True)
    if descriptor is None:
        ensure_directory_nofollow(path)
    else:
        os.close(descriptor)


def _atomic_write_compiler_text(
    path: Path,
    content: str,
    *,
    mode: int = stat.S_IRUSR | stat.S_IWUSR,
) -> None:
    """Atomically publish through either a retained stage fd or a normal path."""
    parent_descriptor = _open_compiler_path_parent(path, create=True)
    if parent_descriptor is None:
        atomic_write_text(path, content, mode=mode)
        return
    temporary_name = f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    temporary_created = False
    descriptor = -1
    try:
        try:
            target = os.stat(
                path.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            target = None
        if target is not None and not stat.S_ISREG(target.st_mode):
            raise OSError("recipe compiler output target is unsafe")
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
        encoded = content.encode("utf-8")
        offset = 0
        while offset < len(encoded):
            written = os.write(descriptor, encoded[offset:])
            if written <= 0:
                raise OSError("recipe compiler output write made no progress")
            offset += written
        os.fchmod(descriptor, mode)
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = -1
        os.replace(
            temporary_name,
            path.name,
            src_dir_fd=parent_descriptor,
            dst_dir_fd=parent_descriptor,
        )
        temporary_created = False
        os.fsync(parent_descriptor)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if temporary_created:
            try:
                os.unlink(temporary_name, dir_fd=parent_descriptor)
            except FileNotFoundError:
                pass
        os.close(parent_descriptor)


def _compiler_receipt_payload(
    bundle: RecipeBundle,
    manifest: "CompilationManifest",
) -> dict[str, Any]:
    """Return every immutable identity covered by the compiler signature."""
    return {
        "receipt_version": _COMPILER_RECEIPT_VERSION,
        "compiler_version": manifest.compiler_version,
        "recipe_id": bundle.recipe_id,
        "bundle_content_hash": bundle.content_hash,
        "bundle_document_hash": canonical_hash(bundle.to_dict()),
        "compilation_manifest_hash": bundle.compilation_manifest_hash,
        "experiment_plan_hash": bundle.experiment_plan_hash,
        "compiler_control_hashes": dict(bundle.compiler_control_hashes),
        "source_patch_plugin_hash": bundle.source_patch_plugin_hash,
    }


def _read_compiler_control_file(path: Path) -> bytes:
    """Read one owner-controlled compiler record without following ancestors."""
    parent_descriptor = -1
    descriptor = -1
    try:
        parent_descriptor = open_directory_nofollow(path.parent)
        descriptor = os.open(
            path.name,
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            dir_fd=parent_descriptor,
        )
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or before.st_uid != os.geteuid()
            or before.st_nlink != 1
            or before.st_mode & 0o022
            or before.st_size > _COMPILER_CONTROL_MAX_BYTES
        ):
            raise OSError("compiler control record is not a private regular file")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(
                descriptor,
                min(65_536, _COMPILER_CONTROL_MAX_BYTES + 1 - total),
            )
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > _COMPILER_CONTROL_MAX_BYTES:
                raise OSError("compiler control record exceeds its size bound")
        after = os.fstat(descriptor)

        def identity(item):
            return (
                item.st_dev,
                item.st_ino,
                item.st_mode,
                item.st_uid,
                item.st_nlink,
                item.st_size,
                item.st_mtime_ns,
                item.st_ctime_ns,
            )
        if identity(before) != identity(after):
            raise OSError("compiler control record changed while being read")
        return b"".join(chunks)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if parent_descriptor >= 0:
            os.close(parent_descriptor)


def _run_bounded_git(
    argv: list[str],
    *,
    cwd: Path,
    timeout_seconds: float,
    max_capture_bytes: int,
    context: str,
    input_text: str | None = None,
    encoding: str | None = None,
    environment: Mapping[str, str] | None = None,
) -> BoundedSubprocessResult:
    """Run one compiler-owned Git argv under an explicit output ceiling."""
    try:
        return run_bounded_subprocess(
            argv,
            cwd=cwd,
            environment=os.environ if environment is None else environment,
            timeout_seconds=timeout_seconds,
            max_output_bytes=max_capture_bytes,
            input_bytes=(input_text.encode("utf-8") if input_text is not None else None),
            encoding=encoding,
        )
    except SubprocessOutputLimitExceeded as exc:
        raise RecipeCompilationError(
            f"{context} exceeded its {exc.limit_bytes}-byte {exc.stream} ceiling"
        ) from exc
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise RecipeCompilationError(f"{context} could not complete: {exc}") from exc


def _require_git_success(
    result: BoundedSubprocessResult,
    *,
    context: str,
) -> BoundedSubprocessResult:
    """Map a bounded nonzero Git completion into the compiler error contract."""
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[-2000:]
        raise RecipeCompilationError(
            f"{context} exited with status {result.returncode}: {detail}"
        )
    return result


def _wait_for_git_batch(event: threading.Event, timeout_seconds: float) -> None:
    """Wait briefly while supervising the interactive Git batch process."""
    event.wait(timeout_seconds)


@dataclass(frozen=True)
class CompilationManifest:
    """Small pre-bundle record used to make compilation idempotent."""

    compiler_version: int
    recipe_id: str
    plan_hash: str
    problem_fingerprint: str
    adapter_fingerprint: str
    base_source_revision: str

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical primitive compilation-manifest payload."""
        return {
            "compiler_version": self.compiler_version,
            "recipe_id": self.recipe_id,
            "plan_hash": self.plan_hash,
            "problem_fingerprint": self.problem_fingerprint,
            "adapter_fingerprint": self.adapter_fingerprint,
            "base_source_revision": self.base_source_revision,
        }


def _same_revision(left: str, right: str) -> bool:
    return left == right or left.startswith(right) or right.startswith(left)


def _json_copy(value: Any) -> Any:
    return json.loads(canonical_json(value))


def _get_path(config: Mapping[str, Any], path: tuple[str, ...]) -> Any:
    value: Any = config
    for part in path:
        if not isinstance(value, Mapping) or part not in value:
            raise RecipeCompilationError(
                f"configuration path does not exist: {'.'.join(path)}"
            )
        value = value[part]
    return value


def _parent_for_path(config: dict[str, Any], path: tuple[str, ...], *, create: bool) -> dict[str, Any]:
    current = config
    for part in path[:-1]:
        value = current.get(part)
        if value is None and create:
            value = {}
            current[part] = value
        if not isinstance(value, dict):
            raise RecipeCompilationError(
                f"configuration parent is not a mapping: {'.'.join(path)}"
            )
        current = value
    return current


def _merge_mapping(base: dict[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in update.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, Mapping):
            _merge_mapping(base[key], value)
        else:
            base[key] = _json_copy(value)
    return base


def apply_config_mutations(
    base_config: Mapping[str, Any],
    mutations: tuple[ConfigMutation, ...],
    *,
    immutable_paths: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Apply typed mutations and prove immutable dotted paths did not change."""
    resolved = _json_copy(base_config)
    immutable_before: dict[str, Any] = {}
    for dotted in immutable_paths:
        path = tuple(part for part in dotted.split(".") if part)
        try:
            immutable_before[dotted] = _json_copy(_get_path(resolved, path))
        except RecipeCompilationError:
            immutable_before[dotted] = _MISSING

    for mutation in mutations:
        path = tuple(mutation.path)
        if mutation.expected_value_hash is not None:
            try:
                current = _get_path(resolved, path)
            except RecipeCompilationError as exc:
                raise RecipeCompilationError(
                    f"precondition failed for {'.'.join(path)}: value is absent"
                ) from exc
            if canonical_hash(current) != mutation.expected_value_hash:
                raise RecipeCompilationError(
                    f"precondition hash failed for {'.'.join(path)}"
                )

        if mutation.kind == ConfigMutationKind.DELETE:
            parent = _parent_for_path(resolved, path, create=False)
            if path[-1] not in parent:
                raise RecipeCompilationError(
                    f"cannot delete absent configuration path: {'.'.join(path)}"
                )
            del parent[path[-1]]
        elif mutation.kind == ConfigMutationKind.SET:
            parent = _parent_for_path(resolved, path, create=True)
            parent[path[-1]] = _json_copy(mutation.value)
        elif mutation.kind == ConfigMutationKind.MERGE:
            if not isinstance(mutation.value, Mapping):
                raise RecipeCompilationError(
                    f"merge value must be a mapping: {'.'.join(path)}"
                )
            parent = _parent_for_path(resolved, path, create=True)
            existing = parent.get(path[-1])
            if existing is None:
                parent[path[-1]] = _json_copy(mutation.value)
            elif not isinstance(existing, dict):
                raise RecipeCompilationError(
                    f"merge target is not a mapping: {'.'.join(path)}"
                )
            else:
                _merge_mapping(existing, mutation.value)
        else:  # pragma: no cover - enum validation makes this defensive only.
            raise RecipeCompilationError(f"unsupported mutation kind: {mutation.kind}")

    for dotted, before in immutable_before.items():
        path = tuple(part for part in dotted.split(".") if part)
        try:
            after = _json_copy(_get_path(resolved, path))
        except RecipeCompilationError:
            after = _MISSING
        if before != after:
            raise RecipeCompilationError(f"immutable configuration field changed: {dotted}")
    canonical_json(resolved)
    return resolved


_MISSING = {"__tao_discovery_missing__": True}


def _safe_relative(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise RecipeCompilationError(f"unsafe recipe-relative path: {value!r}")
    return path


def _safe_destination(root: Path, relative: str, *, allow_absent: bool = True) -> Path:
    rel = _safe_relative(relative)
    destination = root.joinpath(*rel.parts)
    root_resolved = root.resolve()
    parent_resolved = destination.parent.resolve(strict=False)
    if root_resolved != parent_resolved and root_resolved not in parent_resolved.parents:
        raise RecipeCompilationError(f"path escapes isolated source: {relative!r}")
    if destination.exists() or destination.is_symlink():
        resolved = destination.resolve(strict=True)
        if root_resolved != resolved and root_resolved not in resolved.parents:
            raise RecipeCompilationError(f"path resolves outside isolated source: {relative!r}")
        if destination.is_symlink():
            raise RecipeCompilationError(f"recipe operations cannot target symlinks: {relative!r}")
    elif not allow_absent:
        raise RecipeCompilationError(f"required source file is absent: {relative!r}")
    return destination


def _validate_source_links(source_root: Path) -> None:
    source = source_root.resolve()
    for path in source_root.rglob("*"):
        if not path.is_symlink():
            continue
        resolved = path.resolve(strict=True)
        if source != resolved and source not in resolved.parents:
            raise RecipeCompilationError(f"source symlink escapes repository: {path}")


def _assert_clean_git_source(source_root: Path, revision: str) -> str | None:
    # Installed source uses the adapter's explicit content manifest rather
    # than repository ancestry.  RecipeCompiler has already called
    # adapter.verify_source_revision() before copying this tree.
    if revision.startswith("sha256:"):
        return None
    try:
        top = _require_git_success(
            _run_bounded_git(
                ["git", "-C", str(source_root), "rev-parse", "--show-toplevel"],
                cwd=source_root,
                timeout_seconds=15,
                max_capture_bytes=_GIT_CONTROL_MAX_CAPTURE_BYTES,
                context="Git worktree-root verification",
            ),
            context="Git worktree-root verification",
        ).stdout.strip()
    except RecipeCompilationError as exc:
        raise RecipeCompilationError(
            "non-sha256 trainer revisions require a verifiable Git worktree"
        ) from exc
    if Path(top).resolve() != source_root.resolve():
        raise RecipeCompilationError(
            "adapter source_root must be the Git worktree root for source-changing recipes"
        )
    head = _require_git_success(
        _run_bounded_git(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            cwd=source_root,
            timeout_seconds=15,
            max_capture_bytes=_GIT_CONTROL_MAX_CAPTURE_BYTES,
            context="Git HEAD verification",
        ),
        context="Git HEAD verification",
    ).stdout.strip()
    if not _same_revision(head, revision):
        raise RecipeCompilationError(
            f"source revision changed before compilation: expected {revision}, found {head}"
        )
    dirty = _require_git_success(
        _run_bounded_git(
            [
                "git", "-C", str(source_root), "status", "--porcelain",
                "--untracked-files=all",
            ],
            cwd=source_root,
            timeout_seconds=30,
            max_capture_bytes=_GIT_CONTROL_MAX_CAPTURE_BYTES,
            context="Git source-status verification",
        ),
        context="Git source-status verification",
    ).stdout.strip()
    if dirty:
        raise RecipeCompilationError(
            "source-changing recipes require a clean source tree at the pinned revision"
        )
    return head


def _path_is_excluded(relative: PurePosixPath, exclusions: tuple[Path, ...]) -> bool:
    candidate = Path(*relative.parts)
    return any(candidate == excluded or excluded in candidate.parents for excluded in exclusions)


def _materialize_git_objects(
    source_root: Path,
    destination: Path,
    commit: str,
    *,
    excluded_paths: tuple[Path, ...],
) -> None:
    """Materialize only immutable blobs from a pinned Git commit.

    Reading the live worktree after revision verification leaves a TOCTOU
    window.  ``ls-tree`` plus ``cat-file`` binds every copied byte and mode to
    the already resolved commit, even if the checkout changes concurrently.
    """
    tree_result = _require_git_success(
        _run_bounded_git(
            ["git", "-C", str(source_root), "ls-tree", "-rz", "--full-tree", commit],
            cwd=source_root,
            timeout_seconds=30,
            max_capture_bytes=_GIT_TREE_MAX_CAPTURE_BYTES,
            context="pinned Git source-object enumeration",
            encoding="latin-1",
        ),
        context="pinned Git source-object enumeration",
    )
    tree = tree_result.stdout.encode("latin-1")

    entries: list[tuple[str, str, PurePosixPath]] = []
    for raw in tree.split(b"\0"):
        if not raw:
            continue
        try:
            metadata, raw_path = raw.split(b"\t", 1)
            mode, object_type, object_id = metadata.decode("ascii").split(" ", 2)
            relative = _safe_relative(raw_path.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise RecipeCompilationError("pinned Git tree contains an invalid entry") from exc
        if object_type == "commit" or mode == "160000":
            raise RecipeCompilationError(
                f"Git submodules require an explicitly pinned dependency integration: {relative}"
            )
        if object_type != "blob" or mode not in {"100644", "100755", "120000"}:
            raise RecipeCompilationError(
                f"unsupported pinned Git object {object_type}/{mode}: {relative}"
            )
        if any(part in _IGNORED_SOURCE_DIRECTORIES for part in relative.parts):
            continue
        if relative.name.endswith(_IGNORED_SOURCE_FILE_SUFFIXES):
            continue
        if _path_is_excluded(relative, excluded_paths):
            continue
        entries.append((mode, object_id, relative))

    _ensure_compiler_directory(destination.parent)
    destination.mkdir(mode=0o700, exist_ok=False)
    try:
        process = subprocess.Popen(  # pylint: disable=consider-using-with
            ["git", "-C", str(source_root), "cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=(os.name == "posix"),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RecipeCompilationError(
            f"could not start pinned Git object materialization: {exc}"
        ) from exc
    assert process.stdin is not None
    assert process.stdout is not None
    assert process.stderr is not None

    stderr_capture = BoundedByteTail(_GIT_CONTROL_MAX_CAPTURE_BYTES)
    stderr_overflow = threading.Event()
    stderr_done = threading.Event()
    worker_done = threading.Event()
    worker_failed = threading.Event()
    worker_errors: list[BaseException] = []

    def drain_stderr() -> None:
        """Drain bounded Git diagnostics concurrently to avoid pipe deadlock."""
        chunk_size = min(
            64 * 1024,
            _GIT_CONTROL_MAX_CAPTURE_BYTES + 1,
        )
        try:
            while True:
                chunk = os.read(process.stderr.fileno(), chunk_size)
                if not chunk:
                    break
                if stderr_capture.append(chunk):
                    stderr_overflow.set()
        except OSError as exc:
            worker_errors.append(exc)
            worker_failed.set()
        finally:
            stderr_done.set()

    def read_header(relative: PurePosixPath, object_id: str) -> int:
        """Read and validate one bounded cat-file control header."""
        raw_header = process.stdout.readline(_GIT_BATCH_HEADER_MAX_BYTES + 1)
        if (
            len(raw_header) > _GIT_BATCH_HEADER_MAX_BYTES
            or not raw_header.endswith(b"\n")
        ):
            raise RecipeCompilationError(
                f"pinned Git blob header is missing or oversized for {relative}"
            )
        header = raw_header.rstrip(b"\n").split()
        try:
            valid = (
                len(header) == 3
                and header[0].decode("ascii") == object_id
                and header[1] == b"blob"
            )
            size = int(header[2]) if valid else -1
        except (UnicodeDecodeError, ValueError):
            valid = False
            size = -1
        if not valid or size < 0:
            raise RecipeCompilationError(
                f"cannot authenticate pinned Git blob for {relative}"
            )
        return size

    def copy_payload(target: Path, size: int, relative: PurePosixPath) -> None:
        """Stream exactly one authenticated blob without retaining it in RAM."""
        remaining = size
        with target.open("wb") as output:
            while remaining:
                chunk = process.stdout.read(min(64 * 1024, remaining))
                if not chunk:
                    raise RecipeCompilationError(
                        f"truncated pinned Git blob for {relative}"
                    )
                output.write(chunk)
                remaining -= len(chunk)

    def materialize_entries() -> None:
        """Drive the authenticated batch protocol in a supervised worker."""
        try:
            for mode, object_id, relative in entries:
                process.stdin.write(object_id.encode("ascii") + b"\n")
                process.stdin.flush()
                size = read_header(relative, object_id)
                target = destination.joinpath(*relative.parts)
                _ensure_compiler_directory(target.parent)
                if mode == "120000":
                    if size > _GIT_SYMLINK_MAX_BYTES:
                        raise RecipeCompilationError(
                            f"Git symlink target is oversized: {relative}"
                        )
                    payload = process.stdout.read(size)
                    if len(payload) != size:
                        raise RecipeCompilationError(
                            f"truncated pinned Git blob for {relative}"
                        )
                    try:
                        link_target = payload.decode("utf-8")
                    except UnicodeDecodeError as exc:
                        raise RecipeCompilationError(
                            f"Git symlink target is not UTF-8: {relative}"
                        ) from exc
                    os.symlink(link_target, target)
                else:
                    copy_payload(target, size, relative)
                    target.chmod(0o755 if mode == "100755" else 0o644)
                if process.stdout.read(1) != b"\n":
                    raise RecipeCompilationError(
                        f"truncated pinned Git blob for {relative}"
                    )
        except BaseException as exc:  # forwarded to the supervising thread
            worker_errors.append(exc)
            worker_failed.set()
        finally:
            try:
                process.stdin.close()
            except OSError:
                pass
            worker_done.set()

    stderr_reader = threading.Thread(
        target=drain_stderr,
        name="tao-git-batch-stderr",
        daemon=True,
    )
    materializer = threading.Thread(
        target=materialize_entries,
        name="tao-git-batch-materializer",
        daemon=True,
    )
    started_threads: list[threading.Thread] = []
    failure: str | None = None
    deadline = time.monotonic() + _GIT_BATCH_TIMEOUT_SECONDS
    try:
        for thread in (stderr_reader, materializer):
            thread.start()
            started_threads.append(thread)
        while True:
            if stderr_overflow.is_set():
                failure = "stderr_overflow"
                break
            if worker_failed.is_set():
                failure = "worker"
                break
            if (
                worker_done.is_set()
                and stderr_done.is_set()
                and process.poll() is not None
            ):
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                failure = "timeout"
                break
            _wait_for_git_batch(worker_done, min(0.01, remaining))
        if failure is not None:
            terminate_process_tree(process)
    except BaseException:
        terminate_process_tree(process)
        raise
    finally:
        for thread in started_threads:
            thread.join(timeout=0.5)
        for pipe in (process.stdin, process.stdout, process.stderr):
            if not pipe.closed:
                pipe.close()

    stderr = stderr_capture.decode("utf-8")
    stderr_tail = stderr.strip()[-2000:]
    if failure == "stderr_overflow":
        raise RecipeCompilationError(
            "Git object materialization exceeded its bounded stderr ceiling: "
            f"{stderr_tail}"
        )
    if failure == "timeout":
        raise RecipeCompilationError(
            f"Git object materialization timed out: {stderr_tail}"
        )
    if failure == "worker":
        error = worker_errors[0]
        if isinstance(error, RecipeCompilationError):
            raise error
        raise RecipeCompilationError(
            f"Git object materialization failed: {error}; stderr: {stderr_tail}"
        ) from error
    return_code = process.wait()
    if return_code != 0:
        raise RecipeCompilationError(
            f"Git object materialization failed: {stderr_tail}"
        )


def _copy_source(
    source_root: Path,
    destination: Path,
    revision: str,
    *,
    excluded_paths: tuple[Path, ...] = (),
) -> None:
    commit = _assert_clean_git_source(source_root, revision)
    if commit is not None:
        _materialize_git_objects(
            source_root,
            destination,
            commit,
            excluded_paths=excluded_paths,
        )
        _validate_source_links(destination)
        return

    _validate_source_links(source_root)

    def ignore(_directory: str, names: list[str]) -> set[str]:
        return {
            name for name in names
            if name in _IGNORED_SOURCE_DIRECTORIES or name.endswith(
                _IGNORED_SOURCE_FILE_SUFFIXES
            )
        }

    shutil.copytree(source_root, destination, symlinks=True, ignore=ignore)
    _remove_source_exclusions(destination, excluded_paths)
    _validate_source_links(destination)
    _privatize_copied_source(destination)


def _privatize_copied_source(destination: Path) -> None:
    """Remove shared write permissions only from a new compiler-owned copy.

    ``copytree`` preserves checkout directory modes, including group write.
    Source bytes and executable bits remain unchanged; no symlink or hard-link
    alias is followed while normalizing the private projection's metadata.
    """
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC

    def privatize(descriptor: int) -> None:
        metadata = os.fstat(descriptor)
        if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.geteuid():
            raise OSError("copied source directory is not compiler owned")
        os.fchmod(descriptor, stat.S_IRWXU)
        for name in os.listdir(descriptor):
            before = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
            if stat.S_ISLNK(before.st_mode):
                continue
            is_directory = stat.S_ISDIR(before.st_mode)
            if not is_directory and not stat.S_ISREG(before.st_mode):
                raise OSError("copied source contains an unsupported entry")
            flags = directory_flags if is_directory else (
                os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
            )
            child = os.open(name, flags, dir_fd=descriptor)
            try:
                after = os.fstat(child)
                if ((before.st_dev, before.st_ino) != (after.st_dev, after.st_ino)
                        or after.st_uid != os.geteuid()):
                    raise OSError("copied source entry identity changed")
                if is_directory:
                    privatize(child)
                else:
                    if not stat.S_ISREG(after.st_mode) or after.st_nlink != 1:
                        raise OSError("copied source file has an unsafe alias")
                    os.fchmod(child, stat.S_IMODE(after.st_mode) & 0o755)
            finally:
                os.close(child)

    parent = _open_compiler_path_parent(destination)
    try:
        descriptor = (
            os.open(destination.name, directory_flags, dir_fd=parent)
            if parent is not None else open_directory_nofollow(destination)
        )
        try:
            privatize(descriptor)
        finally:
            os.close(descriptor)
    except OSError as exc:
        raise RecipeCompilationError("could not secure copied source permissions") from exc
    finally:
        if parent is not None:
            os.close(parent)


def _remove_source_exclusions(
    destination: Path,
    excluded_paths: tuple[Path, ...],
) -> None:
    """Remove dataset projections only from a new compiler-owned tree."""
    for relative in sorted(excluded_paths, key=lambda item: (-len(item.parts), str(item))):
        if relative.is_absolute() or not relative.parts or ".." in relative.parts:
            raise RecipeCompilationError(
                f"invalid source-projection exclusion: {relative}"
            )
        target = destination.joinpath(relative)
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.is_dir():
            # ``destination`` is a brand-new compiler staging tree; removing a
            # declared holdout here cannot affect the user's checkout.
            shutil.rmtree(target)


_IGNORED_SOURCE_DIRECTORIES = frozenset({
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
})
_IGNORED_SOURCE_FILE_SUFFIXES = (".pyc", ".pyo")


def _uses_isolated_source(plan: ExperimentPlan) -> bool:
    """Return whether compilation materializes a private source tree."""
    return any((
        plan.source_patch_operations,
        plan.new_source_files,
        plan.test_additions,
        plan.dependency_changes,
    )) or plan.implementation_kind in {
        ImplementationKind.REGISTERED_RECIPE_PLUGIN,
        ImplementationKind.ISOLATED_SOURCE_PATCH,
        ImplementationKind.DEPENDENCY_INTEGRATION,
        ImplementationKind.DATA_PIPELINE_CHANGE,
        ImplementationKind.MODEL_OR_CHECKPOINT_CHANGE,
        ImplementationKind.COMPOSITION_OF_RECIPES,
    }


def _source_tree_manifest(source_root: Path) -> list[dict[str, Any]]:
    """Describe all behavior-bearing files in an isolated source tree.

    Runtime tools are allowed to create caches after compilation.  Those
    artifacts must not invalidate a recipe, but every other file (including a
    source file not named by the plan) is part of the immutable identity.
    """
    root = source_root.expanduser().resolve()
    if not root.is_dir():
        raise RecipeCompilationError(f"materialized source root is absent: {root}")

    def traversal_error(error: OSError) -> None:
        raise RecipeCompilationError(
            f"could not completely traverse materialized source: {error}"
        ) from error

    try:
        _validate_source_links(root)
    except OSError as error:
        # Path.rglob's error suppression differs between Python versions.
        # A propagated preflight failure must also refuse the whole identity.
        traversal_error(error)

    manifest: list[dict[str, Any]] = []
    for directory, directory_names, file_names in os.walk(
        root, topdown=True, onerror=traversal_error,
    ):
        current = Path(directory)

        retained_directories: list[str] = []
        for name in sorted(directory_names):
            if name in _IGNORED_SOURCE_DIRECTORIES:
                continue
            path = current / name
            if path.is_symlink():
                manifest.append({
                    "relative_path": path.relative_to(root).as_posix(),
                    "kind": "symlink",
                    "target": os.readlink(path),
                })
            else:
                retained_directories.append(name)
        directory_names[:] = retained_directories

        for name in sorted(file_names):
            if name in _IGNORED_SOURCE_DIRECTORIES or name.endswith(
                _IGNORED_SOURCE_FILE_SUFFIXES
            ):
                continue
            path = current / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                manifest.append({
                    "relative_path": relative,
                    "kind": "symlink",
                    "target": os.readlink(path),
                })
                continue
            mode = path.stat().st_mode
            if not stat.S_ISREG(mode):
                raise RecipeCompilationError(
                    f"unsupported materialized source entry: {relative}"
                )
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    digest.update(chunk)
            manifest.append({
                "relative_path": relative,
                "kind": "file",
                "sha256": digest.hexdigest(),
                "executable": bool(mode & stat.S_IXUSR),
            })
    return sorted(manifest, key=lambda item: (item["relative_path"], item["kind"]))


def _registered_plugin_content(path: Path) -> dict[str, Any]:
    """Return a bounded canonical identity for one resolved plugin object."""
    if path.is_symlink():
        raise RecipeCompilationError(
            f"registered recipe plugin cannot be a symlink: {path}"
        )
    if path.is_file():
        mode = path.stat().st_mode
        if not stat.S_ISREG(mode):
            raise RecipeCompilationError(
                f"registered recipe plugin is not a regular file: {path}"
            )
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        payload: dict[str, Any] = {
            "kind": "file",
            "sha256": digest.hexdigest(),
            "executable": bool(mode & stat.S_IXUSR),
        }
    elif path.is_dir():
        manifest = _source_tree_manifest(path)
        if not manifest:
            raise RecipeCompilationError(
                f"registered recipe plugin directory is empty: {path}"
            )
        payload = {
            "kind": "directory",
            "entry_count": len(manifest),
            "manifest_sha256": canonical_hash(manifest),
        }
    else:
        raise RecipeCompilationError(
            f"registered recipe plugin is not a file or directory: {path}"
        )
    return payload


def _authenticate_registered_plugins(
    adapter: TrainerAdapter,
    plugins: tuple[RegisteredRecipePlugin, ...],
) -> tuple[dict[str, Any], ...]:
    """Resolve typed registrations through the adapter and hash exact content.

    A trusted config-surface label is not itself a plugin registration.  The
    adapter must separately enable extensions and authorize the exact path;
    this function then verifies that its resolver returns that same confined,
    non-symlinked source object.
    """
    if not plugins:
        return ()
    if not adapter.spec.capabilities.plugin_extensions:
        raise RecipeCompilationError(
            "registered recipe plugins require adapter capability plugin_extensions"
        )
    declared = tuple(adapter.spec.plugin_locations)
    if not declared:
        raise RecipeCompilationError(
            "registered recipe plugins require a nonempty adapter plugin location"
        )
    try:
        root = Path(adapter.source_root).expanduser().resolve(strict=True)
        resolved_locations = tuple(adapter.plugin_locations())
    except (AdapterError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise RecipeCompilationError(
            f"registered recipe plugin locations could not be resolved: {exc}"
        ) from exc
    if len(resolved_locations) != len(declared):
        raise RecipeCompilationError(
            "trainer adapter did not resolve every declared plugin location"
        )

    authorized: dict[str, Path] = {}
    resolved_owners: dict[Path, str] = {}
    for relative, reported in zip(declared, resolved_locations, strict=True):
        lexical = root.joinpath(*PurePosixPath(relative).parts)
        cursor = root
        for component in PurePosixPath(relative).parts:
            cursor = cursor / component
            if cursor.is_symlink():
                raise RecipeCompilationError(
                    f"registered recipe plugin path contains a symlink: {relative!r}"
                )
        try:
            expected = lexical.resolve(strict=True)
            observed = Path(reported).expanduser().resolve(strict=True)
        except OSError as exc:
            raise RecipeCompilationError(
                f"registered recipe plugin path is unavailable: {relative!r}: {exc}"
            ) from exc
        if root != expected and root not in expected.parents:
            raise RecipeCompilationError(
                f"registered recipe plugin path escapes trainer source: {relative!r}"
            )
        if observed != expected:
            raise RecipeCompilationError(
                "trainer adapter resolved a registered plugin to an unexpected path: "
                f"{relative!r}"
            )
        prior = resolved_owners.setdefault(expected, relative)
        if prior != relative:
            raise RecipeCompilationError(
                "multiple registered plugin locations resolve to the same source object: "
                f"{prior!r}, {relative!r}"
            )
        authorized[relative] = expected

    records: list[dict[str, Any]] = []
    for plugin in plugins:
        path = authorized.get(plugin.relative_path)
        if path is None:
            raise RecipeCompilationError(
                f"plugin {plugin.plugin_id!r} path {plugin.relative_path!r} is not "
                "registered by the trainer adapter"
            )
        content = _registered_plugin_content(path)
        records.append({
            "plugin_id": plugin.plugin_id,
            "relative_path": plugin.relative_path,
            "content": content,
            "content_hash": canonical_hash(content),
        })
    return tuple(sorted(records, key=lambda item: item["plugin_id"]))


def _diff_paths(unified_diff: str) -> tuple[str, ...]:
    found: list[str] = []
    for line in unified_diff.splitlines():
        if not (line.startswith("--- ") or line.startswith("+++ ")):
            continue
        token = line[4:].split("\t", 1)[0].split(" ", 1)[0]
        if token == "/dev/null":
            continue
        if token.startswith(("a/", "b/")):
            token = token[2:]
        found.append(_safe_relative(token).as_posix())
    return tuple(found)


def _apply_patch(source_root: Path, operation) -> None:
    destination = _safe_destination(source_root, operation.relative_path, allow_absent=False)
    if operation.expected_sha256:
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        if digest != operation.expected_sha256:
            raise RecipeCompilationError(
                f"source precondition failed for {operation.relative_path}: {digest}"
            )
    paths = _diff_paths(operation.unified_diff)
    if not paths or any(path != operation.relative_path for path in paths):
        raise RecipeCompilationError(
            f"patch for {operation.relative_path!r} contains another or missing file path"
        )
    before = {
        entry["relative_path"]: entry for entry in _source_tree_manifest(source_root)
    }
    # --no-index does not disable repository discovery: an extended-header
    # patch inside another repository can be silently skipped with status 0.
    # Keep this private application independent of repository/config context;
    # snapshot/authentication Git operations retain their existing environment.
    patch_environment = {
        "PATH": os.environ.get("PATH", os.defpath),
        "LC_ALL": "C",
        "GIT_CEILING_DIRECTORIES": str(source_root.resolve(strict=True).parent),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
    }
    for check_only in (True, False):
        argv = ["git", "apply", "--no-index", "--whitespace=error-all"]
        if check_only:
            argv.append("--check")
        argv.append("-")
        completed = _run_bounded_git(
            argv,
            cwd=source_root,
            timeout_seconds=30,
            max_capture_bytes=_GIT_CONTROL_MAX_CAPTURE_BYTES,
            context=(
                f"patch {'check' if check_only else 'application'} for "
                f"{operation.relative_path}"
            ),
            input_text=operation.unified_diff,
            environment=patch_environment,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()[-2000:]
            raise RecipeCompilationError(
                f"patch {'check' if check_only else 'application'} failed for "
                f"{operation.relative_path}: {detail}"
            )
    after = {
        entry["relative_path"]: entry for entry in _source_tree_manifest(source_root)
    }
    changed = {
        path for path in before.keys() | after.keys()
        if before.get(path) != after.get(path)
    }
    if changed != {operation.relative_path}:
        raise RecipeCompilationError(
            f"patch application must change exactly its declared destination "
            f"{operation.relative_path!r}; observed changed paths: {sorted(changed)}"
        )


def _write_new_file(source_root: Path, operation) -> None:
    destination = _safe_destination(source_root, operation.relative_path)
    if destination.exists() or destination.is_symlink():
        raise RecipeCompilationError(
            f"new recipe file already exists: {operation.relative_path}"
        )
    _atomic_write_compiler_text(
        destination, operation.content, mode=0o700 if operation.executable else 0o600,
    )


def _write_config(path: Path, value: Mapping[str, Any], format_name: str) -> None:
    if format_name == "yaml":
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - PyYAML is a package dependency.
            raise RecipeCompilationError("YAML adapter requires PyYAML") from exc
        content = yaml.safe_dump(_json_copy(value), sort_keys=True)
    else:
        content = json.dumps(_json_copy(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    try:
        _atomic_write_compiler_text(path, content)
    except OSError as exc:
        raise RecipeCompilationError(
            f"could not safely publish recipe configuration: {path}"
        ) from exc


def _parse_config_bytes(raw: bytes, format_name: str) -> Mapping[str, Any]:
    """Parse a JSON/YAML mapping with deterministic duplicate-key rejection."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RecipeCompilationError("configuration is not UTF-8") from exc

    def unique_object(pairs):
        result = {}
        for key, child in pairs:
            if key in result:
                raise ValueError(f"duplicate configuration key: {key!r}")
            result[key] = child
        return result

    def reject_constant(token):
        raise ValueError(f"non-finite JSON configuration value: {token}")

    try:
        if format_name == "json":
            value = json.loads(
                text,
                parse_constant=reject_constant,
                object_pairs_hook=unique_object,
            )
        elif format_name == "yaml":
            import yaml

            class UniqueSafeLoader(yaml.SafeLoader):
                pass

            def construct_mapping(loader, node, deep=False):
                loader.flatten_mapping(node)
                pairs = (
                    (
                        loader.construct_object(key_node, deep=deep),
                        loader.construct_object(value_node, deep=deep),
                    )
                    for key_node, value_node in node.value
                )
                return unique_object(pairs)

            UniqueSafeLoader.add_constructor(
                yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
                construct_mapping,
            )
            try:
                value = yaml.load(text, Loader=UniqueSafeLoader)
            except yaml.YAMLError as exc:
                raise ValueError(str(exc)) from exc
        else:
            raise ValueError(f"unsupported configuration format: {format_name}")
    except (TypeError, ValueError) as exc:
        raise RecipeCompilationError(
            f"invalid {format_name} configuration: {exc}"
        ) from exc
    if not isinstance(value, Mapping):
        raise RecipeCompilationError("configuration must contain an object")
    canonical_json(value)
    return value


def compiler_control_record_hash(relative_path: str, raw: bytes) -> str:
    """Hash one compiler control record using its canonical wire contract.

    Resolved configuration records bind both their parsed semantics and exact
    serialized bytes.  Other control records are canonical JSON.  Export and
    cache validation call this shared function so neither can silently drift
    from the compiler's identity scheme.
    """
    path = Path(relative_path)
    if relative_path in {
        "config/resolved_config.json",
        "config/resolved_config.yaml",
    }:
        parsed = _parse_config_bytes(
            raw,
            "json" if path.suffix.casefold() == ".json" else "yaml",
        )
        return canonical_hash({
            "resolved_config": parsed,
            "serialized_sha256": hashlib.sha256(raw).hexdigest(),
        })
    return canonical_hash(json.loads(raw))


def _resolved_config_format(adapter: TrainerAdapter) -> str:
    """Select the emitted recipe format exactly as the command adapter does."""
    configured = adapter.spec.config_format
    if configured in {"json", "yaml"}:
        return configured
    return "json" if Path(adapter.spec.base_config).suffix.casefold() == ".json" else "yaml"


def _resolved_config_relative_path(adapter: TrainerAdapter) -> str:
    """Return the single compiler-owned resolved configuration path."""
    suffix = "yaml" if _resolved_config_format(adapter) == "yaml" else "json"
    return f"config/resolved_config.{suffix}"


def _write_json(path: Path, value: Any) -> None:
    try:
        _atomic_write_compiler_text(
            path,
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        )
    except OSError as exc:
        raise RecipeCompilationError(
            f"could not safely publish recipe metadata: {path}"
        ) from exc


def compiled_source_identity(plan: ExperimentPlan, source_root: Path) -> str:
    """Hash typed operations and the complete materialized recipe source."""
    relative_paths = tuple(dict.fromkeys(
        operation.relative_path
        for operation in (
            *plan.source_patch_operations, *plan.new_source_files, *plan.test_additions
        )
    ))
    materialized = []
    for relative in sorted(relative_paths):
        path = _safe_destination(source_root, relative, allow_absent=False)
        if not path.is_file() or path.is_symlink():
            raise RecipeCompilationError(
                f"materialized source operation is missing or unsafe: {relative}"
            )
        materialized.append({
            "relative_path": relative,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "executable": bool(path.stat().st_mode & stat.S_IXUSR),
        })
    identity: dict[str, Any] = {
        "source_patch_operations": plan.source_patch_operations,
        "new_source_files": plan.new_source_files,
        "test_additions": plan.test_additions,
        "materialized_files": materialized,
    }
    # Every recipe, including config-only recipes, executes from a sanitized
    # projection.  Hash the complete projection so later runtime checks cannot
    # be redirected to the user's original checkout or a mutated copy.
    identity["materialized_source_tree"] = _source_tree_manifest(source_root)
    return canonical_hash(identity)


def _relocate_invocation(
    invocation: CommandInvocation,
    source_root: Path,
    destination_root: Path,
) -> CommandInvocation:
    """Replace the temporary compile root in an already validated argv record."""
    # Adapter implementations may preserve the descriptor alias or normalize
    # it to the currently named staging inode.  Bind both equivalent forms to
    # the immutable publication path before the staging directory is renamed.
    old_roots = tuple(dict.fromkeys((
        str(source_root),
        str(source_root.resolve(strict=True)),
    )))
    new = str(destination_root)

    def relocate(value: str) -> str:
        for old in old_roots:
            if value == old:
                return new
            if value.startswith(old + os.sep):
                return new + value[len(old):]
        return value

    return CommandInvocation(
        argv=tuple(relocate(token) for token in invocation.argv),
        cwd=relocate(invocation.cwd),
        environment={key: relocate(value) for key, value in invocation.environment.items()},
        intention=invocation.intention,
    )


def _touches_surface(surfaces: tuple[str, ...], roots: tuple[str, ...]) -> bool:
    normalized = tuple(
        str(surface).strip().casefold().replace(".", "/").strip("/")
        for surface in surfaces
    )
    return any(
        surface == root
        or surface.startswith(root + "/")
        for surface in normalized
        for root in roots
    )


def _normalize_surface(value: str) -> str:
    return str(value).strip().casefold().replace(".", "/").strip("/")


_SHAPE_EFFECT_RANK = {
    CheckpointShapeEffect.PRESERVES: 0,
    CheckpointShapeEffect.CHANGES: 1,
    CheckpointShapeEffect.UNKNOWN: 2,
}


def _conservative_shape_effect(
    effects: tuple[CheckpointShapeEffect, ...] | list[CheckpointShapeEffect],
) -> CheckpointShapeEffect:
    if not effects:
        return CheckpointShapeEffect.PRESERVES
    return max(effects, key=_SHAPE_EFFECT_RANK.__getitem__)


def _surface_claim_covers(declared: set[str], actual: str) -> bool:
    return any(
        actual == candidate or actual.startswith(candidate + "/")
        for candidate in declared
    )


def _bind_config_surfaces(
    adapter: TrainerAdapter,
    plan: ExperimentPlan,
    *,
    problem: ProblemSpec | None = None,
) -> tuple[
    tuple[str, ...],
    dict[str, Any],
    dict[str, CheckpointShapeEffect],
    MaturityLevel,
    tuple[RegisteredRecipePlugin, ...],
]:
    """Authenticate config path effects against the operator adapter.

    Unknown paths are rejected: allowing an LLM-authored config label to
    become a compatibility or checkpoint authority would let a nominal Level
    0 recipe alter a model, processor, or checkpoint shape invisibly.
    """
    uses: dict[str, set[str]] = {}
    for mutation in plan.configuration_mutations:
        uses.setdefault(".".join(mutation.path), set()).add("configuration_mutation")
    parameters_by_path: dict[str, list[Any]] = {}
    for parameter in plan.recipe_search_space:
        uses.setdefault(parameter.name, set()).add("recipe_search_parameter")
        parameters_by_path.setdefault(parameter.name, []).append(parameter)
    duplicate_parameters = sorted(
        path for path, parameters in parameters_by_path.items() if len(parameters) > 1
    )
    if duplicate_parameters:
        raise RecipeCompilationError(
            f"recipe search-space parameter names are duplicated: {duplicate_parameters}"
        )

    paths = tuple(sorted(uses))
    try:
        extensions = resolve_recipe_parameter_extensions(adapter, plan, problem=problem)
        resolved = {
            path: tuple(bindings)
            for path, bindings in adapter.config_path_bindings(paths).items()
        }
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise RecipeCompilationError(
            f"could not resolve trusted config field bindings: {exc}"
        ) from exc
    if set(resolved) != set(paths):
        raise RecipeCompilationError(
            "trainer adapter did not return every and only requested config binding path"
        )
    for path, binding in extensions.items():
        resolved[path] = (binding,)
    unknown = sorted(path for path in paths if not resolved[path])
    if unknown:
        raise RecipeCompilationError(
            "config mutations/search parameters lack operator-authored bindings: "
            f"{unknown}"
        )

    declared = {_normalize_surface(surface) for surface in plan.changed_surfaces}
    actual: set[str] = set()
    path_effects: dict[str, CheckpointShapeEffect] = {}
    records: dict[str, Any] = {}
    registered_plugins: dict[str, RegisteredRecipePlugin] = {}
    any_unexposed = False
    for path in paths:
        bindings = resolved[path]
        surfaces = tuple(sorted({
            _normalize_surface(surface)
            for binding in bindings
            for surface in binding.changed_surfaces
        }))
        actual.update(surfaces)
        effect = _conservative_shape_effect([
            binding.checkpoint_shape_effect for binding in bindings
        ])
        path_effects[path] = effect
        public = all(binding.public_hpo_exposed for binding in bindings)
        any_unexposed = any_unexposed or not public
        for binding in bindings:
            plugin = binding.registered_recipe_plugin
            if plugin is None:
                continue
            prior = registered_plugins.setdefault(plugin.plugin_id, plugin)
            if prior != plugin:
                raise RecipeCompilationError(
                    f"registered plugin ID {plugin.plugin_id!r} has inconsistent "
                    "operator bindings"
                )
        for parameter in parameters_by_path.get(path, ()):
            if (
                _SHAPE_EFFECT_RANK[parameter.checkpoint_shape_effect]
                < _SHAPE_EFFECT_RANK[effect]
            ):
                raise RecipeCompilationError(
                    f"search parameter {path!r} understates its trusted checkpoint "
                    f"shape effect ({parameter.checkpoint_shape_effect.value} < {effect.value})"
                )
        records[path] = {
            "uses": sorted(uses[path]),
            "matched_patterns": [binding.path_pattern for binding in bindings],
            "changed_surfaces": list(surfaces),
            "checkpoint_shape_effect": effect.value,
            "public_hpo_exposed": public,
        }
        if path in extensions:
            declaration = next(item for item in plan.recipe_parameter_extensions
                               if item.parameter.name == path)
            point = next(item for item in adapter.spec.recipe_config_extension_points
                         if item.namespace == path.rpartition(".")[0])
            records[path]["recipe_parameter_extension"] = declaration.to_dict()
            records[path]["operator_extension_point"] = point.to_dict()

    missing = sorted(surface for surface in actual if not _surface_claim_covers(declared, surface))
    if missing:
        raise RecipeCompilationError(
            "declared changed surfaces do not cover trusted config bindings: "
            f"{missing}"
        )
    config_effect = _conservative_shape_effect(list(path_effects.values()))
    if (
        _SHAPE_EFFECT_RANK[plan.checkpoint_shape_effect]
        < _SHAPE_EFFECT_RANK[config_effect]
    ):
        raise RecipeCompilationError(
            "plan checkpoint_shape_effect understates trusted config bindings: "
            f"{plan.checkpoint_shape_effect.value} < {config_effect.value}"
        )

    required = (
        MaturityLevel.EXISTING_CAPABILITY
        if any_unexposed else MaturityLevel.DECLARED_PARAMETER
    )
    if registered_plugins:
        required = max(required, MaturityLevel.REGISTERED_PLUGIN)
    if extensions:
        required = max(required, MaturityLevel.ISOLATED_SOURCE_PATCH)
    if plan.implementation_kind == ImplementationKind.CONFIG_ONLY and any_unexposed:
        raise RecipeCompilationError(
            "config_only may use only adapter fields exposed by the public HPO schema; "
            "use existing_but_unexposed_capability for bound unexposed fields"
        )
    if (
        plan.implementation_kind
        == ImplementationKind.EXISTING_BUT_UNEXPOSED_CAPABILITY
        and paths and not any_unexposed
    ):
        raise RecipeCompilationError(
            "existing_but_unexposed_capability does not use any adapter-bound "
            "unexposed config field"
        )
    if plan.implementation_kind == ImplementationKind.REGISTERED_RECIPE_PLUGIN:
        if not any(_surface_claim_covers({"plugin"}, surface) for surface in actual):
            raise RecipeCompilationError(
                "registered_recipe_plugin lacks a trusted config binding on the plugin surface"
            )
        if not registered_plugins:
            raise RecipeCompilationError(
                "registered_recipe_plugin lacks a typed operator registration"
            )
    elif (
        registered_plugins
        and plan.implementation_kind != ImplementationKind.COMPOSITION_OF_RECIPES
    ):
        raise RecipeCompilationError(
            "a registered plugin config binding must use registered_recipe_plugin "
            "or composition_of_recipes"
        )
    if plan.implementation_kind == ImplementationKind.DATA_PIPELINE_CHANGE:
        if not any(
            _surface_claim_covers({"data"}, surface)
            or _surface_claim_covers({"processor"}, surface)
            or _surface_claim_covers({"augmentation"}, surface)
            for surface in actual
        ) and not plan.source_patch_operations and not plan.new_source_files:
            raise RecipeCompilationError(
                "data_pipeline_change has no trusted data/processor/augmentation binding"
            )
    if plan.implementation_kind == ImplementationKind.MODEL_OR_CHECKPOINT_CHANGE:
        if not any(
            _surface_claim_covers({"model"}, surface)
            or _surface_claim_covers({"checkpoint"}, surface)
            or _surface_claim_covers({"checkpointing"}, surface)
            for surface in actual
        ) and not plan.source_patch_operations and not plan.new_source_files:
            raise RecipeCompilationError(
                "model_or_checkpoint_change has no trusted model/checkpoint binding"
            )

    bound = tuple(sorted(declared | actual))
    record = {
        "changed_surfaces": list(bound),
        "minimum_maturity_level": int(required),
        "paths": records,
        "registered_recipe_plugins": [
            plugin.to_dict()
            for plugin in sorted(
                registered_plugins.values(), key=lambda item: item.plugin_id
            )
        ],
    }
    return (
        bound,
        record,
        path_effects,
        required,
        tuple(sorted(registered_plugins.values(), key=lambda item: item.plugin_id)),
    )


def _validate_extension_materialization(plan: ExperimentPlan, source_root: Path) -> None:
    """Reject missing/no-op consumer edits; this is not runtime behavior proof."""
    consumers = {path for item in plan.recipe_parameter_extensions for path in item.consumer_files}
    patches: dict[str, list[Any]] = {}
    for item in plan.source_patch_operations:
        patches.setdefault(item.relative_path, []).append(item)
    additions = {item.relative_path: item for item in plan.new_source_files}
    for relative in sorted(consumers):
        path = _safe_destination(source_root, relative, allow_absent=False)
        if not path.is_file() or path.is_symlink():
            raise RecipeCompilationError("recipe extension consumer is not a regular source file")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if relative in patches:
            # The final text must differ from the text every change started from.
            if any(digest == item.expected_sha256 for item in patches[relative]):
                raise RecipeCompilationError("recipe extension consumer patch is a no-op")
        elif relative in additions:
            if not additions[relative].content.strip() or digest != additions[relative].content_sha256:
                raise RecipeCompilationError("recipe extension new consumer is empty or changed")
        else:
            raise RecipeCompilationError("recipe extension has no materialized consumer operation")


def _apply_recipe_extension_defaults(
    base_config: Mapping[str, Any],
    original_config: Mapping[str, Any],
    plan: ExperimentPlan,
    *,
    immutable_paths: tuple[str, ...],
) -> dict[str, Any]:
    """Create only genuinely new approved scalar paths before ordinary mutations."""
    resolved = _json_copy(base_config)
    for declaration in plan.recipe_parameter_extensions:
        name = declaration.parameter.name
        path = tuple(name.split("."))
        if any(name == protected or name.startswith(protected + ".") or protected.startswith(name + ".")
               for protected in immutable_paths):
            raise RecipeCompilationError("recipe extension overlaps immutable configuration")
        try:
            _get_path(original_config, path)
        except RecipeCompilationError:
            pass
        else:
            raise RecipeCompilationError(f"recipe extension cannot replace existing config path {name!r}")
        for config in (original_config, resolved):
            current = config
            for part in path[:-1]:
                if part not in current:
                    break
                current = current[part]
                if not isinstance(current, Mapping):
                    raise RecipeCompilationError("recipe extension namespace cannot replace an existing scalar")
        try:
            present = _get_path(resolved, path)
        except RecipeCompilationError:
            parent = _parent_for_path(resolved, path, create=True)
            parent[path[-1]] = _json_copy(declaration.default)
        else:
            if canonical_json(present) != canonical_json(declaration.default):
                raise RecipeCompilationError("source-supplied extension default differs from its declaration")
        validate_recipe_parameter_value(declaration.parameter, _get_path(resolved, path))
    return resolved


def _replace_existing_config_value(
    config: Mapping[str, Any], dotted_path: str, value: str,
) -> dict[str, Any]:
    """Set one adapter-declared identity field without creating new schema."""
    path = tuple(dotted_path.split("."))
    result = _json_copy(config)
    _get_path(result, path)
    parent = _parent_for_path(result, path, create=False)
    parent[path[-1]] = value
    canonical_json(result)
    return result


def _changes_model_semantics(
    plan: ExperimentPlan, bound_surfaces: tuple[str, ...],
) -> bool:
    return (
        plan.checkpoint_shape_effect != CheckpointShapeEffect.PRESERVES
        or plan.implementation_kind == ImplementationKind.MODEL_OR_CHECKPOINT_CHANGE
        or _touches_surface(
            bound_surfaces,
            (
                "model",
                "architecture",
                "checkpoint",
                "checkpointing",
            ),
        )
    )


def _aggregate_checkpoint_shape_effect(
    plan: ExperimentPlan,
    trusted_config_effects: tuple[CheckpointShapeEffect, ...] = (),
) -> CheckpointShapeEffect:
    effects = (
        plan.checkpoint_shape_effect,
        *(parameter.checkpoint_shape_effect for parameter in plan.recipe_search_space),
        *trusted_config_effects,
    )
    return _conservative_shape_effect(list(effects))


def _bind_source_surfaces(
    adapter: TrainerAdapter,
    plan: ExperimentPlan,
) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    """Bind LLM declarations to the operator-authored source manifest.

    Every behavior-bearing source destination must map to at least one trusted
    adapter surface.  A broad declaration (for example ``data``) may cover a
    narrower adapter surface (for example ``data/loader``), but a narrow LLM
    label cannot hide a broader or ambiguous actual destination.
    """
    behavior_paths = tuple(dict.fromkeys(
        operation.relative_path
        for operation in (*plan.source_patch_operations, *plan.new_source_files)
    ))
    test_paths = tuple(dict.fromkeys(
        operation.relative_path for operation in plan.test_additions
    ))
    operation_paths = tuple(dict.fromkeys((*behavior_paths, *test_paths)))
    bindings = {
        path: tuple(surfaces)
        for path, surfaces in adapter.source_surface_bindings(operation_paths).items()
    }
    for path in test_paths:
        if bindings.get(path):
            continue
        parsed = PurePosixPath(path)
        test_only = (
            "tests" in parsed.parts
            or parsed.name.startswith("test_")
            or parsed.name.endswith("_test.py")
        )
        if test_only:
            bindings[path] = ("tests",)
    unmapped = sorted(path for path, surfaces in bindings.items() if not surfaces)
    if unmapped:
        raise RecipeCompilationError(
            "source operations are outside the trainer adapter's trusted surface "
            f"manifest: {unmapped}"
        )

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
    if missing:
        detail = {
            path: list(surfaces)
            for path, surfaces in sorted(bindings.items())
            if set(map(_normalize_surface, surfaces)) & set(missing)
        }
        raise RecipeCompilationError(
            "declared changed surfaces do not cover actual source destinations: "
            f"missing={missing}, bindings={detail}"
        )
    return tuple(sorted(declared | actual)), bindings


@dataclass
class _CompilerStagingDirectory:
    """One private staging directory anchored below a retained parent fd."""

    path: Path
    name: str
    parent_descriptor: int
    directory_descriptor: int
    published: bool = False


class RecipeCompiler:
    """Compile trusted :class:`ExperimentPlan` records without LLM commands."""

    VERSION = 16

    def __init__(
        self,
        workspace_root: str | Path,
        adapter: TrainerAdapter,
        problem: ProblemSpec,
        *,
        maximum_maturity_level: MaturityLevel | int | None = None,
    ) -> None:
        try:
            adapter.verify_source_revision()
        except AdapterError as exc:
            raise RecipeCompilationError(
                f"trainer source revision authentication failed: {exc}"
            ) from exc
        try:
            scoped_workspace = validate_discovery_workspace(
                workspace_root, adapter=adapter, problem=problem
            )
        except IsolationError as exc:
            raise RecipeCompilationError(
                f"unsafe Discovery compilation workspace: {exc}"
            ) from exc
        from tao_automl.discovery.confirmation_checkpoint import validate_confirmation_policy
        try:
            validate_confirmation_policy(adapter.spec.checkpoint_policy, problem)
        except ValueError as exc:
            raise RecipeCompilationError(str(exc)) from exc
        self.workspace_root = scoped_workspace
        self.adapter = adapter
        self.problem = problem
        configured = problem.maximum_maturity_level if maximum_maturity_level is None else maximum_maturity_level
        self.maximum_maturity_level = MaturityLevel(configured)
        self.recipe_root = self.workspace_root / "recipes"
        try:
            workspace_descriptor = open_directory_nofollow(
                self.workspace_root,
                create=True,
                mode=stat.S_IRWXU,
            )
            try:
                metadata = os.fstat(workspace_descriptor)
                if (
                    not stat.S_ISDIR(metadata.st_mode)
                    or metadata.st_uid != os.geteuid()
                    or stat.S_IMODE(metadata.st_mode) & 0o022
                ):
                    raise OSError(
                        "recipe compiler workspace is not owner controlled"
                    )
                self._workspace_identity = (metadata.st_dev, metadata.st_ino)
            finally:
                os.close(workspace_descriptor)
        except OSError as exc:
            raise RecipeCompilationError(
                "could not authenticate the Discovery compilation workspace"
            ) from exc

    @staticmethod
    def _open_or_create_private_directory(
        parent_descriptor: int,
        name: str,
    ) -> int:
        """Open one owner-controlled child without following an alias."""
        if name in {"", ".", ".."} or "/" in name or "\x00" in name:
            raise OSError("recipe compiler directory name is unsafe")
        created = False
        try:
            os.mkdir(name, mode=stat.S_IRWXU, dir_fd=parent_descriptor)
            created = True
        except FileExistsError:
            pass
        if created:
            os.fsync(parent_descriptor)
        descriptor = os.open(
            name,
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            dir_fd=parent_descriptor,
        )
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or stat.S_IMODE(metadata.st_mode) & 0o022
        ):
            os.close(descriptor)
            raise OSError("recipe compiler directory is not owner controlled")
        return descriptor

    @contextmanager
    def _workspace_capability(self) -> Iterator[int]:
        """Retain and revalidate the workspace inode for one compile call."""
        try:
            descriptor = open_directory_nofollow(self.workspace_root)
        except OSError as exc:
            raise RecipeCompilationError(
                "Discovery compilation workspace is unavailable or unsafe"
            ) from exc
        metadata = os.fstat(descriptor)
        if (
            (metadata.st_dev, metadata.st_ino) != self._workspace_identity
            or metadata.st_uid != os.geteuid()
            or stat.S_IMODE(metadata.st_mode) & 0o022
        ):
            os.close(descriptor)
            raise RecipeCompilationError(
                "Discovery compilation workspace identity changed"
            )
        try:
            yield descriptor
        finally:
            os.close(descriptor)

    def _assert_workspace_path_identity(self, retained_descriptor: int) -> None:
        """Prove the public lexical workspace still names the retained inode."""
        verification_descriptor = -1
        try:
            verification_descriptor = open_directory_nofollow(self.workspace_root)
            retained = os.fstat(retained_descriptor)
            observed = os.fstat(verification_descriptor)
            if (
                (observed.st_dev, observed.st_ino) != self._workspace_identity
                or (retained.st_dev, retained.st_ino)
                != (observed.st_dev, observed.st_ino)
                or observed.st_uid != os.geteuid()
                or stat.S_IMODE(observed.st_mode) & 0o022
            ):
                raise RecipeCompilationError(
                    "Discovery compilation workspace identity changed"
                )
        except OSError as exc:
            raise RecipeCompilationError(
                "Discovery compilation workspace identity changed"
            ) from exc
        finally:
            if verification_descriptor >= 0:
                os.close(verification_descriptor)

    @contextmanager
    def _staging_directory(
        self,
        workspace_descriptor: int,
        *,
        parent_name: str,
        prefix: str,
    ) -> Iterator[_CompilerStagingDirectory]:
        """Create and clean a random stage relative to retained capabilities."""
        parent_descriptor = -1
        directory_descriptor = -1
        stage_name = ""
        stage: _CompilerStagingDirectory | None = None
        try:
            parent_descriptor = self._open_or_create_private_directory(
                workspace_descriptor, parent_name
            )
            for _ in range(128):
                candidate = f"{prefix}{secrets.token_hex(16)}"
                try:
                    os.mkdir(
                        candidate,
                        mode=stat.S_IRWXU,
                        dir_fd=parent_descriptor,
                    )
                except FileExistsError:
                    continue
                stage_name = candidate
                break
            if not stage_name:
                raise OSError("could not allocate a unique compiler staging directory")
            os.fsync(parent_descriptor)
            directory_descriptor = self._open_or_create_private_directory(
                parent_descriptor, stage_name
            )
            stage = _CompilerStagingDirectory(
                path=_descriptor_directory_alias(directory_descriptor),
                name=stage_name,
                parent_descriptor=parent_descriptor,
                directory_descriptor=directory_descriptor,
            )
            self._assert_workspace_path_identity(workspace_descriptor)
        except BaseException as exc:
            if directory_descriptor >= 0:
                os.close(directory_descriptor)
            if parent_descriptor >= 0:
                if stage_name:
                    shutil.rmtree(
                        stage_name,
                        ignore_errors=True,
                        dir_fd=parent_descriptor,
                    )
                os.close(parent_descriptor)
            if isinstance(exc, RecipeCompilationError):
                raise
            raise RecipeCompilationError(
                "could not create an isolated recipe staging directory"
            ) from exc
        try:
            assert stage is not None
            yield stage
        finally:
            if directory_descriptor >= 0:
                os.close(directory_descriptor)
            if parent_descriptor >= 0:
                if stage_name and stage is not None and not stage.published:
                    # Python's fd-relative rmtree implementation never follows
                    # a replacement symlink.  Cleanup therefore remains below
                    # the originally retained parent even if the public
                    # workspace pathname was renamed or replaced.
                    shutil.rmtree(
                        stage_name,
                        ignore_errors=True,
                        dir_fd=parent_descriptor,
                    )
                os.close(parent_descriptor)

    def compile(
        self,
        plan: ExperimentPlan,
        *,
        proposal: ResearchProposal | None = None,
        parent_bundles: Mapping[str, RecipeBundle] | None = None,
        _baseline_projection: bool = False,
    ) -> RecipeBundle:
        """Materialize an immutable recipe or return the identical prior bundle."""
        if not plan.recipe_search_space and not _baseline_projection:
            raise RecipeCompilationError(NON_BASELINE_SEARCH_SPACE_REQUIRED)
        if _baseline_projection and (
            proposal is not None
            or plan.proposal_id != "baseline-verification"
            or plan.implementation_kind != ImplementationKind.CONFIG_ONLY
        ):
            raise RecipeCompilationError(
                "the empty-search-space compiler exemption is restricted to the "
                "internal baseline verification projection"
            )
        self.problem.assert_executable()
        try:
            validate_problem_adapter_contract(self.problem, self.adapter)
        except AdapterError as exc:
            raise RecipeCompilationError(
                f"problem/trainer adapter contract mismatch: {exc}"
            ) from exc
        try:
            validate_implementation_mechanism(
                plan.implementation_kind,
                plan.maturity_level,
                source_patch_operations=plan.source_patch_operations,
                new_source_files=plan.new_source_files,
                test_additions=plan.test_additions,
                dependency_changes=plan.dependency_changes,
                parent_recipe_ids=plan.parent_recipe_ids,
                path="experiment_plan",
            )
        except ValueError as exc:
            raise RecipeCompilationError(str(exc)) from exc
        if plan.maturity_level > self.maximum_maturity_level:
            raise RecipeCompilationError(
                f"plan maturity level {int(plan.maturity_level)} exceeds permitted "
                f"level {int(self.maximum_maturity_level)}"
            )
        if proposal is not None:
            if proposal.proposal_id != plan.proposal_id:
                raise RecipeCompilationError("plan proposal_id does not match its proposal")
            if proposal.content_hash == "":
                raise RecipeCompilationError("proposal does not have a canonical content hash")
            if proposal.maturity_level != plan.maturity_level:
                raise RecipeCompilationError("plan changes the proposal maturity level")
            if proposal.implementation_kind != plan.implementation_kind:
                raise RecipeCompilationError("plan changes the proposal implementation kind")
            proposal_plan_fields = (
                ("configuration mutations", proposal.configuration_changes,
                 plan.configuration_mutations),
                ("source patch operations", proposal.source_changes,
                 plan.source_patch_operations),
                ("new source files", proposal.new_files, plan.new_source_files),
                ("dependency changes", proposal.dependency_changes,
                 plan.dependency_changes),
                ("test additions", proposal.test_additions, plan.test_additions),
                ("recipe search space", proposal.proposed_search_space,
                 plan.recipe_search_space),
                ("search parameter overrides", proposal.search_parameter_overrides,
                 plan.search_parameter_overrides),
                ("recipe parameter extensions", proposal.recipe_parameter_extensions,
                 plan.recipe_parameter_extensions),
                ("parent recipe IDs", proposal.parent_recipe_ids,
                 plan.parent_recipe_ids),
                ("checkpoint shape effect", proposal.checkpoint_shape_effect,
                 plan.checkpoint_shape_effect),
                ("resulting operational contract",
                 proposal.resulting_operational_contract,
                 plan.resulting_operational_contract),
            )
            changed = [
                name for name, proposal_value, plan_value in proposal_plan_fields
                if canonical_json(proposal_value) != canonical_json(plan_value)
            ]
            if changed:
                raise RecipeCompilationError(
                    "plan changes reviewed proposal field(s): " + ", ".join(changed)
                )
            proposal_surfaces = {
                _normalize_surface(surface) for surface in proposal.changed_surfaces
            }
            plan_surfaces = {
                _normalize_surface(surface) for surface in plan.changed_surfaces
            }
            if proposal_surfaces != plan_surfaces:
                raise RecipeCompilationError(
                    "plan changed_surfaces do not match the reviewed proposal"
                )

        # Authenticate every config/search path before it can influence
        # maturity, compatibility, or checkpoint identity.
        _, _, _, config_maturity, registered_plugins = _bind_config_surfaces(
            self.adapter, plan, problem=self.problem,
        )
        _authenticate_registered_plugins(self.adapter, registered_plugins)

        declared_revisions = [plan.base_source_revision, self.adapter.source_revision]
        if self.problem.repository is not None:
            declared_revisions.append(self.problem.repository.revision)
        if any(not _same_revision(declared_revisions[0], item) for item in declared_revisions[1:]):
            raise RecipeCompilationError(
                f"source revision disagreement: {declared_revisions}"
            )
        self.adapter.verify_source_revision()

        lineage = self._validate_parent_lineage(plan, proposal, parent_bundles)
        parent_levels = tuple(
            MaturityLevel(item["maturity_level"]) for item in lineage
        )
        try:
            operation_maturity = validate_implementation_mechanism(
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
        except ValueError as exc:
            raise RecipeCompilationError(str(exc)) from exc
        effective_maturity = max(operation_maturity, config_maturity)
        if plan.maturity_level < effective_maturity:
            raise RecipeCompilationError(
                f"plan maturity level {int(plan.maturity_level)} understates trusted "
                f"config/parent mechanisms; minimum is level {int(effective_maturity)}"
            )

        plan_hash = canonical_hash(plan)
        recipe_id = f"recipe-{plan_hash[:20]}"
        manifest = CompilationManifest(
            compiler_version=self.VERSION,
            recipe_id=recipe_id,
            plan_hash=plan_hash,
            problem_fingerprint=self.problem.canonical_fingerprint,
            adapter_fingerprint=self.adapter.spec.canonical_fingerprint,
            base_source_revision=plan.base_source_revision,
        )
        return self._compile_authenticated(
            plan,
            proposal=proposal,
            parent_bundles=parent_bundles,
            registered_plugins=registered_plugins,
            lineage=lineage,
            manifest=manifest,
        )

    def _compile_authenticated(
        self,
        plan: ExperimentPlan,
        *,
        proposal: ResearchProposal | None,
        parent_bundles: Mapping[str, RecipeBundle] | None,
        registered_plugins: Sequence[RegisteredRecipePlugin],
        lineage: Sequence[Mapping[str, Any]],
        manifest: CompilationManifest,
    ) -> RecipeBundle:
        """Compile while retaining workspace, staging, and publish capabilities."""
        recipe_id = manifest.recipe_id
        plan_hash = manifest.plan_hash
        destination = self.recipe_root / recipe_id
        manifest_path = destination / "compilation_manifest.json"
        bundle_path = destination / "recipe_bundle.json"
        with self._workspace_capability() as workspace_descriptor:
            try:
                recipe_root_descriptor = self._open_or_create_private_directory(
                    workspace_descriptor, "recipes"
                )
            except OSError as exc:
                raise RecipeCompilationError(
                    "recipe publication directory is unavailable or unsafe"
                ) from exc
            try:
                self._assert_workspace_path_identity(workspace_descriptor)
                try:
                    destination_metadata = os.stat(
                        recipe_id,
                        dir_fd=recipe_root_descriptor,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    destination_metadata = None
                if destination_metadata is not None:
                    if (
                        not stat.S_ISDIR(destination_metadata.st_mode)
                        or destination_metadata.st_uid != os.geteuid()
                        or stat.S_IMODE(destination_metadata.st_mode) & 0o022
                    ):
                        raise RecipeCompilationError(
                            "existing recipe publication is unsafe"
                        )
                    with self._staging_directory(
                        workspace_descriptor,
                        parent_name=".compile-validation",
                        prefix=f"{recipe_id}-",
                    ) as validation_stage:
                        self._assert_workspace_path_identity(workspace_descriptor)
                        bundle = self._load_existing(
                            manifest,
                            manifest_path,
                            bundle_path,
                            plan,
                            proposal=proposal,
                            lineage=lineage,
                            parent_bundles=parent_bundles,
                            registered_plugins=registered_plugins,
                            validation_staging=validation_stage.path,
                            workspace_descriptor=workspace_descriptor,
                        )
                        self._assert_workspace_path_identity(workspace_descriptor)
                    self._validate_proposal_resource_floor(bundle, proposal)
                    return bundle

                with self._staging_directory(
                    workspace_descriptor,
                    parent_name=".compile-staging",
                    prefix=f"{recipe_id}-",
                ) as stage:
                    staging = stage.path
                    self._assert_workspace_path_identity(workspace_descriptor)
                    bundle = self._compile_into(
                        staging, destination, recipe_id, plan, proposal
                    )
                    self._assert_workspace_path_identity(workspace_descriptor)
                    if lineage:
                        # Until the derived recipe is profiled, retain a
                        # conservative aggregate of every parent's requirement.
                        from tao_automl.discovery.compatibility import (
                            combine_resource_profiles,
                        )

                        parent_profile = combine_resource_profiles(
                            supplied.resource_profile
                            for supplied in (parent_bundles or {}).values()
                        )
                        bundle = replace(
                            bundle,
                            resource_profile=parent_profile.plus(
                                plan.expected_resource_changes
                            ),
                            content_hash="",
                        )
                    _write_json(
                        staging / "compilation_manifest.json", manifest.to_dict()
                    )
                    _write_json(staging / "experiment_plan.json", plan.to_dict())
                    _write_json(
                        staging / "research_proposal.json",
                        proposal.to_dict() if proposal is not None else None,
                    )
                    _write_json(
                        staging / "dependency_changes.json",
                        [item.to_dict() for item in plan.dependency_changes],
                    )
                    if lineage:
                        _write_json(staging / "parent_recipe_lineage.json", lineage)
                    control_record_paths = [
                        "research_proposal.json",
                        "dependency_changes.json",
                        "source_surface_bindings.json",
                        "config_field_bindings.json",
                        _resolved_config_relative_path(self.adapter),
                    ]
                    if registered_plugins:
                        control_record_paths.append(
                            "registered_plugin_bindings.json"
                        )
                    if lineage:
                        control_record_paths.append("parent_recipe_lineage.json")
                    control_hashes = {
                        relative_path: compiler_control_record_hash(
                            relative_path,
                            (staging / relative_path).read_bytes(),
                        )
                        for relative_path in control_record_paths
                    }
                    bundle = replace(
                        bundle,
                        experiment_plan_hash=plan_hash,
                        compilation_manifest_hash=canonical_hash(
                            manifest.to_dict()
                        ),
                        compiler_control_hashes=control_hashes,
                        content_hash="",
                    )
                    self._validate_proposal_resource_floor(bundle, proposal)
                    # Bundle paths name the final location even while its bytes
                    # are staged under a random private directory.
                    _write_json(staging / "recipe_bundle.json", bundle.to_dict())
                    try:
                        compiler_key = _compiler_authentication_key(
                            self.workspace_root,
                            create=True,
                            expected_root_identity=self._workspace_identity,
                            retained_root_descriptor=workspace_descriptor,
                        )
                    except OSError as exc:
                        raise RecipeCompilationError(
                            "recipe compiler authentication authority is unavailable"
                        ) from exc
                    receipt = _compiler_receipt_payload(bundle, manifest)
                    receipt["hmac_sha256"] = hmac.new(
                        compiler_key,
                        canonical_json(receipt).encode("utf-8"),
                        hashlib.sha256,
                    ).hexdigest()
                    _write_json(staging / "compilation_receipt.json", receipt)
                    self._assert_workspace_path_identity(workspace_descriptor)
                    os.replace(
                        stage.name,
                        recipe_id,
                        src_dir_fd=stage.parent_descriptor,
                        dst_dir_fd=recipe_root_descriptor,
                    )
                    stage.published = True
                    os.fsync(stage.parent_descriptor)
                    os.fsync(recipe_root_descriptor)
                    self._assert_workspace_path_identity(workspace_descriptor)
                    return bundle
            finally:
                os.close(recipe_root_descriptor)

    @staticmethod
    def _validate_proposal_resource_floor(
        bundle: RecipeBundle,
        proposal: ResearchProposal | None,
    ) -> None:
        """Reject a recipe whose compiled costs erase reviewed estimates."""
        if proposal is None:
            return
        shortfalls = resource_requirement_shortfalls(
            bundle.resource_profile,
            proposal.total_estimated_resource_requirements,
        )
        if shortfalls:
            raise RecipeCompilationError(
                "compiled resource profile understates proposal total training/"
                "inference estimate for field(s): "
                + ", ".join(sorted(shortfalls))
            )

    def compatibility_footprint(self, bundle: RecipeBundle) -> RecipeOperationFootprint:
        """Authenticate exact operations before relaxing a narrowly proved overlap.

        This read-only projection is not an LLM tag or a composition plan. The
        Search-only overlap excludes mutations. The separate scalar SET proof
        includes every affected mutation and search path; neither exception
        admits source/plugin/dependency or changed operational-contract overlap.
        """
        with self._workspace_capability() as descriptor:
            root = self.recipe_root / bundle.recipe_id
            if Path(bundle.output_root).parent != root or Path(bundle.isolated_source_path) != root / "source":
                raise RecipeCompilationError("compatibility recipe is outside its compiler workspace")
            try:
                stored = RecipeBundle.from_dict(json.loads(_read_compiler_control_file(root / "recipe_bundle.json")))
                plan = ExperimentPlan.from_dict(json.loads(_read_compiler_control_file(root / "experiment_plan.json")))
                manifest = CompilationManifest(**json.loads(_read_compiler_control_file(root / "compilation_manifest.json")))
                if any((
                    stored != bundle, bundle.experiment_plan_hash != canonical_hash(plan),
                    plan.recipe_search_space != bundle.recipe_search_space,
                    plan.parent_recipe_ids != bundle.parent_recipe_ids,
                    manifest.plan_hash != bundle.experiment_plan_hash,
                    manifest.compiler_version != self.VERSION,
                    manifest.recipe_id != bundle.recipe_id,
                    manifest.problem_fingerprint != self.problem.canonical_fingerprint,
                    manifest.adapter_fingerprint != self.adapter.spec.canonical_fingerprint,
                    manifest.base_source_revision != self.adapter.source_revision,
                    plan.base_source_revision != bundle.base_source_revision,
                    bundle.base_source_revision != manifest.base_source_revision,
                    bundle.compilation_manifest_hash != canonical_hash(manifest.to_dict()),
                )):
                    raise ValueError("recipe/plan/manifest identity differs")
                receipt = json.loads(_read_compiler_control_file(root / "compilation_receipt.json"))
                signature = receipt.pop("hmac_sha256")
                key = _compiler_authentication_key(
                    self.workspace_root, create=False, expected_root_identity=self._workspace_identity,
                    retained_root_descriptor=descriptor,
                )
                expected = hmac.new(key, canonical_json(receipt).encode(), hashlib.sha256).hexdigest()
                if (not isinstance(signature, str) or not hmac.compare_digest(signature, expected)
                        or receipt != _compiler_receipt_payload(bundle, manifest)):
                    raise ValueError("compiler receipt does not authenticate this footprint")
                controls = {}
                for name, content_hash in bundle.compiler_control_hashes.items():
                    raw = _read_compiler_control_file(root / name)
                    if compiler_control_record_hash(name, raw) != content_hash:
                        raise ValueError("compiler control record changed: " + name)
                    if name in {"source_surface_bindings.json", "config_field_bindings.json"}:
                        controls[name] = json.loads(raw)
                if compiled_source_identity(plan, Path(bundle.isolated_source_path)) != bundle.source_patch_plugin_hash:
                    raise ValueError("compiled source changed after footprint authentication")
                source = controls["source_surface_bindings.json"]["destinations"]
                config = controls["config_field_bindings.json"]
                expected_uses: dict[str, set[str]] = {}
                for mutation in plan.configuration_mutations:
                    expected_uses.setdefault(".".join(mutation.path), set()).add("configuration_mutation")
                for parameter in plan.recipe_search_space:
                    expected_uses.setdefault(parameter.name, set()).add("recipe_search_parameter")
                paths = config["paths"]
                if set(paths) != set(expected_uses) or any(
                    set(paths[name]["uses"]) != uses for name, uses in expected_uses.items()
                ):
                    raise ValueError("config operation footprint disagrees with authenticated plan")
                expected_source = {item.relative_path for item in (
                    *plan.source_patch_operations, *plan.new_source_files, *plan.test_additions,
                )}
                if set(source) != expected_source:
                    raise ValueError("source operation footprint disagrees with authenticated plan")
                source_blocked = {_normalize_surface(surface) for surfaces in source.values() for surface in surfaces}
                blocked = set(source_blocked)
                blocked.update(_normalize_surface(surface) for row in paths.values()
                               if "configuration_mutation" in row["uses"] for surface in row["changed_surfaces"])
                search_only = []
                scalar_sets = []
                globally_blocked = (
                    bool(plan.dependency_changes) or bool(config["registered_recipe_plugins"])
                    or (plan.resulting_operational_contract is not None
                        and plan.resulting_operational_contract != self.adapter.spec.operational_contract)
                )
                if not globally_blocked:
                    for surface in sorted(map(_normalize_surface, bundle.compatibility.changed_surfaces)):
                        if any(_surface_claim_covers({surface}, other) or _surface_claim_covers({other}, surface)
                               for other in blocked):
                            continue
                        names = tuple(sorted(name for name, row in paths.items()
                                             if surface in map(_normalize_surface, row["changed_surfaces"])
                                             and row["uses"] == ["recipe_search_parameter"]))
                        if names:
                            search_only.append((surface, names))
                    # A separate model operation may change the bundle's shape.
                    # Only this source-free config surface must preserve it;
                    # unknown whole-recipe claims still cannot gain an exception.
                    if bundle.checkpoint_shape_effect != CheckpointShapeEffect.UNKNOWN:
                        for surface in sorted(map(_normalize_surface, bundle.compatibility.changed_surfaces)):
                            def overlaps(other: str, selected: str = surface) -> bool:
                                return (_surface_claim_covers({selected}, other)
                                        or _surface_claim_covers({other}, selected))

                            if any(overlaps(other) for other in source_blocked):
                                continue
                            affected = {
                                name: row for name, row in paths.items()
                                if any(overlaps(_normalize_surface(other)) for other in row["changed_surfaces"])
                            }
                            mutations = tuple(item for item in plan.configuration_mutations
                                              if ".".join(item.path) in affected)
                            if (not mutations
                                    or len({item.path for item in mutations}) != len(mutations)
                                    or any(item.kind != ConfigMutationKind.SET
                                           or type(item.value) not in (bool, int, float, str) for item in mutations)
                                    or any(row["checkpoint_shape_effect"] != CheckpointShapeEffect.PRESERVES.value
                                           for row in affected.values())):
                                continue
                            names = tuple(sorted(name for name, row in affected.items()
                                                 if "recipe_search_parameter" in row["uses"]))
                            if any(item.condition or item.checkpoint_shape_effect != CheckpointShapeEffect.PRESERVES
                                   for item in plan.recipe_search_space if item.name in names):
                                continue
                            scalar_sets.append((surface, tuple(sorted(
                                (".".join(item.path), canonical_hash(item)) for item in mutations
                            )), names))
                self._assert_workspace_path_identity(descriptor)
                return RecipeOperationFootprint(
                    recipe_id=bundle.recipe_id, bundle_content_hash=bundle.content_hash,
                    experiment_plan_hash=bundle.experiment_plan_hash,
                    control_record_hashes=tuple(sorted(bundle.compiler_control_hashes.items())),
                    search_only_surfaces=tuple(search_only),
                    scalar_set_surfaces=tuple(scalar_sets),
                    composition_record_hashes=tuple(
                        (name, tuple(canonical_hash(item) for item in getattr(plan, name)))
                        for name in (
                            "configuration_mutations", "source_patch_operations", "new_source_files",
                            "dependency_changes", "test_additions", "recipe_search_space",
                        )
                    ) + (("operational_contract", (canonical_hash(
                        plan.resulting_operational_contract or self.adapter.spec.operational_contract
                    ),)),),
                    parent_recipe_ids=plan.parent_recipe_ids,
                )
            except (KeyError, OSError, UnicodeError, TypeError, ValueError) as exc:
                raise RecipeCompilationError(f"recipe compatibility footprint failed authentication: {exc}") from exc

    def _validate_parent_lineage(
        self,
        plan: ExperimentPlan,
        proposal: ResearchProposal | None,
        parent_bundles: Mapping[str, RecipeBundle] | None,
    ) -> list[dict[str, Any]]:
        """Prove that every derived recipe carries its declared parent behavior.

        Parent IDs alone are labels.  They are resolved to immutable bundles
        and typed plans, then every behavior-bearing operation and recipe-local
        search parameter from those plans must be present in the child plan,
        unless its exact parent hashes authorize a reviewed common narrowing.
        This applies equally to a single-parent refinement and a multi-parent
        composition, and deliberately rejects an LLM summary that omits or
        merely paraphrases a parent's implementation.
        """
        is_composition = plan.implementation_kind == ImplementationKind.COMPOSITION_OF_RECIPES
        if not plan.parent_recipe_ids:
            if parent_bundles:
                raise RecipeCompilationError(
                    "parent bundles were supplied to a recipe with no parent_recipe_ids"
                )
            return []
        if is_composition and len(plan.parent_recipe_ids) < 2:
            raise RecipeCompilationError("composition requires at least two parent recipes")
        if len(set(plan.parent_recipe_ids)) != len(plan.parent_recipe_ids):
            raise RecipeCompilationError("derived recipes require distinct parent recipe IDs")
        supplied = dict(parent_bundles or {})
        if set(supplied) != set(plan.parent_recipe_ids):
            raise RecipeCompilationError(
                "parent bundles must exactly match parent_recipe_ids"
            )

        fields = (
            "configuration_mutations",
            "source_patch_operations",
            "new_source_files",
            "dependency_changes",
            "test_additions",
            "recipe_parameter_extensions",
        )
        child_hashes = {
            name: {canonical_hash(item) for item in getattr(plan, name)}
            for name in fields
        }
        parent_mutations: dict[tuple[str, ...], tuple[str, str]] = {}
        child_contract = (
            plan.resulting_operational_contract
            if plan.resulting_operational_contract is not None
            else self.adapter.spec.operational_contract
        )

        def normalized_tokens(values: Sequence[str]) -> set[str]:
            return {" ".join(value.strip().casefold().split()) for value in values}

        lineage: list[dict[str, Any]] = []
        parent_spaces = {}
        for parent_id in plan.parent_recipe_ids:
            bundle = supplied[parent_id]
            if bundle.recipe_id != parent_id:
                raise RecipeCompilationError(
                    f"parent bundle key {parent_id!r} does not match its recipe ID"
                )
            bundle_root = Path(bundle.output_root).expanduser().resolve().parent
            expected_root = (self.recipe_root / parent_id).resolve()
            if bundle_root != expected_root:
                raise RecipeCompilationError(
                    f"parent recipe {parent_id!r} is outside this compiler workspace"
                )
            stored_bundle_path = bundle_root / "recipe_bundle.json"
            parent_plan_path = bundle_root / "experiment_plan.json"
            parent_proposal_path = bundle_root / "research_proposal.json"
            if (
                not stored_bundle_path.is_file()
                or not parent_plan_path.is_file()
                or not parent_proposal_path.is_file()
            ):
                raise RecipeCompilationError(
                    f"parent recipe {parent_id!r} lacks immutable bundle/plan/proposal records"
                )
            stored_bundle = RecipeBundle.from_dict(
                json.loads(stored_bundle_path.read_text(encoding="utf-8"))
            )
            if stored_bundle.to_dict() != bundle.to_dict():
                raise RecipeCompilationError(
                    f"parent recipe {parent_id!r} differs from its persisted bundle"
                )
            parent_plan = ExperimentPlan.from_dict(
                json.loads(parent_plan_path.read_text(encoding="utf-8"))
            )
            # A parameter hash supplied by a proposer is not authority. Bind
            # the exact parent plan and search space to its compiler signature
            # before using either as an override precondition.
            try:
                if bundle.experiment_plan_hash != canonical_hash(parent_plan):
                    raise ValueError("experiment plan identity changed")
                if parent_plan.recipe_search_space != bundle.recipe_search_space:
                    raise ValueError("bundle and plan search spaces disagree")
                manifest_payload = json.loads(_read_compiler_control_file(
                    bundle_root / "compilation_manifest.json"
                ))
                manifest = CompilationManifest(**manifest_payload)
                if manifest.compiler_version != self.VERSION:
                    raise ValueError("parent compiler version is obsolete")
                if bundle.compilation_manifest_hash != canonical_hash(manifest.to_dict()):
                    raise ValueError("compilation manifest identity changed")
                receipt = json.loads(_read_compiler_control_file(
                    bundle_root / "compilation_receipt.json"
                ))
                signature = receipt.pop("hmac_sha256")
                compiler_key = _compiler_authentication_key(
                    self.workspace_root, create=False,
                    expected_root_identity=self._workspace_identity,
                )
                expected_signature = hmac.new(
                    compiler_key, canonical_json(receipt).encode("utf-8"), hashlib.sha256
                ).hexdigest()
                if not isinstance(signature, str) or not hmac.compare_digest(signature, expected_signature):
                    raise ValueError("compiler signature does not authenticate")
                if receipt != _compiler_receipt_payload(bundle, manifest):
                    raise ValueError("compiler signature does not bind the parent bundle")
            except (KeyError, OSError, UnicodeError, TypeError, ValueError) as exc:
                raise RecipeCompilationError(
                    f"parent recipe {parent_id!r} has unauthenticated lineage: {exc}"
                ) from exc
            raw_parent_proposal = json.loads(
                parent_proposal_path.read_text(encoding="utf-8")
            )
            expected_proposal_hash = bundle.compiler_control_hashes.get(
                "research_proposal.json"
            )
            if (
                expected_proposal_hash is None
                or canonical_hash(raw_parent_proposal) != expected_proposal_hash
            ):
                raise RecipeCompilationError(
                    f"parent recipe {parent_id!r} proposal record is unauthenticated"
                )
            parent_proposal = (
                ResearchProposal.from_dict(raw_parent_proposal)
                if raw_parent_proposal is not None
                else None
            )
            if (
                parent_proposal is not None
                and parent_proposal.proposal_id != parent_plan.proposal_id
            ):
                raise RecipeCompilationError(
                    f"parent recipe {parent_id!r} proposal/plan lineage disagrees"
                )
            if not _same_revision(parent_plan.base_source_revision, plan.base_source_revision):
                raise RecipeCompilationError(
                    f"parent recipe {parent_id!r} uses a different base revision"
                )
            parent_spaces[parent_id] = parent_plan.recipe_search_space
            for mutation in parent_plan.configuration_mutations:
                mutation_hash = canonical_hash(mutation)
                prior = parent_mutations.get(tuple(mutation.path))
                if prior is not None and prior[0] != mutation_hash:
                    raise RecipeCompilationError(
                        "conflicting parent configuration mutations for "
                        f"{'.'.join(mutation.path)!r}: {prior[1]!r} and "
                        f"{parent_id!r}"
                    )
                # Multiple parents may carry the exact same immutable
                # mutation. Treat that operation as one semantic parent
                # requirement; the child need not repeat it.
                parent_mutations[tuple(mutation.path)] = (mutation_hash, parent_id)
            if (
                _SHAPE_EFFECT_RANK[plan.checkpoint_shape_effect]
                < _SHAPE_EFFECT_RANK[bundle.checkpoint_shape_effect]
            ):
                raise RecipeCompilationError(
                    f"derived recipe understates checkpoint shape effect from parent "
                    f"{parent_id!r}: {plan.checkpoint_shape_effect.value} < "
                    f"{bundle.checkpoint_shape_effect.value}"
                )
            if proposal is None and (
                bundle.compatibility.compatibility_tags
                or bundle.compatibility.incompatibility_tags
                or parent_proposal is not None
            ):
                raise RecipeCompilationError(
                    "derived recipes with parent compatibility metadata require an "
                    "authenticated ResearchProposal"
                )
            if proposal is not None:
                child_compatibility = normalized_tokens(proposal.compatibility_tags)
                child_incompatibility = normalized_tokens(proposal.incompatibility_tags)
                missing_compatibility = sorted(
                    normalized_tokens(bundle.compatibility.compatibility_tags)
                    - child_compatibility
                )
                missing_incompatibility = sorted(
                    normalized_tokens(bundle.compatibility.incompatibility_tags)
                    - child_incompatibility
                )
                if missing_compatibility or missing_incompatibility:
                    raise RecipeCompilationError(
                        f"derived recipe omits compatibility metadata from parent "
                        f"{parent_id!r}: compatibility_tags={missing_compatibility}, "
                        f"incompatibility_tags={missing_incompatibility}"
                    )
                if parent_proposal is not None:
                    parent_impact = " ".join(
                        parent_proposal.deployment_impact.strip().casefold().split()
                    )
                    child_impact = " ".join(
                        proposal.deployment_impact.strip().casefold().split()
                    )
                    if parent_impact not in child_impact:
                        raise RecipeCompilationError(
                            f"derived recipe omits deployment impact from parent "
                            f"{parent_id!r}"
                        )
            parent_contract = (
                parent_plan.resulting_operational_contract
                if parent_plan.resulting_operational_contract is not None
                else self.adapter.spec.operational_contract
            )
            parent_contract_values = {
                "solution_properties": parent_contract.solution_properties,
                "training_behaviors": parent_contract.training_behaviors,
                "deployment_properties": tuple(dict.fromkeys((
                    *parent_contract.deployment_properties,
                    *bundle.compatibility.deployment_properties,
                ))),
                "deployment_impacts": tuple(dict.fromkeys((
                    *parent_contract.deployment_impacts,
                    *bundle.compatibility.deployment_impacts,
                ))),
            }
            for contract_field, parent_values in parent_contract_values.items():
                missing_tokens = sorted(
                    normalized_tokens(parent_values)
                    - normalized_tokens(getattr(child_contract, contract_field))
                )
                if missing_tokens:
                    raise RecipeCompilationError(
                        f"derived recipe omits {contract_field} from parent "
                        f"{parent_id!r}: {missing_tokens}"
                    )
            for name in fields:
                missing = [
                    canonical_hash(item)
                    for item in getattr(parent_plan, name)
                    if canonical_hash(item) not in child_hashes[name]
                ]
                if missing:
                    raise RecipeCompilationError(
                        f"derived recipe omits {name} from parent {parent_id!r}: {missing}"
                    )
            missing_surfaces = set(parent_plan.changed_surfaces) - set(plan.changed_surfaces)
            if missing_surfaces:
                raise RecipeCompilationError(
                    f"derived recipe omits changed surfaces from parent {parent_id!r}: "
                    f"{sorted(missing_surfaces)}"
                )
            lineage.append({
                "recipe_id": parent_id,
                "recipe_content_hash": bundle.content_hash,
                "plan_hash": canonical_hash(parent_plan),
                "maturity_level": int(bundle.maturity_level),
            })
        try:
            overrides = validate_inherited_search_space(
                parent_spaces, plan.recipe_search_space, plan.search_parameter_overrides
            )
        except ValueError as exc:
            raise RecipeCompilationError(str(exc)) from exc
        # Receipt-authenticated control records retain both the exact replaced
        # parameter hashes and the reviewed replacement/evidence identity.
        # Empty overrides do not change legacy recipe control bytes.
        if overrides:
            for item in lineage:
                item["search_parameter_overrides"] = [
                    record for record in overrides
                    if item["recipe_id"] in record["parent_parameter_hashes"]
                ]
        return lineage

    def _compile_into(
        self,
        staging: Path,
        destination: Path,
        recipe_id: str,
        plan: ExperimentPlan,
        proposal: ResearchProposal | None,
    ) -> RecipeBundle:
        try:
            holdout = HoldoutBoundary.from_problem(self.problem, self.adapter)
        except IsolationError as exc:
            raise RecipeCompilationError(f"invalid holdout boundary: {exc}") from exc
        operation_paths = tuple(
            Path(operation.relative_path)
            for operation in (
                *plan.source_patch_operations,
                *plan.new_source_files,
                *plan.test_additions,
            )
        )
        harness_paths = {
            Path(path)
            for path in self.adapter.spec.trusted_feasibility_harness.files
        }
        protected_harness = sorted(
            str(path) for path in operation_paths if path in harness_paths
        )
        if protected_harness:
            raise RecipeCompilationError(
                "experiment plans cannot modify hash-pinned trusted feasibility "
                f"harness files: {protected_harness}"
            )
        exclusions = holdout.projection_exclusions()
        protected_inputs = sorted(
            str(path)
            for path in operation_paths
            for excluded in exclusions
            if path == excluded or path in excluded.parents or excluded in path.parents
        )
        if protected_inputs:
            raise RecipeCompilationError(
                "experiment plans cannot modify immutable dataset inputs: "
                f"{protected_inputs}"
            )

        # All recipes execute from a compiler-owned projection.  This is also
        # required for Level 0/1 recipes: mounting the user's original source
        # would expose relative holdouts and unrecorded aliases to the trainer.
        staged_source = staging / "source"
        installed_source = plan.base_source_revision.startswith("sha256:")
        _copy_source(
            self.adapter.source_root,
            staged_source,
            plan.base_source_revision,
            # An installed tree must first be copied in full so the exact
            # adapter manifest can be recomputed. Dataset paths are removed
            # immediately after that attestation and before any candidate
            # mutation or process is allowed to run.
            excluded_paths=() if installed_source else exclusions,
        )
        if installed_source:
            # Installed trees have no immutable object database.  Re-hash the
            # completed private projection before applying recipe mutations so
            # a concurrent source change cannot be mislabeled with the pinned
            # pre-copy identity.
            copied_adapter = self.adapter.clone_for_source(
                staged_source,
                source_revision=plan.base_source_revision,
            )
            copied_hash = copied_adapter.source_manifest_hash()
            expected_hash = plan.base_source_revision.removeprefix("sha256:")
            if copied_hash != expected_hash:
                raise RecipeCompilationError(
                    "installed source changed while its isolated projection was copied: "
                    f"expected {expected_hash}, found {copied_hash}"
                )
            _remove_source_exclusions(staged_source, exclusions)
        for operation in plan.source_patch_operations:
            _apply_patch(staged_source, operation)
        for operation in (*plan.new_source_files, *plan.test_additions):
            _write_new_file(staged_source, operation)
        _validate_extension_materialization(plan, staged_source)
        holdout.materialize_projection_mountpoints(staged_source)
        final_source = destination / "source"
        command_source = staged_source
        recipe_adapter = self.adapter.clone_for_source(
            command_source, source_revision=plan.base_source_revision,
        )
        bound_surfaces, source_surface_bindings = _bind_source_surfaces(
            recipe_adapter, plan,
        )
        (
            config_bound_surfaces,
            config_binding_record,
            config_path_effects,
            _,
            registered_plugins,
        ) = _bind_config_surfaces(recipe_adapter, plan, problem=self.problem)
        bound_surfaces = tuple(sorted(
            set(bound_surfaces) | set(config_bound_surfaces)
        ))
        _write_json(
            staging / "source_surface_bindings.json",
            {
                "changed_surfaces": list(bound_surfaces),
                "destinations": {
                    path: list(surfaces)
                    for path, surfaces in sorted(source_surface_bindings.items())
                },
            },
        )
        config_binding_record["changed_surfaces"] = list(bound_surfaces)
        _write_json(
            staging / "config_field_bindings.json", config_binding_record,
        )
        base_plugin_records = _authenticate_registered_plugins(
            self.adapter, registered_plugins
        )
        isolated_plugin_records = _authenticate_registered_plugins(
            recipe_adapter, registered_plugins
        )
        if isolated_plugin_records != base_plugin_records:
            raise RecipeCompilationError(
                "registered recipe plugin content changed in the isolated source projection"
            )
        if isolated_plugin_records:
            _write_json(
                staging / "registered_plugin_bindings.json",
                {"plugins": list(isolated_plugin_records)},
            )

        fingerprint_path = self.adapter.spec.checkpoint_policy.model_fingerprint_config_path
        immutable = tuple(dict.fromkeys(
            (*self.adapter.spec.immutable_config_fields,
             *self.problem.training_constraints.immutable_config_fields,
             *self.problem.evaluator.immutable_fields,
             *((fingerprint_path,) if fingerprint_path else ()))
        ))
        problem_overrides = (
            self.problem.base_configuration
            if isinstance(self.problem.base_configuration, Mapping)
            else None
        )
        base_config = recipe_adapter.resolve_base_config(problem_overrides)
        if plan.recipe_parameter_extensions:
            original_config = self.adapter.resolve_base_config(problem_overrides)
            base_config = _apply_recipe_extension_defaults(
                base_config, original_config, plan, immutable_paths=immutable,
            )
        if fingerprint_path:
            fingerprint_components = tuple(fingerprint_path.split("."))
            try:
                configured_fingerprint = _get_path(base_config, fingerprint_components)
            except RecipeCompilationError as exc:
                raise RecipeCompilationError(
                    "adapter-declared model fingerprint config path is absent: "
                    f"{fingerprint_path}"
                ) from exc
            if configured_fingerprint != self.adapter.spec.model_fingerprint:
                raise RecipeCompilationError(
                    "adapter model fingerprint disagrees with its declared config path: "
                    f"{fingerprint_path}"
                )
        resolved_config = apply_config_mutations(
            base_config,
            plan.configuration_mutations,
            immutable_paths=immutable,
        )
        for declaration in plan.recipe_parameter_extensions:
            validate_recipe_parameter_value(
                declaration.parameter,
                _get_path(resolved_config, tuple(declaration.parameter.name.split("."))),
            )
        for parameter in plan.recipe_search_space:
            if any(
                parameter.name == protected
                or parameter.name.startswith(protected + ".")
                or protected.startswith(parameter.name + ".")
                for protected in immutable
            ):
                raise RecipeCompilationError(
                    "recipe search space includes immutable configuration field "
                    f"{parameter.name!r}"
                )
        try:
            holdout.assert_protected_values_unchanged(base_config, resolved_config)
            protected_config_paths = tuple(
                ".".join(str(component) for component in path)
                for path in holdout.protected_config_paths(base_config)
                if all(isinstance(component, str) for component in path)
            )
            for parameter in plan.recipe_search_space:
                if any(
                    parameter.name == protected
                    or parameter.name.startswith(protected + ".")
                    or protected.startswith(parameter.name + ".")
                    for protected in protected_config_paths
                ):
                    raise IsolationError(
                        "recipe search space includes compiler-protected final-input "
                        f"field {parameter.name!r}"
                    )
            sanitized_base_config = holdout.redact_config(base_config)
            resolved_config = holdout.redact_config(resolved_config)
            holdout.assert_training_validation_values(sanitized_base_config, label="shared base configuration")
            holdout.assert_training_validation_values(resolved_config, label="compiled fit configuration")
        except IsolationError as exc:
            raise RecipeCompilationError(str(exc)) from exc
        config_format = _resolved_config_format(self.adapter)
        _write_config(
            staged_source / self.adapter.spec.base_config,
            sanitized_base_config,
            config_format,
        )
        holdout.assert_projection_excludes_datasets(staged_source)

        patch_hash = compiled_source_identity(plan, staged_source)
        dependency_identity = canonical_hash(plan.dependency_changes)
        model_semantics_changed = _changes_model_semantics(plan, bound_surfaces)
        aggregate_shape_effect = _aggregate_checkpoint_shape_effect(
            plan, tuple(config_path_effects.values())
        )
        dynamically_shaped_parameters = tuple(
            sorted(
                parameter.name
                for parameter in plan.recipe_search_space
                if _conservative_shape_effect([
                    parameter.checkpoint_shape_effect,
                    config_path_effects[parameter.name],
                ]) != CheckpointShapeEffect.PRESERVES
            )
        )
        if fingerprint_path and any(
            parameter.name == fingerprint_path for parameter in plan.recipe_search_space
        ):
            raise RecipeCompilationError(
                "trainer model fingerprint config path is compiler-owned and cannot be an "
                f"HPO parameter: {fingerprint_path}"
            )
        if (model_semantics_changed or dynamically_shaped_parameters) and not fingerprint_path:
            reasons = []
            if model_semantics_changed:
                reasons.append("the recipe changes model/checkpoint semantics")
            if dynamically_shaped_parameters:
                reasons.append(
                    "shape safety is not proven for search parameters "
                    f"{list(dynamically_shaped_parameters)}"
                )
            raise RecipeCompilationError(
                "; ".join(reasons)
                + "; trainer adapter must declare "
                "checkpoint_policy.model_fingerprint_config_path"
            )
        resulting_model_fingerprint = self.adapter.spec.model_fingerprint
        if model_semantics_changed or dynamically_shaped_parameters:
            resulting_model_fingerprint = canonical_hash({
                "kind": "discovery_resulting_model",
                "base_model_fingerprint": self.adapter.spec.model_fingerprint,
                "plan": plan,
                "compiled_source": patch_hash,
                "dynamic_checkpoint_shape_parameters": dynamically_shaped_parameters,
            })
        if fingerprint_path:
            resolved_config = _replace_existing_config_value(
                resolved_config,
                fingerprint_path,
                resulting_model_fingerprint,
            )
        recipe_adapter = recipe_adapter.clone_for_source(
            command_source,
            source_revision=plan.base_source_revision,
            model_fingerprint=resulting_model_fingerprint,
        )
        config_name = Path(_resolved_config_relative_path(self.adapter)).name
        _write_config(staging / "config" / config_name, resolved_config, config_format)
        final_output = destination / "outputs"
        _ensure_compiler_directory(staging / "outputs")

        staged_config = staging / "config" / config_name
        staged_output = staging / "outputs"
        train_command = recipe_adapter.build_training_command(
            config_path=staged_config,
            output_dir=staged_output,
        )
        # The checkpoint placeholder is a deterministic intention. Runtime
        # execution replaces it with a gate-validated actual checkpoint.
        evaluation_checkpoint = staged_output / "__SELECTED_CHECKPOINT__"
        evaluation_command = recipe_adapter.build_evaluation_command(
            config_path=staged_config,
            output_dir=staged_output,
            checkpoint=evaluation_checkpoint,
        )
        train_command = _relocate_invocation(train_command, staging, destination)
        evaluation_command = _relocate_invocation(evaluation_command, staging, destination)
        try:
            holdout.assert_no_final_tokens(
                train_command.to_dict(), label="compiled training command"
            )
            holdout.assert_training_validation_values(train_command.to_dict(), label="compiled training command")
            holdout.assert_no_final_tokens(
                evaluation_command.to_dict(), label="compiled evaluation command"
            )
        except IsolationError as exc:
            raise RecipeCompilationError(str(exc)) from exc
        estimated = recipe_adapter.estimate_resources(resolved_config)
        resource_profile = estimated.plus(plan.expected_resource_changes)

        # Compatibility identities describe the resulting artifact, not just
        # the base adapter.  A shape- or processor-changing plan receives an
        # identity tied to its immutable plan/source content.  Unchanged
        # recipes share the same deterministic base identity.
        base_checkpoint_shape = canonical_hash({
            "kind": "checkpoint_shape",
            "model_fingerprint": self.adapter.spec.model_fingerprint,
            "adapter_fingerprint": self.adapter.spec.canonical_fingerprint,
        })
        checkpoint_shape = base_checkpoint_shape
        if aggregate_shape_effect != CheckpointShapeEffect.PRESERVES:
            checkpoint_shape = canonical_hash({
                "base": base_checkpoint_shape,
                "effect": aggregate_shape_effect,
                "plan": plan,
                "compiled_source": patch_hash,
            })
        base_processor = canonical_hash({
            "kind": "processor",
            "adapter_fingerprint": self.adapter.spec.canonical_fingerprint,
        })
        processor = base_processor
        if _touches_surface(
            bound_surfaces,
            (
                "data", "data_loader", "data/loader", "augmentation",
                "processor", "preprocessor", "data/processor",
            ),
        ):
            processor = canonical_hash({
                "base": base_processor,
                "plan": plan,
                "compiled_source": patch_hash,
            })
        operational = (
            plan.resulting_operational_contract
            if plan.resulting_operational_contract is not None
            else self.adapter.spec.operational_contract
        )

        if proposal is not None:
            compatibility = CompatibilityMetadata(
                changed_surfaces=bound_surfaces,
                compatibility_tags=proposal.compatibility_tags,
                incompatibility_tags=proposal.incompatibility_tags,
                checkpoint_shape_fingerprint=checkpoint_shape,
                processor_fingerprint=processor,
                dependency_identity=dependency_identity,
                deployment_properties=operational.deployment_properties,
                deployment_impacts=operational.deployment_impacts,
            )
        else:
            compatibility = CompatibilityMetadata(
                changed_surfaces=bound_surfaces,
                checkpoint_shape_fingerprint=checkpoint_shape,
                processor_fingerprint=processor,
                dependency_identity=dependency_identity,
                deployment_properties=operational.deployment_properties,
                deployment_impacts=operational.deployment_impacts,
            )

        return RecipeBundle(
            recipe_id=recipe_id,
            parent_recipe_ids=plan.parent_recipe_ids,
            base_source_revision=plan.base_source_revision,
            resulting_model_fingerprint=resulting_model_fingerprint,
            checkpoint_shape_effect=aggregate_shape_effect,
            source_patch_plugin_hash=patch_hash,
            isolated_source_path=str(final_source),
            dependency_identity=dependency_identity,
            resolved_base_config=resolved_config,
            recipe_search_space=plan.recipe_search_space,
            training_command=train_command,
            evaluation_command=evaluation_command,
            dataset_contract=self.problem.dataset,
            scientific_qualification=self.problem.scientific_qualification,
            disabled_final_test_policy=(
                self.problem.final_test_policy if self.problem.final_test_policy.disabled else None
            ),
            evaluator_contract=self.problem.evaluator,
            resource_profile=resource_profile,
            checkpoint_policy=self.adapter.spec.checkpoint_policy,
            compatibility=compatibility,
            output_root=str(final_output),
            implementation_kind=plan.implementation_kind,
            maturity_level=plan.maturity_level,
        )

    def _load_existing(
        self,
        expected: CompilationManifest,
        manifest_path: Path,
        bundle_path: Path,
        plan: ExperimentPlan,
        *,
        proposal: ResearchProposal | None,
        lineage: Sequence[Mapping[str, Any]],
        parent_bundles: Mapping[str, RecipeBundle] | None,
        registered_plugins: Sequence[RegisteredRecipePlugin],
        validation_staging: Path,
        workspace_descriptor: int,
    ) -> RecipeBundle:
        try:
            actual = json.loads(_read_compiler_control_file(manifest_path))
            bundle = RecipeBundle.from_dict(json.loads(
                _read_compiler_control_file(bundle_path)
            ))
        except (OSError, UnicodeError, ValueError, TypeError) as exc:
            raise RecipeCompilationError(
                f"existing recipe bundle is invalid at {manifest_path.parent}: {exc}"
            ) from exc
        if actual != expected.to_dict():
            raise RecipeCompilationError(
                f"recipe ID collision or changed compilation input at {manifest_path.parent}"
            )
        if bundle.recipe_id != expected.recipe_id:
            raise RecipeCompilationError("existing bundle recipe ID does not match manifest")
        if bundle.compilation_manifest_hash != canonical_hash(actual):
            raise RecipeCompilationError(
                "existing bundle compilation manifest identity changed"
            )
        plan_path = manifest_path.parent / "experiment_plan.json"
        try:
            stored_plan = json.loads(_read_compiler_control_file(plan_path))
        except (OSError, UnicodeError, ValueError, TypeError) as exc:
            raise RecipeCompilationError(
                f"existing bundle experiment plan is missing or unsafe: {exc}"
            ) from exc
        if stored_plan != plan.to_dict():
            raise RecipeCompilationError("existing bundle experiment plan is missing or changed")
        if bundle.experiment_plan_hash != canonical_hash(plan):
            raise RecipeCompilationError(
                "existing bundle experiment plan identity changed"
            )
        receipt_path = manifest_path.parent / "compilation_receipt.json"
        try:
            receipt = json.loads(_read_compiler_control_file(receipt_path))
            if not isinstance(receipt, dict):
                raise ValueError("receipt is not an object")
            signature = receipt.pop("hmac_sha256")
            if (
                not isinstance(signature, str)
                or len(signature) != 64
                or any(character not in "0123456789abcdef" for character in signature)
            ):
                raise ValueError("receipt signature is malformed")
            compiler_key = _compiler_authentication_key(
                self.workspace_root,
                create=False,
                expected_root_identity=self._workspace_identity,
                retained_root_descriptor=workspace_descriptor,
            )
            expected_signature = hmac.new(
                compiler_key,
                canonical_json(receipt).encode("utf-8"),
                hashlib.sha256,
            ).hexdigest()
            if not hmac.compare_digest(signature, expected_signature):
                raise ValueError("receipt signature does not authenticate")
            expected_receipt = _compiler_receipt_payload(bundle, expected)
            if receipt != expected_receipt:
                raise ValueError("receipt does not bind the current bundle")
        except (KeyError, OSError, UnicodeError, ValueError, TypeError) as exc:
            raise RecipeCompilationError(
                f"existing recipe bundle has no valid compiler receipt: {exc}"
            ) from exc
        self._validate_existing_bundle_derivation(
            bundle,
            expected,
            plan,
            proposal=proposal,
            lineage=lineage,
            parent_bundles=parent_bundles,
            registered_plugins=registered_plugins,
            staging=validation_staging,
        )
        for relative_path, expected_hash in bundle.compiler_control_hashes.items():
            record_path = manifest_path.parent / relative_path
            try:
                raw_record = _read_compiler_control_file(record_path)
                actual_hash = compiler_control_record_hash(
                    relative_path, raw_record
                )
            except (OSError, UnicodeError, ValueError, TypeError) as exc:
                raise RecipeCompilationError(
                    f"compiler control record is invalid: {relative_path}: {exc}"
                ) from exc
            if actual_hash != expected_hash:
                raise RecipeCompilationError(
                    f"compiler control record identity changed: {relative_path}"
                )
        actual_source_identity = compiled_source_identity(
            plan, Path(bundle.isolated_source_path)
        )
        if actual_source_identity != bundle.source_patch_plugin_hash:
            raise RecipeCompilationError("materialized recipe source changed after compilation")
        return bundle

    def _validate_existing_bundle_derivation(
        self,
        bundle: RecipeBundle,
        manifest: CompilationManifest,
        plan: ExperimentPlan,
        *,
        proposal: ResearchProposal | None,
        lineage: Sequence[Mapping[str, Any]],
        parent_bundles: Mapping[str, RecipeBundle] | None,
        registered_plugins: Sequence[RegisteredRecipePlugin],
        staging: Path,
    ) -> None:
        """Rebuild every behavior-bearing field before reusing a cached recipe."""
        destination = self.recipe_root / manifest.recipe_id
        derived = self._compile_into(
            staging,
            destination,
            bundle.recipe_id,
            plan,
            proposal,
        )
        if lineage:
            from tao_automl.discovery.compatibility import combine_resource_profiles

            parent_profile = combine_resource_profiles(
                supplied.resource_profile
                for supplied in (parent_bundles or {}).values()
            )
            derived = replace(
                derived,
                resource_profile=parent_profile.plus(
                    plan.expected_resource_changes
                ),
                content_hash="",
            )
        behavior_fields = {
            item.name
            for item in fields(bundle)
            if item.name not in {
                "experiment_plan_hash",
                "compilation_manifest_hash",
                "compiler_control_hashes",
                "content_hash",
            }
        }
        changed_fields = sorted(
            field_name
            for field_name in behavior_fields
            if canonical_json(getattr(bundle, field_name))
            != canonical_json(getattr(derived, field_name))
        )
        if changed_fields:
            raise RecipeCompilationError(
                "existing recipe bundle differs from its deterministic plan "
                "derivation: "
                + ", ".join(changed_fields)
            )

        _write_json(
            staging / "research_proposal.json",
            proposal.to_dict() if proposal is not None else None,
        )
        _write_json(
            staging / "dependency_changes.json",
            [item.to_dict() for item in plan.dependency_changes],
        )
        if lineage:
            _write_json(staging / "parent_recipe_lineage.json", list(lineage))
        expected_paths = {
            "research_proposal.json",
            "dependency_changes.json",
            "source_surface_bindings.json",
            "config_field_bindings.json",
            _resolved_config_relative_path(self.adapter),
        }
        if registered_plugins:
            expected_paths.add("registered_plugin_bindings.json")
        if lineage:
            expected_paths.add("parent_recipe_lineage.json")
        if set(bundle.compiler_control_hashes) != expected_paths:
            raise RecipeCompilationError(
                "existing recipe compiler control-record set changed"
            )
        recipe_root = destination
        for relative_path in sorted(expected_paths):
            expected_bytes = (staging / relative_path).read_bytes()
            try:
                actual_bytes = _read_compiler_control_file(
                    recipe_root / relative_path
                )
            except OSError as exc:
                raise RecipeCompilationError(
                    "existing recipe compiler control record is unsafe: "
                    f"{relative_path}"
                ) from exc
            if actual_bytes != expected_bytes:
                raise RecipeCompilationError(
                    "existing recipe compiler control record differs from its "
                    f"deterministic derivation: {relative_path}"
                )

        if bundle.compilation_manifest_hash != canonical_hash(manifest.to_dict()):
            raise RecipeCompilationError(
                "existing recipe compilation manifest derivation changed"
            )


__all__ = [
    "CompilationManifest",
    "RecipeCompilationError",
    "RecipeCompiler",
    "apply_config_mutations",
    "compiler_control_record_hash",
    "compiled_source_identity",
]
