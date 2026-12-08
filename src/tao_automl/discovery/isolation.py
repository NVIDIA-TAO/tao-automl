# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Holdout redaction and empty-root command isolation for Discovery Mode.

Generated recipe code is adversarial from the controller's point of view.  A
path blacklist on the host filesystem is therefore insufficient: code can
enumerate aliases, parent workspaces, or historical outputs.  This module
constructs a Bubblewrap namespace from an empty root and allowlists only the
runtime, projected recipe source, visible dataset inputs, exact checkpoints,
and the current writable output.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from tao_automl.discovery.adapter import (
    AdapterError,
    DatasetInputArtifact,
    TrainerAdapter,
)
from tao_automl.discovery.schema import (
    DatasetSpec, ProblemSpec, SharedReferenceInput, SplitPurpose, TrainingValidationInput, canonical_hash,
)
from tao_automl.discovery.remote_namespace import DEVICE_BIND_SLOT, PreparedRemoteNamespace
from tao_automl.discovery.local_runtime import LocalRuntimeProjection
from tao_automl.discovery.local_inputs import LocalInputProjection
from tao_automl.discovery.secure_io import atomic_write_text, ensure_directory_nofollow


FINAL_INPUT_REDACTION = "__TAO_AUTOML_FINAL_INPUT_REDACTED__"


class IsolationError(RuntimeError):
    """A holdout boundary or process namespace could not be proven safe."""


def _lexical_absolute_path(value: str | Path, *, label: str) -> Path:
    """Return an absolute path without erasing symlink information."""
    try:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        return Path(os.path.abspath(path))
    except (OSError, TypeError, ValueError) as exc:
        raise IsolationError(
            f"{label} must be a valid filesystem path"
        ) from exc


def _first_symlink_component(path: Path) -> Path | None:
    """Return the first symlink in an absolute lexical path, if one exists."""
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        try:
            if current.is_symlink():
                return current
        except OSError as exc:
            raise IsolationError(
                f"cannot inspect Discovery workspace path component {current}: {exc}"
            ) from exc
    return None


def _paths_overlap(left: Path, right: Path) -> bool:
    """Return whether either path is equal to or contains the other."""
    return left == right or left in right.parents or right in left.parents


def _controlled_input_source(manifest, remote_namespace, local_inputs) -> Path:
    """Authenticate one declared input with exactly one explicit provider transport."""
    if local_inputs is not None:
        if type(local_inputs) is not LocalInputProjection or remote_namespace is not None:
            raise IsolationError("exact local input projection and remote namespace are mutually exclusive")
        return local_inputs.authenticate_input(manifest)
    if type(remote_namespace) is not PreparedRemoteNamespace:
        raise IsolationError("controlled input requires authenticated remote staging or a local projection")
    remote_namespace.authenticate_input(manifest)
    return Path(manifest.target_path)


def _decode_uri_component(value: str, *, label: str) -> str:
    """Strictly percent-decode one URI component used for trust decisions."""
    try:
        decoded = unquote(value, errors="strict")
    except UnicodeDecodeError as exc:
        raise IsolationError(f"{label} has invalid percent encoding") from exc
    if "\x00" in decoded:
        raise IsolationError(f"{label} must not contain a null byte")
    return decoded


def _local_split_location(value: str, *, source_root: Path) -> Path | None:
    """Resolve a local split location while ignoring explicit remote URIs."""
    # Decode an encoded scheme independently so path delimiters remain encoded
    # until after URI parsing.  This recognizes ``%66ile:`` without turning an
    # encoded ``#`` or ``?`` in the filesystem path into URI syntax.
    separator = value.find(":")
    candidate = value
    if separator > 0:
        raw_scheme = value[:separator]
        decoded_scheme = _decode_uri_component(
            raw_scheme, label="problem dataset split URI scheme"
        )
        if decoded_scheme != raw_scheme and re.fullmatch(
            r"[A-Za-z][A-Za-z0-9+.-]*", decoded_scheme
        ):
            candidate = decoded_scheme + value[separator:]
    try:
        parsed = urlsplit(candidate)
    except ValueError as exc:
        raise IsolationError(
            "problem dataset split location must be a valid path or URI"
        ) from exc
    scheme = _decode_uri_component(
        parsed.scheme, label="problem dataset split URI scheme"
    ).casefold()
    if scheme:
        if scheme != "file":
            return None
        authority = _decode_uri_component(
            parsed.netloc, label="problem dataset split URI authority"
        ).casefold()
        if authority not in {"", "localhost"}:
            return None
        raw_path = _decode_uri_component(
            parsed.path, label="problem dataset split URI path"
        )
    else:
        raw_path = value
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = source_root / path
    return _lexical_absolute_path(path, label="problem dataset split location")


def validate_discovery_workspace(
    workspace_root: str | Path,
    *,
    adapter: TrainerAdapter,
    problem: ProblemSpec | None = None,
) -> Path:
    """Authenticate a scoped workspace disjoint from source and dataset inputs.

    This check is read-only.  It is safe to invoke before constructing an
    evidence provider, execution provider, recipe compiler, controller state,
    or any directory below the requested workspace.
    """
    try:
        adapter.verify_source_revision()
    except AdapterError as exc:
        raise IsolationError(
            f"trainer source revision authentication failed: {exc}"
        ) from exc
    lexical = _lexical_absolute_path(
        workspace_root, label="Discovery workspace root"
    )
    symlink = _first_symlink_component(lexical)
    if symlink is not None:
        raise IsolationError(
            f"Discovery workspace path must not contain symlinks: {symlink}"
        )
    try:
        resolved = lexical.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise IsolationError(
            f"cannot resolve Discovery workspace root: {lexical}"
        ) from exc
    home = Path.home().expanduser().resolve()
    if Path("/") in (lexical, resolved):
        raise IsolationError(
            "Discovery workspace root must not be filesystem root"
        )
    if home in (lexical, resolved):
        raise IsolationError(
            "Discovery workspace root must not be the home directory"
        )
    if lexical.exists() and not lexical.is_dir():
        raise IsolationError("Discovery workspace root is not a directory")

    try:
        source = adapter.source_root.expanduser().resolve(strict=True)
    except (AttributeError, OSError, RuntimeError, TypeError) as exc:
        raise IsolationError(
            "trainer source root cannot be resolved for workspace validation"
        ) from exc
    workspace_identities = (lexical, resolved)
    if any(_paths_overlap(workspace, source) for workspace in workspace_identities):
        raise IsolationError(
            "Discovery workspace must be disjoint from the trainer source root"
        )

    try:
        split_inputs = adapter.dataset_split_inputs()
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise IsolationError(
            "dataset inputs cannot be resolved for workspace validation"
        ) from exc
    for split_name, artifacts in split_inputs.items():
        for artifact in artifacts:
            dataset_identities = _artifact_paths(artifact) if getattr(artifact, "remote_input", None) is not None else (
                _lexical_absolute_path(
                    artifact.lexical_path,
                    label=f"dataset split {split_name!r} lexical input",
                ),
                _lexical_absolute_path(
                    artifact.resolved_path,
                    label=f"dataset split {split_name!r} resolved input",
                ).resolve(strict=False),
            )
            if any(
                _paths_overlap(workspace, dataset)
                for workspace in workspace_identities
                for dataset in dataset_identities
            ):
                raise IsolationError(
                    "Discovery workspace must be disjoint from dataset split "
                    f"{split_name!r} inputs"
                )
    for reference in getattr(getattr(adapter, "spec", None), "shared_reference_inputs", ()):
        for path in (reference.input_manifest.source_path, reference.input_manifest.target_path):
            if any(_paths_overlap(workspace, Path(path)) for workspace in workspace_identities):
                raise IsolationError("Discovery workspace must be disjoint from shared reference inputs")
    dataset = getattr(problem, "dataset", None) if problem is not None else None
    for split in (() if dataset is None else dataset.splits):
        if split.location is None:
            continue
        location = _local_split_location(split.location, source_root=source)
        if location is None:
            continue
        try:
            location_identities = (location, location.resolve(strict=False))
        except (OSError, RuntimeError) as exc:
            raise IsolationError(
                f"cannot resolve problem dataset split {split.name!r} location"
            ) from exc
        if any(
            _paths_overlap(workspace, location)
            for workspace in workspace_identities
            for location in location_identities
        ):
            raise IsolationError(
                "Discovery workspace must be disjoint from problem dataset split "
                f"{split.name!r} location"
            )
    return resolved


def _path_contains(parent: Path, child: Path) -> bool:
    return child == parent or parent in child.parents


def _artifact_paths(artifact: DatasetInputArtifact) -> set[Path]:
    """Protect both observed local aliases and explicitly declared remote identities."""
    paths = {Path(artifact.lexical_path), Path(artifact.resolved_path)}
    if artifact.remote_input is not None:
        paths.add(Path(artifact.remote_input.source_path))
    return paths


def _reference_artifact(reference: SharedReferenceInput) -> DatasetInputArtifact:
    """Represent a separately declared reference without claiming local resolution."""
    item = reference.input_manifest
    return DatasetInputArtifact(item.target_path, item.target_path, item.target_path, item.kind, item)


def _artifacts_overlap(left: DatasetInputArtifact, right: DatasetInputArtifact) -> bool:
    left_paths = _artifact_paths(left)
    right_paths = _artifact_paths(right)
    for left_path in left_paths:
        for right_path in right_paths:
            if left_path == right_path:
                return True
            if left.kind == "directory" and _path_contains(left_path, right_path):
                return True
            if right.kind == "directory" and _path_contains(right_path, left_path):
                return True
    return False


def _string_contains_token(value: str, tokens: Sequence[str]) -> bool:
    return any(token and token in value for token in tokens)


def _walk_strings(value: Any, path: tuple[str | int, ...] = ()):
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _walk_strings(item, (*path, str(key)))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _walk_strings(item, (*path, index))
    elif isinstance(value, str):
        yield path, value


def _get_nested(value: Any, path: Sequence[str | int]) -> Any:
    current = value
    for component in path:
        if isinstance(component, int):
            if not isinstance(current, (tuple, list)) or component >= len(current):
                raise IsolationError("protected final-input config structure changed")
        elif not isinstance(current, Mapping) or component not in current:
            raise IsolationError("protected final-input config structure changed")
        current = current[component]
    return current


@dataclass(frozen=True)
class HoldoutBoundary:
    """Resolved split/input trust boundary derived only from operator contracts."""

    source_root: Path
    dataset: DatasetSpec
    final_split_names: tuple[str, ...]
    visible_split_names: tuple[str, ...]
    inputs: Mapping[str, tuple[DatasetInputArtifact, ...]]
    shared_references: tuple[SharedReferenceInput, ...] = ()
    training_validation_inputs: tuple[TrainingValidationInput, ...] = ()

    @classmethod
    def from_problem(
        cls, problem: ProblemSpec, adapter: TrainerAdapter,
    ) -> "HoldoutBoundary":
        """Build the boundary from an executable problem and pinned adapter."""
        if problem.dataset is None or problem.final_test_policy is None:
            raise IsolationError("holdout isolation requires dataset and final-test contracts")
        problem.assert_executable()
        dataset_names = tuple(split.name for split in problem.dataset.splits)
        adapter_names = tuple(adapter.spec.dataset_fingerprint_inputs)
        if set(dataset_names) != set(adapter_names):
            raise IsolationError(
                "adapter dataset inputs must exactly match the immutable split contract: "
                f"adapter={sorted(adapter_names)}, contract={sorted(dataset_names)}"
            )
        test_names = tuple(
            split.name for split in problem.dataset.splits if split.purpose.is_test
        )
        policy_names = tuple(problem.final_test_policy.split_names)
        if set(test_names) != set(policy_names):
            raise IsolationError(
                "every test-labelled split must be frozen by final_test_policy"
            )
        training_validation = adapter.spec.training_validation_inputs
        if training_validation:
            assert problem.validation_policy is not None
            approved = set(problem.validation_policy.exploration_split_names)
            purposes = {split.name: split.purpose for split in problem.dataset.splits}
            for item in training_validation:
                if item.evaluator_contract_sha256 != canonical_hash(problem.evaluator):
                    raise IsolationError("training validation evaluator differs from the immutable problem contract")
                if (not set(item.exploration_split_names) <= approved
                        or any(purposes.get(name) != SplitPurpose.EXPLORATION_VALIDATION
                               for name in item.exploration_split_names)):
                    raise IsolationError("training validation requires approved labelled exploration-validation splits")
        return cls._build(problem.dataset, test_names, adapter, training_validation=training_validation)

    @classmethod
    def from_dataset(
        cls, dataset: DatasetSpec, adapter: TrainerAdapter,
    ) -> "HoldoutBoundary":
        """Construct from a compiled bundle when no ProblemSpec was supplied."""
        if adapter.spec.training_validation_inputs:
            raise IsolationError("training validation requires an immutable problem and evaluator contract")
        dataset_names = tuple(split.name for split in dataset.splits)
        adapter_names = tuple(adapter.spec.dataset_fingerprint_inputs)
        if set(dataset_names) != set(adapter_names):
            raise IsolationError(
                "adapter dataset inputs must exactly match the recipe split contract"
            )
        test_names = tuple(split.name for split in dataset.splits if split.purpose.is_test)
        if not test_names:
            raise IsolationError("recipe dataset has no explicitly test-labelled split")
        return cls._build(dataset, test_names, adapter)

    @classmethod
    def _build(
        cls,
        dataset: DatasetSpec,
        test_names: tuple[str, ...],
        adapter: TrainerAdapter,
        *,
        training_validation: tuple[TrainingValidationInput, ...] = (),
    ) -> "HoldoutBoundary":
        visible_names = tuple(
            split.name for split in dataset.splits if not split.purpose.is_test
        )
        inputs = dict(adapter.dataset_split_inputs())
        references = adapter.spec.shared_reference_inputs
        purposes = {split.name: split.purpose for split in dataset.splits}
        for reference in references:
            if any(purposes.get(name) in {None, SplitPurpose.TRAIN} for name in reference.evaluation_split_names):
                raise IsolationError("shared references require explicitly named non-training evaluation splits")
        controlled = [item for rows in inputs.values() for item in rows]
        reference_artifacts = tuple(_reference_artifact(item) for item in references)
        for reference in reference_artifacts:
            if any(_artifacts_overlap(reference, item) for item in controlled):
                raise IsolationError("shared reference overlaps a controlled query or label input")
        for item in (*controlled, *reference_artifacts):
            if item.remote_input is not None:
                for path in _artifact_paths(item):
                    if any(_paths_overlap(path, Path(root)) for root in (
                            str(adapter.source_root.resolve()), *adapter.spec.runtime_roots)):
                        raise IsolationError("remote controlled input overlaps source or global runtime")
        for final_name in test_names:
            if not inputs.get(final_name):
                raise IsolationError(
                    f"final split {final_name!r} has no declared dataset input"
                )
        ordered_names = tuple(split.name for split in dataset.splits)
        for index, left_name in enumerate(ordered_names):
            for left_input in inputs[left_name]:
                if Path(left_input.resolved_path) == Path("/"):
                    raise IsolationError("the filesystem root cannot be a dataset input")
                for right_name in ordered_names[index + 1:]:
                    for right_input in inputs[right_name]:
                        if _artifacts_overlap(left_input, right_input):
                            raise IsolationError(
                                "dataset inputs for separately controlled splits overlap: "
                                f"{left_name!r} and {right_name!r}"
                            )
        return cls(
            source_root=adapter.source_root.resolve(),
            dataset=dataset,
            final_split_names=tuple(test_names),
            visible_split_names=visible_names,
            inputs=inputs,
            shared_references=references,
            training_validation_inputs=training_validation,
        )

    @property
    def sensitive_tokens(self) -> tuple[str, ...]:
        """Return path tokens that could reveal a frozen final input."""
        tokens = {
            token
            for split_name in self.final_split_names
            for artifact in self.inputs[split_name]
            for token in (artifact.declared_path, *(str(path) for path in _artifact_paths(artifact)))
            if token and token not in {".", "/"}
        }
        return tuple(sorted(tokens, key=lambda item: (-len(item), item)))

    def tokens_for_splits(self, split_names: Iterable[str]) -> tuple[str, ...]:
        """Return protected path tokens for an explicit subset of final splits."""
        selected = set(split_names)
        unknown = sorted(selected - set(self.final_split_names))
        if unknown:
            raise IsolationError(f"requested non-final split access: {unknown}")
        tokens = {
            token
            for split_name in selected
            for artifact in self.inputs[split_name]
            for token in (artifact.declared_path, *(str(path) for path in _artifact_paths(artifact)))
            if token and token not in {".", "/"}
        }
        return tuple(sorted(tokens, key=lambda item: (-len(item), item)))

    def protected_config_paths(self, config: Mapping[str, Any]) -> tuple[tuple[str | int, ...], ...]:
        """Locate config values that contain a protected final-input path."""
        if any(value == FINAL_INPUT_REDACTION for _, value in _walk_strings(config)):
            raise IsolationError("base config already contains the reserved final-input marker")
        return tuple(
            path
            for path, value in _walk_strings(config)
            if _string_contains_token(value, self.sensitive_tokens)
        )

    def redact_config(self, config: Mapping[str, Any]) -> dict[str, Any]:
        """Replace every value containing a final path with one fixed marker."""
        if any(value == FINAL_INPUT_REDACTION for _, value in _walk_strings(config)):
            raise IsolationError("untrusted config contains the reserved final-input marker")

        def redact(value: Any) -> Any:
            if isinstance(value, Mapping):
                return {str(key): redact(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return [redact(item) for item in value]
            if isinstance(value, str) and _string_contains_token(value, self.sensitive_tokens):
                return FINAL_INPUT_REDACTION
            return value

        result = redact(config)
        if not isinstance(result, dict):  # Defensive; public configs are mappings.
            raise IsolationError("trainer configuration must be an object")
        canonical_hash(result)
        return result

    def assert_protected_config(
        self,
        compiled_config: Mapping[str, Any],
        candidate_config: Mapping[str, Any],
    ) -> None:
        """Reject HPO/config attempts to replace compiler-owned redactions."""
        protected = tuple(
            path for path, value in _walk_strings(compiled_config)
            if value == FINAL_INPUT_REDACTION
        )
        for path in protected:
            if _get_nested(candidate_config, path) != FINAL_INPUT_REDACTION:
                raise IsolationError(
                    "candidate changed a compiler-protected final-input config field"
                )
        for _, value in _walk_strings(candidate_config):
            if value != FINAL_INPUT_REDACTION and _string_contains_token(
                value, self.sensitive_tokens
            ):
                raise IsolationError("candidate configuration exposes a final-input path")

    def assert_protected_values_unchanged(
        self,
        trusted_base_config: Mapping[str, Any],
        candidate_config: Mapping[str, Any],
    ) -> None:
        """Reject any mutation of values that refer to frozen final inputs."""
        for path in self.protected_config_paths(trusted_base_config):
            if _get_nested(trusted_base_config, path) != _get_nested(candidate_config, path):
                raise IsolationError(
                    "recipe changes a compiler-protected final-input config field"
                )

    def assert_no_final_tokens(self, value: Any, *, label: str) -> None:
        """Reject values that expose any final-input path token."""
        serialized = json.dumps(value, sort_keys=True, default=str)
        if _string_contains_token(serialized, self.sensitive_tokens):
            raise IsolationError(f"{label} exposes a declared final-input path")

    def assert_no_withheld_final_tokens(
        self,
        value: Any,
        *,
        allowed_final_splits: Iterable[str],
        label: str,
    ) -> None:
        """Reject values exposing final splits outside an explicit allowlist."""
        allowed = set(allowed_final_splits)
        unknown = sorted(allowed - set(self.final_split_names))
        if unknown:
            raise IsolationError(f"unknown allowed final splits: {unknown}")
        withheld = set(self.final_split_names) - allowed
        tokens = self.tokens_for_splits(withheld)
        serialized = json.dumps(value, sort_keys=True, default=str)
        if _string_contains_token(serialized, tokens):
            raise IsolationError(f"{label} exposes a withheld final-input path")

    def restore_selected_config(
        self,
        redacted_config: Mapping[str, Any],
        trusted_base_config: Mapping[str, Any],
        split_names: Iterable[str],
    ) -> dict[str, Any]:
        """Restore only selected final values from the trusted, pinned base config."""
        selected_tokens = self.tokens_for_splits(split_names)

        def restore(redacted: Any, trusted: Any) -> Any:
            if isinstance(redacted, Mapping):
                if not isinstance(trusted, Mapping):
                    raise IsolationError("trusted final config structure changed")
                return {
                    str(key): restore(item, trusted.get(key))
                    for key, item in redacted.items()
                }
            if isinstance(redacted, (tuple, list)):
                if not isinstance(trusted, (tuple, list)) or len(redacted) != len(trusted):
                    raise IsolationError("trusted final config sequence changed")
                return [restore(item, trusted[index]) for index, item in enumerate(redacted)]
            if redacted == FINAL_INPUT_REDACTION:
                if isinstance(trusted, str) and _string_contains_token(
                    trusted, selected_tokens
                ):
                    return trusted
                return FINAL_INPUT_REDACTION
            return redacted

        result = restore(redacted_config, trusted_base_config)
        if not isinstance(result, dict):
            raise IsolationError("restored trainer configuration must be an object")
        canonical_hash(result)
        return result

    def projection_exclusions(self) -> tuple[Path, ...]:
        """Relative dataset paths that must not enter a source projection."""
        excluded: set[Path] = set()
        for split_name in self.inputs:
            for artifact in self.inputs[split_name]:
                for candidate in (
                    Path(artifact.lexical_path), Path(artifact.resolved_path),
                ):
                    try:
                        relative = candidate.relative_to(self.source_root)
                    except ValueError:
                        continue
                    if not relative.parts or ".." in relative.parts:
                        raise IsolationError("dataset input encompasses trainer source")
                    excluded.add(relative)
        return tuple(sorted(excluded, key=lambda item: item.as_posix()))

    def materialize_projection_mountpoints(self, projected_source: Path) -> None:
        """Create content-free targets needed for later read-only bind mounts."""
        root = projected_source.resolve()
        by_relative: dict[Path, str] = {}
        for artifacts in self.inputs.values():
            for artifact in artifacts:
                declared = Path(artifact.declared_path).expanduser()
                if declared.is_absolute():
                    continue
                relative = declared
                prior = by_relative.get(relative)
                if prior is not None and prior != artifact.kind:
                    raise IsolationError(
                        f"dataset mountpoint has conflicting kinds: {relative}"
                    )
                by_relative[relative] = artifact.kind
        for relative, kind in sorted(by_relative.items(), key=lambda item: str(item[0])):
            target = root / relative
            ensure_directory_nofollow(target.parent)
            if kind == "directory":
                ensure_directory_nofollow(target)
            else:
                target.touch(exist_ok=False)

    def assert_projection_excludes_datasets(self, projected_source: Path) -> None:
        """Allow only empty bind targets, never dataset bytes, in a projection."""
        root = projected_source.resolve()
        expected: dict[Path, str] = {}
        for artifacts in self.inputs.values():
            for artifact in artifacts:
                declared = Path(artifact.declared_path).expanduser()
                if not declared.is_absolute():
                    expected[declared] = artifact.kind
        for relative, kind in expected.items():
            target = root / relative
            invalid = target.is_symlink() or not target.exists()
            if not invalid and kind == "file":
                invalid = not target.is_file() or target.stat().st_size != 0
            if not invalid and kind == "directory":
                invalid = not target.is_dir() or any(target.iterdir())
            if invalid:
                raise IsolationError(
                    "source projection dataset mountpoint is absent or contains data: "
                    f"{relative.as_posix()}"
                )

    def split_mounts(
        self,
        split_names: Iterable[str],
        projected_source: Path,
        *,
        source_overrides: Mapping[str, Sequence[Path]] | None = None,
        remote_namespace: PreparedRemoteNamespace | None = None,
        local_inputs: LocalInputProjection | None = None,
    ) -> tuple[tuple[Path, Path], ...]:
        """Return exact source/namespace targets for explicit dataset access.

        A trusted fold partitioner may replace every artifact of one logical
        split with a physically materialized subset.  The replacement keeps
        the trainer-visible target stable while making the full source split
        inaccessible to the process.
        """
        selected = tuple(dict.fromkeys(split_names))
        unknown = sorted(set(selected) - set(self.inputs))
        if unknown:
            raise IsolationError(f"dataset mounts requested for unknown splits: {unknown}")
        overrides = {} if source_overrides is None else dict(source_overrides)
        unknown_overrides = sorted(set(overrides) - set(selected))
        if unknown_overrides:
            raise IsolationError(
                "dataset source overrides require an accessible split: "
                f"{unknown_overrides}"
            )
        mounts: set[tuple[Path, Path]] = set()
        projected = projected_source.resolve()
        for split_name in selected:
            artifacts = self.inputs[split_name]
            replacements = overrides.get(split_name)
            if replacements is not None and len(replacements) != len(artifacts):
                raise IsolationError(
                    f"dataset source override count differs for split {split_name!r}"
                )
            for index, artifact in enumerate(artifacts):
                if artifact.remote_input is not None:
                    if replacements is not None or (local_inputs is None and type(remote_namespace) is not PreparedRemoteNamespace):
                        raise IsolationError("remote split requires authenticated provider staging without local overrides")
                    source = _controlled_input_source(artifact.remote_input, remote_namespace, local_inputs)
                elif replacements is None:
                    source = Path(artifact.resolved_path)
                else:
                    declared_source = Path(replacements[index]).expanduser()
                    if declared_source.is_symlink():
                        raise IsolationError("dataset source override cannot be a symlink")
                    source = declared_source.resolve(strict=True)
                    if artifact.kind == "file" and not source.is_file():
                        raise IsolationError(
                            f"dataset source override kind differs for split {split_name!r}"
                        )
                    if artifact.kind == "directory" and not source.is_dir():
                        raise IsolationError(
                            f"dataset source override kind differs for split {split_name!r}"
                        )
                    if source.is_dir() and any(path.is_symlink() for path in source.rglob("*")):
                        raise IsolationError(
                            "dataset source override directory cannot contain symlinks"
                        )
                declared = Path(artifact.declared_path).expanduser()
                if declared.is_absolute():
                    targets = {
                        Path(artifact.lexical_path), Path(artifact.resolved_path),
                    }
                else:
                    targets = {projected / declared}
                for target in targets:
                    mounts.add((source, target))
        return tuple(sorted(mounts, key=lambda item: (str(item[1]), str(item[0]))))

    def reference_mounts(
        self, evaluation_split: str | None, *, accessible_splits: Sequence[str],
        remote_namespace: PreparedRemoteNamespace | None,
        local_inputs: LocalInputProjection | None = None,
    ) -> tuple[tuple[Path, Path], ...]:
        """Admit explicitly shared unlabeled bytes only beside one standalone evaluation split."""
        if evaluation_split is None:
            return ()
        purposes = {split.name: split.purpose for split in self.dataset.splits}
        if (tuple(accessible_splits) != (evaluation_split,)
                or purposes.get(evaluation_split) in {None, SplitPurpose.TRAIN}):
            raise IsolationError("reference input access requires exactly one non-training evaluation split")
        mounts = []
        for reference in self.shared_references:
            if evaluation_split in reference.evaluation_split_names:
                source = _controlled_input_source(reference.input_manifest, remote_namespace, local_inputs)
                path = Path(reference.input_manifest.target_path)
                mounts.append((source, path))
        return tuple(sorted(mounts))

    @property
    def training_validation_split_names(self) -> tuple[str, ...]:
        """Return only exploration names admitted against the immutable problem policy."""
        selected = {name for item in self.training_validation_inputs for name in item.exploration_split_names}
        return tuple(split.name for split in self.dataset.splits if split.name in selected)

    def training_validation_mounts(
        self, fit_with_exploration_validation: bool, *, accessible_splits: Sequence[str],
        remote_namespace: PreparedRemoteNamespace | None,
        local_inputs: LocalInputProjection | None = None,
    ) -> tuple[tuple[Path, Path], ...]:
        """Admit the opt-in gallery only for an explicitly compiled exploration-validation fit."""
        if type(fit_with_exploration_validation) is not bool:
            raise IsolationError("training-validation fit intent must be an explicit boolean")
        if not fit_with_exploration_validation or not self.training_validation_inputs:
            return ()
        purposes = {split.name: split.purpose for split in self.dataset.splits}
        selected = set(self.training_validation_split_names)
        accessible = set(accessible_splits)
        if (not selected <= accessible or not any(purposes.get(name) == SplitPurpose.TRAIN for name in accessible)
                or any(purposes.get(name) != SplitPurpose.TRAIN and name not in selected for name in accessible)):
            raise IsolationError("training-validation fit requires only training and its approved exploration splits")
        if remote_namespace is None and local_inputs is None:
            raise IsolationError("training validation requires authenticated remote staging")
        reference_ids = {item.reference_id for item in self.training_validation_inputs}
        mounts = []
        for reference in self.shared_references:
            if reference.reference_id in reference_ids:
                source = _controlled_input_source(reference.input_manifest, remote_namespace, local_inputs)
                path = Path(reference.input_manifest.target_path)
                mounts.append((source, path))
        return tuple(sorted(mounts))

    def assert_training_validation_values(self, value: Any, *, label: str) -> None:
        """Refuse known withheld input identities transitively in an opted-in fit's values."""
        if not self.training_validation_inputs:
            return
        allowed = set(self.training_validation_split_names) | {
            split.name for split in self.dataset.splits if split.purpose == SplitPurpose.TRAIN}
        artifacts = [item for name, rows in self.inputs.items() if name not in allowed for item in rows]
        admitted_references = {item.reference_id for item in self.training_validation_inputs}
        artifacts.extend(_reference_artifact(item) for item in self.shared_references
                         if item.reference_id not in admitted_references)
        tokens = set()
        for item in artifacts:
            tokens.update((item.declared_path, *(str(path) for path in _artifact_paths(item))))
            if item.remote_input is not None:
                tokens.update(row.sha256 for row in item.remote_input.files.values())
                tokens.add(canonical_hash(item.remote_input))
        serialized = json.dumps(value, sort_keys=True, default=str)
        for _ in range(4):
            if _string_contains_token(serialized, tuple(tokens)):
                raise IsolationError(f"{label} exposes a withheld training-validation input identity")
            decoded = unquote(serialized)
            if decoded == serialized:
                break
            serialized = decoded

    @property
    def visible_dataset_fingerprint(self) -> str:
        """Return the fingerprint visible to every pre-final workflow stage."""
        return canonical_hash({
            "dataset_identity": self.dataset.identity,
            "dataset_revision": self.dataset.revision,
            "visible_splits": [
                split for split in self.dataset.splits if not split.purpose.is_test
            ],
        })


@dataclass(frozen=True)
class SandboxInvocation:
    """Exact isolated command and authenticated mount-policy description."""

    argv: tuple[str, ...]
    manifest: Mapping[str, Any]


_SYSTEM_ETC_PATHS = (
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/nsswitch.conf",
    "/etc/passwd",
    "/etc/group",
    "/etc/hosts",
    "/etc/resolv.conf",
    "/etc/localtime",
    "/etc/ssl/certs",
    "/etc/pki",
)

_SECRET_ENV_NAME = re.compile(
    r"(?:^|_)(?:API_?KEY|AUTH|BEARER|CREDENTIALS?|PASSWORD|PASSWD|PRIVATE_?KEY|"
    r"SECRET|SESSION|TOKEN)(?:_|$)",
    re.IGNORECASE,
)
_SECRET_ENV_VALUE = re.compile(
    r"(?:-----BEGIN [A-Z ]*PRIVATE KEY-----|\bBearer\s+[A-Za-z0-9._~+/=-]+|"
    r"\b(?:sk|gh[opusr])_[A-Za-z0-9_-]{12,}|\bAKIA[A-Z0-9]{16}\b|"
    r"[a-z][a-z0-9+.-]*://[^\s/:]+:[^\s/@]+@)",
    re.IGNORECASE,
)


def _resolve_executable(argv0: str, cwd: Path, environment: Mapping[str, str]) -> Path:
    token = Path(argv0).expanduser()
    if token.is_absolute():
        candidate = token
    elif len(token.parts) > 1:
        candidate = cwd / token
    else:
        found = shutil.which(argv0, path=environment.get("PATH"))
        if found is None:
            raise IsolationError(f"sandbox cannot resolve executable: {argv0!r}")
        candidate = Path(found)
    try:
        return candidate.resolve(strict=True)
    except OSError as exc:
        raise IsolationError(f"sandbox executable is unavailable: {candidate}") from exc


def _validate_environment(
    environment: Mapping[str, str], boundary: HoldoutBoundary,
) -> None:
    """Fail closed if an explicitly forwarded variable resembles a credential."""
    for raw_name, raw_value in environment.items():
        name, value = str(raw_name), str(raw_value)
        if not name or "\x00" in name or "=" in name:
            raise IsolationError("sandbox environment contains an invalid variable name")
        if _SECRET_ENV_NAME.search(name):
            raise IsolationError(
                f"sandbox environment variable name is secret-like: {name!r}"
            )
        if _SECRET_ENV_VALUE.search(value):
            raise IsolationError(
                f"sandbox environment variable value is credential-like: {name!r}"
            )
    boundary.assert_no_final_tokens(environment, label="sandbox environment")


def _mountpoint_directories(
    paths: Iterable[tuple[Path, bool]],
) -> tuple[Path, ...]:
    """Return deterministic namespace directories needed before empty-root binds."""
    result: set[Path] = set()
    reserved_symlinks = {Path("/bin"), Path("/sbin"), Path("/lib"), Path("/lib64")}
    for raw_path, is_directory in paths:
        path = raw_path
        if not path.is_absolute():
            raise IsolationError(f"sandbox mount destination is not absolute: {path}")
        current = path if is_directory else path.parent
        while current != Path("/"):
            if current not in reserved_symlinks:
                result.add(current)
            current = current.parent
    return tuple(sorted(result, key=lambda item: (len(item.parts), str(item))))


def _runtime_roots(
    executable: Path,
    boundary: HoldoutBoundary,
    declared_runtime_roots: Iterable[Path],
    remote_namespace: PreparedRemoteNamespace | None = None,
    local_runtime: LocalRuntimeProjection | None = None,
) -> tuple[Path, ...]:
    candidates: set[Path] = set()
    if local_runtime is not None:
        local_runtime.executable(str(executable))
    elif remote_namespace is not None:
        remote_namespace.executable(str(executable))
    elif executable.parent.name in {"bin", "Scripts"}:
        candidates.add(executable.parent.parent)
    elif not _path_contains(Path("/usr"), executable):
        candidates.add(executable)
    for path in declared_runtime_roots:
        try:
            if local_runtime is not None:
                local_runtime.path_kind(path)
                candidates.add(path)
                continue
            declared = None if remote_namespace is None else remote_namespace.runtime_root(path)
            candidates.add(declared if declared is not None else path.expanduser().resolve(strict=True))
        except OSError as exc:
            raise IsolationError(f"declared runtime root is unavailable: {path}") from exc
    safe: set[Path] = set()
    dataset_inputs = tuple(
        artifact
        for split_name in boundary.inputs
        for artifact in boundary.inputs[split_name]
    )
    for candidate in candidates:
        if candidate in {Path("/"), Path.home().resolve()}:
            raise IsolationError(f"runtime allowlist root is too broad: {candidate}")
        if _path_contains(candidate, boundary.source_root) or _path_contains(
            boundary.source_root, candidate
        ):
            raise IsolationError(
                f"runtime allowlist root overlaps the original trainer source: {candidate}"
            )
        for artifact in dataset_inputs:
            dataset_path = Path(artifact.resolved_path)
            if _path_contains(candidate, dataset_path) or _path_contains(
                dataset_path, candidate
            ):
                raise IsolationError(
                    "runtime allowlist root overlaps a controlled dataset input: "
                    f"{candidate}"
                )
        safe.add(candidate)
    return tuple(sorted(safe, key=str))


def _validate_local_runtime_mounts(
    runtime: LocalRuntimeProjection, boundary: HoldoutBoundary, *,
    projected: Path, runtime_roots: tuple[Path, ...], dynamic_paths: Iterable[Path],
) -> None:
    """Check both host origins and guest targets against data and dynamic mounts."""
    artifacts = (
        *(item for rows in boundary.inputs.values() for item in rows),
        *(_reference_artifact(item) for item in boundary.shared_references),
    )
    data_paths = {path for item in artifacts for path in _artifact_paths(item)}
    dynamic = (boundary.source_root, projected, *dynamic_paths)
    permitted = {Path("/usr"), *(Path(name) for name in _SYSTEM_ETC_PATHS), *runtime_roots}
    for target, item in runtime.to_dict()["mounts"].items():
        guest, source = Path(target), Path(item["source"])
        if guest not in permitted:
            raise IsolationError("local runtime target is not an explicit runtime or system root")
        if source in {Path("/"), Path.home().resolve()}:
            raise IsolationError("local runtime host source is too broad")
        for coordinate in (guest, source):
            if any(_paths_overlap(coordinate, path) for path in (*data_paths, *dynamic)):
                raise IsolationError("local runtime source or target overlaps data/source/output controls")


def _validate_local_input_mounts(projection, boundary, mounts, *, dynamic_paths):
    """Keep physical controlled bytes out of global/source/output mounts and other splits."""
    declared = {canonical_hash(item.remote_input): item.remote_input
                for rows in boundary.inputs.values() for item in rows if item.remote_input is not None}
    declared.update({canonical_hash(item.input_manifest): item.input_manifest for item in boundary.shared_references})
    selected_targets = {target for _, target in mounts}
    selected = []
    for fingerprint, row in projection.to_dict()["inputs"].items():
        item = declared.get(fingerprint)
        if item is None or item.to_dict() != row["manifest"]:
            raise IsolationError("local input projection contains a manifest outside the immutable adapter")
        source, target = projection.source_path(item), Path(item.target_path)
        if any(_paths_overlap(coordinate, other) for coordinate in (source, target) for other in dynamic_paths):
            raise IsolationError("local controlled input overlaps global runtime/source/output mounts")
        if target in selected_targets:
            if (source, target) not in mounts:
                raise IsolationError("local controlled input mounted from a different source")
            selected.append(item)
    return tuple(selected)


def build_empty_root_sandbox(
    argv: Sequence[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    boundary: HoldoutBoundary,
    projected_source: Path,
    writable_paths: Iterable[Path],
    read_only_paths: Iterable[Path] = (),
    trusted_files: Iterable[Path] = (),
    accessible_splits: Iterable[str] = (),
    reference_evaluation_split: str | None = None,
    trusted_feasibility_context: Any | None = None,
    fit_with_exploration_validation: bool = False,
    dataset_source_overrides: Mapping[str, Sequence[Path]] | None = None,
    declared_runtime_roots: Iterable[Path] = (),
    device_paths: Iterable[Path] = (),
    remote_namespace: PreparedRemoteNamespace | None = None,
    local_runtime: LocalRuntimeProjection | None = None,
    local_inputs: LocalInputProjection | None = None,
    remote_control_path: Path | None = None,
    recipe_identity: Mapping[str, Any] | None = None,
) -> SandboxInvocation:
    """Compile one shell-free invocation into an auditable empty-root namespace."""
    if not argv:
        raise IsolationError("sandbox command argv is empty")
    if local_inputs is not None and (type(local_inputs) is not LocalInputProjection or remote_namespace is not None):
        raise IsolationError("exact local input projection and remote namespace are mutually exclusive")
    local_before = None
    if local_runtime is not None:
        if type(local_runtime) is not LocalRuntimeProjection or remote_namespace is not None:
            raise IsolationError("exact local runtime and remote namespace are mutually exclusive")
        local_before = local_runtime.authenticate()
    if remote_namespace is not None:
        if type(remote_namespace) is not PreparedRemoteNamespace:
            raise IsolationError("remote preparation requires the typed provider-bound namespace")
        remote_namespace = remote_namespace._for_operation()
    if fit_with_exploration_validation:
        boundary.assert_training_validation_values({"argv": tuple(argv), "environment": environment},
                                                   label="fit invocation")
    bwrap = (
        shutil.which("bwrap") if remote_namespace is None
        else remote_namespace._declared("sandbox_launcher")
    )
    if bwrap is None:
        raise IsolationError("Bubblewrap is required for Discovery command isolation")
    projected = projected_source.expanduser().resolve(strict=True)
    boundary.assert_projection_excludes_datasets(projected)
    resolved_cwd = cwd.expanduser().resolve(strict=True)
    _validate_environment(environment, boundary)
    if remote_namespace is not None and type(remote_namespace) is not PreparedRemoteNamespace:
        raise IsolationError("remote preparation requires the typed provider-bound namespace")
    if local_runtime is not None:
        executable = local_runtime.executable(str(argv[0]))
    else:
        executable = (
            _resolve_executable(str(argv[0]), resolved_cwd, environment)
            if remote_namespace is None else remote_namespace.executable(str(argv[0]))
        )
    runtime_roots = _runtime_roots(
        executable, boundary, declared_runtime_roots, remote_namespace, local_runtime
    )

    accessible = tuple(dict.fromkeys(accessible_splits))
    if any(name not in boundary.inputs for name in accessible):
        raise IsolationError("sandbox access requested for an unknown dataset split")
    overrides = (
        {} if dataset_source_overrides is None
        else {name: tuple(paths) for name, paths in dataset_source_overrides.items()}
    )
    dataset_mounts = boundary.split_mounts(
        accessible, projected, source_overrides=overrides, remote_namespace=remote_namespace,
        local_inputs=local_inputs,
    )
    reference_mounts = boundary.reference_mounts(
        reference_evaluation_split, accessible_splits=accessible, remote_namespace=remote_namespace,
        local_inputs=local_inputs,
    )
    feasibility_reference_split = None
    if trusted_feasibility_context is not None:
        # This is permission for an authenticated operator parent, never the
        # candidate training command. Its source-pinned child launcher must
        # enforce the separately declared numerical-child exclusions.
        from .trusted_invocation import TrustedFeasibilityContext
        trusted_files = tuple(trusted_files)
        if type(trusted_feasibility_context) is not TrustedFeasibilityContext:
            raise IsolationError("typed trusted feasibility context required for reference inputs")
        trusted_feasibility_context.authenticate_inputs()
        context = trusted_feasibility_context.to_dict()
        selected = context["trusted_harness"].get("reference_evaluation_split")
        purposes = {item.name: item.purpose for item in boundary.dataset.splits}
        non_training = [name for name in accessible if purposes[name] != SplitPurpose.TRAIN]
        trusted_paths = {str(Path(path).resolve(strict=True)) for path in trusted_files}
        if (
            selected is None
            or non_training != [selected]
            or purposes[selected] != SplitPurpose.EXPLORATION_VALIDATION
            or selected not in boundary.visible_split_names
        ):
            raise IsolationError("trusted feasibility reference differs from its exact exploration-only parent")
        if (
            reference_evaluation_split is not None
            or fit_with_exploration_validation
        ):
            raise IsolationError("trusted feasibility reference differs from its exact exploration-only parent")
        if (
            context["argv"] != list(argv)
            or context["cwd"] != str(resolved_cwd)
            or context["bundle"]["isolated_source_path"] != str(projected)
        ):
            raise IsolationError("trusted feasibility reference differs from its exact exploration-only parent")
        if (
            not set(context["trusted_files"].values()) <= trusted_paths
            or not any(selected in item.evaluation_split_names for item in boundary.shared_references)
        ):
            raise IsolationError("trusted feasibility reference differs from its exact exploration-only parent")
        reference_mounts = boundary.reference_mounts(selected, accessible_splits=(selected,),
                                                     remote_namespace=remote_namespace, local_inputs=local_inputs)
        feasibility_reference_split = selected
    if fit_with_exploration_validation and reference_evaluation_split is not None:
        raise IsolationError("training validation and standalone reference evaluation are distinct intentions")
    training_validation_mounts = boundary.training_validation_mounts(
        fit_with_exploration_validation, accessible_splits=accessible, remote_namespace=remote_namespace,
        local_inputs=local_inputs,
    )
    reference_mounts = (*reference_mounts, *training_validation_mounts)
    dataset_mounts = (*dataset_mounts, *reference_mounts)

    writable = tuple(
        sorted({path.expanduser().resolve(strict=True) for path in writable_paths}, key=str)
    )
    if not writable:
        raise IsolationError("sandbox requires an explicit writable output")
    readonly = {
        path.expanduser().resolve(strict=True) for path in read_only_paths
    }
    trusted = {
        path.expanduser().resolve(strict=True) for path in trusted_files
    }
    devices = set(remote_namespace.devices(tuple(device_paths))) if remote_namespace is not None else {
        path.expanduser().resolve(strict=True) for path in device_paths}
    system_paths = (
        {raw: ("directory" if Path(raw).is_dir() else "file") for raw in _SYSTEM_ETC_PATHS if Path(raw).exists()}
        if remote_namespace is None else remote_namespace._declared("system_paths")
    )
    if local_runtime is not None:
        _validate_local_runtime_mounts(
            local_runtime, boundary, projected=projected, runtime_roots=runtime_roots,
            dynamic_paths=(*readonly, *trusted, *writable),
        )
        system_paths = {name: item["kind"] for name, item in local_runtime.to_dict()["mounts"].items()
                        if name in _SYSTEM_ETC_PATHS}
    selected_local_inputs = ()
    if local_inputs is not None:
        runtime_sources = () if local_runtime is None else tuple(
            Path(item["source"]) for item in local_runtime.to_dict()["mounts"].values())
        selected_local_inputs = _validate_local_input_mounts(
            local_inputs, boundary, dataset_mounts,
            dynamic_paths=(projected, boundary.source_root, *readonly, *trusted, *writable, *runtime_roots,
                           Path("/usr"), *(Path(raw) for raw in system_paths), *runtime_sources),
        )
    remote_manifest = None
    if remote_namespace is not None:
        if remote_control_path is None or not recipe_identity:
            raise IsolationError("remote command requires parent recipe and control identities")
        shared_inputs = (
            *((path, path) for path in runtime_roots
              if not path.is_relative_to("/usr") and not remote_namespace.system_bind(path, path)),
            (projected, projected), *dataset_mounts,
            *((path, path) for path in sorted(trusted | readonly, key=str)
              if not _path_contains(projected, path)),
            *((path, path) for path in sorted(readonly, key=str)),
        )
        argv, remote_files, remote_manifest = remote_namespace.prepare_command(
            (str(executable), *(str(item) for item in argv[1:])), cwd=resolved_cwd,
            control_path=remote_control_path, readonly_inputs=shared_inputs,
            recipe_identity=recipe_identity,
        )
        trusted.update(remote_files)
    inaccessible_inputs = tuple(
        artifact
        for split_name, artifacts in boundary.inputs.items()
        if split_name not in accessible or split_name in overrides
        for artifact in artifacts
    ) + tuple(_reference_artifact(item) for item in boundary.shared_references
              if Path(item.input_manifest.target_path) not in {target for _, target in reference_mounts})
    # ``/usr`` and the small libc/name-resolution allowlist below are always
    # visible.  Refuse a contract that places withheld data below one of those
    # paths instead of accidentally disclosing it through a runtime mount.
    always_visible = (Path("/usr"), *(Path(raw) for raw in system_paths))
    for mounted in always_visible:
        if remote_namespace is None and local_runtime is None and not mounted.exists():
            continue
        kind = "directory" if mounted.is_dir() else "file"
        synthetic = DatasetInputArtifact(
            declared_path=str(mounted), lexical_path=str(mounted),
            resolved_path=str(mounted), kind=kind,
        )
        for protected in inaccessible_inputs:
            if _artifacts_overlap(synthetic, protected):
                raise IsolationError(
                    "an always-visible system runtime path overlaps an inaccessible "
                    f"split input: {mounted}"
                )
    for mounted in (*readonly, *trusted, *writable, *runtime_roots):
        if mounted in {Path("/"), Path.home().resolve()}:
            raise IsolationError(f"sandbox mount is too broad: {mounted}")
        kind = "directory" if mounted.is_dir() else "file"
        synthetic = DatasetInputArtifact(
            declared_path=str(mounted), lexical_path=str(mounted),
            resolved_path=str(mounted), kind=kind,
        )
        remote_controlled = (
            *(item for rows in boundary.inputs.values() for item in rows if item.remote_input is not None),
            *(_reference_artifact(item) for item in boundary.shared_references),
        )
        if any(_paths_overlap(mounted, path) for item in remote_controlled for path in _artifact_paths(item)):
            raise IsolationError("remote controlled inputs require phase-specific dataset mounts, not global mounts")
        for protected in inaccessible_inputs:
            if _artifacts_overlap(synthetic, protected):
                raise IsolationError(
                    f"sandbox mount overlaps an inaccessible split input: {mounted}"
                )
    for source, _target in dataset_mounts:
        kind = "directory" if source.is_dir() else "file"
        synthetic = DatasetInputArtifact(
            declared_path=str(source), lexical_path=str(source),
            resolved_path=str(source), kind=kind,
        )
        for protected in inaccessible_inputs:
            if _artifacts_overlap(synthetic, protected):
                raise IsolationError(
                    "dataset partition mount overlaps an inaccessible source split: "
                    f"{source}"
                )
    if any(
        _path_contains(projected, output) or _path_contains(output, projected)
        for output in writable
    ):
        raise IsolationError("writable output overlaps the projected source")
    for path in (*readonly, *trusted):
        for output in writable:
            if _path_contains(path, output) or _path_contains(output, path):
                raise IsolationError("read-only sandbox input overlaps writable output")

    runtime_destinations = (
        tuple((path, local_runtime.path_kind(path) == "directory") for path in runtime_roots)
        if local_runtime is not None else tuple(
            (path, remote_namespace.runtime_path_is_directory(path)
             if remote_namespace is not None and str(path) in remote_namespace._declared("runtime_roots")
             else path.is_dir())
            for path in runtime_roots)
    )
    destination_paths: list[tuple[Path, bool]] = [
        (Path("/usr"), True),
        (Path("/etc"), True),
        (projected, True),
        *((target, (remote_namespace.external_directory(source) is not None)
           if remote_namespace is not None and remote_namespace.external_files(source) else source.is_dir())
          for source, target in dataset_mounts),
        *runtime_destinations,
        *((path, path.is_dir()) for path in trusted | readonly),
        *((path, True) for path in writable),
        *((Path(raw), kind == "directory") for raw, kind in system_paths.items()),
    ]
    if not any(_path_contains(root, resolved_cwd) for root in (
        projected, *runtime_roots, *writable,
    )):
        raise IsolationError("sandbox working directory is outside every allowlisted mount")
    namespace_directories = _mountpoint_directories(destination_paths)

    command: list[str] = [
        str(Path(bwrap).resolve(strict=True)) if remote_namespace is None else bwrap,
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--as-pid-1",
        "--unshare-net",
        "--tmpfs", "/",
        "--dir", "/usr",
        "--ro-bind", str(local_runtime.source_path(Path("/usr"))) if local_runtime is not None else "/usr", "/usr",
    ]
    for alias in ("/bin", "/sbin", "/lib", "/lib64"):
        if local_runtime is not None:
            target = local_runtime.to_dict()["aliases"].get(alias)
            if target is not None:
                command.extend(("--symlink", target, alias))
            continue
        if remote_namespace is not None:
            target = remote_namespace._declared("system_aliases").get(alias)
            if target is not None:
                command.extend(("--symlink", target, alias))
            continue
        host = Path(alias)
        if host.is_symlink():
            command.extend(("--symlink", os.readlink(host), alias))
        elif host.exists():
            command.extend(("--ro-bind", alias, alias))
    command.extend((
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/dev/shm",
        "--tmpfs", "/tmp",
    ))
    virtual_roots = {
        Path("/usr"), Path("/bin"), Path("/sbin"), Path("/lib"),
        Path("/lib64"), Path("/dev"), Path("/proc"), Path("/tmp"),
    }
    for path in namespace_directories:
        if path in virtual_roots or any(
            root in path.parents for root in (
                Path("/usr"), Path("/bin"), Path("/sbin"),
                Path("/lib"), Path("/lib64"), Path("/proc"),
            )
        ):
            continue
        command.extend(("--dir", str(path)))
    system_etc = []
    for raw in system_paths:
        source = str(local_runtime.source_path(Path(raw))) if local_runtime is not None else raw
        command.extend(("--ro-bind", source, raw))
        system_etc.append(raw)
    for path in runtime_roots:
        if _path_contains(Path("/usr"), path):
            continue
        source = str(local_runtime.source_path(path)) if local_runtime is not None else str(path)
        command.extend(("--ro-bind", source, str(path)))
    for path in sorted(devices, key=str):
        if path == Path("/dev") or Path("/dev") not in path.parents:
            raise IsolationError(f"device mount must be an exact path under /dev: {path}")
        command.extend(("--dev-bind", str(path), str(path)))
    if remote_namespace is not None and remote_namespace.dynamic_devices:
        command.append(DEVICE_BIND_SLOT)
    command.extend(("--ro-bind", str(projected), str(projected)))
    for source, target in dataset_mounts:
        command.extend(("--ro-bind", str(source), str(target)))
    for path in sorted(trusted | readonly, key=str):
        if _path_contains(projected, path):
            continue
        command.extend(("--ro-bind", str(path), str(path)))
    for path in writable:
        command.extend(("--bind", str(path), str(path)))
    # Re-overlay exact configs/checkpoints read-only after their output tree.
    for path in sorted(readonly, key=str):
        command.extend(("--ro-bind", str(path), str(path)))

    allowed_roots = (Path("/usr"), projected, *runtime_roots)

    def filtered_path(variable: str) -> str:
        retained = []
        for raw in environment.get(variable, "").split(os.pathsep):
            if not raw:
                continue
            candidate = Path(raw).expanduser()
            if not candidate.is_absolute():
                candidate = resolved_cwd / candidate
            if remote_namespace is not None or local_runtime is not None:
                # Preserve intended image-only search paths without treating
                # controller existence/aliases as evidence of remote content.
                if ".." in candidate.parts or str(candidate) != raw:
                    continue
                if local_runtime is not None:
                    try:
                        local_runtime.path_kind(candidate)
                    except (OSError, ValueError):
                        continue
                if any(_path_contains(root, candidate) for root in allowed_roots):
                    retained.append(str(candidate))
                continue
            try:
                resolved = candidate.resolve(strict=True)
            except OSError:
                continue
            if any(_path_contains(root, resolved) for root in allowed_roots):
                retained.append(str(resolved))
        return os.pathsep.join(dict.fromkeys(retained))

    child_environment = {
        str(key): str(value) for key, value in environment.items()
    }
    if remote_namespace is not None and remote_namespace.dynamic_devices:
        # The protected SDK allocation launcher inserts the unchanged actual
        # scheduler CUDA token beside its sole device slot. Controller-local
        # numbering must never override that independently admitted mapping.
        child_environment.pop("CUDA_VISIBLE_DEVICES", None)
    child_environment["PATH"] = filtered_path("PATH") or str(executable.parent)
    for variable in ("PYTHONPATH", "LD_LIBRARY_PATH"):
        filtered = filtered_path(variable)
        if filtered:
            child_environment[variable] = filtered
        else:
            child_environment.pop(variable, None)
    child_environment["HOME"] = "/tmp"
    child_environment["TMPDIR"] = "/tmp"
    child_environment["PYTHONDONTWRITEBYTECODE"] = "1"
    command.append("--clearenv")
    for key, value in sorted(child_environment.items()):
        command.extend(("--setenv", key, value))
    if local_runtime is not None or remote_namespace is not None and remote_namespace._declared("version") == 3:
        command.extend(("--cap-drop", "ALL", "--remount-ro", "/"))
    command.extend(("--chdir", str(resolved_cwd), "--"))
    command.extend((str(executable), *(str(item) for item in argv[1:])))

    manifest = {
        "isolation_version": 1,
        "root_mode": "empty_tmpfs",
        "network": "unshared",
        "pid_namespace": "unshared_command_as_pid_1",
        "projected_source": str(projected),
        "system_roots": ["/usr", *system_etc],
        "runtime_roots": [str(path) for path in runtime_roots],
        "namespace_directories": [str(path) for path in namespace_directories],
        "accessible_dataset_splits": list(accessible),
        "materialized_dataset_partition_splits": sorted(overrides),
        "withheld_dataset_splits": sorted(set(boundary.inputs) - set(accessible)),
        "dataset_mounts": [
            {"target": str(target)}
            for source, target in dataset_mounts
        ],
        "read_only_inputs": [str(path) for path in sorted(readonly, key=str)],
        "trusted_files": [str(path) for path in sorted(trusted, key=str)],
        "devices": [str(path) for path in sorted(devices, key=str)],
        "writable_outputs": [str(path) for path in writable],
        "command_executable": str(executable),
    }
    if remote_manifest is not None:
        manifest["remote_preparation"] = remote_manifest
    if local_runtime is not None:
        if local_runtime.authenticate() != local_before:
            raise IsolationError("local runtime source identity changed while constructing sandbox")
        manifest["local_runtime"] = {
            "profile": local_runtime.to_dict()["profile"], "projection_sha256": local_runtime.fingerprint,
            "origin": local_runtime.to_dict()["origin"], "mounts": local_runtime.to_dict()["mounts"],
            "executables": local_runtime.to_dict()["executables"], "aliases": local_runtime.to_dict()["aliases"],
        }
    if local_inputs is not None:
        for item in selected_local_inputs:
            local_inputs.authenticate_input(item)
        manifest["local_inputs"] = {"profile": local_inputs.to_dict()["profile"],
                                    "projection_sha256": local_inputs.fingerprint}
    if boundary.shared_references:
        manifest["shared_reference_evaluation_split"] = reference_evaluation_split
        manifest["shared_reference_ids"] = [item.reference_id for item in boundary.shared_references
                                            if reference_evaluation_split in item.evaluation_split_names]
    if feasibility_reference_split is not None:
        manifest["trusted_feasibility_reference_split"] = feasibility_reference_split
        manifest["trusted_feasibility_reference_ids"] = [item.reference_id for item in boundary.shared_references
                                                         if feasibility_reference_split in item.evaluation_split_names]
    if training_validation_mounts:
        manifest["training_validation"] = {
            "intent": "fit_with_exploration_validation",
            "exploration_split_names": list(boundary.training_validation_split_names),
            "inputs": [item.to_dict() for item in boundary.training_validation_inputs],
        }
    manifest["manifest_hash"] = canonical_hash(manifest)
    return SandboxInvocation(tuple(command), manifest)


def write_sandbox_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    """Atomically persist a deterministic sandbox audit manifest."""
    payload = json.dumps(dict(manifest), indent=2, sort_keys=True, allow_nan=False) + "\n"
    atomic_write_text(path, payload)


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of one regular file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "FINAL_INPUT_REDACTION",
    "HoldoutBoundary",
    "IsolationError",
    "SandboxInvocation",
    "build_empty_root_sandbox",
    "file_sha256",
    "validate_discovery_workspace",
    "write_sandbox_manifest",
]
