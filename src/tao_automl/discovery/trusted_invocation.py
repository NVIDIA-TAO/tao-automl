# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Immutable operator-owned preparation for one trusted feasibility invocation.

This module loads no plugins and grants no execution authority. An already
selected installed execution provider may supply a pinned, data-only preparer.
The stock runner still owns staging, deadlines, submission and reconciliation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
import math
from pathlib import Path
import re
from typing import Any, Mapping

from tao_automl.discovery.remote_runtime_worker import RuntimeAdmissionError, read_regular
from tao_automl.discovery.schema import RecipeBundle, TrustedFeasibilityHarnessSpec, canonical_hash, canonical_json


PROFILE = "fixed-checkpoint-resume-child-seals-v1"
LOCAL_PREPARATION_PROTOCOL = "authenticated-local-sandbox-v1"
CHECKPOINT_MODULE = "tao_sdk.platforms.slurm.same_userns_h2"
MAX_MANIFEST_BYTES = 1024 * 1024
_MAX_PREPARER_READ_ATTEMPTS = 3
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def exact_path(value: Any) -> Path:
    """Require a canonical absolute non-pseudo-filesystem logical path."""
    # Keep the complete lexical refusal boundary visible together.
    # pylint: disable=too-many-boolean-expressions
    if (type(value) is not str or not value.startswith("/") or value == "/"
            or value.startswith("//") or len(value) > 4096
            or str(Path(value)) != value or any(part in {".", ".."} for part in value.split("/"))
            or "\\" in value or any(ord(char) < 32 or ord(char) == 127 for char in value)):
        raise ValueError("trusted invocation requires a canonical absolute path")
    result = Path(value)
    if any(result.is_relative_to(root) for root in ("/proc", "/sys", "/dev")):
        raise ValueError("trusted invocation cannot use pseudo-filesystem controls")
    return result


def _digest(value: Any) -> None:
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        raise ValueError("trusted invocation requires an exact SHA-256")


def configuration_record(path: Path) -> dict[str, Any]:
    """Measure the exact bounded compiled configuration before preparation."""
    exact_path(str(path))
    if path.resolve(strict=True) != path:
        raise ValueError("trusted invocation configuration contains an alias")
    raw = read_regular(str(path), maximum=MAX_MANIFEST_BYTES, contents=True, require_readonly=False)
    if not raw:
        raise ValueError("trusted invocation configuration is empty")
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


@dataclass(frozen=True, slots=True)
class TrustedFeasibilityRoute:
    """The single optional route, independently fixed in operator options."""

    document: bytes

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "TrustedFeasibilityRoute":
        """Validate a finite route identity without importing its preparer."""
        row = json.loads(canonical_json(value))
        if (type(row) is not dict or set(row) != {
                "version", "profile", "preparer_identity_sha256", "preparer_source_sha256",
                "checkpoint_module_sha256"}
                or type(row["version"]) is not int or row["version"] != 1 or row["profile"] != PROFILE):
            raise ValueError("exact versioned trusted feasibility route required")
        _digest(row["preparer_identity_sha256"])
        _digest(row["checkpoint_module_sha256"])
        pins = row["preparer_source_sha256"]
        if type(pins) is not dict or not 1 <= len(pins) <= 32:
            raise ValueError("finite independently pinned preparer source closure required")
        for name, pin in pins.items():
            exact_path(name)
            _digest(pin)
        if any(Path(left) in Path(right).parents for left in pins for right in pins if left != right):
            raise ValueError("preparer file identities overlap")
        return cls(canonical_json(row).encode())

    def to_dict(self) -> dict[str, Any]:
        """Return detached route data; callers cannot mutate the frozen identity."""
        return json.loads(self.document)

    @property
    def fingerprint(self) -> str:
        """Identify the complete operator route."""
        return hashlib.sha256(self.document).hexdigest()

    def authenticate_preparer(self, preparer: Any) -> None:
        """Recheck supplied installed code without resolving or importing any name."""
        row = self.to_dict()
        method = getattr(preparer, "prepare", None)
        implementation = getattr(method, "__func__", None)
        code = getattr(implementation, "__code__", None)
        if (getattr(preparer, "identity", None) != row["preparer_identity_sha256"]
                or not callable(method) or getattr(method, "__self__", None) is not preparer
                or code is None or str(Path(code.co_filename).resolve()) not in row["preparer_source_sha256"]):
            raise ValueError("installed trusted preparer differs from operator route")
        remaining = 16 * MAX_MANIFEST_BYTES
        for name, pin in row["preparer_source_sha256"].items():
            path = Path(name)
            if path.resolve(strict=True) != path:
                raise ValueError("preparer source contains an alias")
            for attempt in range(_MAX_PREPARER_READ_ATTEMPTS):
                maximum = min(4 * MAX_MANIFEST_BYTES, remaining)
                if maximum <= 0:
                    raise ValueError("preparer authentication exhausted its byte envelope")
                try:
                    raw = read_regular(name, maximum=maximum, contents=True, require_readonly=False)
                except RuntimeAdmissionError as exc:
                    # A cold shared-filesystem read can refresh inode metadata.
                    # Discard that read and reopen; never accept its bytes or
                    # weaken read_regular's descriptor/path stability checks.
                    # Failed reads do not expose an actual count, so charge
                    # their complete byte limit against the same finite budget.
                    remaining -= maximum
                    if (str(exc) != "runtime bytes or descriptor identity changed"
                            or attempt + 1 == _MAX_PREPARER_READ_ATTEMPTS):
                        raise
                    logging.getLogger(__name__).warning(
                        "Pinned preparer read was unstable; re-authenticating %s (attempt %d/%d)",
                        name, attempt + 2, _MAX_PREPARER_READ_ATTEMPTS,
                    )
                    continue
                remaining -= len(raw)
                # A stable digest mismatch is not transient and is never retried.
                if hashlib.sha256(raw).hexdigest() != pin:
                    raise ValueError("installed preparer source differs from independent pins")
                break


@dataclass(frozen=True, slots=True)
class TrustedFeasibilityContext:
    """Exact gate-owned source, command and input identity; never a recipe grant."""

    document: bytes

    def __post_init__(self) -> None:
        """Reject malformed or noncanonical contexts even outside the normal gate factory."""
        # pylint: disable=too-many-boolean-expressions
        if type(self.document) is not bytes or not 1 <= len(self.document) <= 16 * MAX_MANIFEST_BYTES:
            raise ValueError("bounded immutable trusted invocation context required")
        row = json.loads(self.document)
        if (type(row) is not dict or set(row) != {
                "version", "bundle", "argv", "cwd", "environment", "configuration", "output_root",
                "trusted_harness", "trusted_files", "logical_attempt_id", "logical_deadline_epoch_seconds",
                "logical_time_limit_seconds"} or type(row["version"]) is not int or row["version"] != 1
                or canonical_json(row).encode() != self.document):
            raise ValueError("exact canonical trusted invocation context required")
        bundle = RecipeBundle.from_dict(row["bundle"])
        harness = TrustedFeasibilityHarnessSpec.from_dict(row["trusted_harness"])
        if bundle.to_dict() != row["bundle"] or harness.to_dict() != row["trusted_harness"]:
            raise ValueError("trusted invocation schema normalization differs")
        for path in (row["cwd"], row["output_root"], bundle.isolated_source_path):
            exact_path(path)
        if (type(row["argv"]) is not list or not 1 <= len(row["argv"]) <= 4096
                or any(type(token) is not str or "\0" in token or len(token) > 65536 for token in row["argv"])
                or not row["argv"][0] or type(row["environment"]) is not dict or len(row["environment"]) > 256
                or any(type(key) is not str or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,255}", key) is None
                       or type(value) is not str or "\0" in value or len(value) > 65536
                       for key, value in row["environment"].items())):
            raise ValueError("finite exact trusted command/environment required")
        config = row["configuration"]
        if (type(config) is not dict or set(config) != {"path", "sha256", "bytes"}
                or type(config["bytes"]) is not int or not 1 <= config["bytes"] <= MAX_MANIFEST_BYTES):
            raise ValueError("finite exact compiled configuration required")
        exact_path(config["path"])
        _digest(config["sha256"])
        if type(row["trusted_files"]) is not dict or set(row["trusted_files"]) != set(harness.files):
            raise ValueError("exact original trusted harness files required")
        for path in row["trusted_files"].values():
            exact_path(path)
        attempt = [row[key] for key in (
            "logical_attempt_id", "logical_deadline_epoch_seconds", "logical_time_limit_seconds")]
        if any(item is not None for item in attempt) and (
                type(attempt[0]) is not str or re.fullmatch(r"[A-Za-z0-9_.-]{1,256}", attempt[0]) is None
                or any(type(number) not in (int, float) or not math.isfinite(number) or number <= 0 for number in attempt[1:])):
            raise ValueError("complete original logical attempt required")

    @classmethod
    def create(cls, *, bundle: Any, argv: tuple[str, ...], cwd: Path,
               environment: Mapping[str, str], configuration_path: Path, output_root: Path,
               trusted_harness: Any, trusted_files: Mapping[str, Path]) -> "TrustedFeasibilityContext":
        """Capture the genuine base-adapter smoke invocation before scheduling."""
        row = {
            "version": 1, "bundle": bundle.to_dict(), "argv": list(argv), "cwd": str(cwd),
            "environment": dict(environment), "configuration": configuration_record(configuration_path),
            "output_root": str(output_root), "trusted_harness": trusted_harness.to_dict(),
            "trusted_files": {name: str(path) for name, path in trusted_files.items()},
            "logical_attempt_id": None, "logical_deadline_epoch_seconds": None,
            "logical_time_limit_seconds": None,
        }
        for path in (row["cwd"], row["output_root"], row["bundle"]["isolated_source_path"]):
            exact_path(path)
        return cls(canonical_json(row).encode())

    def to_dict(self) -> dict[str, Any]:
        """Return a detached snapshot for the trusted data-only preparer."""
        return json.loads(self.document)

    def with_command(self, argv: tuple[str, ...], environment: Mapping[str, str]) -> "TrustedFeasibilityContext":
        """Bind core-resolved dependency-runtime argv before manifest creation."""
        row = self.to_dict()
        row.update(argv=list(argv), environment=dict(environment))
        return type(self)(canonical_json(row).encode())

    def bind_attempt(self, attempt_id: str, duration: float, deadline: float) -> "TrustedFeasibilityContext":
        """Use the existing durable deadline; preparation cannot create a fresh one."""
        if (type(attempt_id) is not str or re.fullmatch(r"[A-Za-z0-9_.-]+", attempt_id) is None
                or any(type(number) not in (int, float) or not math.isfinite(number) or number <= 0
                       for number in (duration, deadline))):
            raise ValueError("existing finite logical attempt required")
        row = self.to_dict()
        if row["logical_attempt_id"] is not None:
            raise ValueError("trusted invocation is already bound")
        row.update(logical_attempt_id=attempt_id, logical_deadline_epoch_seconds=float(deadline),
                   logical_time_limit_seconds=float(duration))
        return type(self)(canonical_json(row).encode())

    @property
    def fingerprint(self) -> str:
        """Identify the exact command, source, controls and original deadline."""
        return hashlib.sha256(self.document).hexdigest()

    def authenticate_inputs(self) -> None:
        """Recheck exact local controls before and after data preparation."""
        row = self.to_dict()
        if configuration_record(Path(row["configuration"]["path"])) != row["configuration"]:
            raise ValueError("compiled configuration changed during preparation")
        files = row["trusted_harness"]["files"]
        if set(files) != set(row["trusted_files"]):
            raise ValueError("trusted harness source closure differs")
        for name, pin in files.items():
            path = exact_path(row["trusted_files"][name])
            if path.resolve(strict=True) != path or read_regular(
                    str(path), maximum=64 * MAX_MANIFEST_BYTES, require_readonly=False) != pin:
                raise ValueError("original trusted harness source changed")


def validate_manifest_bytes(raw: bytes, context: TrustedFeasibilityContext) -> dict[str, Any]:
    """Bind finite builder output to gate identity; the SDK independently validates its full grammar."""
    # pylint: disable=too-many-boolean-expressions
    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_MANIFEST_BYTES:
        raise ValueError("finite canonical manifest bytes required")
    value = json.loads(raw)
    row = context.to_dict()
    source = canonical_hash({"source_revision": row["bundle"]["base_source_revision"],
                             "recipe_content_hash": row["bundle"]["content_hash"]})
    fields = {"version", "profile", "work_directory", "source_identity", "recipe_content_hash",
              "configuration", "commands", "checkpoint", "maximum_log_bytes"}
    if type(value) is dict and "excluded_inputs" in value:
        fields.add("excluded_inputs")
    if (type(value) is not dict or set(value) != fields
            or canonical_json(value).encode() != raw or type(value["version"]) is not int
            or value["version"] != 1 or value["profile"] != PROFILE
            or value["source_identity"] != source
            or value["recipe_content_hash"] != row["bundle"]["content_hash"]
            or value["configuration"] != row["configuration"]
            or exact_path(value["work_directory"]).parent != exact_path(row["output_root"])
            or type(value["commands"]) is not dict or set(value["commands"]) != {"reference", "resume"}):
        raise ValueError("checkpoint manifest differs from exact trusted invocation")
    _validate_excluded_inputs(value, row)
    return value


def _validate_excluded_inputs(value: Mapping[str, Any], context: Mapping[str, Any]) -> None:
    """Check optional data-only narrowing; SDK still authenticates physical mounts/aliases."""
    excluded = value.get("excluded_inputs", [])
    if (type(excluded) is not list or len(excluded) > 64
            or any(type(item) is not str for item in excluded) or excluded != sorted(set(excluded))):
        raise ValueError("finite sorted unique whole-input exclusions required")
    roots = [exact_path(item) for item in excluded]
    if not roots:
        return  # Preserve absent/empty legacy bytes without adding or normalizing a field.

    def overlaps(left: Path, right: Path) -> bool:
        return left.is_relative_to(right) or right.is_relative_to(left)

    if any(overlaps(left, right) for index, left in enumerate(roots) for right in roots[index + 1:]):
        raise ValueError("excluded input roots overlap")
    protected = [context["configuration"]["path"], context["output_root"], value["work_directory"],
                 context["bundle"]["isolated_source_path"], *context["trusted_files"].values()]
    for command in [context["argv"], *value["commands"].values()]:
        if type(command) is not list or any(type(token) is not str for token in command):
            raise ValueError("bounded exact branch commands required")
        protected.extend(token for token in command if token.startswith("/"))
    if any(overlaps(root, exact_path(path)) for root in roots for path in protected):
        raise ValueError("exclusions cannot remove command, configuration, control or output")
    if any(root in variable for root in excluded for variable in context["environment"].values()):
        raise ValueError("trusted numerical environment references an excluded input")


@dataclass(frozen=True, slots=True)
class PreparedTrustedFeasibility:
    """Data prepared by this runner; it is not a runtime or scheduler admission."""

    context: TrustedFeasibilityContext
    route_sha256: str
    manifest_path: Path
    manifest: bytes
    namespace: Any

    def record(self) -> dict[str, Any]:
        """Return the immutable per-attempt durable preparation identity."""
        return {"version": 1, "route_sha256": self.route_sha256, "context": self.context.to_dict(),
                "context_sha256": self.context.fingerprint, "manifest_path": str(self.manifest_path),
                "manifest_sha256": hashlib.sha256(self.manifest).hexdigest(), "manifest_bytes": len(self.manifest),
                "namespace": self.namespace.declaration.to_dict(),
                "provider_binding": json.loads(self.namespace.binding_document)}


@dataclass(frozen=True, slots=True)
class PreparedLocalTrustedFeasibility:
    """Explicit local data preparation, never a remote namespace or role grant."""

    context: TrustedFeasibilityContext
    route_sha256: str
    manifest_path: Path
    manifest: bytes

    def __post_init__(self) -> None:
        """Require finite canonical data and an already bound original attempt."""
        if type(self.context) is not TrustedFeasibilityContext:
            raise ValueError("local preparation requires the genuine trusted context")
        if self.context.to_dict()["logical_attempt_id"] is None:
            raise ValueError("local preparation requires the original logical attempt")
        _digest(self.route_sha256)
        if not isinstance(self.manifest_path, Path):
            raise ValueError("local preparation requires an absolute manifest Path")
        exact_path(str(self.manifest_path))
        if type(self.manifest) is not bytes or not 1 <= len(self.manifest) <= MAX_MANIFEST_BYTES:
            raise ValueError("bounded immutable local manifest required")
        document = json.loads(self.manifest)
        if type(document) is not dict or canonical_json(document).encode() != self.manifest:
            raise ValueError("canonical local manifest object required")

    @property
    def namespace(self) -> None:
        """Declare no remote namespace; providers cannot substitute remote data."""
        return None

    def authenticate(self, context: TrustedFeasibilityContext) -> None:
        """Rejoin exact gate inputs, original attempt and immutable manifest bytes."""
        if type(context) is not TrustedFeasibilityContext:
            raise ValueError("genuine original local gate context required")
        row = self.context.to_dict()
        expected = context.bind_attempt(
            row["logical_attempt_id"], row["logical_time_limit_seconds"], row["logical_deadline_epoch_seconds"],
        )
        if expected.document != self.context.document:
            raise ValueError("local preparation differs from original gate command or inputs")
        self.context.authenticate_inputs()
        if self.manifest_path.resolve(strict=True) != self.manifest_path:
            raise ValueError("local preparation manifest contains an alias")
        actual = read_regular(
            str(self.manifest_path), maximum=MAX_MANIFEST_BYTES, contents=True, require_readonly=False,
        )
        if actual != self.manifest:
            raise ValueError("local preparation manifest bytes changed")

    def record(self) -> dict[str, Any]:
        """Return a distinct local preparation identity without remote assertions."""
        return {
            "version": 1, "local_preflight_protocol": LOCAL_PREPARATION_PROTOCOL,
            "route_sha256": self.route_sha256, "context": self.context.to_dict(),
            "context_sha256": self.context.fingerprint, "manifest_path": str(self.manifest_path),
            "manifest_sha256": hashlib.sha256(self.manifest).hexdigest(), "manifest_bytes": len(self.manifest),
            "namespace": None,
        }


@dataclass(frozen=True, slots=True)
class PreparedTrustedCommand:
    """Final sandbox argv paired with its immutable, explicitly selected preparation."""

    argv: tuple[str, ...]
    preparation: PreparedTrustedFeasibility | PreparedLocalTrustedFeasibility
