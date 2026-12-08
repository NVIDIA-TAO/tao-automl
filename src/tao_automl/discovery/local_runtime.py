# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit read-only local runtime coordinates, never remote or role authority.

The installed provider independently authenticates its complete image/runtime
origin. This finite projection pins that origin descriptor and exact interpreter
bytes; it does not replace complete-tree authentication or device/role admission.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import stat
from typing import Any, Mapping

from tao_automl.discovery.remote_runtime_worker import read_regular
from tao_automl.discovery.schema import canonical_json
from tao_automl.discovery.trusted_invocation import exact_path


PROFILE = "readonly-local-runtime-projection-v1"
_ALIASES = {"/bin": "usr/bin", "/sbin": "usr/sbin", "/lib": "usr/lib", "/lib64": "usr/lib64"}


def _pin(row: Any, *, maximum: int) -> None:
    # pylint: disable=too-many-boolean-expressions
    if (type(row) is not dict or set(row) != {"path", "sha256", "bytes"}
            or type(row["bytes"]) is not int or not 1 <= row["bytes"] <= maximum
            or type(row["sha256"]) is not str or len(row["sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in row["sha256"])):
        raise ValueError("exact finite local runtime file pin required")
    exact_path(row["path"])


@dataclass(frozen=True, slots=True)
class LocalRuntimeProjection:
    """Provider-owned immutable host-to-guest runtime data, with no execution grant."""

    document: bytes

    def __post_init__(self) -> None:
        """Reject unbounded, ambiguous, overlapping or pseudo-filesystem projections."""
        # pylint: disable=too-many-boolean-expressions
        if type(self.document) is not bytes or not 1 <= len(self.document) <= 256 * 1024:
            raise ValueError("finite immutable local runtime projection required")
        row = json.loads(self.document)
        if (type(row) is not dict or set(row) != {"version", "profile", "origin", "mounts", "executables", "aliases"}
                or type(row["version"]) is not int or row["version"] != 1 or row["profile"] != PROFILE
                or canonical_json(row).encode() != self.document):
            raise ValueError("canonical versioned local runtime projection required")
        _pin(row["origin"], maximum=1024 * 1024)
        mounts = row["mounts"]
        if type(mounts) is not dict or not 1 <= len(mounts) <= 128:
            raise ValueError("finite local runtime mount map required")
        for target, item in mounts.items():
            exact_path(target)
            if (type(item) is not dict or set(item) != {"source", "kind"}
                    or item["kind"] not in {"file", "directory"}):
                raise ValueError("exact local runtime source and kind required")
            exact_path(item["source"])
        targets = tuple(Path(name) for name in mounts)
        if any(left in right.parents for left in targets for right in targets if left != right):
            raise ValueError("overlapping local runtime targets are ambiguous")
        if mounts.get("/usr", {}).get("kind") != "directory":
            raise ValueError("explicit read-only image /usr is required")
        if type(row["aliases"]) is not dict or any(
                name not in _ALIASES or target != _ALIASES[name] for name, target in row["aliases"].items()):
            raise ValueError("only exact standard relative image aliases are accepted")
        for target in targets:
            if any(target == Path(alias) or Path(alias) in target.parents for alias in _ALIASES):
                raise ValueError("runtime mount cannot target a system alias")
        executables = row["executables"]
        if type(executables) is not dict or not 1 <= len(executables) <= 8:
            raise ValueError("finite exact local image interpreter map required")
        for target, item in executables.items():
            exact_path(target)
            _pin(item, maximum=128 * 1024 * 1024)
            if self.source_path(Path(target)) != Path(item["path"]):
                raise ValueError("image interpreter differs from its runtime projection")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "LocalRuntimeProjection":
        """Freeze explicitly supplied provider data without loading any code."""
        return cls(canonical_json(value).encode())

    def to_dict(self) -> dict[str, Any]:
        """Return detached projection data."""
        return json.loads(self.document)

    @property
    def fingerprint(self) -> str:
        """Bind the complete declared runtime projection."""
        return hashlib.sha256(self.document).hexdigest()

    def source_path(self, target: Path) -> Path:
        """Translate a declared guest coordinate, never falling back to the host."""
        exact_path(str(target))
        for name, item in self.to_dict()["mounts"].items():
            root = Path(name)
            if target == root:
                return Path(item["source"])
            if root in target.parents and item["kind"] == "directory":
                return Path(item["source"]) / target.relative_to(root)
        raise ValueError(f"guest runtime path has no explicit image source: {target}")

    def executable(self, target: str) -> Path:
        """Require the exact guest interpreter and pinned image bytes."""
        path = exact_path(target)
        row = self.to_dict()["executables"].get(str(path))
        if row is None:
            raise ValueError("local image executable was not independently declared")
        return path

    def path_kind(self, target: Path) -> str:
        """Inspect the mapped image object, never the guest coordinate on the host."""
        source = self.source_path(target)
        if source.resolve(strict=True) != source:
            raise ValueError("mapped image runtime coordinate contains an alias")
        mode = source.stat().st_mode
        if stat.S_ISDIR(mode):
            return "directory"
        if stat.S_ISREG(mode):
            return "file"
        raise ValueError("mapped image runtime object is not regular")

    def authenticate(self) -> tuple[tuple[Any, ...], ...]:
        """Recheck origin/interpreter bytes and stable exact mount source identities."""
        row = self.to_dict()
        for item in (row["origin"], *row["executables"].values()):
            read_regular(item["path"], maximum=128 * 1024 * 1024,
                         expected={"sha256": item["sha256"], "bytes": item["bytes"]},
                         require_readonly=False)
        identities = []
        for target, item in sorted(row["mounts"].items()):
            source = Path(item["source"])
            if self.path_kind(Path(target)) != item["kind"]:
                raise ValueError("local runtime source kind changed")
            metadata = source.stat()
            identities.append((target, item["source"], metadata.st_dev, metadata.st_ino,
                               metadata.st_mode, metadata.st_size, metadata.st_mtime_ns, metadata.st_ctime_ns))
        return tuple(identities)
