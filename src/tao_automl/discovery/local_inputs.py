# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed local copies of exact controlled input manifests, never phase authority."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping

from tao_automl.discovery.local_runtime import _pin
from tao_automl.discovery.remote_runtime_worker import read_regular
from tao_automl.discovery.schema import RemoteInputManifest, canonical_hash, canonical_json
from tao_automl.discovery.trusted_invocation import exact_path


PROFILE = "readonly-local-input-projection-v1"


def _identity(path: Path) -> tuple[Any, ...]:
    """Reject aliases and capture security/content metadata without following links."""
    if path.resolve(strict=True) != path:
        raise ValueError("local controlled input contains a path alias")
    row = path.lstat()
    if not stat.S_ISDIR(row.st_mode) and not (stat.S_ISREG(row.st_mode) and row.st_nlink == 1):
        raise ValueError("local controlled inputs require directories and single-link regular files")
    return (str(path), row.st_dev, row.st_ino, row.st_mode, row.st_nlink,
            row.st_size, row.st_mtime_ns, row.st_ctime_ns, row.st_uid, row.st_gid)


@dataclass(frozen=True, slots=True)
class LocalInputProjection:
    """Provider-owned immutable physical input coordinates with exact byte inventories."""

    document: bytes

    def __post_init__(self) -> None:
        """Validate finite canonical declarations without importing code or reading dataset bytes."""
        # pylint: disable=too-many-boolean-expressions
        if type(self.document) is not bytes or not 1 <= len(self.document) <= 32 * 1024**2:
            raise ValueError("finite immutable local input projection required")
        value = json.loads(self.document)
        if (type(value) is not dict or set(value) != {"version", "profile", "origin", "inputs"}
                or type(value["version"]) is not int or value["version"] != 1
                or value["profile"] != PROFILE or canonical_json(value).encode() != self.document):
            raise ValueError("canonical versioned local input projection required")
        _pin(value["origin"], maximum=1024**2)
        entries = value["inputs"]
        if type(entries) is not dict or not 1 <= len(entries) <= 1024:
            raise ValueError("finite exact local controlled input map required")
        roots, targets = [], []
        for fingerprint, row in entries.items():
            if type(row) is not dict or set(row) != {"manifest", "source"}:
                raise ValueError("exact local input manifest and source required")
            manifest = RemoteInputManifest.from_dict(row["manifest"])
            if fingerprint != canonical_hash(manifest) or manifest.to_dict() != row["manifest"]:
                raise ValueError("local input manifest identity differs")
            # Preserve all manifest shape/size and scoped source-path rules.
            replace(manifest, source_path=row["source"])
            exact_path(row["source"])
            roots.append(Path(row["source"]))
            targets.append(Path(manifest.target_path))
        for paths in (roots, targets):
            if len(set(paths)) != len(paths) or any(
                    left in right.parents for left in paths for right in paths if left != right):
                raise ValueError("local controlled input roots must be distinct and disjoint")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "LocalInputProjection":
        """Freeze provider data; no backend, device or split permission is created."""
        return cls(canonical_json(value).encode())

    def to_dict(self) -> dict[str, Any]:
        """Return detached declaration data for the trusted parent only."""
        return json.loads(self.document)

    @property
    def fingerprint(self) -> str:
        """Bind the entire immutable projection without exposing its inventories."""
        return hashlib.sha256(self.document).hexdigest()

    def source_path(self, manifest: RemoteInputManifest) -> Path:
        """Resolve only an exact adapter-bound declaration, never an inferred host path."""
        if type(manifest) is not RemoteInputManifest:
            raise ValueError("exact typed controlled input manifest required")
        row = self.to_dict()["inputs"].get(canonical_hash(manifest))
        if row is None or row["manifest"] != manifest.to_dict():
            raise ValueError("controlled input is not bound to this local projection")
        return Path(row["source"])

    def authenticate_input(self, manifest: RemoteInputManifest) -> Path:
        """Hash the complete actual inventory; refuse extra files, directories and aliases."""
        source = self.source_path(manifest)
        origin = self.to_dict()["origin"]
        read_regular(origin["path"], maximum=1024**2,
                     expected={"sha256": origin["sha256"], "bytes": origin["bytes"]},
                     require_readonly=False)
        root_before = _identity(source)
        if source.is_dir() != (manifest.kind == "directory"):
            raise ValueError("local input root kind differs")
        expected = dict(manifest.files)
        observed, identities = set(), {source: root_before}
        directories = {""}
        for name in expected:
            directories.update(str(parent) for parent in Path(name).parents if str(parent) != ".")
        if manifest.kind == "directory":
            def failed(error: OSError) -> None:
                raise error
            for directory, children, files in os.walk(source, followlinks=False, onerror=failed):
                parent = Path(directory)
                for name in children:
                    path = parent / name
                    identities[path] = _identity(path)
                    if not path.is_dir() or str(path.relative_to(source)) not in directories:
                        raise ValueError("undeclared local input directory")
                for name in files:
                    relative = str((parent / name).relative_to(source))
                    if relative not in expected:
                        raise ValueError("undeclared local input file")
                    observed.add(relative)
        else:
            observed.add("")
        if observed != set(expected):
            raise ValueError("complete local input inventory differs")
        for name, row in expected.items():
            path = source / name if name else source
            identities[path] = _identity(path)
            read_regular(str(path), maximum=row.size_bytes,
                         expected={"sha256": row.sha256, "bytes": row.size_bytes},
                         require_readonly=False)
        if any(_identity(path) != before for path, before in identities.items()):
            raise ValueError("local controlled input changed during authentication")
        return source
