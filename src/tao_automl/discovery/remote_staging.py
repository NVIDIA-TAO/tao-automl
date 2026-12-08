# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Finite source-bound preparation for the SDK's opt-in physical staging protocol."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping

from tao_automl.discovery.remote_namespace import PreparedRemoteNamespace, RemoteNamespaceError, logical_path
from tao_automl.discovery.remote_runtime_worker import read_regular
from tao_automl.discovery.schema import canonical_hash, canonical_json


TRANSFER_PROTOCOL = "authenticated-staged-projections-v1"
EXECUTION_PROTOCOL = "authenticated-remote-sandbox-v2"
MAXIMUM_STAGE_CONTROL_BYTES = 32 * 1024 ** 2
MAXIMUM_STAGE_PROJECTIONS = 512


def staging_options(value: Any) -> dict[str, Any]:
    """Require explicit finite transfer/output capacities and a scoped remote state root."""
    fields = {"remote_root", "maximum_bytes", "maximum_files", "maximum_output_bytes", "maximum_output_files"}
    if not isinstance(value, Mapping) or set(value) != fields:
        raise RemoteNamespaceError("complete protected remote staging options required")
    result = json.loads(canonical_json(value))
    logical_path(result["remote_root"])
    for name in fields - {"remote_root"}:
        limit = 128 * 1024 ** 3 if name.endswith("bytes") else 262144
        if type(result[name]) is not int or not 0 < result[name] <= limit:
            raise RemoteNamespaceError("staging requires finite integer byte/file bounds")
    return result


def inventory(path: Path, *, maximum_bytes: int, maximum_files: int) -> tuple[str, dict[str, Any]]:
    """Hash exact regular local bytes with bounded counts; reject aliases and special nodes."""
    if path.resolve(strict=True) != path or path.is_symlink():
        raise RemoteNamespaceError("local staged input contains a filesystem alias")
    kind = "directory" if path.is_dir() else "file"
    entries = [path]
    if kind == "directory":
        entries = []
        for directory, directories, filenames in os.walk(path, followlinks=False):
            if any((Path(directory) / name).is_symlink() for name in directories):
                raise RemoteNamespaceError("staged input directory contains a symlink")
            entries.extend(Path(directory) / name for name in filenames)
            if len(entries) > maximum_files:
                raise RemoteNamespaceError("staged input file-count capacity exceeded")
    files, total = {}, 0
    for entry in sorted(entries):
        metadata = entry.lstat()
        if not stat.S_ISREG(metadata.st_mode):
            raise RemoteNamespaceError("staged input contains a nonregular node")
        total += metadata.st_size
        if total > maximum_bytes:
            raise RemoteNamespaceError("staged input byte capacity exceeded")
        # Aggregate capacity can exceed the existing worker's individual-file ceiling.
        digest = read_regular(str(entry), maximum=min(maximum_bytes, 64 * 1024 ** 3), require_readonly=False)
        relative = str(entry.relative_to(path)) if kind == "directory" else ""
        files[relative] = {"sha256": digest, "bytes": metadata.st_size}
    if len(files) > maximum_files:
        raise RemoteNamespaceError("staged input file-count capacity exceeded")
    return kind, files


def prepare_stage_request(*, options: Mapping[str, Any], namespace: Any,
                          request_identity: str, sdk_job_id: str,
                          recipe_identity: Mapping[str, Any], projections: tuple[Any, ...],
                          attestation: Any) -> dict[str, Any]:
    """Compile exact local and independently pinned remote-existing physical projections."""
    if type(namespace) is PreparedRemoteNamespace:
        namespace = namespace._for_operation()
    limits = staging_options(options)
    allocation = namespace.declaration.to_dict()["allocation_policy"]
    if allocation is None:
        raise RemoteNamespaceError("remote transfer requires a protected host interpreter pin")
    root = logical_path(limits["remote_root"]) / sdk_job_id
    rows = []
    for projection in (*projections, attestation):
        path = projection.source
        role = "attestation" if projection is attestation else ("input" if projection.read_only else "output")
        remote = namespace.external_files(path).get(str(path))
        directory = namespace.external_directory(path)
        if remote is not None or directory is not None:
            if role != "input":
                raise RemoteNamespaceError("remote-existing projection cannot be writable")
            if directory is not None:
                kind, files = "directory", directory["files"]
                remote_path = directory["source"]
            else:
                kind, files = "file", {"": {key: remote[key] for key in ("sha256", "bytes")}}
                remote_path = remote["source"]
            origin = {"kind": "remote_existing", "path": remote_path}
        elif role == "input":
            kind, files = inventory(path, maximum_bytes=limits["maximum_bytes"],
                                    maximum_files=limits["maximum_files"])
            origin, remote_path = {"kind": "local"}, str(root / f"p{len(rows):04d}")
        else:
            if not path.is_dir() or path.resolve(strict=True) != path:
                raise RemoteNamespaceError("writable staging root must be an actual canonical local directory")
            kind, files = "directory", {}
            origin, remote_path = {"kind": "empty"}, str(root / f"p{len(rows):04d}")
        size = sum(item["bytes"] for item in files.values())
        rows.append({
            "local_path": str(path), "remote_path": remote_path, "target_path": str(path),
            "role": role, "read_only": role == "input", "kind": kind, "files": files,
            "maximum_bytes": max(1, size) if role == "input" else (
                1024 ** 2 if role == "attestation" else limits["maximum_output_bytes"]),
            "maximum_files": max(1, len(files)) if role == "input" else (
                32 if role == "attestation" else limits["maximum_output_files"]),
            "input_origin": origin,
        })
    if len(rows) > MAXIMUM_STAGE_PROJECTIONS:
        raise RemoteNamespaceError(
            "complete staged projections exceed operator aggregate capacity: "
            f"projection count {len(rows)} exceeds {MAXIMUM_STAGE_PROJECTIONS}")
    for key in ("maximum_bytes", "maximum_files"):
        capacity = sum(row[key] for row in rows)
        if capacity > limits[key]:
            raise RemoteNamespaceError(
                "complete staged projections exceed operator aggregate capacity: "
                f"{key} {capacity} exceeds {limits[key]}")
    # A new writable root must not silently discard or replace earlier outputs.
    # Existing protected readonly descendants are deliberately excluded; the SDK
    # repeats this check and collection applies the identical explicit exclusions.
    for row in rows:
        if row["role"] != "output":
            continue
        path = Path(row["local_path"])
        overlays = [Path(item["local_path"]) for item in rows if item["role"] == "input"
                    and Path(item["local_path"]).is_relative_to(path)]
        _kind, present = inventory(path, maximum_bytes=limits["maximum_bytes"],
                                   maximum_files=limits["maximum_files"])
        if any(not any((path / name).is_relative_to(overlay) for overlay in overlays) for name in present):
            raise RemoteNamespaceError("new staged output contains prior unbound bytes")
    unsigned = {
        "protocol": TRANSFER_PROTOCOL, "request_identity": request_identity,
        "sdk_job_id": sdk_job_id, "image": namespace.declaration.to_dict()["image"],
        "transport_python": allocation["host_python"],
        "recipe_content_hash": recipe_identity["content_hash"],
        "source_identity": canonical_hash({
            "source_revision": recipe_identity["source_revision"],
            "recipe_content_hash": recipe_identity["content_hash"]}),
        "runtime_namespace_sha256": namespace.declaration.fingerprint,
        "remote_root": str(root), "projections": rows,
        "total_limits": {key: limits[key] for key in ("maximum_bytes", "maximum_files")},
    }
    result = {**unsigned, "request_sha256": canonical_hash(unsigned)}
    if len(canonical_json(result).encode()) > MAXIMUM_STAGE_CONTROL_BYTES:
        raise RemoteNamespaceError("complete staged control exceeds the SDK's fixed 32-MiB ceiling")
    return result


def validate_stage_receipt(request: Mapping[str, Any], value: Any) -> dict[str, Any]:
    """Refuse changed job/image/source/mounts rather than trusting a transport return value."""
    # pylint: disable=too-many-boolean-expressions
    fields = {"version", "protocol", "state", "request_sha256", "request_identity", "sdk_job_id",
              "image", "recipe_content_hash", "source_identity", "runtime_namespace_sha256", "remote_root",
              "hostname", "mounts", "total_limits", "receipt_sha256"}
    fields.add("transport_python")
    if not isinstance(value, Mapping) or set(value) != fields:
        raise RemoteNamespaceError("SDK staged receipt schema differs")
    receipt = json.loads(canonical_json(value))
    unsigned = {key: item for key, item in receipt.items() if key != "receipt_sha256"}
    if (type(receipt["version"]) is not int or receipt["version"] != 1 or receipt["state"] != "staged"
            or canonical_hash(unsigned) != receipt["receipt_sha256"]
            or any(receipt[key] != request[key] for key in fields - {
                "version", "state", "hostname", "mounts", "receipt_sha256"})
            or not isinstance(receipt["hostname"], str) or not receipt["hostname"]):
        raise RemoteNamespaceError("SDK staged receipt identity differs")
    mounts = [{"source": row["remote_path"], "target": row["target_path"], "read_only": row["read_only"]}
              for row in request["projections"]]
    if receipt["mounts"] != mounts:
        raise RemoteNamespaceError("SDK staged receipt changes protected mounts")
    return receipt


def validate_collection_receipt(stage: Mapping[str, Any], value: Any, *, contract_sha256: str,
                                sdk_job_id: str, slurm_job_id: str | None, terminal_status: str
                                ) -> dict[str, Any]:
    """Check same-job terminal bindings and independently hash the actual collected local bytes."""
    # pylint: disable=too-many-boolean-expressions
    fields = {"version", "protocol", "state", "request_sha256", "stage_receipt_sha256", "request_identity",
              "sdk_job_id", "image", "recipe_content_hash", "source_identity", "runtime_namespace_sha256",
              "execution_contract_sha256", "slurm_job_id", "terminal_status", "manifest", "receipt_sha256"}
    if not isinstance(value, Mapping) or set(value) != fields:
        raise RemoteNamespaceError("SDK collection receipt schema differs")
    result = json.loads(canonical_json(value))
    request, staged_receipt = stage["request"], stage["receipt"]
    if (type(result["version"]) is not int or result["version"] != 1 or result["state"] != "collected"
            or result["receipt_sha256"] != canonical_hash({
                key: item for key, item in result.items() if key != "receipt_sha256"})
            or any(result[key] != request[key] for key in (
                "protocol", "request_sha256", "request_identity", "sdk_job_id", "image",
                "recipe_content_hash", "source_identity", "runtime_namespace_sha256"))
            or result["stage_receipt_sha256"] != staged_receipt["receipt_sha256"]
            or result["execution_contract_sha256"] != contract_sha256 or result["sdk_job_id"] != sdk_job_id
            or type(result["slurm_job_id"]) is not str or not result["slurm_job_id"].isdigit()
            or (slurm_job_id is not None and result["slurm_job_id"] != slurm_job_id)
            or result["terminal_status"] != terminal_status):
        raise RemoteNamespaceError("collected output belongs to a different execution identity")
    manifest = result["manifest"]
    if (type(manifest) is not dict or set(manifest) != {
            "version", "request_sha256", "stage_receipt_sha256", "inventories", "manifest_sha256"}
            or type(manifest["version"]) is not int or manifest["version"] != 1
            or manifest["request_sha256"] != request["request_sha256"]
            or manifest["stage_receipt_sha256"] != staged_receipt["receipt_sha256"]
            or canonical_hash({key: item for key, item in manifest.items() if key != "manifest_sha256"})
            != manifest["manifest_sha256"]):
        raise RemoteNamespaceError("collected manifest is not bound to the original stage")
    rows = request["projections"]
    expected_indexes = {str(index) for index, row in enumerate(rows) if row["role"] != "input"}
    if type(manifest["inventories"]) is not dict or set(manifest["inventories"]) != expected_indexes:
        raise RemoteNamespaceError("collected manifest adds or omits a writable projection")
    for index in sorted(expected_indexes):
        row = rows[int(index)]
        root = Path(row["local_path"])
        overlays = [Path(item["local_path"]) for item in rows if item["role"] == "input"
                    and Path(item["local_path"]).is_relative_to(root)]
        _kind, files = inventory(root, maximum_bytes=request["total_limits"]["maximum_bytes"],
                                 maximum_files=request["total_limits"]["maximum_files"])
        actual = {name: item for name, item in files.items()
                  if not any((root / name).is_relative_to(overlay) for overlay in overlays)}
        if (actual != manifest["inventories"][index] or len(actual) > row["maximum_files"]
                or sum(item["bytes"] for item in actual.values()) > row["maximum_bytes"]):
            raise RemoteNamespaceError("actual collected local bytes differ from authenticated readback")
    return result
