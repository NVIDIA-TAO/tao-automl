# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed operator-only preparation for paths in an immutable remote image.

Preparation never reports runtime admission. The existing authenticated remote
job and the source-pinned runtime worker must verify the actual namespace before
the intended workload executes. Local isolation does not use these declarations.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Mapping

from tao_automl.discovery.schema import RemoteInputManifest, canonical_hash, canonical_json
from tao_automl.discovery.secure_io import atomic_write_text, ensure_directory_nofollow
from tao_automl.discovery.remote_bootstrap import (
    PROTOCOL as SAME_USERNS_PROTOCOL, validate_bootstrap_modules, validate_bootstrap_policy,
)


class RemoteNamespaceError(ValueError):
    """Remote preparation lacks an exact independently bound declaration."""


DEVICE_BIND_SLOT = "__TAO_ALLOCATED_DEVICE_BINDS_V1__"
DEVICE_RECORD_PATH = "/run/tao-remote/device-admission.json"
ALLOCATION_PROFILE = "slurm-physical-ordinal-or-preserved-cuda-zero-v1"
PHYSICAL_GPU_MAPPING_PROFILE = "slurm-nvml-physical-uuid-v1"
TRUSTED_SCHEDULER_GPU_MAPPING_PROFILE = "slurm-cuda-visible-uuid-v1"
TRUSTED_SCHEDULER_GPU_SET_PROFILE = "slurm-cuda-visible-uuid-set-v1"
SYSTEM_PATHS = {
    "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/nsswitch.conf",
    "/etc/passwd", "/etc/group", "/etc/hosts", "/etc/resolv.conf", "/etc/localtime",
    "/etc/ssl/certs", "/etc/pki", "/etc/alternatives",
}
IMAGE_RUNTIME_ROOTS = ("/usr", "/opt")


def image_runtime_path(value: str | Path) -> bool:
    """Identify immutable image runtime domains, never arbitrary host roots."""
    return any(Path(value).is_relative_to(root) for root in IMAGE_RUNTIME_ROOTS)


def logical_path(value: Any, *, prefix: str | None = None) -> Path:
    """Validate a canonical future path without resolving it on the controller."""
    # pylint: disable=too-many-boolean-expressions
    if not isinstance(value, str) or any(char in value for char in "\x00\r\n,:{}"):
        raise RemoteNamespaceError("logical path must be an exact absolute string")
    path = PurePosixPath(value)
    if (
        not path.is_absolute() or path.anchor != "/" or path.as_posix() != value
        or value == "/" or ".." in path.parts
        or (prefix is not None and not path.is_relative_to(prefix))
    ):
        raise RemoteNamespaceError("logical path is outside its explicitly admitted domain")
    return Path(value)


def _sha(value: Any) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise RemoteNamespaceError("exact SHA-256 identity required")
    return value


def _integer(value: Any, *, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise RemoteNamespaceError("explicit finite integer capacity required")
    return value


def _contains_canonical(root: str, path: str) -> bool:
    """Compare already validated absolute paths without repeated path-object allocation."""
    return path == root or path.startswith(root + "/")


def image_reference(value: Any) -> str:
    """Validate an immutable OCI reference or independently pinned existing image artifact."""
    if type(value) is not dict:
        raise RemoteNamespaceError("typed immutable image identity required")
    if set(value) == {"kind", "reference"} and value["kind"] == "oci":
        reference = value["reference"]
        if isinstance(reference, str) and re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._:/-]*@sha256:[0-9a-f]{64}", reference):
            return reference
    if set(value) == {"kind", "path", "sha256", "bytes"} and value["kind"] == "artifact":
        path = logical_path(value["path"])
        _sha(value["sha256"])
        _integer(value["bytes"], minimum=1, maximum=64 * 1024 ** 3)
        if path.suffix == ".sqsh":
            return str(path)
    raise RemoteNamespaceError("image must be a pinned OCI reference or finite exact .sqsh artifact")


def _physical_mapping_path(value: Any) -> Path:
    """Admit finite public host paths, never kernel files or caller path aliases."""
    if (type(value) is not str or len(value) > 4096 or not value.isascii()
            or "\\" in value or any(ord(char) <= 32 or ord(char) == 127 for char in value)):
        raise RemoteNamespaceError("canonical public host configuration or library path required")
    path = logical_path(value)
    if path.parts[1] in {"proc", "sys", "dev"}:
        raise RemoteNamespaceError("canonical public host configuration or library path required")
    return path


def _validate_physical_mapping(value: Any) -> None:
    """Validate prospective mapping controls without claiming current host authority."""
    fields = {"slurm_conf", "gres_conf", "expected_physical_gpu_count", "nvml_library_path", "maximum_seconds"}
    if type(value) is not dict or set(value) != fields:
        raise RemoteNamespaceError("exact finite host physical mapping controls required")
    paths = []
    for name in ("slurm_conf", "gres_conf"):
        row = value[name]
        if type(row) is not dict or set(row) != {"path", "sha256", "bytes"}:
            raise RemoteNamespaceError("independently pinned complete scheduler source required")
        paths.append(_physical_mapping_path(row["path"]))
        _sha(row["sha256"])
        _integer(row["bytes"], minimum=1, maximum=128 * 1024)
    paths.append(_physical_mapping_path(value["nvml_library_path"]))
    if any(left == right or left in right.parents or right in left.parents
           for index, left in enumerate(paths) for right in paths[index + 1:]):
        raise RemoteNamespaceError("distinct non-covering configuration and library paths required")
    _integer(value["expected_physical_gpu_count"], minimum=1, maximum=64)
    _integer(value["maximum_seconds"], minimum=1, maximum=30)


def _validate_cuda_mapping(value: Any) -> None:
    """Require an explicit scheduler-selection delegation and finite trusted libraries."""
    if (type(value) is not dict or set(value) != {
            "trusted_scheduler_selection", "cuda_library_path", "nvml_library_path", "maximum_seconds"}
            or value["trusted_scheduler_selection"] is not True):
        raise RemoteNamespaceError("explicit trusted scheduler CUDA selection controls required")
    paths = [_physical_mapping_path(value[name]) for name in ("cuda_library_path", "nvml_library_path")]
    if paths[0] == paths[1] or paths[0] in paths[1].parents or paths[1] in paths[0].parents:
        raise RemoteNamespaceError("distinct non-covering CUDA and NVML libraries required")
    _integer(value["maximum_seconds"], minimum=1, maximum=30)


def validate_allocation_policy(value: Any, *, physical_gpu_mapping: bool = False,
                               trusted_scheduler_gpu_mapping: bool = False) -> None:
    """Check the finite public profile; SDK host observation still supplies actual authority."""
    # pylint: disable=too-many-boolean-expressions
    fields = {"version", "profile", "host_python", "container_python", "srun", "cgroup_conf_path",
              "cgroup_policy", "support_nodes", "cleanup_seconds"}
    if type(physical_gpu_mapping) is not bool or type(trusted_scheduler_gpu_mapping) is not bool:
        raise RemoteNamespaceError("GPU mapping opt-ins must be exact booleans")
    mapped = (physical_gpu_mapping and type(value) is dict and type(value.get("version")) is int
              and value["version"] == 2 and value.get("profile") == PHYSICAL_GPU_MAPPING_PROFILE)
    delegated = (trusted_scheduler_gpu_mapping and type(value) is dict and type(value.get("version")) is int
                 and value["version"] == 3 and value.get("profile") == TRUSTED_SCHEDULER_GPU_MAPPING_PROFILE)
    multiple = (trusted_scheduler_gpu_mapping and type(value) is dict and type(value.get("version")) is int
                and value["version"] == 4 and value.get("profile") == TRUSTED_SCHEDULER_GPU_SET_PROFILE)
    if mapped:
        fields.add("physical_mapping")
    if delegated or multiple:
        fields.add("cuda_mapping")
    if multiple:
        fields.add("device_count")
        _integer(value.get("device_count"), minimum=2, maximum=8)
    version = 4 if multiple else 3 if delegated else 2 if mapped else 1
    profile = (TRUSTED_SCHEDULER_GPU_SET_PROFILE if multiple else TRUSTED_SCHEDULER_GPU_MAPPING_PROFILE if delegated
               else PHYSICAL_GPU_MAPPING_PROFILE if mapped else ALLOCATION_PROFILE)
    if (type(value) is not dict or set(value) != fields or type(value["version"]) is not int
            or value["version"] != version or value["profile"] != profile
            or value["support_nodes"] != ["nvidiactl", "nvidia-uvm"]):
        raise RemoteNamespaceError("exact supported scheduler allocation policy required")
    _integer(value["cleanup_seconds"], minimum=1, maximum=30)
    for name in ("host_python", "container_python", "srun"):
        row = value[name]
        if type(row) is not dict or set(row) != {"path", "sha256"}:
            raise RemoteNamespaceError("exact allocation executable identity required")
        logical_path(row["path"])
        _sha(row["sha256"])
    logical_path(value["cgroup_conf_path"])
    group = value["cgroup_policy"]
    if (type(group) is not dict or set(group) != {
            "version", "plugin", "required_controllers", "slurm_policy_sha256", "cgroup_conf_sha256"}
            or type(group["version"]) is not int or group["version"] != 1
            or group["plugin"] not in {"cgroup/v1", "cgroup/v2", "autodetect"}):
        raise RemoteNamespaceError("explicit scheduler cgroup profile required")
    names = group["required_controllers"]
    if (type(names) is not list or any(type(item) is not str for item in names)
            or names != sorted(set(names)) or "devices" not in names
            or not set(names) & {"cpuset", "memory"}
            or not set(names) <= {"freezer", "cpuset", "memory", "devices", "cpuacct"}):
        raise RemoteNamespaceError("explicit device and resource controller authority required")
    _sha(group["slurm_policy_sha256"])
    _sha(group["cgroup_conf_sha256"])
    if mapped:
        _validate_physical_mapping(value["physical_mapping"])
    if delegated or multiple:
        _validate_cuda_mapping(value["cuda_mapping"])


@dataclass(frozen=True, slots=True)
class RemoteNamespaceDeclaration:
    """Immutable image-path metadata supplied only through protected backend options."""

    document: bytes

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "RemoteNamespaceDeclaration":
        """Validate the complete declaration; never inspect remote paths locally."""
        # pylint: disable=too-many-boolean-expressions
        value = json.loads(canonical_json(value))
        fields = {
            "version", "image", "backend_identity", "source_revision", "adapter_fingerprint",
            "problem_fingerprint", "budget_fingerprint", "files", "executables", "runtime_roots",
            "device_nodes", "maximum_file_bytes", "maximum_total_bytes", "sandbox_launcher", "external_files",
            "allocation_policy",
            "system_paths", "system_aliases",
        }
        if type(value) is dict and value.get("version") in {2, 3}:
            fields.add("controlled_inputs")
        if type(value) is dict and value.get("version") == 3:
            fields.update({"bootstrap_policy", "bootstrap_module_sha256"})
            if "materialized_bootstrap_inputs" in value:
                fields.add("materialized_bootstrap_inputs")
        if type(value) is not dict or set(value) != fields or type(value["version"]) is not int:
            raise RemoteNamespaceError("complete versioned remote namespace required")
        if value["version"] not in {1, 2, 3}:
            raise RemoteNamespaceError("remote namespace version is unsupported")
        if value["version"] == 3:
            try:
                validate_bootstrap_policy(value["bootstrap_policy"])
                validate_bootstrap_modules(value["bootstrap_module_sha256"], value["bootstrap_policy"],
                                           allocation_policy=value["allocation_policy"])
            except ValueError as exc:
                raise RemoteNamespaceError(str(exc)) from exc
            if value["allocation_policy"] is None:
                raise RemoteNamespaceError("v3 bootstrap requires authenticated dynamic allocation")
        image_reference(value["image"])
        paths, aliases = value["system_paths"], value["system_aliases"]
        if (type(paths) is not dict or not set(paths) <= SYSTEM_PATHS
                or any(type(kind) is not str or kind not in {"file", "directory"} for kind in paths.values())
                or type(aliases) is not dict or not set(aliases) <= {"/bin", "/sbin", "/lib", "/lib64"}
                or any(target != "usr" + name for name, target in aliases.items())):
            raise RemoteNamespaceError("exact finite image system paths and reserved aliases required")
        if value["allocation_policy"] is not None:
            validate_allocation_policy(value["allocation_policy"], physical_gpu_mapping=value["version"] == 3,
                                       trusted_scheduler_gpu_mapping=value["version"] == 3)
            if value["device_nodes"] != {}:
                raise RemoteNamespaceError("dynamic allocation forbids independently added device grants")
        for name in ("backend_identity", "source_revision"):
            if not isinstance(value[name], str) or not value[name].strip():
                raise RemoteNamespaceError("explicit backend and source identity required")
        for name in ("adapter_fingerprint", "problem_fingerprint", "budget_fingerprint"):
            _sha(value[name])
        per_file = _integer(value["maximum_file_bytes"], minimum=1, maximum=1024 ** 3)
        total = _integer(value["maximum_total_bytes"], minimum=1, maximum=8 * 1024 ** 3)
        files = value["files"]
        if type(files) is not dict or not 1 <= len(files) <= 21000:
            raise RemoteNamespaceError("remote image requires a finite exact file inventory")
        for name, row in files.items():
            logical_path(name)
            if not image_runtime_path(name):
                raise RemoteNamespaceError("image runtime file is outside /usr or /opt")
            if type(row) is not dict or set(row) != {"sha256", "bytes"}:
                raise RemoteNamespaceError("exact regular-file hash and size required")
            _sha(row["sha256"])
            _integer(row["bytes"], minimum=0, maximum=per_file)
        if sum(row["bytes"] for row in files.values()) > total:
            raise RemoteNamespaceError("remote runtime exceeds its declared total byte capacity")
        if value["allocation_policy"] is not None:
            interpreter = value["allocation_policy"]["container_python"]
            if (interpreter["path"] not in files
                    or files[interpreter["path"]]["sha256"] != interpreter["sha256"]
                    or interpreter["path"] not in value["executables"]):
                raise RemoteNamespaceError("allocation interpreter differs from the pinned image executable")
        external = value["external_files"]
        if type(external) is not dict or len(external) > 100000:
            raise RemoteNamespaceError("finite exact remote-existing file inventory required")
        for target, row in external.items():
            logical = logical_path(target)
            if (any(logical.is_relative_to(root) for root in ("/usr", "/dev", "/proc", "/sys", "/etc"))
                    or logical.is_relative_to("/run/tao-remote") or logical in Path(DEVICE_RECORD_PATH).parents
                    or type(row) is not dict or set(row) != {"source", "sha256", "bytes"}):
                raise RemoteNamespaceError("remote-existing inputs cannot replace image/system roots")
            logical_path(row["source"])
            _sha(row["sha256"])
            _integer(row["bytes"], minimum=0, maximum=64 * 1024 ** 3)
        if sum(row["bytes"] for row in external.values()) > 256 * 1024 ** 3:
            raise RemoteNamespaceError("remote-existing input bytes exceed the finite capacity")
        controlled = value.get("controlled_inputs", {})
        if type(controlled) is not dict or (value["version"] == 2 and not controlled):
            raise RemoteNamespaceError("version two requires exact controlled input manifests")
        for target, raw in controlled.items():
            manifest = RemoteInputManifest.from_dict(raw)
            if target != manifest.target_path or manifest.to_dict() != raw:
                raise RemoteNamespaceError("controlled input manifest is not canonical")
            # Every name/source and manifest root has already passed canonical
            # path validation. Keep separator-aware semantics while avoiding
            # millions of repeated Path constructions for large exact datasets.
            actual = {name: row for name, row in external.items() if _contains_canonical(target, name)}
            if actual != manifest.external_files():
                raise RemoteNamespaceError("controlled input differs from exact remote-existing inventory")
            for name, row in external.items():
                if name in actual:
                    continue
                source = row["source"]
                if any(_contains_canonical(path, source) or _contains_canonical(source, path)
                       for path in (manifest.source_path, manifest.target_path)):
                    raise RemoteNamespaceError("external alias exposes a controlled input source")
            for root in value["runtime_roots"]:
                for path in (manifest.target_path, manifest.source_path):
                    if Path(root).is_relative_to(path) or Path(path).is_relative_to(root):
                        raise RemoteNamespaceError("controlled inputs cannot be global runtime roots")
        launcher = logical_path(value["sandbox_launcher"])
        if launcher.name != "bwrap" or str(launcher) not in {*files, *external}:
            raise RemoteNamespaceError("remote sandbox launcher requires its exact image file identity")
        if value["version"] == 3:
            inputs = ("bubblewrap", "overlay_control", "kernel_control")
            materialized = value.get("materialized_bootstrap_inputs", {})
            if "materialized_bootstrap_inputs" in value and (
                    value["bootstrap_policy"]["version"] != 2
                    or materialized != {"checkpoint_resume": value["bootstrap_policy"]["checkpoint_resume"]}):
                raise RemoteNamespaceError("only the exact derived checkpoint manifest may be locally materialized")
            if value["bootstrap_policy"]["version"] == 2:
                inputs += ("checkpoint_resume",)
            for name in inputs:
                record = value["bootstrap_policy"][name]
                if name in materialized:
                    if record["path"] in external:
                        raise RemoteNamespaceError("materialized input cannot also be remote-existing")
                    continue
                row = external.get(record["path"])
                if row is None or any(row[key] != record[key] for key in ("sha256", "bytes")):
                    raise RemoteNamespaceError("v3 bootstrap tool/control requires its exact staged external inventory")
            if value["bootstrap_policy"]["bubblewrap"]["path"] != str(launcher):
                raise RemoteNamespaceError("bootstrap launcher differs from the prepared sandbox")
        for name in ("executables", "runtime_roots"):
            rows = value[name]
            if (type(rows) is not list or not rows or any(type(row) is not str for row in rows)
                    or len(rows) != len(set(rows))):
                raise RemoteNamespaceError("exact distinct logical executable/runtime paths required")
            for row in rows:
                path = logical_path(row)
                if name == "executables" and row not in files:
                    raise RemoteNamespaceError("every executable must be in the image file inventory")
                if name == "runtime_roots" and not any(
                        Path(item).is_relative_to(path) for item in (*files, *external)):
                    raise RemoteNamespaceError("runtime root has no measured file")
        # An external input must not shadow any declared immutable image root.
        # /opt may also contain separately declared external data, so classify
        # roots by their actual pinned image files, not by a host path guess.
        image_roots = tuple(root for root in value["runtime_roots"]
                            if image_runtime_path(root) and any(
                                _contains_canonical(root, name) for name in files))
        for target in external:
            if any(_contains_canonical(root, target) or _contains_canonical(target, root)
                   for root in image_roots):
                raise RemoteNamespaceError("external input shadows an immutable image runtime root")
        devices = value["device_nodes"]
        if type(devices) is not dict or len(devices) > 32:
            raise RemoteNamespaceError("finite exact device node declaration required")
        for name, row in devices.items():
            logical_path(name, prefix="/dev")
            if (name == "/dev" or type(row) is not dict or set(row) != {"kind", "major", "minor"}
                    or row["kind"] != "character"):
                raise RemoteNamespaceError("only exact individually named character devices are supported")
            _integer(row["major"], minimum=0, maximum=2 ** 32 - 1)
            _integer(row["minor"], minimum=0, maximum=2 ** 32 - 1)
        return cls(canonical_json(value).encode())

    def to_dict(self) -> dict[str, Any]:
        """Return detached prepared metadata, not an admission receipt."""
        return json.loads(self.document)

    @property
    def fingerprint(self) -> str:
        """Identify the exact protected declaration including its selected backend."""
        return hashlib.sha256(self.document).hexdigest()


@dataclass(frozen=True, slots=True)
class _NamespaceOperationView:
    """Detached immutable metadata indexes for one local preparation operation."""

    document: bytes
    binding_document: bytes
    fields: Mapping[str, bytes]
    external_index: tuple[tuple[str, str, str, int], ...]
    external_names: tuple[str, ...]
    image_names: tuple[str, ...]
    directory_roots: frozenset[str]
    controlled_inputs: Mapping[str, bytes]


class _NamespaceOperationState:
    """Keep transient state out of dataclass fields, equality, hashes and asdict."""

    __slots__ = ("_operation_view",)


@dataclass(frozen=True, slots=True)
class PreparedRemoteNamespace(_NamespaceOperationState):
    """Provider-bound preparation with no workload or successful-runtime authority."""

    declaration: RemoteNamespaceDeclaration
    binding_document: bytes

    def _checked_operation_view(self) -> _NamespaceOperationView | None:
        """Refuse a transient view if either immutable identity was replaced."""
        view = getattr(self, "_operation_view", None)
        if view is not None and (
                type(view) is not _NamespaceOperationView
                or view.document != self.declaration.document
                or view.binding_document != self.binding_document):
            raise RemoteNamespaceError("operation metadata differs from its namespace identity")
        return view

    def _for_operation(self) -> "PreparedRemoteNamespace":
        """Use one private immutable lookup view without modifying the shared original."""
        if self._checked_operation_view() is not None:
            return self
        document, binding = self.declaration.document, self.binding_document
        value = self.declaration.to_dict()
        names = tuple(sorted(value["external_files"]))
        index = tuple((name, row["source"], row["sha256"], row["bytes"])
                      for name in names for row in (value["external_files"][name],))
        fields = ("version", "sandbox_launcher", "system_paths", "system_aliases", "allocation_policy",
                  "bootstrap_policy", "executables", "runtime_roots", "device_nodes", "image")
        view = _NamespaceOperationView(
            document, binding,
            MappingProxyType({name: canonical_json(value[name]).encode() for name in fields if name in value}),
            index, names, tuple(sorted(value["files"])),
            frozenset((*value["runtime_roots"], *value.get("controlled_inputs", {}))),
            MappingProxyType({name: canonical_json(row).encode()
                              for name, row in value.get("controlled_inputs", {}).items()}),
        )
        scoped = PreparedRemoteNamespace(self.declaration, self.binding_document)
        object.__setattr__(scoped, "_operation_view", view)
        scoped._checked_operation_view()
        return scoped

    def _declared(self, name: str) -> Any:
        """Return detached small metadata, retaining public mutable-copy semantics."""
        view = self._checked_operation_view()
        return self.declaration.to_dict()[name] if view is None else json.loads(view.fields[name])

    @classmethod
    def bind(cls, declaration: RemoteNamespaceDeclaration, request: Any, *, image: Mapping[str, Any],
             backend_identity: str | None) -> "PreparedRemoteNamespace":
        """Require the declaration to match actual public provider-request identities."""
        if type(declaration) is not RemoteNamespaceDeclaration or request.platform != "slurm":
            raise RemoteNamespaceError("only the selected SLURM provider may prepare this namespace")
        value = declaration.to_dict()
        if "materialized_bootstrap_inputs" in value:
            raise RemoteNamespaceError("materialized bootstrap inputs require an exact per-invocation derivative")
        if cls is not PreparedRemoteNamespace or RemoteNamespaceDeclaration.from_mapping(value) != declaration:
            raise RemoteNamespaceError("remote namespace declaration is not canonical and validated")
        expected = {
            "image": dict(image), "backend_identity": backend_identity,
            "source_revision": request.adapter.source_revision,
            "adapter_fingerprint": request.adapter.spec.canonical_fingerprint,
            "problem_fingerprint": request.problem.canonical_fingerprint,
            "budget_fingerprint": canonical_hash(request.problem.global_compute_budget),
        }
        if not backend_identity or any(value[key] != item for key, item in expected.items()):
            raise RemoteNamespaceError("remote namespace is unbound or differs from the actual provider request")
        if set(request.adapter.spec.device_paths) != set(value["device_nodes"]):
            raise RemoteNamespaceError("adapter and remote declaration device grants differ")
        declared_roots = set(request.adapter.spec.runtime_roots)
        image_roots = {name for name in declared_roots if image_runtime_path(name)}
        if not image_roots <= set(value["runtime_roots"]):
            raise RemoteNamespaceError("adapter image roots exceed the protected declaration")
        manifests = [item for rows in getattr(request.adapter.spec, "remote_dataset_inputs", {}).values()
                     for item in rows]
        manifests.extend(item.input_manifest for item in getattr(request.adapter.spec, "shared_reference_inputs", ()))
        if manifests and not request.options.get("staging"):
            raise RemoteNamespaceError("remote controlled inputs require exact SDK staging admission")
        if value.get("controlled_inputs", {}) != {item.target_path: item.to_dict() for item in manifests}:
            raise RemoteNamespaceError("controlled input manifests differ from authenticated adapter")
        for manifest in manifests:
            for root in declared_roots:
                if any(Path(root).is_relative_to(path) or Path(path).is_relative_to(root)
                       for path in (manifest.source_path, manifest.target_path)):
                    raise RemoteNamespaceError("adapter runtime roots overlap controlled inputs")
        binding = {
            **expected, "namespace_sha256": declaration.fingerprint,
            "options_fingerprint": canonical_hash(request.options),
            "workspace_root": str(request.workspace_root), "execution_seed": request.seed,
            "timeout_seconds": request.timeout_seconds, "runtime_admitted": False,
        }
        return cls(declaration, canonical_json(binding).encode())

    def derive_trusted_feasibility(self, *, manifest: Mapping[str, Any], module_sha256: str) -> "PreparedRemoteNamespace":
        """Add only one local immutable manifest and the independently pinned child-seal module."""
        from tao_automl.discovery.trusted_invocation import CHECKPOINT_MODULE

        value = self.declaration.to_dict()
        if value["version"] != 3 or value["bootstrap_policy"]["version"] != 1:
            raise RemoteNamespaceError("trusted routing requires an ordinary policy1 v3 parent")
        value["bootstrap_policy"].update(version=2, checkpoint_resume=dict(manifest))
        value["bootstrap_module_sha256"][CHECKPOINT_MODULE] = module_sha256
        value["materialized_bootstrap_inputs"] = {"checkpoint_resume": dict(manifest)}
        declaration = RemoteNamespaceDeclaration.from_mapping(value)
        binding = json.loads(self.binding_document)
        binding.update(namespace_sha256=declaration.fingerprint)
        return type(self)(declaration, canonical_json(binding).encode())

    @property
    def fingerprint(self) -> str:
        """Bind complete provider preparation; do not claim runtime admission."""
        return hashlib.sha256(self.binding_document).hexdigest()

    def executable(self, argv0: str) -> Path:
        """Resolve only an exact predeclared logical image executable."""
        if argv0 not in self._declared("executables"):
            raise RemoteNamespaceError("remote executable is not independently declared")
        path = logical_path(argv0)
        if not image_runtime_path(path):
            raise RemoteNamespaceError("remote executable is outside the image runtime domains")
        return path

    def worker_executable(self, workload_executable: str) -> Path:
        """Use the independently pinned allocation Python for the stdlib worker.

        Legacy declarations without an allocation policy retain their original
        Python-entrypoint contract; no interpreter is inferred from the host.
        The workload executable remains independently declared in either case.
        """
        original = self.executable(workload_executable)
        policy = self._declared("allocation_policy")
        if policy is None:
            return original
        return self.executable(policy["container_python"]["path"])

    def runtime_root(self, path: Path) -> Path | None:
        """Admit declared image roots; return None for ordinary host-verified roots."""
        value = str(path)
        if value in self._declared("runtime_roots"):
            return logical_path(value)
        if image_runtime_path(path):
            raise RemoteNamespaceError("undeclared remote image runtime root")
        return None

    def runtime_path_is_directory(self, path: Path) -> bool:
        """Infer a declared mount kind only from its pinned remote inventory."""
        name = str(path)
        if name not in self._declared("runtime_roots"):
            raise RemoteNamespaceError("runtime path is not independently declared")
        view = self._checked_operation_view()
        names = (tuple(sorted(self.declaration.to_dict()["files"]))
                 if view is None else view.image_names)
        exact = bisect_left(names, name)
        if exact < len(names) and names[exact] == name:
            return False
        start = bisect_left(names, name + "/")
        if start < len(names) and _contains_canonical(name, names[start]):
            return True
        external = self.external_files(path)
        if external:
            return name not in external
        raise RemoteNamespaceError("runtime mount kind lacks a pinned inventory")

    def external_files(self, root: Path) -> dict[str, dict[str, Any]]:
        """Return only independently declared remote-existing inputs below one logical root."""
        view = self._checked_operation_view()
        if view is not None:
            # Validated inventory names are canonical absolute paths. A sorted
            # separator range avoids both whole-inventory scans and copying all
            # ancestor strings for an arbitrarily deep accepted logical path.
            name = str(root)
            exact = bisect_left(view.external_names, name)
            prefix = name if name.endswith('/') else name + '/'
            start = bisect_left(view.external_names, prefix)
            stop = bisect_left(view.external_names, prefix[:-1] + '0')
            rows = view.external_index[start:stop]
            if exact < len(view.external_names) and view.external_names[exact] == name:
                rows = (view.external_index[exact], *rows)
            return {name: {"source": source, "sha256": pin, "bytes": size}
                    for name, source, pin, size in rows}
        return {name: row for name, row in self.declaration.to_dict()["external_files"].items()
                if Path(name).is_relative_to(root)}

    def external_directory(self, root: Path) -> dict[str, Any] | None:
        """Group only a declared logical root with an exact coherent physical inventory.

        This creates no directory-existence or byte-authentication claim. The
        SDK must enumerate the actual remote directory and require exact file
        equality, refusing extra files, missing files, aliases and changed bytes.
        Unrelated remote files retain their individual projection semantics.
        """
        view = self._checked_operation_view()
        if view is None:
            value = self.declaration.to_dict()
            controlled = value.get("controlled_inputs", {}).get(str(root))
            if (str(root) not in value["runtime_roots"] and controlled is None
                    or str(root) in value["external_files"]):
                return None
            entries = {name: row for name, row in value["external_files"].items()
                       if Path(name).is_relative_to(root)}
        else:
            position = bisect_left(view.external_names, str(root))
            exact = position < len(view.external_names) and view.external_names[position] == str(root)
            if str(root) not in view.directory_roots or exact:
                return None
            entries = self.external_files(root)
        if not entries:
            return None
        names = {Path(name) for name in entries}
        if any(parent in names for item in names for parent in item.parents):
            raise RemoteNamespaceError("remote directory file is also a directory ancestor")
        source_root = None
        files = {}
        for name, row in entries.items():
            relative = Path(name).relative_to(root)
            physical = logical_path(row["source"])
            if len(physical.parts) <= len(relative.parts):
                return None
            candidate = physical.parents[len(relative.parts) - 1]
            if candidate == Path("/") or candidate / relative != physical:
                return None
            if source_root is not None and source_root != candidate:
                return None
            source_root = candidate
            files[str(relative)] = {key: row[key] for key in ("sha256", "bytes")}
        return {"source": str(source_root), "files": files}

    def authenticate_input(self, manifest: RemoteInputManifest) -> None:
        """Require the exact adapter-bound declaration; actual SDK staging remains mandatory."""
        view = self._checked_operation_view()
        if view is None:
            expected = self.declaration.to_dict().get("controlled_inputs", {}).get(manifest.target_path)
        else:
            encoded = view.controlled_inputs.get(manifest.target_path)
            expected = None if encoded is None else json.loads(encoded)
        if (expected != manifest.to_dict()
                or self.external_files(Path(manifest.target_path)) != manifest.external_files()):
            raise RemoteNamespaceError("remote input is not bound to this provider namespace")

    def runtime_projection(self) -> dict[str, Any]:
        """Disclose image/runtime metadata, never full controlled inventories to a child."""
        self._checked_operation_view()
        value = self.declaration.to_dict()
        if value["version"] in {2, 3}:
            # Actual selected logical bytes are independently listed in the
            # command's shared_readonly_files. Physical sources and withheld
            # split metadata belong only to the protected parent/staging side.
            value.pop("controlled_inputs")
            value.pop("external_files")
            value.pop("materialized_bootstrap_inputs", None)
        return value

    def system_bind(self, source: Path, target: Path) -> bool:
        """Recognize only explicitly bound image roots, with no controller filesystem inference."""
        paths = self._declared("system_paths")
        view = self._checked_operation_view()
        image_names = (tuple(sorted(self.declaration.to_dict()["files"]))
                       if view is None else view.image_names)
        start = bisect_left(image_names, str(source))
        exact = start < len(image_names) and image_names[start] == str(source)
        descendant = bisect_left(image_names, str(source) + "/")
        contains_image_file = exact or (
            descendant < len(image_names)
            and _contains_canonical(str(source), image_names[descendant])
        )
        image_root = (image_runtime_path(source)
                      and str(source) in self._declared("runtime_roots")
                      and contains_image_file)
        return source == target and (str(source) == "/usr" or str(source) in paths or image_root)

    def authenticate_command(self, command: tuple[str, ...], *, cwd: Path) -> dict[str, Any]:
        """Authenticate the exact source-pinned runtime handoff before staging or submission."""
        # pylint: disable=too-many-boolean-expressions
        from tao_automl.discovery.remote_runtime_worker import document, read_regular

        if (len(command) != 9 or command[1:4] != ("-I", "-S", "-B")
                or command[5] != "--contract" or command[7] != "--contract-sha256"):
            raise RemoteNamespaceError("remote command does not use the protected runtime handoff")
        self.executable(command[0])
        raw = read_regular(command[6], maximum=16 * 1024 ** 2, contents=True, require_readonly=False)
        if hashlib.sha256(raw).hexdigest() != command[8]:
            raise RemoteNamespaceError("remote command preparation pin differs")
        value = document(raw)
        if type(value) is not dict:
            raise RemoteNamespaceError("remote preparation must be a complete object")
        original = value.get("argv")
        if (type(original) is not list or not original
                or any(type(token) is not str or "\x00" in token for token in original)
                or command[0] != str(self.worker_executable(original[0]))):
            raise RemoteNamespaceError("remote worker interpreter differs from its pinned allocation")
        expected_worker = read_regular(str(Path(__file__).with_name("remote_runtime_worker.py")),
                                       maximum=1024 ** 2, require_readonly=False)
        actual_worker = read_regular(command[4], maximum=1024 ** 2, require_readonly=False)
        if (value.get("provider_binding") != json.loads(self.binding_document)
                or value.get("runtime") != self.runtime_projection()
                or value.get("namespace_sha256") != self.declaration.fingerprint
                or value.get("worker_sha256") != expected_worker or actual_worker != expected_worker
                or value.get("cwd") != str(cwd) or canonical_json(value).encode() != raw):
            raise RemoteNamespaceError("remote command differs from its provider/runtime binding")
        version = self._declared("version")
        if version in {2, 3} and (
                value.get("version") != version
                or value.get("kind") != f"authenticated_remote_runtime_preparation_v{version}"
                or value.get("runtime_projection_sha256") != canonical_hash(self.runtime_projection())):
            raise RemoteNamespaceError("remote phase-scoped runtime projection differs")
        return value

    def devices(self, paths: tuple[Path, ...]) -> tuple[Path, ...]:
        """Require exact individually declared nodes; runtime checks their actual identities."""
        if {str(path) for path in paths} != set(self._declared("device_nodes")):
            raise RemoteNamespaceError("requested remote devices differ from the prepared exact set")
        return tuple(logical_path(str(path), prefix="/dev") for path in paths)

    @property
    def dynamic_devices(self) -> bool:
        """Return whether actual scheduler-owned allocation must resolve the single bind slot."""
        return self._declared("allocation_policy") is not None

    @property
    def execution_protocol(self) -> str:
        """Select a new protocol only for an explicit v3 namespace declaration."""
        return (SAME_USERNS_PROTOCOL if self._declared("version") == 3
                else "authenticated-remote-sandbox-v2")

    def prepare_command(self, argv: tuple[str, ...], *, cwd: Path, control_path: Path,
                        readonly_inputs: tuple[tuple[Path, Path], ...], recipe_identity: Mapping[str, Any]
                        ) -> tuple[tuple[str, ...], tuple[Path, ...], Mapping[str, Any]]:
        """Bind an exact worker/control pair; actual remote bytes remain unadmitted."""
        return self._for_operation()._prepare_command(
            argv, cwd=cwd, control_path=control_path, readonly_inputs=readonly_inputs,
            recipe_identity=recipe_identity)

    def _prepare_command(self, argv: tuple[str, ...], *, cwd: Path, control_path: Path,
                         readonly_inputs: tuple[tuple[Path, Path], ...], recipe_identity: Mapping[str, Any]
                         ) -> tuple[tuple[str, ...], tuple[Path, ...], Mapping[str, Any]]:
        """Use the operation-local view while retaining every byte/descriptor check."""
        from tao_automl.discovery.remote_runtime_worker import read_regular

        self.executable(argv[0])
        root = control_path.parent
        ensure_directory_nofollow(root)
        control_path = root / control_path.name
        worker_source = Path(__file__).with_name("remote_runtime_worker.py")
        worker_raw = read_regular(str(worker_source), maximum=1024 ** 2,
                                  contents=True, require_readonly=False)
        worker_sha = hashlib.sha256(worker_raw).hexdigest()
        worker_path = root / ("remote-runtime-worker-" + worker_sha + ".py")
        shared: dict[str, dict[str, Any]] = {}
        total = 0
        for path, target in readonly_inputs:
            logical_path(str(target))
            # Later bwrap mounts replace earlier entries at their logical target.
            # Do not carry original dataset source paths into the isolated child,
            # nor authenticate empty projected placeholders after data overlays.
            shared = {name: row for name, row in shared.items()
                      if not Path(name).is_relative_to(target)}
            remote_files = self.external_files(path)
            if remote_files:
                if path != target:
                    raise RemoteNamespaceError("remote-existing input logical identity cannot be relabelled")
                shared.update({name: {key: row[key] for key in ("sha256", "bytes")}
                               for name, row in remote_files.items()})
                continue
            if path.resolve(strict=True) != path or path.is_symlink():
                raise RemoteNamespaceError("shared input contains a filesystem alias")
            entries = [path]
            if path.is_dir():
                entries = []
                for directory, directories, filenames in os.walk(path, followlinks=False):
                    for name in directories:
                        if (Path(directory) / name).is_symlink():
                            raise RemoteNamespaceError("shared directory contains a symlink")
                    entries.extend(Path(directory) / name for name in filenames)
                    if len(entries) > 100000:
                        raise RemoteNamespaceError("shared input exceeds finite file count")
            for entry in entries:
                metadata = entry.lstat()
                if not stat.S_ISREG(metadata.st_mode):
                    raise RemoteNamespaceError("shared inputs must contain only regular files")
                digest = read_regular(str(entry), maximum=64 * 1024 ** 3, require_readonly=False)
                row = {"sha256": digest, "bytes": metadata.st_size}
                destination = target / entry.relative_to(path) if path.is_dir() else target
                previous = shared.setdefault(str(destination), row)
                if previous != row:
                    raise RemoteNamespaceError("shared input changed during preparation")
        total = sum(row["bytes"] for row in shared.values())
        if len(shared) > 100000 or total > 256 * 1024 ** 3:
            raise RemoteNamespaceError("shared inputs exceed finite aggregate capacity")
        control = {
            "version": 1, "kind": "authenticated_remote_runtime_preparation_v1",
            "namespace_sha256": self.declaration.fingerprint,
            "provider_binding": json.loads(self.binding_document),
            "runtime": self.runtime_projection(), "argv": list(argv), "cwd": str(cwd),
            "shared_readonly_files": shared, "worker_sha256": worker_sha,
            "recipe_identity": dict(recipe_identity),
        }
        version = self._declared("version")
        if version in {2, 3}:
            control.update(version=version, kind=f"authenticated_remote_runtime_preparation_v{version}",
                           runtime_projection_sha256=canonical_hash(control["runtime"]))
        raw = canonical_json(control)
        if len(raw.encode()) > 16 * 1024 ** 2:
            raise RemoteNamespaceError("remote runtime control exceeds its byte capacity")
        for target, content in ((worker_path, worker_raw.decode()), (control_path, raw)):
            if target.exists():
                actual = read_regular(str(target), maximum=16 * 1024 ** 2,
                                      contents=True, require_readonly=False)
                if actual != content.encode():
                    raise RemoteNamespaceError("existing remote preparation differs; refusing overwrite")
            else:
                atomic_write_text(target, content)
        digest = hashlib.sha256(raw.encode()).hexdigest()
        command = (str(self.worker_executable(argv[0])), "-I", "-S", "-B", str(worker_path),
                   "--contract", str(control_path), "--contract-sha256", digest)
        return command, (worker_path, control_path), {
            "namespace_sha256": self.declaration.fingerprint,
            "provider_binding_sha256": self.fingerprint, "contract_sha256": digest,
            "contract_path": str(control_path), "worker_sha256": worker_sha,
            "runtime_admitted": False,
        }
