# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone stdlib-only runtime verifier for an authenticated same-job command.

This file is directly executed with isolated Python before the intended trainer.
Its own bytes and the control digest are in the parent-authenticated command.
It does not authenticate the scheduler or create a job/phase/selection grant;
the existing SDK same-job contract supplies that independent boundary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import types


BOOTSTRAP_MODULES = (
    "allocation_namespace", "allocation_cgroup", "allocation_observer", "allocation_contract",
    "allocation_wire", "allocation_container", "allocation_bootstrap", "allocation_host",
    "same_userns_contract", "same_userns_caps", "same_userns_wire", "same_userns_observer", "same_userns_record",
    "same_userns_mounts", "same_userns_kernel", "same_userns_overlays", "same_userns_bootstrap",
    "same_userns_execution", "same_userns_container", "same_userns_gate", "same_userns_host",
)
BOOTSTRAP_SOURCE_PATH = "/run/tao-remote/bootstrap-source-v3.json"
CHECKPOINT_BOOTSTRAP_MODULE = "same_userns_h2"
PHYSICAL_MAPPING_BOOTSTRAP_MODULE = "allocation_nvml"
PHYSICAL_MAPPING_PROFILE = "slurm-nvml-physical-uuid-v1"
TRUSTED_SCHEDULER_MAPPING_BOOTSTRAP_MODULE = "allocation_cuda"
TRUSTED_SCHEDULER_MAPPING_PROFILE = "slurm-cuda-visible-uuid-v1"
TRUSTED_SCHEDULER_SET_PROFILE = "slurm-cuda-visible-uuid-set-v1"


class RuntimeAdmissionError(ValueError):
    """Actual remote runtime or staged inputs differ from protected preparation."""


def canonical(value):
    """Encode finite protocol JSON deterministically."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def document(raw):
    """Reject duplicate keys and nonfinite constants."""
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise RuntimeAdmissionError("duplicate runtime contract key")
            result[key] = value
        return result

    def constant(_value):
        raise RuntimeAdmissionError("nonfinite runtime contract")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def _path(value):
    if type(value) is not str or any(char in value for char in "\x00\r\n"):
        raise RuntimeAdmissionError("exact absolute runtime path required")
    path = Path(value)
    if (not path.is_absolute() or str(path) != value or ".." in path.parts
            or path.resolve(strict=True) != path):
        raise RuntimeAdmissionError("runtime path contains a missing component or alias")
    return path


def _identity(metadata):
    return tuple(getattr(metadata, name) for name in (
        "st_dev", "st_ino", "st_mode", "st_nlink", "st_size", "st_mtime_ns", "st_ctime_ns"))


def read_regular(value, *, maximum, expected=None, require_readonly=True, contents=False):
    """Hash one bounded actual regular descriptor; never follow a symlink or block on a FIFO."""
    # pylint: disable=too-many-boolean-expressions
    path = _path(value)
    if type(maximum) is not int or not 0 <= maximum <= 64 * 1024 ** 3:
        raise RuntimeAdmissionError("explicit runtime byte capacity required")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        before = os.fstat(descriptor)
        if (not stat.S_ISREG(before.st_mode) or before.st_size > maximum
                or (require_readonly and not os.fstatvfs(descriptor).f_flag & os.ST_RDONLY)):
            raise RuntimeAdmissionError("runtime file is not bounded regular read-only input")
        if expected is not None:
            if (type(expected) is not dict or set(expected) != {"sha256", "bytes"}
                    or type(expected["bytes"]) is not int or expected["bytes"] != before.st_size
                    or type(expected["sha256"]) is not str
                    or re.fullmatch(r"[0-9a-f]{64}", expected["sha256"]) is None):
                raise RuntimeAdmissionError("runtime file identity or declared size differs")
        digest, total, blocks = hashlib.sha256(), 0, []
        while True:
            block = os.read(descriptor, min(1024 * 1024, maximum + 1 - total))
            if not block:
                break
            total += len(block)
            if total > maximum:
                raise RuntimeAdmissionError("runtime input grew past the finite limit")
            digest.update(block)
            if contents:
                blocks.append(block)
        if (total != before.st_size or _identity(os.fstat(descriptor)) != _identity(before)
                or _path(value) != path or _identity(path.lstat()) != _identity(before)
                or (expected is not None and digest.hexdigest() != expected["sha256"])):
            raise RuntimeAdmissionError("runtime bytes or descriptor identity changed")
        return b"".join(blocks) if contents else digest.hexdigest()
    finally:
        os.close(descriptor)


def verify_device(value, expected):
    """Require an individually bound character device, never a broad device directory."""
    # pylint: disable=too-many-boolean-expressions
    path = _path(value)
    metadata = path.lstat()
    if (not path.is_relative_to("/dev") or path == Path("/dev")
            or type(expected) is not dict or set(expected) != {"kind", "major", "minor"}
            or expected["kind"] != "character" or not stat.S_ISCHR(metadata.st_mode)
            or type(expected["major"]) is not int or type(expected["minor"]) is not int
            or (os.major(metadata.st_rdev), os.minor(metadata.st_rdev))
            != (expected["major"], expected["minor"])):
        raise RuntimeAdmissionError("actual device kind or exact device identity differs")


def verify_allocated_devices(value, *, contract_sha256):
    """Check the readonly launcher-owned sealed record, not a workload-authored device claim."""
    # pylint: disable=too-many-boolean-expressions
    raw = read_regular("/run/tao-remote/device-admission.json", maximum=4 * 1024 ** 2, contents=True)
    record = document(raw)
    runtime = value["runtime"]
    image = runtime["image"]
    reference = image["reference"] if image["kind"] == "oci" else image["path"]
    fields = {"request_identity", "sdk_job_id", "image", "image_identity", "stage_request_sha256",
              "stage_receipt_sha256", "runtime_namespace_sha256", "runtime_contract_sha256",
              "recipe_content_hash", "source_identity", "version", "profile", "physical_selector",
              "runtime_cuda_token", "slurm_job_id", "slurm_step_id", "host_origin", "cgroup_binding",
              "original_sandbox_argv_sha256", "resolved_sandbox_argv_sha256"}
    source = {"source_revision": value["recipe_identity"]["source_revision"],
              "recipe_content_hash": value["recipe_identity"]["content_hash"]}
    if (type(record) is not dict or set(record) != fields
            or type(record.get("version")) is not int or record["version"] != 1
            or record.get("profile") != "slurm-physical-ordinal-or-preserved-cuda-zero-v1"
            or record.get("runtime_namespace_sha256") != value["namespace_sha256"]
            or record.get("runtime_contract_sha256") != contract_sha256
            or record.get("recipe_content_hash") != value["recipe_identity"]["content_hash"]
            or record.get("source_identity") != hashlib.sha256(canonical(source)).hexdigest()
            or record.get("image") != reference or record.get("image_identity") != image):
        raise RuntimeAdmissionError("sealed allocation record differs from protected runtime preparation")
    physical = record.get("physical_selector")
    if (type(physical) is not str or re.fullmatch(r"0|[1-9][0-9]{0,2}", physical) is None
            or int(physical) > 253 or record.get("runtime_cuda_token") not in {physical, "0"}
            or os.environ.get("CUDA_VISIBLE_DEVICES") != record["runtime_cuda_token"]):
        raise RuntimeAdmissionError("unsupported scheduler GPU numbering profile")
    names = {"nvidia" + physical, "nvidiactl", "nvidia-uvm"}
    origin = record.get("host_origin")
    if type(origin) is not dict or type(origin.get("host_nodes")) is not dict or set(origin["host_nodes"]) != names:
        raise RuntimeAdmissionError("sealed record lacks exact selected host device origin")
    for name, expected in origin["host_nodes"].items():
        if type(expected) is not list or len(expected) != 10 or any(type(item) is not int for item in expected):
            raise RuntimeAdmissionError("exact host device stat tuple required")
        metadata = _path("/dev/" + name).lstat()
        current = [getattr(metadata, field) for field in (
            "st_dev", "st_ino", "st_mode", "st_uid", "st_gid", "st_rdev", "st_nlink",
            "st_size", "st_mtime_ns", "st_ctime_ns")]
        if (not stat.S_ISCHR(metadata.st_mode)
                or any(current[index] != expected[index] for index in (0, 1, 2, 5, 6, 7, 8, 9))):
            raise RuntimeAdmissionError("inner device differs from protected host-origin inode")


def allocation_mapping_profile(policy):
    """Select optional source only from the independently supplied allocation policy."""
    # pylint: disable=too-many-boolean-expressions
    fields = {"version", "profile", "host_python", "container_python", "srun", "cgroup_conf_path",
              "cgroup_policy", "support_nodes", "cleanup_seconds"}
    if policy is None:
        return None
    if (type(policy) is dict and set(policy) == fields and type(policy.get("version")) is int
            and policy["version"] == 1 and policy.get("profile") == "slurm-physical-ordinal-or-preserved-cuda-zero-v1"):
        return None
    if type(policy) is dict and policy.get("profile") in {TRUSTED_SCHEDULER_MAPPING_PROFILE, TRUSTED_SCHEDULER_SET_PROFILE}:
        multiple = policy["profile"] == TRUSTED_SCHEDULER_SET_PROFILE
        if (set(policy) != fields | {"cuda_mapping"} | ({"device_count"} if multiple else set())
                or type(policy.get("version")) is not int or policy["version"] != (4 if multiple else 3)):
            raise RuntimeAdmissionError("exact independent trusted scheduler mapping policy required")
        if multiple and (type(policy["device_count"]) is not int or not 2 <= policy["device_count"] <= 8):
            raise RuntimeAdmissionError("explicit bounded device-set cardinality required")
        mapping = policy["cuda_mapping"]
        if (type(mapping) is not dict or set(mapping) != {
                "trusted_scheduler_selection", "cuda_library_path", "nvml_library_path", "maximum_seconds"}
                or mapping["trusted_scheduler_selection"] is not True
                or type(mapping["maximum_seconds"]) is not int or not 1 <= mapping["maximum_seconds"] <= 30):
            raise RuntimeAdmissionError("explicit bounded scheduler-selection delegation required")
        _mapping_paths([mapping["cuda_library_path"], mapping["nvml_library_path"]])
        return policy["profile"]
    if (type(policy) is not dict or set(policy) != fields | {"physical_mapping"}
            or type(policy.get("version")) is not int or policy["version"] != 2
            or policy.get("profile") != PHYSICAL_MAPPING_PROFILE):
        raise RuntimeAdmissionError("exact independent physical mapping policy required")
    mapping = policy["physical_mapping"]
    if (type(mapping) is not dict or set(mapping) != {
            "slurm_conf", "gres_conf", "expected_physical_gpu_count", "nvml_library_path", "maximum_seconds"}
            or type(mapping["expected_physical_gpu_count"]) is not int
            or not 1 <= mapping["expected_physical_gpu_count"] <= 64
            or type(mapping["maximum_seconds"]) is not int or not 1 <= mapping["maximum_seconds"] <= 30):
        raise RuntimeAdmissionError("bounded independently prepared mapping controls required")
    paths = []
    for name in ("slurm_conf", "gres_conf"):
        row = mapping[name]
        if (type(row) is not dict or set(row) != {"path", "sha256", "bytes"}
                or type(row["bytes"]) is not int or not 1 <= row["bytes"] <= 128 * 1024
                or type(row["sha256"]) is not str or re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) is None):
            raise RuntimeAdmissionError("bounded exact complete mapping source required")
        paths.append(row["path"])
    paths.append(mapping["nvml_library_path"])
    _mapping_paths(paths)
    return PHYSICAL_MAPPING_PROFILE


def _mapping_paths(paths):
    """Validate declaration paths without importing an SDK or observing local files."""
    # pylint: disable=too-many-boolean-expressions
    for value in paths:
        if (type(value) is not str or not 1 <= len(value) <= 4096 or not value.isascii()
                or any(ord(char) <= 32 or ord(char) == 127 or char in "\\,:{}" for char in value)):
            raise RuntimeAdmissionError("canonical public mapping path required")
        path = Path(value)
        if (not path.is_absolute() or path.anchor != "/" or str(path) != value or value == "/"
                or ".." in path.parts or path.parts[1] in {"proc", "sys", "dev"}):
            raise RuntimeAdmissionError("canonical public mapping path required")
    parsed = [Path(value) for value in paths]
    if any(left == right or left in right.parents or right in left.parents
           for index, left in enumerate(parsed) for right in parsed[index + 1:]):
        raise RuntimeAdmissionError("distinct non-covering mapping paths required")


def physical_mapping_enabled(policy):
    """Select the unchanged full-node NVML profile only."""
    return allocation_mapping_profile(policy) == PHYSICAL_MAPPING_PROFILE


def trusted_scheduler_mapping_enabled(policy):
    """Select explicit scheduler-delegated CUDA identity, never infer it from device evidence."""
    return allocation_mapping_profile(policy) in {TRUSTED_SCHEDULER_MAPPING_PROFILE, TRUSTED_SCHEDULER_SET_PROFILE}


def validate_mapped_binding(value, policy):
    """Join the explicitly selected identity profile without equating scheduler index and minor."""
    # pylint: disable=too-many-boolean-expressions
    profile = allocation_mapping_profile(policy)
    if profile is None:
        raise RuntimeAdmissionError("mapped binding requires independent opt-in")
    physical = value.get("physical_selector")
    resolved = value.get("resolved_device")
    if profile == TRUSTED_SCHEDULER_SET_PROFILE:
        return _validate_mapped_set(value, policy)
    if profile == PHYSICAL_MAPPING_PROFILE:
        if (type(physical) is not str or re.fullmatch(r"0|[1-9][0-9]{0,2}", physical) is None
                or int(physical) >= policy["physical_mapping"]["expected_physical_gpu_count"]
                or type(value.get("scheduler_cuda_token")) is not str
                or value["scheduler_cuda_token"] not in {physical, "0"}
                or "selection_authority" in value or "scheduler_cuda_device_order" in value):
            raise RuntimeAdmissionError("exact full-node scheduler mapping required")
    else:
        _validate_scheduler_selection(value)
    if (type(physical) is not str or re.fullmatch(r"0|[1-9][0-9]{0,2}", physical) is None
            or int(physical) > 253
            or type(resolved) is not dict or set(resolved) != {
                "profile", "name", "major", "minor", "pci_bus_id", "uuid", "evidence_sha256"}
            or resolved["profile"] != profile
            or type(resolved["major"]) is not int or resolved["major"] <= 0
            or type(resolved["minor"]) is not int or not 0 <= resolved["minor"] <= 253
            or resolved["name"] != "nvidia" + str(resolved["minor"])
            or type(resolved["uuid"]) is not str
            or re.fullmatch(r"GPU-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", resolved["uuid"]) is None
            or value.get("runtime_cuda_token") != resolved["uuid"]
            or type(resolved["evidence_sha256"]) is not str
            or re.fullmatch(r"[0-9a-f]{64}", resolved["evidence_sha256"]) is None):
        raise RuntimeAdmissionError("exact mapped scheduler and physical UUID binding required")
    pci = resolved["pci_bus_id"]
    if (type(pci) is not str or re.fullmatch(r"[0-9a-f]{4,8}:[0-9a-f]{2}:[0-1][0-9a-f]\.[0-7]", pci) is None
            or pci.split(":", 1)[0] != f"{int(pci.split(':', 1)[0], 16):04x}"):
        raise RuntimeAdmissionError("canonical mapped physical PCI identity required")
    return resolved


def _validate_mapped_set(value, policy):
    """Independently verify the complete set and each member using the scalar verifier."""
    count = policy["device_count"]
    resolved = value.get("resolved_device")
    if (type(resolved) is not dict or set(resolved) != {"profile", "devices", "evidence_sha256"}
            or resolved["profile"] != TRUSTED_SCHEDULER_SET_PROFILE
            or type(resolved["devices"]) is not list or len(resolved["devices"]) != count):
        raise RuntimeAdmissionError("exact policy-bound multi-device identity required")
    physical, scheduler, runtime = [], [], []
    for name, target in (("physical_selector", physical), ("scheduler_cuda_token", scheduler),
                         ("runtime_cuda_token", runtime)):
        token = value.get(name)
        if type(token) is not str:
            raise RuntimeAdmissionError("exact GPU-set token required")
        target.extend(token.split(","))
        if len(target) != count or len(set(target)) != count:
            raise RuntimeAdmissionError("GPU-set token count or uniqueness differs")
    if len({token.startswith("GPU-") for token in scheduler}) != 1:
        raise RuntimeAdmissionError("mixed scheduler GPU identifiers are unsupported")
    scalar_policy = {key: item for key, item in policy.items() if key != "device_count"}
    scalar_policy.update(version=3, profile=TRUSTED_SCHEDULER_MAPPING_PROFILE)
    for index, row in enumerate(resolved["devices"]):
        scalar = {**value, "physical_selector": physical[index], "scheduler_cuda_token": scheduler[index],
                  "runtime_cuda_token": runtime[index], "resolved_device": row}
        validate_mapped_binding(scalar, scalar_policy)
        if row["evidence_sha256"] != resolved["evidence_sha256"]:
            raise RuntimeAdmissionError("GPU-set member provenance differs")
    for field in ("name", "minor", "pci_bus_id", "uuid"):
        if len({row[field] for row in resolved["devices"]}) != count:
            raise RuntimeAdmissionError("duplicate GPU-set physical identity")
    return resolved


def mapped_device_rows(resolved):
    """Expose members only after the caller validates the independent mapping policy."""
    return resolved["devices"] if resolved.get("profile") == TRUSTED_SCHEDULER_SET_PROFILE else [resolved]


def validate_mapped_kernel(kernel, resolved):
    """Join every complete kernel proof to the independent ordered physical identities."""
    rows = mapped_device_rows(resolved)
    if len(rows) > 1:
        if (type(kernel) is not dict or set(kernel) != {"profile", "devices"}
                or kernel["profile"] != TRUSTED_SCHEDULER_SET_PROFILE
                or type(kernel["devices"]) is not list or len(kernel["devices"]) != len(rows)):
            raise RuntimeAdmissionError("complete GPU-set kernel proof required")
        proofs = kernel["devices"]
    else:
        proofs = [kernel]
    for proof, row in zip(proofs, rows):
        if (
            type(proof) is not dict
        ):
            raise RuntimeAdmissionError("mapped kernel PCI/UUID/minor observations differ")
        if (
            proof.get("pci_bus_id") != row["pci_bus_id"]
            or proof.get("gpu_uuid") != row["uuid"]
            or proof.get("device_name") != row["name"]
        ):
            raise RuntimeAdmissionError("mapped kernel PCI/UUID/minor observations differ")
        if (
            type(proof.get("device_minor")) is not int
            or proof["device_minor"] != row["minor"]
        ):
            raise RuntimeAdmissionError("mapped kernel PCI/UUID/minor observations differ")
    return proofs


def _validate_scheduler_selection(value):
    """Require the sealed original scheduler CUDA context and explicit delegated authority."""
    # pylint: disable=too-many-boolean-expressions
    token = value.get("scheduler_cuda_token")
    order = value.get("scheduler_cuda_device_order")
    numeric = (type(token) is str and re.fullmatch(r"0|[1-9][0-9]{0,2}", token) is not None
               and int(token) <= 253)
    uuid = (type(token) is str
            and re.fullmatch(r"GPU-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", token) is not None)
    if (value.get("selection_authority") != "delegated_scheduler_selection"
            or "scheduler_cuda_device_order" not in value
            or order is not None and (type(order) is not str or order not in {"FASTEST_FIRST", "PCI_BUS_ID"})
            or not (numeric or uuid)):
        raise RuntimeAdmissionError("exact captured scheduler CUDA visibility and order required")


def validate_mapped_nodes(nodes, resolved):
    """Require the exact observed selected inode's major/minor, independently of scheduler numbering."""
    rows = mapped_device_rows(resolved)
    if type(nodes) is not dict or set(nodes) != {row["name"] for row in rows} | {"nvidiactl", "nvidia-uvm"}:
        raise RuntimeAdmissionError("exact mapped selected device observations required")
    for row in nodes.values():
        if (type(row) is not list or len(row) != 10 or any(type(item) is not int for item in row)
                or not stat.S_ISCHR(row[2])):
            raise RuntimeAdmissionError("exact mapped character-device observation required")
    for row in rows:
        device = nodes[row["name"]][5]
        try:
            pair = os.major(device), os.minor(device)
        except (OverflowError, ValueError) as exc:
            raise RuntimeAdmissionError("mapped device number is invalid") from exc
        if pair != (row["major"], row["minor"]):
            raise RuntimeAdmissionError("mapped selected observation differs from physical major/minor")


def bootstrap_module_names(policy=None, *, allocation_policy=None):
    """Select the finite closure only from independently prepared policy, never bundle metadata."""
    profile = allocation_mapping_profile(allocation_policy)
    modules = (*BOOTSTRAP_MODULES, PHYSICAL_MAPPING_BOOTSTRAP_MODULE) if profile else BOOTSTRAP_MODULES
    if profile in {TRUSTED_SCHEDULER_MAPPING_PROFILE, TRUSTED_SCHEDULER_SET_PROFILE}:
        modules += (TRUSTED_SCHEDULER_MAPPING_BOOTSTRAP_MODULE,)
    if policy is None:
        return modules
    fields = {"version", "profile", "constructor_capabilities", "bubblewrap",
              "overlay_control", "kernel_control", "cleanup_seconds"}
    if type(policy) is dict and type(policy.get("version")) is int and policy["version"] == 2:
        fields.add("checkpoint_resume")
    if (type(policy) is not dict or set(policy) != fields or type(policy["version"]) is not int
            or policy["version"] not in {1, 2} or policy["profile"] != "mapped-zero-same-userns-private-proc-v1"):
        raise RuntimeAdmissionError("exact independently supplied bootstrap policy required")
    if policy["version"] == 2:
        record = policy["checkpoint_resume"]
        if type(record) is not dict or set(record) != {"path", "sha256", "bytes"}:
            raise RuntimeAdmissionError("exact bounded independently pinned checkpoint manifest required")
        if (type(record["path"]) is not str or type(record["bytes"]) is not int
                or not 1 <= record["bytes"] <= 1024 ** 2 or type(record["sha256"]) is not str
                or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None):
            raise RuntimeAdmissionError("exact bounded independently pinned checkpoint manifest required")
        path = Path(record["path"])
        if (not path.is_absolute() or path.anchor != "/" or str(path) != record["path"]
                or record["path"] == "/" or ".." in path.parts):
            raise RuntimeAdmissionError("canonical non-pseudo checkpoint manifest path required")
        if (len(record["path"].encode()) > 4096
                or any(ord(char) < 32 or ord(char) == 127 or char in "\\\\,:" for char in record["path"])
                or any(path.is_relative_to(root) for root in ("/proc", "/sys", "/dev"))):
            raise RuntimeAdmissionError("canonical non-pseudo checkpoint manifest path required")
        return (*modules, CHECKPOINT_BOOTSTRAP_MODULE)
    return modules


def _bootstrap_reader(raw, pins, *, checkpoint_policy=None, allocation_policy=None):
    """Authenticate every module before compiling any; never import an ambient SDK package."""
    # Executing independently pinned source is the explicit finite SDK ABI.
    # pylint: disable=too-many-boolean-expressions,exec-used
    prefix = "tao_sdk.platforms.slurm."
    expected_modules = bootstrap_module_names(checkpoint_policy, allocation_policy=allocation_policy)
    bundle = document(raw)
    if (type(bundle) is not dict or set(bundle) != {"version", "modules", "contract", "context"}
            or type(bundle["version"]) is not int or bundle["version"] != 3
            or canonical(bundle) != raw or type(pins) is not dict
            or set(pins) != {prefix + name for name in expected_modules}):
        raise RuntimeAdmissionError("exact independently pinned v3 source bundle required")
    if checkpoint_policy is not None and (type(bundle["contract"]) is not dict
                                          or bundle["contract"].get("bootstrap_policy") != checkpoint_policy):
        raise RuntimeAdmissionError("checkpoint bundle policy differs from independent preparation")
    if allocation_policy is not None and (type(bundle["contract"]) is not dict
                                          or bundle["contract"].get("allocation_policy") != allocation_policy):
        raise RuntimeAdmissionError("allocation bundle policy differs from independent preparation")
    modules = bundle["modules"]
    if type(modules) is not list or len(modules) != len(expected_modules):
        raise RuntimeAdmissionError("v3 bootstrap source closure differs")
    for expected, row in zip(expected_modules, modules):
        if (type(row) is not list or len(row) != 2 or row[0] != expected
                or type(row[1]) is not str or not 0 < len(row[1].encode()) <= 256 * 1024
                or hashlib.sha256(row[1].encode()).hexdigest() != pins[prefix + expected]):
            raise RuntimeAdmissionError("v3 bootstrap module differs from independent source pin")
    package_name = "_tao_discovery_pinned_sdk_v3"
    if any(name == package_name or name.startswith(package_name + ".") for name in sys.modules):
        raise RuntimeAdmissionError("v3 bootstrap package already exists")
    package = types.ModuleType(package_name)
    package.__path__ = []
    sys.modules[package_name] = package
    try:
        for name, source in modules:
            full_name = package_name + "." + name
            module = types.ModuleType(full_name)
            module.__package__ = package_name
            sys.modules[full_name] = module
            setattr(package, name, module)
            exec(compile(source, "<independently-pinned-sdk-v3/" + name + ">", "exec"), module.__dict__)
        return package.same_userns_record.read_current_admission
    finally:
        # A returned function retains its globals; no subsequent ambient import
        # can silently reuse this transient package after verification.
        for name in list(sys.modules):
            if name == package_name or name.startswith(package_name + "."):
                del sys.modules[name]


def verify_same_userns_devices(value, *, contract_sha256, worker_argv):
    """Read the actual immutable current-child descriptor using independently pinned SDK source."""
    # pylint: disable=too-many-boolean-expressions
    raw = read_regular(BOOTSTRAP_SOURCE_PATH, maximum=4 * 1024 ** 2, contents=True)
    policy = value["runtime"]["bootstrap_policy"]
    allocation_policy = value["runtime"]["allocation_policy"]
    mapped = allocation_mapping_profile(allocation_policy) is not None
    arguments = {"checkpoint_policy": policy} if policy["version"] == 2 or mapped else {}
    if mapped:
        arguments["allocation_policy"] = allocation_policy
    reader = _bootstrap_reader(raw, value["runtime"]["bootstrap_module_sha256"], **arguments)
    image = value["runtime"]["image"]
    expected = {
        "runtime_namespace_sha256": value["namespace_sha256"],
        "runtime_contract_sha256": contract_sha256,
        "recipe_content_hash": value["recipe_identity"]["content_hash"],
        "source_identity": hashlib.sha256(canonical({
            "source_revision": value["recipe_identity"]["source_revision"],
            "recipe_content_hash": value["recipe_identity"]["content_hash"],
        })).hexdigest(),
        "image_identity": image, "image": image["reference"] if image["kind"] == "oci" else image["path"],
    }
    try:
        admission, _digest = reader(expected)
    except (ValueError, OSError) as exc:
        raise RuntimeAdmissionError("current-child v3 allocation admission failed") from exc
    if admission.get("bootstrap_source_sha256") != hashlib.sha256(raw).hexdigest():
        raise RuntimeAdmissionError("v3 public bootstrap source differs from host-authorized bytes")
    if admission.get("authorized_workload_argv_sha256") != hashlib.sha256(canonical(worker_argv)).hexdigest():
        raise RuntimeAdmissionError("v3 current worker differs from authorized workload argv")
    physical = admission.get("physical_selector")
    resolved = validate_mapped_binding(admission, allocation_policy) if mapped else None
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != admission.get("runtime_cuda_token")
            or not mapped and (type(physical) is not str or re.fullmatch(r"0|[1-9][0-9]{0,2}", physical) is None
                               or int(physical) > 253 or admission.get("runtime_cuda_token") not in {physical, "0"}
                               or any(key in admission for key in (
                                   "resolved_device", "scheduler_cuda_token", "selection_authority",
                                   "scheduler_cuda_device_order")))):
        raise RuntimeAdmissionError("v3 runtime CUDA token differs from admitted allocation")
    nodes = admission.get("current_child", {}).get("nodes")
    device_names = {row["name"] for row in mapped_device_rows(resolved)} if mapped else {"nvidia" + physical}
    if type(nodes) is not dict or set(nodes) != device_names | {"nvidiactl", "nvidia-uvm"}:
        raise RuntimeAdmissionError("v3 actual current-child device observations required")
    if mapped:
        validate_mapped_nodes(nodes, resolved)
        validate_mapped_kernel(admission.get("kernel"), resolved)
    for name, expected_node in nodes.items():
        if (type(expected_node) is not list or len(expected_node) != 10
                or any(type(item) is not int for item in expected_node)):
            raise RuntimeAdmissionError("v3 exact host-rendered current-child device tuple required")
        metadata = _path("/dev/" + name).lstat()
        actual = [getattr(metadata, key) for key in (
            "st_dev", "st_ino", "st_mode", "st_uid", "st_gid", "st_rdev", "st_nlink",
            "st_size", "st_mtime_ns", "st_ctime_ns")]
        if (not stat.S_ISCHR(metadata.st_mode)
                or any(actual[index] != expected_node[index] for index in (0, 1, 2, 5, 6, 7, 8, 9))):
            raise RuntimeAdmissionError("v3 selected current device differs from admitted inode")


def verify_runtime(value, *, require_readonly=True):
    """Validate exact image inputs before executable handoff; return no permission token."""
    # pylint: disable=too-many-boolean-expressions
    fields = {"version", "kind", "namespace_sha256", "provider_binding", "runtime", "argv", "cwd",
              "shared_readonly_files", "worker_sha256", "recipe_identity"}
    version = value.get("version") if type(value) is dict else None
    if version in {2, 3}:
        fields.add("runtime_projection_sha256")
    if (type(value) is not dict or set(value) != fields or type(value["version"]) is not int
            or version not in {1, 2, 3} or value["kind"] != f"authenticated_remote_runtime_preparation_v{version}"):
        raise RuntimeAdmissionError("exact versioned remote preparation required")
    runtime = value["runtime"]
    digest_key = "runtime_projection_sha256" if version in {2, 3} else "namespace_sha256"
    if hashlib.sha256(canonical(runtime)).hexdigest() != value[digest_key]:
        raise RuntimeAdmissionError("remote namespace declaration changed")
    if version in {2, 3} and (runtime.get("version") != version
                              or "controlled_inputs" in runtime or "external_files" in runtime):
        raise RuntimeAdmissionError("controlled inventory metadata is forbidden in the child runtime projection")
    binding = value["provider_binding"]
    binding_fields = {"image", "backend_identity", "source_revision", "adapter_fingerprint",
                      "problem_fingerprint", "budget_fingerprint", "namespace_sha256",
                      "options_fingerprint", "workspace_root", "execution_seed", "timeout_seconds",
                      "runtime_admitted"}
    if (type(binding) is not dict or set(binding) != binding_fields
            or binding.get("namespace_sha256") != value["namespace_sha256"]
            or binding.get("image") != runtime.get("image") or binding.get("runtime_admitted") is not False
            or any(binding.get(name) != runtime.get(name) for name in (
                "backend_identity", "source_revision", "adapter_fingerprint", "problem_fingerprint",
                "budget_fingerprint"))):
        raise RuntimeAdmissionError("prepared provider/image identity changed")
    recipe = value["recipe_identity"]
    if (type(recipe) is not dict or set(recipe) != {"recipe_id", "content_hash", "source_revision"}
            or any(type(item) is not str or not item for item in recipe.values())
            or re.fullmatch(r"[0-9a-f]{64}", recipe["content_hash"]) is None):
        raise RuntimeAdmissionError("actual compiled recipe identity is missing")
    files = runtime.get("files")
    if type(files) is not dict or not 1 <= len(files) <= 21000:
        raise RuntimeAdmissionError("bounded complete runtime inventory required")
    if any(type(row) is not dict or set(row) != {"sha256", "bytes"}
           or type(row["bytes"]) is not int or row["bytes"] < 0 for row in files.values()):
        raise RuntimeAdmissionError("exact runtime regular-file rows required")
    maximum = runtime.get("maximum_file_bytes")
    total_limit = runtime.get("maximum_total_bytes")
    if (type(maximum) is not int or not 0 < maximum <= 1024 ** 3
            or type(total_limit) is not int or not 0 < total_limit <= 8 * 1024 ** 3
            or sum(row["bytes"] for row in files.values()) > total_limit):
        raise RuntimeAdmissionError("finite actual runtime capacities required")
    argv = value["argv"]
    if (type(argv) is not list or not argv or any(type(token) is not str or "\x00" in token for token in argv)
            or argv[0] not in runtime.get("executables", ()) or argv[0] not in files):
        raise RuntimeAdmissionError("actual executable is outside declared runtime")
    for path, row in files.items():
        if not any(Path(path).is_relative_to(root) for root in ("/usr", "/opt")):
            raise RuntimeAdmissionError("runtime input is outside declared image domain")
        read_regular(path, maximum=maximum, expected=row, require_readonly=require_readonly)
    shared = value["shared_readonly_files"]
    if (type(shared) is not dict or len(shared) > 100000
            or any(type(row) is not dict or set(row) != {"sha256", "bytes"}
                   or type(row["bytes"]) is not int or not 0 <= row["bytes"] <= 64 * 1024 ** 3
                   for row in shared.values())
            or sum(row["bytes"] for row in shared.values()) > 256 * 1024 ** 3):
        raise RuntimeAdmissionError("bounded exact shared-input inventory required")
    for path, row in shared.items():
        read_regular(path, maximum=row["bytes"], expected=row, require_readonly=require_readonly)
    for path, row in runtime["device_nodes"].items():
        verify_device(path, row)
    if not _path(value["cwd"]).is_dir():
        raise RuntimeAdmissionError("exact current output directory required")


def worker_executable(runtime, workload_executable):
    """Select only the operator-pinned Python; preserve legacy Python entrypoints."""
    policy = runtime.get("allocation_policy")
    if policy is None:
        return workload_executable
    interpreter = policy.get("container_python") if type(policy) is dict else None
    if (type(interpreter) is not dict or type(interpreter.get("path")) is not str
            or interpreter["path"] not in runtime.get("executables", ())
            or runtime.get("files", {}).get(interpreter["path"], {}).get("sha256")
            != interpreter.get("sha256")
            or not re.fullmatch(r"[0-9a-f]{64}", str(interpreter.get("sha256", "")))):
        raise RuntimeAdmissionError("worker interpreter differs from the pinned image executable")
    return interpreter["path"]


def main(arguments=None):
    """Reauthenticate actual files then exec the original argv, with no shell or fallback."""
    if not sys.flags.isolated or not sys.flags.no_site or not sys.dont_write_bytecode:
        raise RuntimeAdmissionError("remote runtime verifier requires Python -I -S -B")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--contract", required=True)
    parser.add_argument("--contract-sha256", required=True)
    args = parser.parse_args(arguments)
    raw = read_regular(args.contract, maximum=16 * 1024 * 1024, contents=True)
    if hashlib.sha256(raw).hexdigest() != args.contract_sha256:
        raise RuntimeAdmissionError("independent runtime contract pin changed")
    value = document(raw)
    if read_regular(str(Path(__file__).absolute()), maximum=1024 * 1024) != value["worker_sha256"]:
        raise RuntimeAdmissionError("remote runtime verifier source changed")
    verify_runtime(value)
    interpreter = worker_executable(value["runtime"], value["argv"][0])
    if value["runtime"].get("allocation_policy") is not None:
        if value["version"] == 3:
            verify_same_userns_devices(value, contract_sha256=args.contract_sha256, worker_argv=[
                interpreter, "-I", "-S", "-B", str(Path(__file__).absolute()),
                "--contract", args.contract, "--contract-sha256", args.contract_sha256,
            ])
        else:
            verify_allocated_devices(value, contract_sha256=args.contract_sha256)
    if read_regular(args.contract, maximum=16 * 1024 * 1024) != args.contract_sha256:
        raise RuntimeAdmissionError("runtime contract changed before handoff")
    os.chdir(value["cwd"])
    os.execv(value["argv"][0], value["argv"])


if __name__ == "__main__":
    main()
