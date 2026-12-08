# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Finite operator-only v3 bootstrap declarations, never runtime admission."""

# Keep exact conjunctive protocol schemas together for review.
# pylint: disable=too-many-boolean-expressions

from pathlib import PurePosixPath
from decimal import Decimal
import re

from tao_automl.discovery.remote_runtime_worker import (
    BOOTSTRAP_MODULES, CHECKPOINT_BOOTSTRAP_MODULE, bootstrap_module_names,
    PHYSICAL_MAPPING_BOOTSTRAP_MODULE, PHYSICAL_MAPPING_PROFILE, allocation_mapping_profile,
    TRUSTED_SCHEDULER_MAPPING_BOOTSTRAP_MODULE, TRUSTED_SCHEDULER_MAPPING_PROFILE,
    TRUSTED_SCHEDULER_SET_PROFILE, validate_mapped_binding, validate_mapped_nodes,
    validate_mapped_kernel,
)
from tao_automl.discovery.schema import canonical_hash


PROTOCOL = "authenticated-remote-sandbox-v3"
PROFILE = "mapped-zero-same-userns-private-proc-v1"
CHECKPOINT_FEATURE = "fixed-checkpoint-resume-child-seals-v1"
MODULE_PREFIX = "tao_sdk.platforms.slurm."
BOOTSTRAP_SOURCE_MODULES = frozenset(MODULE_PREFIX + name for name in BOOTSTRAP_MODULES)
CONTROL_SOURCE_MODULES = frozenset(
    MODULE_PREFIX + name for name in (*BOOTSTRAP_MODULES, "same_userns_launcher")
    if name.startswith("same_userns_")
)
CHECKPOINT_SOURCE_MODULE = MODULE_PREFIX + CHECKPOINT_BOOTSTRAP_MODULE
PHYSICAL_MAPPING_SOURCE_MODULE = MODULE_PREFIX + PHYSICAL_MAPPING_BOOTSTRAP_MODULE
PHYSICAL_MAPPING_FEATURE = PHYSICAL_MAPPING_PROFILE
TRUSTED_SCHEDULER_MAPPING_SOURCE_MODULE = MODULE_PREFIX + TRUSTED_SCHEDULER_MAPPING_BOOTSTRAP_MODULE
TRUSTED_SCHEDULER_MAPPING_FEATURE = TRUSTED_SCHEDULER_MAPPING_PROFILE
TRUSTED_SCHEDULER_SET_FEATURE = TRUSTED_SCHEDULER_SET_PROFILE


def physical_mapping_enabled(policy):
    """Preserve the existing public full-node profile predicate without widening its meaning."""
    return allocation_mapping_profile(policy) == PHYSICAL_MAPPING_PROFILE


def validate_bootstrap_policy(value):
    """Require independently pinned construction tools, controls and finite cleanup."""
    # Keep the SDK ABI explicit without importing optional SDK runtime modules.
    fields = {"version", "profile", "constructor_capabilities", "bubblewrap",
              "overlay_control", "kernel_control", "cleanup_seconds"}
    if type(value) is dict and type(value.get("version")) is int and value["version"] == 2:
        fields.add("checkpoint_resume")
    if (type(value) is not dict or set(value) != fields
            or type(value["version"]) is not int or value["version"] not in {1, 2}
            or value["profile"] != PROFILE):
        raise ValueError("exact supported v3 bootstrap policy required")
    capabilities = value["constructor_capabilities"]
    if (type(capabilities) is not list or any(type(item) is not int for item in capabilities)
            or capabilities != [8, 12, 21]):
        raise ValueError("exact namespace-local constructor capabilities required")
    if type(value["cleanup_seconds"]) is not int or not 1 <= value["cleanup_seconds"] <= 30:
        raise ValueError("finite integer bootstrap cleanup allowance required")
    paths = []
    inputs = [("bubblewrap", 64 * 1024 ** 2),
              ("overlay_control", 4 * 1024 ** 2), ("kernel_control", 4 * 1024 ** 2)]
    if value["version"] == 2:
        inputs.append(("checkpoint_resume", 1024 ** 2))
    for name, maximum in inputs:
        row = value[name]
        if type(row) is not dict or set(row) != {"path", "sha256", "bytes"}:
            raise ValueError("exact bootstrap file identity required")
        path = row["path"]
        if (type(path) is not str or len(path.encode()) > 4096
                or any(ord(char) < 32 or ord(char) == 127 or char in "\\,:" for char in path)):
            raise ValueError("bounded canonical bootstrap path required")
        item = PurePosixPath(path)
        if (not item.is_absolute() or item.anchor != "/" or str(item) != path
                or path == "/" or ".." in item.parts
                or any(item.is_relative_to(root) for root in ("/proc", "/sys", "/dev"))):
            raise ValueError("bootstrap inputs cannot alias paths or use pseudo-filesystems")
        if (type(row["sha256"]) is not str or re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) is None
                or type(row["bytes"]) is not int or not 1 <= row["bytes"] <= maximum):
            raise ValueError("exact bootstrap file hash and finite size required")
        paths.append(item)
    if any(left.is_relative_to(right) or right.is_relative_to(left)
           for index, left in enumerate(paths) for right in paths[index + 1:]):
        raise ValueError("bootstrap inputs must be distinct non-covering files")


def validate_bootstrap_modules(value, policy=None, *, allocation_policy=None):
    """Pin the complete finite reader closure before any supplied source can execute."""
    if policy is not None:
        validate_bootstrap_policy(policy)
    expected = {MODULE_PREFIX + name for name in bootstrap_module_names(policy, allocation_policy=allocation_policy)}
    if (type(value) is not dict or set(value) != expected
            or any(type(digest) is not str or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                   for digest in value.values())):
        raise ValueError("exact independently pinned v3 bootstrap module closure required")


def _memory_ancestors(path):
    """Enumerate the job and every ancestor through the full controller root."""
    value = PurePosixPath(path)
    if not value.is_absolute() or str(value) != path or ".." in value.parts or len(value.parts) > 64:
        raise ValueError("bounded exact job memory hierarchy required")
    return [str(value), *(str(parent) for parent in value.parents)]


def validate_memory_receipt(value, requested, job):
    """Validate full effective-ancestor arithmetic; host origin is authenticated separately."""
    if (type(requested) is not int or not 2 ** 20 <= requested <= 2 ** 50 or requested % (2 ** 20)):
        raise ValueError("exact positive MiB-aligned per-node memory ceiling required")
    fields = {"version", "scope", "job_id", "mode", "requested_bytes", "effective_bytes", "job_cgroup",
              "cgroup_sha256", "mountinfo_sha256", "ancestor_limits"}
    if (requested is None or type(value) is not dict or set(value) != fields
            or type(value["version"]) is not int or value["version"] != 1
            or value["scope"] != "slurm-job-per-node-hard-memory-v1" or value["job_id"] != job
            or value["mode"] not in {"v1", "v2"} or type(value["requested_bytes"]) is not int
            or value["requested_bytes"] != requested or type(value["effective_bytes"]) is not int
            or not 0 < value["effective_bytes"] <= requested
            or type(value["job_cgroup"]) is not str
            or value["job_cgroup"].split("/").count("job_" + job) != 1
            or not value["job_cgroup"].endswith("/job_" + job)):
        raise ValueError("exact per-node hard memory receipt required")
    for name in ("cgroup_sha256", "mountinfo_sha256"):
        if type(value[name]) is not str or re.fullmatch("[0-9a-f]{64}", value[name]) is None:
            raise ValueError("exact host kernel memory provenance required")
    records = value["ancestor_limits"]
    if (type(records) is not list or len(records) != len(_memory_ancestors(value["job_cgroup"]))):
        raise ValueError("complete job memory ancestors required")
    finite = []
    for record, path in zip(records, _memory_ancestors(value["job_cgroup"])):
        if (type(record) is not dict or set(record) != {"path", "limit_bytes", "hierarchical"}
                or record["path"] != path or record["hierarchical"] is not True):
            raise ValueError("complete ordered hierarchical memory limits required")
        limit = record["limit_bytes"]
        if value["mode"] == "v2" and path == "/" and limit is not None:
            raise ValueError("the complete cgroup v2 root has no memory.max interface")
        if limit is None:
            if value["mode"] != "v2":
                raise ValueError("only v2 max may omit a finite kernel limit")
        elif type(limit) is not int or not 0 < limit < 2 ** 64:
            raise ValueError("typed positive kernel memory limit required")
        else:
            finite.append(limit)
    if not finite or min(finite) != value["effective_bytes"]:
        raise ValueError("effective hard memory ancestor limit differs")
    return value


def memory_observation(receipt, requested):
    """Independently derive resident memory without treating virtual address space as RAM."""
    if type(requested) is not int or not 2 ** 20 <= requested <= 2 ** 50 or requested % (2 ** 20):
        raise ValueError("exact positive MiB-aligned memory request required")
    values = []
    powers = {"": 0, "K": 1, "M": 2, "G": 3, "T": 4, "P": 5, "E": 6}
    for row in receipt["raw"]["records"]:
        match = re.fullmatch(r"([0-9]{1,20}(?:\.[0-9]{1,6})?)([KMGTPE]?)(?:i?[Bb])?", row["MaxRSS"])
        if match:
            values.append(int(Decimal(match[1]) * (1024 ** powers[match[2]])))
    peak = max(values) if values else None
    return {"requested_bytes": requested, "peak_rss_bytes": peak,
            "within_limit": None if peak is None else peak <= requested}


def validate_admission_receipt(value, contract, scheduler_job_id):
    """Join host-authenticated v3 evidence without reinterpreting a legacy parent receipt."""
    # The host-only token and actual scheduler identity are checked by the
    # surrounding receipt reader. This checks their complete explicit v3 join;
    # it does not claim to observe the now-remote process locally.
    mapping_profile = allocation_mapping_profile(contract.get("allocation_policy"))
    mapped = mapping_profile is not None
    identities = {
        "request_identity", "sdk_job_id", "image", "image_identity", "stage_request_sha256",
        "stage_receipt_sha256", "runtime_namespace_sha256", "runtime_contract_sha256",
        "recipe_content_hash", "source_identity",
    }
    fields = identities | {
        "version", "profile", "contract_sha256", "physical_selector", "runtime_cuda_token",
        "slurm_job_id", "slurm_step_id", "host_origin", "cgroup_binding", "current_child",
        "locator", "locator_sha256", "authorized_workload_argv_sha256", "original_sandbox_argv_sha256",
        "bootstrap_policy_sha256", "bootstrap_source_sha256", "namespace", "kernel", "overlay",
    }
    if mapped:
        fields.update({"scheduler_cuda_token", "resolved_device"})
    memory = contract["hardware"].get("memory_bytes_per_node")
    if memory is not None:
        fields.add("memory_limit")
    if mapping_profile in {TRUSTED_SCHEDULER_MAPPING_PROFILE, TRUSTED_SCHEDULER_SET_PROFILE}:
        fields.update({"selection_authority", "scheduler_cuda_device_order"})
    if (type(value) is not dict or set(value) != fields
            or type(value["version"]) is not int or value["version"] != 3 or value["profile"] != PROFILE
            or contract["protocol"] != PROTOCOL or value["contract_sha256"] != contract["contract_hash"]
            or any(value[name] != contract[name] for name in identities)
            or value["slurm_job_id"] != scheduler_job_id
            or value["original_sandbox_argv_sha256"] != canonical_hash(contract["sandbox_argv"])
            or value["authorized_workload_argv_sha256"] != canonical_hash(contract["sandbox_argv"][-9:])
            or value["bootstrap_policy_sha256"] != canonical_hash(contract["bootstrap_policy"])):
        raise ValueError("same-job v3 admission changed execution lineage")
    if memory is not None:
        proof = validate_memory_receipt(value["memory_limit"], memory, scheduler_job_id)
        if (type(contract["hardware"].get("cpu_memory_bytes")) is not int
                or memory > contract["hardware"]["cpu_memory_bytes"]
                or proof["mode"] != value["cgroup_binding"].get("mode")
                or proof["cgroup_sha256"] != value["current_child"].get("cgroup_sha256")):
            raise ValueError("memory enforcement differs from independent hardware limits")
    for name in ("bootstrap_source_sha256", "locator_sha256"):
        if type(value[name]) is not str or re.fullmatch(r"[0-9a-f]{64}", value[name]) is None:
            raise ValueError("exact v3 immutable record digest required")
    locator = value["locator"]
    if (type(locator) is not dict or canonical_hash(locator) != value["locator_sha256"]
            or any(locator.get(name) != value[name] for name in (
                "version", "profile", "contract_sha256", "request_identity", "runtime_contract_sha256",
                "runtime_namespace_sha256", "authorized_workload_argv_sha256"))):
        raise ValueError("v3 locator differs from current-child admission")
    child, namespace, kernel, overlay = (value[name] for name in ("current_child", "namespace", "kernel", "overlay"))
    if any(type(item) is not dict for item in (child, namespace, kernel, overlay)):
        raise ValueError("complete current-child v3 observations required")
    caps = child.get("capabilities")
    if (type(caps) is not dict or set(caps) != {"CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb"}
            or any(type(item) is not int or item != 0 for item in caps.values())
            or type(child.get("no_new_privileges")) is not int or child["no_new_privileges"] != 1
            or type(child.get("nspid")) is not list or len(child["nspid"]) < 2
            or any(type(pid) is not int or pid < 1 for pid in child["nspid"])
            or type(child.get("host_pid")) is not int or child["nspid"][0] != child["host_pid"]
            or child["nspid"][-1] != 1 or type(namespace.get("private_pid")) is not int
            or namespace["private_pid"] != 1
            or any(namespace.get(key) is not True for key in
                   ("root_readonly", "proc_globals_readonly", "private_network"))
            or namespace.get("affinity_cpu_count") != contract["hardware"]["cpu_count"]):
        raise ValueError("v3 final child isolation observation differs")
    physical = value["physical_selector"]
    resolved = validate_mapped_binding(value, contract["allocation_policy"]) if mapped else None
    if (overlay.get("control_sha256") != contract["bootstrap_policy"]["overlay_control"]["sha256"]
            or type(child.get("namespaces")) is not dict or set(child["namespaces"]) != {"user", "mnt", "pid", "net"}):
        raise ValueError("v3 selected hardware or overlay control lineage differs")
    if mapped:
        proofs = validate_mapped_kernel(kernel, resolved)
        if type(value["host_origin"]) is not dict:
            raise ValueError("v3 mapped kernel identity differs from independent physical binding")
        validate_mapped_nodes(child.get("nodes"), resolved)
        validate_mapped_nodes(value["host_origin"].get("host_nodes"), resolved)
    else:
        if (type(physical) is not str or re.fullmatch(r"0|[1-9][0-9]{0,2}", physical) is None
                or int(physical) > 253 or value["runtime_cuda_token"] not in {physical, "0"}
                or kernel.get("device_name") != "nvidia" + physical
                or type(kernel.get("device_minor")) is not int or kernel["device_minor"] != int(physical)):
            raise ValueError("v3 legacy selected hardware differs")
        proofs = [kernel]
    if len(proofs) != contract["hardware"]["gpu_count_per_node"]:
        raise ValueError("v3 measured GPU count differs from the approved hardware")
    for proof in proofs:
        if (proof.get("model_name") != contract["hardware"]["accelerator_type"]
                or proof.get("control_sha256") != contract["bootstrap_policy"]["kernel_control"]["sha256"]
                or proof.get("mount_namespace") != child["namespaces"]["mnt"]):
            raise ValueError("v3 selected GPU model or namespace lineage differs")
