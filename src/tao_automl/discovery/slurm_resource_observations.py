# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selection observations from already-authenticated same-job terminal evidence.

This is not allocation accounting or a transient disk-peak monitor. The caller
must validate stage/collection receipts against their actual files and validate
the protected worker attestations before invoking this pure projection.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from .schema import canonical_hash


PROTOCOL = "same-job-terminal-artifact-observations-v1"
DISK_SCOPE = (
    "logical regular-file bytes: staged input projections "
    "plus terminal output/attestation projections and their collected copies; "
    "excludes the shared runtime image, controller originals, transport metadata, filesystem overhead "
    "and unobserved transient files; not peak disk usage or a storage quota"
)


def _identity(value: Mapping[str, Any], key: str) -> None:
    if value.get(key) != canonical_hash({k: v for k, v in value.items() if k != key}):
        raise ValueError("terminal resource observation identity differs")


def _bytes(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("terminal resource inventory requires nonnegative integer bytes")
    return value


def terminal_resource_observations(
    stage: Mapping[str, Any],
    collection: Mapping[str, Any],
    attestations: Sequence[Mapping[str, Any]],
    *,
    attestation_digest: str,
) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    """Project hardware identity and a precisely scoped terminal artifact size."""
    request, staged = stage["request"], stage["receipt"]
    _identity(request, "request_sha256")
    _identity(staged, "receipt_sha256")
    _identity(collection, "receipt_sha256")
    manifest = collection["manifest"]
    _identity(manifest, "manifest_sha256")
    # Retain the complete cross-receipt identity join as one auditable refusal point.
    # pylint: disable-next=too-many-boolean-expressions
    if (not attestations or canonical_hash(attestations) != attestation_digest
            or staged["request_sha256"] != request["request_sha256"]
            or collection["request_sha256"] != request["request_sha256"]
            or collection["stage_receipt_sha256"] != staged["receipt_sha256"]
            or manifest["request_sha256"] != request["request_sha256"]
            or manifest["stage_receipt_sha256"] != staged["receipt_sha256"]
            or collection["sdk_job_id"] != request["sdk_job_id"]
            or collection["request_identity"] != request["request_identity"]
            or collection["image"] != request["image"]):
        raise ValueError("terminal resource observations do not share one job identity")
    names = []
    for index, attestation in enumerate(attestations):
        if (attestation["sdk_job_id"] != request["sdk_job_id"]
                or attestation["request_identity"] != request["request_identity"]
                or attestation["contract_hash"] != collection["execution_contract_sha256"]
                or attestation["node_index"] != index):
            raise ValueError("hardware observation belongs to a different execution")
        hardware = attestation["hardware"]
        observed = hardware["observed_accelerator_names"]
        if (not isinstance(observed, list) or not observed
                or len(observed) != hardware["observed_accelerator_count"]
                or any(type(name) is not str or not name.strip() for name in observed)):
            raise ValueError("hardware observation lacks actual accelerator names")
        names.extend(observed)
    if len(set(names)) != 1:
        raise ValueError("terminal hardware observation has heterogeneous accelerator identities")
    image = request["image"]
    if not isinstance(image, Mapping) or image.get("kind") != "artifact":
        raise ValueError("terminal artifact footprint requires a measured pinned image artifact")
    inputs = 0
    outputs = 0
    expected = set()
    for index, projection in enumerate(request["projections"]):
        if projection["role"] == "input":
            inputs += sum(_bytes(item["bytes"]) for item in projection["files"].values())
        elif projection["role"] in {"output", "attestation"}:
            expected.add(str(index))
        else:
            raise ValueError("terminal resource inventory has an unknown projection role")
    if set(manifest["inventories"]) != expected:
        raise ValueError("terminal resource inventory omits or adds an output projection")
    for inventory in manifest["inventories"].values():
        outputs += sum(_bytes(item["bytes"]) for item in inventory.values())
    footprint = {
        "protocol": PROTOCOL,
        "scope": DISK_SCOPE,
        "staged_input_bytes": inputs,
        "terminal_output_bytes": outputs,
        "collected_output_bytes": outputs,
        "stage_request_sha256": request["request_sha256"],
        "collection_receipt_sha256": collection["receipt_sha256"],
    }
    values = {
        "accelerator_type": names[0],
        "disk_bytes": inputs + 2 * outputs,
    }
    provenance = {
        "accelerator_type": "authenticated_same_job_hardware:" + attestation_digest,
        "disk_bytes": "authenticated_terminal_artifact_footprint:" + canonical_hash(footprint),
    }
    evidence = {
        "resource_observation_protocol": PROTOCOL,
        "terminal_artifact_footprint_sha256": canonical_hash(footprint),
        "terminal_artifact_footprint_scope": DISK_SCOPE,
        "terminal_collection_receipt_sha256": collection["receipt_sha256"],
    }
    return values, provenance, evidence
