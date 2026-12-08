# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in, whole-record static evidence routing by authenticated source paths."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from .evidence import EvidenceRecord
from .schema import SchemaValidationError, StrictSchema, canonical_hash, canonical_json


@dataclass(frozen=True, slots=True)
class StaticEvidenceProjection(StrictSchema):
    """Operator-owned source-surface routing, never model-assessed relevance.

    Unlisted roles, unattested records, and non-source records remain shared.
    Unclassified source is shared by default; an operator may opt out for
    explicitly routed roles. Citations and provenance always take priority.
    Byte limits never truncate.
    """

    role_surfaces: Mapping[str, tuple[str, ...]]
    maximum_bytes_per_role: int
    shared_record_ids: tuple[str, ...] = ()
    version: int = 1
    include_unclassified_source: bool = True

    def __post_init__(self) -> None:
        """Reject ambiguous policies and detach their mutable inputs."""
        if type(self.version) is not int or self.version != 1:
            raise SchemaValidationError("static evidence projection requires version 1")
        if type(self.include_unclassified_source) is not bool:
            raise SchemaValidationError("include_unclassified_source must be boolean")
        if (type(self.maximum_bytes_per_role) is not int
                or not 1 <= self.maximum_bytes_per_role <= 67_108_864):
            raise SchemaValidationError("static evidence byte limit must be 1..67108864")
        normalized = {}
        for role, surfaces in self.role_surfaces.items():
            if not isinstance(role, str) or not role or isinstance(surfaces, str):
                raise SchemaValidationError("static evidence roles require surface sequences")
            if any(not isinstance(item, str) or not item for item in surfaces):
                raise SchemaValidationError("static evidence surfaces must be nonempty strings")
            if len(set(surfaces)) != len(surfaces):
                raise SchemaValidationError("static evidence surfaces must be unique")
            normalized[role] = tuple(sorted(surfaces))
        if (isinstance(self.shared_record_ids, str)
                or any(not isinstance(item, str) or not item for item in self.shared_record_ids)
                or len(set(self.shared_record_ids)) != len(self.shared_record_ids)):
            raise SchemaValidationError("static shared record IDs must be unique strings")
        object.__setattr__(self, "role_surfaces", MappingProxyType(normalized))
        object.__setattr__(self, "shared_record_ids", tuple(sorted(self.shared_record_ids)))


def project_static_records(
    policy: StaticEvidenceProjection,
    role: str,
    records: Sequence[EvidenceRecord],
    *,
    surfaces: Mapping[str, Sequence[str]],
    authenticated_ids: frozenset[str],
    required_ids: frozenset[str] = frozenset(),
) -> tuple[tuple[EvidenceRecord, ...], dict]:
    """Route already firewalled records, retaining a complete audit manifest.

    The caller must authenticate the adapter and claimed source attestations
    before passing their IDs. Full records are neither rewritten nor ranked.
    """
    unknown = set().union(*map(set, policy.role_surfaces.values())) - set(surfaces)
    if unknown:
        raise SchemaValidationError(f"static projection names undeclared surfaces: {sorted(unknown)}")
    by_id = {record.record_id: record for record in records}
    if len(by_id) != len(records):
        raise SchemaValidationError("static projection has duplicate record IDs")
    required = set(required_ids)
    inventory = []
    for record in sorted(records, key=lambda item: item.record_id):
        matches = ()
        if record.record_id in authenticated_ids and record.source_attestation is not None:
            path = record.source_attestation.relative_path
            matches = tuple(sorted(
                surface for surface, paths in surfaces.items() if path in paths
            ))
        if record.record_id in required:
            reason = "citation_closure"
        elif record.record_id in policy.shared_record_ids:
            reason = "explicit_shared"
        elif role not in policy.role_surfaces:
            reason = "unprojected_role_shared"
        elif record.record_id not in authenticated_ids:
            reason = "non_source_or_unattested_shared"
        elif not matches:
            reason = ("unclassified_source_shared" if policy.include_unclassified_source
                      else "unclassified_source_omitted")
        elif set(matches) & set(policy.role_surfaces[role]):
            reason = "surface_overlap"
        else:
            reason = "other_surface"
        included = reason not in {"other_surface", "unclassified_source_omitted"}
        stable_record = record.to_dict()
        stable_record.pop("retrieved_at", None)
        size = len(canonical_json(stable_record).encode("utf-8"))
        inventory.append({
            "record_id": record.record_id, "content_hash": record.content_hash,
            "bytes": size, "surfaces": matches, "reason": reason, "included": included,
        })
    decisions = {item["record_id"]: item for item in inventory}
    pending = [item["record_id"] for item in inventory if item["included"]]
    visited = set()
    while pending:
        record_id = pending.pop()
        if record_id in visited:
            continue
        visited.add(record_id)
        for parent in by_id[record_id].derived_from_record_ids:
            if parent in decisions:
                if not decisions[parent]["included"]:
                    decisions[parent]["included"] = True
                    decisions[parent]["reason"] = "provenance_closure"
                pending.append(parent)
    chosen = tuple(by_id[item["record_id"]] for item in inventory if item["included"])
    total = sum(item["bytes"] for item in inventory if item["included"])
    if total > policy.maximum_bytes_per_role:
        raise SchemaValidationError(
            f"static evidence byte cap exceeded for {role}: "
            f"{total} > {policy.maximum_bytes_per_role}; no provider call permitted"
        )
    return tuple(chosen), {
        "version": 1, "policy_sha256": policy.canonical_fingerprint,
        "role": role, "records": inventory, "selected_bytes": total,
        "corpus_sha256": canonical_hash([
            (item.record_id, item.content_hash) for item in sorted(records, key=lambda item: item.record_id)
        ]),
    }
