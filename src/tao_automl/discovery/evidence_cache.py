# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Authenticated restart cache for dynamic evidence queries."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .evidence import (
    EvidenceError,
    EvidenceQuery,
    EvidenceRecord,
    validate_evidence_provenance,
)
from .schema import canonical_hash, canonical_json
from .store import DiscoveryStore


class SQLiteEvidenceQueryCache:
    """Persist exact query-to-record-set mappings in the Discovery store."""

    ARTIFACT_KIND = "evidence_query_result"
    VERSION = 2

    def __init__(self, store: DiscoveryStore, problem_id: str) -> None:
        if not isinstance(store, DiscoveryStore):
            raise TypeError("evidence query cache requires a DiscoveryStore")
        if not isinstance(problem_id, str) or not problem_id.strip():
            raise ValueError("evidence query cache requires a problem ID")
        self.store = store
        self.problem_id = problem_id

    @staticmethod
    def _identity(query: EvidenceQuery, provider_fingerprint: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{64}", provider_fingerprint):
            raise EvidenceError(
                "evidence provider fingerprint must be a lowercase SHA-256 digest"
            )
        return canonical_hash({
            "query": query,
            "provider_fingerprint": provider_fingerprint,
        })

    @staticmethod
    def _validate_records(
        query: EvidenceQuery, records: Sequence[EvidenceRecord],
    ) -> tuple[EvidenceRecord, ...]:
        """Independently enforce the complete query response envelope."""
        typed = tuple(records)
        if len(typed) > query.max_records:
            raise EvidenceError("cached evidence query exceeds its record limit")
        validate_evidence_provenance(typed)
        if any(
            query.allowed_kinds and record.kind not in query.allowed_kinds
            for record in typed
        ):
            raise EvidenceError("cached evidence query contains a disallowed kind")
        size = len(canonical_json([
            record.to_dict() for record in typed
        ]).encode("utf-8"))
        if size > query.max_total_bytes:
            raise EvidenceError("cached evidence query exceeds its byte limit")
        return typed

    def replay(
        self, query: EvidenceQuery, *, provider_fingerprint: str,
    ) -> tuple[EvidenceRecord, ...] | None:
        """Authenticate and return a previously committed record set."""
        query_id = self._identity(query, provider_fingerprint)
        payload = self.store.get_artifact(
            self.problem_id, self.ARTIFACT_KIND, query_id
        )
        if payload is None:
            return None
        expected_fields = {
            "version", "query_fingerprint", "provider_fingerprint", "records",
            "retrieval_allocation_id",
        }
        if set(payload) != expected_fields:
            raise EvidenceError("cached evidence query result has an invalid envelope")
        if (
            payload["version"] != self.VERSION
            or payload["query_fingerprint"] != canonical_hash(query)
            or payload["provider_fingerprint"] != provider_fingerprint
        ):
            raise EvidenceError("cached evidence query result changed identity")
        raw_records = payload["records"]
        if not isinstance(raw_records, list):
            raise EvidenceError("cached evidence query records are invalid")
        try:
            records = tuple(
                EvidenceRecord.from_dict(item, path=f"evidence_query.records[{index}]")
                for index, item in enumerate(raw_records)
            )
        except (TypeError, ValueError) as exc:
            raise EvidenceError("cached evidence query records are invalid") from exc
        records = self._validate_records(query, records)
        allocation_id = payload["retrieval_allocation_id"]
        if not isinstance(allocation_id, str) or not allocation_id:
            raise EvidenceError(
                "cached evidence query has no retrieval allocation identity"
            )
        attempt = self.store.get_artifact(
            self.problem_id, "evidence_retrieval_attempt", allocation_id
        )
        usage = self.store.get_artifact(
            self.problem_id, "evidence_retrieval_usage", allocation_id
        )
        if attempt is None or usage is None:
            raise EvidenceError(
                "cached evidence query has no successful usage receipt"
            )
        identity = {
            "allocation_id": allocation_id,
            "query_fingerprint": canonical_hash(query),
            "provider_fingerprint": provider_fingerprint,
        }
        if any(
            attempt.get(name) != value or usage.get(name) != value
            for name, value in identity.items()
        ):
            raise EvidenceError(
                "cached evidence query usage receipt changed identity"
            )
        if attempt.get("maximum_cost") != usage.get("maximum_cost"):
            raise EvidenceError(
                "cached evidence query usage receipt changed its cost bound"
            )
        record_hashes = sorted(record.content_hash for record in records)
        if usage.get("record_content_hashes") != record_hashes:
            raise EvidenceError(
                "cached evidence query usage receipt changed its record set"
            )
        if usage.get("outcome") not in {"completed", "adopted"}:
            raise EvidenceError(
                "cached evidence query retrieval was not successfully accounted"
            )
        return records

    def record(
        self,
        query: EvidenceQuery,
        records: Sequence[EvidenceRecord],
        *,
        provider_fingerprint: str,
        retrieval_allocation_id: str | None = None,
    ) -> None:
        """Atomically commit the complete record set before row materialization."""
        query_id = self._identity(query, provider_fingerprint)
        records = self._validate_records(query, records)
        if (
            not isinstance(retrieval_allocation_id, str)
            or not retrieval_allocation_id.strip()
        ):
            raise EvidenceError(
                "evidence query cache requires a retrieval allocation identity"
            )
        self.store.put_artifact(
            self.problem_id,
            self.ARTIFACT_KIND,
            query_id,
            {
                "version": self.VERSION,
                "query_fingerprint": canonical_hash(query),
                "provider_fingerprint": provider_fingerprint,
                "retrieval_allocation_id": retrieval_allocation_id,
                "records": [record.to_dict() for record in records],
            },
        )


__all__ = ["SQLiteEvidenceQueryCache"]
