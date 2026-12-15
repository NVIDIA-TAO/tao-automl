# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Durable, request-bound response cache for Discovery research calls.

The outer Discovery generation is a multi-call transaction.  A controller can
therefore die after several useful roles have completed but before the complete
``ResearchGeneration`` is committed.  This cache makes each *validated* role
response its own durable checkpoint while keeping the generation commit as the
authoritative workflow result.

The logical request fingerprint deliberately excludes provider routing and the
per-attempt request ID.  The durable cache key additionally binds the provider,
while the request itself includes the exact prompt, context, response schema,
evidence scope, and metadata.  Consequently a changed scientific context or
provider is a miss, while an exact authorized request can be replayed without
another provider call or another token charge.
"""

from __future__ import annotations

import copy
import re
import secrets
from collections.abc import Mapping
from typing import Any

from .research import (
    INVESTIGATION_ROLES,
    PlannerOutput,
    PromptAuditRecord,
    PromptAuditSink,
    ResearchEngine,
    ResearchProviderResponse,
    ResearchRequest,
    ResearchRole,
    research_request_fingerprint,
)
from .schema import StrictSchema, canonical_hash
from .store import DiscoveryStore, ImmutableRecordError


_DIGEST = re.compile(r"[0-9a-f]{64}")
_STRUCTURAL_VALIDATION_ERRORS = (
    "ResearchResponseValidationError:",
    "JSONDecodeError:",
    "KeyError:",
    "SchemaValidationError:",
    "TypeError:",
    "ValueError:",
)
_TERMINAL_VALIDATION_ERRORS = (
    "SecretLeakageError:",
    "TestLeakageError:",
)
# Roles whose responses carry proposals, and so may be asked to correct one.
_PROPOSING_ROLES = frozenset({*INVESTIGATION_ROLES, ResearchRole.NEXT_GENERATION_SYNTHESIZER})


def _is_plan_validation_failure(audit: PromptAuditRecord) -> bool:
    """Recognize only a safe typed planner rejection, not arbitrary semantics."""
    return (
        audit.role == ResearchRole.IMPLEMENTATION_PLANNER
        and isinstance(audit.parsed_response_sha256, str)
        and _DIGEST.fullmatch(audit.parsed_response_sha256) is not None
        and isinstance(audit.validation_error, str)
        and audit.validation_error.startswith("ResearchPlanValidationError:")
    )


def _is_synthesis_validation_failure(audit: PromptAuditRecord) -> bool:
    """Recognize only the typed response-wide synthesizer contract refusal."""
    return (
        audit.role == ResearchRole.NEXT_GENERATION_SYNTHESIZER
        and isinstance(audit.parsed_response_sha256, str)
        and _DIGEST.fullmatch(audit.parsed_response_sha256) is not None
        and isinstance(audit.validation_error, str)
        and audit.validation_error.startswith("ResearchSynthesisValidationError:")
    )


def _is_repair_validation_failure(audit: PromptAuditRecord) -> bool:
    """Recognize only the typed refusal of a proposing response with a correctable defect."""
    return (
        audit.role in _PROPOSING_ROLES
        and isinstance(audit.parsed_response_sha256, str)
        and _DIGEST.fullmatch(audit.parsed_response_sha256) is not None
        and isinstance(audit.validation_error, str)
        and audit.validation_error.startswith("ResearchRepairValidationError:")
    )


def _is_typed_refusal(audit: PromptAuditRecord) -> bool:
    """Return whether a parsed response was refused by one of the typed local contracts."""
    return (
        _is_plan_validation_failure(audit)
        or _is_synthesis_validation_failure(audit)
        or _is_repair_validation_failure(audit)
    )


class ResearchCallCacheError(RuntimeError):
    """A durable response cache failed authentication or consistency checks."""


def _request_binding(request: ResearchRequest) -> dict[str, Any]:
    """Return the complete cryptographic binding for one stable request."""
    return {
        "request_fingerprint": research_request_fingerprint(request),
        "role": request.role.value,
        "generation_number": request.generation_number,
        "system_prompt_sha256": canonical_hash(request.system_prompt),
        "user_prompt_sha256": canonical_hash(request.user_prompt),
        "context_sha256": canonical_hash(request.context_json),
        "response_contract_sha256": canonical_hash(request.response_contract),
        "response_schema_sha256": canonical_hash(dict(request.response_schema)),
        "evidence_record_ids": list(request.evidence_record_ids),
        "allowed_evidence_kinds": list(request.allowed_evidence_kinds),
        "metadata_sha256": canonical_hash(dict(request.metadata)),
    }


def _cache_artifact_id(
    request_fingerprint: str,
    provider_id: str,
    research_scope: Any,
) -> str:
    """Keep transport-independent trace identity separate from cache authority."""
    return canonical_hash({
        "request_fingerprint": request_fingerprint,
        "provider_id": provider_id,
        "research_scope": research_scope,
    })


class SQLiteResearchCallCache(PromptAuditSink):
    """Persist validated research calls in a problem-scoped Discovery store."""

    ATTEMPT_ARTIFACT = "research_call_attempt"
    CACHE_ARTIFACT = "research_call_cache"
    STRUCTURAL_RESPONSE_ARTIFACT = "research_call_structural_response"
    VERSION = 1
    SCOPE_METADATA_KEY = "durable_research_scope"

    def __init__(
        self,
        store: DiscoveryStore,
        problem_id: str,
        *,
        delegate_audit_sink: PromptAuditSink | None = None,
    ) -> None:
        if not isinstance(store, DiscoveryStore):
            raise TypeError("research call cache requires a DiscoveryStore")
        if not isinstance(problem_id, str) or not problem_id.strip():
            raise ValueError("research call cache requires a non-empty problem_id")
        self.store = store
        self.problem_id = problem_id
        # An attempt with no response audit normally counts as consumed: the
        # process may have died after the provider was called. A provider whose
        # answers survive such a death (they sit in a file until read) sets
        # this to False, and an interrupted wait then uses up nothing.
        self.unaudited_attempts_are_consumed = True
        self.delegate_audit_sink = delegate_audit_sink

    def _problem_fingerprint(self) -> str:
        problem = self.store.get_problem(self.problem_id)
        if problem is None:
            raise ResearchCallCacheError(
                "research call cache cannot operate before ProblemSpec persistence"
            )
        return problem.canonical_fingerprint

    def begin_attempt(
        self,
        request: ResearchRequest,
        *,
        provider_id: str,
        _accounting: Mapping[str, Any] | None = None,
    ) -> str:
        """Allocate and persist a unique identity before provider transport."""
        binding = _request_binding(request)
        nonce = secrets.token_hex(16)
        attempt_id = canonical_hash({
            "problem_id": self.problem_id,
            "request_fingerprint": binding["request_fingerprint"],
            "nonce": nonce,
        })
        payload = {
            "version": self.VERSION,
            "problem_id": self.problem_id,
            "problem_fingerprint": self._problem_fingerprint(),
            "attempt_id": attempt_id,
            "provider_id": str(provider_id),
            "research_scope": request.metadata.get(self.SCOPE_METADATA_KEY),
            "request_binding": binding,
        }
        if _accounting is not None:
            payload["accounting"] = dict(_accounting)
        self.store.put_artifact(
            self.problem_id,
            self.ATTEMPT_ARTIFACT,
            attempt_id,
            payload,
        )
        return attempt_id

    def begin_accounted_attempt(
        self, request: ResearchRequest, *, provider_id: str,
        authorized_token_bound: int | None, allocation_id: str | None,
    ) -> str:
        """Persist allocation authority and token bound before transport."""
        if authorized_token_bound is not None and (
            isinstance(authorized_token_bound, bool)
            or not isinstance(authorized_token_bound, int)
            or authorized_token_bound < 0
        ):
            raise ValueError("authorized_token_bound must be a non-negative integer")
        if allocation_id is not None and (
            not isinstance(allocation_id, str) or not allocation_id.strip()
        ):
            raise ValueError("allocation_id must be a non-empty string")
        return self.begin_attempt(
            request, provider_id=provider_id,
            _accounting={
                "version": 1, "allocation_id": allocation_id,
                "authorized_token_bound": authorized_token_bound,
            },
        )

    def _attempt_records(self, research_scope: Any) -> tuple[Mapping[str, Any], ...]:
        """Authenticate attempt records belonging to one durable scope."""
        # These independent persisted bindings are intentionally checked in one
        # fail-closed predicate.
        # pylint: disable=too-many-boolean-expressions
        problem_fingerprint = self._problem_fingerprint()
        expected_keys = {
            "version",
            "problem_id",
            "problem_fingerprint",
            "attempt_id",
            "provider_id",
            "research_scope",
            "request_binding",
        }
        records: list[Mapping[str, Any]] = []
        for raw in self.store.list_artifacts(
            self.problem_id, self.ATTEMPT_ARTIFACT
        ):
            if raw.get("research_scope") != research_scope:
                continue
            binding = raw.get("request_binding")
            if (
                set(raw) not in (expected_keys, expected_keys | {"accounting"})
                or raw.get("version") != self.VERSION
                or raw.get("problem_id") != self.problem_id
                or raw.get("problem_fingerprint") != problem_fingerprint
                or not isinstance(raw.get("provider_id"), str)
                or not raw["provider_id"].strip()
                or not isinstance(raw.get("attempt_id"), str)
                or _DIGEST.fullmatch(raw["attempt_id"]) is None
                or not isinstance(binding, Mapping)
                or not isinstance(binding.get("request_fingerprint"), str)
                or _DIGEST.fullmatch(binding["request_fingerprint"]) is None
            ):
                raise ResearchCallCacheError(
                    "research scope contains an invalid attempt record"
                )
            records.append(raw)
        return tuple(records)

    def allocation_usage(self, research_scope: str, allocation_id: str) -> Mapping[str, int] | None:
        """Authenticate issued attempts, including one without a final audit.

        An attempt receipt is durable before transport. Thus an unrecorded role
        was never issued, while an issued attempt without usage consumes its
        entire preauthorized per-request bound, not the remaining wave budget.
        """
        tokens = 0
        calls = 0
        for attempt in self._attempt_records(research_scope):
            accounting = attempt.get("accounting")
            if not isinstance(accounting, Mapping):
                # A legacy scope cannot prove which allocation paid an attempt.
                return None
            if set(accounting) != {"version", "allocation_id", "authorized_token_bound"} or accounting.get("version") != 1:
                raise ResearchCallCacheError("research attempt has invalid accounting authority")
            if accounting["allocation_id"] != allocation_id:
                continue
            bound = accounting["authorized_token_bound"]
            if bound is not None and (
                isinstance(bound, bool) or not isinstance(bound, int) or bound < 0
            ):
                raise ResearchCallCacheError("research attempt has invalid token authority")
            calls += 1
            raw_audit = self.store.get_artifact(
                self.problem_id, "prompt_audit", str(attempt["attempt_id"])
            )
            measured = None
            if raw_audit is not None:
                audit = PromptAuditRecord.from_dict(raw_audit)
                binding = attempt["request_binding"]
                expected = {
                    "role": audit.role.value,
                    "generation_number": audit.generation_number,
                    "system_prompt_sha256": canonical_hash(audit.exact_system_prompt),
                    "user_prompt_sha256": canonical_hash(audit.exact_user_prompt),
                    "context_sha256": canonical_hash(audit.exact_context_json),
                    "response_contract_sha256": canonical_hash(audit.response_contract),
                    "evidence_record_ids": list(audit.evidence_record_ids),
                    "allowed_evidence_kinds": list(audit.allowed_evidence_kinds),
                }
                if (
                    audit.request_id != attempt["attempt_id"]
                    or audit.provider_id != attempt["provider_id"]
                    or any(binding.get(key) != value for key, value in expected.items())
                ):
                    raise ResearchCallCacheError("research accounting audit does not bind the issued request")
                measured = ResearchEngine.audited_token_usage((audit,))
            if measured is None and bound is None:
                return None
            tokens += measured if measured is not None else bound
        return {"llm_calls": calls, "llm_tokens": tokens}

    def attempt_count(
        self,
        request: ResearchRequest,
        *,
        provider_id: str,
    ) -> int:
        """Count prior attempts for one exact request across process restarts."""
        binding = _request_binding(request)
        return sum(
            1
            for raw in self._attempt_records(
                request.metadata.get(self.SCOPE_METADATA_KEY)
            )
            if raw["provider_id"] == provider_id
            and raw["request_binding"] == binding
            and self._is_validation_attempt(raw)
        )

    def unaudited_attempt_count(
        self,
        request: ResearchRequest,
        *,
        provider_id: str,
    ) -> int:
        """Count attempts for one exact request that never recorded a response audit."""
        binding = _request_binding(request)
        return sum(
            1
            for raw in self._attempt_records(request.metadata.get(self.SCOPE_METADATA_KEY))
            if raw["provider_id"] == provider_id
            and raw["request_binding"] == binding
            and self.store.get_artifact(
                self.problem_id, "prompt_audit", str(raw["attempt_id"])) is None
        )

    def replay_repair_refused(
        self, request: ResearchRequest, *, provider_id: str, response_type: type[StrictSchema],
    ) -> tuple[ResearchProviderResponse, PromptAuditRecord] | None:
        """Read the latest exact-request response that was refused only for repair.

        Such a response passed every other check. When no later answer was
        valid it is the result of the call, on the first execution and on
        every replay alike. This publishes no validated cache authority: the
        caller repeats its own validation. Issuance order comes from the
        immutable audit chain.
        """
        if request.role not in _PROPOSING_ROLES:
            return None
        binding = _request_binding(request)
        attempts = {
            str(raw["attempt_id"]): raw
            for raw in self._attempt_records(request.metadata.get(self.SCOPE_METADATA_KEY))
            if raw["provider_id"] == provider_id and raw["request_binding"] == binding
        }
        if not attempts:
            return None
        if not self.store.verify_audit_chain():
            raise ResearchCallCacheError("research attempt issuance audit chain changed")
        ordered: list[str] = []
        events = self.store.audit_events()
        for event in events:
            if event.entity_kind != self.ATTEMPT_ARTIFACT or event.entity_id not in attempts:
                continue
            if (event.action != "recorded" or event.entity_id in ordered
                    or event.payload.get("content_hash") != canonical_hash(attempts[event.entity_id])):
                raise ResearchCallCacheError("research attempt issuance binding changed")
            ordered.append(event.entity_id)
        for attempt_id in reversed(ordered):
            raw_audit = self.store.get_artifact(self.problem_id, "prompt_audit", attempt_id)
            if raw_audit is None:
                continue
            try:
                audit = PromptAuditRecord.from_dict(raw_audit)
            except (KeyError, TypeError, ValueError) as exc:
                raise ResearchCallCacheError("repair refusal audit is malformed") from exc
            if not _is_repair_validation_failure(audit):
                continue
            raw = self.store.get_artifact(self.problem_id, self.STRUCTURAL_RESPONSE_ARTIFACT, attempt_id)
            if raw is None:
                return None
            expected = {
                "version": self.VERSION,
                "problem_id": self.problem_id,
                "problem_fingerprint": self._problem_fingerprint(),
                "provider_id": provider_id,
                "research_scope": request.metadata.get(self.SCOPE_METADATA_KEY),
                "request_binding": binding,
                "attempt_id": attempt_id,
                "response_sha256": audit.response_sha256,
                "prompt_audit": audit.to_dict(),
            }
            if (set(raw) != set(expected) | {"response_payload"}
                    or any(canonical_hash(raw.get(key)) != canonical_hash(value)
                           for key, value in expected.items())):
                raise ResearchCallCacheError("repair refusal archive binding changed")
            payload = copy.deepcopy(raw["response_payload"])
            if canonical_hash(payload) != audit.response_sha256:
                raise ResearchCallCacheError("repair refusal response hash changed")
            try:
                parsed = response_type.from_dict(ResearchEngine._decode_payload(payload))
            except (KeyError, TypeError, ValueError) as exc:
                raise ResearchCallCacheError("repair refusal response is malformed") from exc
            if parsed.canonical_fingerprint != audit.parsed_response_sha256:
                raise ResearchCallCacheError("repair refusal typed identity changed")
            return ResearchProviderResponse(
                payload=payload, provider_call_id=audit.provider_call_id, model=audit.model,
                usage=dict(audit.usage), metadata=dict(audit.provider_metadata),
            ), audit
        return None

    def terminal_failure(
        self,
        request: ResearchRequest,
        *,
        provider_id: str,
    ) -> str | None:
        """Return a persisted non-retriable security rejection for this request."""
        binding = _request_binding(request)
        for attempt in self._attempt_records(
            request.metadata.get(self.SCOPE_METADATA_KEY)
        ):
            if (
                attempt["provider_id"] != provider_id
                or attempt["request_binding"] != binding
            ):
                continue
            raw_audit = self.store.get_artifact(
                self.problem_id,
                "prompt_audit",
                str(attempt["attempt_id"]),
            )
            if raw_audit is None:
                continue
            try:
                audit = PromptAuditRecord.from_dict(raw_audit)
            except (KeyError, TypeError, ValueError) as exc:
                raise ResearchCallCacheError(
                    "research attempt has an invalid prompt audit"
                ) from exc
            # Authenticate every independent prompt/audit binding before a
            # persisted error is granted terminal authority.
            # pylint: disable=too-many-boolean-expressions
            if (
                audit.request_id != attempt["attempt_id"]
                or audit.provider_id != provider_id
                or audit.role != request.role
                or audit.generation_number != request.generation_number
                or audit.exact_system_prompt != request.system_prompt
                or audit.exact_user_prompt != request.user_prompt
                or audit.exact_context_json != request.context_json
                or audit.response_contract != request.response_contract
                or audit.evidence_record_ids != request.evidence_record_ids
                or audit.allowed_evidence_kinds != request.allowed_evidence_kinds
            ):
                raise ResearchCallCacheError(
                    "research attempt prompt audit does not authenticate the exact request"
                )
            if (
                audit.parsed_response_sha256 is None
                and audit.validation_error is not None
                and audit.validation_error.startswith(_TERMINAL_VALIDATION_ERRORS)
            ):
                return audit.validation_error
        return None

    def _is_validation_attempt(
        self, attempt: Mapping[str, Any],
    ) -> bool:
        """Count structural/typed envelope failures and missing audits safely."""
        raw_audit = self.store.get_artifact(
            self.problem_id,
            "prompt_audit",
            str(attempt["attempt_id"]),
        )
        if raw_audit is None:
            # The process may have died after crossing the transport boundary.
            # Treat the unknown attempt as consumed rather than issuing an
            # unbounded duplicate request after restart, unless the provider's
            # answers are known to survive that.
            return self.unaudited_attempts_are_consumed
        try:
            audit = PromptAuditRecord.from_dict(raw_audit)
        except (KeyError, TypeError, ValueError) as exc:
            raise ResearchCallCacheError(
                "research attempt has an invalid prompt audit"
            ) from exc
        if audit.request_id != attempt["attempt_id"]:
            raise ResearchCallCacheError(
                "research attempt prompt audit has the wrong identity"
            )
        if _is_typed_refusal(audit):
            binding = attempt["request_binding"]
            expected = {
                "role": audit.role.value,
                "generation_number": audit.generation_number,
                "system_prompt_sha256": canonical_hash(audit.exact_system_prompt),
                "user_prompt_sha256": canonical_hash(audit.exact_user_prompt),
                "context_sha256": canonical_hash(audit.exact_context_json),
                "response_contract_sha256": canonical_hash(audit.response_contract),
                "evidence_record_ids": list(audit.evidence_record_ids),
                "allowed_evidence_kinds": list(audit.allowed_evidence_kinds),
            }
            if (
                audit.provider_id != attempt["provider_id"]
                or not audit.provider_call_id
                or any(binding.get(key) != value for key, value in expected.items())
            ):
                raise ResearchCallCacheError(
                    "typed validation audit does not bind the issued request"
                )
            return True
        return bool(
            audit.parsed_response_sha256 is None
            and audit.validation_error is not None
            and audit.validation_error.startswith(
                _STRUCTURAL_VALIDATION_ERRORS
            )
        )

    def _is_terminal_rejection_attempt(
        self, attempt: Mapping[str, Any],
    ) -> bool:
        """Identify one completed non-retriable response-security rejection."""
        raw_audit = self.store.get_artifact(
            self.problem_id,
            "prompt_audit",
            str(attempt["attempt_id"]),
        )
        if raw_audit is None:
            return False
        try:
            audit = PromptAuditRecord.from_dict(raw_audit)
        except (KeyError, TypeError, ValueError) as exc:
            raise ResearchCallCacheError(
                "research attempt has an invalid prompt audit"
            ) from exc
        if (
            audit.request_id != attempt["attempt_id"]
            or audit.provider_id != attempt["provider_id"]
        ):
            raise ResearchCallCacheError(
                "research attempt prompt audit has the wrong identity"
            )
        return bool(
            audit.parsed_response_sha256 is None
            and audit.validation_error is not None
            and audit.validation_error.startswith(_TERMINAL_VALIDATION_ERRORS)
        )

    def replay(
        self,
        request: ResearchRequest,
        *,
        provider_id: str,
    ) -> tuple[ResearchProviderResponse, PromptAuditRecord] | None:
        """Return one authenticated validated response for an exact request."""
        # Exact cache authentication intentionally compares every independent
        # request, attempt, response, and audit binding in one fail-closed path.
        # pylint: disable=too-many-boolean-expressions
        binding = _request_binding(request)
        fingerprint = str(binding["request_fingerprint"])
        artifact_id = _cache_artifact_id(
            fingerprint,
            provider_id,
            request.metadata.get(self.SCOPE_METADATA_KEY),
        )
        raw = self.store.get_artifact(
            self.problem_id,
            self.CACHE_ARTIFACT,
            artifact_id,
        )
        if raw is None:
            return None
        expected_keys = {
            "version",
            "problem_id",
            "problem_fingerprint",
            "provider_id",
            "research_scope",
            "request_binding",
            "attempt_id",
            "response_payload",
            "response_sha256",
            "prompt_audit",
        }
        if set(raw) != expected_keys:
            raise ResearchCallCacheError(
                "research response cache entry has an invalid schema"
            )
        if (
            raw["version"] != self.VERSION
            or raw["problem_id"] != self.problem_id
            or raw["problem_fingerprint"] != self._problem_fingerprint()
            or raw["provider_id"] != provider_id
            or raw["research_scope"]
            != request.metadata.get(self.SCOPE_METADATA_KEY)
            or raw["request_binding"] != binding
        ):
            raise ResearchCallCacheError(
                "research response cache entry does not match the exact request"
            )
        attempt_id = raw["attempt_id"]
        if not isinstance(attempt_id, str) or _DIGEST.fullmatch(attempt_id) is None:
            raise ResearchCallCacheError(
                "research response cache entry has an invalid attempt identity"
            )
        attempt = self.store.get_artifact(
            self.problem_id,
            self.ATTEMPT_ARTIFACT,
            attempt_id,
        )
        if (
            attempt is None
            or attempt.get("attempt_id") != attempt_id
            or attempt.get("request_binding") != binding
            or attempt.get("provider_id") != provider_id
            or attempt.get("research_scope") != raw["research_scope"]
            or attempt.get("problem_fingerprint") != raw["problem_fingerprint"]
        ):
            raise ResearchCallCacheError(
                "research response cache has no matching durable attempt"
            )
        response_payload = copy.deepcopy(raw["response_payload"])
        response_sha256 = raw["response_sha256"]
        if (
            not isinstance(response_sha256, str)
            or _DIGEST.fullmatch(response_sha256) is None
            or canonical_hash(response_payload) != response_sha256
        ):
            raise ResearchCallCacheError(
                "research response cache payload hash is invalid"
            )
        try:
            audit = PromptAuditRecord.from_dict(raw["prompt_audit"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ResearchCallCacheError(
                "research response cache prompt audit is invalid"
            ) from exc
        if (
            audit.request_id != attempt_id
            or audit.role != request.role
            or audit.generation_number != request.generation_number
            or audit.exact_system_prompt != request.system_prompt
            or audit.exact_user_prompt != request.user_prompt
            or audit.exact_context_json != request.context_json
            or audit.response_contract != request.response_contract
            or audit.evidence_record_ids != request.evidence_record_ids
            or audit.allowed_evidence_kinds != request.allowed_evidence_kinds
            or audit.response_sha256 != response_sha256
            or audit.parsed_response_sha256 is None
            or audit.validation_error is not None
            or not audit.provider_call_id
            or audit.provider_id != provider_id
        ):
            raise ResearchCallCacheError(
                "research response cache audit does not authenticate the request and response"
            )

        # The cache transaction contains the complete audit.  Repair the
        # separately indexed prompt-audit artifact if a process died between
        # those two durable writes.
        self.store.record_prompt_audit(audit, problem_id=self.problem_id)
        return (
            ResearchProviderResponse(
                payload=response_payload,
                provider_call_id=audit.provider_call_id,
                model=audit.model,
                usage=dict(audit.usage),
                metadata=dict(audit.provider_metadata),
            ),
            audit,
        )

    def replay_rejected_plan(
        self, request: ResearchRequest, *, provider_id: str,
    ) -> tuple[ResearchProviderResponse, PromptAuditRecord] | None:
        """Read only the last issued exact-request planner rejection as evidence.

        This does not publish validated cache authority. The caller must repeat
        semantic validation and may only retain independently valid candidates.
        A missing or differently rejected final attempt never selects an older
        response. Issuance order comes from the immutable audit chain, not IDs
        or provider timestamps.
        """
        if request.role != ResearchRole.IMPLEMENTATION_PLANNER:
            return None
        binding = _request_binding(request)
        attempts = {
            str(raw["attempt_id"]): raw
            for raw in self._attempt_records(request.metadata.get(self.SCOPE_METADATA_KEY))
            if raw["provider_id"] == provider_id and raw["request_binding"] == binding
        }
        if not attempts:
            return None
        if not self.store.verify_audit_chain():
            raise ResearchCallCacheError("planner attempt issuance audit chain changed")
        ordered = []
        events = self.store.audit_events()
        for event in events:
            if event.entity_kind != self.ATTEMPT_ARTIFACT or event.entity_id not in attempts:
                continue
            if (event.action != "recorded" or event.entity_id in ordered
                    or event.payload.get("content_hash") != canonical_hash(attempts[event.entity_id])):
                raise ResearchCallCacheError("planner attempt issuance binding changed")
            ordered.append(event.entity_id)
        if set(ordered) != set(attempts):
            raise ResearchCallCacheError("planner attempt has no issuance audit witness")
        attempt_id = ordered[-1]
        raw_audit = self.store.get_artifact(self.problem_id, "prompt_audit", attempt_id)
        if raw_audit is None:
            return None
        try:
            audit = PromptAuditRecord.from_dict(raw_audit)
        except (KeyError, TypeError, ValueError) as exc:
            raise ResearchCallCacheError("planner rejection audit is malformed") from exc
        if not _is_plan_validation_failure(audit):
            return None
        self._is_validation_attempt(attempts[attempt_id])
        raw = self.store.get_artifact(self.problem_id, self.STRUCTURAL_RESPONSE_ARTIFACT, attempt_id)
        if raw is None:
            return None
        publication_hashes = {
            "prompt_audit": canonical_hash(raw_audit),
            self.STRUCTURAL_RESPONSE_ARTIFACT: canonical_hash(raw),
        }
        publications = [event for event in events
                        if event.entity_id == attempt_id and event.entity_kind in publication_hashes]
        if (len(publications) != len(publication_hashes)
                or any(event.action != "recorded"
                       or event.payload.get("content_hash") != publication_hashes[event.entity_kind]
                       for event in publications)):
            raise ResearchCallCacheError("rejected planner publication hash changed")
        expected = {
            "version": self.VERSION,
            "problem_id": self.problem_id,
            "problem_fingerprint": self._problem_fingerprint(),
            "provider_id": provider_id,
            "research_scope": request.metadata.get(self.SCOPE_METADATA_KEY),
            "request_binding": binding,
            "attempt_id": attempt_id,
            "response_sha256": audit.response_sha256,
            "prompt_audit": audit.to_dict(),
        }
        if (set(raw) != set(expected) | {"response_payload"}
                or any(canonical_hash(raw.get(key)) != canonical_hash(value) for key, value in expected.items())):
            raise ResearchCallCacheError("rejected planner archive binding changed")
        payload = copy.deepcopy(raw["response_payload"])
        if canonical_hash(payload) != audit.response_sha256:
            raise ResearchCallCacheError("rejected planner response hash changed")
        try:
            parsed = PlannerOutput.from_dict(ResearchEngine._decode_payload(payload))
        except (KeyError, TypeError, ValueError) as exc:
            raise ResearchCallCacheError("rejected planner response is malformed") from exc
        if parsed.canonical_fingerprint != audit.parsed_response_sha256:
            raise ResearchCallCacheError("rejected planner typed identity changed")
        return ResearchProviderResponse(
            payload=payload, provider_call_id=audit.provider_call_id, model=audit.model,
            usage=dict(audit.usage), metadata=dict(audit.provider_metadata),
        ), audit

    def record_validated(
        self,
        request: ResearchRequest,
        response: ResearchProviderResponse,
        audit: PromptAuditRecord,
        parsed_response: StrictSchema,
    ) -> None:
        """Atomically publish a role response after all local validation passes."""
        self._record_response(request, response, audit, parsed_response, validated=True)

    def record_structural_response(
        self,
        request: ResearchRequest,
        response: ResearchProviderResponse,
        audit: PromptAuditRecord,
        parsed_response: StrictSchema,
    ) -> None:
        """Archive safe typed bytes, never as validated cache authority.

        A later semantic failure must not erase a paid response. This separate
        attempt-keyed artifact is non-selection evidence and is intentionally
        never read by ``replay``. Missing historical bodies are not fabricated.
        Explicit typed planner rejections can be read only through
        ``replay_rejected_plan`` and must undergo semantic validation again.
        """
        self._record_response(request, response, audit, parsed_response, validated=False)

    def _record_response(
        self,
        request: ResearchRequest,
        response: ResearchProviderResponse,
        audit: PromptAuditRecord,
        parsed_response: StrictSchema,
        *,
        validated: bool,
    ) -> None:
        """Authenticate exact request/response identities before durable storage."""
        # Publication is allowed only when all independently persisted request,
        # provider, response, and parsed-schema bindings agree exactly.
        # pylint: disable=too-many-boolean-expressions
        binding = _request_binding(request)
        fingerprint = str(binding["request_fingerprint"])
        attempt_id = request.request_id
        attempt = self.store.get_artifact(
            self.problem_id,
            self.ATTEMPT_ARTIFACT,
            attempt_id,
        )
        if (
            attempt is None
            or attempt.get("request_binding") != binding
            or attempt.get("attempt_id") != attempt_id
            or attempt.get("research_scope")
            != request.metadata.get(self.SCOPE_METADATA_KEY)
            or attempt.get("provider_id") != audit.provider_id
            or attempt.get("problem_fingerprint") != self._problem_fingerprint()
        ):
            raise ResearchCallCacheError(
                "validated research response has no matching durable attempt"
            )
        if (
            audit.request_id != attempt_id
            or audit.role != request.role
            or audit.generation_number != request.generation_number
            or audit.provider_id != attempt.get("provider_id")
            or audit.exact_system_prompt != request.system_prompt
            or audit.exact_user_prompt != request.user_prompt
            or audit.exact_context_json != request.context_json
            or audit.response_contract != request.response_contract
            or audit.evidence_record_ids != request.evidence_record_ids
            or audit.allowed_evidence_kinds != request.allowed_evidence_kinds
            or not audit.provider_call_id
            or audit.response_sha256 != canonical_hash(response.payload)
            or audit.parsed_response_sha256 is None
            or audit.parsed_response_sha256
            != parsed_response.canonical_fingerprint
            or (audit.validation_error is not None
                and (validated or not _is_typed_refusal(audit)))
        ):
            raise ResearchCallCacheError(
                "only a locally validated response can enter the research cache"
            )
        payload = {
            "version": self.VERSION,
            "problem_id": self.problem_id,
            "problem_fingerprint": self._problem_fingerprint(),
            "provider_id": audit.provider_id,
            "research_scope": request.metadata.get(self.SCOPE_METADATA_KEY),
            "request_binding": binding,
            "attempt_id": attempt_id,
            "response_payload": copy.deepcopy(response.payload),
            "response_sha256": audit.response_sha256,
            "prompt_audit": audit.to_dict(),
        }
        try:
            if validated:
                self.store.put_artifact(
                    self.problem_id,
                    self.CACHE_ARTIFACT,
                    _cache_artifact_id(
                        fingerprint,
                        audit.provider_id,
                        request.metadata.get(self.SCOPE_METADATA_KEY),
                    ),
                    payload,
                )
            else:
                self.store.put_structural_research_response(self.problem_id, attempt_id, payload)
        except ImmutableRecordError as exc:
            raise ResearchCallCacheError(
                "one exact research request produced conflicting validated responses"
                if validated else "one research attempt produced conflicting archived responses"
            ) from exc

    def validated_call_count(self, research_scope: str) -> int:
        """Count durable validated calls in one exact controller-stage scope."""
        if not isinstance(research_scope, str) or _DIGEST.fullmatch(research_scope) is None:
            raise ValueError("research_scope must be a lowercase SHA-256 digest")
        problem_fingerprint = self._problem_fingerprint()
        count = 0
        for raw in self.store.list_artifacts(
            self.problem_id,
            self.CACHE_ARTIFACT,
        ):
            if raw.get("research_scope") != research_scope:
                continue
            if (
                raw.get("version") != self.VERSION
                or raw.get("problem_id") != self.problem_id
                or raw.get("problem_fingerprint") != problem_fingerprint
                or not isinstance(raw.get("prompt_audit"), Mapping)
            ):
                raise ResearchCallCacheError(
                    "research scope contains an invalid validated cache entry"
                )
            count += 1
        return count

    def remaining_attempt_capacity(
        self,
        research_scope: str,
        *,
        maximum_logical_calls: int,
        maximum_attempts_per_call: int,
    ) -> int:
        """Return the unconsumed physical-call bound for a durable stage."""
        # Cache authority requires all independent persisted bindings to agree.
        # pylint: disable=too-many-boolean-expressions
        if not isinstance(research_scope, str) or _DIGEST.fullmatch(research_scope) is None:
            raise ValueError("research_scope must be a lowercase SHA-256 digest")
        for name, value in (
            ("maximum_logical_calls", maximum_logical_calls),
            ("maximum_attempts_per_call", maximum_attempts_per_call),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

        attempts = self._attempt_records(research_scope)
        attempt_groups: dict[tuple[str, str], list[str]] = {}
        validation_attempt_groups: dict[tuple[str, str], list[str]] = {}
        for raw in attempts:
            key = (
                str(raw["provider_id"]),
                str(raw["request_binding"]["request_fingerprint"]),
            )
            attempt_groups.setdefault(key, []).append(str(raw["attempt_id"]))
            if self._is_validation_attempt(raw):
                validation_attempt_groups.setdefault(key, []).append(
                    str(raw["attempt_id"])
                )

        problem_fingerprint = self._problem_fingerprint()
        cached_groups: set[tuple[str, str]] = set()
        for raw in self.store.list_artifacts(
            self.problem_id, self.CACHE_ARTIFACT
        ):
            if raw.get("research_scope") != research_scope:
                continue
            binding = raw.get("request_binding")
            if (
                raw.get("version") != self.VERSION
                or raw.get("problem_id") != self.problem_id
                or raw.get("problem_fingerprint") != problem_fingerprint
                or not isinstance(raw.get("provider_id"), str)
                or not isinstance(binding, Mapping)
                or not isinstance(binding.get("request_fingerprint"), str)
            ):
                raise ResearchCallCacheError(
                    "research scope contains an invalid validated cache entry"
                )
            key = (raw["provider_id"], binding["request_fingerprint"])
            if key in cached_groups:
                raise ResearchCallCacheError(
                    "research scope contains duplicate validated calls"
                )
            cached_groups.add(key)
            if (
                key not in attempt_groups
                or raw.get("attempt_id") not in attempt_groups[key]
            ):
                raise ResearchCallCacheError(
                    "validated research call has no matching durable attempt"
                )

        terminal_groups = {
            (
                str(raw["provider_id"]),
                str(raw["request_binding"]["request_fingerprint"]),
            )
            for raw in attempts
            if self._is_terminal_rejection_attempt(raw)
        }
        observed_groups = (
            cached_groups | set(validation_attempt_groups) | terminal_groups
        )
        if len(observed_groups) > maximum_logical_calls:
            raise ResearchCallCacheError(
                "research attempts exceed the logical call bound"
            )
        if not cached_groups.issubset(attempt_groups):
            raise ResearchCallCacheError(
                "validated research calls do not match attempted requests"
            )
        for attempt_ids in validation_attempt_groups.values():
            if len(attempt_ids) > maximum_attempts_per_call:
                raise ResearchCallCacheError(
                    "research request exceeds its durable attempt ceiling"
                )

        unseen_calls = maximum_logical_calls - len(observed_groups)
        remaining = unseen_calls * maximum_attempts_per_call
        remaining += sum(
            maximum_attempts_per_call - len(attempt_ids)
            for key, attempt_ids in validation_attempt_groups.items()
            if key not in cached_groups
        )
        return remaining

    def record_prompt_audit(self, record: PromptAuditRecord) -> None:
        """Persist every physical attempt, including provider/validation failures."""
        self.store.record_prompt_audit(record, problem_id=self.problem_id)
        delegate = self.delegate_audit_sink
        if delegate is not None and delegate is not self.store and delegate is not self:
            delegate.record_prompt_audit(record)


__all__ = ["ResearchCallCacheError", "SQLiteResearchCallCache"]
