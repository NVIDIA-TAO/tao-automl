# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Authenticate proposal-scoped research context at the feasibility boundary."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timezone
import json
from typing import Any

from .contract_evidence import filter_contract_evidence
from .evidence import EvidenceError, EvidenceKind, EvidenceRecord, EvidenceView, filter_evidence, validate_evidence_provenance
from .research import (
    InvestigationOutput, PromptAuditRecord, ResearchEngine, ResearchError,
    ResearchGeneration, ResearchRole, ResultAnalysisOutput,
)
from .research_cache import SQLiteResearchCallCache
from .schema import (
    ProblemSpec, ProposalStatus, ResearchEvidencePacket, ResearchProposal, TrainerAdapterSpec,
    canonical_hash,
)
from .store import DiscoveryStore, StoreError


class ContextEvidenceAuthorityError(ValueError):
    """A cited virtual context lacks exact, selection-safe controller authority."""


def _context_record(problem, adapter, reference, kind, body, record_id, retrieved_at, dependencies=()):
    """Build exact context bytes; construction alone grants no citation authority."""
    return EvidenceRecord(
        record_id=record_id, kind=kind,
        title="Authenticated research context for a cited proposal",
        location=f"discovery://{problem.problem_id}/cited-context/{canonical_hash(reference)}",
        structured_finding={
            "context_authority_version": 1, "body": body,
            "context_reference_id": reference,
            "body_sha256": canonical_hash(body),
            "problem_fingerprint": problem.canonical_fingerprint,
            "adapter_fingerprint": adapter.canonical_fingerprint,
        },
        relevance="Exact controller-owned context cited by an independently accepted research proposal.",
        publication_or_modification_date=None,
        revision_or_commit=adapter.source_revision,
        retrieved_at=retrieved_at,
        reuse_information="Controller contract or validated research finding; no source-code reuse authority is granted.",
        split_purposes=tuple(dict.fromkeys(
            problem.dataset.split(name).purpose
            for name in problem.validation_policy.exploration_split_names
        )),
        derived_from_record_ids=dependencies,
    )


def validate_problem_statement_evidence(problem: ProblemSpec) -> None:
    """Reject incompatible user-authored goal prose before research or baseline work.

    Only task_description enters this unpublished, constant-metadata record.
    It grants no citation authority and does not replace the receiving proposal's
    later audit/cache/generation authentication or full-context evidence filters.
    Ambiguous prose is rejected, not reinterpreted as a validation measurement.

    Full problem and adapter projections can include typed protection fields or
    filesystem coordinates containing final-only words. They remain checked at
    the actual citation boundary; passing this statement check does not certify
    their eligibility or relax their existing filters. The existing whole-Problem
    ResearchEngine guard retains its original whole-problem timing.
    """
    validate_problem_statement_text_evidence(problem.task_description)


def validate_problem_statement_text_evidence(statement: str) -> None:
    """Apply the same unpublished statement boundary before a typed problem exists."""
    try:
        if not isinstance(statement, str):
            raise ValueError("problem statement must be text")
        body = {"task_description": statement}
        record = EvidenceRecord(
            record_id="problem_statement_preflight:" + canonical_hash(body),
            kind=EvidenceKind.PROBLEM_CONTRACT,
            title="Unpublished problem statement preflight",
            location="discovery://problem-statement-preflight",
            structured_finding=body,
            relevance="User-authored goal prose only; no citation authority.",
            retrieved_at=datetime(1970, 1, 1, tzinfo=timezone.utc),
        )
        validate_evidence_provenance((record,))
        if filter_evidence((record,), view=EvidenceView.SCREENING) != (record,):
            raise EvidenceError("problem statement is selection-ineligible")
    except (EvidenceError, ResearchError, ValueError) as exc:
        raise ContextEvidenceAuthorityError(
            "problem statement is not eligible for screening; clarify ambiguous "
            "held-out/test wording and exclude final-only artifacts before research"
        ) from exc


class _Resolver:
    """Resolve only a receiving proposal's authenticated citation closure."""

    def __init__(self, problem, adapter_spec, store, engine, proposal, evidence):
        self.problem = problem
        self.adapter = adapter_spec
        self.store = store
        self.engine = engine
        self.proposal = proposal
        self.existing = {}
        for record in evidence:
            previous = self.existing.get(record.record_id)
            if previous is not None and previous.content_hash != record.content_hash:
                raise ContextEvidenceAuthorityError("one evidence identity has conflicting current and persisted content")
            self.existing.setdefault(record.record_id, record)
        self.evidence = tuple(self.existing.values())
        self.resolved: dict[str, EvidenceRecord] = {}
        self.dependencies: dict[str, EvidenceRecord] = {}
        self.visiting: set[str] = set()
        self.calls: dict[str, tuple[PromptAuditRecord, Any, Mapping[str, Any]]] = {}
        self.generation = None
        self.scope_hashes = set()
        self.cache_records = ()
        self.receiving_request_id = None

    def resolve(self) -> tuple[EvidenceRecord, ...]:
        """Verify all authority before publishing any scoped evidence record."""
        virtual = tuple(reference for reference in self.proposal.evidence_references
                        if reference not in self.existing or reference.startswith(
                            ("problem_spec:", "trainer_adapter:", "research_evidence_packet:")
                        ))
        for reference in self.proposal.evidence_references:
            if reference not in virtual:
                self._retain_evidence_dependency(reference)
        if not virtual:
            # Existing ordinary roots keep their record identities/order at
            # the caller. Only previously omitted provenance ancestors add
            # evidence, including when no virtual context was cited at all.
            return tuple(self.dependencies.values())
        if not isinstance(self.engine, ResearchEngine):
            raise ContextEvidenceAuthorityError("virtual context requires a typed research engine")
        self._authenticate_generation()
        audit, context = self._authenticate_receiver()
        self.receiving_request_id = audit.request_id
        for reference in virtual:
            self._resolve_reference(reference, audit, context)
        records = tuple(self.resolved.values())
        validate_evidence_provenance((*self.evidence, *records))
        visible = filter_contract_evidence(
            (*self.evidence, *records), problem=self.problem, adapter_spec=self.adapter,
        )
        if not set(self.resolved).issubset({record.record_id for record in visible}):
            raise ContextEvidenceAuthorityError("resolved context contains selection-ineligible evidence")
        return (*self.dependencies.values(), *records)

    def _authenticate_generation(self) -> None:
        stored_problem = self.store.get_problem(self.problem.problem_id)
        if stored_problem is None or stored_problem.canonical_fingerprint != self.problem.canonical_fingerprint:
            raise ContextEvidenceAuthorityError("context authority belongs to a different problem contract")
        raw = self.store.get_artifact(
            self.problem.problem_id, "research_generation", str(self.proposal.generation_number),
        )
        if raw is None:
            raise ContextEvidenceAuthorityError("proposal has no committed research generation")
        self.generation = ResearchGeneration.from_dict(raw)
        if self.generation.generation_number != self.proposal.generation_number:
            raise ContextEvidenceAuthorityError("proposal research generation changed identity")
        accepted = [item for item in self.generation.proposals
                    if canonical_hash(item.to_dict()) == canonical_hash(self.proposal.to_dict())]
        if len(accepted) != 1 or not any(
            item.proposal_id == self.proposal.proposal_id and item.accepted
            for item in self.generation.critiques
        ):
            raise ContextEvidenceAuthorityError("proposal is not an independently accepted committed generation member")
        # Read immutable adapter identity and completed-stage bindings without
        # acquiring or mutating a stage. Neither has a public aggregate getter.
        with self.store._connection() as connection:
            adapter_row = connection.execute(
                "SELECT content_hash, payload_json FROM source_revisions "
                "WHERE problem_id = ? AND source_kind = 'adapter' AND source_id = ?",
                (self.problem.problem_id, self.adapter.adapter_id),
            ).fetchone()
            scopes = connection.execute(
                "SELECT input_hash FROM stage_claims WHERE problem_id = ? "
                "AND stage = 'research_generation' AND state = 'completed' AND output_hash = ?",
                (self.problem.problem_id, canonical_hash(raw)),
            ).fetchall()
        if adapter_row is None:
            raise ContextEvidenceAuthorityError("context authority lacks a persisted trainer adapter")
        adapter_payload = self.store._verified_mapping(adapter_row, "context trainer adapter")
        if canonical_hash(adapter_payload) != self.adapter.canonical_fingerprint:
            raise ContextEvidenceAuthorityError("context authority uses a stale or foreign trainer adapter")
        self.scope_hashes = {row["input_hash"] for row in scopes}
        if not self.scope_hashes:
            raise ContextEvidenceAuthorityError("research generation has no authenticated completed stage")
        self.cache_records = self.store.list_artifacts(
            self.problem.problem_id, SQLiteResearchCallCache.CACHE_ARTIFACT,
        )

    def _call(self, request_id: str):
        """Bind a typed validated response to its issued attempt and exact audit."""
        # All independent persisted bindings must agree before any context
        # content receives authority; retain the complete fail-closed predicate.
        # pylint: disable=too-many-boolean-expressions
        if request_id in self.calls:
            return self.calls[request_id]
        if request_id not in self.generation.audit_request_ids:
            raise ContextEvidenceAuthorityError("context owner is outside the committed generation")
        matching = [item for item in self.cache_records if item.get("attempt_id") == request_id]
        if len(matching) != 1:
            raise ContextEvidenceAuthorityError("context owner lacks one validated raw response cache")
        raw = matching[0]
        audit_raw = self.store.get_artifact(self.problem.problem_id, "prompt_audit", request_id)
        attempt = self.store.get_artifact(
            self.problem.problem_id, SQLiteResearchCallCache.ATTEMPT_ARTIFACT, request_id,
        )
        if (raw.get("version") != SQLiteResearchCallCache.VERSION
                or raw.get("problem_id") != self.problem.problem_id
                or raw.get("problem_fingerprint") != self.problem.canonical_fingerprint
                or raw.get("research_scope") not in self.scope_hashes
                or audit_raw is None or canonical_hash(audit_raw) != canonical_hash(raw.get("prompt_audit"))
                or attempt is None):
            raise ContextEvidenceAuthorityError("context cache is not bound to the current problem and generation")
        for name in ("version", "problem_id", "problem_fingerprint", "provider_id", "research_scope", "request_binding", "attempt_id"):
            if attempt.get(name) != raw.get(name):
                raise ContextEvidenceAuthorityError("context cache disagrees with its issued attempt")
        audit = PromptAuditRecord.from_dict(audit_raw)
        binding = raw.get("request_binding")
        expected = {
            "role": audit.role.value, "generation_number": audit.generation_number,
            "system_prompt_sha256": canonical_hash(audit.exact_system_prompt),
            "user_prompt_sha256": canonical_hash(audit.exact_user_prompt),
            "context_sha256": canonical_hash(audit.exact_context_json),
            "response_contract_sha256": canonical_hash(audit.response_contract),
            "response_schema_sha256": canonical_hash(json.loads(audit.response_contract)),
            "evidence_record_ids": list(audit.evidence_record_ids),
            "allowed_evidence_kinds": list(audit.allowed_evidence_kinds),
        }
        if (not isinstance(binding, Mapping) or any(binding.get(name) != value for name, value in expected.items())
                or audit.request_id != request_id or audit.provider_id != raw.get("provider_id")
                or audit.generation_number != self.generation.generation_number
                or audit.validation_error is not None or not audit.provider_call_id
                or audit.response_sha256 != raw.get("response_sha256")
                or canonical_hash(raw.get("response_payload")) != audit.response_sha256):
            raise ContextEvidenceAuthorityError("context audit does not authenticate the exact validated response")
        payload = self.engine._decode_payload(raw["response_payload"])
        output_type = ResultAnalysisOutput if audit.role == ResearchRole.EXPERIMENT_RESULT_ANALYST else InvestigationOutput
        output = output_type.from_dict(payload)
        if (output.canonical_fingerprint != audit.parsed_response_sha256
                or output.role != audit.role or output.generation_number != audit.generation_number):
            raise ContextEvidenceAuthorityError("context typed response changed its validated identity")
        context = json.loads(audit.exact_context_json)
        expected_context = self.engine._base_role_context(audit.role, self.problem, self.adapter)
        if any(canonical_hash(context.get(name)) != canonical_hash(value) for name, value in expected_context.items()):
            raise ContextEvidenceAuthorityError("context was authored for a stale or foreign problem or adapter")
        self.engine._guard_sensitive_mapping(context, "cited context authority")
        self.engine._guard_semantic_test_measurements(context, "cited context authority")
        self.calls[request_id] = (audit, output, context)
        return self.calls[request_id]

    def _authenticate_receiver(self):
        origins = [origin for origin in self.generation.proposal_origins
                   if origin.ledger_proposal_id == self.proposal.proposal_id]
        if len(origins) > 1:
            raise ContextEvidenceAuthorityError("receiving proposal has ambiguous raw audited origins")
        origin = origins[0] if origins else None
        requests = (origin.request_id,) if origin else tuple(
            item["attempt_id"] for item in self.cache_records
            if item.get("attempt_id") in self.generation.audit_request_ids
            and item.get("request_binding", {}).get("role") not in {
                ResearchRole.SCIENTIFIC_CRITIC.value, ResearchRole.IMPLEMENTATION_PLANNER.value,
                ResearchRole.EXPERIMENT_RESULT_ANALYST.value,
            }
        )
        matches = []
        for request_id in requests:
            audit, output, context = self._call(request_id)
            if not isinstance(output, InvestigationOutput):
                continue
            for index, original in enumerate(output.proposals):
                if origin:
                    if index != origin.proposal_index:
                        continue
                    if (canonical_hash(original.to_dict()) != origin.original_record_hash
                            or original.content_hash != origin.original_content_hash
                            or original.proposal_id != origin.original_proposal_id
                            or audit.role != origin.role):
                        raise ContextEvidenceAuthorityError("receiving proposal raw origin changed identity")
                elif original.proposal_id != self.proposal.proposal_id:
                    continue
                projected = replace(
                    original, proposal_id=self.proposal.proposal_id, status=self.proposal.status,
                    rejection_reason=self.proposal.rejection_reason, content_hash="",
                )
                if canonical_hash(projected.to_dict()) == canonical_hash(self.proposal.to_dict()):
                    matches.append((audit, context))
        if len(matches) != 1:
            raise ContextEvidenceAuthorityError("receiving proposal lacks one exact validated scientific occurrence")
        return matches[0]

    def _resolve_reference(self, reference, receiving_audit, context):
        visible = context.get("context_reference_ids", ())
        if not isinstance(visible, list) or reference not in visible:
            raise ContextEvidenceAuthorityError("citation was not visible to its receiving proposal or finding")
        if reference in self.existing and reference.startswith(
            ("problem_spec:", "trainer_adapter:", "research_evidence_packet:")
        ):
            raise ContextEvidenceAuthorityError("provider evidence cannot shadow a controller context identity")
        if reference in self.existing and not reference.startswith(
            ("problem_spec:", "trainer_adapter:", "research_evidence_packet:")
        ):
            self._retain_evidence_dependency(reference)
            return reference
        if reference in self.visiting:
            raise ContextEvidenceAuthorityError("context citation dependency is cyclic")
        self.visiting.add(reference)
        dependencies = ()
        if reference == self.engine._problem_reference_id(self.problem):
            kind = EvidenceKind.PROBLEM_CONTRACT
            body = self.engine._sanitized_problem(self.problem)
        elif reference == self.engine._adapter_reference_id(self.adapter, self.problem):
            kind = EvidenceKind.TRAINER_CONFIGURATION
            body = self.engine._sanitized_adapter(self.adapter, self.problem)
        elif reference.startswith("research_evidence_packet:"):
            kind = EvidenceKind.PRIOR_EXPERIMENT
            body = self._packet_body(reference, context)
            dependencies = tuple(body["evidence_record_ids"])
        elif (any(item.get("proposal_id") == reference for item in context.get("prior_proposals", ()))
              or reference in context.get("research_evidence_packet", {}).get("proposal_ids", ())):
            kind = EvidenceKind.PRIOR_EXPERIMENT
            body, packet_reference = self._prior_proposal_body(reference, context)
            dependencies = (packet_reference,)
        elif any(isinstance(item, Mapping) and item.get("record_id") == reference
                 for item in context.get("research_evidence_packet", {}).get("expectation_ledger", ())):
            kind = EvidenceKind.PRIOR_EXPERIMENT
            body, packet_reference = self._expectation_record_body(reference, context)
            dependencies = (packet_reference,)
        else:
            kind = EvidenceKind.PRIOR_EXPERIMENT
            body, owner_audit, owner_context = self._finding_body(reference, receiving_audit, context)
            dependencies = tuple(self._resolve_reference(dependency, owner_audit, owner_context)
                                 for dependency in body["evidence_references"])
        if kind != EvidenceKind.PRIOR_EXPERIMENT or "finding_id" not in body:
            dependencies = tuple(self._resolve_reference(dependency, receiving_audit, context)
                                 for dependency in dependencies)
        self.engine._guard_sensitive_mapping(body, "materialized cited context")
        self.engine._guard_semantic_test_measurements(body, "materialized cited context")
        record_id = reference
        if "proposal_id" in body and receiving_audit.request_id != self.receiving_request_id:
            # A prior outcome entry and its richer, separately visible summary
            # can legitimately share an LLM citation label. Keep root labels
            # unchanged and distinguish only internal provenance view records.
            record_id = "prior_proposal_context:" + canonical_hash({"reference": reference, "body": body})
        record = _context_record(self.problem, self.adapter, reference, kind, body, record_id,
                                 receiving_audit.completed_at, dependencies)
        previous = self.resolved.get(record_id)
        if previous is not None and previous.content_hash != record.content_hash:
            raise ContextEvidenceAuthorityError("one citation resolves to different context bodies")
        self.resolved[record_id] = record
        self.visiting.remove(reference)
        return record_id

    def _retain_evidence_dependency(self, reference):
        """Retain ordinary provenance ancestors without granting prompt visibility."""
        if reference in self.dependencies:
            return
        if reference in self.visiting:
            raise ContextEvidenceAuthorityError("ordinary evidence dependency is cyclic")
        record = self.existing.get(reference)
        if record is None or not record.selection_safe:
            raise ContextEvidenceAuthorityError("ordinary evidence dependency is missing or selection-ineligible")
        if reference.startswith(("problem_spec:", "trainer_adapter:", "research_evidence_packet:")):
            raise ContextEvidenceAuthorityError("provider evidence cannot shadow a controller context identity")
        self.visiting.add(reference)
        for ancestor in record.derived_from_record_ids:
            self._retain_evidence_dependency(ancestor)
        self.dependencies[reference] = record
        self.visiting.remove(reference)

    def _packet_body(self, reference, context):
        prior_generation = self.proposal.generation_number - 1
        if prior_generation < 0:
            raise ContextEvidenceAuthorityError("initial research cannot cite a prior evidence packet")
        raw = self.store.get_generation_payload(self.problem.problem_id, prior_generation)
        if raw is None:
            raise ContextEvidenceAuthorityError("cited packet lacks its committed prior-generation evidence")
        packet = ResearchEvidencePacket.from_dict(raw)
        if packet.generation_number != prior_generation:
            raise ContextEvidenceAuthorityError("cited packet has a stale or future generation")
        self.engine._validate_evidence_packet(packet, self.problem)
        # Unrelated later provider retrievals cannot change the physically
        # exposed corpus subset in this exact committed packet projection.
        exposed = context.get("research_evidence_packet")
        if not isinstance(exposed, Mapping):
            raise ContextEvidenceAuthorityError("cited packet was not physically exposed in the receiving context")
        ids = set(exposed.get("evidence_record_ids", ()))
        corpus = tuple(record for record in self.evidence if record.record_id in ids)
        body = self.engine._packet_prompt_view(packet, self.problem, corpus)
        if reference != "research_evidence_packet:" + canonical_hash(body) or canonical_hash(exposed) != canonical_hash(body):
            raise ContextEvidenceAuthorityError("cited packet differs from the exact committed prompt projection")
        return body

    def _expectation_record_body(self, reference, context):
        """Bind a cited prediction-versus-measurement record to its committed packet.

        The record is controller-computed and lives only inside the packet, so
        its authority is the packet's: the exact committed projection that was
        physically exposed to the citing role.
        """
        exposed_packet = context.get("research_evidence_packet")
        if not isinstance(exposed_packet, Mapping):
            raise ContextEvidenceAuthorityError("expectation record lacks its visible immediate-prior packet")
        packet_reference = "research_evidence_packet:" + canonical_hash(exposed_packet)
        packet = self._packet_body(packet_reference, context)
        records = [item for item in packet.get("expectation_ledger", ())
                   if isinstance(item, Mapping) and item.get("record_id") == reference]
        if len(records) != 1:
            raise ContextEvidenceAuthorityError("expectation record is absent from the immediate-prior packet")
        return {"expectation_record": dict(records[0])}, packet_reference

    def _prior_proposal_body(self, reference, context):
        """Bind only the visible historical summary to its immutable lineage."""
        if any(item.finding_id == reference for item in self.generation.findings):
            raise ContextEvidenceAuthorityError("citation ambiguously names a prior proposal and current finding")
        exposed_packet = context.get("research_evidence_packet")
        if not isinstance(exposed_packet, Mapping):
            raise ContextEvidenceAuthorityError("prior proposal lacks its visible immediate-prior packet")
        packet_reference = "research_evidence_packet:" + canonical_hash(exposed_packet)
        packet = self._packet_body(packet_reference, context)
        if reference not in packet["proposal_ids"]:
            raise ContextEvidenceAuthorityError("prior proposal is absent from the immediate-prior packet")
        summaries = [item for item in context.get("prior_proposals", ()) if item.get("proposal_id") == reference]
        if len(summaries) > 1:
            raise ContextEvidenceAuthorityError("prior proposal summary is ambiguous")
        summary = summaries[0] if summaries else None
        if summary is not None:
            generation_number = summary.get("generation_number")
            if type(generation_number) is not int or not 0 <= generation_number < self.proposal.generation_number:
                raise ContextEvidenceAuthorityError("prior proposal has a stale or future generation identity")
            generations = (generation_number,)
        else:
            # Analysts see packet outcomes, not hidden scientific summaries.
            # Authenticate the historical identity without exposing its body.
            generations = range(self.proposal.generation_number)
        candidates = []
        for generation_number in generations:
            raw = self.store.get_artifact(self.problem.problem_id, "research_generation", str(generation_number))
            if raw is None:
                continue
            generation = ResearchGeneration.from_dict(raw)
            if generation.generation_number != generation_number:
                raise ContextEvidenceAuthorityError("prior proposal research generation changed identity")
            candidates.extend((item, raw) for item in (*generation.proposals, *generation.rejected_proposals)
                              if item.proposal_id == reference)
        if len(candidates) != 1:
            raise ContextEvidenceAuthorityError("prior proposal lacks one immutable scientific identity")
        original, raw = candidates[0]
        with self.store._connection() as connection:
            completed = connection.execute(
                "SELECT 1 FROM stage_claims WHERE problem_id = ? AND stage = 'research_generation' "
                "AND state = 'completed' AND output_hash = ?",
                (self.problem.problem_id, canonical_hash(raw)),
            ).fetchone()
        if completed is None:
            raise ContextEvidenceAuthorityError("prior proposal generation lacks a completed-stage binding")
        if summary is not None:
            status = ProposalStatus(packet["proposal_statuses"][reference])
            projected = replace(original, status=status, rejection_reason=packet["exact_failures"].get(reference))
            if canonical_hash(summary) != canonical_hash(self.engine._proposal_summary(projected)):
                raise ContextEvidenceAuthorityError("prior proposal summary differs from its committed scientific identity")
            return summary, packet_reference
        entry = {"proposal_id": reference, "status": packet["proposal_statuses"][reference]}
        for exposed_field, entry_field in (("implementation_statuses", "implementation_status"), ("exact_failures", "exact_failure")):
            if reference in packet[exposed_field]:
                entry[entry_field] = packet[exposed_field][reference]
        return entry, packet_reference

    def _finding_body(self, reference, receiving_audit, context):
        candidates = [finding for finding in self.generation.findings if finding.finding_id == reference]
        if len(candidates) != 1:
            raise ContextEvidenceAuthorityError("citation does not name a validated committed finding")
        finding = candidates[0]
        exposed = [item for field in ("upstream_findings", "research_findings") for item in context.get(field, ())]
        exposed.extend(context.get("result_analysis", {}).get("findings", ()))
        if not any(canonical_hash(item) == canonical_hash(finding.to_dict()) for item in exposed):
            raise ContextEvidenceAuthorityError("finding body was hidden or changed in the receiving context")
        origins = [origin for origin in self.generation.finding_origins if origin.resolved_finding_id == reference]
        original = replace(finding, finding_id=origins[0].original_finding_id) if origins else finding
        requests = (origins[0].request_id,) if origins else self.generation.audit_request_ids
        owners = []
        for request_id in requests:
            raw_caches = [item for item in self.cache_records if item.get("attempt_id") == request_id]
            if len(raw_caches) != 1:
                continue
            if raw_caches[0].get("request_binding", {}).get("role") in {
                ResearchRole.SCIENTIFIC_CRITIC.value, ResearchRole.IMPLEMENTATION_PLANNER.value,
            }:
                continue
            owner_audit, output, owner_context = self._call(request_id)
            if any(item.canonical_fingerprint == original.canonical_fingerprint for item in output.findings):
                owners.append((owner_audit, owner_context))
        if len(owners) != 1:
            raise ContextEvidenceAuthorityError("finding lacks one validated raw response owner")
        owner_audit, owner_context = owners[0]
        sequence = self.generation.audit_request_ids
        if sequence.index(owner_audit.request_id) >= sequence.index(receiving_audit.request_id):
            raise ContextEvidenceAuthorityError("finding authority must precede its receiving proposal or finding")
        return finding.to_dict(), owner_audit, owner_context


def resolve_cited_context_evidence(
    *, problem: ProblemSpec, adapter_spec: TrainerAdapterSpec, store: DiscoveryStore,
    engine: ResearchEngine, proposal: ResearchProposal, evidence: Sequence[EvidenceRecord],
) -> tuple[EvidenceRecord, ...]:
    """Return authenticated cited context records without changing store or inputs.

    Records are scoped to the receiving proposal, not a global evidence-name
    namespace: validated local finding identifiers may recur in a later wave.
    They grant no repository-source attestation and cannot replace one.
    """
    try:
        return _Resolver(problem, adapter_spec, store, engine, proposal, evidence).resolve()
    except ContextEvidenceAuthorityError:
        raise
    except (KeyError, TypeError, ValueError, EvidenceError, ResearchError, StoreError) as exc:
        raise ContextEvidenceAuthorityError("cited context authority failed typed validation") from exc
