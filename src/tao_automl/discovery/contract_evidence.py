# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Screen exact controller contracts without treating prohibitions as results.

This is a classification boundary, not a citation or source-authority issuer.
The context resolver must still authenticate the receiving generation, physical
prompt, cache binding, and citation closure. Ordinary/provider records and
research findings receive no policy exception. Original records are returned
unchanged; the temporary classifier projection is never evidence to persist.
"""

from collections.abc import Iterable
from dataclasses import replace
import re

from .evidence import (
    EvidenceError, EvidenceKind, EvidenceRecord, EvidenceView, filter_evidence,
    validate_evidence_provenance,
)
from .schema import ProblemSpec, TrainerAdapterSpec, canonical_hash, canonical_json


# Only the typed prohibited_behaviors field supplies the prohibition semantics.
# This closed vocabulary cannot carry values, identifiers, paths, quoted text,
# metric claims, labels themselves, or arbitrary trailing prose. Unsupported
# policy wording retains the ordinary conservative evidence classification.
_SCOPE = r"(?:confirmation|final[- ]test|final[- ]evaluation|hold[- ]out|held[- ]out|test)"
_PHASE = r"(?:training|selection|research|optimization)"
_SCOPE_ONLY_PROHIBITION = re.compile(
    r"(?:(?:do not|never) )?"
    r"(?:read|access|inspect|use|consume|expose|disclose|reveal) "
    + _SCOPE + r"(?: (?:or|and) " + _SCOPE + r"){0,3} "
    r"(?:data|labels|targets|examples|records)"
    r"(?: during " + _PHASE + r"(?: (?:or|and) " + _PHASE + r"){0,3})?",
    flags=re.IGNORECASE | re.ASCII,
)


def _scope_only_prohibition(value: object) -> bool:
    return (
        isinstance(value, str)
        and 1 <= len(value) <= 256
        and _SCOPE_ONLY_PROHIBITION.fullmatch(value) is not None
    )


def filter_contract_evidence(
    records: Iterable[EvidenceRecord],
    *,
    problem: ProblemSpec,
    adapter_spec: TrainerAdapterSpec,
) -> tuple[EvidenceRecord, ...]:
    """Apply screening to exact contracts and return the original full corpus.

    Reserved problem/adapter identities must equal the genuine context builder's
    complete record for the current typed contracts, including every metadata
    field, source revision, fingerprints, content hash, and empty dependency
    list. Retrieval time is retained, not invented as provenance authentication.
    Only fixed-vocabulary prohibitions in the exact problem body receive a
    lexical classification projection. All other fields and records still pass
    through the central provenance, holdout, and transitive-ancestry firewall.

    This deliberately offers no REDACT/final-selection mode and no exception for
    findings quoting policy. A new contract field or free-form prohibition does
    not automatically gain classification authority.
    """
    if type(problem) is not ProblemSpec or type(adapter_spec) is not TrainerAdapterSpec:
        raise EvidenceError("contract screening requires exact typed problem and adapter contracts")
    original = tuple(records)
    validate_evidence_provenance(original)
    if not any(record.record_id.startswith(("problem_spec:", "trainer_adapter:"))
               for record in original):
        return filter_evidence(original, view=EvidenceView.SCREENING)

    # Deferred imports avoid the research -> context resolver -> helper cycle.
    # Reuse the real projection, guards, and envelope; do not maintain a second
    # approximate decoder or trust self-asserted context_authority_version flags.
    from .context_gate_evidence import _context_record
    from .research import ResearchEngine

    classifier_records = []
    for record in original:
        is_problem = record.record_id.startswith("problem_spec:")
        is_adapter = record.record_id.startswith("trainer_adapter:")
        if not (is_problem or is_adapter):
            classifier_records.append(record)
            continue
        if is_problem:
            body = ResearchEngine._sanitized_problem(problem)
            kind = EvidenceKind.PROBLEM_CONTRACT
            reference = "problem_spec:" + canonical_hash(body)
        else:
            body = ResearchEngine._sanitized_adapter(adapter_spec, problem)
            kind = EvidenceKind.TRAINER_CONFIGURATION
            reference = "trainer_adapter:" + canonical_hash(body)
        expected = _context_record(
            problem, adapter_spec, reference, kind, body, reference, record.retrieved_at,
        )
        # Canonical bytes distinguish e.g. booleans from integers and reject
        # extra keys; plain Python mapping equality alone does not do both.
        if canonical_json(record.to_dict()) != canonical_json(expected.to_dict()):
            raise EvidenceError("cited contract differs from the exact current controller envelope")
        ResearchEngine._guard_sensitive_mapping(body, "original cited contract")
        ResearchEngine._guard_semantic_test_measurements(body, "original cited contract")
        if not is_problem:
            classifier_records.append(record)
            continue

        # to_dict returns a separate JSON-shaped value; never modify the frozen
        # record, the typed ProblemSpec, or any returned/persisted evidence.
        classification = record.to_dict()["structured_finding"]
        constraints = classification["body"].get("training_constraints")
        policies = constraints.get("prohibited_behaviors", []) if isinstance(constraints, dict) else []
        projected = [
            "scope-only operator prohibition sha256:" + canonical_hash(value)
            if _scope_only_prohibition(value) else value
            for value in policies
        ]
        if projected == policies:
            classifier_records.append(record)
            continue
        constraints["prohibited_behaviors"] = projected
        classifier_records.append(replace(
            record, structured_finding=classification, content_hash="",
        ))

    # IDs and ancestry are unchanged, so ordinary taint and unresolved-parent
    # rejection still propagate across the complete corpus. This call is strict
    # REJECT; the classification-only objects cannot escape as return values.
    filter_evidence(classifier_records, view=EvidenceView.SCREENING)
    return original
