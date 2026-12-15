# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scientific hypotheses are durable research state, never execution authority.

An investigator may know what experiment would falsify a mechanism before its
configuration bindings or resource profile are known. These records preserve
that science without weakening ResearchProposal, compiler, or budget contracts.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import re

from .schema import ResearchIntent, SchemaValidationError, StrictSchema, canonical_hash


class HypothesisRequirementKind(str, Enum):
    """Generic evidence needed before an idea can become an executable recipe."""

    SCIENTIFIC_EVIDENCE = "scientific_evidence"
    SOURCE_INSPECTION = "source_inspection"
    CONFIGURATION_AUTHORITY = "configuration_authority"
    RESOURCE_PROFILE = "resource_profile"
    CHECKPOINT_COMPATIBILITY = "checkpoint_compatibility"
    DEPENDENCY_LICENSE = "dependency_license"
    DATA_CONTRACT = "data_contract"
    RUNTIME_FEASIBILITY = "runtime_feasibility"


def _text(value: str, field_name: str, maximum: int = 4096) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise SchemaValidationError(f"{field_name} requires bounded nonempty text")


def _references(values: tuple[str, ...], field_name: str, *, required: bool = True) -> None:
    if (not isinstance(values, tuple) or (required and not values)
            or len(values) > 32 or len(set(values)) != len(values)):
        raise SchemaValidationError(f"{field_name} requires bounded unique references")
    for value in values:
        _text(value, field_name, 1024)


@dataclass(frozen=True, slots=True)
class HypothesisRequirement(StrictSchema):
    """One explicit unresolved fact; it does not confer permission to resolve it."""

    kind: HypothesisRequirementKind
    question: str
    why_required: str

    def __post_init__(self) -> None:
        """Validate the unresolved requirement without granting authority."""
        if not isinstance(self.kind, HypothesisRequirementKind):
            raise SchemaValidationError("hypothesis requirement has an invalid kind")
        _text(self.question, "hypothesis requirement question", 1024)
        _text(self.why_required, "hypothesis requirement rationale", 1024)


@dataclass(frozen=True, slots=True)
class ResearchHypothesis(StrictSchema):
    """A falsifiable causal proposal whose implementation is not yet authorized.

    ``observed_failure`` keeps its historical name. For a failure-driven
    hypothesis it is the observed failure. For any other ``research_intent``
    it states the grounding that intent requires: the untested mechanism or
    degree of freedom, the assumption being challenged, the response to be
    characterized, or the unexpected measured result being followed up.
    """

    hypothesis_id: str
    generation_number: int
    title: str
    observed_failure: str
    mechanism: str
    expected_effect: str
    measurement_plan: str
    falsification_criterion: str
    evidence_references: tuple[str, ...]
    changed_surfaces: tuple[str, ...]
    unresolved_requirements: tuple[HypothesisRequirement, ...]
    confidence: float
    evidence_questions: tuple[str, ...] = ()
    previous_hypothesis_ids: tuple[str, ...] = ()
    evidence_driven_difference: str = ""
    # Absent on records written before intents existed (failure-driven).
    research_intent: ResearchIntent | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True}
    )

    def __post_init__(self) -> None:
        """Require bounded, falsifiable science and explicit missing facts."""
        if self.research_intent is not None and not isinstance(self.research_intent, ResearchIntent):
            raise SchemaValidationError("hypothesis research_intent must be a typed ResearchIntent")
        for name in ("hypothesis_id", "title", "observed_failure", "mechanism",
                     "expected_effect", "measurement_plan", "falsification_criterion"):
            _text(getattr(self, name), f"hypothesis.{name}")
        if type(self.generation_number) is not int or self.generation_number < 0:
            raise SchemaValidationError("hypothesis generation must be nonnegative")
        _references(self.evidence_references, "hypothesis evidence")
        _references(self.changed_surfaces, "hypothesis surfaces")
        _references(self.previous_hypothesis_ids, "hypothesis history", required=False)
        if (not self.unresolved_requirements or len(self.unresolved_requirements) > 8
                or any(not isinstance(item, HypothesisRequirement) for item in self.unresolved_requirements)):
            raise SchemaValidationError("non-executable hypothesis requires explicit unresolved requirements")
        if (isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float))
                or not 0 <= self.confidence <= 1):
            raise SchemaValidationError("hypothesis confidence must be between zero and one")
        _references(self.evidence_questions, "hypothesis evidence questions", required=False)
        if len(self.evidence_questions) > 3:
            raise SchemaValidationError("hypothesis permits at most three evidence questions")
        if self.previous_hypothesis_ids:
            _text(self.evidence_driven_difference, "hypothesis evidence-driven difference")
        elif self.evidence_driven_difference:
            raise SchemaValidationError("hypothesis difference requires an identified prior hypothesis")

    @property
    def mechanism_fingerprint(self) -> str:
        """Exact normalized mechanism identity; independent critique handles paraphrases."""
        return canonical_hash({
            "mechanism": " ".join(self.mechanism.casefold().split()),
            "observed_failure": " ".join(self.observed_failure.casefold().split()),
            "surfaces": sorted(self.changed_surfaces),
        })


@dataclass(frozen=True, slots=True)
class HypothesisCritiqueDecision(StrictSchema):
    """Scientific merit, deliberately separate from authorization to implement/run."""

    hypothesis_id: str
    supported: bool
    relevant: bool
    materially_distinct: bool
    falsifiable: bool
    evidence_supported: bool
    task_consistent: bool
    deployment_consistent: bool
    connected_to_observed_failure: bool
    reasons: tuple[str, ...]
    duplicate_of: str | None = None

    def __post_init__(self) -> None:
        """Require support to agree with every scientific criterion."""
        _text(self.hypothesis_id, "hypothesis critique identity")
        criteria = (self.relevant, self.materially_distinct, self.falsifiable,
                    self.evidence_supported, self.task_consistent,
                    self.deployment_consistent, self.connected_to_observed_failure)
        if (any(type(value) is not bool for value in (*criteria, self.supported))
                or self.supported != all(criteria)):
            raise SchemaValidationError("hypothesis support requires every scientific criterion")
        _references(self.reasons, "hypothesis critique reasons")
        if self.duplicate_of is not None:
            _text(self.duplicate_of, "hypothesis duplicate identity")
            if self.supported or self.materially_distinct:
                raise SchemaValidationError("a duplicate hypothesis cannot be supported as distinct")


@dataclass(frozen=True, slots=True)
class HypothesisRecord(StrictSchema):
    """Auditable lifecycle record preserving the proposer and independent critic."""

    hypothesis: ResearchHypothesis
    original_hypothesis_id: str
    original_content_hash: str
    proposer_role: str
    proposer_request_id: str
    proposer_call_id: str
    response_index: int
    decision: HypothesisCritiqueDecision | None = None
    critic_request_id: str | None = None
    critic_call_id: str | None = None
    deterministic_rejection: str | None = None

    def __post_init__(self) -> None:
        """Bind unchanged scientific content to separate proposer and critic calls."""
        for name in ("original_hypothesis_id", "proposer_role", "proposer_request_id", "proposer_call_id"):
            _text(getattr(self, name), f"hypothesis record {name}")
        if type(self.response_index) is not int or self.response_index < 0:
            raise SchemaValidationError("hypothesis response index must be nonnegative")
        if (re.fullmatch(r"[0-9a-f]{64}", self.original_content_hash) is None
                or replace(self.hypothesis, hypothesis_id=self.original_hypothesis_id).canonical_fingerprint
                != self.original_content_hash):
            raise SchemaValidationError("hypothesis record changed the original scientific content")
        if self.decision is not None:
            if (self.decision.hypothesis_id != self.hypothesis.hypothesis_id
                    or not self.critic_request_id or not self.critic_call_id
                    or self.critic_request_id == self.proposer_request_id
                    or self.critic_call_id == self.proposer_call_id):
                raise SchemaValidationError("hypothesis requires a separately identified independent critique")
        elif self.critic_request_id is not None or self.critic_call_id is not None:
            raise SchemaValidationError("hypothesis critic identity requires an actual decision")
        if self.deterministic_rejection is not None:
            _text(self.deterministic_rejection, "hypothesis deterministic rejection")
            if self.decision is not None:
                raise SchemaValidationError("deterministically rejected hypothesis cannot claim a critic decision")

    @property
    def has_unresolved_requirements(self) -> bool:
        """Identify supported science still needing execution facts."""
        return bool(self.decision is not None and self.decision.supported
                    and self.hypothesis.unresolved_requirements)

    @property
    def status(self) -> str:
        """Expose scientific disposition without claiming execution readiness."""
        if self.deterministic_rejection or (self.decision is not None and not self.decision.supported):
            return "rejected_scientific_hypothesis"
        if self.decision is None:
            return "awaiting_independent_critique"
        return "scientifically_supported_pending_resolution"


@dataclass(frozen=True, slots=True)
class HypothesisResolution(StrictSchema):
    """An explicit link to a separately validated executable proposal, not a pass."""

    hypothesis_id: str
    proposal_id: str
    resolution_summary: str
    evidence_references: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate the explicit, cited hypothesis-to-proposal claim."""
        for name in ("hypothesis_id", "proposal_id", "resolution_summary"):
            _text(getattr(self, name), f"hypothesis resolution {name}")
        _references(self.evidence_references, "hypothesis resolution evidence")


@dataclass(frozen=True, slots=True)
class HypothesisResolutionDecision(StrictSchema):
    """Independent confirmation of scientific continuity and resolved prerequisites."""

    hypothesis_id: str
    proposal_id: str
    resolved: bool
    mechanism_preserved: bool
    requirements_resolved: bool
    evidence_supported: bool
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        """Require all independent resolution criteria to agree."""
        _text(self.hypothesis_id, "resolution decision hypothesis")
        _text(self.proposal_id, "resolution decision proposal")
        criteria = (self.mechanism_preserved, self.requirements_resolved, self.evidence_supported)
        if (any(type(value) is not bool for value in (*criteria, self.resolved))
                or self.resolved != all(criteria)):
            raise SchemaValidationError("hypothesis resolution requires every independent criterion")
        _references(self.reasons, "hypothesis resolution decision reasons")


@dataclass(frozen=True, slots=True)
class HypothesisResolutionRecord(StrictSchema):
    """Retain the exact research call making a hypothesis-to-proposal claim."""

    resolution: HypothesisResolution
    request_id: str
    provider_call_id: str
    decision: HypothesisResolutionDecision | None = None
    critic_request_id: str | None = None
    critic_call_id: str | None = None
    critic_proposal_id: str | None = None
    ledger_proposal_id: str | None = None

    def __post_init__(self) -> None:
        """Authenticate a resolution claim and its independent decision."""
        _text(self.request_id, "hypothesis resolution request")
        _text(self.provider_call_id, "hypothesis resolution provider call")
        for name in ("critic_proposal_id", "ledger_proposal_id"):
            if getattr(self, name) is not None:
                _text(getattr(self, name), f"hypothesis resolution {name}")
        if self.decision is not None:
            # All identifiers must bind the same independently reviewed resolution.
            # pylint: disable-next=too-many-boolean-expressions
            if (self.decision.hypothesis_id != self.resolution.hypothesis_id
                    or self.decision.proposal_id != self.critic_proposal_id
                    or not self.critic_request_id or not self.critic_call_id
                    or self.critic_request_id == self.request_id
                    or self.critic_call_id == self.provider_call_id):
                raise SchemaValidationError("hypothesis conversion lacks an independent bound decision")
        elif self.critic_request_id is not None or self.critic_call_id is not None:
            raise SchemaValidationError("resolution critic identity requires an actual decision")

    @property
    def proposal_id(self) -> str:
        """Resolve the trusted ledger identity without changing original content."""
        return self.ledger_proposal_id or self.critic_proposal_id or self.resolution.proposal_id
