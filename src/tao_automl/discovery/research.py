# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed, evidence-scoped LLM research for AutoML Discovery Mode.

This module owns the language-model trust boundary.  The model never receives a
filesystem handle or an execution primitive and never returns a command.  It
receives a canonical, role-specific evidence view and its response is decoded
into strict schemas before any proposal can reach the recipe compiler.
"""

from __future__ import annotations

import copy
import contextlib
import datetime as dt
import hashlib
import json
import math
import re
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields, replace
from enum import Enum
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Protocol, TypeVar, get_args, get_origin, get_type_hints

from tao_automl.brain.llm_client import (
    LLM_TRANSPORT_FRAMING_TOKEN_BOUND,
    LLMAttemptLifecycleError,
    LLMClient,
    LLMFailureEvidence,
)

from .adapter import AdapterError, CommandTrainerAdapter
from .compatibility import CompositionCandidate, combine_resource_profiles
from .config_extensions import resolve_recipe_parameter_extensions
from .evidence_coverage import source_evidence_coverage
from .expectations import open_leads, unexpected_records
from .patch_precheck import PatchCheckUnavailable, patched_source_texts, source_patch_problems
from .input_provenance import final_origin_identifiers, origin_text_is_ambiguous, project_input_origins
from .evidence import (
    EvidenceLeakageError,
    EvidenceKind,
    EvidenceProvider,
    EvidenceQuery,
    EvidenceRecord,
    EvidenceView,
    LeakagePolicy,
    authenticated_source_evidence_ids,
    collect_evidence as collect_provider_evidence,
    contains_test_information,
    filter_evidence,
    source_evidence_location,
    validate_evidence_provenance,
)
from .leakage import (
    TEST_NAMESPACE_KEYS,
    contains_final_scoped_artifact_reference,
    contains_generic_scoped_measurement_text,
    contains_structured_result_payload,
    is_measurement_key,
    is_numeric_measurement_scalar,
    is_protocol_coordinate_key,
    is_test_data_payload_key,
    is_test_scope_key,
    is_test_scope_metadata_key,
    is_unit_test_metadata_mapping,
    mapping_declares_test_scope,
    mapping_has_nested_envelope_test_scope,
    normalize_structured_key,
)
from .research_prompts import (
    EXPLORATION_METHOD,
    GROUNDING_CRITERION_DESCRIPTION,
    build_system_prompt,
    build_user_prompt,
)
from .research_hypotheses import (
    HypothesisCritiqueDecision, HypothesisRecord,
    HypothesisResolution, HypothesisResolutionDecision, HypothesisResolutionRecord, ResearchHypothesis,
)
from .retrieval_context import bounded_retrieval_context
from .research_replenishment import (
    category_refill_counts, initial_refill_counts, merge_refill, validate_replenishment_rounds,
)
from .proposal_equivalence import configuration_behavior_equivalent
from .optimizer_policy import ResearchOptimizationPolicy
from .static_evidence import StaticEvidenceProjection, project_static_records
from .schema import (
    BudgetEnvelope,
    CheckpointShapeEffect,
    ConfigMutation,
    ConfigMutationKind,
    DatasetSpec,
    DependencyAction,
    DependencyChange,
    DeploymentConstraints,
    ExperimentPlan,
    FinalTestPolicy,
    HardwareLimits,
    ImplementationKind,
    LicenseReview,
    MaturityLevel,
    NewFileOperation,
    NON_BASELINE_SEARCH_SPACE_REQUIRED,
    PredictedEffect,
    SettledChoice,
    VariationScope,
    ProblemSpec,
    ProposalStatus,
    ResearchIntent,
    ResourceProfile,
    ResearchEvidencePacket,
    ResearchProposal,
    effective_research_intent,
    SearchParameter,
    SearchParameterOverride,
    SchemaValidationError,
    SplitPurpose,
    SourcePatchOperation,
    SplitSpec,
    StrictSchema,
    TrainerAdapterSpec,
    TrainingConstraints,
    ValidationPolicy,
    canonical_hash,
    canonical_json,
    resource_requirement_shortfalls,
    validate_inherited_search_space,
)
from .store import (
    contains_high_confidence_credential,
    contains_pre_final_test_measurement,
    sanitize_persisted_diagnostic,
    sanitize_persisted_diagnostic_payload,
)


class ResearchError(RuntimeError):
    """Base error for the typed research boundary."""


class ResearchProviderError(ResearchError):
    """A research provider failed to produce a response."""

    def __init__(self, message: str, *, failed_attempts: tuple[LLMFailureEvidence, ...] = ()):
        super().__init__(message)
        if (not isinstance(failed_attempts, tuple) or len(failed_attempts) > 1
                or any(type(item) is not LLMFailureEvidence for item in failed_attempts)):
            raise TypeError("failed provider diagnostics must be typed attempt evidence")
        self.failed_attempts = failed_attempts


class ResearchResponseError(ResearchError):
    """A provider response did not satisfy its role contract."""


class ResearchProposalContractError(ResearchResponseError):
    """One safe typed proposal violates its allocated category or parent behavior."""


class ResearchResponseValidationError(ResearchResponseError):
    """A provider response failed JSON decoding or typed-schema validation."""


class ResearchPlanValidationError(ResearchResponseValidationError):
    """A safe typed planner response failed its proposal-bound contract."""

    def __init__(self, message: str, *, output: PlannerOutput) -> None:
        """Retain the exact typed response for bounded terminal partitioning."""
        super().__init__(message)
        self.output = output


class ResearchSynthesisValidationError(ResearchResponseValidationError):
    """A safe typed synthesizer response failed its allocated envelope."""


class ResearchRepairValidationError(ResearchResponseValidationError):
    """A safe typed proposing response carried a defect its author can correct.

    Raised only while the author may still answer again. The refused response
    is otherwise valid and is retained: if no later answer is valid, it is
    accepted as it is and judged downstream, exactly as it would have been
    without the check. The message is controller-authored; it quotes nothing
    from the response.
    """

    def __init__(self, message: str, *, output: StrictSchema | None = None) -> None:
        """Retain the exact typed response for the fallback."""
        super().__init__(message)
        self.output = output


class _LeakageDiagnosticRule(str, Enum):
    """Trusted diagnostic codes, never provider-authored explanations."""

    STRUCTURED_TEST_FIELD = "structured_test_field"
    SEMANTIC_TEST_MEASUREMENT = "semantic_test_measurement"


class TestLeakageError(ResearchError):
    """Forbidden test-derived information reached a pre-final research stage."""

    def __init__(
        self, message: str = "", *, rule: _LeakageDiagnosticRule | None = None,
        diagnostic_path: str | None = None,
    ) -> None:
        """Keep rejection intact; optional metadata still requires audit sanitization."""
        super().__init__(message)
        self.rule = rule
        self.diagnostic_path = diagnostic_path


class SecretLeakageError(ResearchError):
    """Credential material reached an untrusted research-provider boundary."""


def _prompt_audit_validation_error(exc: Exception) -> str:
    """Describe a failed response without persisting quarantined measurements.

    A leakage exception can contain the exact rejected provider text or field
    path.  Prompt-audit records are selection-visible durable artifacts, so
    copying that diagnostic verbatim would both retain the forbidden value and
    make the persistence firewall reject the audit itself.  Retain the error
    class and an authenticated digest while allowing the original exception to
    reach the caller unchanged. Only trusted rule codes and bounded, statically
    declared schema paths may accompany the digest; raw values never do.
    """
    if isinstance(exc, TestLeakageError):
        diagnostic = ""
        if isinstance(exc.rule, _LeakageDiagnosticRule):
            diagnostic = f"; rule={exc.rule.value}"
            safe_path = _safe_leakage_diagnostic_path(exc.diagnostic_path)
            if safe_path is not None:
                diagnostic += f"; schema_path={safe_path}"
        return (
            "TestLeakageError: leakage policy rejected provider response; "
            f"detail_sha256={canonical_hash(str(exc))}{diagnostic}"
        )
    if isinstance(exc, SecretLeakageError):
        return (
            "SecretLeakageError: credential material rejected from provider response; "
            f"detail_sha256={canonical_hash(str(exc))}"
        )
    # Provider transports and plugins may place request URLs, authorization
    # values, or free-form holdout diagnostics in otherwise ordinary exception
    # messages.  The exception still reaches the caller unchanged; only the
    # selection-visible prompt-audit representation crosses this sanitizer.
    return sanitize_persisted_diagnostic(f"{type(exc).__name__}: {exc}")


class IndependentCriticError(ResearchError):
    """Independent scientific-critic coverage could not be proven."""


class ResearchCritiqueValidationError(IndependentCriticError, ResearchResponseValidationError):
    """Safe typed critique violates its exact candidate/ledger contract."""


class ResearchTokenBudgetError(ResearchError):
    """A research request cannot fit its caller-authorized token envelope."""


class ResearchRole(str, Enum):
    """Logical LLM roles in the Discovery workflow."""

    PROBLEM_COMPILER = "problem_compiler"
    BASELINE_DIAGNOSTICIAN = "baseline_diagnostician"
    DATA_AND_LABEL_DIAGNOSTICIAN = "data_and_label_diagnostician"
    METRIC_AND_LOSS_DIAGNOSTICIAN = "metric_and_loss_diagnostician"
    MODEL_AND_ARCHITECTURE_RESEARCHER = "model_and_architecture_researcher"
    OPTIMIZATION_RESEARCHER = "optimization_researcher"
    TASK_SPECIALIST_RESEARCHER = "task_specialist_researcher"
    LITERATURE_AND_EVIDENCE_RESEARCHER = "literature_and_evidence_researcher"
    SYSTEMS_AND_DEPLOYMENT_RESEARCHER = "systems_and_deployment_researcher"
    EXPLORATORY_RESEARCHER = "exploratory_researcher"
    SCIENTIFIC_CRITIC = "scientific_critic"
    IMPLEMENTATION_PLANNER = "implementation_planner"
    EXPERIMENT_RESULT_ANALYST = "experiment_result_analyst"
    NEXT_GENERATION_SYNTHESIZER = "next_generation_synthesizer"


INVESTIGATION_ROLES: tuple[ResearchRole, ...] = (
    ResearchRole.BASELINE_DIAGNOSTICIAN,
    ResearchRole.DATA_AND_LABEL_DIAGNOSTICIAN,
    ResearchRole.METRIC_AND_LOSS_DIAGNOSTICIAN,
    ResearchRole.MODEL_AND_ARCHITECTURE_RESEARCHER,
    ResearchRole.OPTIMIZATION_RESEARCHER,
    ResearchRole.TASK_SPECIALIST_RESEARCHER,
    ResearchRole.LITERATURE_AND_EVIDENCE_RESEARCHER,
    ResearchRole.SYSTEMS_AND_DEPLOYMENT_RESEARCHER,
    # Runs last: it reads every earlier investigator's ideas and works where
    # none of them went, without needing an observed failure to start from.
    ResearchRole.EXPLORATORY_RESEARCHER,
)


class GenerationCategory(str, Enum):
    """Evidence-driven allocation categories for a later research wave."""

    REFINE_SUCCESSFUL_MECHANISMS = "refine_successful_mechanisms"
    ADDRESS_REMAINING_FAILURE_MODES = "address_remaining_failure_modes"
    COMPOSE_COMPLEMENTARY_WINNERS = "compose_complementary_winners"
    HIGH_NOVELTY_CHALLENGERS = "high_novelty_challengers"
    # Available only when the prior packet's expectation ledger holds a result
    # that left its predicted interval; otherwise its slots are redistributed.
    FOLLOW_UP_UNEXPECTED_RESULTS = "follow_up_unexpected_results"


@dataclass(frozen=True, slots=True)
class GenerationAllocation(StrictSchema):
    """Configurable shares on a restart-stable, non-starving slot schedule.

    The four scheduled categories share every wave and sum to one.
    ``follow_up_unexpected_results`` is a separate reserve: a share of a wave
    that is handed to follow-ups only when the previous generation produced a
    lead (see :func:`tao_automl.discovery.expectations.open_leads`). ``None``
    selects :data:`DEFAULT_FOLLOW_UP_RESERVE` and is not serialized, so a
    configuration that never mentions the reserve has the same identity as one
    written before the reserve existed.
    """

    refine_successful_mechanisms: float = 0.35
    address_remaining_failure_modes: float = 0.30
    compose_complementary_winners: float = 0.25
    high_novelty_challengers: float = 0.10
    follow_up_unexpected_results: float | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True},
    )

    MAXIMUM_FOLLOW_UP_RESERVE: ClassVar[float] = 0.5
    # Smallest wave that always keeps one slot for an experiment no failure
    # asks for. A small share would otherwise schedule none for several waves.
    MINIMUM_WAVE_FOR_EXPLORATION: ClassVar[int] = 4

    def __post_init__(self) -> None:
        """Require finite nonnegative shares; the scheduled ones sum to one."""
        if (isinstance(self.follow_up_unexpected_results, (int, float))
                and not isinstance(self.follow_up_unexpected_results, bool)
                and self.follow_up_unexpected_results == DEFAULT_FOLLOW_UP_RESERVE):
            # Writing the default explicitly is the same configuration as not
            # writing it, and must have the same identity.
            object.__setattr__(self, "follow_up_unexpected_results", None)
        scheduled = tuple(getattr(self, category.value) for category in self.scheduled_categories())
        values = (*scheduled, self.follow_up_share)
        if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in values):
            raise SchemaValidationError("generation allocation values must be numbers")
        if any(not math.isfinite(float(value)) or value < 0 for value in values):
            raise SchemaValidationError("generation allocation values must be finite and non-negative")
        if not math.isclose(sum(scheduled), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise SchemaValidationError(
                "generation allocation values other than the follow-up reserve must sum to 1.0"
            )
        if self.follow_up_share > self.MAXIMUM_FOLLOW_UP_RESERVE:
            raise SchemaValidationError(
                "follow_up_unexpected_results reserve must not exceed "
                f"{self.MAXIMUM_FOLLOW_UP_RESERVE}"
            )

    @staticmethod
    def scheduled_categories() -> tuple[GenerationCategory, ...]:
        """Return the categories that share every wave, in schedule order."""
        return tuple(
            category for category in GenerationCategory
            if category is not GenerationCategory.FOLLOW_UP_UNEXPECTED_RESULTS
        )

    @property
    def follow_up_share(self) -> float:
        """Return the configured follow-up reserve share, resolving the default."""
        return (
            DEFAULT_FOLLOW_UP_RESERVE if self.follow_up_unexpected_results is None
            else self.follow_up_unexpected_results
        )

    def share(self, category: GenerationCategory) -> float:
        """Return one category's configured share."""
        if category is GenerationCategory.FOLLOW_UP_UNEXPECTED_RESULTS:
            return self.follow_up_share
        return getattr(self, category.value)

    def follow_up_reserve(self, total: int) -> int:
        """Return the slots handed to follow-ups when there is a lead to follow.

        The share is rounded to the nearest slot, to at least one slot, and
        never to more than ``MAXIMUM_FOLLOW_UP_RESERVE`` of the wave rounded
        down. A wave of one slot therefore reserves nothing.
        """
        if total <= 0 or self.follow_up_share <= 0:
            return 0
        share = Fraction(str(self.follow_up_share))
        ceiling = int(total * Fraction(str(self.MAXIMUM_FOLLOW_UP_RESERVE)))
        return min(ceiling, max(1, int(total * share + Fraction(1, 2))))

    def counts(
        self,
        total: int,
        *,
        generation_number: int = 1,
        unavailable: Sequence[GenerationCategory] = (),
        reserve_follow_up: bool = False,
    ) -> Mapping[GenerationCategory, int]:
        """Allocate one generation's slots without resetting fractional shares.

        In the canonical stream, category i's kth slot has virtual finish time
        k / weight_i; enum order breaks exact ties. Generation g takes slots
        [(g-1)*total, g*total). Only unavailable slots are redistributed, using
        the eligible stream at that same offset. Thus changing parent
        availability cannot displace an eligible category's scheduled slots.
        Every continuously eligible positive-weight category recurs, although
        a finite campaign need not reach a tiny-weight category's first slot.

        Prefix arithmetic takes at most three tie/next-event selections, not a
        replay of prior generations. Decimal fractions avoid float tie drift.
        No eligible positive weight means zero slots, never an enabled fallback.

        A wave of ``MINIMUM_WAVE_FOR_EXPLORATION`` or more slots whose schedule
        holds no high-novelty slot gives it one, provided that category's share
        is positive and it is not listed as unavailable. Exploration then never
        disappears from a campaign merely because its share is small and the
        campaign is short.

        With ``reserve_follow_up`` the follow-up reserve is carved out of this
        wave after the schedule is computed. Both adjustments take one slot at
        a time from the category that holds the most slots relative to its
        share in this wave (the later category on a tie), so a category with a
        large share is not the one that always pays. The schedule itself, and
        so every other generation's window, is unchanged by whether a slot was
        moved or a reserve was taken.
        """
        if isinstance(total, bool) or not isinstance(total, int) or total < 0:
            raise ValueError("total proposal count must be a non-negative integer")
        if (isinstance(generation_number, bool) or not isinstance(generation_number, int)
                or generation_number < 1):
            raise ValueError("generation_number must be a positive integer")
        follow_up = GenerationCategory.FOLLOW_UP_UNEXPECTED_RESULTS
        ordered = self.scheduled_categories()
        if any(not isinstance(category, GenerationCategory) for category in unavailable):
            raise ValueError("unavailable categories must be typed GenerationCategory values")
        excluded = frozenset(unavailable) - {follow_up}
        ratios = {
            category: Fraction(str(getattr(self, category.value)))
            for category in ordered if getattr(self, category.value) > 0
        }

        def prefix(size: int, enabled: tuple[GenerationCategory, ...]) -> dict[GenerationCategory, int]:
            values = {category: 0 for category in ordered}
            if not enabled:
                return values
            weight = sum(ratios[category] for category in enabled)
            for category in enabled:
                values[category] = int(size * ratios[category] // weight)
            for _ in range(size - sum(values.values())):
                selected = min(enabled, key=lambda category: (values[category] + 1) / ratios[category])
                values[selected] += 1
            return values

        offset = (generation_number - 1) * total
        enabled = tuple(ratios)
        before, after = prefix(offset, enabled), prefix(offset + total, enabled)
        result = {category: after[category] - before[category] for category in ordered}
        displaced = sum(result[category] for category in excluded)
        for category in excluded:
            result[category] = 0
        eligible = tuple(category for category in enabled if category not in excluded)
        if displaced and eligible:
            before, after = prefix(offset, eligible), prefix(offset + displaced, eligible)
            for category in eligible:
                result[category] += after[category] - before[category]
        novelty = GenerationCategory.HIGH_NOVELTY_CHALLENGERS
        keeps_exploring = (
            total >= self.MINIMUM_WAVE_FOR_EXPLORATION and novelty in ratios
            and novelty not in excluded
        )

        def donor() -> GenerationCategory | None:
            # The wave's guaranteed exploratory slot is never the one given up.
            holders = [
                category for category in ordered
                if result[category] > (1 if keeps_exploring and category is novelty else 0)
            ]
            if not holders:
                return None
            return max(holders, key=lambda category: (
                result[category] / ratios[category], ordered.index(category)))

        if keeps_exploring and result[novelty] == 0:
            source = donor()
            if source is not None:
                result[source] -= 1
                result[novelty] = 1
        reserved = 0
        if reserve_follow_up and follow_up not in unavailable:
            for _ in range(self.follow_up_reserve(total)):
                source = donor()
                if source is None:
                    break
                result[source] -= 1
                reserved += 1
        result[follow_up] = reserved
        return MappingProxyType({category: result[category] for category in GenerationCategory})

    def lineage_count_scenarios(
        self,
        total: int,
        *,
        generation_number: int,
        parent_recipes_available: bool | None = None,
        composition_candidates_available: bool | None = None,
        unexpected_results_available: bool | None = None,
    ) -> tuple[Mapping[GenerationCategory, int], ...]:
        """Enumerate feasible lineage states for shared dispatch upper bounds.

        A graph-authorized composition implies authenticated parents. Unknown
        future lineage is a union of these states, not an all-parents-present
        assumption: redistribution can activate a different category/call.
        Whether a later wave has a lead to follow is equally unknown in
        advance, so both states are enumerated unless it is given.
        """
        if any(value is not None and not isinstance(value, bool) for value in (
            parent_recipes_available, composition_candidates_available,
            unexpected_results_available,
        )):
            raise ValueError("lineage availability must be boolean or unknown")
        scenarios: list[Mapping[GenerationCategory, int]] = []
        matched_lineage = False
        for parents, compositions in ((False, False), (True, False), (True, True)):
            if parent_recipes_available is not None and parents != parent_recipes_available:
                continue
            if composition_candidates_available is not None and compositions != composition_candidates_available:
                continue
            matched_lineage = True
            for unexpected in (False, True):
                if unexpected_results_available is not None and unexpected != unexpected_results_available:
                    continue
                unavailable = tuple(category for category, available in (
                    (GenerationCategory.REFINE_SUCCESSFUL_MECHANISMS, parents),
                    (GenerationCategory.COMPOSE_COMPLEMENTARY_WINNERS, compositions),
                ) if not available)
                counts = self.counts(
                    total, generation_number=generation_number, unavailable=unavailable,
                    reserve_follow_up=unexpected,
                )
                if counts not in scenarios:
                    scenarios.append(counts)
        if not matched_lineage:
            raise ValueError("composition availability requires authenticated parents")
        return tuple(scenarios)


# Share of a wave handed to follow-ups of a lead when the configuration does
# not set one.
DEFAULT_FOLLOW_UP_RESERVE = 0.15

DEFAULT_GENERATION_ALLOCATION = GenerationAllocation()

_ROLES_ADDED_AFTER_PROTOCOL_48 = frozenset({ResearchRole.EXPLORATORY_RESEARCHER})

# Provider schemas and the local decoder share these finite envelope limits.
# Source patches remain large enough for focused trainer changes, while the
# aggregate transport ceiling prevents a single role from streaming forever.
_JSON_STRING_MAX_LENGTH = 32_768
_JSON_ARRAY_MAX_ITEMS = 64
_JSON_OBJECT_MAX_PROPERTIES = 128
_STRUCTURED_RESPONSE_MAX_BYTES = 131_072
_PROVIDER_SCHEMA_PROFILE = "portable-structural-v1"
_LOCALLY_ENFORCED_SCHEMA_LIMITS = frozenset({"maxItems", "maxLength"})
_LOWERCASE_SHA256_PATTERN = r"^[0-9a-f]{64}$"
_DEFAULT_INVOCATION_COLLECTION_LIMIT = 8


def _provider_transport_schema(value: Any) -> Any:
    """Project the local response schema onto a portable provider subset.

    Some OpenAI-compatible gateways translate ``response_format`` to an
    OpenAPI schema implementation which rejects the JSON Schema ``maxLength``
    and ``maxItems`` keywords. Discovery still enforces both limits after
    decoding and always applies a hard streaming byte ceiling, so omitting
    only those redundant constraints preserves the safety boundary while
    retaining provider-side shape, type, enum, and required-field guidance.
    """
    if isinstance(value, Mapping):
        return {
            str(key): _provider_transport_schema(child)
            for key, child in value.items()
            if key not in _LOCALLY_ENFORCED_SCHEMA_LIMITS
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_provider_transport_schema(child) for child in value]
    return value


def _invocation_bound_response_schema(
    schema_type: type[StrictSchema],
    role: ResearchRole,
    generation_number: int,
    *,
    collection_limits: Mapping[str, int] | None = None,
    evidence_reference_ids: Sequence[str] = (),
    proposal_reference_ids: Sequence[str] = (),
    hypothesis_reference_ids: Sequence[str] = (),
    prior_hypothesis_reference_ids: Sequence[str] = (),
    duplicate_reference_ids: Sequence[str] = (),
    operator_surfaces: Sequence[str] = (),
    generation_category: str | None = None,
    parent_parameter_hashes: Mapping[str, Mapping[str, str]] | None = None,
) -> Mapping[str, Any]:
    """Bind role-owned fields to the exact invocation before transport.

    A generic dataclass schema can only say that ``role`` is one member of the
    role enum and that ``generation_number`` is non-negative.  Those are
    insufficient instructions for a live model: both values are orchestrator
    facts, not scientific output.  Narrow every matching object property in a
    private copy of the schema so provider-side structured output cannot choose
    a different role or generation.  Local dataclass and role validation remain
    the final trust boundary.
    """
    if isinstance(generation_number, bool) or generation_number < 0:
        raise ValueError("generation_number must be a non-negative integer")
    for name, values in (
        ("evidence_reference_ids", evidence_reference_ids),
        ("proposal_reference_ids", proposal_reference_ids),
        ("hypothesis_reference_ids", hypothesis_reference_ids),
        ("prior_hypothesis_reference_ids", prior_hypothesis_reference_ids),
        ("duplicate_reference_ids", duplicate_reference_ids),
    ):
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError(f"{name} must contain only non-empty strings")
        if len(values) != len(set(values)):
            raise ValueError(f"{name} must not contain duplicates")
    schema = copy.deepcopy(json_schema_for(schema_type))
    parent_hashes = dict(parent_parameter_hashes or {})
    if any(
        not isinstance(parent, str) or not parent
        or not isinstance(parameters, Mapping)
        or any(not isinstance(name, str) or not name
               or not isinstance(digest, str)
               or re.fullmatch(r"[0-9a-f]{64}", digest) is None
               for name, digest in parameters.items())
        for parent, parameters in parent_hashes.items()
    ):
        raise ValueError("parent_parameter_hashes requires trusted parent/name/SHA-256 mappings")

    for field_name, limit in (collection_limits or {}).items():
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit < 0
            or limit > _JSON_ARRAY_MAX_ITEMS
        ):
            raise ValueError(
                f"collection limit for {field_name!r} must be between zero "
                f"and {_JSON_ARRAY_MAX_ITEMS}"
            )
        properties = schema.get("properties")
        field_schema = (
            properties.get(field_name) if isinstance(properties, Mapping) else None
        )
        if not isinstance(field_schema, dict) or field_schema.get("type") != "array":
            raise ValueError(
                f"collection limit target {field_name!r} is not a response array"
            )
        field_schema["maxItems"] = limit
        existing = field_schema.get("description")
        capacity_note = f"This invocation permits at most {limit} items."
        field_schema["description"] = (
            f"{existing} {capacity_note}" if isinstance(existing, str) else capacity_note
        )

    def bind(value: Any) -> None:
        if isinstance(value, Mapping):
            properties = value.get("properties")
            if isinstance(properties, Mapping):
                hashes_schema = properties.get("parent_parameter_hashes")
                if (parent_hashes and isinstance(hashes_schema, dict)
                        and "name" in properties and "replacement" in properties):
                    # These are controller facts, not values the model should
                    # calculate. Keep parents optional: a proposal may derive
                    # from a subset of the visible eligible recipes.
                    hashes_schema["properties"] = {
                        parent: {"type": "string", "enum": sorted(set(parameters.values()))}
                        for parent, parameters in sorted(parent_hashes.items()) if parameters
                    }
                    hashes_schema["additionalProperties"] = False
                    parameter_names = sorted({name for parameters in parent_hashes.values() for name in parameters})
                    properties["name"]["enum"] = parameter_names
                    for name in parameter_names:
                        value.setdefault("allOf", []).append({
                            "if": {"properties": {"name": {"const": name}}, "required": ["name"]},
                            "then": {"properties": {"parent_parameter_hashes": {
                                "type": "object",
                                "properties": {
                                    parent: {"type": "string", "enum": [parameters[name]]}
                                    for parent, parameters in sorted(parent_hashes.items()) if name in parameters
                                },
                                "additionalProperties": False,
                            }}},
                        })
                evidence_schema = properties.get("evidence_references")
                if evidence_reference_ids and isinstance(evidence_schema, dict):
                    items = evidence_schema.get("items")
                    if isinstance(items, dict):
                        items["enum"] = list(evidence_reference_ids)
                        evidence_schema["description"] = (
                            "Every item must exactly match one evidence or context "
                            "reference ID supplied to this invocation."
                        )
                proposal_schema = properties.get("proposal_id")
                if proposal_reference_ids and isinstance(proposal_schema, dict):
                    proposal_schema["enum"] = list(proposal_reference_ids)
                hypothesis_schema = properties.get("hypothesis_id")
                if hypothesis_reference_ids and isinstance(hypothesis_schema, dict):
                    hypothesis_schema["enum"] = list(hypothesis_reference_ids)
                history_schema = properties.get("previous_hypothesis_ids")
                if isinstance(history_schema, dict):
                    if prior_hypothesis_reference_ids:
                        history_schema["items"]["enum"] = list(prior_hypothesis_reference_ids)
                    else:
                        history_schema["maxItems"] = 0
                        difference_schema = properties.get("evidence_driven_difference")
                        if isinstance(difference_schema, dict):
                            difference_schema["enum"] = [""]
                            difference_schema["minLength"] = 0
                            difference_schema["description"] = (
                                "No prior hypothesis is visible; this must be an empty string."
                            )
                surfaces_schema = properties.get("changed_surfaces")
                if operator_surfaces and isinstance(surfaces_schema, dict):
                    surface_items = surfaces_schema.get("items")
                    if isinstance(surface_items, dict):
                        surface_items["enum"] = list(operator_surfaces)
                        surfaces_schema["description"] = (
                            "Use exact operator-declared config/source surface names; do not rename them."
                        )
                role_schema = properties.get("role")
                if isinstance(role_schema, dict):
                    role_schema["enum"] = [role.value]
                generation_schema = properties.get("generation_number")
                if isinstance(generation_schema, dict):
                    generation_schema["enum"] = [generation_number]
                    generation_schema["minimum"] = generation_number
                    generation_schema["maximum"] = generation_number
            for child in value.values():
                bind(child)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for child in value:
                bind(child)

    bind(schema)
    if schema_type is CriticOutput:
        for name in ("decisions", "hypothesis_decisions"):
            field_schema = schema["properties"][name]["items"]["properties"]["duplicate_of"]
            field_schema["enum"] = [None, *duplicate_reference_ids]
            field_schema["description"] = (
                "Null or the exact identity of a visible current/prior hypothesis or proposal. "
                "A scientific hypothesis may duplicate an executable proposal's mechanism. "
                "Never refer to yourself or invent an identity."
            )
    if schema_type is InvestigationOutput:
        resolutions = schema["properties"]["hypothesis_resolutions"]
        if prior_hypothesis_reference_ids:
            resolutions["items"]["properties"]["hypothesis_id"]["enum"] = list(prior_hypothesis_reference_ids)
        else:
            resolutions["maxItems"] = 0
        if (role == ResearchRole.NEXT_GENERATION_SYNTHESIZER
                and generation_category == GenerationCategory.COMPOSE_COMPLEMENTARY_WINNERS.value):
            schema["properties"]["hypotheses"]["maxItems"] = 0
            schema["description"] = (
                "Choose exactly one response: concrete proposals with composition_abstention "
                "omitted or null; OR zero proposals with a justified non-null composition_abstention. "
                "Never combine proposals and an abstention."
            )
            schema["properties"]["composition_abstention"]["description"] = (
                "A non-null abstention is valid only with an empty proposals array; all exposed "
                "candidate identities, scientific justification and evidence references remain required."
            )
        else:
            schema["properties"]["composition_abstention"] = {
                "type": "null",
                "description": (
                    "This is not a composition-synthesis invocation. Omit composition_abstention "
                    "or set it to null; do not return an abstention object."
                ),
            }
    return schema


def _validate_invocation_collection_limits(
    payload: Any,
    response_schema: Mapping[str, Any],
) -> None:
    """Enforce invocation-specific top-level array limits after transport.

    Portable provider schemas omit ``maxItems`` because some supported gateways
    reject it. The exact local response contract retains those bounds, so a
    provider cannot exceed an invocation's scientific capacity merely because
    transport-side enforcement was unavailable.
    """
    if not isinstance(payload, Mapping):
        return
    properties = response_schema.get("properties")
    if not isinstance(properties, Mapping):
        return
    for field_name, field_schema in properties.items():
        if not isinstance(field_schema, Mapping):
            continue
        maximum = field_schema.get("maxItems")
        value = payload.get(field_name)
        if (
            isinstance(maximum, int)
            and not isinstance(maximum, bool)
            and isinstance(value, list)
            and len(value) > maximum
        ):
            raise SchemaValidationError(
                f"provider response {field_name} exceeded invocation maxItems "
                f"({len(value)} > {maximum})"
            )


def _validate_invocation_enums(
    payload: Any,
    response_schema: Mapping[str, Any],
    path: str = "$",
) -> None:
    """Recursively enforce provider-visible enums at the trusted boundary."""
    allowed = response_schema.get("enum")
    if isinstance(allowed, list) and payload not in allowed:
        raise SchemaValidationError(
            "provider response contains evidence not visible in its exact prompt "
            f"or an identifier outside the invocation enum at {path}"
        )
    if isinstance(payload, Mapping):
        properties = response_schema.get("properties")
        if not isinstance(properties, Mapping):
            return
        for name, value in payload.items():
            child_schema = properties.get(name)
            if isinstance(child_schema, Mapping):
                _validate_invocation_enums(
                    value, child_schema, f"{path}.{name}"
                )
    elif isinstance(payload, list):
        item_schema = response_schema.get("items")
        if isinstance(item_schema, Mapping):
            for index, value in enumerate(payload):
                _validate_invocation_enums(
                    value, item_schema, f"{path}[{index}]"
                )


@dataclass(frozen=True, slots=True)
class ResearchFinding(StrictSchema):
    """One evidence-cited observation, inference, and recommended action."""

    finding_id: str
    role: ResearchRole
    generation_number: int
    observation: str
    inference: str
    recommended_action: str
    evidence_references: tuple[str, ...]
    confidence: float
    evidence_questions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate identity, evidence support, and bounded confidence."""
        if not self.finding_id.strip():
            raise SchemaValidationError("finding.finding_id must not be empty")
        if self.generation_number < 0:
            raise SchemaValidationError("finding.generation_number must be non-negative")
        for name in ("observation", "inference", "recommended_action"):
            if not getattr(self, name).strip():
                raise SchemaValidationError(f"finding.{name} must not be empty")
        if not self.evidence_references:
            raise SchemaValidationError("finding.evidence_references must not be empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise SchemaValidationError("finding.confidence must be between zero and one")
        if (not isinstance(self.evidence_questions, tuple)
                or len(self.evidence_questions) > 3
                or any(not isinstance(question, str) or not question.strip()
                       or len(question) > 1024 for question in self.evidence_questions)
                or len(set(self.evidence_questions)) != len(self.evidence_questions)):
            raise SchemaValidationError("finding.evidence_questions requires up to three distinct bounded questions")


@dataclass(frozen=True, slots=True)
class ProblemFieldResolution(StrictSchema):
    """Verbatim provenance for one compiler-resolved critical contract leaf."""

    field_path: str
    source_reference: str
    supporting_excerpt: str

    def __post_init__(self) -> None:
        """Require compact, auditable source attribution."""
        if not self.field_path.strip() or not self.source_reference.strip():
            raise SchemaValidationError(
                "problem field resolution path and source_reference must not be empty"
            )
        if not self.supporting_excerpt.strip():
            raise SchemaValidationError(
                "problem field resolution supporting_excerpt must not be empty"
            )
        if len(self.supporting_excerpt) > 4096:
            raise SchemaValidationError(
                "problem field resolution supporting_excerpt exceeds 4096 characters"
            )


@dataclass(frozen=True, slots=True)
class ProblemCompilerOutput(StrictSchema):
    """Typed response returned by the natural-language problem compiler."""

    role: ResearchRole
    generation_number: int
    problem_spec: ProblemSpec
    field_resolutions: tuple[ProblemFieldResolution, ...] = ()


_CRITICAL_COMPILER_FIELD_PATHS = (
    "primary_metric.name",
    "primary_metric.direction",
    "primary_metric.evaluator_key",
    "primary_metric.definition",
    "secondary_metrics",
    "dataset.splits",
    "evaluator.semantics",
    "validation_policy.exploration_split_names",
    "validation_policy.confirmation_split_names",
    "final_test_policy.split_names",
    "comparison_protocol",
)


def _mapping_path_state(value: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    """Return whether a dotted mapping path is present and its value."""
    current: Any = value
    for component in path.split("."):
        if not isinstance(current, Mapping) or component not in current:
            return False, None
        current = current[component]
    return True, current


def _validate_problem_field_resolutions(
    output: ProblemCompilerOutput,
    problem_statement: str,
    explicit_configuration: Mapping[str, Any],
    evidence_sources: Mapping[str, str],
) -> None:
    """Reject silently invented metric, split, evaluator, or comparison facts.

    Operator-authored explicit leaves need no additional citation.  Every
    critical value filled by the model must instead cite a verbatim excerpt of
    the natural-language statement or one prompt-visible evidence record.
    Missing values remain valid here and surface as ordinary ProblemSpec
    execution blockers; populated but ungrounded values fail closed.
    """
    explicit = _normalized_explicit_problem_configuration(explicit_configuration)
    compiled = output.problem_spec.to_dict()
    resolutions: dict[str, ProblemFieldResolution] = {}
    allowed_paths = set(_CRITICAL_COMPILER_FIELD_PATHS)

    def required_terms(path: str) -> tuple[str, ...]:
        present, value = _mapping_path_state(compiled, path)
        if not present or value in (None, "", [], {}):
            return ()
        if path == "dataset.splits":
            return tuple(
                str(item[key])
                for item in value
                for key in ("name", "purpose")
                if item.get(key) is not None
            )
        if path == "secondary_metrics":
            return tuple(
                str(item[key])
                for item in value
                for key in ("name", "direction", "evaluator_key", "definition")
                if item.get(key)
            )
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return tuple(str(item) for item in value)
        return (str(value),)

    for resolution in output.field_resolutions:
        if resolution.field_path not in allowed_paths:
            raise ResearchResponseError(
                "problem compiler cited an unsupported critical field path: "
                + resolution.field_path
            )
        if resolution.field_path in resolutions:
            raise ResearchResponseError(
                "problem compiler returned duplicate grounding for "
                + resolution.field_path
            )
        source = (
            problem_statement
            if resolution.source_reference == "problem_statement"
            else evidence_sources.get(resolution.source_reference)
        )
        if source is None:
            raise ResearchResponseError(
                "problem compiler grounding cites an unavailable source for "
                + resolution.field_path
            )
        if resolution.supporting_excerpt not in source:
            raise ResearchResponseError(
                "problem compiler grounding excerpt is not verbatim source text for "
                + resolution.field_path
            )
        folded_excerpt = resolution.supporting_excerpt.casefold()
        unsupported_terms = tuple(
            term for term in required_terms(resolution.field_path)
            if term.casefold() not in folded_excerpt
        )
        if unsupported_terms:
            raise ResearchResponseError(
                "problem compiler grounding excerpt does not state the compiled value for "
                + resolution.field_path
            )
        resolutions[resolution.field_path] = resolution

    missing: list[str] = []
    for path in _CRITICAL_COMPILER_FIELD_PATHS:
        explicit_present, _ = _mapping_path_state(explicit, path)
        compiled_present, compiled_value = _mapping_path_state(compiled, path)
        # Empty/absent values are not inventions. ProblemSpec reports them as
        # unresolved execution blockers where the contract requires them.
        populated = compiled_present and compiled_value not in (None, "", [], {})
        if populated and not explicit_present and path not in resolutions:
            missing.append(path)
    if missing:
        raise ResearchResponseError(
            "problem compiler populated critical fields without verbatim grounding: "
            + ", ".join(missing)
        )


_EXPLICIT_PROBLEM_VALIDATION_STUB: Mapping[str, Any] = MappingProxyType({
    "problem_id": "explicit-problem-validation",
    "task_description": "Facts not supplied here must be compiled from the problem statement.",
    "modalities": ("unspecified",),
    "trainer": None,
    "repository": None,
    "base_configuration": None,
    "primary_metric": None,
    "dataset": None,
    "evaluator": None,
    "validation_policy": None,
    "final_test_policy": None,
    "global_compute_budget": None,
})


def _normalized_explicit_problem_configuration(
    explicit_configuration: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate a partial operator-authored ``ProblemSpec`` before transport.

    Top-level ``ProblemSpec`` fields may be omitted so the problem compiler can
    resolve them, but every such field that is supplied is parsed through the
    same strict schema used for a complete :class:`ProblemSpec`. Nested typed
    contracts therefore cannot carry unknown keys, invalid enum values, missing
    required identity fields, or invalid constraint combinations into an LLM
    prompt. Backward-compatible auxiliary facts remain context only and receive
    no authority over the compiled schema.
    """
    if not isinstance(explicit_configuration, Mapping):
        raise SchemaValidationError("explicit_configuration: expected object")
    # Canonicalization rejects NaN, arbitrary objects, and non-string mapping
    # keys before any provider can observe them.
    supplied = json.loads(canonical_json(explicit_configuration))
    if "final_test" in supplied:
        if "final_test_policy" in supplied:
            raise SchemaValidationError(
                "explicit_configuration: final_test and final_test_policy cannot both be supplied"
            )
        supplied["final_test_policy"] = supplied.pop("final_test")

    problem_fields = {field.name for field in fields(ProblemSpec) if field.init}
    structured = {
        key: value for key, value in supplied.items() if key in problem_fields
    }
    auxiliary = {
        key: value for key, value in supplied.items() if key not in problem_fields
    }

    candidate = {
        **dict(_EXPLICIT_PROBLEM_VALIDATION_STUB),
        **structured,
    }
    try:
        parsed = ProblemSpec.from_dict(candidate, path="explicit_configuration")
    except SchemaValidationError as exc:
        detail = str(exc)
        if detail.startswith("explicit_configuration"):
            raise
        raise SchemaValidationError(
            f"explicit_configuration: {detail}"
        ) from exc
    canonical = parsed.to_dict()
    origin_blockers = parsed.input_origin_blockers()
    if origin_blockers:
        raise SchemaValidationError("; ".join(origin_blockers))
    # Explicit empty defaults validate but remain omitted in durable contracts.
    canonical.setdefault("input_provenance", [])
    canonical.setdefault("engineering_reuse_approval", None)
    if isinstance(canonical.get("known_baseline"), dict):
        canonical["known_baseline"].setdefault("initializer_artifact_id", None)

    def retain_supplied_shape(validated: Any, raw: Any, path: str) -> Any:
        if isinstance(raw, Mapping):
            if not isinstance(validated, Mapping):  # pragma: no cover - schema is defensive.
                raise SchemaValidationError(f"{path}: expected object")
            return {
                key: retain_supplied_shape(validated[key], value, f"{path}.{key}")
                for key, value in raw.items()
            }
        if isinstance(raw, list):
            if not isinstance(validated, list) or len(validated) != len(raw):
                raise SchemaValidationError(f"{path}: invalid array")
            return [
                retain_supplied_shape(item, raw[index], f"{path}[{index}]")
                for index, item in enumerate(validated)
            ]
        return validated

    # Keep only explicitly supplied leaves. Defaults introduced solely to
    # validate the partial record must remain available for the LLM to resolve.
    normalized = retain_supplied_shape(
        canonical, structured, "explicit_configuration"
    )
    # Backward-compatible free-form known facts remain prompt context. They do
    # not map to ProblemSpec fields and therefore never gain merge authority.
    # Their JSON shape was already canonicalized above, and leakage/secret
    # guards run before provider transport.
    normalized.update(auxiliary)
    return normalized


def validate_explicit_problem_configuration(
    explicit_configuration: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Return a canonical, strictly validated partial ``ProblemSpec`` mapping."""
    return MappingProxyType(
        _normalized_explicit_problem_configuration(explicit_configuration)
    )


def _is_redacted_explicit_value(value: Any) -> bool:
    if isinstance(value, Mapping):
        return value.get("redacted_final_only_record") is True
    if not isinstance(value, str):
        return False
    normalized = value.strip().casefold()
    return (
        normalized in {"[redacted_final_only]", "[redacted_final_field]"}
        or normalized.startswith("redacted-final-only-")
        or normalized.startswith("redacted-final-inclusive-")
    )


def _first_explicit_mismatch(
    actual: Any,
    expected: Any,
    *,
    path: str = "explicit_configuration",
    ignore_redactions: bool,
) -> str | None:
    """Return the first provider drift path without echoing sensitive values."""
    if ignore_redactions and _is_redacted_explicit_value(expected):
        return None
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            return path
        for key, child in expected.items():
            if key not in actual:
                return f"{path}.{key}"
            mismatch = _first_explicit_mismatch(
                actual[key], child,
                path=f"{path}.{key}",
                ignore_redactions=ignore_redactions,
            )
            if mismatch is not None:
                return mismatch
        return None
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return path
        for index, child in enumerate(expected):
            mismatch = _first_explicit_mismatch(
                actual[index], child,
                path=f"{path}[{index}]",
                ignore_redactions=ignore_redactions,
            )
            if mismatch is not None:
                return mismatch
        return None
    return None if canonical_json(actual) == canonical_json(expected) else path


def _first_explicit_shape_mismatch(
    left: Any,
    right: Any,
    *,
    path: str = "explicit_configuration",
) -> str | None:
    if _is_redacted_explicit_value(right):
        return None
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            return path
        if set(left) != set(right):
            return path
        for key in left:
            mismatch = _first_explicit_shape_mismatch(
                left[key], right[key], path=f"{path}.{key}",
            )
            if mismatch is not None:
                return mismatch
        return None
    if isinstance(left, list) or isinstance(right, list):
        if not isinstance(left, list) or not isinstance(right, list):
            return path
        if len(left) != len(right):
            return path
        for index, child in enumerate(left):
            mismatch = _first_explicit_shape_mismatch(
                child, right[index], path=f"{path}[{index}]",
            )
            if mismatch is not None:
                return mismatch
    return None


def _overlay_explicit_problem_configuration(actual: Any, explicit: Any) -> Any:
    if isinstance(actual, Mapping) and isinstance(explicit, Mapping):
        merged = copy.deepcopy(dict(actual))
        for key, child in explicit.items():
            merged[key] = (
                _overlay_explicit_problem_configuration(merged[key], child)
                if key in merged else copy.deepcopy(child)
            )
        return merged
    return copy.deepcopy(explicit)


def _problem_spec_explicit_fields(
    explicit_configuration: Mapping[str, Any],
) -> dict[str, Any]:
    names = {field.name for field in fields(ProblemSpec) if field.init}
    return {
        key: value for key, value in explicit_configuration.items() if key in names
    }


def reconcile_explicit_problem_configuration(
    compiled_problem: ProblemSpec,
    explicit_configuration: Mapping[str, Any],
) -> ProblemSpec:
    """Reject provider drift and overlay only operator-authored fields.

    Prompt redaction sentinels are values in the explicit configuration too,
    so a provider must preserve them exactly. The CLI restores their original
    values only after this check through
    :func:`restore_redacted_explicit_problem_configuration`.
    """
    explicit = _problem_spec_explicit_fields(
        _normalized_explicit_problem_configuration(explicit_configuration)
    )
    compiled = compiled_problem.to_dict()
    mismatch = _first_explicit_mismatch(
        compiled, explicit, ignore_redactions=False,
    )
    if mismatch is not None:
        raise ResearchResponseError(
            "problem compiler changed operator-authored explicit configuration at "
            + mismatch
        )
    merged = _overlay_explicit_problem_configuration(compiled, explicit)
    try:
        return ProblemSpec.from_dict(merged, path="compiled_problem_spec")
    except SchemaValidationError as exc:
        raise ResearchResponseError(
            "problem compiler output conflicts with operator-authored explicit configuration"
        ) from exc


def restore_redacted_explicit_problem_configuration(
    compiled_problem: ProblemSpec,
    explicit_configuration: Mapping[str, Any],
    prompt_configuration: Mapping[str, Any],
) -> ProblemSpec:
    """Restore withheld explicit values after the prompt-safe compile call.

    This is deliberately stricter than an unconditional overlay. The prompt
    projection must have exactly the same shape as the original configuration,
    may differ only at explicit redaction sentinels, and the compiled problem
    must already contain the projected values. Thus restoration cannot be used
    to conceal provider drift on a non-withheld operator field.
    """
    all_explicit = _normalized_explicit_problem_configuration(explicit_configuration)
    all_projected = _normalized_explicit_problem_configuration(prompt_configuration)
    shape_mismatch = _first_explicit_shape_mismatch(all_explicit, all_projected)
    if shape_mismatch is not None:
        raise ResearchResponseError(
            "problem compiler prompt projection changed explicit field structure at "
            + shape_mismatch
        )
    projection_mismatch = _first_explicit_mismatch(
        all_explicit, all_projected, ignore_redactions=True,
    )
    if projection_mismatch is not None:
        raise ResearchResponseError(
            "problem compiler prompt projection changed a non-redacted explicit field at "
            + projection_mismatch
        )
    explicit = _problem_spec_explicit_fields(all_explicit)
    projected = _problem_spec_explicit_fields(all_projected)
    compiled = compiled_problem.to_dict()
    compiled_mismatch = _first_explicit_mismatch(
        compiled, projected, ignore_redactions=False,
    )
    if compiled_mismatch is not None:
        raise ResearchResponseError(
            "compiled problem did not retain its authoritative prompt projection at "
            + compiled_mismatch
        )
    merged = _overlay_explicit_problem_configuration(compiled, explicit)
    try:
        return ProblemSpec.from_dict(merged, path="compiled_problem_spec")
    except SchemaValidationError as exc:
        raise ResearchResponseError(
            "restored explicit configuration conflicts with compiled problem fields"
        ) from exc


@dataclass(frozen=True, slots=True)
class CompositionAbstention(StrictSchema):
    """An evidence-backed refusal of exactly the exposed composition choices."""

    candidate_content_hashes: tuple[str, ...]
    reason: str
    evidence_references: tuple[str, ...]

    def __post_init__(self) -> None:
        """Require a finite, exact candidate set and substantive cited reason."""
        hashes = self.candidate_content_hashes
        if (not hashes or len(hashes) != len(set(hashes))
                or any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None for value in hashes)):
            raise SchemaValidationError("composition abstention requires unique candidate SHA-256 identities")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise SchemaValidationError("composition abstention requires a nonempty reason")
        if (not self.evidence_references or len(set(self.evidence_references)) != len(self.evidence_references)
                or any(not isinstance(value, str) or not value.strip() for value in self.evidence_references)):
            raise SchemaValidationError("composition abstention requires unique evidence references")


@dataclass(frozen=True, slots=True)
class InvestigationOutput(StrictSchema):
    """Typed findings and proposals returned by one investigation role."""

    role: ResearchRole
    generation_number: int
    findings: tuple[ResearchFinding, ...]
    proposals: tuple[ResearchProposal, ...]
    composition_abstention: CompositionAbstention | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True}
    )
    hypotheses: tuple[ResearchHypothesis, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True}
    )
    hypothesis_resolutions: tuple[HypothesisResolution, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True}
    )

    def __post_init__(self) -> None:
        """Keep abstention exclusive to an empty synthesizer response."""
        if self.composition_abstention is not None and (
            self.role != ResearchRole.NEXT_GENERATION_SYNTHESIZER or self.proposals
        ):
            raise SchemaValidationError("composition abstention requires a zero-proposal synthesizer response")


@dataclass(frozen=True, slots=True)
class CritiqueDecision(StrictSchema):
    """Independent all-criteria verdict for one research proposal."""

    proposal_id: str
    accepted: bool
    relevant: bool
    materially_distinct: bool
    falsifiable: bool
    evidence_supported: bool
    task_consistent: bool
    deployment_compliant: bool
    trainer_and_hardware_feasible: bool
    repository_support_verified: bool
    connected_to_observed_failure: bool
    lowest_sufficient_maturity: bool
    rejection_reasons: tuple[str, ...] = ()
    duplicate_of: str | None = None

    def __post_init__(self) -> None:
        """Keep the aggregate verdict consistent with every criterion."""
        criteria = (
            self.relevant,
            self.materially_distinct,
            self.falsifiable,
            self.evidence_supported,
            self.task_consistent,
            self.deployment_compliant,
            self.trainer_and_hardware_feasible,
            self.repository_support_verified,
            self.connected_to_observed_failure,
            self.lowest_sufficient_maturity,
        )
        if self.accepted != all(criteria):
            raise SchemaValidationError(
                "critique.accepted must be true exactly when every criterion is true"
            )
        if self.accepted and (self.rejection_reasons or self.duplicate_of):
            raise SchemaValidationError("accepted critique cannot contain rejection information")
        if not self.accepted and not self.rejection_reasons:
            raise SchemaValidationError("rejected critique requires at least one exact reason")
        if self.duplicate_of and self.materially_distinct:
            raise SchemaValidationError("duplicate critique cannot be materially distinct")


@dataclass(frozen=True, slots=True)
class CriticOutput(StrictSchema):
    """Complete independent-critic response for a candidate wave."""

    role: ResearchRole
    generation_number: int
    decisions: tuple[CritiqueDecision, ...]
    hypothesis_decisions: tuple[HypothesisCritiqueDecision, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True}
    )
    hypothesis_resolution_decisions: tuple[HypothesisResolutionDecision, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True}
    )


@dataclass(frozen=True, slots=True)
class PlannerOutput(StrictSchema):
    """Typed implementation plans for all critic-accepted proposals."""

    role: ResearchRole
    generation_number: int
    plans: tuple[ExperimentPlan, ...]


@dataclass(frozen=True, slots=True)
class ResultAnalysisOutput(StrictSchema):
    """Evidence-grounded analysis used to construct the next generation."""

    role: ResearchRole
    generation_number: int
    findings: tuple[ResearchFinding, ...]
    remaining_failure_modes: tuple[str, ...]
    compatibility_findings: tuple[str, ...]
    uncertainty: str

    def __post_init__(self) -> None:
        """Require an explicit uncertainty assessment."""
        if not self.uncertainty.strip():
            raise SchemaValidationError("result_analysis.uncertainty must not be empty")


@dataclass(frozen=True, slots=True)
class ResearchRequest:
    """Exact, replayable request handed to a provider."""

    request_id: str
    role: ResearchRole
    generation_number: int
    system_prompt: str
    user_prompt: str
    context_json: str
    response_contract: str
    response_schema: Mapping[str, Any]
    evidence_record_ids: tuple[str, ...]
    allowed_evidence_kinds: tuple[str, ...]
    metadata: Mapping[str, Any]


def research_request_fingerprint(request: ResearchRequest) -> str:
    """Hash the complete stable request contract independently of provider path.

    ``request_id`` deliberately is not included: it contains the invocation
    sequence. Controller cache scope and physical proposer-attempt IDs are also
    operational authority metadata, not model-visible scientific input. Replay
    binds all scientific prompt and response-contract inputs independently of
    the live or recorded provider used to transport them.
    """
    if not isinstance(request, ResearchRequest):
        raise TypeError("research request fingerprint requires ResearchRequest")
    stable_metadata = {
        key: value for key, value in request.metadata.items()
        if key not in {
            "durable_research_scope",
            "independent_from_request_ids",
        }
    }
    return canonical_hash({
        "role": request.role.value,
        "generation_number": request.generation_number,
        "system_prompt": request.system_prompt,
        "user_prompt": request.user_prompt,
        "context_json": request.context_json,
        "response_contract": request.response_contract,
        "response_schema": dict(request.response_schema),
        "evidence_record_ids": request.evidence_record_ids,
        "allowed_evidence_kinds": request.allowed_evidence_kinds,
        "metadata": stable_metadata,
    })


@dataclass(frozen=True, slots=True)
class ResearchProviderResponse:
    """Provider-neutral JSON response plus non-secret provenance metadata."""

    payload: Mapping[str, Any] | str
    provider_call_id: str
    model: str = ""
    usage: Mapping[str, int | float] | None = None
    metadata: Mapping[str, Any] | None = None


class ResearchProvider(Protocol):
    """Provider protocol used by all typed research roles."""

    @property
    def provider_id(self) -> str:
        """Return the stable provider identity used in prompt audits."""
        raise NotImplementedError

    def complete(self, request: ResearchRequest) -> ResearchProviderResponse:
        """Return one provider response for the exact typed request."""
        raise NotImplementedError

    def maximum_request_tokens(self, request: ResearchRequest) -> int:
        """Return a transport-enforced upper bound for total request usage.

        The bound includes prompt content, provider/message framing, and the
        maximum completion.  Discovery authorizes this amount before allowing
        the provider transport to run.
        """
        raise NotImplementedError


class PromptAuditSink(Protocol):
    """Persistence callback for immutable prompt-audit records."""

    def record_prompt_audit(self, record: "PromptAuditRecord") -> None:
        """Persist one completed or failed prompt audit record."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class PromptAuditRecord(StrictSchema):
    """Exact safe prompt/context plus hashes needed for audit and replay."""

    request_id: str
    role: ResearchRole
    generation_number: int
    provider_id: str
    provider_call_id: str
    model: str
    response_contract: str
    exact_system_prompt: str
    exact_user_prompt: str
    exact_context_json: str
    context_sha256: str
    response_sha256: str
    parsed_response_sha256: str | None
    evidence_record_ids: tuple[str, ...]
    allowed_evidence_kinds: tuple[str, ...]
    provider_metadata: Mapping[str, Any]
    usage: Mapping[str, Any]
    started_at: dt.datetime
    completed_at: dt.datetime
    validation_error: str | None = None
    static_evidence_projection: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Freeze metadata and authenticate context and timestamp ordering."""
        object.__setattr__(self, "provider_metadata", _frozen_mapping(self.provider_metadata))
        object.__setattr__(self, "usage", _frozen_mapping(self.usage))
        object.__setattr__(self, "static_evidence_projection", _frozen_mapping(self.static_evidence_projection))
        if canonical_hash(json.loads(self.exact_context_json)) != self.context_sha256:
            raise SchemaValidationError("prompt_audit.context_sha256 does not match context")
        projection = json.loads(self.exact_context_json).get("static_evidence_projection")
        if self.static_evidence_projection:
            if (not isinstance(projection, Mapping)
                    or projection.get("manifest_sha256") != canonical_hash(self.static_evidence_projection)
                    or projection.get("policy_sha256") != self.static_evidence_projection.get("policy_sha256")):
                raise SchemaValidationError("prompt_audit static projection manifest does not bind context")
        elif projection is not None:
            raise SchemaValidationError("prompt_audit static projection manifest is missing")
        if any(
            value.tzinfo is None or value.utcoffset() is None
            for value in (self.started_at, self.completed_at)
        ):
            raise SchemaValidationError("prompt_audit timestamps must be timezone-aware")
        if self.completed_at < self.started_at:
            raise SchemaValidationError("prompt_audit.completed_at precedes started_at")


class ResearchCallCache(Protocol):
    """Durable checkpoint boundary for one validated typed research call."""

    def replay(
        self,
        request: ResearchRequest,
        *,
        provider_id: str,
    ) -> tuple[ResearchProviderResponse, PromptAuditRecord] | None:
        """Return a previously validated exact-request response, if present."""
        raise NotImplementedError

    def begin_attempt(
        self,
        request: ResearchRequest,
        *,
        provider_id: str,
    ) -> str:
        """Persist and return a unique identity for a new physical attempt."""
        raise NotImplementedError

    def attempt_count(
        self,
        request: ResearchRequest,
        *,
        provider_id: str,
    ) -> int:
        """Count durable attempts for one exact provider-bound request."""
        raise NotImplementedError

    def terminal_failure(
        self,
        request: ResearchRequest,
        *,
        provider_id: str,
    ) -> str | None:
        """Return a safe durable terminal-failure description, if present."""
        raise NotImplementedError

    def record_validated(
        self,
        request: ResearchRequest,
        response: ResearchProviderResponse,
        audit: PromptAuditRecord,
        parsed_response: StrictSchema,
    ) -> None:
        """Publish a response only after every caller-owned validation passes."""
        raise NotImplementedError


class EvidenceQueryCache(Protocol):
    """Durable exact-query cache for dynamic evidence retrieval."""

    def replay(
        self, query: EvidenceQuery, *, provider_fingerprint: str,
    ) -> tuple[EvidenceRecord, ...] | None:
        """Return one authenticated record set or ``None`` before first retrieval."""
        raise NotImplementedError

    def record(
        self,
        query: EvidenceQuery,
        records: Sequence[EvidenceRecord],
        *,
        provider_fingerprint: str,
        retrieval_allocation_id: str,
    ) -> None:
        """Commit the exact query-to-record-set result before prompt visibility."""
        raise NotImplementedError


class EvidenceBudgetExecutor(Protocol):
    """Controller-owned reserve/receipt boundary for one cache-miss retrieval."""

    def __call__(
        self,
        query: EvidenceQuery,
        providers: Sequence[EvidenceProvider],
        provider_fingerprint: str,
        operation: Callable[[str], tuple[EvidenceRecord, ...]],
    ) -> tuple[EvidenceRecord, ...]:
        """Reserve before invoking ``operation`` and durably reconcile usage."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class ProposalLedgerOrigin(StrictSchema):
    """Bind a canonical proposal identity to its unchanged audited occurrence."""

    ledger_proposal_id: str
    original_proposal_id: str
    original_content_hash: str
    original_record_hash: str
    role: ResearchRole
    request_id: str
    proposal_index: int
    generation_category: str | None = None

    def __post_init__(self) -> None:
        """Require explicit occurrence identity and authenticated content digests."""
        for value in (self.ledger_proposal_id, self.original_proposal_id, self.request_id):
            if not isinstance(value, str) or not value.strip():
                raise SchemaValidationError("proposal ledger origin requires nonempty identifiers")
        for value in (self.original_content_hash, self.original_record_hash):
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise SchemaValidationError("proposal ledger origin requires SHA-256 content identities")
        if (isinstance(self.proposal_index, bool) or not isinstance(self.proposal_index, int)
                or self.proposal_index < 0 or not isinstance(self.role, ResearchRole)):
            raise SchemaValidationError("proposal ledger origin has invalid role or occurrence index")
        if self.generation_category is not None and self.generation_category not in {
            item.value for item in GenerationCategory
        }:
            raise SchemaValidationError("proposal ledger origin has an invalid generation category")


@dataclass(frozen=True, slots=True)
class FindingLedgerOrigin(StrictSchema):
    """A deterministic local-ID alias, bound to the untouched audited finding."""

    resolved_finding_id: str
    original_finding_id: str
    original_record_hash: str
    request_id: str


@dataclass(frozen=True, slots=True)
class CompositionAbstentionRecord(StrictSchema):
    """Retain a non-experimental research outcome bound to its exact typed call."""

    request_id: str
    parsed_response_sha256: str
    abstention: CompositionAbstention

    def __post_init__(self) -> None:
        """Require complete request and typed-response identities."""
        if (not self.request_id or re.fullmatch(r"[0-9a-f]{64}", self.parsed_response_sha256) is None):
            raise SchemaValidationError("composition abstention record lacks its audited response identity")


@dataclass(frozen=True, slots=True)
class ResearchGeneration(StrictSchema):
    """Typed output of one proposal/critique/planning generation."""

    generation_number: int
    proposals: tuple[ResearchProposal, ...]
    rejected_proposals: tuple[ResearchProposal, ...]
    findings: tuple[ResearchFinding, ...]
    critiques: tuple[CritiqueDecision, ...]
    plans: tuple[ExperimentPlan, ...]
    proposal_categories: Mapping[str, str]
    allocation_counts: Mapping[str, int]
    audit_request_ids: tuple[str, ...]
    proposal_origins: tuple[ProposalLedgerOrigin, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True}
    )
    finding_origins: tuple[FindingLedgerOrigin, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True}
    )
    composition_abstentions: tuple[CompositionAbstentionRecord, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True}
    )
    hypothesis_records: tuple[HypothesisRecord, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True}
    )
    hypothesis_resolutions: tuple[HypothesisResolutionRecord, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True}
    )

    def __post_init__(self) -> None:
        """Freeze allocations and require exact accepted-plan coverage."""
        object.__setattr__(self, "proposal_categories", _frozen_mapping(self.proposal_categories))
        object.__setattr__(self, "allocation_counts", _frozen_mapping(self.allocation_counts))
        abstention_ids = [item.request_id for item in self.composition_abstentions]
        if (len(abstention_ids) != len(set(abstention_ids))
                or not set(abstention_ids).issubset(self.audit_request_ids)):
            raise SchemaValidationError("research_generation abstentions lack unique audited request bindings")
        findings_by_id = {item.finding_id: item for item in self.findings}
        origin_ids = [item.resolved_finding_id for item in self.finding_origins]
        if len(origin_ids) != len(set(origin_ids)):
            raise SchemaValidationError("research_generation finding origins must be unique")
        for origin in self.finding_origins:
            finding = findings_by_id.get(origin.resolved_finding_id)
            if (
                finding is None or origin.request_id not in self.audit_request_ids
                or replace(finding, finding_id=origin.original_finding_id).canonical_fingerprint
                != origin.original_record_hash
            ):
                raise SchemaValidationError("research_generation finding origin lacks its audited content binding")
        ids = [proposal.proposal_id for proposal in (*self.proposals, *self.rejected_proposals)]
        if len(ids) != len(set(ids)):
            raise SchemaValidationError("research_generation proposal IDs must be unique")
        origin_keys = [(item.request_id, item.proposal_index) for item in self.proposal_origins]
        if len(origin_keys) != len(set(origin_keys)) or any(
            item.ledger_proposal_id not in ids or item.request_id not in self.audit_request_ids
            for item in self.proposal_origins
        ):
            raise SchemaValidationError("research_generation proposal origins lack unique audited ledger bindings")
        proposals_by_id = {item.proposal_id: item for item in (*self.proposals, *self.rejected_proposals)}
        for origin in self.proposal_origins:
            original_identity = replace(
                proposals_by_id[origin.ledger_proposal_id],
                proposal_id=origin.original_proposal_id, content_hash="",
            )
            if original_identity.content_hash != origin.original_content_hash:
                raise SchemaValidationError("research_generation identity reconciliation changed scientific content")
        if {plan.proposal_id for plan in self.plans} != {
            proposal.proposal_id for proposal in self.proposals
        }:
            raise SchemaValidationError("research_generation plans must cover accepted proposals")
        hypothesis_ids = [item.hypothesis.hypothesis_id for item in self.hypothesis_records]
        if len(hypothesis_ids) != len(set(hypothesis_ids)):
            raise SchemaValidationError("research_generation hypothesis identities must be unique")
        for record in self.hypothesis_records:
            # Keep origin, disposition and independent-critic audit checks inseparable.
            # pylint: disable-next=too-many-boolean-expressions
            if (record.hypothesis.generation_number != self.generation_number
                    or record.proposer_request_id not in self.audit_request_ids
                    or (record.decision is None and record.deterministic_rejection is None)
                    or (record.critic_request_id is not None and record.critic_request_id not in self.audit_request_ids)):
                raise SchemaValidationError("research_generation hypothesis lacks complete audited disposition")
        for record in self.hypothesis_resolutions:
            if (record.request_id not in self.audit_request_ids
                    or record.proposal_id not in proposals_by_id
                    or (record.critic_request_id is not None and record.critic_request_id not in self.audit_request_ids)):
                raise SchemaValidationError("hypothesis resolution lacks its audited proposal outcome")

    @property
    def resolved_hypothesis_ids(self) -> tuple[str, ...]:
        """Only accepted proposals supersede research-only pending status; gates still apply."""
        accepted = {item.proposal_id for item in self.proposals}
        unsupported = {item.hypothesis.hypothesis_id for item in self.hypothesis_records
                       if not item.has_unresolved_requirements}
        return tuple(sorted({item.resolution.hypothesis_id for item in self.hypothesis_resolutions
                             if item.proposal_id in accepted
                             and item.decision is not None and item.decision.resolved
                             and item.resolution.hypothesis_id not in unsupported}))

    @property
    def has_unresolved_hypotheses(self) -> bool:
        """Pending science is not absence of a materially distinct idea."""
        return any(item.has_unresolved_requirements
                   and item.hypothesis.hypothesis_id not in self.resolved_hypothesis_ids
                   for item in self.hypothesis_records)

    @property
    def pending_hypothesis_requirement_kinds(self) -> tuple[str, ...]:
        """Let controllers route evidence gaps separately from profiling/authority."""
        return tuple(sorted({requirement.kind.value
                             for item in self.hypothesis_records if item.has_unresolved_requirements
                             and item.hypothesis.hypothesis_id not in self.resolved_hypothesis_ids
                             for requirement in item.hypothesis.unresolved_requirements}))


@dataclass(frozen=True, slots=True)
class ParentRecipeEvidence(StrictSchema):
    """Authenticated scientific and implementation view of a strong parent.

    Recipe IDs in an evidence packet are otherwise opaque labels.  A
    synthesizer cannot preserve a parent's behavior unless the controller
    supplies the exact proposal and compiled plan that produced it.  This
    view deliberately omits isolated workspace/output paths while retaining
    every typed behavior-changing operation and its measured metrics.
    """

    recipe_id: str
    recipe_content_hash: str
    proposal: ResearchProposal
    experiment_plan: ExperimentPlan
    measured_metrics: Mapping[str, float]
    faithful_experiment_ids: tuple[str, ...]
    resource_profile: ResourceProfile

    def __post_init__(self) -> None:
        """Reject weak, mismatched, or unauthenticated parent descriptions."""
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,254}", self.recipe_id):
            raise SchemaValidationError("parent_recipe.recipe_id must be portable")
        if not re.fullmatch(r"[0-9a-f]{64}", self.recipe_content_hash):
            raise SchemaValidationError(
                "parent_recipe.recipe_content_hash must be a lowercase SHA-256 digest"
            )
        if self.proposal.status not in {
            ProposalStatus.SCREENED,
            ProposalStatus.PROMOTED,
        }:
            raise SchemaValidationError(
                "parent_recipe.proposal must be faithfully screened or promoted"
            )
        if self.experiment_plan.proposal_id != self.proposal.proposal_id:
            raise SchemaValidationError(
                "parent_recipe experiment plan does not belong to its proposal"
            )
        if not self.measured_metrics:
            raise SchemaValidationError(
                "parent_recipe.measured_metrics must contain faithful screening evidence"
            )
        normalized_metrics: dict[str, float] = {}
        for name, value in self.measured_metrics.items():
            if (
                not isinstance(name, str)
                or not name.strip()
                or isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise SchemaValidationError(
                    "parent_recipe.measured_metrics must contain finite named values"
                )
            normalized_metrics[name] = float(value)
        if not self.faithful_experiment_ids or len(self.faithful_experiment_ids) != len(
            set(self.faithful_experiment_ids)
        ):
            raise SchemaValidationError(
                "parent_recipe.faithful_experiment_ids must be non-empty and unique"
            )
        if any(
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,254}", item)
            for item in self.faithful_experiment_ids
        ):
            raise SchemaValidationError(
                "parent_recipe.faithful_experiment_ids must be portable identifiers"
            )
        object.__setattr__(
            self, "measured_metrics", MappingProxyType(normalized_metrics)
        )


class LLMClientResearchProvider:
    """Adapter from the existing OpenAI-compatible :class:`LLMClient`."""

    # Preflight and transport share LLMClient's canonical byte-based bound,
    # including the complete structured-output schema.  This fixed allowance
    # covers provider framing outside that serialized request independently of
    # the model tokenizer.
    TRANSPORT_FRAMING_TOKEN_BOUND = LLM_TRANSPORT_FRAMING_TOKEN_BOUND
    MAX_RESPONSE_BYTES = 131_072
    STRUCTURED_OUTPUT_MODES = frozenset({"json_schema", "json_object"})

    def __init__(self, client: LLMClient, *, provider_id: str | None = None):
        retries = getattr(client.config, "max_retries", 1)
        if retries != 1:
            raise ValueError(
                "Discovery LLM clients must perform exactly one physical attempt; "
                "retries require a separately budgeted resume"
            )
        self.client = client
        mode = getattr(client.config, "structured_output_mode", "json_schema")
        if mode not in self.STRUCTURED_OUTPUT_MODES:
            raise ValueError(
                "Discovery llm_structured_output_mode must be json_schema or json_object"
            )
        configured_ceiling = getattr(
            client.config, "max_response_bytes", self.MAX_RESPONSE_BYTES
        )
        if (
            isinstance(configured_ceiling, bool)
            or not isinstance(configured_ceiling, int)
            or configured_ceiling <= 0
        ):
            raise ValueError("Discovery llm_max_response_bytes must be a positive integer")
        if configured_ceiling > self.MAX_RESPONSE_BYTES:
            raise ValueError(
                "Discovery llm_max_response_bytes cannot exceed the hard "
                f"{self.MAX_RESPONSE_BYTES}-byte ceiling"
            )
        self.structured_output_mode = mode
        self.max_response_bytes = configured_ceiling
        self.stream_responses = getattr(client.config, "stream_responses", True)
        if not isinstance(self.stream_responses, bool):
            raise ValueError("Discovery llm_stream_responses must be boolean")
        # A provider response is a function of more than endpoint and model.
        # Bind every resolved, non-secret LLM/transport setting that can alter
        # response bytes or whether the response is accepted.  Neither the
        # endpoint nor credential value is retained: only an endpoint digest
        # and the fact that credentials are configured enter the in-memory
        # canonical object, and only its final digest is exposed or persisted.
        redacted_configuration = self._redacted_configuration()
        self._configuration_fingerprint = canonical_hash(
            redacted_configuration
        )
        provider_namespace = provider_id or "llm-client"
        self._provider_id = (
            f"{provider_namespace}:{self._configuration_fingerprint}"
        )

    def _redacted_configuration(self) -> Mapping[str, Any]:
        """Return current response semantics without endpoint or key values."""
        config = self.client.config
        mode = getattr(config, "structured_output_mode", "json_schema")
        response_ceiling = getattr(
            config, "max_response_bytes", self.MAX_RESPONSE_BYTES
        )
        streamed = getattr(config, "stream_responses", True)
        model = getattr(config, "model", "") or "unspecified-model"
        endpoint = getattr(config, "endpoint", "") or "unspecified-endpoint"
        return {
            "client_type": (
                f"{type(self.client).__module__}.{type(self.client).__qualname__}"
            ),
            "endpoint_identity": canonical_hash(endpoint),
            "model": model,
            "credentials_configured": bool(
                getattr(config, "api_key", "")
            ),
            "temperature": getattr(config, "temperature", 0.7),
            "max_tokens": getattr(config, "max_tokens", 4096),
            "timeout": getattr(config, "timeout", 120),
            "max_retries": getattr(config, "max_retries", 1),
            "retry_delay": getattr(config, "retry_delay", 2.0),
            "structured_output_mode": mode,
            "max_response_bytes": response_ceiling,
            "stream_responses": streamed,
            "provider_schema_profile": (
                _PROVIDER_SCHEMA_PROFILE
                if mode == "json_schema"
                else None
            ),
            "json_parsing_contract": {
                "json_mode": True,
                "strict_json": True,
                "repair_json": True,
            },
        }

    def _assert_configuration_unchanged(self) -> None:
        if canonical_hash(self._redacted_configuration()) != (
            self._configuration_fingerprint
        ):
            raise ResearchProviderError(
                "LLM provider configuration changed after its identity was bound"
            )

    @property
    def provider_id(self) -> str:
        """Return the stable, endpoint-redacted provider identity."""
        self._assert_configuration_unchanged()
        return self._provider_id

    @property
    def configuration_fingerprint(self) -> str:
        """Return a secret-free identity for exact response semantics."""
        self._assert_configuration_unchanged()
        return self._configuration_fingerprint

    @staticmethod
    def _messages(request: ResearchRequest) -> list[dict[str, str]]:
        """Return the exact role messages sent for a typed request."""
        return [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": request.user_prompt},
        ]

    def note_retry_reason(self, request: ResearchRequest, reason: str) -> None:
        """Remember why the previous answer to this request was refused.

        The engine calls this only with its own controller-authored text. The
        next transport of the same request appends it, so a retry is a
        correction and not a blind resample; the request itself, and so its
        identity in the durable cache, is unchanged.
        """
        self._retry_reasons = {research_request_fingerprint(request): str(reason)[:2000]}

    def _messages_for(self, request: ResearchRequest, *, consume: bool = True) -> list[dict[str, str]]:
        messages = self._messages(request)
        pending = getattr(self, "_retry_reasons", {})
        fingerprint = research_request_fingerprint(request)
        reason = pending.pop(fingerprint, None) if consume else pending.get(fingerprint)
        if reason:
            messages.append({
                "role": "user",
                "content": (
                    "Your previous answer to this same request was refused by a deterministic "
                    "check for this reason: " + reason + " Return the complete answer again "
                    "with that corrected and everything else unchanged."
                ),
            })
        return messages

    def _transport_options(self, request: ResearchRequest) -> dict[str, Any]:
        """Return request options shared by preflight and physical transport."""
        options: dict[str, Any] = {
            "json_mode": True,
            "stream": self.stream_responses,
        }
        if self.structured_output_mode == "json_schema":
            options.update({
                "response_schema": _provider_transport_schema(
                    request.response_schema
                ),
                "response_schema_name": f"discovery_{request.role.value}",
            })
        return options

    def complete(self, request: ResearchRequest) -> ResearchProviderResponse:
        """Invoke the existing LLM client in strict JSON mode."""
        self._assert_configuration_unchanged()
        chat_kwargs = {
            **self._transport_options(request),
            "max_response_bytes": self.max_response_bytes,
            "strict_json": True,
            "repair_json": True,
        }
        response = self.client.chat(
            self._messages_for(request),
            **chat_kwargs,
        )
        if not response.ok:
            raise ResearchProviderError(
                response.error or "LLM provider failed",
                failed_attempts=getattr(response, "failed_attempts", ()),
            )
        payload: Mapping[str, Any] | str
        if isinstance(response.json_content, Mapping):
            payload = response.json_content
        else:
            payload = response.content
        return ResearchProviderResponse(
            payload=payload,
            provider_call_id=canonical_hash({
                "request_id": request.request_id,
                "response": payload,
                "latency_ms": response.latency_ms,
            }),
            model=getattr(self.client.config, "model", ""),
            usage=response.usage or {},
            metadata={
                "latency_ms": response.latency_ms,
                "finish_reason": getattr(response, "finish_reason", None),
                "response_bytes": getattr(response, "response_bytes", 0),
                "json_repair": getattr(response, "json_repair", None),
                "structured_output_mode": self.structured_output_mode,
                "provider_schema_profile": (
                    _PROVIDER_SCHEMA_PROFILE
                    if self.structured_output_mode == "json_schema"
                    else None
                ),
                "streamed": self.stream_responses,
            },
        )

    def maximum_request_tokens(self, request: ResearchRequest) -> int:
        """Return a conservative bound for prompt, framing, and completion."""
        self._assert_configuration_unchanged()
        return self.client.maximum_request_tokens(
            self._messages_for(request, consume=False),
            **self._transport_options(request),
        )


class RecordedResearchProvider:
    """Deterministic queued responses for tests, offline runs, and replay."""

    def __init__(
        self,
        responses: Mapping[ResearchRole | str, Sequence[Mapping[str, Any] | str] | Mapping[str, Any] | str],
        *,
        provider_id: str = "recorded-research-provider",
        model: str = "recorded",
        strict_request_matching: bool = False,
    ):
        self._provider_id = provider_id
        self.model = model
        self.strict_request_matching = strict_request_matching
        self.requests: list[ResearchRequest] = []
        self._responses: dict[str, list[Mapping[str, Any] | str]] = {}
        for role, supplied in responses.items():
            key = role.value if isinstance(role, ResearchRole) else str(role)
            if isinstance(supplied, Sequence) and not isinstance(supplied, (str, bytes, Mapping)):
                queue = list(supplied)
            else:
                queue = [supplied]  # type: ignore[list-item]
            if strict_request_matching:
                for entry in queue:
                    if not isinstance(entry, Mapping) or set(entry) != {
                        "request_fingerprint", "response",
                    }:
                        raise ValueError(
                            "strict recorded response entries require exactly "
                            "request_fingerprint and response"
                        )
                    fingerprint = entry["request_fingerprint"]
                    if not isinstance(fingerprint, str) or re.fullmatch(
                        r"[0-9a-f]{64}", fingerprint
                    ) is None:
                        raise ValueError(
                            "strict recorded response request_fingerprint is invalid"
                        )
            self._responses[key] = copy.deepcopy(queue)

    @property
    def provider_id(self) -> str:
        """Return the stable recorded-provider identity."""
        return self._provider_id

    def complete(self, request: ResearchRequest) -> ResearchProviderResponse:
        """Consume the next deterministic response for the requested role."""
        self.requests.append(request)
        queue = self._responses.get(request.role.value, [])
        if not queue:
            raise ResearchProviderError(f"no recorded response for role {request.role.value}")
        if self.strict_request_matching:
            entry = queue[0]
            assert isinstance(entry, Mapping)
            actual = research_request_fingerprint(request)
            if entry["request_fingerprint"] != actual:
                raise ResearchProviderError(
                    "recorded response request fingerprint does not match the exact "
                    f"{request.role.value} prompt/context contract"
                )
            queue.pop(0)
            payload = entry["response"]
        else:
            payload = queue.pop(0)
        call_number = sum(item.role == request.role for item in self.requests)
        return ResearchProviderResponse(
            payload=copy.deepcopy(payload),
            provider_call_id=f"{self.provider_id}:{request.role.value}:{call_number}",
            model=self.model,
            usage={"prompt_tokens": 0, "completion_tokens": 0},
            metadata={"recorded": True},
        )

    def maximum_request_tokens(self, request: ResearchRequest) -> int:
        """Recorded traces perform no metered model inference."""
        del request
        return 0

    def remaining(self) -> Mapping[str, int]:
        """Return unconsumed response counts by role."""
        return MappingProxyType({key: len(value) for key, value in self._responses.items()})

    def assert_exhausted(self) -> None:
        """Fail when a deterministic trace contains unused responses."""
        remaining = {key: count for key, count in self.remaining().items() if count}
        if remaining:
            raise AssertionError(f"unused recorded research responses: {remaining}")


# Evidence kinds are intentionally domain-neutral. Unknown kinds are never sent
# to an LLM unless an application explicitly extends this map.
_ROLE_EVIDENCE_ALLOWLISTS: dict[ResearchRole, frozenset[str]] = {
    ResearchRole.PROBLEM_COMPILER: frozenset({
        "problem_contract", "user_document", "repository_documentation",
        "trainer_configuration", "trainer_schema", "baseline",
    }),
    ResearchRole.BASELINE_DIAGNOSTICIAN: frozenset({
        "baseline", "prior_experiment", "metric_report", "failure_slice_report",
        "repository_source", "repository_documentation", "trainer_configuration",
        "trainer_schema", "dataset_contract", "evaluator_contract",
    }),
    ResearchRole.DATA_AND_LABEL_DIAGNOSTICIAN: frozenset({
        "dataset_contract", "repository_source", "repository_documentation",
        "trainer_configuration", "trainer_schema", "baseline", "prior_experiment",
        "metric_report", "failure_slice_report", "user_document",
    }),
    ResearchRole.METRIC_AND_LOSS_DIAGNOSTICIAN: frozenset({
        "evaluator_contract", "repository_source", "repository_documentation",
        "trainer_configuration", "trainer_schema", "baseline", "prior_experiment",
        "metric_report", "failure_slice_report", "user_document",
    }),
    ResearchRole.MODEL_AND_ARCHITECTURE_RESEARCHER: frozenset({
        "repository_source", "repository_documentation", "trainer_configuration",
        "trainer_schema", "baseline", "prior_experiment", "metric_report",
        "failure_slice_report", "user_document", "external_literature", "internal_search",
    }),
    ResearchRole.OPTIMIZATION_RESEARCHER: frozenset({
        "repository_source", "repository_documentation", "trainer_configuration",
        "trainer_schema", "baseline", "prior_experiment", "metric_report",
        "failure_slice_report", "user_document", "external_literature", "internal_search",
    }),
    ResearchRole.TASK_SPECIALIST_RESEARCHER: frozenset({
        "dataset_contract", "evaluator_contract", "baseline", "prior_experiment",
        "metric_report", "failure_slice_report", "user_document",
        "external_literature", "internal_search", "repository_documentation",
        "repository_source",
    }),
    ResearchRole.LITERATURE_AND_EVIDENCE_RESEARCHER: frozenset({
        "user_document", "external_literature", "internal_search",
        "repository_documentation", "baseline", "metric_report", "failure_slice_report",
        "repository_source",
    }),
    ResearchRole.SYSTEMS_AND_DEPLOYMENT_RESEARCHER: frozenset({
        "repository_source", "repository_documentation", "trainer_configuration",
        "trainer_schema", "prior_experiment", "hardware_profile", "deployment_contract",
        "external_literature", "internal_search", "user_document", "baseline",
        "metric_report", "failure_slice_report",
    }),
    ResearchRole.EXPLORATORY_RESEARCHER: frozenset({
        "repository_source", "repository_documentation", "trainer_configuration",
        "trainer_schema", "baseline", "prior_experiment", "metric_report",
        "failure_slice_report", "dataset_contract", "evaluator_contract",
        "user_document", "external_literature", "internal_search",
    }),
    ResearchRole.SCIENTIFIC_CRITIC: frozenset({
        "problem_contract", "dataset_contract", "evaluator_contract", "repository_source",
        "repository_documentation", "trainer_configuration", "trainer_schema", "baseline",
        "prior_experiment", "metric_report", "failure_slice_report", "user_document",
        "external_literature", "internal_search", "hardware_profile", "deployment_contract",
    }),
    ResearchRole.IMPLEMENTATION_PLANNER: frozenset({
        "repository_source", "repository_documentation", "trainer_configuration",
        "trainer_schema", "dataset_contract", "evaluator_contract", "hardware_profile",
        "deployment_contract", "external_literature", "internal_search", "user_document",
    }),
    ResearchRole.EXPERIMENT_RESULT_ANALYST: frozenset({
        "baseline", "prior_experiment", "metric_report", "failure_slice_report", "hardware_profile",
        "deployment_contract", "evaluator_contract", "dataset_contract",
    }),
    ResearchRole.NEXT_GENERATION_SYNTHESIZER: frozenset({
        "problem_contract", "dataset_contract", "evaluator_contract", "repository_source",
        "repository_documentation", "trainer_configuration", "trainer_schema", "baseline",
        "prior_experiment", "metric_report", "failure_slice_report", "user_document",
        "external_literature", "internal_search", "hardware_profile", "deployment_contract",
    }),
}


_PROBLEM_FIELDS: dict[ResearchRole, tuple[str, ...]] = {
    ResearchRole.BASELINE_DIAGNOSTICIAN: (
        "problem_id", "task_description", "modalities", "primary_metric", "secondary_metrics",
        "target_improvement", "known_baseline", "validation_policy", "comparison_protocol",
    ),
    ResearchRole.DATA_AND_LABEL_DIAGNOSTICIAN: (
        "problem_id", "task_description", "modalities", "dataset", "known_baseline",
        "training_constraints", "solution_constraints", "validation_policy",
    ),
    ResearchRole.METRIC_AND_LOSS_DIAGNOSTICIAN: (
        "problem_id", "task_description", "primary_metric", "secondary_metrics", "evaluator",
        "known_baseline", "target_improvement", "comparison_protocol", "training_constraints",
    ),
    ResearchRole.MODEL_AND_ARCHITECTURE_RESEARCHER: (
        "problem_id", "task_description", "modalities", "trainer", "repository",
        "primary_metric", "known_baseline", "solution_constraints", "training_constraints",
        "deployment_constraints", "hardware_limits", "maximum_maturity_level",
    ),
    ResearchRole.OPTIMIZATION_RESEARCHER: (
        "problem_id", "task_description", "trainer", "repository", "base_configuration",
        "primary_metric", "secondary_metrics", "known_baseline", "training_constraints",
        "hardware_limits", "global_compute_budget", "comparison_protocol",
    ),
    ResearchRole.TASK_SPECIALIST_RESEARCHER: (
        "problem_id", "task_description", "modalities", "primary_metric", "secondary_metrics",
        "dataset", "known_baseline", "solution_constraints", "training_constraints",
        "deployment_constraints", "comparison_protocol",
    ),
    ResearchRole.LITERATURE_AND_EVIDENCE_RESEARCHER: (
        "problem_id", "task_description", "modalities", "primary_metric", "dataset",
        "solution_constraints", "training_constraints", "deployment_constraints",
        "hardware_limits", "maximum_maturity_level",
    ),
    ResearchRole.SYSTEMS_AND_DEPLOYMENT_RESEARCHER: (
        "problem_id", "task_description", "trainer", "repository", "base_configuration",
        "training_constraints", "deployment_constraints", "hardware_limits",
        "global_compute_budget", "maximum_maturity_level",
    ),
    ResearchRole.EXPLORATORY_RESEARCHER: (
        "problem_id", "task_description", "modalities", "trainer", "repository",
        "base_configuration", "primary_metric", "secondary_metrics", "dataset",
        "known_baseline", "solution_constraints", "training_constraints",
        "comparison_protocol",
    ),
    ResearchRole.EXPERIMENT_RESULT_ANALYST: (
        "problem_id", "task_description", "primary_metric", "secondary_metrics",
        "known_baseline", "target_improvement", "training_constraints", "deployment_constraints",
        "hardware_limits", "validation_policy", "comparison_protocol",
    ),
}


_ADAPTER_FIELDS: dict[ResearchRole, tuple[str, ...]] = {
    ResearchRole.BASELINE_DIAGNOSTICIAN: (
        "source_revision", "base_config", "train_command", "evaluation_command",
        "metric_parser", "checkpoint_policy", "model_fingerprint",
    ),
    ResearchRole.DATA_AND_LABEL_DIAGNOSTICIAN: (
        "source_revision", "base_config", "schema_paths", "dataset_fingerprint_inputs",
        "relevant_source_files", "immutable_config_fields", "operational_contract",
    ),
    ResearchRole.METRIC_AND_LOSS_DIAGNOSTICIAN: (
        "source_revision", "base_config", "metric_parser", "evaluation_command",
        "schema_paths", "relevant_source_files", "immutable_config_fields",
        "operational_contract",
    ),
    ResearchRole.MODEL_AND_ARCHITECTURE_RESEARCHER: (
        "source_revision", "base_config", "schema_paths", "relevant_source_files",
        "plugin_locations", "model_identity", "model_fingerprint", "checkpoint_policy",
        "capabilities", "operational_contract",
    ),
    ResearchRole.OPTIMIZATION_RESEARCHER: (
        "source_revision", "base_config", "schema_paths", "relevant_source_files",
        "checkpoint_policy", "default_resource_profile", "capabilities",
        "training_budget_config_paths", "operational_contract",
    ),
    ResearchRole.TASK_SPECIALIST_RESEARCHER: (
        "source_revision", "base_config", "schema_paths", "relevant_source_files",
        "model_identity", "capabilities", "operational_contract",
    ),
    ResearchRole.LITERATURE_AND_EVIDENCE_RESEARCHER: (
        "source_revision", "model_identity", "relevant_source_files", "plugin_locations",
    ),
    ResearchRole.SYSTEMS_AND_DEPLOYMENT_RESEARCHER: (
        "source_root", "source_revision", "base_config", "train_command", "evaluation_command",
        "smoke_command", "checkpoint_policy", "relevant_source_files", "plugin_locations",
        "default_resource_profile", "capabilities", "training_budget_config_paths",
        "operational_contract",
    ),
    ResearchRole.EXPLORATORY_RESEARCHER: (
        "source_revision", "base_config", "schema_paths", "relevant_source_files",
        "dataset_fingerprint_inputs", "metric_parser", "checkpoint_policy",
        "model_identity", "default_resource_profile", "capabilities",
        "training_budget_config_paths", "operational_contract",
    ),
    ResearchRole.EXPERIMENT_RESULT_ANALYST: (
        "source_revision", "model_fingerprint", "metric_parser", "checkpoint_policy",
        "default_resource_profile",
    ),
}


# Every investigator can produce executable proposals. Role specialization must
# not hide hard feasibility constraints or registered implementation routes from
# one proposer while exposing them to another. These are operator declarations,
# not new scientific evidence or proof that a capability is implemented. Both
# projections still pass through the existing final-data sanitizers before use;
# role-specific evidence remains scoped by _ROLE_EVIDENCE_ALLOWLISTS.
_SHARED_PROPOSER_PROBLEM_FIELDS = (
    "primary_metric", "secondary_metrics", "target_improvement", "evaluator",
    "comparison_protocol", "validation_policy",
    "solution_constraints", "training_constraints", "deployment_constraints",
    "hardware_limits", "global_compute_budget", "maximum_maturity_level",
)
_SHARED_PROPOSER_ADAPTER_FIELDS = (
    "config_field_bindings", "immutable_config_fields", "relevant_source_files",
    "checkpoint_policy", "operational_contract", "training_budget_config_paths",
    "default_resource_profile", "capabilities", "plugin_locations",
    "feasibility_execution_contract",
    "recipe_config_extension_points",
    "resource_planning_estimates",
)
for _proposing_role in INVESTIGATION_ROLES:
    # All investigators can cost executable proposals. Hiding an operator's
    # phase profile from non-systems roles makes that obligation impossible.
    _ROLE_EVIDENCE_ALLOWLISTS[_proposing_role] = (
        _ROLE_EVIDENCE_ALLOWLISTS[_proposing_role] | {EvidenceKind.HARDWARE_PROFILE.value}
    )
    _PROBLEM_FIELDS[_proposing_role] = tuple(dict.fromkeys((
        *_PROBLEM_FIELDS[_proposing_role], *_SHARED_PROPOSER_PROBLEM_FIELDS,
    )))
    _ADAPTER_FIELDS[_proposing_role] = tuple(dict.fromkeys((
        *_ADAPTER_FIELDS[_proposing_role], *_SHARED_PROPOSER_ADAPTER_FIELDS,
    )))


_SENSITIVE_KEY_RE = re.compile(
    r"(?:^|[_-])(?:test|final[_-]?test|hold[_-]?out|held[_-]?out|final[_-]?evaluation)"
    r"(?:[_-]|$).*(?:metric|score|result|prediction|label|checkpoint|curve|accuracy|"
    r"rmse|mae|mse|loss|error|auc|auroc|precision|recall|f1|map|latency|"
    r"throughput|perplexity|performance|value)"
    r"|(?:metric|score|result|prediction|label|checkpoint|curve|accuracy|rmse|mae|"
    r"mse|loss|error|auc|auroc|precision|recall|f1|map|latency|throughput|"
    r"perplexity|performance|value).*"
    r"(?:^|[_-])(?:test|final[_-]?test|hold[_-]?out|held[_-]?out|final[_-]?evaluation)"
    r"(?:[_-]|$)",
    re.IGNORECASE,
)
_SECRET_KEY_PART_RE = re.compile(
    r"(?:^|_)(?:api_key|apikey|api_secret|secret|client_secret|password|passwd|"
    r"authorization|proxy_authorization|access_token|refresh_token|auth_token|"
    r"bearer_token|id_token|private_key|signing_key|credential|credentials|"
    r"cookie|set_cookie)(?:_|$)",
    re.I,
)
_INLINE_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?ix)"
    r"\b(?:api[\s_-]?key|api[\s_-]?secret|secret|client[\s_-]?secret|"
    r"password|passwd|authorization|proxy[\s_-]?authorization|"
    r"access[\s_-]?token|refresh[\s_-]?token|auth[\s_-]?token|"
    r"bearer[\s_-]?token|id[\s_-]?token|private[\s_-]?key|"
    r"signing[\s_-]?key|credentials?)\b"
    # The optional quote is the closing delimiter of a JSON/YAML-style key;
    # the opening quote precedes the word boundary above.
    r"[\"']?\s*[:=]\s*"
    r"(?:(?:bearer|basic|token|apikey)\s+)?"
    r"(?:\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s,;\r\n]+)",
)
_AUTH_SCHEME_CANDIDATE_RE = re.compile(
    r"(?i)\b(?P<scheme>bearer|basic)\s+"
    r"(?P<token>[A-Za-z0-9][A-Za-z0-9._~+/=-]{3,})"
)
_URL_CREDENTIAL_RE = re.compile(
    r"(?i)\b(?:https?|postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|ssh)://"
    r"[^\s/@:]+:[^\s/@]+@"
)
_PEM_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----.*?"
    r"-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
    re.DOTALL,
)
_KNOWN_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"sk-[A-Za-z0-9_-]{16,}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|"
    r"github_pat_[A-Za-z0-9_]{20,}|"
    r"xox[baprs]-[A-Za-z0-9-]{16,}|"
    r"AKIA[0-9A-Z]{16}|"
    r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    r")(?![A-Za-z0-9])"
)
_REDACTED_SECRET = "[REDACTED_SECRET]"
_SEMANTIC_TEST_MARKER_RE = re.compile(
    r"\b(?:final[\s_-]*test|test(?:[\s_-]*split)?|hold[\s_-]*out|held[\s_-]*out|"
    r"final[\s_-]*evaluation)\b",
    re.I,
)
_SEMANTIC_METRIC_RE = re.compile(
    r"\b(?:metric|score|result|accuracy|rmse|mae|mse|loss|error|auc|auroc|"
    r"precision|recall|f1|map|latency|throughput|perplexity)\b",
    re.I,
)
_SEMANTIC_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?%?"
    r"(?![A-Za-z0-9_])"
)
_SEMANTIC_MEASUREMENT_RE = re.compile(
    r"\b(?:was|were|measured|observed|reported|achieved|reached|obtained|scored)\b|"
    r"[:=]|\bresult\b",
    re.I,
)
_SEMANTIC_TARGET_RE = re.compile(
    r"\b(?:target|goal|required|requirement|minimum|maximum|threshold|must)\b",
    re.I,
)
_VAGUE_EXACT = frozenset({
    "try a better loss", "use stronger augmentation", "tune the model further",
    "use a newer architecture", "improve the optimizer", "try more tuning",
})


_ResponseT = TypeVar("_ResponseT", bound=StrictSchema)


def _validators_in_turn(
    base: Callable[[Any], None] | None, repair: Callable[[Any], None],
) -> Callable[[Any], None]:
    """Return one validator that runs the response validator, then the repair check."""
    def validate(parsed: Any) -> None:
        if base is not None:
            base(parsed)
        repair(parsed)
    return validate


def _fair_initial_proposal_limit(
    proposals_by_role: Sequence[
        tuple[ResearchRole, Sequence[ResearchProposal]]
    ],
    proposal_count: int | None,
) -> tuple[list[ResearchProposal], list[ResearchProposal]]:
    """Bound a generation without letting an early role monopolize it.

    Investigation roles are deliberately ordered for evidence flow, but that
    order is not a scientific priority ranking.  Take one proposal from every
    role before taking a second from any role.  Excess ideas remain explicit
    negative ledger entries rather than disappearing silently.
    """
    if proposal_count is None:
        return (
            [
                proposal
                for _role, proposals in proposals_by_role
                for proposal in proposals
            ],
            [],
        )
    positions = [0] * len(proposals_by_role)
    selected: list[ResearchProposal] = []
    while len(selected) < proposal_count:
        progressed = False
        for index, (_role, proposals) in enumerate(proposals_by_role):
            if positions[index] >= len(proposals):
                continue
            selected.append(proposals[positions[index]])
            positions[index] += 1
            progressed = True
            if len(selected) == proposal_count:
                break
        if not progressed:
            break
    overflow = [
        _reject_proposal(
            proposal,
            "configured generation proposal limit reached after fair "
            f"role round-robin ({role.value})",
        )
        for index, (role, proposals) in enumerate(proposals_by_role)
        for proposal in proposals[positions[index]:]
    ]
    return selected, overflow


def exploration_slot_bounds(
    proposal_count: int, floor_fraction: float, cap_fraction: float,
) -> tuple[int, int]:
    """Return the (reserved, maximum) exploratory slots of a bounded wave.

    A positive floor reserves at least one slot once the wave has two, so a
    small wave cannot round exploration away; the cap is never below the floor.
    """
    if proposal_count <= 0:
        return 0, 0
    floor = 0
    if floor_fraction > 0 and proposal_count >= 2:
        floor = max(1, math.ceil(Fraction(str(floor_fraction)) * proposal_count))
    cap = max(floor, math.floor(Fraction(str(cap_fraction)) * proposal_count))
    return min(floor, proposal_count), min(cap, proposal_count)


def _diverse_initial_proposal_limit(
    proposals: Sequence[ResearchProposal], proposal_count: int,
    *, exploration_floor: int = 0, exploration_cap: int | None = None,
    reserved_first: frozenset[str] = frozenset(),
) -> tuple[list[ResearchProposal], list[ResearchProposal]]:
    """Use scarce critique slots across kinds of experiment, retaining fair ties.

    Input has already passed deterministic validation/deduplication and is in
    fair role-round-robin order. Keep its first candidate, then prefer a
    candidate of a kind no selected candidate has: the pair of what it changes
    and how that change varies, as the proposal declares them for the coverage
    table. Where no remaining candidate brings a new kind, prefer one
    introducing an unrepresented top-level surface. Each is a binary
    preference, not a reward for claiming many tags. Ties keep the original
    order. Declarations guide breadth only: they grant no source authority,
    scientific acceptance, compilation permission, or runtime budget.

    The kind comes first because surfaces can say nothing. A trainer that
    binds a recipe's own parameters to several surfaces makes every recipe
    with such a parameter declare all of them, whatever it changes. The
    surfaces of a wave are then identical, and without the kind the slots
    would go to the first roles in the order: three experiments on one
    choice admitted, the only one on another cut. A candidate that declares
    no kind, or half of one, is placed by its surfaces, as before.

    Both preferences work inside the exploration reserve and cap described
    below and never past them. Between the two bounds they serve
    failure-driven and exploratory candidates alike: an exploratory candidate
    of a new kind is taken before a failure-driven one whose kind is already
    admitted, up to the cap.

    Experiments that no observed failure asks for come last in role order and
    would otherwise be the first cut. ``exploration_floor`` reserves that many
    slots for them when such candidates exist. ``exploration_cap`` bounds how
    many may displace a failure-driven candidate: once it is reached, further
    exploratory candidates wait until no failure-driven candidate remains, and
    then take whatever slots are still empty. The cap therefore never leaves a
    slot unused and never applies when the wave is not oversubscribed. With a
    floor and a cap of zero, exploratory candidates enter only the slots that
    failure-driven candidates leave empty. Neither bound changes what the
    independent critic must still decide.

    ``reserved_first`` names the proposals of the role whose only job is
    exploration. The reserved slots go to them before any other exploratory
    candidate. On a baseline with no observed failure every role declares an
    exploratory intent, and the reserve would otherwise be spent on the first
    roles in the order, cutting exactly the probes it exists for.
    """
    remaining = list(proposals)
    if len(remaining) <= proposal_count:
        return remaining, []
    selected: list[ResearchProposal] = []
    covered: set[str] = set()
    covered_kinds: set[tuple[str, str]] = set()

    def surfaces(proposal: ResearchProposal) -> set[str]:
        return {surface.split('/', 1)[0] for surface in proposal.changed_surfaces}

    def kind(proposal: ResearchProposal) -> tuple[str, str] | None:
        if proposal.changed_choice is None or proposal.variation_scope is None:
            return None
        return proposal.changed_choice.value, proposal.variation_scope.value

    def new_kind(proposal: ResearchProposal) -> bool:
        declared = kind(proposal)
        return declared is not None and declared not in covered_kinds

    def exploratory(proposal: ResearchProposal) -> bool:
        return effective_research_intent(proposal.research_intent).is_exploratory

    def admit(index: int) -> None:
        candidate = remaining.pop(index)
        selected.append(candidate)
        covered.update(surfaces(candidate))
        declared = kind(candidate)
        if declared is not None:
            covered_kinds.add(declared)

    admitted = 0
    explorers = [item for item in remaining if exploratory(item)]
    explorers.sort(key=lambda item: item.proposal_id not in reserved_first)
    for candidate in explorers[:max(0, exploration_floor)]:
        if len(selected) >= proposal_count:
            break
        admit(remaining.index(candidate))
        admitted += 1
    while remaining and len(selected) < proposal_count:
        eligible = [
            position for position, item in enumerate(remaining)
            if exploration_cap is None or not exploratory(item) or admitted < exploration_cap
        ]
        if not eligible:
            # Only exploratory candidates remain and the cap is reached: the
            # cap protects failure-driven candidates, not empty slots.
            eligible = list(range(len(remaining)))
        index = eligible[0]
        if selected:
            index = next(
                (position for position in eligible if new_kind(remaining[position])),
                next((position for position in eligible
                      if surfaces(remaining[position]) - covered), eligible[0]),
            )
        admitted += exploratory(remaining[index])
        admit(index)
    return selected, list(remaining)


def _qualify_cross_invocation_proposal_ids(occurrences, prior_proposals):
    """Disambiguate local labels without blessing repeated scientific content.

    A label repeated inside one response remains invalid, as does reuse of a
    persisted proposal ID. Only independently audited response scopes receive
    aliases; raw responses, evidence citations, and recipe parents stay intact.
    """
    prior_ids = {item.proposal_id for item in prior_proposals}
    owners = {}
    local_counts = {}
    for proposal, _role, request_id, _index, _category in occurrences:
        owners.setdefault(proposal.proposal_id, set()).add(request_id)
        key = (request_id, proposal.proposal_id)
        local_counts[key] = local_counts.get(key, 0) + 1
    reserved = prior_ids | set(owners)
    resolved = []
    for proposal, role, request_id, index, category in occurrences:
        if (proposal.proposal_id not in prior_ids
                and len(owners[proposal.proposal_id]) > 1
                and local_counts[(request_id, proposal.proposal_id)] == 1):
            for ordinal in range(len(reserved) + 1):
                identifier = "proposal-" + canonical_hash({
                    "original_record_hash": canonical_hash(proposal.to_dict()),
                    "role": role.value, "generation_category": category,
                    "proposal_index": index, "collision_ordinal": ordinal,
                })[:32]
                if identifier not in reserved:
                    break
            else:  # pragma: no cover - more identifiers than occupied slots
                raise ResearchError("unable to allocate a cross-invocation proposal identity")
            reserved.add(identifier)
            proposal = replace(proposal, proposal_id=identifier, content_hash="")
        resolved.append((proposal, role, request_id, index, category))
    return resolved


def _reconcile_generation_proposal_ids(
    *, accepted, rejected, candidates, overflow, occurrences, prior_proposals,
    original_occurrences=(),
) -> tuple[tuple[ResearchProposal, ...], tuple[ProposalLedgerOrigin, ...]]:
    """Preserve every collision outcome without changing any live research call.

    Same-response ambiguities and prior-ID reuse still receive exact negative
    outcomes. Cross-invocation aliases retain their pre-critique raw origins.
    Exact repeated outcomes may share one row but retain every audited slot.
    Scientific fields never change.
    """
    prior_ids = {item.proposal_id for item in prior_proposals}
    raw_ids = [item[0].proposal_id for item in occurrences]
    originals = {(item[2], item[3]): item[0] for item in original_occurrences}
    renamed = any(originals.get((item[2], item[3]), item[0]).proposal_id != item[0].proposal_id
                  for item in occurrences)
    if len(raw_ids) == len(set(raw_ids)) and not prior_ids.intersection(raw_ids) and not renamed:
        return (*rejected, *overflow), ()
    raw_by_object = {id(item[0]): item for item in occurrences}
    if len(raw_by_object) != len(occurrences):
        raise ResearchError("proposal occurrence identity was reused across audited response slots")
    selected_objects = {id(item) for item in candidates}
    screened = {
        (item.proposal_id, item.content_hash): item
        for item in (*accepted, *rejected)
    }
    selected_counts: dict[str, int] = {}
    for item in candidates:
        selected_counts[item.proposal_id] = selected_counts.get(item.proposal_id, 0) + 1
    overflow_by_content = {
        (item.proposal_id, item.content_hash): item for item in overflow
    }
    occupied = {*prior_ids, *(item.proposal_id for item in accepted)}
    reserved_ids = occupied | set(raw_ids)
    ledger_rejected = []
    origins_by_object = {}
    outcome_ids = {}
    ordered = [raw_by_object[id(item)] for item in candidates]
    ordered.extend(item for item in occurrences if id(item[0]) not in selected_objects)
    for raw, role, request_id, proposal_index, category in ordered:
        key = (raw.proposal_id, raw.content_hash)
        if id(raw) in selected_objects:
            outcome = screened.get(key)
            if outcome is None:
                if selected_counts[raw.proposal_id] < 2:
                    raise ResearchError("a noncolliding selected proposal lost its screening outcome")
                outcome = _reject_proposal(raw, f"proposal_id {raw.proposal_id} appeared multiple times in one response wave")
        else:
            # Preserve each role's own overflow reason even when identical
            # bodies arrived in several different investigator responses.
            if key not in overflow_by_content:
                raise ResearchError("an unselected proposal lost its overflow outcome")
            outcome = _reject_proposal(raw, "configured generation proposal limit reached after fair "
                                       f"role round-robin ({role.value})")
        outcome_hash = canonical_hash(outcome.to_dict())
        ledger_id = outcome_ids.get(outcome_hash)
        if ledger_id is None:
            ledger_id = outcome.proposal_id
            if outcome.status == ProposalStatus.REJECTED:
                if ledger_id in occupied:
                    for ordinal in range(len(reserved_ids) + 1):
                        ledger_id = "rejected-" + canonical_hash({
                            "original_outcome_hash": outcome_hash, "collision_ordinal": ordinal,
                        })[:32]
                        if ledger_id not in reserved_ids:
                            break
                    else:  # pragma: no cover - more candidates than reserved IDs
                        raise ResearchError("unable to allocate a distinct rejected proposal identity")
                    outcome = replace(outcome, proposal_id=ledger_id, content_hash="")
                occupied.add(ledger_id)
                reserved_ids.add(ledger_id)
                ledger_rejected.append(outcome)
            outcome_ids[outcome_hash] = ledger_id
        original = originals.get((request_id, proposal_index), raw)
        origins_by_object[id(raw)] = ProposalLedgerOrigin(
            ledger_proposal_id=ledger_id, original_proposal_id=original.proposal_id,
            original_content_hash=original.content_hash, original_record_hash=canonical_hash(original.to_dict()),
            role=role, request_id=request_id, proposal_index=proposal_index,
            generation_category=category,
        )
    return tuple(ledger_rejected), tuple(origins_by_object[id(item[0])] for item in occurrences)


class ResearchEngine:
    """Run typed research calls and enforce deterministic scientific policy."""

    # 49: declared research intent, typed predictions, the expectation ledger,
    # the exploratory investigator and the follow-up allocation.
    # 50: ledger judged against measured baseline noise; leads that expire after
    # one generation; the released four-category shares; exploration method in
    # the high-novelty allocation; grounding criterion described to the critic.
    # 51: leads decided by replication under the baseline repeats' seeds and
    # against the incumbent; a refused patch keeps its response as a fallback.
    # 52: the base digest of a source change is explained to the roles, and a
    # missing one on an extension consumer is a correctable defect.
    # 53: a refinement is shown the text and digest of each file its parent
    # changed, after those changes, so it can change that file further.
    # 54: that text is bounded and never silently left out; a parameter that
    # an inherited change without a digest would consume is a correctable defect.
    # 55: every proposal declares which settled choice it changes and how the
    # change applies; the exploring roles are shown the campaign's coverage.
    # 56: the first wave's exploration reserve goes to the exploratory
    # investigator's own proposals before other exploratory candidates.
    # 57: the surfaces a recipe parameter binds are stated to the roles, and a
    # proposal that omits one is a correctable defect; so is a refinement that
    # does not carry its parent recipe exactly.
    # 58: the analyst is told how the replication count and the temporary-loss
    # flag are decided.
    # 59: coverage counts a proposal by label and content; correction checks
    # run without source text and only where a parent view was shown.
    # 60: a proposal whose cited source records do not cover what it changes
    # is a correctable defect, by the rule the feasibility gate holds; a
    # recipe's first screening trial is its configuration as stated.
    # 61: that correction names only records the call's prompt carried and
    # only defects the role can correct; a stated first trial never fails a
    # screening, and a recipe stated at the measured baseline keeps a draw.
    # 62: the correction is raised only when the shown records can cover the
    # whole shortfall; a hand-over point the sampler cannot reproduce is
    # issued as stated.
    # 63: the roles are told that screening measures a recipe at its stated
    # values first, and to state values at which the change is in effect.
    # 64: an oversubscribed first wave spends its slots across declared kinds
    # of experiment before declared surfaces.
    # 65: the roles are told that the stated value of a parameter a recipe
    # adds is its declared default.
    # 66: the description of the kind declaration no longer says that nothing
    # reads it.
    DURABLE_RESEARCH_PROTOCOL_VERSION = 66
    MAX_VALIDATION_RETRIES = 2

    def __init__(
        self,
        provider: ResearchProvider,
        *,
        critic_provider: ResearchProvider | None = None,
        evidence_providers: Sequence[EvidenceProvider] = (),
        role_providers: Mapping[ResearchRole, ResearchProvider] | None = None,
        audit_sink: PromptAuditSink | None = None,
        call_cache: ResearchCallCache | None = None,
        evidence_query_cache: EvidenceQueryCache | None = None,
        leakage_policy: LeakagePolicy = LeakagePolicy.REJECT,
        evidence_allowlist_extensions: Mapping[ResearchRole, Sequence[str]] | None = None,
        evidence_query_max_records: int = 16,
        evidence_query_max_bytes: int = 262_144,
        static_evidence_projection: StaticEvidenceProjection | None = None,
        validation_retries: int = 0,
        replenishment_rounds: int = 0,
        evidence_followup_rounds: int = 0,
        hypotheses_per_role: int = 3,
        dynamic_evidence_kinds: Sequence[EvidenceKind] = (
            EvidenceKind.EXTERNAL_LITERATURE, EvidenceKind.INTERNAL_SEARCH,
        ),
        clock: Callable[[], dt.datetime] | None = None,
        exploration_floor_fraction: float = 0.25,
        exploration_cap_fraction: float = 0.5,
    ):
        self.provider = provider
        for name, value in (
            ("exploration_floor_fraction", exploration_floor_fraction),
            ("exploration_cap_fraction", exploration_cap_fraction),
        ):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(float(value)) or not 0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be a number between zero and one")
        if exploration_floor_fraction > exploration_cap_fraction:
            raise ValueError("exploration_floor_fraction must not exceed exploration_cap_fraction")
        # Share of a bounded first wave kept for experiments that no observed
        # failure asks for, and the most such experiments it may admit.
        self.exploration_floor_fraction = float(exploration_floor_fraction)
        self.exploration_cap_fraction = float(exploration_cap_fraction)
        if static_evidence_projection is not None:
            if type(static_evidence_projection) is not StaticEvidenceProjection:
                raise TypeError("static_evidence_projection must be a typed operator policy")
            unknown_roles = set(static_evidence_projection.role_surfaces) - {
                role.value for role in INVESTIGATION_ROLES
            }
            if unknown_roles:
                raise ValueError("static projection may configure only investigation roles")
        self.static_evidence_projection = static_evidence_projection
        permitted_dynamic_kinds = {
            EvidenceKind.EXTERNAL_LITERATURE, EvidenceKind.INTERNAL_SEARCH,
            EvidenceKind.METRIC_REPORT, EvidenceKind.FAILURE_SLICE_REPORT,
        }
        if (not isinstance(dynamic_evidence_kinds, (tuple, list))
                or any(type(kind) is not EvidenceKind or kind not in permitted_dynamic_kinds
                       for kind in dynamic_evidence_kinds)
                or len(set(dynamic_evidence_kinds)) != len(dynamic_evidence_kinds)):
            raise ValueError("dynamic_evidence_kinds requires distinct typed search or diagnostic kinds")
        self.dynamic_evidence_kinds = tuple(sorted(dynamic_evidence_kinds, key=lambda kind: kind.value))
        self._static_input_evidence_ids: dict[str, frozenset[str]] = {}
        self.evidence_providers = tuple(evidence_providers)
        provider_ids = [item.provider_id for item in self.evidence_providers]
        if len(provider_ids) != len(set(provider_ids)):
            raise ValueError("evidence provider IDs must be unique")
        provider_identities = []
        for item in self.evidence_providers:
            configuration_fingerprint = getattr(
                item, "configuration_fingerprint", None
            )
            cost_contract_fingerprint = getattr(
                item, "cost_contract_fingerprint", None
            )
            if re.fullmatch(r"[0-9a-f]{64}", str(configuration_fingerprint)) is None:
                raise ValueError(
                    f"dynamic evidence provider {item.provider_id!r} requires a "
                    "canonical configuration_fingerprint"
                )
            if re.fullmatch(r"[0-9a-f]{64}", str(cost_contract_fingerprint)) is None:
                raise ValueError(
                    f"dynamic evidence provider {item.provider_id!r} requires a "
                    "canonical cost_contract_fingerprint"
                )
            provider_identities.append({
                "provider_id": item.provider_id,
                "provider_type": (
                    f"{type(item).__module__}.{type(item).__qualname__}"
                ),
                "configuration_fingerprint": configuration_fingerprint,
                "cost_contract_fingerprint": cost_contract_fingerprint,
            })
        for name, value in (
            ("evidence_query_max_records", evidence_query_max_records),
            ("evidence_query_max_bytes", evidence_query_max_bytes),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(validation_retries, bool)
            or not isinstance(validation_retries, int)
            or not 0 <= validation_retries <= self.MAX_VALIDATION_RETRIES
        ):
            raise ValueError(
                "validation_retries must be an integer between zero and "
                f"{self.MAX_VALIDATION_RETRIES}"
            )
        self.evidence_query_max_records = evidence_query_max_records
        self.evidence_query_max_bytes = evidence_query_max_bytes
        self.validation_retries = validation_retries
        if (isinstance(evidence_followup_rounds, bool)
                or not isinstance(evidence_followup_rounds, int)
                or not 0 <= evidence_followup_rounds <= 2):
            raise ValueError("evidence_followup_rounds must be an integer from zero to two")
        self.evidence_followup_rounds = evidence_followup_rounds
        if type(hypotheses_per_role) is not int or not 1 <= hypotheses_per_role <= 8:
            raise ValueError("hypotheses_per_role must be an integer from one to eight")
        self.hypotheses_per_role = hypotheses_per_role
        self.replenishment_rounds = validate_replenishment_rounds(replenishment_rounds)
        self._evidence_sink: Callable[[EvidenceRecord], None] | None = None
        self._evidence_query_cache = evidence_query_cache
        self._evidence_budget_executor: EvidenceBudgetExecutor | None = None
        self._collected_evidence: dict[
            tuple[str, int, str], dict[str, EvidenceRecord]
        ] = {}
        self._persisted_reference_evidence: dict[
            str, dict[str, EvidenceRecord]
        ] = {}
        self._evidence_provider_fingerprint = canonical_hash(provider_identities)
        self.role_providers = MappingProxyType(dict(role_providers or {}))
        self.critic_provider = critic_provider or self.role_providers.get(
            ResearchRole.SCIENTIFIC_CRITIC, provider
        )
        self.audit_sink = audit_sink
        self.call_cache = call_cache
        self.leakage_policy = leakage_policy
        self.clock = clock or (lambda: dt.datetime.now(dt.timezone.utc))
        self.audit_records: list[PromptAuditRecord] = []
        self.leakage_events: list[str] = []
        self._request_sequence = 0
        self._token_budget_limit: int | None = None
        self._token_budget_consumed = 0
        self._token_budget_reservation_growth: Callable[[int], int] | None = None
        self._durable_research_scope: str | None = None
        self._durable_research_allocation_id: str | None = None
        self._optimization_policy: ResearchOptimizationPolicy | None = None
        self._pending_cache_records: dict[
            int,
            tuple[
                ResearchRequest,
                ResearchProviderResponse,
                PromptAuditRecord,
                StrictSchema,
            ],
        ] = {}
        self._replayed_audit_objects: set[int] = set()
        self._allowlists = dict(_ROLE_EVIDENCE_ALLOWLISTS)
        for role, values in (evidence_allowlist_extensions or {}).items():
            self._allowlists[role] = self._allowlists[role] | frozenset(str(value) for value in values)

    def configure_call_cache(self, cache: ResearchCallCache) -> None:
        """Attach one durable cache before generation calls begin.

        Controllers construct their SQLite store after the research provider,
        so cache installation cannot always happen in ``__init__``.  Replacing
        an already configured cache would create two authorities for the same
        provider response and is therefore rejected.
        """
        if self.call_cache is not None and self.call_cache is not cache:
            raise ResearchError("research call cache is already configured")
        self.call_cache = cache
        providers = (self.provider, self.critic_provider, *self.role_providers.values())
        if all(getattr(item, "interrupted_attempts_consume_nothing", False) for item in providers):
            try:
                cache.unaudited_attempts_are_consumed = False
            except AttributeError:
                pass

    @property
    def research_provider_fingerprint(self) -> str:
        """Bind a durable generation to every resolved provider identity."""
        role_identities = {
            role.value: (
                self.critic_provider.provider_id
                if role == ResearchRole.SCIENTIFIC_CRITIC
                else self.role_providers.get(role, self.provider).provider_id
            )
            for role in ResearchRole
            # A role added after a release is named only when it is routed to
            # its own provider, so a campaign started before the role existed
            # keeps the provider identity it was started with.
            if role not in _ROLES_ADDED_AFTER_PROTOCOL_48 or role in self.role_providers
        }
        return canonical_hash({
            "default_provider_id": self.provider.provider_id,
            "critic_provider_id": self.critic_provider.provider_id,
            "resolved_role_provider_ids": role_identities,
        })

    @property
    def research_protocol_fingerprint(self) -> str:
        """Identify prompt, typed-response, and local validation semantics.

        The explicit version covers caller-owned semantic checks that cannot be
        inferred from JSON Schema.  Prompt samples, schemas, and evidence
        allowlists and role projections make ordinary contract edits self-invalidating;
        semantic validation changes must bump
        ``DURABLE_RESEARCH_PROTOCOL_VERSION``.
        """
        response_types: Mapping[ResearchRole, type[StrictSchema]] = {
            ResearchRole.PROBLEM_COMPILER: ProblemCompilerOutput,
            ResearchRole.BASELINE_DIAGNOSTICIAN: InvestigationOutput,
            ResearchRole.DATA_AND_LABEL_DIAGNOSTICIAN: InvestigationOutput,
            ResearchRole.METRIC_AND_LOSS_DIAGNOSTICIAN: InvestigationOutput,
            ResearchRole.MODEL_AND_ARCHITECTURE_RESEARCHER: InvestigationOutput,
            ResearchRole.OPTIMIZATION_RESEARCHER: InvestigationOutput,
            ResearchRole.TASK_SPECIALIST_RESEARCHER: InvestigationOutput,
            ResearchRole.LITERATURE_AND_EVIDENCE_RESEARCHER: InvestigationOutput,
            ResearchRole.SYSTEMS_AND_DEPLOYMENT_RESEARCHER: InvestigationOutput,
            ResearchRole.EXPLORATORY_RESEARCHER: InvestigationOutput,
            ResearchRole.SCIENTIFIC_CRITIC: CriticOutput,
            ResearchRole.IMPLEMENTATION_PLANNER: PlannerOutput,
            ResearchRole.EXPERIMENT_RESULT_ANALYST: ResultAnalysisOutput,
            ResearchRole.NEXT_GENERATION_SYNTHESIZER: InvestigationOutput,
        }
        return canonical_hash({
            "version": self.DURABLE_RESEARCH_PROTOCOL_VERSION,
            "request_fingerprint_version": 1,
            "role_context_projections": {
                "version": 1,
                "problem_fields": {
                    role.value: list(names) for role, names in _PROBLEM_FIELDS.items()
                },
                "adapter_fields": {
                    role.value: list(names) for role, names in _ADAPTER_FIELDS.items()
                },
                "baseline_resource_scope_evidence": 1,
                "critic_combined_resource_requirements": 1,
            },
            "dynamic_evidence_kinds": self.dynamic_evidence_kinds,
            "evidence_followup": {
                "rounds": self.evidence_followup_rounds,
                "policy": "validated-finding-and-hypothesis-questions-remaining-role-capacity-v2",
            },
            "hypotheses_per_role": self.hypotheses_per_role,
            "research_intent": {
                "policy": "declared-intent-typed-prediction-and-expectation-ledger-v1",
                "exploration_floor_fraction": self.exploration_floor_fraction,
                "exploration_cap_fraction": self.exploration_cap_fraction,
            },
            "same_wave_idea_digest": {
                "version": 2, "maximum_records": len(INVESTIGATION_ROLES) * 8,
                "maximum_proposal_records": _JSON_ARRAY_MAX_ITEMS,
                "title_characters": 160, "mechanism_characters": 512,
                "policy": "unreviewed-hypotheses-and-proposals-diversity-context-not-evidence-v2",
            },
            "validation_repair": {
                "retries": self.validation_retries,
                "maximum_response_attempts": self.maximum_response_attempts,
                "request_policy": "exact-request-structural-planner-synthesis-and-critique-validation-v4",
            },
            "proposal_replenishment": {
                "rounds": self.replenishment_rounds,
                "policy": "same-generation-distinct-rejection-deficits-with-independent-screening-v1",
            },
            "caller_validation_protocol": (
                "role-generation-findings-proposals-critic-plans-parents-enums-v3"
            ),
            "response_schema_sha256": {
                role.value: canonical_hash(json_schema_for(response_type))
                for role, response_type in response_types.items()
            },
            "prompt_sha256": {
                role.value: [
                    canonical_hash(build_system_prompt(
                        role.value,
                        generation,
                        "<response-contract>",
                    ))
                    for generation in (0, 1)
                ]
                for role in ResearchRole
            },
            "user_prompt_sha256": canonical_hash(
                build_user_prompt('{"protocol_probe":true}')
            ),
            "evidence_allowlists": {
                role.value: sorted(values)
                for role, values in self._allowlists.items()
            },
            "static_evidence_projection": (
                self.static_evidence_projection.to_dict()
                if self.static_evidence_projection is not None else None
            ),
        })

    @property
    def maximum_response_attempts(self) -> int:
        """Return the physical-call bound for one logical research role."""
        return 1 + self.validation_retries

    def _accept_validated_response(self, output: StrictSchema) -> None:
        """Commit one live response after its complete role validation."""
        pending = self._pending_cache_records.pop(id(output), None)
        if pending is None:
            return
        request, response, audit, expected_output = pending
        if expected_output is not output:
            raise ResearchError("research response cache pending identity changed")
        assert self.call_cache is not None
        self.call_cache.record_validated(
            request,
            response,
            audit,
            output,
        )

    def physical_audit_records(
        self,
        records: Sequence[PromptAuditRecord],
    ) -> tuple[PromptAuditRecord, ...]:
        """Return only audits produced by transport in this process.

        Replayed records retain their original usage and provider call
        identity for scientific audit.  They must not be charged again to the
        resumed generation's call or token allocation.
        """
        return tuple(
            record for record in records
            if id(record) not in self._replayed_audit_objects
        )

    @contextlib.contextmanager
    def optimization_policy_scope(self, policy: ResearchOptimizationPolicy):
        """Carry trusted descriptive policy through every nested role, never provider input."""
        if not isinstance(policy, ResearchOptimizationPolicy):
            raise TypeError("optimization policy must be a typed controller projection")
        if self._optimization_policy is not None:
            raise ResearchError("nested optimization policy scopes are not supported")
        validated = ResearchOptimizationPolicy.from_dict(policy.to_dict())
        self._optimization_policy = validated
        try:
            yield
        finally:
            self._optimization_policy = None

    @contextlib.contextmanager
    def durable_research_scope(self, scope_fingerprint: str, *, allocation_id: str | None = None):
        """Bind every nested call to one immutable controller-stage input."""
        if (
            not isinstance(scope_fingerprint, str)
            or re.fullmatch(r"[0-9a-f]{64}", scope_fingerprint) is None
        ):
            raise ValueError("durable research scope must be a SHA-256 digest")
        if self._durable_research_scope is not None:
            raise ResearchError("nested durable research scopes are not supported")
        self._durable_research_scope = scope_fingerprint
        self._durable_research_allocation_id = allocation_id
        try:
            yield
        finally:
            self._durable_research_scope = None
            self._durable_research_allocation_id = None

    @contextlib.contextmanager
    def enforce_token_budget(
        self, maximum_tokens: int | None, *,
        reservation_growth: Callable[[int], int] | None = None,
    ):
        """Authorize a bounded sequence of physical research calls.

        A provider must expose a transport-level upper bound covering prompt
        content, provider framing, and completion.  This makes a too-small
        reservation fail before network I/O rather than merely discovering an
        overrun afterward. An optional controller callback may authorize a
        larger total reservation, but must persist that authority before it
        returns. The provider never receives this callback.
        """
        if reservation_growth is not None and not callable(reservation_growth):
            raise TypeError("reservation_growth must be callable")
        if maximum_tokens is None:
            if reservation_growth is not None:
                raise ValueError("reservation growth requires a bounded token scope")
            yield
            return
        if (
            isinstance(maximum_tokens, bool)
            or not isinstance(maximum_tokens, int)
            or maximum_tokens < 0
        ):
            raise ValueError("maximum_tokens must be a non-negative integer")
        if self._token_budget_limit is not None:
            raise ResearchTokenBudgetError("nested research token budgets are not supported")
        self._token_budget_limit = maximum_tokens
        self._token_budget_consumed = 0
        self._token_budget_reservation_growth = reservation_growth
        try:
            yield
        finally:
            self._token_budget_limit = None
            self._token_budget_consumed = 0
            self._token_budget_reservation_growth = None

    @staticmethod
    def audited_token_usage(
        records: Sequence[PromptAuditRecord],
    ) -> int | None:
        """Return exact aggregate tokens, or ``None`` for absent/untrusted usage."""
        total = 0
        for record in records:
            record_total = ResearchEngine._trusted_token_usage(record.usage)
            if record_total is None:
                return None
            total += record_total
        return total

    @staticmethod
    def _trusted_token_usage(usage: Mapping[str, Any] | None) -> int | None:
        if usage is None or not {"prompt_tokens", "completion_tokens"}.issubset(usage):
            return None
        values: list[int] = []
        for name in ("prompt_tokens", "completion_tokens"):
            value = usage[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                return None
            values.append(value)
        record_total = sum(values)
        supplied_total = usage.get("total_tokens")
        if supplied_total is not None and (
            isinstance(supplied_total, bool)
            or not isinstance(supplied_total, int)
            or supplied_total != record_total
        ):
            return None
        return record_total

    @staticmethod
    def bounded_audited_token_usage(records: Sequence[PromptAuditRecord]) -> int | None:
        """Charge exact usage plus bounds only for issued uncertain attempts.

        Bounds are controller-owned metadata written after provider metadata,
        then authenticated by the durable audit store. Legacy records without
        a bound remain unknown and require conservative whole-wave fallback.
        """
        total = 0
        for record in records:
            measured = ResearchEngine._trusted_token_usage(record.usage)
            if measured is not None:
                total += measured
                continue
            bound = record.provider_metadata.get("discovery_authorized_token_bound")
            if isinstance(bound, bool) or not isinstance(bound, int) or bound < 0:
                return None
            total += bound
        return total

    def collect_evidence(self, request: EvidenceQuery) -> tuple[EvidenceRecord, ...]:
        """Collect provider evidence without granting providers execution authority."""
        records = collect_provider_evidence(
            self.evidence_providers,
            request,
            leakage_policy=self.leakage_policy,
        )
        self._validate_dynamic_diagnostic_scope(records)
        return records

    @staticmethod
    def _validate_dynamic_diagnostic_scope(records: Sequence[EvidenceRecord]) -> None:
        """Dynamic measurements must explicitly belong to research-visible splits."""
        permitted = {SplitPurpose.TRAIN, SplitPurpose.EXPLORATION_VALIDATION}
        for record in records:
            if record.kind not in {EvidenceKind.METRIC_REPORT, EvidenceKind.FAILURE_SLICE_REPORT}:
                continue
            if not record.split_purposes or not set(record.split_purposes) <= permitted:
                raise TestLeakageError(
                    "dynamic diagnostics require explicit train/exploration-only split purposes; "
                    "confirmation, final and unspecified validation scopes are not research evidence"
                )

    @property
    def evidence_provider_fingerprint(self) -> str:
        """Return a stable identity for configured dynamic evidence connectors."""
        return self._evidence_provider_fingerprint

    def attach_evidence_sink(
        self, sink: Callable[[EvidenceRecord], None],
    ) -> None:
        """Attach the controller's durable, fail-closed evidence persistence sink."""
        if not callable(sink):
            raise TypeError("evidence sink must be callable")
        if self._evidence_sink is not None and self._evidence_sink != sink:
            raise ResearchError("a different dynamic-evidence sink is already attached")
        self._evidence_sink = sink

    def configure_evidence_query_cache(self, cache: EvidenceQueryCache) -> None:
        """Install the controller-owned persistent query cache exactly once."""
        if self._evidence_query_cache is not None and self._evidence_query_cache is not cache:
            raise ResearchError("a different dynamic-evidence query cache is already attached")
        self._evidence_query_cache = cache

    def attach_evidence_budget_executor(
        self, executor: EvidenceBudgetExecutor,
    ) -> None:
        """Attach the controller authority required for cache-miss retrieval."""
        if not callable(executor):
            raise TypeError("evidence budget executor must be callable")
        if (
            self._evidence_budget_executor is not None
            and self._evidence_budget_executor != executor
        ):
            raise ResearchError(
                "a different dynamic-evidence budget executor is already attached"
            )
        self._evidence_budget_executor = executor

    def register_persisted_evidence(
        self, problem_fingerprint: str, records: Sequence[EvidenceRecord],
    ) -> None:
        """Register durable records as reference-only prompt context on restart."""
        bucket = self._persisted_reference_evidence.setdefault(
            problem_fingerprint, {}
        )
        for record in records:
            previous = bucket.get(record.record_id)
            if previous is not None and previous.content_hash != record.content_hash:
                raise ResearchError(
                    f"persisted evidence {record.record_id!r} changed immutable content"
                )
            bucket[record.record_id] = record

    def collected_evidence(
        self, problem_fingerprint: str, generation_number: int | None = None,
    ) -> tuple[EvidenceRecord, ...]:
        """Return immutable provider evidence collected during this process."""
        records: dict[str, EvidenceRecord] = {}
        for query_key, values in self._collected_evidence.items():
            fingerprint, generation = query_key[:2]
            if fingerprint != problem_fingerprint:
                continue
            if generation_number is not None and generation != generation_number:
                continue
            for record_id, record in values.items():
                previous = records.setdefault(record_id, record)
                if previous.content_hash != record.content_hash:
                    raise ResearchError(
                        f"dynamic evidence {record_id!r} changed immutable content"
                    )
        return tuple(records[key] for key in sorted(records))

    def _collect_role_evidence(
        self,
        role: ResearchRole,
        generation_number: int,
        base_context: Mapping[str, Any],
        problem: ProblemSpec | None,
        adapter: TrainerAdapterSpec | None = None,
    ) -> tuple[EvidenceRecord, ...]:
        """Collect explicitly enabled, bounded evidence before a relevant role."""
        query = self._dynamic_evidence_query(
            role, generation_number, base_context, problem
        )
        if query is None:
            return ()
        self._guard_sensitive_mapping(
            query.to_dict(), f"{role.value} evidence query"
        )
        self._guard_semantic_test_measurements(
            query.to_dict(), f"{role.value} evidence query"
        )
        if self._evidence_query_cache is None:
            raise ResearchError(
                "dynamic evidence providers require a durable query cache"
            )
        records = self._evidence_query_cache.replay(
            query, provider_fingerprint=self.evidence_provider_fingerprint
        )
        replayed = records is not None
        if replayed:
            self._validate_dynamic_diagnostic_scope(records)
        if records is None:
            if self._evidence_budget_executor is None:
                raise ResearchError(
                    "dynamic evidence providers require a budget executor"
                )

            def collect_and_freeze(
                retrieval_allocation_id: str,
            ) -> tuple[EvidenceRecord, ...]:
                collected = self.collect_evidence(query)
                # Inspect raw records before any display projection. Hiding a
                # publication sentence must never hide this problem's final-only
                # names or artifact paths.
                for record in collected:
                    if self._test_evidence_reason(
                        record, holdout_tokens=(
                            _holdout_contract_tokens(problem, adapter) if problem is not None else ()
                        )
                    ):
                        raise TestLeakageError("dynamic evidence failed pre-projection holdout validation")
                collected = tuple(_project_publication_excerpt(record) for record in collected)
                # The exact query result is the first durable post-transport
                # boundary. If the controller dies after this commit, resume
                # replays it and never issues a second paid connector call.
                self._evidence_query_cache.record(
                    query,
                    collected,
                    provider_fingerprint=self.evidence_provider_fingerprint,
                    retrieval_allocation_id=retrieval_allocation_id,
                )
                return collected

            records = self._evidence_budget_executor(
                query,
                self.evidence_providers,
                self.evidence_provider_fingerprint,
                collect_and_freeze,
            )
            for record in records:
                if self._evidence_sink is None:
                    raise ResearchError(
                        "dynamic evidence providers require a durable evidence sink"
                    )
                self._evidence_sink(record)
        query_id = canonical_hash({
            "query": query,
            "provider_fingerprint": self.evidence_provider_fingerprint,
        })
        bucket = self._collected_evidence.setdefault(
            (query.problem_fingerprint, generation_number, query_id), {}
        )
        for record in records:
            previous = bucket.get(record.record_id)
            if previous is not None and previous.content_hash != record.content_hash:
                raise ResearchError(
                    f"dynamic evidence {record.record_id!r} changed immutable content"
                )
            if previous is None:
                if replayed:
                    if self._evidence_sink is None:
                        raise ResearchError(
                            "dynamic evidence providers require a durable evidence sink"
                        )
                    # Replay re-authenticates both the query artifact and its
                    # referenced EvidenceRecord before allowing a prompt.
                    self._evidence_sink(record)
                bucket[record.record_id] = record
        return records

    def _dynamic_evidence_query(
        self,
        role: ResearchRole,
        generation_number: int,
        base_context: Mapping[str, Any],
        problem: ProblemSpec | None,
    ) -> EvidenceQuery | None:
        """Compile the exact bounded query shared by execution and dry-run."""
        if not self.evidence_providers or problem is None:
            return None
        dynamic_kinds = tuple(
            kind for kind in self.dynamic_evidence_kinds
            if kind.value in self._allowlists[role]
        )
        if not dynamic_kinds:
            return None
        # Check the full statement before projecting retrieval-only topics so
        # truncation cannot hide prohibited evidence in an omitted suffix.
        # Proposers still receive the complete sanitized problem/constraints.
        self._validate_pre_final_problem(problem)
        source_topics = (
            problem.task_description,
            *(str(item) for item in problem.modalities),
            problem.primary_metric.name if problem.primary_metric else "",
            str(base_context.get("generation_category", "")),
        )
        projected_topics: list[str] = []
        truncated_topics: list[dict[str, Any]] = []
        for topic in source_topics:
            projected = topic[:512]
            # Distinct full topics may share a prefix. Deduplicate only after
            # projection, retaining the first contributor's provenance.
            if not projected or projected in projected_topics:
                continue
            if len(projected_topics) == 32:
                break
            if len(topic) > 512:
                truncated_topics.append({
                    "topic_index": len(projected_topics),
                    "original_canonical_sha256": canonical_hash(topic),
                    "original_characters": len(topic),
                })
            projected_topics.append(projected)
        topics = tuple(projected_topics)
        residual_context: dict[str, Any] = {
            "research_protocol_fingerprint": self.research_protocol_fingerprint,
        }
        if truncated_topics:
            residual_context["topic_projection"] = {
                "policy": "unicode-prefix-512-v1",
                "truncated_topics": truncated_topics,
            }
        category = base_context.get("generation_category")
        if category is not None:
            if category not in {item.value for item in GenerationCategory}:
                raise ResearchError("dynamic evidence category is invalid")
            residual_context["generation_category"] = category
        for marker, maximum in (("replenishment_round", self.replenishment_rounds),
                                ("evidence_followup_round", self.evidence_followup_rounds)):
            value = base_context.get(marker, 0)
            if type(value) is not int or not 0 <= value <= maximum:
                raise ResearchError("dynamic evidence round exceeds configured authority")
            if value:
                residual_context[marker] = value
        followup = base_context.get("evidence_followup_findings", ())
        if followup:
            if (not residual_context.get("evidence_followup_round")
                    or not isinstance(followup, (list, tuple)) or len(followup) > 3):
                raise ResearchError("dynamic evidence follow-up requires a bounded round")
            requested_findings = tuple(ResearchFinding.from_dict(item) for item in followup)
            if any(item.role != role or item.generation_number != generation_number
                   or not item.evidence_questions for item in requested_findings):
                raise ResearchError("dynamic evidence follow-up finding origin is invalid")
            visible = {canonical_hash(item) for item in base_context.get("research_findings", ())}
            if any(canonical_hash(item.to_dict()) not in visible for item in requested_findings):
                raise ResearchError("dynamic evidence follow-up is not visible research context")
            residual_context["evidence_followup_findings"] = [item.to_dict() for item in requested_findings]
        hypothesis_followup = base_context.get("evidence_followup_hypotheses", ())
        if hypothesis_followup:
            if (not residual_context.get("evidence_followup_round")
                    or not isinstance(hypothesis_followup, (list, tuple)) or len(hypothesis_followup) > 3):
                raise ResearchError("hypothesis evidence follow-up requires a bounded configured round")
            requested_hypotheses = tuple(ResearchHypothesis.from_dict(item) for item in hypothesis_followup)
            visible = {canonical_hash(item["hypothesis"]) for item in base_context.get("pending_hypotheses", ())}
            if any(not item.evidence_questions or canonical_hash(item.to_dict()) not in visible
                   for item in requested_hypotheses):
                raise ResearchError("hypothesis evidence follow-up is not authenticated visible research context")
            residual_context["evidence_followup_hypotheses"] = [item.to_dict() for item in requested_hypotheses]
        # Diagnostic findings already passed role, citation and leakage checks
        # before reaching another investigator. Preserve their observation /
        # inference distinction in retrieval, too: task keywords alone omit
        # the failure that should guide a generation-zero literature search.
        # Do not pass arbitrary context, source bodies, or candidate patches to
        # an external connector. The ordinary query firewall runs before cache
        # access, reservation, or collection.
        upstream = base_context.get("upstream_findings", ())
        if upstream:
            # Refills retain earlier validated findings, and each enabled
            # follow-up can contribute another invocation-sized collection.
            # Bound the configured call envelope, not just its first wave;
            # role/generation, query-byte and leakage limits still apply.
            if not isinstance(upstream, (tuple, list)) or len(upstream) > (
                len(INVESTIGATION_ROLES) * _DEFAULT_INVOCATION_COLLECTION_LIMIT
                * (1 + self.replenishment_rounds)
                * (1 + self.evidence_followup_rounds)
            ):
                raise ResearchError("evidence query has an invalid upstream finding envelope")
            findings = tuple(ResearchFinding.from_dict(item) for item in upstream)
            if (any(item.generation_number != generation_number for item in findings)
                    or self._upstream_findings(role, findings) != findings):
                raise ResearchError("evidence query findings do not belong to its role and generation")
            residual_context["upstream_findings"] = [item.to_dict() for item in findings]
        packet = base_context.get("research_evidence_packet")
        if isinstance(packet, Mapping):
            for name in (
                "remaining_failure_modes", "exact_failures", "overall_metrics",
                "slice_metrics", "pareto_frontier_recipe_ids",
            ):
                if name in packet:
                    residual_context[name] = packet[name]
        analysis = base_context.get("result_analysis")
        if isinstance(analysis, Mapping):
            for name in ("remaining_failure_modes", "compatibility_findings"):
                if name in analysis:
                    residual_context[f"analysis_{name}"] = analysis[name]
        # A replenished wave can legitimately accumulate more than the query's
        # 32-KiB transport envelope. Check EVERYTHING before projecting so an
        # omitted item cannot hide final-data contamination. Full findings stay
        # in the investigator context and ledger, not only this retrieval view.
        unprojected = {"residual_context": residual_context}
        self._guard_sensitive_mapping(unprojected, f"{role.value} unprojected evidence query")
        self._guard_semantic_test_measurements(unprojected, f"{role.value} unprojected evidence query")
        residual_context = bounded_retrieval_context(residual_context)
        query = EvidenceQuery(
            problem_fingerprint=problem.canonical_fingerprint,
            view=(
                EvidenceView.CRITIQUE
                if role == ResearchRole.SCIENTIFIC_CRITIC
                else EvidenceView.PROPOSAL
            ),
            allowed_kinds=dynamic_kinds,
            consumer_role=role.value,
            generation_number=generation_number,
            topics=topics,
            residual_context=residual_context,
            max_records=self.evidence_query_max_records,
            max_total_bytes=self.evidence_query_max_bytes,
        )
        return query

    def planned_evidence_queries(
        self,
        problem: ProblemSpec,
        *,
        max_generations: int,
        proposals_per_generation: int,
        allocation: GenerationAllocation = DEFAULT_GENERATION_ALLOCATION,
    ) -> tuple[EvidenceQuery, ...]:
        """Return worst-case eligible query slots without invoking a provider."""
        if max_generations <= 0 or proposals_per_generation <= 0:
            raise ValueError("planned evidence query counts must be positive")
        planned: list[EvidenceQuery] = []
        for role in INVESTIGATION_ROLES:
            query = self._dynamic_evidence_query(role, 0, {}, problem)
            if query is not None:
                planned.append(query)
        for role in (
            ResearchRole.SCIENTIFIC_CRITIC,
            ResearchRole.IMPLEMENTATION_PLANNER,
        ):
            query = self._dynamic_evidence_query(role, 0, {}, problem)
            if query is not None:
                planned.append(query)
        residual = {
            "research_evidence_packet": {
                "remaining_failure_modes": ["<dry-run unknown residual>"],
                "exact_failures": {"<dry-run>": "<unknown>"},
                "overall_metrics": {},
                "slice_metrics": {},
                "pareto_frontier_recipe_ids": [],
            },
            "result_analysis": {
                "remaining_failure_modes": ["<dry-run unknown residual>"],
                "compatibility_findings": ["<dry-run unknown compatibility>"],
            },
        }
        for generation_number in range(1, max_generations):
            analyst_query = self._dynamic_evidence_query(
                ResearchRole.EXPERIMENT_RESULT_ANALYST,
                generation_number, residual, problem,
            )
            if analyst_query is not None:
                planned.append(analyst_query)
            scenarios = allocation.lineage_count_scenarios(
                proposals_per_generation, generation_number=generation_number,
            )
            categories = tuple(category for category in GenerationCategory
                               if any(counts[category] > 0 for counts in scenarios))
            for category in categories:
                query = self._dynamic_evidence_query(
                    ResearchRole.NEXT_GENERATION_SYNTHESIZER,
                    generation_number,
                    {**residual, "generation_category": category.value},
                    problem,
                )
                if query is not None:
                    planned.append(query)
            for role in (
                ResearchRole.SCIENTIFIC_CRITIC,
                ResearchRole.IMPLEMENTATION_PLANNER,
            ):
                query = self._dynamic_evidence_query(
                    role, generation_number, residual, problem
                )
                if query is not None:
                    planned.append(query)
        expanded = []
        for query in planned:
            role = ResearchRole(query.consumer_role)
            followups = (self.evidence_followup_rounds if role in {
                *INVESTIGATION_ROLES, ResearchRole.NEXT_GENERATION_SYNTHESIZER,
            } else 0)
            # Refill role choice depends on unknown acceptance/remaining
            # capacity. Advertise every reachable role/category for each
            # finite round, never guess the eventual negatives or questions.
            refill_rounds = (0 if role == ResearchRole.EXPERIMENT_RESULT_ANALYST
                             else self.replenishment_rounds)
            for refill_round in range(refill_rounds + 1):
                for followup_round in range(followups + 1):
                    residual_context = dict(query.residual_context)
                    if refill_round:
                        residual_context["replenishment_round"] = refill_round
                    if followup_round:
                        residual_context["evidence_followup_round"] = followup_round
                    expanded.append(replace(query, residual_context=residual_context))
        return tuple(expanded)

    def _generation_evidence(
        self,
        problem: ProblemSpec | None,
        generation_number: int,
        evidence: Sequence[EvidenceRecord],
    ) -> tuple[EvidenceRecord, ...]:
        """Merge caller and dynamically retrieved records by immutable identity."""
        records: dict[str, EvidenceRecord] = {}
        ordered: list[EvidenceRecord] = []
        values = tuple(evidence)
        if problem is not None:
            persisted = self._persisted_reference_evidence.get(
                problem.canonical_fingerprint, {}
            )
            values = (
                *values,
                *(persisted[key] for key in sorted(persisted)),
                *self.collected_evidence(
                    problem.canonical_fingerprint, generation_number
                ),
            )
        for record in values:
            previous = records.get(record.record_id)
            if previous is not None and previous.content_hash != record.content_hash:
                raise ResearchError(
                    f"evidence {record.record_id!r} changed immutable content"
                )
            if previous is None:
                records[record.record_id] = record
                ordered.append(record)
        merged = tuple(ordered)
        validate_evidence_provenance(merged)
        return merged

    @staticmethod
    def _context_evidence_references(value: Any) -> frozenset[str]:
        """Extract only explicit evidence-reference fields from typed context."""
        references: set[str] = set()

        def visit(item: Any) -> None:
            if isinstance(item, Mapping):
                for key, child in item.items():
                    if key == "evidence_references" and isinstance(
                        child, Sequence
                    ) and not isinstance(child, (str, bytes)):
                        references.update(
                            ref for ref in child if isinstance(ref, str)
                        )
                    else:
                        visit(child)
            elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                for child in item:
                    visit(child)

        visit(value)
        return frozenset(references)

    def _role_prompt_evidence(
        self,
        problem: ProblemSpec | None,
        generation_number: int,
        base_context: Mapping[str, Any],
        evidence: Sequence[EvidenceRecord],
        directly_retrieved: Sequence[EvidenceRecord],
    ) -> tuple[EvidenceRecord, ...]:
        """Route records only to their query or an explicit downstream citation."""
        values: list[EvidenceRecord] = list(evidence)
        references = self._context_evidence_references(base_context)
        if problem is not None and references:
            available = {
                record.record_id: record
                for record in self.collected_evidence(
                    problem.canonical_fingerprint
                )
            }
            available.update(self._persisted_reference_evidence.get(
                problem.canonical_fingerprint, {}
            ))
            values.extend(
                available[record_id]
                for record_id in sorted(references)
                if record_id in available
            )
        values.extend(directly_retrieved)
        merged: list[EvidenceRecord] = []
        identities: dict[str, str] = {}
        for record in values:
            previous = identities.get(record.record_id)
            if previous is not None and previous != record.content_hash:
                raise ResearchError(
                    f"evidence {record.record_id!r} changed immutable content"
                )
            if previous is None:
                identities[record.record_id] = record.content_hash
                merged.append(record)
        return tuple(merged)

    def compile_problem(
        self,
        problem_statement: str,
        explicit_configuration: Mapping[str, Any],
        *,
        evidence: Sequence[EvidenceRecord] = (),
    ) -> ProblemSpec:
        """Compile natural language and explicit facts without guessing blockers."""
        if not problem_statement.strip():
            raise ValueError("problem_statement must not be empty")
        self._validate_compiler_statement(problem_statement)
        self._guard_semantic_test_measurements(
            problem_statement, "problem_statement"
        )
        explicit_configuration = validate_explicit_problem_configuration(
            explicit_configuration
        )
        operator_configuration = explicit_configuration
        origin_context = ProblemSpec.from_dict({
            **dict(_EXPLICIT_PROBLEM_VALIDATION_STUB),
            **{key: value for key, value in explicit_configuration.items()
               if key in {item.name for item in fields(ProblemSpec)}},
        })
        if origin_text_is_ambiguous(problem_statement, final_origin_identifiers(origin_context), statement=True):
            raise TestLeakageError("input provenance: problem statement requests held-out-derived construction")
        explicit_configuration = project_input_origins(explicit_configuration)
        # Validate the typed partial ProblemSpec before granting its final-split
        # identity fields the narrow contract-metadata exception below.
        self._guard_sensitive_mapping(explicit_configuration, "explicit_configuration")
        self._guard_semantic_test_measurements(
            explicit_configuration, "explicit_configuration"
        )
        context = {
            "problem_statement": problem_statement,
            "explicit_configuration": explicit_configuration,
        }
        output = self._invoke(
            ResearchRole.PROBLEM_COMPILER,
            0,
            ProblemCompilerOutput,
            context,
            evidence,
        )
        self._validate_role_output(output, ResearchRole.PROBLEM_COMPILER, 0)
        if (output.problem_spec.engineering_reuse_approval is not None
                or output.problem_spec.input_provenance or (
                output.problem_spec.known_baseline
                and output.problem_spec.known_baseline.initializer_artifact_id is not None)):
            raise ResearchResponseError("input provenance requires operator authority, not a compiler response")
        try:
            self._validate_pre_final_problem(output.problem_spec)
        except TestLeakageError as exc:
            raise TestLeakageError(f"compiled ProblemSpec: {exc}") from exc
        selected_evidence, _ = self._select_evidence(
            ResearchRole.PROBLEM_COMPILER, evidence
        )
        evidence_sources = {
            self._evidence_id(record): canonical_json(
                self._evidence_prompt_view(record)
            )
            for record in selected_evidence
        }
        _validate_problem_field_resolutions(
            output,
            problem_statement,
            explicit_configuration,
            evidence_sources,
        )
        problem = reconcile_explicit_problem_configuration(
            output.problem_spec, explicit_configuration
        )
        if "input_provenance" in operator_configuration:
            payload = problem.to_dict()
            payload["input_provenance"] = operator_configuration["input_provenance"]
            if "engineering_reuse_approval" in operator_configuration:
                payload["engineering_reuse_approval"] = operator_configuration["engineering_reuse_approval"]
            baseline = operator_configuration.get("known_baseline")
            if isinstance(baseline, Mapping) and "initializer_artifact_id" in baseline:
                payload["known_baseline"]["initializer_artifact_id"] = baseline["initializer_artifact_id"]
            problem = ProblemSpec.from_dict(payload)
        try:
            self._validate_pre_final_problem(problem)
        except TestLeakageError as exc:
            raise TestLeakageError(f"compiled ProblemSpec: {exc}") from exc
        self._accept_validated_response(output)
        return problem

    def _replenishment_context(
        self, round_number: int, previous: ResearchGeneration | None,
        *, generation_number: int, requested: int | None,
    ) -> Mapping[str, Any]:
        """Bind a finite new-wave identity and its retained negatives to every role call."""
        if type(round_number) is not int or not 0 <= round_number <= self.replenishment_rounds:
            raise ValueError("replenishment round exceeds the configured bound")
        if round_number == 0:
            if previous is not None:
                raise ValueError("initial research wave cannot supply refill history")
            return {"replenishment_round": 0}
        if (not isinstance(previous, ResearchGeneration)
                or previous.generation_number != generation_number
                or not previous.rejected_proposals
                or type(requested) is not int or requested <= 0):
            raise ValueError("refill requires same-generation negative evidence and remaining capacity")
        return {
            "replenishment_round": round_number,
            "replenishment": {
                "remaining_proposal_capacity": requested,
                "prior_outcomes": [self._proposal_summary(item) for item in (
                    *previous.proposals, *previous.rejected_proposals,
                )],
                "policy": (
                    "Propose distinct alternatives only for the remaining capacity. "
                    "Earlier accepted and rejected hypotheses are immutable history, not new "
                    "measurements. Do not relabel or resubmit them, invent evidence or parents, "
                    "or weaken the original constraints. An empty response is permitted when "
                    "no distinct supported proposal remains; no further round is earned by emptiness."
                ),
            },
        }

    def _prior_replenishment_proposers(
        self, previous: ResearchGeneration | None,
    ) -> tuple[set[str], set[str]]:
        """Keep critic independence across every earlier proposing call in this generation."""
        ids = set(previous.audit_request_ids) if previous is not None else set()
        audits = tuple(item for item in self.audit_records if item.request_id in ids
                       and item.role in (*INVESTIGATION_ROLES, ResearchRole.NEXT_GENERATION_SYNTHESIZER))
        return ({item.request_id for item in audits}, {item.provider_call_id for item in audits})

    def _replenish_generation(
        self, result: ResearchGeneration, proposal_count: int | None,
        invoke_round: Callable[[int, int, ResearchGeneration, Mapping[str, int] | None], ResearchGeneration],
        *, preserve_categories: bool = False,
    ) -> ResearchGeneration:
        """Fill only rejected capacity under the existing call budget; fatal failures propagate."""
        if proposal_count is None:
            return result
        cumulative = latest = result
        for round_number in range(1, self.replenishment_rounds + 1):
            remaining = proposal_count - len(cumulative.proposals)
            if remaining <= 0 or not latest.rejected_proposals:
                break
            counts = category_refill_counts(cumulative, latest) if preserve_categories else None
            if counts is not None:
                remaining = sum(counts.values())
                if remaining <= 0:
                    break
            # No exception is converted into a request for another wave. Only
            # the returned, already screened typed negatives can trigger it.
            latest = invoke_round(round_number, remaining, cumulative, counts)
            cumulative = merge_refill(cumulative, latest, proposal_count)
        return cumulative

    def _validate_hypothesis_history(
        self, records: Sequence[HypothesisRecord], generation_number: int,
    ) -> None:
        """Historical research is caller-supplied state, not measured experiment data."""
        if any(not isinstance(item, HypothesisRecord) for item in records):
            raise ResearchError("prior_hypotheses requires typed audited records")
        ids = [item.hypothesis.hypothesis_id for item in records]
        if len(ids) != len(set(ids)) or any(
            item.hypothesis.generation_number > generation_number
            or (item.decision is None and item.deterministic_rejection is None)
            for item in records
        ):
            raise ResearchError("hypothesis history requires unique independently disposed earlier records")
        payload = [item.to_dict() for item in records]
        self._guard_sensitive_mapping(payload, "hypothesis history")
        self._guard_semantic_test_measurements(payload, "hypothesis history")

    def _capture_hypothesis_output(
        self, output: InvestigationOutput, previous: Sequence[HypothesisRecord],
    ) -> tuple[tuple[HypothesisRecord, ...], tuple[HypothesisResolutionRecord, ...]]:
        """Qualify role-local identities while preserving each exact scientific response."""
        audit = self.audit_records[-1]
        context = json.loads(audit.exact_context_json)
        maximum = context.get("requested_proposal_count", _DEFAULT_INVOCATION_COLLECTION_LIMIT)
        hypothesis_maximum = context.get("requested_hypothesis_count", self.hypotheses_per_role)
        if len(output.proposals) > maximum or len(output.hypotheses) > hypothesis_maximum:
            raise ResearchResponseError("research exceeded separate executable or scientific hypothesis capacity")
        visible_history = {item["hypothesis"]["hypothesis_id"]
                           for name in ("prior_hypotheses", "pending_hypotheses")
                           for item in context.get(name, ())}
        previous_ids = {item.hypothesis.hypothesis_id for item in previous}
        if visible_history - previous_ids:
            raise ResearchResponseError("hypothesis prompt history is not in the trusted current ledger")
        seen = set()
        records = []
        for index, hypothesis in enumerate(output.hypotheses):
            if (hypothesis.generation_number != output.generation_number
                    or hypothesis.hypothesis_id in seen
                    or set(hypothesis.previous_hypothesis_ids) - visible_history):
                raise ResearchResponseError("hypothesis has invalid generation, duplicate identity, or invented history")
            seen.add(hypothesis.hypothesis_id)
            qualified = replace(hypothesis, hypothesis_id="hypothesis-" + canonical_hash({
                "request_id": audit.request_id, "index": index,
                "content_hash": hypothesis.canonical_fingerprint,
            })[:32])
            reason = None
            for earlier in (*previous, *records):
                if earlier.hypothesis.mechanism_fingerprint != hypothesis.mechanism_fingerprint:
                    continue
                if (earlier.hypothesis.hypothesis_id not in hypothesis.previous_hypothesis_ids
                        or not hypothesis.evidence_driven_difference
                        or not set(hypothesis.evidence_references) - set(earlier.hypothesis.evidence_references)):
                    reason = "repeated scientific hypothesis without an explicit new evidence-driven difference: " + earlier.hypothesis.hypothesis_id
                    break
            records.append(HypothesisRecord(
                hypothesis=qualified, original_hypothesis_id=hypothesis.hypothesis_id,
                original_content_hash=hypothesis.canonical_fingerprint,
                proposer_role=output.role.value, proposer_request_id=audit.request_id,
                proposer_call_id=audit.provider_call_id, response_index=index,
                deterministic_rejection=reason,
            ))
        resolutions = []
        linked = set()
        proposals = {item.proposal_id for item in output.proposals}
        prior_by_id = {item.hypothesis.hypothesis_id: item for item in previous}
        for resolution in output.hypothesis_resolutions:
            if (resolution.hypothesis_id not in visible_history
                    or resolution.proposal_id not in proposals
                    or resolution.hypothesis_id in linked):
                raise ResearchResponseError("hypothesis resolution must link visible history to one emitted proposal")
            target = prior_by_id[resolution.hypothesis_id]
            if target.deterministic_rejection or (target.decision is not None and not target.decision.supported):
                raise ResearchResponseError("a rejected scientific hypothesis cannot be silently marked resolved")
            linked.add(resolution.hypothesis_id)
            resolutions.append(HypothesisResolutionRecord(
                resolution=resolution, request_id=audit.request_id, provider_call_id=audit.provider_call_id,
            ))
        return tuple(records), tuple(resolutions)

    @staticmethod
    def _same_wave_idea_digest(
        records: Sequence[HypothesisRecord],
        proposals_by_role: Sequence[tuple[ResearchRole, tuple[ResearchProposal, ...]]] = (),
    ) -> Mapping[str, Any]:
        """Expose earlier science for diversity, never as facts or new authority.

        Records have passed response/provenance guards, but are not independently
        reviewed yet. Keep their exact science in the ledger and label these
        bounded excerpts explicitly. Include executable proposal ideas as well:
        otherwise a later investigator cannot see an intervention that an earlier
        role emitted only as a proposal. Do not add these identities to citation or
        hypothesis-resolution allowlists. The ordinary prompt firewall still
        checks this entire context before transport.
        """
        if len(records) > len(INVESTIGATION_ROLES) * 8:
            raise ResearchError("same-wave scientific inventory exceeds the role envelope")
        summaries = []
        for record in records:
            if not isinstance(record, HypothesisRecord):
                raise ResearchError("same-wave scientific inventory requires audited hypotheses")
            hypothesis = record.hypothesis
            summaries.append({
                "peer_hypothesis_id": hypothesis.hypothesis_id,
                "original_content_hash": record.original_content_hash,
                "proposer_role": record.proposer_role,
                "title_excerpt": hypothesis.title[:160],
                "mechanism_excerpt": hypothesis.mechanism[:512],
                "abbreviated": len(hypothesis.title) > 160 or len(hypothesis.mechanism) > 512,
                "scientific_disposition": (
                    "deterministically_rejected" if record.deterministic_rejection else
                    "awaiting_independent_critique"
                ),
            })
        proposal_summaries = []
        proposal_count = 0
        for role, proposals in proposals_by_role:
            if role not in INVESTIGATION_ROLES:
                raise ResearchError("same-wave proposal inventory requires an investigator role")
            for proposal in proposals:
                if not isinstance(proposal, ResearchProposal):
                    raise ResearchError("same-wave proposal inventory requires typed proposals")
                proposal_count += 1
                if len(proposal_summaries) >= _JSON_ARRAY_MAX_ITEMS:
                    continue
                proposal_summaries.append({
                    "peer_proposal_id": proposal.proposal_id,
                    "original_content_hash": proposal.content_hash,
                    "proposer_role": role.value,
                    "title_excerpt": proposal.title[:160],
                    "mechanism_excerpt": proposal.hypothesis[:512],
                    "abbreviated": len(proposal.title) > 160 or len(proposal.hypothesis) > 512,
                    "scientific_disposition": "awaiting_independent_critique",
                })
        return {
            "version": 2, "records": summaries, "record_count": len(summaries),
            "proposal_records": proposal_summaries,
            "proposal_record_count": len(proposal_summaries),
            "omitted_proposal_count": proposal_count - len(proposal_summaries),
            "qualification": (
                "Earlier same-wave ideas only: not evidence, measurements, accepted science, "
                "execution authority, or resolution targets. Proposed experiments have not "
                "passed independent critique or feasibility gates. Excerpts may be abbreviated; "
                "complete immutable records remain in the ledger. Seek distinct causal "
                "alternatives instead of repeating these ideas."
            ),
        }

    @staticmethod
    def _reconcile_hypothesis_resolutions(
        records: Sequence[HypothesisResolutionRecord], origins: Sequence[ProposalLedgerOrigin],
    ) -> tuple[HypothesisResolutionRecord, ...]:
        """Follow trusted proposal-ID qualification; never infer scientific conversion."""
        identities = {(item.request_id, item.original_proposal_id): item.ledger_proposal_id for item in origins}
        return tuple(replace(item, ledger_proposal_id=identities.get(
            (item.request_id, item.resolution.proposal_id), item.resolution.proposal_id,
        )) for item in records)

    @staticmethod
    def _qualify_resolution_candidates(
        records: Sequence[HypothesisResolutionRecord], occurrences: Sequence[tuple],
        original_occurrences: Sequence[tuple],
    ) -> tuple[HypothesisResolutionRecord, ...]:
        originals = {(item[2], item[3]): item[0] for item in original_occurrences}
        identities = {(item[2], originals[(item[2], item[3])].proposal_id): item[0].proposal_id
                      for item in occurrences}
        return tuple(replace(item, critic_proposal_id=identities.get(
            (item.request_id, item.resolution.proposal_id), item.resolution.proposal_id,
        )) for item in records)

    def _research_followup_contexts(
        self, role: ResearchRole, generation_number: int,
        context: Mapping[str, Any],
        completed: list[tuple[InvestigationOutput, tuple[ResearchFinding, ...], tuple[HypothesisRecord, ...]]],
        upstream_findings: Sequence[ResearchFinding] = (),
    ):
        """Revisit cited evidence gaps, never replay or repair an invalid response.

        The caller appends only after role, prompt visibility, finding, category
        and durable-cache validation. A follow-up uses the same role and its
        remaining proposal capacity. Queries and provider calls retain normal
        cache/reservation/taint checks. It has no source or execution authority.
        """
        maximum = context.get("requested_proposal_count", _DEFAULT_INVOCATION_COLLECTION_LIMIT)
        if type(maximum) is not int or maximum < 0:
            raise ResearchError("research follow-up requires a finite proposal capacity")
        enabled = (bool(self.evidence_providers) and bool(
            {kind.value for kind in self.dynamic_evidence_kinds}
            & self._allowlists[role]
        ))
        rounds = self.evidence_followup_rounds if enabled else 0
        current = dict(context)
        current["requested_hypothesis_count"] = self.hypotheses_per_role
        current["evidence_followup_policy"] = {
            "maximum_rounds": rounds,
            "request_field": "finding.evidence_questions",
            "instruction": (
                "Use evidence_questions only for concrete missing evidence needed by a cited "
                "finding. Ask up to three short research questions, not commands or requests "
                "for hidden data. A permitted follow-up retrieves through the configured "
                "provider and revisits the remaining proposal slots; do not guess evidence."
            ),
        }
        visible_findings = list(upstream_findings)
        pending_hypotheses = list(context.get("prior_hypotheses", ()))
        seen_questions: set[str] = set()
        for round_number in range(rounds + 1):
            before = len(completed)
            yield current, tuple(visible_findings)
            if len(completed) != before + 1:
                raise ResearchError("research follow-up requires one fully validated response")
            output, resolved, hypothesis_records = completed[-1]
            if (output.role != role or output.generation_number != generation_number
                    or any(item.role != role or item.generation_number != generation_number
                           for item in resolved)):
                raise ResearchError("research follow-up response origin mismatch")
            remaining = maximum - sum(len(item.proposals) for item, _, _ in completed)
            if remaining < 0:
                raise ResearchResponseError("evidence follow-ups exceeded the original role capacity")
            if round_number == rounds or remaining == 0 or output.composition_abstention is not None:
                return
            requested = []
            for finding in resolved:
                if any(question not in seen_questions for question in finding.evidence_questions):
                    requested.append(finding)
                if len(requested) == 3:
                    break
            pending_hypotheses.extend(record.to_dict() for record in hypothesis_records
                                      if record.deterministic_rejection is None)
            requested_hypotheses = []
            for record in pending_hypotheses:
                hypothesis = ResearchHypothesis.from_dict(record["hypothesis"])
                if any(question not in seen_questions for question in hypothesis.evidence_questions):
                    requested_hypotheses.append(hypothesis)
                if len(requested_hypotheses) == 3:
                    break
            if not requested and not requested_hypotheses:
                return
            seen_questions.update(question for item in requested for question in item.evidence_questions)
            seen_questions.update(question for item in requested_hypotheses for question in item.evidence_questions)
            visible_findings.extend(resolved)
            current = {
                **current,
                "requested_proposal_count": remaining,
                "requested_hypothesis_count": self.hypotheses_per_role - sum(len(item.hypotheses) for item, _, _ in completed),
                "evidence_followup_round": round_number + 1,
                "evidence_followup_findings": [item.to_dict() for item in requested],
                "evidence_followup_hypotheses": [item.to_dict() for item in requested_hypotheses],
                "pending_hypotheses": pending_hypotheses,
                "research_findings": [item.to_dict() for item in visible_findings],
                "followup_previous_proposals": [
                    self._proposal_summary(proposal)
                    for prior_output, _, _ in completed for proposal in prior_output.proposals
                ],
            }

    def run_initial_generation(
        self,
        problem: ProblemSpec,
        adapter: TrainerAdapterSpec,
        *,
        evidence: Sequence[EvidenceRecord] = (),
        prior_proposals: Sequence[ResearchProposal] = (),
        prior_hypotheses: Sequence[HypothesisRecord] = (),
        generation_number: int = 0,
        proposal_count: int | None = None,
        _replenishment_round: int = 0,
        _replenishment_previous: ResearchGeneration | None = None,
    ) -> ResearchGeneration:
        """Run diagnostics, diverse research, independent critique, and planning."""
        self._static_input_evidence_ids[problem.canonical_fingerprint] = frozenset(
            record.record_id for record in evidence
        )
        if proposal_count is not None and (
            isinstance(proposal_count, bool)
            or not isinstance(proposal_count, int)
            or proposal_count <= 0
        ):
            raise ValueError("initial proposal_count must be a positive integer")
        self._validate_pre_final_problem(problem)
        self._validate_hypothesis_history(prior_hypotheses, generation_number)
        refill_context = self._replenishment_context(
            _replenishment_round, _replenishment_previous,
            generation_number=generation_number, requested=proposal_count,
        )
        generation_audit_start = len(self.audit_records)
        findings: list[ResearchFinding] = list(
            _replenishment_previous.findings if _replenishment_previous is not None else ()
        )
        finding_origins: list[FindingLedgerOrigin] = []
        hypothesis_records: list[HypothesisRecord] = []
        hypothesis_resolutions: list[HypothesisResolutionRecord] = []
        proposals_by_role: list[
            tuple[ResearchRole, tuple[ResearchProposal, ...]]
        ] = []
        proposal_occurrences = []
        proposer_request_ids, proposer_call_ids = self._prior_replenishment_proposers(_replenishment_previous)
        source_refs = self._source_evidence_ids(evidence, problem, adapter)
        effective_maturity = self._effective_maximum_maturity(
            problem, evidence, adapter, source_evidence_ids=source_refs
        )
        refill_counts = (
            initial_refill_counts(INVESTIGATION_ROLES, proposal_count, _replenishment_round)
            if _replenishment_round else None
        )
        for role in INVESTIGATION_ROLES:
            if refill_counts is not None and not refill_counts[role]:
                continue
            context = self._base_role_context(role, problem, adapter)
            context["same_wave_idea_digest"] = self._same_wave_idea_digest(
                hypothesis_records, proposals_by_role,
            )
            if prior_hypotheses:
                context["prior_hypotheses"] = [item.to_dict() for item in prior_hypotheses]
            context.update(refill_context)
            context["maximum_maturity_level"] = effective_maturity
            context["repository_source_evidence_available"] = bool(source_refs)
            if proposal_count is not None:
                context["generation_proposal_limit"] = proposal_count
                context["requested_proposal_count"] = max(
                    1, math.ceil(proposal_count / len(INVESTIGATION_ROLES))
                ) if refill_counts is None else refill_counts[role]
                if role == ResearchRole.EXPLORATORY_RESEARCHER and refill_counts is None:
                    # The reserve is only real if someone can fill it: let the
                    # explorer offer as many experiments as the wave reserves.
                    context["requested_proposal_count"] = max(
                        context["requested_proposal_count"],
                        exploration_slot_bounds(
                            proposal_count, self.exploration_floor_fraction,
                            self.exploration_cap_fraction,
                        )[0],
                    )
                context["exploration_slots"] = dict(zip(
                    ("reserved", "maximum"),
                    exploration_slot_bounds(
                        proposal_count, self.exploration_floor_fraction,
                        self.exploration_cap_fraction,
                    ),
                ))
                context["eligible_investigator_count"] = (
                    len(INVESTIGATION_ROLES) if refill_counts is None
                    else sum(value > 0 for value in refill_counts.values())
                )
            if role == ResearchRole.EXPLORATORY_RESEARCHER:
                # Called last, so it sees what the rest of its wave proposed.
                context["exploration_coverage"] = self._exploration_coverage(
                    prior_proposals,
                    [item for _role, group in proposals_by_role for item in group],
                )
            relevant_upstream = self._upstream_findings(role, findings)
            if relevant_upstream:
                context["upstream_findings"] = [finding.to_dict() for finding in relevant_upstream]
            completed_followups = []
            for call_context, visible_upstream in self._research_followup_contexts(
                role, generation_number, context, completed_followups, relevant_upstream,
            ):
                output = self._invoke(
                    role,
                    generation_number,
                    InvestigationOutput,
                    call_context,
                    evidence,
                    problem=problem,
                    adapter=adapter,
                    repair_validator=self._source_patch_repair_validator(
                        evidence, source_refs,
                        extension_points=adapter.recipe_config_extension_points,
                        problem_spec=problem,
                        coverage_adapter=adapter,
                    ),
                )
                self._validate_role_output(output, role, generation_number)
                self._validate_prompt_visible_references(
                    output, role, generation_number
                )
                self._validate_findings(
                    output.findings,
                    role,
                    generation_number,
                    self._generation_evidence(problem, generation_number, evidence),
                    problem,
                    adapter,
                    upstream_findings=visible_upstream,
                )
                new_hypotheses, resolutions = self._capture_hypothesis_output(
                    output, (*prior_hypotheses, *hypothesis_records),
                )
                self._accept_validated_response(output)
                hypothesis_records.extend(new_hypotheses)
                hypothesis_resolutions.extend(resolutions)
                resolved, origins = self._reconcile_finding_identities(output.findings, findings)
                findings.extend(resolved)
                finding_origins.extend(origins)
                proposals_by_role.append((role, output.proposals))
                proposal_occurrences.extend(
                    (proposal, role, self.audit_records[-1].request_id, index, None)
                    for index, proposal in enumerate(output.proposals)
                )
                proposer_request_ids.add(self.audit_records[-1].request_id)
                proposer_call_ids.add(self.audit_records[-1].provider_call_id)
                completed_followups.append((output, resolved, new_hypotheses))

        original_occurrences = tuple(proposal_occurrences)
        proposal_occurrences = _qualify_cross_invocation_proposal_ids(
            proposal_occurrences, prior_proposals
        )
        proposals_by_role = [
            (role, tuple(item[0] for item in proposal_occurrences if item[1] == role))
            for role in dict.fromkeys(role for role, _proposals in proposals_by_role)
        ]
        candidates, _overflow = _fair_initial_proposal_limit(
            proposals_by_role, len(proposal_occurrences) if proposal_count is not None else None
        )

        hypothesis_resolutions = self._qualify_resolution_candidates(
            hypothesis_resolutions, proposal_occurrences, original_occurrences,
        )
        accepted, rejected, decisions, plans, hypothesis_records, hypothesis_resolutions = self._screen_hypotheses_critique_and_plan(
            problem=problem,
            adapter=adapter,
            generation_number=generation_number,
            candidates=candidates,
            prior_proposals=prior_proposals,
            findings=findings,
            evidence=self._generation_evidence(problem, generation_number, evidence),
            proposer_request_ids=proposer_request_ids,
            proposer_call_ids=proposer_call_ids,
            packet=None,
            initial_proposal_limit=proposal_count,
            candidate_roles={item[0].proposal_id: item[1] for item in proposal_occurrences},
            replenishment_context=refill_context,
            hypothesis_records=hypothesis_records,
            prior_hypotheses=prior_hypotheses,
            hypothesis_resolutions=hypothesis_resolutions,
        )
        ledger_rejected, proposal_origins = _reconcile_generation_proposal_ids(
            accepted=accepted, rejected=rejected, candidates=candidates, overflow=(),
            occurrences=proposal_occurrences, prior_proposals=prior_proposals,
            original_occurrences=original_occurrences,
        )
        result = ResearchGeneration(
            generation_number=generation_number,
            proposals=accepted,
            rejected_proposals=ledger_rejected,
            findings=tuple(findings),
            critiques=decisions,
            plans=plans,
            proposal_categories={},
            allocation_counts={},
            audit_request_ids=tuple(
                record.request_id for record in self.audit_records[generation_audit_start:]
            ),
            proposal_origins=proposal_origins,
            finding_origins=tuple(finding_origins),
            hypothesis_records=tuple(hypothesis_records),
            hypothesis_resolutions=self._reconcile_hypothesis_resolutions(hypothesis_resolutions, proposal_origins),
        )
        if _replenishment_round:
            return result
        return self._replenish_generation(
            result, proposal_count,
            lambda round_number, remaining, previous, _counts: self.run_initial_generation(
                problem, adapter, evidence=evidence,
                prior_proposals=(*prior_proposals, *previous.proposals, *previous.rejected_proposals),
                prior_hypotheses=(*prior_hypotheses, *previous.hypothesis_records),
                generation_number=generation_number, proposal_count=remaining,
                _replenishment_round=round_number, _replenishment_previous=previous,
            ),
        )

    def analyze_results(
        self,
        problem: ProblemSpec,
        adapter: TrainerAdapterSpec,
        packet: ResearchEvidencePacket,
        *,
        evidence: Sequence[EvidenceRecord] = (),
    ) -> ResultAnalysisOutput:
        """Analyze immutable measured evidence without allowing metric rewriting."""
        self._static_input_evidence_ids[problem.canonical_fingerprint] = frozenset(
            record.record_id for record in evidence
        )
        self._validate_pre_final_problem(problem)
        self._validate_evidence_packet(packet, problem)
        generation_number = packet.generation_number + 1
        # A packet citation names the physical caller-scoped projection, not
        # a later union of persisted or dynamically retrieved role evidence.
        packet_evidence = tuple(evidence)
        context = self._base_role_context(
            ResearchRole.EXPERIMENT_RESULT_ANALYST, problem, adapter
        )
        context["research_evidence_packet"] = self._packet_prompt_view(
            packet, problem, packet_evidence
        )
        context["research_evidence_packet_reference_id"] = (
            self._packet_reference_id(packet, problem, packet_evidence)
        )
        output = self._invoke(
            ResearchRole.EXPERIMENT_RESULT_ANALYST,
            generation_number,
            ResultAnalysisOutput,
            context,
            self._generation_evidence(problem, generation_number, evidence),
            problem=problem,
            adapter=adapter,
        )
        self._validate_role_output(
            output, ResearchRole.EXPERIMENT_RESULT_ANALYST, generation_number
        )
        self._validate_prompt_visible_references(
            output,
            ResearchRole.EXPERIMENT_RESULT_ANALYST,
            generation_number,
        )
        self._validate_findings(
            output.findings,
            ResearchRole.EXPERIMENT_RESULT_ANALYST,
            generation_number,
            self._generation_evidence(problem, generation_number, evidence),
            problem,
            adapter,
            packet,
            packet_evidence=packet_evidence,
        )
        self._accept_validated_response(output)
        # Remaining failures are analysis, while all numeric evidence stays in
        # the immutable packet supplied by the controller.
        return output

    def run_next_generation(
        self,
        problem: ProblemSpec,
        adapter: TrainerAdapterSpec,
        packet: ResearchEvidencePacket,
        *,
        prior_proposals: Sequence[ResearchProposal],
        proposal_count: int,
        prior_hypotheses: Sequence[HypothesisRecord] = (),
        evidence: Sequence[EvidenceRecord] = (),
        allocation: GenerationAllocation = DEFAULT_GENERATION_ALLOCATION,
        analysis: ResultAnalysisOutput | None = None,
        composition_candidates: Sequence[CompositionCandidate] = (),
        parent_recipe_evidence: Sequence[ParentRecipeEvidence] = (),
        _replenishment_round: int = 0,
        _replenishment_previous: ResearchGeneration | None = None,
        _replenishment_counts: Mapping[str, int] | None = None,
    ) -> ResearchGeneration:
        """Use actual prior results to synthesize, critique, and plan a new wave."""
        self._static_input_evidence_ids[problem.canonical_fingerprint] = frozenset(
            record.record_id for record in evidence
        )
        self._validate_pre_final_problem(problem)
        self._validate_evidence_packet(packet, problem)
        generation_number = packet.generation_number + 1
        self._validate_hypothesis_history(prior_hypotheses, generation_number)
        packet_evidence = tuple(evidence)
        refill_context = self._replenishment_context(
            _replenishment_round, _replenishment_previous,
            generation_number=generation_number, requested=proposal_count,
        )
        generation_audit_start = len(self.audit_records)
        if analysis is None:
            analysis = self.analyze_results(problem, adapter, packet, evidence=packet_evidence)
        elif analysis.generation_number != generation_number:
            raise ValueError("analysis generation does not follow the evidence packet")
        self._validate_role_output(
            analysis, ResearchRole.EXPERIMENT_RESULT_ANALYST, generation_number,
        )
        self._validate_findings(
            analysis.findings, ResearchRole.EXPERIMENT_RESULT_ANALYST,
            generation_number, self._generation_evidence(problem, generation_number, evidence),
            problem, adapter, packet,
            packet_evidence=packet_evidence,
        )

        generation_findings = list(
            _replenishment_previous.findings if _replenishment_previous is not None else analysis.findings
        )
        composition_abstentions: list[CompositionAbstentionRecord] = []
        hypothesis_records: list[HypothesisRecord] = []
        hypothesis_resolutions: list[HypothesisResolutionRecord] = []
        finding_origins: list[FindingLedgerOrigin] = []
        candidates: list[ResearchProposal] = []
        proposal_occurrences = []
        local_rejections: dict[tuple[str, int], str] = {}
        categories: dict[str, str] = {}
        proposer_request_ids, proposer_call_ids = self._prior_replenishment_proposers(_replenishment_previous)
        prior_summaries = [self._proposal_summary(item) for item in prior_proposals]
        source_refs = self._source_evidence_ids(evidence, problem, adapter)
        effective_maturity = self._effective_maximum_maturity(
            problem, evidence, adapter, source_evidence_ids=source_refs
        )
        authoritative_parents = self._validate_parent_recipe_evidence(
            parent_recipe_evidence,
            packet=packet,
            adapter=adapter,
            generation_number=generation_number,
        )
        parent_by_id = {
            item.recipe_id: item for item in authoritative_parents
        }
        authoritative_compositions = self._validate_composition_candidates(
            composition_candidates
        )
        authoritative_parent_sets = {
            frozenset(candidate.parent_recipe_ids): candidate
            for candidate in authoritative_compositions
        }
        prior_compositions = tuple(
            item for item in prior_proposals
            if (item.generation_number < generation_number
                or (_replenishment_round and item.generation_number == generation_number))
            and item.implementation_kind == ImplementationKind.COMPOSITION_OF_RECIPES
        )
        missing_composition_parents = sorted({
            parent_id
            for candidate in authoritative_compositions
            for parent_id in candidate.parent_recipe_ids
            if parent_id not in parent_by_id
        })
        if missing_composition_parents:
            raise ResearchResponseError(
                "composition candidates lack authenticated parent recipe evidence: "
                + ", ".join(missing_composition_parents)
            )
        unavailable = set()
        if not authoritative_parents:
            unavailable.add(GenerationCategory.REFINE_SUCCESSFUL_MECHANISMS)
        if not authoritative_compositions:
            unavailable.add(GenerationCategory.COMPOSE_COMPLEMENTARY_WINNERS)
        # The reserve exists to pursue a lead of the generation that just ran:
        # an improvement nobody predicted that exceeds the baseline beyond
        # noise. With none there is nothing to pursue, and an older lead has
        # already had its one generation.
        leads = open_leads(packet.expectation_ledger, packet.generation_number)
        if not leads:
            unavailable.add(GenerationCategory.FOLLOW_UP_UNEXPECTED_RESULTS)
        counts = {} if _replenishment_round else allocation.counts(
            proposal_count, generation_number=generation_number,
            unavailable=tuple(unavailable), reserve_follow_up=bool(leads),
        )
        if _replenishment_counts is not None:
            # Preserve the ordered refill-authority checks and their short-circuit behavior.
            # pylint: disable-next=too-many-boolean-expressions
            if (not _replenishment_round or _replenishment_previous is None
                    or set(_replenishment_counts) != {category.value for category in GenerationCategory}
                    or any(type(value) is not int or value < 0 for value in _replenishment_counts.values())
                    or sum(_replenishment_counts.values()) != proposal_count
                    or any(_replenishment_counts[category.value] for category in unavailable)):
                raise ValueError("refill category counts must preserve finite authenticated category capacity")
            accepted_by_category = {category.value: 0 for category in GenerationCategory}
            for proposal in _replenishment_previous.proposals:
                accepted_by_category[_replenishment_previous.proposal_categories[proposal.proposal_id]] += 1
            if any(value + accepted_by_category[name] > _replenishment_previous.allocation_counts[name]
                   for name, value in _replenishment_counts.items()):
                raise ValueError("refill cannot enlarge an original category allocation")
            counts = {category: _replenishment_counts[category.value] for category in GenerationCategory}
        elif _replenishment_round:
            raise ValueError("later-generation refill requires original category deficits")
        for category, requested in counts.items():
            if requested == 0:
                continue
            if (
                category == GenerationCategory.REFINE_SUCCESSFUL_MECHANISMS
                and not authoritative_parents
            ):
                # Failed implementation waves can have no measured parent.
                # Keep lineage validation strict without asking the model for
                # an impossible refinement or inventing a successful recipe.
                continue
            if (
                category == GenerationCategory.COMPOSE_COMPLEMENTARY_WINNERS
                and not authoritative_compositions
            ):
                # Compatibility and resource feasibility are deterministic
                # controller facts. Do not invite the model to invent parents
                # when the graph found no valid strong combination.
                continue
            context = self._base_role_context(
                ResearchRole.NEXT_GENERATION_SYNTHESIZER, problem, adapter
            )
            if prior_hypotheses:
                context["prior_hypotheses"] = [item.to_dict() for item in prior_hypotheses]
            context.update(refill_context)
            context.update({
                "maximum_maturity_level": effective_maturity,
                "repository_source_evidence_available": bool(source_refs),
                "research_evidence_packet": self._packet_prompt_view(
                    packet, problem, packet_evidence
                ),
                "research_evidence_packet_reference_id": (
                    self._packet_reference_id(packet, problem, packet_evidence)
                ),
                "result_analysis": analysis.to_dict(),
                "prior_proposals": prior_summaries,
                "generation_category": category.value,
                "requested_proposal_count": requested,
            })
            if category == GenerationCategory.FOLLOW_UP_UNEXPECTED_RESULTS:
                context.update({
                    "unexpected_results": [record.to_dict() for record in leads],
                    "follow_up_policy": (
                        "Each record is a lead from the generation that just ran: a screening "
                        "result that improved on the baseline, and on any recipe it was derived "
                        "from, by more than the measured or declared run-to-run noise allows and "
                        "by more than its own proposal predicted (the record says how that was "
                        "judged and whether the result was trained again under other seeds). A "
                        "lead is not a confirmed effect. Every proposal or "
                        "hypothesis in this allocation must set research_intent to "
                        "follow_up_unexpected_result, cite the record_id of the lead it pursues in "
                        "evidence_references, and be designed to tell competing explanations of "
                        "that result apart: state at least two explanations and what each predicts "
                        "for this experiment. Choose the design from what would separate those "
                        "explanations for this result. When noise, or selection among tuned runs, "
                        "or the tuned parameters themselves could explain it, say which "
                        "measurement in your experiment addresses that. Register the result you "
                        "expect given the lead: a follow-up that merely matches the recipe it "
                        "refines has found nothing new. "
                        "A follow-up may refine the lead's recipe as its single parent when "
                        "that recipe appears among the authoritative parents, or stand alone with "
                        "no parent."
                    ),
                })
            elif category == GenerationCategory.HIGH_NOVELTY_CHALLENGERS:
                context["exploration_policy"] = (
                    "This allocation is for experiments that no observed failure asks for. Use "
                    "research_intent explore_untested_mechanism, challenge_assumption or "
                    "characterize_response. Prefer what the ledger of prior proposals has never "
                    "measured on this system over a variation of something already measured."
                )
                context["exploration_method"] = EXPLORATION_METHOD
                # Earlier categories of this wave have already proposed; what
                # the engine has refused among them will not run.
                refused = {
                    (item[0].proposal_id, item[0].content_hash)
                    for item in proposal_occurrences
                    if (item[2], item[3]) in local_rejections
                }
                context["exploration_coverage"] = self._exploration_coverage(
                    prior_proposals,
                    [item for item in candidates
                     if (item.proposal_id, item.content_hash) not in refused],
                )
            if category in {
                GenerationCategory.REFINE_SUCCESSFUL_MECHANISMS,
                GenerationCategory.COMPOSE_COMPLEMENTARY_WINNERS,
            } or (category == GenerationCategory.FOLLOW_UP_UNEXPECTED_RESULTS and authoritative_parents):
                source_views = self._source_after_changes(
                    [item.experiment_plan.source_patch_operations for item in authoritative_parents],
                    self._exact_source_texts(evidence, source_refs),
                )
                context.update({
                    "authoritative_parent_policy": (
                        "Parent recipe IDs must come only from the authoritative "
                        "views below. Preserve every parent configuration mutation, "
                        "source patch, new file, dependency change, test addition, "
                        "changed surface, and recipe search parameter exactly (an "
                        "inherited search parameter may only be narrowed, through "
                        "search_parameter_overrides); add "
                        "only the evidence-driven integration or refinement delta. "
                        "Where a view lists source_after_changes, each entry is a file "
                        "after that parent's own changes to it: its SHA-256 and, unless "
                        "the entry says the text is omitted, its exact text. A recipe "
                        "with one parent may change such a file further with a new source "
                        "change placed after the parent's: write its diff against that "
                        "text and set its expected_sha256 to that sha256. A file a parent "
                        "changed that is not listed there cannot be changed further. A "
                        "recipe with several parents cannot change a file that two of "
                        "them changed. Repeat each parent recipe parameter extension "
                        "exactly, domain and default included: a narrower search range of "
                        "an inherited parameter is stated in proposed_search_space and "
                        "search_parameter_overrides only."
                    ),
                    "authoritative_parent_recipes": [
                        {
                            **self._parent_recipe_prompt_view(item),
                            **({"source_after_changes": entries} if entries else {}),
                        }
                        for item, entries in zip(authoritative_parents, source_views)
                    ],
                })
            if category == GenerationCategory.COMPOSE_COMPLEMENTARY_WINNERS:
                context.update({
                    "composition_response_policy": (
                        "Return a concrete justified composition, or zero proposals with a typed "
                        "composition_abstention covering every exposed candidate content hash, "
                        "a nonempty scientific reason, and prior packet/analysis evidence references. "
                        "Compatibility is not proof of novelty: never fabricate a mechanism. "
                        "An abstention is a research decision, not a measured experiment."
                    ),
                    "composition_retry_policy": (
                        "A previously proposed parent set requires an explicit evidence_driven_difference "
                        "and genuinely new visible evidence relative to all its prior proposals. "
                        "Independent novelty, critic, parent-preservation and compiler checks still apply."
                    ),
                    "previously_proposed_composition_parent_sets": sorted({
                        tuple(sorted(item.parent_recipe_ids)) for item in prior_compositions
                    }),
                    "composition_parent_policy": (
                        "Each proposal must copy parent_recipe_ids from exactly one "
                        "authoritative candidate below. Parent substitution, merging "
                        "candidate sets, and reusing one candidate twice are forbidden."
                    ),
                    "authoritative_composition_candidates": [
                        self._composition_candidate_prompt_view(candidate)
                        for candidate in authoritative_compositions
                    ],
                })
            generation_evidence = self._generation_evidence(
                problem, generation_number, evidence
            )
            safe_evidence_ids = self.selection_safe_evidence_ids(
                problem, generation_evidence
            )
            required_prior_references = {
                f"research_evidence_packet:{packet.canonical_fingerprint}",
                self._packet_reference_id(packet, problem, packet_evidence),
                *(set(packet.evidence_record_ids) & safe_evidence_ids),
                *packet.proposal_ids,
                *(finding.finding_id for finding in analysis.findings),
                # A follow-up is asked to cite exactly the record it pursues.
                *(record.record_id for record in packet.expectation_ledger),
            }

            def validate_synthesis(
                output: InvestigationOutput, *, requested: int = requested,
                category: GenerationCategory = category,
                required_prior_references: frozenset[str] = frozenset(required_prior_references),
            ) -> None:
                # These are response-wide obligations, not authority to repair
                # individual proposals. Keep category/parent violations as the
                # existing local negatives and leave prompt/taint guards intact.
                try:
                    self._validate_role_output(
                        output, ResearchRole.NEXT_GENERATION_SYNTHESIZER, generation_number
                    )
                    if len(output.proposals) > requested:
                        raise ResearchResponseError(
                            f"next-generation role returned {len(output.proposals)} proposals for "
                            f"a {requested}-proposal allocation"
                        )
                    abstention = output.composition_abstention
                    if abstention is not None:
                        if category != GenerationCategory.COMPOSE_COMPLEMENTARY_WINNERS:
                            raise ResearchResponseError("composition abstention is forbidden in this generation category")
                        expected_hashes = {item.content_hash for item in authoritative_compositions}
                        if set(abstention.candidate_content_hashes) != expected_hashes:
                            raise ResearchResponseError("composition abstention must cover exactly every exposed candidate")
                        if not set(abstention.evidence_references) & required_prior_references:
                            raise ResearchResponseError("composition abstention does not cite prior packet or analysis evidence")
                    if (
                        category == GenerationCategory.COMPOSE_COMPLEMENTARY_WINNERS
                        and authoritative_compositions
                        and not output.proposals
                        and abstention is None
                    ):
                        raise ResearchResponseError(
                            "composition allocation had authoritative strong compatible "
                            "parent candidates, but the synthesizer returned no composition proposal"
                        )
                    for idea in (*output.proposals, *output.hypotheses):
                        if not set(idea.evidence_references) & required_prior_references:
                            raise ResearchResponseError(
                                f"next-generation idea {getattr(idea, 'proposal_id', getattr(idea, 'hypothesis_id', ''))} does not cite "
                                "the prior evidence packet or its analysis"
                            )
                except (ResearchResponseError, SchemaValidationError) as exc:
                    raise ResearchSynthesisValidationError(str(exc)) from exc

            used_composition_parent_sets: set[frozenset[str]] = set()
            completed_followups = []
            for call_context, visible_upstream in self._research_followup_contexts(
                ResearchRole.NEXT_GENERATION_SYNTHESIZER, generation_number, context, completed_followups, analysis.findings,
            ):
                output = self._invoke(
                    ResearchRole.NEXT_GENERATION_SYNTHESIZER,
                    generation_number,
                    InvestigationOutput,
                    call_context,
                    evidence,
                    problem=problem,
                    adapter=adapter,
                    response_validator=validate_synthesis,
                    repair_validator=self._source_patch_repair_validator(
                        evidence, source_refs,
                        inherited_changes=frozenset(
                            canonical_json(operation)
                            for item in authoritative_parents
                            for operation in item.experiment_plan.source_patch_operations
                        ),
                        extension_points=adapter.recipe_config_extension_points,
                        # Only where the role was shown the parents it may refine.
                        parent_by_id=(
                            parent_by_id if "authoritative_parent_recipes" in context else None
                        ),
                        adapter=adapter,
                        problem_spec=problem,
                        coverage_adapter=adapter,
                    ),
                    request_metadata={
                        "generation_category": category.value,
                        "requested_count": requested,
                        "authoritative_composition_candidate_hashes": [
                            candidate.content_hash for candidate in authoritative_compositions
                        ] if category == GenerationCategory.COMPOSE_COMPLEMENTARY_WINNERS else [],
                        "authoritative_parent_recipe_hashes": [
                            item.canonical_fingerprint for item in authoritative_parents
                        ] if category in {
                            GenerationCategory.REFINE_SUCCESSFUL_MECHANISMS,
                            GenerationCategory.COMPOSE_COMPLEMENTARY_WINNERS,
                        } else [],
                    },
                )
                self._validate_prompt_visible_references(
                    output,
                    ResearchRole.NEXT_GENERATION_SYNTHESIZER,
                    generation_number,
                )
                self._validate_findings(
                    output.findings,
                    ResearchRole.NEXT_GENERATION_SYNTHESIZER,
                    generation_number,
                    self._generation_evidence(problem, generation_number, evidence),
                    problem,
                    adapter,
                    packet,
                    upstream_findings=visible_upstream,
                    packet_evidence=packet_evidence,
                )
                for index, proposal in enumerate(output.proposals):
                    try:
                        self._validate_proposal_category_contract(
                            proposal, category, parent_by_id, adapter,
                            authoritative_parent_sets, used_composition_parent_sets,
                        )
                        if category == GenerationCategory.FOLLOW_UP_UNEXPECTED_RESULTS:
                            _validate_follow_up_proposal(proposal, leads)
                        if (category == GenerationCategory.HIGH_NOVELTY_CHALLENGERS
                                and proposal.research_intent not in _OPEN_EXPLORATION_INTENTS):
                            raise ResearchProposalContractError(
                                "high-novelty allocation requires research_intent "
                                "explore_untested_mechanism, challenge_assumption or "
                                "characterize_response"
                            )
                        if category == GenerationCategory.COMPOSE_COMPLEMENTARY_WINNERS:
                            same_parents = tuple(item for item in prior_compositions
                                                 if set(item.parent_recipe_ids) == set(proposal.parent_recipe_ids))
                            if any(not _is_evidence_driven_retry(proposal, previous) for previous in same_parents):
                                raise ResearchProposalContractError(
                                    "repeated composition parent set requires an explicit difference and new visible evidence"
                                )
                    except ResearchProposalContractError as exc:
                        # Role, visibility, findings, provenance and transport
                        # checks above remain response-fatal. Only a safe typed
                        # proposal's own behavioral contract becomes a negative.
                        local_rejections[(self.audit_records[-1].request_id, index)] = str(exc)
                    categories[proposal.proposal_id] = category.value
                # Cache the exact validated envelope, including locally rejected
                # proposals. Replay rederives their screening outcomes; neither the
                # raw response nor its authenticated proposal slots are rewritten.
                new_hypotheses, resolutions = self._capture_hypothesis_output(
                    output, (*prior_hypotheses, *hypothesis_records),
                )
                self._accept_validated_response(output)
                hypothesis_records.extend(new_hypotheses)
                hypothesis_resolutions.extend(resolutions)
                if output.composition_abstention is not None:
                    composition_abstentions.append(CompositionAbstentionRecord(
                        request_id=self.audit_records[-1].request_id,
                        parsed_response_sha256=output.canonical_fingerprint,
                        abstention=output.composition_abstention,
                    ))
                resolved, origins = self._reconcile_finding_identities(output.findings, generation_findings)
                generation_findings.extend(resolved)
                finding_origins.extend(origins)
                candidates.extend(output.proposals)
                proposal_occurrences.extend(
                    (proposal, ResearchRole.NEXT_GENERATION_SYNTHESIZER,
                     self.audit_records[-1].request_id, index, category.value)
                    for index, proposal in enumerate(output.proposals)
                )
                proposer_request_ids.add(self.audit_records[-1].request_id)
                proposer_call_ids.add(self.audit_records[-1].provider_call_id)
                completed_followups.append((output, resolved, new_hypotheses))

        original_occurrences = tuple(proposal_occurrences)
        proposal_occurrences = _qualify_cross_invocation_proposal_ids(
            proposal_occurrences, prior_proposals
        )
        candidates = [item[0] for item in proposal_occurrences]
        hypothesis_resolutions = self._qualify_resolution_candidates(
            hypothesis_resolutions, proposal_occurrences, original_occurrences,
        )
        accepted, rejected, decisions, plans, hypothesis_records, hypothesis_resolutions = self._screen_hypotheses_critique_and_plan(
            problem=problem,
            adapter=adapter,
            generation_number=generation_number,
            candidates=candidates,
            prior_proposals=prior_proposals,
            findings=generation_findings,
            evidence=self._generation_evidence(problem, generation_number, evidence),
            proposer_request_ids=proposer_request_ids,
            proposer_call_ids=proposer_call_ids,
            packet=packet,
            parent_recipe_evidence=authoritative_parents,
            packet_evidence=packet_evidence,
            proposal_rejection_reasons={
                (proposal.proposal_id, proposal.content_hash): local_rejections[(request_id, index)]
                for proposal, _role, request_id, index, _category in proposal_occurrences
                if (request_id, index) in local_rejections
            },
            replenishment_context=refill_context,
            hypothesis_records=hypothesis_records,
            prior_hypotheses=prior_hypotheses,
            hypothesis_resolutions=hypothesis_resolutions,
        )
        rejected, proposal_origins = _reconcile_generation_proposal_ids(
            accepted=accepted, rejected=rejected, candidates=candidates, overflow=(),
            occurrences=proposal_occurrences, prior_proposals=prior_proposals,
            original_occurrences=original_occurrences,
        )
        if proposal_origins:
            categories = {}
            for origin in proposal_origins:
                if origin.generation_category is not None:
                    categories.setdefault(origin.ledger_proposal_id, origin.generation_category)
        result = ResearchGeneration(
            generation_number=generation_number,
            proposals=accepted,
            rejected_proposals=rejected,
            findings=tuple(generation_findings),
            critiques=decisions,
            plans=plans,
            proposal_categories={
                proposal.proposal_id: categories[proposal.proposal_id]
                for proposal in (*accepted, *rejected)
                if proposal.proposal_id in categories
            },
            allocation_counts={category.value: count for category, count in counts.items()},
            audit_request_ids=tuple(
                record.request_id for record in self.audit_records[generation_audit_start:]
            ),
            proposal_origins=proposal_origins,
            finding_origins=tuple(finding_origins),
            composition_abstentions=tuple(composition_abstentions),
            hypothesis_records=tuple(hypothesis_records),
            hypothesis_resolutions=self._reconcile_hypothesis_resolutions(hypothesis_resolutions, proposal_origins),
        )
        if _replenishment_round:
            return result
        return self._replenish_generation(
            result, proposal_count,
            lambda round_number, remaining, previous, counts: self.run_next_generation(
                problem, adapter, packet,
                prior_proposals=(*prior_proposals, *previous.proposals, *previous.rejected_proposals),
                prior_hypotheses=(*prior_hypotheses, *previous.hypothesis_records),
                proposal_count=remaining, evidence=evidence, allocation=allocation, analysis=analysis,
                composition_candidates=composition_candidates, parent_recipe_evidence=parent_recipe_evidence,
                _replenishment_round=round_number, _replenishment_previous=previous,
                _replenishment_counts=counts,
            ),
            preserve_categories=True,
        )

    def _screen_critique_and_plan(
        self, **kwargs: Any,
    ) -> tuple[tuple[ResearchProposal, ...], tuple[ResearchProposal, ...],
               tuple[CritiqueDecision, ...], tuple[ExperimentPlan, ...]]:
        """Preserve the existing proposal-only helper's four-result API."""
        accepted, rejected, decisions, plans, _, _ = self._screen_hypotheses_critique_and_plan(**kwargs)
        return accepted, rejected, decisions, plans

    def _screen_hypotheses_critique_and_plan(
        self,
        *,
        problem: ProblemSpec,
        adapter: TrainerAdapterSpec,
        generation_number: int,
        candidates: Sequence[ResearchProposal],
        prior_proposals: Sequence[ResearchProposal],
        findings: Sequence[ResearchFinding],
        evidence: Sequence[EvidenceRecord],
        proposer_request_ids: set[str],
        proposer_call_ids: set[str],
        packet: ResearchEvidencePacket | None,
        parent_recipe_evidence: Sequence[ParentRecipeEvidence] = (),
        initial_proposal_limit: int | None = None,
        candidate_roles: Mapping[str, ResearchRole] | None = None,
        packet_evidence: Sequence[EvidenceRecord] | None = None,
        proposal_rejection_reasons: Mapping[tuple[str, str], str] | None = None,
        replenishment_context: Mapping[str, Any] | None = None,
        hypothesis_records: Sequence[HypothesisRecord] = (),
        prior_hypotheses: Sequence[HypothesisRecord] = (),
        hypothesis_resolutions: Sequence[HypothesisResolutionRecord] = (),
    ) -> tuple[
        tuple[ResearchProposal, ...], tuple[ResearchProposal, ...],
        tuple[CritiqueDecision, ...], tuple[ExperimentPlan, ...],
        tuple[HypothesisRecord, ...],
        tuple[HypothesisResolutionRecord, ...],
    ]:
        if initial_proposal_limit is not None and (
            candidate_roles is None
            or any(not isinstance(candidate_roles.get(item.proposal_id), ResearchRole)
                   for item in candidates)
        ):
            raise ResearchError("bounded initial critique requires trusted candidate role bindings")
        packet_corpus = evidence if packet_evidence is None else packet_evidence
        known_refs = self._known_reference_ids(
            evidence, problem, adapter, findings, packet,
            packet_evidence=packet_corpus,
        )
        source_refs = self._source_evidence_ids(evidence, problem, adapter)
        effective_maturity = self._effective_maximum_maturity(
            problem, evidence, adapter, source_evidence_ids=source_refs
        )
        viable, rejected = deduplicate_and_validate_proposals(
            candidates,
            prior_proposals=prior_proposals,
            generation_number=generation_number,
            maximum_maturity_level=effective_maturity,
            known_evidence_references=known_refs,
            source_evidence_references=source_refs,
            proposal_rejection_reasons=proposal_rejection_reasons,
            require_declared_intent=True,
            expectation_record_ids=frozenset(
                record.record_id
                for record in unexpected_records(packet.expectation_ledger if packet is not None else ())
            ),
        )
        if candidate_roles is not None:
            # The exploratory investigator exists for experiments no failure
            # asks for; a failure-driven idea from it belongs to another role.
            misdirected = [
                item for item in viable
                if candidate_roles.get(item.proposal_id) == ResearchRole.EXPLORATORY_RESEARCHER
                and item.research_intent not in _OPEN_EXPLORATION_INTENTS
            ]
            for proposal in misdirected:
                viable.remove(proposal)
                rejected.append(_reject_proposal(
                    proposal,
                    "the exploratory investigator may propose only explore_untested_mechanism, "
                    "challenge_assumption or characterize_response experiments",
                ))
        extension_viable = []
        for proposal in viable:
            try:
                if proposal.recipe_parameter_extensions:
                    resolve_recipe_parameter_extensions(CommandTrainerAdapter(adapter), proposal, problem=problem)
            except (ValueError, AdapterError) as exc:
                rejected.append(_reject_proposal(proposal, "recipe-local parameter authority: " + str(exc)))
            else:
                extension_viable.append(proposal)
        viable = tuple(extension_viable)
        if (replenishment_context or {}).get("replenishment_round", 0) > 0:
            viable, repeated_rejections = _deduplicate_rejected_refill_behavior(
                viable, prior_proposals, generation_number=generation_number,
            )
            rejected.extend(repeated_rejections)
        if initial_proposal_limit is not None:
            exploration_floor, exploration_cap = exploration_slot_bounds(
                initial_proposal_limit, self.exploration_floor_fraction, self.exploration_cap_fraction,
            )
            viable, overflow = _diverse_initial_proposal_limit(
                viable, initial_proposal_limit,
                exploration_floor=exploration_floor, exploration_cap=exploration_cap,
                reserved_first=frozenset(
                    identity for identity, role in (candidate_roles or {}).items()
                    if role == ResearchRole.EXPLORATORY_RESEARCHER
                ),
            )
            for proposal in overflow:
                role = candidate_roles[proposal.proposal_id]
                rejected.append(_reject_proposal(
                    proposal, "configured generation proposal limit reached after fair "
                    "role round-robin, the exploration reserve and cap, and "
                    f"declared-kind and declared-surface diversification ({role.value})",
                ))
        scientific_candidates = tuple(item for item in hypothesis_records if item.deterministic_rejection is None)
        if not viable and not scientific_candidates:
            return (), tuple(rejected), (), (), tuple(hypothesis_records), tuple(hypothesis_resolutions)

        viable_ids = {item.proposal_id for item in viable}
        eligible_resolutions = tuple(item for item in hypothesis_resolutions
                                     if item.critic_proposal_id in viable_ids)

        resource_bases = self._proposal_resource_bases(viable, adapter, parent_recipe_evidence)
        critic_context = self._base_role_context(ResearchRole.SCIENTIFIC_CRITIC, problem, adapter)
        critic_context.update(replenishment_context or {})
        critic_context.update({
            "maximum_maturity_level": effective_maturity,
            "repository_source_evidence_available": bool(source_refs),
            "candidate_proposals": [proposal.to_dict() for proposal in viable],
            "candidate_resource_requirements": {
                proposal.proposal_id: proposal.total_estimated_resource_requirements.to_dict()
                for proposal in viable
            },
            "proposal_resource_bases": {
                identity: profile.to_dict() for identity, profile in resource_bases.items()
            },
            "candidate_hypotheses": [item.hypothesis.to_dict() for item in scientific_candidates],
            "prior_hypotheses": [item.to_dict() for item in prior_hypotheses],
            "candidate_hypothesis_resolutions": [replace(item.resolution, proposal_id=item.critic_proposal_id).to_dict()
                                                 for item in eligible_resolutions],
            # The critic is intentionally independent from the proposer, but
            # it still needs the durable hypothesis ledger to recognize a
            # paraphrased retry and to judge whether new evidence actually
            # changes the mechanism.  Keep this to the bounded summary used by
            # the synthesizer rather than replaying implementation payloads.
            "prior_proposals": [
                self._proposal_summary(proposal)
                for proposal in prior_proposals
            ],
            "research_findings": [finding.to_dict() for finding in findings],
        })
        if parent_recipe_evidence:
            critic_context["authoritative_parent_recipes"] = [
                self._parent_recipe_prompt_view(item)
                for item in parent_recipe_evidence
            ]
        if packet is not None:
            critic_context["research_evidence_packet"] = self._packet_prompt_view(
                packet, problem, packet_corpus
            )
            critic_context["research_evidence_packet_reference_id"] = (
                self._packet_reference_id(packet, problem, packet_corpus)
            )
        expected_ids = {proposal.proposal_id for proposal in viable}
        expected_hypotheses = {item.hypothesis.hypothesis_id for item in scientific_candidates}
        expected_resolutions = {(item.resolution.hypothesis_id, item.critic_proposal_id)
                                for item in eligible_resolutions}
        # Merit and executability are separate typed views of the same science.
        # Deduplication may cross those views, but only using exact identities
        # actually disclosed to the independent critic, never arbitrary strings.
        known_duplicate_ids = (expected_ids | expected_hypotheses
                               | {item.proposal_id for item in prior_proposals}
                               | {item.hypothesis.hypothesis_id for item in prior_hypotheses})

        def validate_critic(output: CriticOutput) -> None:
            self._validate_role_output(output, ResearchRole.SCIENTIFIC_CRITIC, generation_number)
            decisions = {item.proposal_id: item for item in output.decisions}
            if len(decisions) != len(output.decisions):
                raise ResearchCritiqueValidationError("critic returned duplicate decisions")
            if set(decisions) != expected_ids:
                missing, extra = sorted(expected_ids - set(decisions)), sorted(set(decisions) - expected_ids)
                raise ResearchCritiqueValidationError(
                    f"critic coverage mismatch; missing={missing}, extra={extra}"
                )
            hypotheses = {item.hypothesis_id: item for item in output.hypothesis_decisions}
            if (len(hypotheses) != len(output.hypothesis_decisions)
                    or set(hypotheses) != expected_hypotheses):
                raise ResearchCritiqueValidationError("independent scientific hypothesis critique coverage mismatch")
            for identity, decision in (*decisions.items(), *hypotheses.items()):
                if decision.duplicate_of is not None and (
                    decision.duplicate_of not in known_duplicate_ids or decision.duplicate_of == identity
                ):
                    raise ResearchCritiqueValidationError("critic invented a duplicate identity or referred to itself")
            resolutions = {(item.hypothesis_id, item.proposal_id) for item in output.hypothesis_resolution_decisions}
            if (len(resolutions) != len(output.hypothesis_resolution_decisions)
                    or resolutions != expected_resolutions):
                raise ResearchCritiqueValidationError("independent hypothesis conversion coverage mismatch")

        critic_output = self._invoke(
            ResearchRole.SCIENTIFIC_CRITIC,
            generation_number,
            CriticOutput,
            critic_context,
            evidence,
            problem=problem,
            adapter=adapter,
            provider=self.critic_provider,
            request_metadata={"independent_from_request_ids": sorted(proposer_request_ids)},
            response_validator=validate_critic,
        )
        self._validate_role_output(
            critic_output, ResearchRole.SCIENTIFIC_CRITIC, generation_number
        )
        critic_audit = self.audit_records[-1]
        if critic_audit.request_id in proposer_request_ids:
            raise IndependentCriticError("critic reused a proposing request")
        if not critic_audit.provider_call_id:
            raise IndependentCriticError("critic provider did not supply an auditable call identity")
        if critic_audit.provider_call_id in proposer_call_ids:
            raise IndependentCriticError("critic reused a proposing provider call")
        decisions_by_id = {decision.proposal_id: decision for decision in critic_output.decisions}
        hypothesis_decisions = {item.hypothesis_id: item for item in critic_output.hypothesis_decisions}
        hypothesis_records = tuple(
            replace(item, decision=hypothesis_decisions[item.hypothesis.hypothesis_id],
                    critic_request_id=critic_audit.request_id, critic_call_id=critic_audit.provider_call_id)
            if item.deterministic_rejection is None else item for item in hypothesis_records
        )
        resolution_decisions = {(item.hypothesis_id, item.proposal_id): item
                                for item in critic_output.hypothesis_resolution_decisions}
        hypothesis_resolutions = tuple(
            replace(item, decision=resolution_decisions[(item.resolution.hypothesis_id, item.critic_proposal_id)],
                    critic_request_id=critic_audit.request_id, critic_call_id=critic_audit.provider_call_id)
            if (item.resolution.hypothesis_id, item.critic_proposal_id) in resolution_decisions else item
            for item in hypothesis_resolutions
        )
        self._accept_validated_response(critic_output)

        accepted: list[ResearchProposal] = []
        all_rejected = list(rejected)
        for proposal in viable:
            decision = decisions_by_id[proposal.proposal_id]
            if decision.accepted:
                accepted.append(replace(
                    proposal, status=ProposalStatus.ACCEPTED,
                    rejection_reason=None, content_hash="",
                ))
            else:
                all_rejected.append(_reject_proposal(
                    proposal, "scientific critic: " + "; ".join(decision.rejection_reasons)
                ))

        accepted, behavior_rejected = _deduplicate_configuration_behavior(accepted, prior_proposals)
        all_rejected.extend(behavior_rejected)
        plans: tuple[ExperimentPlan, ...] = ()
        if accepted:
            planner_context = self._base_role_context(
                ResearchRole.IMPLEMENTATION_PLANNER, problem, adapter
            )
            planner_context.update(replenishment_context or {})
            planner_context["maximum_maturity_level"] = effective_maturity
            planner_context["repository_source_evidence_available"] = bool(source_refs)
            planner_context["accepted_proposals"] = [item.to_dict() for item in accepted]
            planner_context["resource_planning_contract"] = {
                "adapter_baseline": adapter.default_resource_profile.to_dict(),
                "proposal_resource_bases": {
                    item.proposal_id: resource_bases[item.proposal_id].to_dict()
                    for item in accepted
                },
                "proposal_total_requirements": {
                    item.proposal_id: item.total_estimated_resource_requirements.to_dict()
                    for item in accepted
                },
                "additive_fields": [
                    "gpu_hours", "cpu_hours", "wall_time_seconds",
                    "accelerator_count", "cpu_count", "disk_bytes",
                ],
                "maximum_fields": [
                    "peak_gpu_memory_bytes", "peak_cpu_memory_bytes",
                    "checkpoint_bytes", "inference_latency_ms", "inference_memory_bytes",
                ],
                "minimum_fields": ["throughput_per_second"],
                "identity_fields": ["accelerator_type"],
                "interpretation": (
                    "ResourceProfile.plus(proposal_resource_bases[proposal_id], expected_resource_changes) "
                    "must conservatively cover each proposal's total requirements. "
                    "The base is the adapter baseline for a root recipe, or the compiler's "
                    "combined authoritative parent profiles for a derived recipe. "
                    "Do not count parent costs again in the delta. A base already exceeding "
                    "a constraint remains infeasible; never subtract costs to make it fit. "
                    "These are declared estimates, not measured results. Do not lower "
                    "proposal costs or invent measurements to satisfy this check."
                ),
            }
            relevant_findings = self._proposal_relevant_findings(accepted, findings)
            if relevant_findings:
                planner_context["research_findings"] = [item.to_dict() for item in relevant_findings]
            if packet is not None:
                packet_reference = self._packet_reference_id(packet, problem, packet_corpus)
                packet_references = {
                    packet_reference, f"research_evidence_packet:{packet.canonical_fingerprint}",
                    *packet.proposal_ids, *packet.evidence_record_ids,
                }
                if self._context_evidence_references(planner_context) & packet_references:
                    planner_context["research_evidence_packet"] = self._packet_prompt_view(packet, problem, packet_corpus)
                    planner_context["research_evidence_packet_reference_id"] = packet_reference
            if parent_recipe_evidence:
                planner_context["authoritative_parent_recipes"] = [
                    self._parent_recipe_prompt_view(item)
                    for item in parent_recipe_evidence
                ]

            def validate_planner(output: PlannerOutput) -> None:
                try:
                    self._validate_role_output(
                        output, ResearchRole.IMPLEMENTATION_PLANNER, generation_number
                    )
                    self._validate_plans(output.plans, accepted, adapter, resource_bases=resource_bases)
                except (ResearchResponseError, SchemaValidationError) as exc:
                    raise ResearchPlanValidationError(str(exc), output=output) from exc

            try:
                planner_output = self._invoke(
                    ResearchRole.IMPLEMENTATION_PLANNER,
                    generation_number,
                    PlannerOutput,
                    planner_context,
                    evidence,
                    problem=problem,
                    adapter=adapter,
                    response_validator=validate_planner,
                )
            except ResearchPlanValidationError as exc:
                # Only a safe, typed, locally audited plan-contract failure
                # can become negative experimental evidence. Transport,
                # budget, schema, security and cache-authentication failures
                # keep their existing fail-closed behavior.
                audit = self.audit_records[-1]
                if (
                    audit.role != ResearchRole.IMPLEMENTATION_PLANNER
                    or audit.generation_number != generation_number
                    or audit.parsed_response_sha256 != exc.output.canonical_fingerprint
                    or not (audit.validation_error or "").startswith("ResearchPlanValidationError:")
                ):
                    raise ResearchResponseError("planner rejection lacks its exact typed audit") from exc
                accepted, planner_rejected, plans = self._partition_rejected_plans(
                    exc.output, accepted, adapter, generation_number,
                    resource_bases=resource_bases,
                )
                all_rejected.extend(planner_rejected)
            else:
                self._accept_validated_response(planner_output)
                plans = planner_output.plans
        return tuple(accepted), tuple(all_rejected), critic_output.decisions, plans, hypothesis_records, hypothesis_resolutions

    def _project_static_evidence(
        self,
        role: ResearchRole,
        problem: ProblemSpec | None,
        adapter: TrainerAdapterSpec | None,
        base_context: Mapping[str, Any],
        evidence: Sequence[EvidenceRecord],
        *,
        static_input_ids: frozenset[str] | None = None,
        directly_retrieved_ids: frozenset[str] = frozenset(),
    ) -> tuple[tuple[EvidenceRecord, ...], Mapping[str, Any]]:
        """Firewall the full corpus before routing; retain dynamic and cited closure."""
        # This deliberately precedes dynamic retrieval or any provider/budget
        # operation. A hidden record cannot hide a leakage/provenance failure.
        validate_evidence_provenance(evidence)
        holdout_tokens = _holdout_contract_tokens(problem) if problem is not None else ()
        forbidden = tuple(record.record_id for record in evidence
                          if self._test_evidence_reason(record, holdout_tokens=holdout_tokens) is not None)
        try:
            firewalled = filter_evidence(
                evidence, EvidenceView.PRE_FINAL, policy=self.leakage_policy,
                additional_forbidden_record_ids=forbidden,
            )
        except EvidenceLeakageError as exc:
            raise TestLeakageError(str(exc)) from exc
        redacted_ids = {record.record_id for record in evidence} - {record.record_id for record in firewalled}
        if redacted_ids.intersection(self._context_evidence_references(base_context)):
            # A previously supplied finding cannot keep claiming authority
            # from a now-redacted record. Never rewrite or launder its claim.
            raise TestLeakageError("prompt context cites tainted or unresolved evidence ancestry")
        safe = tuple(record for record in firewalled if self._evidence_kind(record) in self._allowlists[role])
        policy = self.static_evidence_projection
        assert policy is not None
        surfaces = {surface: () for values in policy.role_surfaces.values() for surface in values}
        authenticated = frozenset()
        if adapter is not None:
            source_adapter = CommandTrainerAdapter(adapter)
            source_adapter.verify_source_revision()
            surfaces = {
                surface: tuple(path.relative_to(source_adapter.source_root).as_posix() for path in paths)
                for surface, paths in source_adapter.relevant_source_files().items()
            }
            authenticated = authenticated_source_evidence_ids(safe, source_adapter)
        dynamic_ids = set(directly_retrieved_ids)
        if problem is not None:
            dynamic_ids.update(record.record_id for record in self.collected_evidence(
                problem.canonical_fingerprint
            ))
            dynamic_ids.update(self._persisted_reference_evidence.get(problem.canonical_fingerprint, {}))
            # The controller registers its ENTIRE durable corpus on resume,
            # including static inputs. Persistence alone is not dynamic origin.
            if static_input_ids is None:
                static_input_ids = self._static_input_evidence_ids.get(
                    problem.canonical_fingerprint, frozenset(record.record_id for record in evidence)
                )
        dynamic_ids.difference_update(static_input_ids or ())
        dynamic_ids.update(record.redacted().record_id for record in evidence if record.record_id in dynamic_ids)
        static = tuple(record for record in safe if record.record_id not in dynamic_ids)
        dynamic = tuple(record for record in safe if record.record_id in dynamic_ids)
        required_ids = set(self._context_evidence_references(base_context))
        required_ids.update(parent for record in dynamic for parent in record.derived_from_record_ids)
        projected, manifest = project_static_records(
            policy, role.value, static, surfaces=surfaces,
            authenticated_ids=authenticated,
            required_ids=frozenset(required_ids),
        )
        manifest["adapter_sha256"] = adapter.canonical_fingerprint if adapter is not None else None
        return (*projected, *dynamic), manifest

    def _prompt_provenance_closure(
        self, problem: ProblemSpec | None, generation_number: int, evidence: Sequence[EvidenceRecord],
    ) -> tuple[EvidenceRecord, ...]:
        """Restore only named ancestry, never unrelated stored/dynamic records."""
        available = {record.record_id: record for record in self._generation_evidence(
            problem, generation_number, evidence
        )}
        selected = {record.record_id: record for record in evidence}
        pending = list(selected)
        while pending:
            record = selected[pending.pop()]
            for parent in record.derived_from_record_ids:
                if parent not in selected and parent in available:
                    selected[parent] = available[parent]
                    pending.append(parent)
        return tuple(selected.values())

    def _invoke(
        self,
        role: ResearchRole,
        generation_number: int,
        response_type: type[_ResponseT],
        base_context: Mapping[str, Any],
        evidence: Sequence[EvidenceRecord],
        *,
        problem: ProblemSpec | None = None,
        adapter: TrainerAdapterSpec | None = None,
        provider: ResearchProvider | None = None,
        request_metadata: Mapping[str, Any] | None = None,
        response_validator: Callable[[_ResponseT], None] | None = None,
        repair_validator: Callable[[_ResponseT], None] | None = None,
    ) -> _ResponseT:
        # ``repair_validator`` reports defects the author can correct by
        # answering again. It applies only while another answer is permitted;
        # the last permitted answer, and any replayed answer, is judged by
        # ``response_validator`` alone and proceeds as it is.
        # Check user-authored prose before retrieval, cache access or transport.
        # Do not run the whole typed context through a generic text filter.
        if problem is not None:
            origin_blockers = problem.input_origin_blockers()
            if origin_blockers:
                raise TestLeakageError("; ".join(origin_blockers))
            self._validate_problem_statement(problem.task_description)
        if "problem_statement" in base_context:
            self._validate_compiler_statement(base_context["problem_statement"])
        for context_field in ("problem_spec", "explicit_configuration"):
            body = base_context.get(context_field)
            if isinstance(body, Mapping):
                origin_fields = {key: body[key] for key in (
                    "dataset", "known_baseline", "input_provenance", "task_description",
                ) if key in body}
                if origin_fields:
                    validate_explicit_problem_configuration(origin_fields)
                    if "problem_statement" in base_context:
                        origin_context = ProblemSpec.from_dict({
                            **dict(_EXPLICIT_PROBLEM_VALIDATION_STUB), **origin_fields,
                        })
                        if origin_text_is_ambiguous(base_context["problem_statement"],
                                                    final_origin_identifiers(origin_context), statement=True):
                            raise TestLeakageError("input provenance: problem statement requests held-out-derived construction")
                if "engineering_reuse_approval" in body or "input_provenance" in body or (
                        isinstance(body.get("known_baseline"), Mapping)
                        and "initializer_artifact_id" in body["known_baseline"]):
                    base_context = {**base_context, context_field: project_input_origins(body)}
            if isinstance(body, Mapping) and "task_description" in body:
                self._validate_problem_statement(body["task_description"])
        if "optimization_policy" in base_context:
            raise ResearchError("optimization_policy is reserved for controller context")
        if self._optimization_policy is not None:
            base_context = {
                **base_context,
                "optimization_policy": self._optimization_policy.prompt_view(),
            }
        projection_manifest: Mapping[str, Any] = {}
        static_input_ids = frozenset(record.record_id for record in evidence)
        if problem is not None:
            static_input_ids = self._static_input_evidence_ids.get(problem.canonical_fingerprint, static_input_ids)
        if self.static_evidence_projection is not None:
            # Include already available cited records before dynamic transport.
            # Keep raw records for the final merge; opaque projections are not
            # sources. Newly retrieved ancestry is checked again afterward.
            known_prompt_evidence = self._role_prompt_evidence(
                problem, generation_number, base_context, evidence, (),
            )
            self._project_static_evidence(
                role, problem, adapter, base_context,
                self._prompt_provenance_closure(problem, generation_number, known_prompt_evidence),
                static_input_ids=static_input_ids,
            )
        directly_retrieved = self._collect_role_evidence(
            role, generation_number, base_context, problem, adapter
        )
        prompt_evidence = self._role_prompt_evidence(
            problem,
            generation_number,
            base_context,
            evidence,
            directly_retrieved,
        )
        if self.static_evidence_projection is not None:
            selected, projection_manifest = self._project_static_evidence(
                role, problem, adapter, base_context,
                self._prompt_provenance_closure(problem, generation_number, prompt_evidence),
                static_input_ids=static_input_ids,
                directly_retrieved_ids=frozenset(record.record_id for record in directly_retrieved),
            )
            allowed = self._allowlists[role]
        else:
            selected, allowed = self._select_evidence(role, prompt_evidence, problem=problem)
        # Fresh retrieval appends records; durable reload orders them by ID.
        # Canonicalize only the final selected set, after all routing/filtering,
        # so an identical corpus produces the same authenticated request.
        selected = tuple(sorted(selected, key=self._evidence_id))
        evidence_payload = [self._evidence_prompt_view(_project_publication_excerpt(record))
                            for record in selected]
        context = dict(base_context)
        if projection_manifest:
            context["static_evidence_projection"] = {
                "policy_sha256": self.static_evidence_projection.canonical_fingerprint,
                "manifest_sha256": canonical_hash(projection_manifest),
                "selected_bytes": projection_manifest["selected_bytes"],
            }
            if problem is not None and adapter is not None:
                local_sources = self._source_evidence_ids(tuple(
                    record for record in selected if record.source_attestation is not None
                    and self._evidence_kind(record) == EvidenceKind.REPOSITORY_SOURCE.value
                ), problem, adapter)
                context["maximum_maturity_level"] = self._effective_maximum_maturity(
                    problem, selected, adapter, source_evidence_ids=local_sources
                )
                context["repository_source_evidence_available"] = bool(local_sources)
                context["visible_source_evidence_ids"] = sorted(local_sources)
        context["evidence"] = evidence_payload
        context["context_reference_ids"] = sorted(self._implicit_context_ids(context, selected))
        self._guard_sensitive_mapping(context, f"{role.value} prompt context")
        self._guard_semantic_test_measurements(
            context, f"{role.value} prompt context"
        )
        safe_context = _redact_secrets(context)
        context_json = canonical_json(safe_context)
        selected_ids = tuple(self._evidence_id(record) for record in selected)
        if repair_validator is not None and hasattr(repair_validator, "visible_evidence_ids"):
            # A correction may name only the records this prompt carries.
            repair_validator.visible_evidence_ids = frozenset(selected_ids)
        context_reference_ids = tuple(
            str(value) for value in context["context_reference_ids"]
        )
        collection_limits: dict[str, int] = {}
        proposal_reference_ids: tuple[str, ...] = ()
        hypothesis_reference_ids: tuple[str, ...] = ()
        duplicate_reference_ids: tuple[str, ...] = ()
        prior_hypothesis_reference_ids = tuple(dict.fromkeys(
            item["hypothesis"]["hypothesis_id"]
            for name in ("prior_hypotheses", "pending_hypotheses")
            for item in context.get(name, ())
            if isinstance(item, Mapping) and isinstance(item.get("hypothesis"), Mapping)
        ))
        if response_type is InvestigationOutput:
            requested = context.get(
                "requested_proposal_count",
                context.get("generation_proposal_limit"),
            )
            # Capacity is a transport and local-validation bound, not a hint.
            # Cross-role overflow is retained later, but no individual role
            # may exceed its allocated share and consume the whole wave.
            capacity = (
                min(max(requested, 0), _JSON_ARRAY_MAX_ITEMS)
                if isinstance(requested, int) and not isinstance(requested, bool)
                else _DEFAULT_INVOCATION_COLLECTION_LIMIT
            )
            collection_limits = {
                "findings": _DEFAULT_INVOCATION_COLLECTION_LIMIT,
                "proposals": capacity,
                "hypotheses": context.get("requested_hypothesis_count", self.hypotheses_per_role),
                "hypothesis_resolutions": min(capacity, len(prior_hypothesis_reference_ids)),
            }
        elif response_type is CriticOutput:
            candidates = context.get("candidate_proposals", ())
            if isinstance(candidates, Sequence) and not isinstance(
                candidates, (str, bytes)
            ):
                collection_limits = {
                    "decisions": min(len(candidates), _JSON_ARRAY_MAX_ITEMS),
                    "hypothesis_decisions": min(len(context.get("candidate_hypotheses", ())), _JSON_ARRAY_MAX_ITEMS),
                    "hypothesis_resolution_decisions": min(len(context.get("candidate_hypothesis_resolutions", ())), _JSON_ARRAY_MAX_ITEMS),
                }
                proposal_reference_ids = tuple(
                    str(candidate["proposal_id"])
                    for candidate in candidates
                    if isinstance(candidate, Mapping)
                    and isinstance(candidate.get("proposal_id"), str)
                )
                hypothesis_reference_ids = tuple(dict.fromkeys(
                    item["hypothesis_id"] for name in ("candidate_hypotheses", "candidate_hypothesis_resolutions")
                    for item in context.get(name, ())
                ))
                duplicate_reference_ids = tuple(sorted({
                    *proposal_reference_ids,
                    *(item["hypothesis_id"] for item in context.get("candidate_hypotheses", ())),
                    *prior_hypothesis_reference_ids,
                    *(item["proposal_id"] for item in context.get("prior_proposals", ())),
                }))
        elif response_type is PlannerOutput:
            accepted_proposals = context.get("accepted_proposals", ())
            if isinstance(accepted_proposals, Sequence) and not isinstance(
                accepted_proposals, (str, bytes)
            ):
                collection_limits = {
                    "plans": min(
                        len(accepted_proposals), _JSON_ARRAY_MAX_ITEMS
                    )
                }
                proposal_reference_ids = tuple(
                    str(proposal["proposal_id"])
                    for proposal in accepted_proposals
                    if isinstance(proposal, Mapping)
                    and isinstance(proposal.get("proposal_id"), str)
                )
        elif response_type is ResultAnalysisOutput:
            collection_limits = {
                "findings": _DEFAULT_INVOCATION_COLLECTION_LIMIT,
                "remaining_failure_modes": _DEFAULT_INVOCATION_COLLECTION_LIMIT,
                "compatibility_findings": _DEFAULT_INVOCATION_COLLECTION_LIMIT,
            }
        response_schema = _invocation_bound_response_schema(
            response_type,
            role,
            generation_number,
            collection_limits=collection_limits,
            evidence_reference_ids=context_reference_ids,
            proposal_reference_ids=proposal_reference_ids,
            hypothesis_reference_ids=hypothesis_reference_ids,
            prior_hypothesis_reference_ids=prior_hypothesis_reference_ids,
            duplicate_reference_ids=duplicate_reference_ids,
            operator_surfaces=tuple(sorted({
                str(surface)
                for binding in context.get("trainer_adapter", {}).get("config_field_bindings", ())
                for surface in binding.get("changed_surfaces", ())
            } | set(context.get("trainer_adapter", {}).get("relevant_source_files", {})) | {
                str(surface)
                for point in context.get("trainer_adapter", {}).get("recipe_config_extension_points", ())
                for surface in point.get("changed_surfaces", ())
            })),
            generation_category=context.get("generation_category"),
            parent_parameter_hashes={
                parent["recipe_id"]: parent["search_parameter_hashes"]
                for parent in context.get("authoritative_parent_recipes", ())
            },
        )
        response_contract = canonical_json(response_schema)
        system_prompt = build_system_prompt(
            role.value, generation_number, response_contract
        )
        user_prompt = build_user_prompt(context_json)
        self._request_sequence += 1
        selected_provider = provider or self.role_providers.get(role, self.provider)
        provider_identity_secret = _find_secret_material(
            selected_provider.provider_id
        )
        if provider_identity_secret is not None:
            raise SecretLeakageError(
                "research provider identity contains credential material"
            )
        effective_metadata = dict(request_metadata or {})
        # Provider plugins receive the complete ResearchRequest, not only its
        # prompt strings.  Treat request metadata as the same untrusted
        # outbound boundary: reject holdout-derived measurements and redact
        # credentials before it contributes to request/cache identity.
        self._guard_sensitive_mapping(
            effective_metadata, f"{role.value} request metadata"
        )
        self._guard_semantic_test_measurements(
            effective_metadata, f"{role.value} request metadata"
        )
        redacted_metadata = _redact_secrets(effective_metadata)
        if not isinstance(redacted_metadata, Mapping):  # pragma: no cover
            raise ResearchError("redacted research request metadata is not an object")
        effective_metadata = dict(redacted_metadata)
        if self._durable_research_scope is not None:
            if "durable_research_scope" in effective_metadata:
                raise ResearchError(
                    "durable_research_scope is reserved for controller authority"
                )
            effective_metadata["durable_research_scope"] = (
                self._durable_research_scope
            )
        request_id = canonical_hash({
            "sequence": self._request_sequence,
            "role": role,
            "generation": generation_number,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "metadata": effective_metadata,
        })
        request = ResearchRequest(
            request_id=request_id,
            role=role,
            generation_number=generation_number,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            context_json=context_json,
            response_contract=response_contract,
            response_schema=response_schema,
            evidence_record_ids=selected_ids,
            allowed_evidence_kinds=tuple(sorted(allowed)),
            metadata=MappingProxyType(effective_metadata),
        )

        if self.call_cache is not None:
            cached = self.call_cache.replay(
                request,
                provider_id=selected_provider.provider_id,
            )
            if cached is not None:
                provider_response, cached_audit = cached
                return self._invoke_attempt(
                    request,
                    response_type,
                    selected_provider,
                    validation_attempt=1,
                    provider_response=provider_response,
                    cached_audit=cached_audit,
                    response_validator=response_validator,
                    projection_manifest=projection_manifest,
                )

            terminal_failure_getter = getattr(
                self.call_cache, "terminal_failure", None
            )
            if callable(terminal_failure_getter):
                terminal_failure = terminal_failure_getter(
                    request,
                    provider_id=selected_provider.provider_id,
                )
                if terminal_failure is not None:
                    message = (
                        f"{role.value} has a durable terminal research rejection: "
                        f"{terminal_failure}"
                    )
                    if terminal_failure.startswith("SecretLeakageError:"):
                        raise SecretLeakageError(message)
                    raise TestLeakageError(message)

        prior_attempts = (
            self.call_cache.attempt_count(
                request, provider_id=selected_provider.provider_id
            )
            if self.call_cache is not None else 0
        )
        refused_getter = getattr(self.call_cache, "replay_repair_refused", None)

        def durable_refusal() -> tuple[ResearchProviderResponse, PromptAuditRecord] | None:
            if repair_validator is None or not callable(refused_getter) or not prior_attempts:
                return None
            return refused_getter(
                request, provider_id=selected_provider.provider_id, response_type=response_type,
            )
        if prior_attempts > self.maximum_response_attempts:
            raise ResearchResponseError(
                "durable research attempts exceed the configured response "
                "validation ceiling"
            )
        if prior_attempts == self.maximum_response_attempts:
            rejected_getter = getattr(self.call_cache, "replay_rejected_plan", None)
            if (
                role == ResearchRole.IMPLEMENTATION_PLANNER
                and response_type is PlannerOutput
                and response_validator is not None
                and callable(rejected_getter)
            ):
                rejected = rejected_getter(request, provider_id=selected_provider.provider_id)
                if rejected is not None:
                    response, audit = rejected
                    return self._invoke_attempt(
                        request, response_type, selected_provider,
                        validation_attempt=prior_attempts,
                        provider_response=response, cached_audit=audit,
                        response_validator=response_validator,
                        projection_manifest=projection_manifest,
                    )
            refused = durable_refusal()
            if refused is not None:
                response, audit = refused
                return self._invoke_attempt(
                    request, response_type, selected_provider,
                    validation_attempt=prior_attempts,
                    provider_response=response, cached_audit=audit,
                    response_validator=response_validator,
                    projection_manifest=projection_manifest,
                )
            raise ResearchResponseValidationError(
                f"{role.value} exhausted its durable response-validation "
                "attempts without a valid typed result"
            )

        refused_output: _ResponseT | None = None
        last_validation_error: ResearchResponseValidationError | None = None
        notify = getattr(selected_provider, "note_retry_reason", None)
        earlier = durable_refusal()
        if earlier is not None and callable(notify):
            # A restart lost the provider's memory of why the earlier answer
            # was refused; the audit still holds the controller's own words.
            reason = (earlier[1].validation_error or "").partition(": ")[2]
            if reason:
                notify(request, reason)
        for validation_attempt in range(
            prior_attempts + 1, self.maximum_response_attempts + 1
        ):
            attempt_validator = response_validator
            if repair_validator is not None and validation_attempt < self.maximum_response_attempts:
                attempt_validator = _validators_in_turn(response_validator, repair_validator)
            try:
                return self._invoke_attempt(
                    request,
                    response_type,
                    selected_provider,
                    validation_attempt=validation_attempt,
                    response_validator=attempt_validator,
                    projection_manifest=projection_manifest,
                )
            except ResearchResponseValidationError as exc:
                last_validation_error = exc
                if isinstance(exc, ResearchRepairValidationError) and exc.output is not None:
                    refused_output = exc.output  # type: ignore[assignment]
                    if callable(notify):
                        notify(request, str(exc))
                if validation_attempt == self.maximum_response_attempts:
                    if refused_output is not None:
                        # No later answer was valid. The refused one was valid
                        # in every respect but the correctable defect, so it
                        # proceeds as it would have without the check.
                        return refused_output
                    if earlier is not None:
                        # The refusal happened before a restart: the same
                        # answer, read back from the durable record.
                        response, audit = earlier
                        return self._invoke_attempt(
                            request, response_type, selected_provider,
                            validation_attempt=validation_attempt,
                            provider_response=response, cached_audit=audit,
                            response_validator=response_validator,
                            projection_manifest=projection_manifest,
                        )
                    raise
        assert last_validation_error is not None  # pragma: no cover - loop is non-empty
        raise last_validation_error  # pragma: no cover - defensive

    def _invoke_attempt(
        self,
        request: ResearchRequest,
        response_type: type[_ResponseT],
        selected_provider: ResearchProvider,
        *,
        validation_attempt: int,
        provider_response: ResearchProviderResponse | None = None,
        cached_audit: PromptAuditRecord | None = None,
        response_validator: Callable[[_ResponseT], None] | None = None,
        projection_manifest: Mapping[str, Any] | None = None,
    ) -> _ResponseT:
        """Execute, validate, and audit one independently budgeted response."""
        token_bound = None
        if cached_audit is None:
            token_bound = self._authorize_token_bound(selected_provider, request)
        if self.call_cache is not None and cached_audit is None:
            # A rejected preflight is not an attempt: persist an attempt
            # identity only after budget authority exists and immediately
            # before entering the provider transport boundary.
            accounted_begin = getattr(self.call_cache, "begin_accounted_attempt", None)
            if callable(accounted_begin):
                request_id = accounted_begin(
                    request, provider_id=selected_provider.provider_id,
                    authorized_token_bound=token_bound,
                    allocation_id=self._durable_research_allocation_id,
                )
            else:
                request_id = self.call_cache.begin_attempt(
                    request, provider_id=selected_provider.provider_id,
                )
            request = replace(request, request_id=request_id)
        elif cached_audit is None and validation_attempt > 1:
            request = replace(
                request,
                request_id=canonical_hash({
                    "logical_request_id": request.request_id,
                    "validation_attempt": validation_attempt,
                }),
            )

        started = cached_audit.started_at if cached_audit is not None else self.clock()
        parsed: _ResponseT | None = None
        validation_error: str | None = None
        failed_attempts: tuple[LLMFailureEvidence, ...] = ()
        response_sha = canonical_hash("")
        try:
            if provider_response is None:
                # Keep an uncertain transport charged even if a provider plugin
                # raises a retriable validation error before returning usage.
                # A completed response replaces this bound with exact usage.
                if token_bound is not None:
                    self._token_budget_consumed += token_bound
                provider_response = selected_provider.complete(request)
                if token_bound is not None:
                    self._token_budget_consumed -= token_bound
                self._consume_token_usage(provider_response.usage, token_bound)
            if not provider_response.provider_call_id.strip():
                raise ResearchProviderError(
                    f"provider {selected_provider.provider_id} returned no call identity"
                )
            raw_payload = provider_response.payload
            self._validate_raw_response_size(raw_payload)
            response_sha = canonical_hash(raw_payload)
            provider_secret = _find_secret_material({
                "payload": raw_payload,
                "provider_call_id": provider_response.provider_call_id,
                "model": provider_response.model,
                "metadata": provider_response.metadata or {},
                "usage": provider_response.usage or {},
            })
            if provider_secret is not None:
                raise SecretLeakageError(
                    f"{request.role.value} provider response contains credential material; "
                    f"location_sha256={canonical_hash(provider_secret)}"
                )
            decoded = self._decode_payload(raw_payload)
            decoded_secret = _find_secret_material(decoded)
            if decoded_secret is not None:
                raise SecretLeakageError(
                    f"{request.role.value} decoded provider response contains "
                    "credential material; "
                    f"location_sha256={canonical_hash(decoded_secret)}"
                )
            self._validate_decoded_response_envelope(decoded)
            _validate_invocation_collection_limits(
                decoded, request.response_schema
            )
            _validate_invocation_enums(decoded, request.response_schema)
            if request.role != ResearchRole.PROBLEM_COMPILER:
                self._guard_sensitive_mapping(
                    decoded, f"{request.role.value} provider response"
                )
                self._guard_semantic_test_measurements(
                    decoded, f"{request.role.value} provider response"
                )
            # The durable store intentionally has a broader credential firewall
            # than the prompt redactor. Reject its additional matches before a
            # typed object, pending cache entry or structural archive can exist.
            # This includes ambiguous prose that resembles an auth scheme. It
            # remains rejected, never silently edited into a scientific finding;
            # only the existing bounded, metered validation retry may replace it.
            # Explicit credential and test-leakage refusals retain precedence.
            if contains_high_confidence_credential({
                "response": decoded,
                "provider_call_id": provider_response.provider_call_id,
                "model": provider_response.model,
                "metadata": provider_response.metadata or {},
                "usage": provider_response.usage or {},
            }):
                raise ResearchResponseValidationError(
                    f"{request.role.value} response was rejected by the "
                    "credential persistence policy; no response content is reusable"
                )
            parsed = response_type.from_dict(decoded)
            if (
                cached_audit is not None
                and parsed.canonical_fingerprint
                != cached_audit.parsed_response_sha256
            ):
                raise ResearchResponseError(
                    "cached research response no longer matches its validated typed identity"
                )
            if response_validator is not None:
                response_validator(parsed)
            return parsed
        except (
            ResearchError,
            SchemaValidationError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            if isinstance(exc, ResearchProviderError):
                failed_attempts = exc.failed_attempts
            validation_error = _prompt_audit_validation_error(exc)
            public_diagnostic = f"{type(exc).__name__}: {exc}"
            safe_public_diagnostic = sanitize_persisted_diagnostic(
                public_diagnostic
            )
            if safe_public_diagnostic != public_diagnostic:
                # This also covers a provider plugin deliberately raising one
                # of the core leakage exception classes with raw sensitive
                # text.  Core-created leakage errors contain only locations or
                # digests and therefore remain their precise typed exception.
                raise ResearchProviderError(safe_public_diagnostic) from None
            if isinstance(exc, ResearchError):
                raise
            raise ResearchResponseValidationError(
                f"{request.role.value} returned invalid "
                f"{response_type.__name__}: {exc}"
            ) from exc
        except Exception as exc:
            # A provider is a plugin boundary and may raise transport-specific
            # exceptions outside the typed ResearchError hierarchy.  Record a
            # persistence-safe audit failure.  Preserve an ordinary exception,
            # but replace sensitive text with a safe public provider error and
            # suppress traceback display of its original context.
            if isinstance(exc, LLMAttemptLifecycleError):
                failed_attempts = exc.failed_attempts
            validation_error = _prompt_audit_validation_error(exc)
            public_diagnostic = f"{type(exc).__name__}: {exc}"
            safe_public_diagnostic = sanitize_persisted_diagnostic(
                public_diagnostic
            )
            if safe_public_diagnostic != public_diagnostic:
                raise ResearchProviderError(safe_public_diagnostic) from None
            raise
        finally:
            if cached_audit is not None:
                self.audit_records.append(cached_audit)
                self._replayed_audit_objects.add(id(cached_audit))
            else:
                completed = self.clock()
                provider_call_id = (
                    provider_response.provider_call_id if provider_response else ""
                )
                model = provider_response.model if provider_response else ""
                provider_call_id = _prompt_audit_safe_provider_value(
                    provider_call_id
                )
                model = _prompt_audit_safe_provider_value(model)
                provider_metadata = _prompt_audit_safe_provider_value(
                    provider_response.metadata or {} if provider_response else {}
                )
                assert isinstance(provider_call_id, str)
                assert isinstance(model, str)
                assert isinstance(provider_metadata, Mapping)
                provider_metadata = dict(provider_metadata)
                if failed_attempts:
                    # Observations are not settlement authority: retain the
                    # existing empty usage and full failed-request reservation.
                    if (type(failed_attempts) is tuple and len(failed_attempts) == 1
                            and type(failed_attempts[0]) is LLMFailureEvidence):
                        provider_metadata["failed_attempt_observations"] = (
                            _prompt_audit_safe_provider_value([failed_attempts[0].to_dict()])
                        )
                    else:
                        provider_metadata["failed_attempt_observations_rejected"] = True
                provider_metadata.update({
                    "discovery_authorized_token_bound": token_bound,
                    "discovery_validation_attempt": validation_attempt,
                    "discovery_maximum_response_attempts": (
                        self.maximum_response_attempts
                    ),
                })
                usage = _prompt_audit_safe_provider_value(
                    provider_response.usage or {} if provider_response else {}
                )
                assert isinstance(usage, Mapping)
                audit = PromptAuditRecord(
                    request_id=request.request_id,
                    role=request.role,
                    generation_number=request.generation_number,
                    provider_id=selected_provider.provider_id,
                    provider_call_id=provider_call_id,
                    model=model,
                    response_contract=request.response_contract,
                    exact_system_prompt=request.system_prompt,
                    exact_user_prompt=request.user_prompt,
                    exact_context_json=request.context_json,
                    context_sha256=canonical_hash(
                        json.loads(request.context_json)
                    ),
                    response_sha256=response_sha,
                    parsed_response_sha256=(
                        parsed.canonical_fingerprint if parsed else None
                    ),
                    evidence_record_ids=request.evidence_record_ids,
                    allowed_evidence_kinds=request.allowed_evidence_kinds,
                    provider_metadata=provider_metadata,
                    usage=usage,
                    started_at=started,
                    completed_at=completed,
                    validation_error=validation_error,
                    static_evidence_projection=projection_manifest or {},
                )
                self.audit_records.append(audit)
                if (
                    parsed is not None
                    and provider_response is not None
                    and self.call_cache is not None
                    and validation_error is None
                ):
                    self._pending_cache_records[id(parsed)] = (
                        request,
                        provider_response,
                        audit,
                        parsed,
                    )
                if self.audit_sink is not None:
                    self.audit_sink.record_prompt_audit(audit)
                if parsed is not None and provider_response is not None:
                    archive = getattr(self.call_cache, "record_structural_response", None)
                    if callable(archive):
                        archive(request, provider_response, audit, parsed)

    def _authorize_token_bound(
        self,
        provider: ResearchProvider,
        request: ResearchRequest,
    ) -> int | None:
        """Fail before transport if a request cannot fit the active reservation."""
        if self._token_budget_limit is None:
            return None
        request_limit_getter = getattr(provider, "maximum_request_tokens", None)
        if not callable(request_limit_getter):
            raise ResearchTokenBudgetError(
                f"provider {provider.provider_id} does not expose a transport-enforced "
                "maximum_request_tokens contract"
            )
        bound = request_limit_getter(request)
        if (
            isinstance(bound, bool)
            or not isinstance(bound, int)
            or bound < 0
        ):
            raise ResearchTokenBudgetError(
                f"provider {provider.provider_id} returned an invalid total-token limit"
            )
        remaining = self._token_budget_limit - self._token_budget_consumed
        if bound > remaining and self._token_budget_reservation_growth is not None:
            required_total = self._token_budget_consumed + bound
            authorized_total = self._token_budget_reservation_growth(required_total)
            if (isinstance(authorized_total, bool) or not isinstance(authorized_total, int)
                    or authorized_total < required_total):
                raise ResearchTokenBudgetError(
                    "research reservation growth did not authorize the complete next request"
                )
            self._token_budget_limit = authorized_total
            remaining = authorized_total - self._token_budget_consumed
        if bound > remaining:
            raise ResearchTokenBudgetError(
                "research request worst-case token bound exceeds the remaining "
                f"reservation ({bound} > {remaining})"
            )
        return bound

    def _consume_token_usage(
        self,
        usage: Mapping[str, int | float] | None,
        authorized_bound: int | None,
    ) -> None:
        """Charge exact valid usage or the full conservative request bound."""
        if authorized_bound is None:
            return
        measured = self._trusted_token_usage(usage)
        consumed = authorized_bound if measured is None else measured
        self._token_budget_consumed += consumed
        assert self._token_budget_limit is not None
        if consumed > authorized_bound or self._token_budget_consumed > self._token_budget_limit:
            raise ResearchTokenBudgetError(
                "provider-reported token usage exceeded the pre-authorized research bound"
            )

    @staticmethod
    def _decode_payload(payload: Mapping[str, Any] | str) -> Mapping[str, Any]:
        if isinstance(payload, Mapping):
            return payload
        if not isinstance(payload, str):
            raise TypeError("provider payload must be a JSON object or string")
        decoded = json.loads(payload)
        if not isinstance(decoded, Mapping):
            raise TypeError("provider JSON must contain exactly one object")
        return decoded

    @staticmethod
    def _validate_raw_response_size(payload: Mapping[str, Any] | str) -> None:
        serialized = payload if isinstance(payload, str) else canonical_json(payload)
        size = len(serialized.encode("utf-8"))
        if size > _STRUCTURED_RESPONSE_MAX_BYTES:
            raise ResearchResponseError(
                "provider response exceeded the Discovery structured-response "
                f"ceiling ({size} > {_STRUCTURED_RESPONSE_MAX_BYTES} bytes)"
            )

    @classmethod
    def _validate_decoded_response_envelope(
        cls, value: Any, *, path: str = "$", depth: int = 0
    ) -> None:
        if depth > 32:
            raise ResearchResponseError(
                f"provider response exceeded the maximum JSON depth at {path}"
            )
        if isinstance(value, str):
            if len(value) > _JSON_STRING_MAX_LENGTH:
                raise ResearchResponseError(
                    f"provider response string exceeded maxLength at {path}"
                )
            return
        if isinstance(value, Mapping):
            if len(value) > _JSON_OBJECT_MAX_PROPERTIES:
                raise ResearchResponseError(
                    f"provider response object exceeded maxProperties at {path}"
                )
            for key, child in value.items():
                if not isinstance(key, str):
                    raise ResearchResponseError(
                        f"provider response contained a non-string key at {path}"
                    )
                cls._validate_decoded_response_envelope(
                    child, path=f"{path}.{key}", depth=depth + 1
                )
            return
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            if len(value) > _JSON_ARRAY_MAX_ITEMS:
                raise ResearchResponseError(
                    f"provider response array exceeded maxItems at {path}"
                )
            for index, child in enumerate(value):
                cls._validate_decoded_response_envelope(
                    child, path=f"{path}[{index}]", depth=depth + 1
                )

    def _select_evidence(
        self,
        role: ResearchRole,
        evidence: Sequence[EvidenceRecord],
        *,
        problem: ProblemSpec | None = None,
    ) -> tuple[tuple[EvidenceRecord, ...], frozenset[str]]:
        allowed = self._allowlists[role]
        validate_evidence_provenance(evidence)
        holdout_tokens = _holdout_contract_tokens(problem) if problem is not None else ()
        selected: list[EvidenceRecord] = []
        seen: set[str] = set()
        for record in evidence:
            record_id = self._evidence_id(record)
            if record_id in seen:
                raise ResearchError(f"duplicate evidence record ID: {record_id}")
            seen.add(record_id)
            reason = self._test_evidence_reason(record, holdout_tokens=holdout_tokens)
            if reason:
                event = f"evidence {record_id}: {reason}"
                self.leakage_events.append(event)
                if self.leakage_policy == LeakagePolicy.REJECT:
                    raise TestLeakageError(event)
                if self._evidence_kind(record) in allowed:
                    selected.append(record.redacted())
                continue
            if self._evidence_kind(record) in allowed:
                selected.append(record)
        return tuple(selected), allowed

    @staticmethod
    def _evidence_id(record: EvidenceRecord) -> str:
        for name in ("evidence_id", "record_id"):
            value = getattr(record, name, None)
            if isinstance(value, str) and value:
                return value
        raise TypeError("EvidenceRecord requires evidence_id or record_id")

    @staticmethod
    def _evidence_kind(record: EvidenceRecord) -> str:
        value = getattr(record, "kind", getattr(record, "source_type", ""))
        return value.value if isinstance(value, Enum) else str(value)

    def _evidence_prompt_view(self, record: EvidenceRecord) -> Mapping[str, Any]:
        method = getattr(record, "prompt_view", None) or getattr(record, "to_prompt_dict", None)
        if method is not None:
            value = method()
        elif hasattr(record, "to_dict"):
            value = record.to_dict()
        else:
            raise TypeError("EvidenceRecord requires prompt_view() or to_dict()")
        if hasattr(value, "to_dict"):
            value = value.to_dict()
        if not isinstance(value, Mapping):
            raise TypeError("evidence prompt view must be an object")
        # Retrieval time is audit metadata, not scientific evidence.  Leaving
        # it in the prompt makes a byte-identical evidence record produce a
        # different request after a controller restart or in a fresh replay
        # workspace.  The complete timestamp remains in the durable
        # EvidenceRecord stored by the controller.
        result = copy.deepcopy(dict(value))
        result.pop("retrieved_at", None)
        if self._evidence_kind(record) == EvidenceKind.BASELINE_RESULT.value:
            finding = result.get("structured_finding")
            if isinstance(finding, dict):
                resources = finding.get("resource_usage")
                provenance = finding.get("resource_provenance")
                omitted: list[str] = []
                if isinstance(resources, dict) and isinstance(provenance, dict):
                    for name, source in tuple(provenance.items()):
                        if source == "controller_measured:monotonic_clock":
                            resources.pop(name, None)
                            provenance[name] = (
                                "volatile_controller_measurement_retained_in_ledger"
                            )
                            omitted.append(f"structured_finding.resource_usage.{name}")
                if omitted:
                    result["prompt_projection"] = {
                        "version": 1,
                        "omitted_volatile_fields": sorted(omitted),
                        "complete_values_retained_in_ledger": True,
                    }
                    # The immutable record hash correctly identifies the raw
                    # measurement in the ledger, but that identity is itself
                    # volatile when the omitted controller timing changes.
                    # Bind the prompt to the exact stable projection instead.
                    result.pop("content_hash", None)
                    result["content_hash"] = canonical_hash(result)
        return result

    def _test_evidence_reason(
        self,
        record: EvidenceRecord,
        *,
        holdout_tokens: Sequence[str] = (),
    ) -> str | None:
        if getattr(record, "selection_safe", True) is False:
            return "record is marked unsafe for selection"
        if getattr(record, "final_only", False):
            return "record is final-evaluation-only"
        visibility = getattr(record, "visibility", None)
        visibility_value = visibility.value if isinstance(visibility, Enum) else str(visibility or "")
        if visibility_value in {"test", "final_test", "final_only", "post_selection"}:
            return f"record visibility is {visibility_value}"
        purposes = getattr(record, "split_purposes", ()) or ()
        for purpose in purposes:
            if getattr(purpose, "is_test", False) or str(getattr(purpose, "value", purpose)) in {
                "test", "final_test",
            }:
                return "record is derived from a test split"
        try:
            view = self._evidence_prompt_view(record)
        except TypeError:
            return "record has no inspectable prompt view"
        contract_token_path = _find_contract_token(
            view,
            tuple(
                token for token in holdout_tokens
                if not _generic_holdout_scope_token(token)
            ),
        )
        if contract_token_path:
            return (
                "record contains a final-only dataset contract token at "
                f"{contract_token_path}"
            )
        # Evidence kinds have different provenance semantics. Public literature
        # may legitimately report a paper's test benchmark, whereas the same
        # shape in a user/task artifact is unsafe selection evidence. Keep the
        # exact current-contract token check above for every kind, then defer
        # generic structural heuristics to the evidence boundary.
        if contains_test_information(record):
            sensitive_path = _find_sensitive_key(view)
            suffix = f" {sensitive_path}" if sensitive_path else ""
            return f"record contains forbidden test-derived field{suffix}"
        return None

    def _base_role_context(
        self, role: ResearchRole, problem: ProblemSpec, adapter: TrainerAdapterSpec
    ) -> dict[str, Any]:
        if (self._optimization_policy is not None
                and self._optimization_policy.adapter_fingerprint != adapter.canonical_fingerprint):
            raise ResearchError("optimization policy is bound to a different trainer adapter")
        self._validate_pre_final_problem(problem)
        safe_problem = self._sanitized_problem(problem)
        safe_adapter = self._sanitized_adapter(adapter, problem)
        if role in {ResearchRole.SCIENTIFIC_CRITIC, ResearchRole.IMPLEMENTATION_PLANNER,
                    ResearchRole.NEXT_GENERATION_SYNTHESIZER}:
            problem_view = safe_problem
            adapter_view = safe_adapter
        else:
            problem_fields = _PROBLEM_FIELDS[role]
            adapter_fields = _ADAPTER_FIELDS[role]
            problem_view = {key: safe_problem[key] for key in problem_fields if key in safe_problem}
            adapter_view = {
                key: safe_adapter[key] for key in adapter_fields if key in safe_adapter
            }
        return {
            "problem_spec": problem_view,
            "trainer_adapter": adapter_view,
            **({"scientific_qualification": {
                "status": problem.scientific_qualification,
                "interpretation": "Engineering demonstration only; observations do not establish a clean scientific improvement.",
                "final_evaluation_permitted": False,
            }} if problem.scientific_qualification is not None else {}),
            "problem_spec_reference_id": self._problem_reference_id(problem),
            "trainer_adapter_reference_id": self._adapter_reference_id(adapter, problem),
        }

    @staticmethod
    def _sanitized_problem(problem: ProblemSpec) -> dict[str, Any]:
        result = project_input_origins(problem.to_dict())
        # Origin graphs are operator-only admission contracts, not research
        # evidence. Protected evaluation ancestors must never enter a prompt.
        holdout_tokens = _holdout_contract_tokens(problem)
        repository = result.get("repository")
        if isinstance(repository, dict):
            root = repository["source_root"]
            if Path(root).is_absolute() and ".." not in Path(root).parts:
                repository["source_root"] = source_evidence_location(
                    root, repository["revision"], forbidden_tokens=holdout_tokens,
                )
                base = result.get("base_configuration")
                if isinstance(base, str) and Path(base).is_absolute():
                    try:
                        relative = Path(base).relative_to(root).as_posix()
                    except ValueError:
                        pass  # External/untrusted paths keep the ordinary firewall.
                    else:
                        result["base_configuration"] = source_evidence_location(
                            root, repository["revision"], relative, forbidden_tokens=holdout_tokens,
                        )
        dataset = result.get("dataset")
        if isinstance(dataset, dict):
            dataset["splits"] = [
                split for split in dataset.get("splits", [])
                if split.get("purpose") not in {"test", "final_test"}
            ]
            # The aggregate dataset identity may itself incorporate a final
            # split fingerprint.  Replace it with an identity derived solely
            # from the visible split contracts rather than forwarding it.
            dataset["fingerprint"] = canonical_hash({
                "identity": dataset.get("identity"),
                "visible_splits": dataset["splits"],
            })
        policy = result.get("final_test_policy")
        if policy is not None:
            result["final_test_policy"] = {
                "configured": True,
                **({"enabled": False} if policy.get("disabled") is True else {}),
                "frozen_until_selection_sealed": policy.get("frozen_until_selection_sealed", True),
                "max_evaluations": policy.get("max_evaluations"),
                "split_names": [] if policy.get("disabled") is True else "[REDACTED_UNTIL_FINAL_SELECTION]",
            }
        return _redact_contract_tokens(result, holdout_tokens)

    @staticmethod
    def _sanitized_adapter(
        adapter: TrainerAdapterSpec, problem: ProblemSpec
    ) -> dict[str, Any]:
        result = adapter.to_dict()
        # Operator-only byte inventories are not research evidence or source authority.
        result.pop("remote_dataset_inputs", None)
        result.pop("shared_reference_inputs", None)
        result.pop("training_validation_inputs", None)
        declared_harness = result.pop("trusted_feasibility_harness", None)
        result.pop("trusted_fold_partitioner", None)
        # Describe the stock gate's route without exposing the operator-only
        # harness inventory or claiming its files or any candidate were checked.
        harness_configured = isinstance(declared_harness, dict) and bool(declared_harness)
        result["feasibility_execution_contract"] = {
            "configured": harness_configured,
            "route": (
                "operator_pinned_independent_harness"
                if harness_configured else "unconfigured"
            ),
            "execution_semantics": "stock_feasibility_gate_when_runtime_enabled",
            "scope": "baseline-and-candidate-sources",
            "recipe_smoke_used_for_admission": False,
            "measurement_status": "declaration_not_candidate_pass",
        }
        holdout_tokens = _holdout_contract_tokens(problem, adapter)
        if Path(adapter.source_root).is_absolute() and ".." not in Path(adapter.source_root).parts:
            result["source_root"] = source_evidence_location(
                adapter.source_root, adapter.source_revision, forbidden_tokens=holdout_tokens,
            )
        test_names: set[str] = set()
        if problem.dataset:
            test_names.update(split.name for split in problem.dataset.splits if split.purpose.is_test)
        if problem.final_test_policy:
            test_names.update(problem.final_test_policy.split_names)
        fingerprint_inputs = result.get("dataset_fingerprint_inputs")
        if isinstance(fingerprint_inputs, dict):
            result["dataset_fingerprint_inputs"] = {
                name: paths for name, paths in fingerprint_inputs.items()
                if name not in test_names
            }
        result = _redact_contract_tokens(result, holdout_tokens)
        sensitive_path = _find_sensitive_key(result)
        if sensitive_path:
            raise TestLeakageError(
                f"trainer adapter contains forbidden test-derived field {sensitive_path}"
            )
        return result

    def _packet_prompt_view(
        self,
        packet: ResearchEvidencePacket,
        problem: ProblemSpec,
        evidence: Sequence[EvidenceRecord],
    ) -> Mapping[str, Any]:
        """Project a packet onto a stable, selection-safe scientific view.

        The ledger retains exact timestamps, local checkpoint paths, and
        controller-monotonic wall time for accounting and audit.  Those values
        are execution-local identities rather than scientific observations;
        exposing them would make an otherwise identical replay miss its typed
        request fingerprint.  Checkpoint availability and all stable metrics,
        slices, curves, fidelity, and resource measurements remain visible.
        """
        result = packet.to_dict()
        safe_ids = self.selection_safe_evidence_ids(problem, evidence)
        result["evidence_record_ids"] = sorted(
            set(packet.evidence_record_ids) & safe_ids
        )
        for experiment in result.get("experiment_results", ()):
            if not isinstance(experiment, dict):
                continue
            experiment.pop("started_at", None)
            experiment.pop("completed_at", None)
            for name in ("checkpoint_best", "checkpoint_latest"):
                experiment[name] = {"available": bool(experiment.get(name))}
            provenance = experiment.get("resource_provenance")
            resources = experiment.get("resource_usage")
            if isinstance(provenance, dict) and isinstance(resources, dict):
                for name, source in tuple(provenance.items()):
                    if source == "controller_measured:monotonic_clock":
                        resources.pop(name, None)
                        provenance[name] = (
                            "volatile_controller_measurement_retained_in_ledger"
                        )
        # Per-recipe cost evidence aggregates the same controller-monotonic
        # wall times but has no field-level provenance of its own.  Preserve
        # every other cost dimension and make the omission explicit.
        for resources in result.get("cost_evidence", {}).values():
            if isinstance(resources, dict):
                resources.pop("wall_time_seconds", None)
        result["prompt_projection"] = {
            "version": 2,
            "omitted_volatile_fields": [
                "experiment_results.started_at",
                "experiment_results.completed_at",
                "experiment_results.checkpoint_best.local_path",
                "experiment_results.checkpoint_latest.local_path",
                "controller_measured.wall_time_seconds",
            ],
            "complete_values_retained_in_ledger": True,
        }
        return _redact_contract_tokens(result, _holdout_contract_tokens(problem))

    def _packet_reference_id(
        self,
        packet: ResearchEvidencePacket,
        problem: ProblemSpec,
        evidence: Sequence[EvidenceRecord],
    ) -> str:
        """Return the stable identity actually exposed to research roles."""
        return "research_evidence_packet:" + canonical_hash(
            self._packet_prompt_view(packet, problem, evidence)
        )

    @classmethod
    def _problem_reference_id(cls, problem: ProblemSpec) -> str:
        return problem_context_reference_id(problem)

    @classmethod
    def _adapter_reference_id(
        cls, adapter: TrainerAdapterSpec, problem: ProblemSpec
    ) -> str:
        return trainer_adapter_context_reference_id(adapter, problem)

    @staticmethod
    def _proposal_summary(proposal: ResearchProposal) -> Mapping[str, Any]:
        return {
            "proposal_id": proposal.proposal_id,
            "generation_number": proposal.generation_number,
            "title": proposal.title,
            "mechanism_category": proposal.mechanism_category,
            "hypothesis": proposal.hypothesis,
            "baseline_observation": proposal.baseline_observation,
            "exact_behavior_change": proposal.exact_behavior_change,
            "changed_surfaces": proposal.changed_surfaces,
            "implementation_kind": proposal.implementation_kind,
            "maturity_level": proposal.maturity_level,
            "checkpoint_shape_effect": proposal.checkpoint_shape_effect,
            "evidence_references": proposal.evidence_references,
            "status": proposal.status,
            "outcome": proposal.status.value,
            "rejection_reason": proposal.rejection_reason,
            "evidence_driven_difference": proposal.evidence_driven_difference,
            "content_hash": proposal.content_hash,
            "semantic_hash": proposal.semantic_hash,
            "resulting_operational_contract": proposal.resulting_operational_contract,
            # What the idea was for and what it predicted, so a later role can
            # see which directions were never tried and which predictions held.
            "research_intent": effective_research_intent(proposal.research_intent),
            "predicted_effect": proposal.predicted_effect,
            "expected_metric_or_slice_effect": proposal.expected_metric_or_slice_effect,
            "changed_choice": proposal.changed_choice,
            "variation_scope": proposal.variation_scope,
        }

    @staticmethod
    def _exploration_coverage(
        prior_proposals: Sequence[ResearchProposal],
        pending_proposals: Sequence[ResearchProposal] = (),
    ) -> Mapping[str, Any]:
        """Count the campaign's experiments by what they change and how the change applies.

        Each role chooses from its own speciality, so a whole kind of
        experiment can go untried without anyone deciding against it. The table
        shows the exploring roles what has been tried. It is built only from
        each proposal's own typed declaration and its status, in the order the
        ledger holds them; it recommends nothing and checks no declaration.

        ``prior_proposals`` are those of earlier waves (and earlier rounds of
        this one); ``pending_proposals`` are those made so far in the current
        wave. A kind counts as tried only through an experiment that was
        measured or is still pending: one that was rejected, cut or failed
        leaves it open.
        """
        measured_statuses = {ProposalStatus.SCREENED, ProposalStatus.PROMOTED}
        closed_statuses = {
            ProposalStatus.REJECTED, ProposalStatus.GATE_FAILED,
            ProposalStatus.EXPERIMENT_FAILED, ProposalStatus.ARCHIVED,
        }
        cells: dict[tuple[str, str], dict[str, int]] = {}
        # Proposals of one wave are counted before their ids are made unique,
        # so two roles may use one label for different experiments: the same
        # record is the one with the same label and the same content.
        seen: set[tuple[str, str]] = set()
        undeclared = 0
        for pending, group in ((False, prior_proposals), (True, pending_proposals)):
            for proposal in group:
                identity = (proposal.proposal_id, proposal.content_hash)
                if identity in seen:
                    continue
                seen.add(identity)
                if proposal.changed_choice is None or proposal.variation_scope is None:
                    undeclared += 1
                    continue
                if not pending and proposal.status in measured_statuses:
                    state = "measured"
                elif not pending and proposal.status in closed_statuses:
                    state = "not_run"
                else:
                    state = "pending"
                cell = cells.setdefault(
                    (proposal.changed_choice.value, proposal.variation_scope.value),
                    {"measured": 0, "pending": 0, "not_run": 0},
                )
                cell[state] += 1
        scopes = [item.value for item in VariationScope]
        choices = [item.value for item in SettledChoice]
        tried = {key for key, cell in cells.items() if cell["measured"] or cell["pending"]}
        return {
            "explanation": (
                "Experiments of this campaign, sorted by each proposal's own declaration of the "
                "settled choice it changes and of how the change applies. measured: screened or "
                "promoted, so a result exists. pending: proposed and not yet decided or run. "
                "not_run: rejected, cut, or failed without a usable result. The two lists name "
                "the scopes and the choices that have neither a measured nor a pending "
                "experiment. Declarations are the proposers' own and are not checked; "
                "experiments without one are only counted and may belong anywhere. The table "
                "states what has been tried, not what is worth trying."
            ),
            "counted": {
                choice: {
                    scope: dict(cells[(choice, scope)])
                    for scope in scopes if (choice, scope) in cells
                }
                for choice in choices if any((choice, scope) in cells for scope in scopes)
            },
            "scopes_without_measured_or_pending_experiment": [
                scope for scope in scopes if not any(key[1] == scope for key in tried)
            ],
            "choices_without_measured_or_pending_experiment": [
                choice for choice in choices
                if choice != SettledChoice.OTHER.value and not any(key[0] == choice for key in tried)
            ],
            "experiments_without_declaration": undeclared,
        }

    @staticmethod
    def _upstream_findings(
        role: ResearchRole, findings: Sequence[ResearchFinding]
    ) -> tuple[ResearchFinding, ...]:
        dependencies: dict[ResearchRole, frozenset[ResearchRole]] = {
            ResearchRole.MODEL_AND_ARCHITECTURE_RESEARCHER: frozenset({
                ResearchRole.BASELINE_DIAGNOSTICIAN,
                ResearchRole.DATA_AND_LABEL_DIAGNOSTICIAN,
                ResearchRole.METRIC_AND_LOSS_DIAGNOSTICIAN,
            }),
            ResearchRole.OPTIMIZATION_RESEARCHER: frozenset({
                ResearchRole.BASELINE_DIAGNOSTICIAN,
                ResearchRole.METRIC_AND_LOSS_DIAGNOSTICIAN,
            }),
            ResearchRole.TASK_SPECIALIST_RESEARCHER: frozenset({
                ResearchRole.BASELINE_DIAGNOSTICIAN,
                ResearchRole.DATA_AND_LABEL_DIAGNOSTICIAN,
                ResearchRole.METRIC_AND_LOSS_DIAGNOSTICIAN,
            }),
            ResearchRole.LITERATURE_AND_EVIDENCE_RESEARCHER: frozenset({
                ResearchRole.BASELINE_DIAGNOSTICIAN,
                ResearchRole.DATA_AND_LABEL_DIAGNOSTICIAN,
                ResearchRole.METRIC_AND_LOSS_DIAGNOSTICIAN,
            }),
            ResearchRole.SYSTEMS_AND_DEPLOYMENT_RESEARCHER: frozenset({
                ResearchRole.BASELINE_DIAGNOSTICIAN,
            }),
            # Diagnoses tell the explorer what is already explained, so it can
            # spend its capacity on what nobody has measured.
            ResearchRole.EXPLORATORY_RESEARCHER: frozenset({
                ResearchRole.BASELINE_DIAGNOSTICIAN,
                ResearchRole.DATA_AND_LABEL_DIAGNOSTICIAN,
                ResearchRole.METRIC_AND_LOSS_DIAGNOSTICIAN,
            }),
        }
        permitted = dependencies.get(role, frozenset())
        return tuple(finding for finding in findings if finding.role in permitted)

    def _known_reference_ids(
        self,
        evidence: Sequence[EvidenceRecord],
        problem: ProblemSpec,
        adapter: TrainerAdapterSpec,
        findings: Sequence[ResearchFinding],
        packet: ResearchEvidencePacket | None,
        *,
        packet_evidence: Sequence[EvidenceRecord] | None = None,
    ) -> frozenset[str]:
        result = {
            self._problem_reference_id(problem),
            self._adapter_reference_id(adapter, problem),
            *(finding.finding_id for finding in findings),
        }
        safe_evidence_ids = self.selection_safe_evidence_ids(problem, evidence)
        result.update(safe_evidence_ids)
        if packet is not None:
            result.add(f"research_evidence_packet:{packet.canonical_fingerprint}")
            packet_corpus = evidence if packet_evidence is None else packet_evidence
            result.add(self._packet_reference_id(packet, problem, packet_corpus))
            result.update(set(packet.evidence_record_ids) & safe_evidence_ids)
            result.update(packet.proposal_ids)
            result.update(record.record_id for record in packet.expectation_ledger)
        return frozenset(result)

    def selection_safe_evidence_ids(
        self,
        problem: ProblemSpec,
        evidence: Sequence[EvidenceRecord],
    ) -> frozenset[str]:
        """Return evidence IDs that are genuinely visible before final selection."""
        validate_evidence_provenance(evidence)
        holdout_tokens = _holdout_contract_tokens(problem)
        return frozenset(
            self._evidence_id(record)
            for record in evidence
            if self._test_evidence_reason(
                record, holdout_tokens=holdout_tokens
            ) is None
        )

    def _exact_source_texts(
        self,
        evidence: Sequence[EvidenceRecord],
        source_evidence_ids: frozenset[str],
    ) -> dict[str, str]:
        """Map each source file whose evidence record carries its exact bytes to that text."""
        sources: dict[str, str] = {}
        for record in evidence:
            attestation = record.source_attestation
            if attestation is None or self._evidence_id(record) not in source_evidence_ids:
                continue
            text = record.excerpt or ""
            if hashlib.sha256(text.encode("utf-8")).hexdigest() == attestation.blob_sha256:
                sources[attestation.relative_path] = text
        return sources

    # Characters of derived file text one request may carry for all its parents.
    PARENT_SOURCE_TEXT_BUDGET = 200_000

    @classmethod
    def _source_after_changes(
        cls,
        parent_operations: Sequence[Sequence[SourcePatchOperation]],
        sources: Mapping[str, str],
    ) -> list[list[dict[str, str]]]:
        """State, per parent, the digest and text of each file after that parent's changes.

        A refinement carries its parent's source changes and may add one more
        to the same file. That further change applies to the parent's result,
        which no evidence record holds, so the controller derives it here from
        the supplied file and the parent's own changes. The digest is always
        stated. The text is stated once per distinct result and within one
        budget for the whole request, in the order the parents are listed, so
        the same parents always produce the same views.
        """
        remaining = cls.PARENT_SOURCE_TEXT_BUDGET
        listed: set[str] = set()
        views: list[list[dict[str, str]]] = []
        for operations in parent_operations:
            try:
                texts = patched_source_texts(operations, sources)
            except PatchCheckUnavailable as exc:
                # Leaving the text out would change the request, and with it
                # the identity a resumed campaign replays its answers by.
                raise ResearchError(
                    "the text of a parent recipe's changed files could not be derived because "
                    "the patch check could not run; resume the campaign to build this request again"
                ) from exc
            entries: list[dict[str, str]] = []
            for path, text in sorted(texts.items()):
                digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
                entry = {"relative_path": path, "sha256": digest}
                if digest in listed:
                    entry["text_omitted"] = "identical to the text listed earlier under this sha256"
                elif len(text) > remaining:
                    entry["text_omitted"] = (
                        "too long to list; it is the supplied file with this parent's source "
                        "changes applied in order"
                    )
                else:
                    entry["text"] = text
                    remaining -= len(text)
                    listed.add(digest)
                entries.append(entry)
            views.append(entries)
        return views

    def _source_patch_repair_validator(
        self,
        evidence: Sequence[EvidenceRecord],
        source_evidence_ids: frozenset[str],
        *,
        inherited_changes: frozenset[str] = frozenset(),
        extension_points: Sequence[Any] = (),
        parent_by_id: Mapping[str, ParentRecipeEvidence] | None = None,
        adapter: TrainerAdapterSpec | None = None,
        problem_spec: ProblemSpec | None = None,
        coverage_adapter: TrainerAdapterSpec | None = None,
    ) -> Callable[[InvestigationOutput], None] | None:
        """Return a check that proposed diffs apply to the source the role was shown.

        Only files whose authenticated evidence record carries their exact
        bytes are checked. A diff that does not apply is reported to the role
        with the reason, so it can correct the diff and answer again.
        ``inherited_changes`` holds the canonical form of every source change
        of the parents a proposal may carry: the role must repeat those
        exactly, so it is never asked to alter one. ``extension_points`` are
        the operator's recipe parameter namespaces: a proposal that adds a
        parameter under one must declare every surface the operator binds to
        it, or the compiler refuses the recipe after critique and planning.
        With ``parent_by_id`` and ``adapter``, a proposal with one parent that
        does not carry that parent exactly is told what to copy; without this
        it is rejected before critique with no chance to answer again.
        With ``problem_spec`` and ``coverage_adapter``, a proposal whose cited
        source records do not cover what it changes is told which records to
        add: the feasibility gate holds the same rule (``evidence_coverage``)
        and would refuse the recipe after critique, planning and compilation.
        """
        sources = self._exact_source_texts(evidence, source_evidence_ids)
        check_coverage = problem_spec is not None and coverage_adapter is not None
        if (not sources and not extension_points and parent_by_id is None
                and not check_coverage):
            return None
        supplied_sources = tuple(
            record for record in evidence
            if record.source_attestation is not None
            and self._evidence_id(record) in source_evidence_ids
        )
        coverage_state: dict[str, Any] = {}

        def coverage_tools() -> tuple[Any, dict[str, list[str]], dict[str, str]] | None:
            """The authenticated adapter, the supplied records per surface, and per file."""
            if "tools" not in coverage_state:
                tools = None
                try:
                    source_adapter = CommandTrainerAdapter(coverage_adapter)
                    by_path = {
                        record.source_attestation.relative_path: self._evidence_id(record)
                        for record in supplied_sources
                    }
                    on_surface: dict[str, list[str]] = {}
                    for file_path, surfaces in source_adapter.source_surface_bindings(by_path).items():
                        for surface in surfaces:
                            on_surface.setdefault(_normal_surface(surface), []).append(by_path[file_path])
                    tools = (
                        source_adapter,
                        {name: sorted(ids) for name, ids in on_surface.items()},
                        by_path,
                    )
                except (AdapterError, OSError, RuntimeError, TypeError, ValueError):
                    # The gate remains the authority; nothing can be said here.
                    tools = None
                coverage_state["tools"] = tools
            return coverage_state["tools"]

        def validate(output: InvestigationOutput) -> None:
            # A recipe carries every source change from the supplied text to its
            # final text, its single parent's changes included. A composition
            # of two parents is assembled by the compiler and is not checked.
            problems = [
                f"proposal {position + 1} of {len(output.proposals)}, {problem.describe()}"
                for position, proposal in enumerate(output.proposals)
                if len(proposal.parent_recipe_ids) <= 1
                for problem in source_patch_problems(proposal.source_changes, sources)
            ]
            for position, proposal in enumerate(output.proposals):
                consumers = {
                    path for declaration in proposal.recipe_parameter_extensions
                    for path in declaration.consumer_files
                }
                for index, change in enumerate(proposal.source_changes):
                    if change.relative_path not in consumers or change.expected_sha256 is not None:
                        continue
                    if canonical_json(change) in inherited_changes:
                        # The parent's change cannot be given a digest now, and
                        # a consumer's changes must all state one.
                        problems.append(
                            f"proposal {position + 1} of {len(output.proposals)}, source change "
                            f"{index + 1}: this change is carried from a parent recipe and states "
                            "no expected_sha256, so the file it changes cannot consume a recipe "
                            "parameter in this proposal; consume the parameter in another file, "
                            "or make the further change with fixed settings and no new parameter"
                        )
                    else:
                        # Without it the proposal is rejected before critique.
                        problems.append(
                            f"proposal {position + 1} of {len(output.proposals)}, source change "
                            f"{index + 1}: expected_sha256 is required on a change to a file "
                            "that consumes a recipe parameter; set it to the SHA-256 of the "
                            "file text the change applies to (for the first change to a file, "
                            "the blob_sha256 attested on that file's evidence record; for a "
                            "change placed after a parent recipe's change to the same file, "
                            "the sha256 listed for that file under source_after_changes in "
                            "that parent's view)"
                        )
            if parent_by_id is not None and adapter is not None:
                for position, proposal in enumerate(output.proposals):
                    if (len(proposal.parent_recipe_ids) != 1
                            or proposal.parent_recipe_ids[0] not in parent_by_id):
                        # A composition is assembled by the compiler; a parent the
                        # role was not shown has no view to copy from.
                        continue
                    try:
                        self._validate_proposal_parent_behavior(proposal, parent_by_id, adapter)
                    except ResearchProposalContractError as exc:
                        problems.append(
                            f"proposal {position + 1} of {len(output.proposals)}: "
                            + parent_preservation_advice(str(exc))
                        )
            for position, proposal in enumerate(output.proposals):
                bound: set[str] = set()
                for declaration in proposal.recipe_parameter_extensions:
                    namespace = declaration.parameter.name.rpartition(".")[0]
                    for point in extension_points:
                        if point.namespace == namespace:
                            bound.update(point.changed_surfaces)
                declared = {_normal_surface(item) for item in proposal.changed_surfaces}
                missing = sorted(
                    surface for surface in bound
                    if not any(
                        _normal_surface(surface) == item
                        or _normal_surface(surface).startswith(item + "/")
                        for item in declared
                    )
                )
                if missing:
                    # The surface names are the operator's own declarations.
                    problems.append(
                        f"proposal {position + 1} of {len(output.proposals)}: changed_surfaces must "
                        "list every surface the operator binds to the recipe parameter namespace "
                        "the proposal uses, whether or not the patch changes each of them; add "
                        + ", ".join(missing)
                    )
            tools = coverage_tools() if check_coverage else None
            if tools is not None:
                source_adapter, on_surface, record_of_path = tools
                # Only what this prompt carried can be cited: a record the role
                # was not shown is refused when it is cited, so naming one
                # would spend the role's answers on a correction it cannot make.
                shown = validate.visible_evidence_ids
                visible = None if shown is None else frozenset(shown)

                def citable(record_id: str) -> bool:
                    return visible is None or record_id in visible

                for position, proposal in enumerate(output.proposals):
                    if int(proposal.maturity_level) < 1:
                        continue
                    label = f"proposal {position + 1} of {len(output.proposals)}: "
                    references = set(proposal.evidence_references)
                    cited = tuple(
                        record for record in supplied_sources
                        if self._evidence_id(record) in references
                    )
                    if not cited:
                        if any(citable(self._evidence_id(record)) for record in supplied_sources):
                            problems.append(
                                label + "evidence_references cites no repository source record; a "
                                "proposal that changes source or a setting that is not publicly "
                                "searchable must cite the source record of every file it changes"
                            )
                        continue
                    outcome = source_evidence_coverage(source_adapter, problem_spec, proposal, cited)
                    if outcome.uncited_patch_targets:
                        correctable = sum(
                            1 for target in outcome.uncited_patch_targets
                            if target in record_of_path and citable(record_of_path[target])
                        )
                        if correctable:
                            problems.append(
                                label + f"{correctable} file(s) changed by source_changes have no "
                                "repository source record in evidence_references; add the source "
                                "record of each changed file"
                            )
                    elif outcome.uncovered_surfaces:
                        # The rule's own test of whether a record's surface
                        # covers a required one. Surface names are the
                        # operator's declarations and record identifiers the
                        # controller's own.
                        coverable: dict[str, list[str]] = {}
                        for surface in outcome.uncovered_surfaces:
                            records = sorted({
                                record_id
                                for name, record_ids in on_surface.items()
                                if (name == surface or name.startswith(surface + "/")
                                    or surface.startswith(name + "/"))
                                for record_id in record_ids
                                if citable(record_id)
                            })
                            if records:
                                coverable[surface] = records
                        if len(coverable) != len(outcome.uncovered_surfaces):
                            # Some surface has no record the role was shown:
                            # the answer cannot be made to pass, so asking for
                            # part of the correction would only spend an
                            # answer. The gate decides.
                            continue
                        problems.append(
                            label + "evidence_references must include a repository source record "
                            "on every surface the proposal's settings are bound to (the surfaces "
                            "of its recipe parameter namespace and of each setting it changes that "
                            "is not publicly searchable), whether or not the patch changes that "
                            "surface; no cited record is on: "
                            + ", ".join(coverable)
                            + "; records you were shown on them: "
                            + "; ".join(
                                f"{surface}: " + ", ".join(records[:3])
                                for surface, records in coverable.items()
                            )
                        )
            if problems:
                # Controller-authored words only: no identifier, path or tool
                # output from the response is repeated.
                problems.sort(key=_problem_position)
                listed: list[str] = []
                for problem in problems:
                    if sum(len(item) + 2 for item in listed) + len(problem) > 2200:
                        break
                    listed.append(problem)
                listed = listed or [problems[0][:2200]]
                omitted = len(problems) - len(listed)
                raise ResearchRepairValidationError(
                    "the answer has defects that can be corrected; correct them and return the "
                    "complete response again: " + "; ".join(listed)
                    + (f"; and {omitted} further defect(s) not listed here" if omitted else ""),
                    output=output,
                )

        # Set by the call that uses this check to the records its prompt
        # carried; None means every supplied record was shown.
        validate.visible_evidence_ids = None  # type: ignore[attr-defined]
        return validate

    def _source_evidence_ids(
        self,
        evidence: Sequence[EvidenceRecord],
        problem: ProblemSpec,
        adapter: TrainerAdapterSpec,
    ) -> frozenset[str]:
        safe_ids = self.selection_safe_evidence_ids(problem, evidence)
        candidates = tuple(
            record for record in evidence
            if (
                self._evidence_id(record) in safe_ids
                and self._evidence_kind(record)
                == EvidenceKind.REPOSITORY_SOURCE.value
                and record.source_attestation is not None
            )
        )
        if not candidates:
            return frozenset()
        try:
            source_adapter = CommandTrainerAdapter(adapter)
            return authenticated_source_evidence_ids(candidates, source_adapter)
        except (AdapterError, OSError, RuntimeError, ValueError) as exc:
            raise ResearchResponseError(
                f"repository source evidence failed adapter authentication: {exc}"
            ) from exc

    def _effective_maximum_maturity(
        self,
        problem: ProblemSpec,
        evidence: Sequence[EvidenceRecord],
        adapter: TrainerAdapterSpec,
        *,
        source_evidence_ids: frozenset[str] | None = None,
    ) -> int:
        """Cap research at public config when source implementation proof is absent."""
        configured = int(problem.maximum_maturity_level)
        authenticated = (
            source_evidence_ids
            if source_evidence_ids is not None
            else self._source_evidence_ids(evidence, problem, adapter)
        )
        return (
            configured
            if authenticated
            else min(configured, 0)
        )

    @staticmethod
    def _implicit_context_ids(
        context: Mapping[str, Any], evidence: Sequence[EvidenceRecord]
    ) -> set[str]:
        result = {
            value for key, value in context.items()
            if key.endswith("_reference_id") and isinstance(value, str)
        }
        for record in evidence:
            # Redaction notices remain visible for audit but contain no
            # evidence. Never advertise an opaque replacement as a citation
            # authority: semantic validation correctly knows only safe source
            # records, not the removed record or its replacement handle.
            if (record.location == "redacted://final-holdout"
                    and record.structured_finding == {"redacted": True}):
                continue
            value = getattr(record, "evidence_id", getattr(record, "record_id", None))
            if value:
                result.add(value)
        packet = context.get("research_evidence_packet")
        if isinstance(packet, Mapping):
            result.add(f"research_evidence_packet:{canonical_hash(packet)}")
            result.update(packet.get("evidence_record_ids", ()))
            result.update(packet.get("proposal_ids", ()))
            # A prediction-versus-measurement record is citable on its own, so
            # a follow-up can name exactly the result it is about.
            result.update(
                record["record_id"] for record in packet.get("expectation_ledger", ())
                if isinstance(record, Mapping) and isinstance(record.get("record_id"), str)
            )
        for field_name in ("upstream_findings", "research_findings"):
            for finding in context.get(field_name, ()):
                if isinstance(finding, Mapping) and finding.get("finding_id"):
                    result.add(finding["finding_id"])
        analysis = context.get("result_analysis")
        if isinstance(analysis, Mapping):
            for finding in analysis.get("findings", ()):
                if isinstance(finding, Mapping) and finding.get("finding_id"):
                    result.add(finding["finding_id"])
        return result

    @staticmethod
    def _proposal_relevant_findings(
        proposals: Sequence[ResearchProposal], findings: Sequence[ResearchFinding],
    ) -> tuple[ResearchFinding, ...]:
        """Route only accepted proposals' validated finding dependency closure."""
        references = set(ResearchEngine._context_evidence_references(
            [proposal.to_dict() for proposal in proposals]
        ))
        selected: set[str] = set()
        while True:
            newly_relevant = [finding for finding in findings
                              if finding.finding_id in references and finding.finding_id not in selected]
            if not newly_relevant:
                break
            for finding in newly_relevant:
                selected.add(finding.finding_id)
                references.update(finding.evidence_references)
        return tuple(finding for finding in findings if finding.finding_id in selected)

    @staticmethod
    def _validate_role_output(
        output: StrictSchema, role: ResearchRole, generation_number: int
    ) -> None:
        if getattr(output, "role", None) != role:
            raise ResearchResponseError(
                f"role response mismatch: expected {role.value}, got {getattr(output, 'role', None)}"
            )
        if getattr(output, "generation_number", None) != generation_number:
            raise ResearchResponseError(
                f"generation response mismatch: expected {generation_number}, "
                f"got {getattr(output, 'generation_number', None)}"
            )

    def _validate_prompt_visible_references(
        self,
        output: InvestigationOutput | ResultAnalysisOutput,
        role: ResearchRole,
        generation_number: int,
    ) -> None:
        """Reject citations absent from the exact audited context for this call."""
        if not self.audit_records:
            raise ResearchResponseError(
                f"{role.value} has no exact prompt audit for citation validation"
            )
        audit = self.audit_records[-1]
        if audit.role != role or audit.generation_number != generation_number:
            raise ResearchResponseError(
                f"{role.value} prompt audit does not match its typed response"
            )
        try:
            context = json.loads(audit.exact_context_json)
        except (json.JSONDecodeError, TypeError) as exc:  # pragma: no cover - schema defense.
            raise ResearchResponseError(
                f"{role.value} exact prompt context is not valid JSON"
            ) from exc
        visible = context.get("context_reference_ids")
        if not isinstance(visible, list) or any(
            not isinstance(item, str) for item in visible
        ):
            raise ResearchResponseError(
                f"{role.value} exact prompt context lacks typed reference IDs"
            )
        allowed = set(visible)
        if self.static_evidence_projection is not None:
            maximum = context.get("maximum_maturity_level", 0)
            source_ids = set(context.get("visible_source_evidence_ids", ()))
            for proposal in getattr(output, "proposals", ()):
                if int(proposal.maturity_level) > maximum:
                    raise ResearchResponseError("proposal exceeds its role-local visible-source maturity")
                if int(proposal.maturity_level) > 0 and not source_ids.intersection(proposal.evidence_references):
                    raise ResearchResponseError("proposal lacks role-local authenticated source evidence")
        for item in (
            *getattr(output, "findings", ()),
            *getattr(output, "proposals", ()),
            *getattr(output, "hypotheses", ()),
            *getattr(output, "hypothesis_resolutions", ()),
            *((output.composition_abstention,) if isinstance(output, InvestigationOutput)
              and output.composition_abstention is not None else ()),
        ):
            unknown = set(item.evidence_references) - allowed
            if unknown:
                identity = getattr(
                    item, "finding_id", getattr(item, "proposal_id", "response")
                )
                raise ResearchResponseError(
                    f"{role.value} output {identity} cites evidence not visible "
                    f"in its exact prompt: {sorted(unknown)}"
                )

    def _validate_findings(
        self,
        findings: Sequence[ResearchFinding],
        role: ResearchRole,
        generation_number: int,
        evidence: Sequence[EvidenceRecord],
        problem: ProblemSpec,
        adapter: TrainerAdapterSpec,
        packet: ResearchEvidencePacket | None = None,
        *,
        upstream_findings: Sequence[ResearchFinding] = (),
        packet_evidence: Sequence[EvidenceRecord] | None = None,
    ) -> None:
        # Only controller-supplied, previously validated findings are citation
        # authorities. Never add this response's own findings to its authority.
        # Exact prompt visibility is checked separately before this method.
        # IDs are local to an output. References are separately restricted to
        # the exact prompt's previously authenticated authorities, so reusing an
        # upstream label cannot change what a citation means. Cross-call ID
        # collisions are reconciled only after semantic validation succeeds.
        ids: set[str] = set()
        known = self._known_reference_ids(
            evidence, problem, adapter, upstream_findings, packet,
            packet_evidence=packet_evidence,
        )
        for finding in findings:
            if finding.role != role or finding.generation_number != generation_number:
                raise ResearchResponseError(f"finding {finding.finding_id} has wrong role or generation")
            if finding.finding_id in ids:
                raise ResearchResponseError(f"duplicate finding ID {finding.finding_id}")
            ids.add(finding.finding_id)
            unknown = set(finding.evidence_references) - known
            if unknown:
                raise ResearchResponseError(
                    f"finding {finding.finding_id} cites unknown evidence: {sorted(unknown)}"
                )

    def _reconcile_finding_identities(
        self,
        findings: Sequence[ResearchFinding],
        existing: Sequence[ResearchFinding],
    ) -> tuple[tuple[ResearchFinding, ...], tuple[FindingLedgerOrigin, ...]]:
        """Namespace only new colliding IDs without changing claims or citations.

        Every reference has already passed exact prompt visibility validation;
        none can refer to this response's newly invented findings. Consequently
        existing/context IDs keep their original authorities, even when the
        model reused one as a local finding label. Raw cache/audit records remain
        untouched and the origin map authenticates the identity-only projection.
        """
        audit = self.audit_records[-1]
        context = json.loads(audit.exact_context_json)
        occupied = {item.finding_id for item in existing}
        occupied.update(context["context_reference_ids"])
        resolved = []
        origins = []
        for index, finding in enumerate(findings):
            candidate = finding
            if finding.finding_id in occupied:
                salt = 0
                while True:
                    identity = canonical_hash({
                        "record_hash": finding.canonical_fingerprint,
                        "context_sha256": audit.context_sha256,
                        "index": index, "salt": salt,
                    })
                    resolved_id = f"finding-{identity}"
                    if resolved_id not in occupied:
                        break
                    salt += 1
                candidate = replace(finding, finding_id=resolved_id)
                origins.append(FindingLedgerOrigin(
                    resolved_finding_id=resolved_id,
                    original_finding_id=finding.finding_id,
                    original_record_hash=finding.canonical_fingerprint,
                    request_id=audit.request_id,
                ))
            occupied.add(candidate.finding_id)
            resolved.append(candidate)
        return tuple(resolved), tuple(origins)

    @staticmethod
    def _proposal_resource_bases(
        proposals: Sequence[ResearchProposal],
        adapter: TrainerAdapterSpec,
        parent_recipe_evidence: Sequence[ParentRecipeEvidence],
    ) -> Mapping[str, ResourceProfile]:
        """Match the compiler's root or authoritative-parent resource base."""
        parents = {item.recipe_id: item for item in parent_recipe_evidence}
        result: dict[str, ResourceProfile] = {}
        for proposal in proposals:
            missing = set(proposal.parent_recipe_ids) - parents.keys()
            if missing:
                raise ResearchResponseError(
                    f"proposal {proposal.proposal_id} lacks authoritative resource profiles "
                    f"for parent recipes: {sorted(missing)}"
                )
            result[proposal.proposal_id] = (
                combine_resource_profiles(
                    parents[identity].resource_profile for identity in proposal.parent_recipe_ids
                )
                if proposal.parent_recipe_ids else adapter.default_resource_profile
            )
        return result

    @classmethod
    def _partition_rejected_plans(
        cls,
        output: PlannerOutput,
        proposals: Sequence[ResearchProposal],
        adapter: TrainerAdapterSpec,
        generation_number: int,
        *,
        resource_bases: Mapping[str, ResourceProfile] | None = None,
    ) -> tuple[list[ResearchProposal], list[ResearchProposal], tuple[ExperimentPlan, ...]]:
        """Keep only independently valid plans from the final rejected response.

        Never edit a plan, reduce its costs, combine attempts, or grant an
        unknown proposal authority. The original response remains a rejected
        structural archive; its valid subset is rechecked here and later by
        the deterministic recipe compiler.
        """
        try:
            cls._validate_role_output(output, ResearchRole.IMPLEMENTATION_PLANNER, generation_number)
        except ResearchResponseError as exc:
            return [], [
                _reject_proposal(item, f"implementation planner: {exc}") for item in proposals
            ], ()
        by_proposal: dict[str, list[ExperimentPlan]] = {}
        plan_id_counts: dict[str, int] = {}
        for plan in output.plans:
            by_proposal.setdefault(plan.proposal_id, []).append(plan)
            plan_id_counts[plan.plan_id] = plan_id_counts.get(plan.plan_id, 0) + 1
        accepted, rejected, plans = [], [], []
        for proposal in proposals:
            matches = by_proposal.get(proposal.proposal_id, ())
            if len(matches) != 1:
                rejected.append(_reject_proposal(
                    proposal, "implementation planner: expected exactly one matching plan; "
                    f"received {len(matches)}",
                ))
                continue
            plan = matches[0]
            if plan_id_counts[plan.plan_id] != 1:
                rejected.append(_reject_proposal(
                    proposal, "implementation planner: duplicate plan_id",
                ))
                continue
            try:
                cls._validate_plans((plan,), (proposal,), adapter, resource_bases=resource_bases)
            except (ResearchResponseError, SchemaValidationError) as exc:
                rejected.append(_reject_proposal(proposal, f"implementation planner: {exc}"))
            else:
                accepted.append(proposal)
                plans.append(plan)
        return accepted, rejected, tuple(plans)

    @staticmethod
    def _validate_plans(
        plans: Sequence[ExperimentPlan],
        proposals: Sequence[ResearchProposal],
        adapter: TrainerAdapterSpec,
        *,
        resource_bases: Mapping[str, ResourceProfile] | None = None,
    ) -> None:
        by_proposal = {proposal.proposal_id: proposal for proposal in proposals}
        if len(by_proposal) != len(proposals):
            raise ResearchResponseError("accepted proposal IDs are not unique")
        plan_ids = [plan.proposal_id for plan in plans]
        if len(plan_ids) != len(set(plan_ids)) or set(plan_ids) != set(by_proposal):
            raise ResearchResponseError("implementation plans must cover every accepted proposal once")
        if len({plan.plan_id for plan in plans}) != len(plans):
            raise ResearchResponseError("implementation plan IDs must be unique")
        for plan in plans:
            proposal = by_proposal[plan.proposal_id]
            if not proposal.proposed_search_space or not plan.recipe_search_space:
                raise ResearchResponseError(NON_BASELINE_SEARCH_SPACE_REQUIRED)
            expected_equal = (
                ("base_source_revision", plan.base_source_revision, adapter.source_revision),
                ("maturity_level", plan.maturity_level, proposal.maturity_level),
                ("implementation_kind", plan.implementation_kind, proposal.implementation_kind),
                ("configuration_mutations", plan.configuration_mutations, proposal.configuration_changes),
                ("source_patch_operations", plan.source_patch_operations, proposal.source_changes),
                ("new_source_files", plan.new_source_files, proposal.new_files),
                ("dependency_changes", plan.dependency_changes, proposal.dependency_changes),
                ("test_additions", plan.test_additions, proposal.test_additions),
                ("recipe_search_space", plan.recipe_search_space, proposal.proposed_search_space),
                ("recipe_parameter_extensions", plan.recipe_parameter_extensions, proposal.recipe_parameter_extensions),
                ("search_parameter_overrides", plan.search_parameter_overrides,
                 proposal.search_parameter_overrides),
                ("changed_surfaces", plan.changed_surfaces, proposal.changed_surfaces),
                (
                    "checkpoint_shape_effect",
                    plan.checkpoint_shape_effect,
                    proposal.checkpoint_shape_effect,
                ),
                ("parent_recipe_ids", plan.parent_recipe_ids, proposal.parent_recipe_ids),
                (
                    "resulting_operational_contract",
                    plan.resulting_operational_contract,
                    proposal.resulting_operational_contract,
                ),
            )
            for name, actual, expected in expected_equal:
                if canonical_json(actual) != canonical_json(expected):
                    raise ResearchResponseError(
                        f"plan {plan.plan_id} broadened or changed proposal field {name}"
                    )
            try:
                if plan.recipe_parameter_extensions:
                    resolve_recipe_parameter_extensions(CommandTrainerAdapter(adapter), plan)
            except (ValueError, AdapterError) as exc:
                raise ResearchResponseError("plan recipe-local parameter authority: " + str(exc)) from exc
            # Proposal estimates are total recipe costs.  The implementation
            # plan may describe only a non-negative delta, but it cannot make a
            # cost disclosed to the independent critic disappear.  Compilation
            # repeats this check against its effective resource base. Production
            # research supplies the same authoritative parent aggregation; the
            # legacy standalone validator defaults to the adapter baseline.
            if resource_bases is None:
                base = adapter.default_resource_profile
            else:
                if proposal.proposal_id not in resource_bases:
                    raise ResearchResponseError(
                        f"plan {plan.plan_id} lacks an authoritative resource base"
                    )
                base = resource_bases[proposal.proposal_id]
            projected = base.plus(plan.expected_resource_changes)
            shortfalls = resource_requirement_shortfalls(
                projected,
                proposal.total_estimated_resource_requirements,
            )
            if shortfalls:
                raise ResearchResponseError(
                    f"plan {plan.plan_id} expected_resource_changes understates "
                    "proposal total resource estimate for field(s): "
                    + ", ".join(sorted(shortfalls))
                    + "; declared bounds=" + canonical_json(shortfalls)
                )

    @staticmethod
    def _validate_category_shape(
        proposal: ResearchProposal, category: GenerationCategory
    ) -> None:
        if category == GenerationCategory.COMPOSE_COMPLEMENTARY_WINNERS:
            if proposal.implementation_kind != ImplementationKind.COMPOSITION_OF_RECIPES:
                raise ResearchProposalContractError("composition allocation returned a non-composition proposal")
            if len(proposal.parent_recipe_ids) < 2:
                raise ResearchProposalContractError("composition proposal requires at least two parent recipes")
        elif category == GenerationCategory.REFINE_SUCCESSFUL_MECHANISMS:
            if len(proposal.parent_recipe_ids) != 1:
                raise ResearchProposalContractError(
                    "refinement proposal requires exactly one parent recipe"
                )
        elif category == GenerationCategory.FOLLOW_UP_UNEXPECTED_RESULTS:
            # Pursuing a surprising recipe may refine it; a control or a
            # repeat stands alone. Combining recipes belongs to composition.
            if len(proposal.parent_recipe_ids) > 1:
                raise ResearchProposalContractError(
                    "follow-up proposal may have at most one parent recipe"
                )
        elif proposal.parent_recipe_ids:
            raise ResearchProposalContractError(
                f"{category.value} proposals cannot claim parent recipe lineage"
            )

    def _validate_proposal_category_contract(
        self,
        proposal: ResearchProposal,
        category: GenerationCategory,
        parent_by_id: Mapping[str, ParentRecipeEvidence],
        adapter: TrainerAdapterSpec,
        authoritative_parent_sets: Mapping[frozenset[str], CompositionCandidate],
        used_composition_parent_sets: set[frozenset[str]],
    ) -> None:
        """Reject local lineage errors without changing trusted parent authority."""
        self._validate_category_shape(proposal, category)
        self._validate_proposal_parent_behavior(proposal, parent_by_id, adapter)
        if proposal.implementation_kind != ImplementationKind.COMPOSITION_OF_RECIPES:
            return
        if category != GenerationCategory.COMPOSE_COMPLEMENTARY_WINNERS:
            raise ResearchProposalContractError(
                f"proposal {proposal.proposal_id} returned a composition outside "
                "the composition allocation"
            )
        parent_set = frozenset(proposal.parent_recipe_ids)
        if parent_set not in authoritative_parent_sets:
            raise ResearchProposalContractError(
                f"composition proposal {proposal.proposal_id} substituted an "
                "unauthorized parent set"
            )
        if parent_set in used_composition_parent_sets:
            raise ResearchProposalContractError(
                "composition synthesizer reused one authoritative parent set "
                "for multiple proposals"
            )
        used_composition_parent_sets.add(parent_set)

    @staticmethod
    def _validate_parent_recipe_evidence(
        records: Sequence[ParentRecipeEvidence],
        *,
        packet: ResearchEvidencePacket,
        adapter: TrainerAdapterSpec,
        generation_number: int,
    ) -> tuple[ParentRecipeEvidence, ...]:
        """Bind trusted parent implementation views to measured packet facts."""
        if len(records) > _JSON_ARRAY_MAX_ITEMS:
            raise ResearchResponseError(
                "authoritative parent recipe evidence exceeds the typed context limit"
            )
        packet_experiments = {
            result.experiment_id: result
            for result in packet.experiment_results
        }
        seen: set[str] = set()
        validated: list[ParentRecipeEvidence] = []
        for record in records:
            if not isinstance(record, ParentRecipeEvidence):
                raise ResearchResponseError(
                    "authoritative parent recipes must be typed ParentRecipeEvidence"
                )
            if record.recipe_id in seen:
                raise ResearchResponseError(
                    f"duplicate authoritative parent recipe {record.recipe_id!r}"
                )
            seen.add(record.recipe_id)
            proposal = record.proposal
            plan = record.experiment_plan
            if proposal.generation_number >= generation_number:
                raise ResearchResponseError(
                    f"parent recipe {record.recipe_id!r} is not from a prior generation"
                )
            if proposal.proposal_id not in packet.proposal_ids:
                raise ResearchResponseError(
                    f"parent recipe {record.recipe_id!r} is absent from the evidence packet"
                )
            packet_metrics = packet.overall_metrics.get(record.recipe_id)
            if packet_metrics is None or canonical_json(packet_metrics) != canonical_json(
                record.measured_metrics
            ):
                raise ResearchResponseError(
                    f"parent recipe {record.recipe_id!r} metrics disagree with the evidence packet"
                )
            if plan.base_source_revision != adapter.source_revision:
                raise ResearchResponseError(
                    f"parent recipe {record.recipe_id!r} plan has the wrong source revision"
                )
            for experiment_id in record.faithful_experiment_ids:
                result = packet_experiments.get(experiment_id)
                if (
                    result is None
                    or result.recipe_id != record.recipe_id
                    or not result.faithful
                    or result.status.value != "completed"
                    or result.split_purpose.is_test
                ):
                    raise ResearchResponseError(
                        f"parent recipe {record.recipe_id!r} cites invalid faithful "
                        f"experiment {experiment_id!r}"
                    )
            validated.append(record)
        return tuple(sorted(validated, key=lambda item: item.recipe_id))

    @staticmethod
    def _parent_recipe_prompt_view(
        record: ParentRecipeEvidence,
    ) -> Mapping[str, Any]:
        """Expose exact parent behavior without mutable workspace paths."""
        return {
            "recipe_id": record.recipe_id,
            "recipe_content_hash": record.recipe_content_hash,
            "proposal": record.proposal.to_dict(),
            "experiment_plan": record.experiment_plan.to_dict(),
            "search_parameter_hashes": {
                parameter.name: canonical_hash(parameter)
                for parameter in record.experiment_plan.recipe_search_space
            },
            "measured_metrics": dict(record.measured_metrics),
            "faithful_experiment_ids": record.faithful_experiment_ids,
            "resource_profile": record.resource_profile.to_dict(),
            "view_fingerprint": record.canonical_fingerprint,
        }

    @staticmethod
    def _validate_proposal_parent_behavior(
        proposal: ResearchProposal,
        parent_by_id: Mapping[str, ParentRecipeEvidence],
        adapter: TrainerAdapterSpec,
    ) -> None:
        """Require a derived hypothesis to carry every concrete parent behavior."""
        if not proposal.parent_recipe_ids:
            return
        missing_parents = sorted(set(proposal.parent_recipe_ids) - set(parent_by_id))
        if missing_parents:
            raise ResearchProposalContractError(
                f"proposal {proposal.proposal_id} names unauthorized parent recipes: "
                + ", ".join(missing_parents)
            )
        parent_mutations: dict[tuple[str, ...], tuple[str, str]] = {}
        for parent_id in proposal.parent_recipe_ids:
            for mutation in parent_by_id[parent_id].experiment_plan.configuration_mutations:
                fingerprint = canonical_json(mutation)
                prior = parent_mutations.get(tuple(mutation.path))
                if prior is not None and prior[0] != fingerprint:
                    raise ResearchProposalContractError(
                        f"proposal {proposal.proposal_id} has conflicting parent "
                        f"configuration mutations for {'.'.join(mutation.path)!r}: "
                        f"{prior[1]!r} and {parent_id!r}"
                    )
                # Identical operations from multiple parents have one
                # authoritative semantic identity and need appear only once in
                # the derived proposal.
                parent_mutations[tuple(mutation.path)] = (fingerprint, parent_id)

        shape_rank = {
            CheckpointShapeEffect.PRESERVES: 0,
            CheckpointShapeEffect.CHANGES: 1,
            CheckpointShapeEffect.UNKNOWN: 2,
        }
        child_contract = (
            proposal.resulting_operational_contract
            if proposal.resulting_operational_contract is not None
            else adapter.operational_contract
        )

        def normalized_tokens(values: Sequence[str]) -> set[str]:
            return {" ".join(value.strip().casefold().split()) for value in values}

        operation_fields = (
            ("configuration_changes", "configuration_mutations"),
            ("source_changes", "source_patch_operations"),
            ("new_files", "new_source_files"),
            ("dependency_changes", "dependency_changes"),
            ("test_additions", "test_additions"),
            ("recipe_parameter_extensions", "recipe_parameter_extensions"),
        )
        try:
            validate_inherited_search_space(
                {
                    parent_id: parent_by_id[parent_id].experiment_plan.recipe_search_space
                    for parent_id in proposal.parent_recipe_ids
                },
                proposal.proposed_search_space,
                proposal.search_parameter_overrides,
            )
        except ValueError as exc:
            raise ResearchProposalContractError(str(exc)) from exc
        for parent_id in proposal.parent_recipe_ids:
            parent = parent_by_id[parent_id]
            if int(proposal.maturity_level) < int(parent.experiment_plan.maturity_level):
                raise ResearchProposalContractError(
                    f"proposal {proposal.proposal_id} lowers parent {parent_id!r} maturity"
                )
            parent_shape = max(
                (
                    parent.proposal.checkpoint_shape_effect,
                    parent.experiment_plan.checkpoint_shape_effect,
                ),
                key=shape_rank.__getitem__,
            )
            if shape_rank[proposal.checkpoint_shape_effect] < shape_rank[parent_shape]:
                raise ResearchProposalContractError(
                    f"proposal {proposal.proposal_id} understates parent {parent_id!r} "
                    f"checkpoint shape effect ({proposal.checkpoint_shape_effect.value} "
                    f"< {parent_shape.value})"
                )
            missing_compatibility = sorted(
                set(parent.proposal.compatibility_tags)
                - set(proposal.compatibility_tags)
            )
            missing_incompatibility = sorted(
                set(parent.proposal.incompatibility_tags)
                - set(proposal.incompatibility_tags)
            )
            if missing_compatibility or missing_incompatibility:
                raise ResearchProposalContractError(
                    f"proposal {proposal.proposal_id} omits parent {parent_id!r} "
                    "compatibility metadata: "
                    f"compatibility_tags={missing_compatibility}, "
                    f"incompatibility_tags={missing_incompatibility}"
                )
            parent_contract = (
                parent.experiment_plan.resulting_operational_contract
                if parent.experiment_plan.resulting_operational_contract is not None
                else adapter.operational_contract
            )
            for contract_field in (
                "solution_properties",
                "training_behaviors",
                "deployment_properties",
                "deployment_impacts",
            ):
                missing_tokens = sorted(
                    normalized_tokens(getattr(parent_contract, contract_field))
                    - normalized_tokens(getattr(child_contract, contract_field))
                )
                if missing_tokens:
                    raise ResearchProposalContractError(
                        f"proposal {proposal.proposal_id} omits {contract_field} "
                        f"from parent {parent_id!r}: {missing_tokens}"
                    )
            parent_deployment_impact = " ".join(
                parent.proposal.deployment_impact.strip().casefold().split()
            )
            child_deployment_impact = " ".join(
                proposal.deployment_impact.strip().casefold().split()
            )
            if parent_deployment_impact not in child_deployment_impact:
                raise ResearchProposalContractError(
                    f"proposal {proposal.proposal_id} omits deployment impact "
                    f"from parent {parent_id!r}"
                )
            for proposal_field, plan_field in operation_fields:
                child_items = {
                    canonical_json(item)
                    for item in getattr(proposal, proposal_field)
                }
                missing = [
                    canonical_json(item)
                    for item in getattr(parent.experiment_plan, plan_field)
                    if canonical_json(item) not in child_items
                ]
                if missing:
                    raise ResearchProposalContractError(
                        f"proposal {proposal.proposal_id} omits {proposal_field} "
                        f"from parent {parent_id!r}: {missing}"
                    )
            missing_surfaces = sorted(
                set(parent.experiment_plan.changed_surfaces)
                - set(proposal.changed_surfaces)
            )
            if missing_surfaces:
                raise ResearchProposalContractError(
                    f"proposal {proposal.proposal_id} omits changed surfaces from "
                    f"parent {parent_id!r}: {missing_surfaces}"
                )

    @staticmethod
    def _validate_composition_candidates(
        candidates: Sequence[CompositionCandidate],
    ) -> tuple[CompositionCandidate, ...]:
        """Authenticate and deduplicate controller-owned composition choices."""
        if len(candidates) > _JSON_ARRAY_MAX_ITEMS:
            raise ResearchResponseError(
                "authoritative composition candidate set exceeds the typed context limit"
            )
        seen_ids: set[str] = set()
        seen_parent_sets: set[frozenset[str]] = set()
        validated: list[CompositionCandidate] = []
        for candidate in candidates:
            if not isinstance(candidate, CompositionCandidate):
                raise ResearchResponseError(
                    "authoritative composition candidates must be typed graph results"
                )
            parents = tuple(candidate.parent_recipe_ids)
            parent_set = frozenset(parents)
            if len(parents) < 2 or len(parent_set) != len(parents):
                raise ResearchResponseError(
                    f"composition candidate {candidate.composition_id!r} must contain "
                    "at least two distinct parents"
                )
            payload = {
                "parents": tuple(sorted(parents)),
                "surfaces": sorted(set(candidate.changed_surfaces)),
                "tags": sorted(set(candidate.compatibility_tags)),
                "resource_profile": candidate.combined_resource_profile,
                "rationale": candidate.rationale,
            }
            expected_hash = canonical_hash(payload)
            if candidate.content_hash != expected_hash:
                raise ResearchResponseError(
                    f"composition candidate {candidate.composition_id!r} has an invalid "
                    "content hash"
                )
            if candidate.composition_id != f"composition-{expected_hash[:16]}":
                raise ResearchResponseError(
                    "composition candidate ID is not bound to its immutable content"
                )
            if candidate.composition_id in seen_ids or parent_set in seen_parent_sets:
                raise ResearchResponseError(
                    "authoritative composition candidates contain a duplicate identity "
                    "or parent set"
                )
            seen_ids.add(candidate.composition_id)
            seen_parent_sets.add(parent_set)
            validated.append(candidate)
        return tuple(validated)

    @staticmethod
    def _composition_candidate_prompt_view(
        candidate: CompositionCandidate,
    ) -> Mapping[str, Any]:
        """Expose only scientific and resource facts, never recipe filesystem paths."""
        return {
            "composition_id": candidate.composition_id,
            "parent_recipe_ids": candidate.parent_recipe_ids,
            "changed_surfaces": candidate.changed_surfaces,
            "compatibility_tags": candidate.compatibility_tags,
            "combined_resource_profile": candidate.combined_resource_profile.to_dict(),
            "rationale": candidate.rationale,
            "content_hash": candidate.content_hash,
        }

    @staticmethod
    def _validate_problem_test_separation(problem: ProblemSpec) -> None:
        blockers = [
            blocker for blocker in problem.execution_blockers()
            if "test" in blocker.casefold() and (
                "exposes" in blocker.casefold() or "test-labelled" in blocker.casefold()
            )
        ]
        if blockers:
            raise TestLeakageError("; ".join(blockers))
        if problem.known_baseline and problem.dataset:
            purposes = {split.name: split.purpose for split in problem.dataset.splits}
            bad = [
                name for name in problem.known_baseline.split_names
                if name in purposes and purposes[name].is_test
            ]
            if bad:
                raise TestLeakageError(f"known baseline includes frozen test splits: {sorted(bad)}")

    @classmethod
    def _validate_pre_final_problem(cls, problem: ProblemSpec) -> None:
        """Reject structured or prose holdout measurements before any LLM call."""
        origin_blockers = problem.input_origin_blockers()
        if origin_blockers:
            raise TestLeakageError("; ".join(origin_blockers))
        cls._validate_problem_test_separation(problem)
        # The typed final split contract is required for access control but is
        # not itself selection evidence. Scan the exact same pre-final
        # projection sent to the model so arbitrary content elsewhere remains
        # fail-closed without rejecting typed contract identities.
        payload = cls._sanitized_problem(problem)
        cls._guard_sensitive_mapping(payload, "ProblemSpec")
        cls._guard_semantic_test_measurements(payload, "ProblemSpec")
        cls._validate_problem_statement(problem.task_description)

    @classmethod
    def _validate_compiler_statement(cls, statement: str) -> None:
        """Keep raw policy instructions distinct from typed task-description evidence."""
        if origin_text_is_ambiguous(statement, statement=True):
            raise TestLeakageError("input provenance: problem statement requests held-out-derived construction")
        cls._guard_semantic_test_measurements(statement, "problem_statement")
        if contains_final_scoped_artifact_reference(statement):
            raise TestLeakageError("problem_statement contains a final-only artifact reference")

    @staticmethod
    def _validate_problem_statement(statement: str) -> None:
        """Reuse the statement firewall without importing the context resolver eagerly."""
        from .context_gate_evidence import (
            ContextEvidenceAuthorityError, validate_problem_statement_text_evidence,
        )
        try:
            validate_problem_statement_text_evidence(statement)
        except ContextEvidenceAuthorityError as exc:
            raise TestLeakageError("problem statement is not eligible for pre-final research") from exc

    @staticmethod
    def _validate_evidence_packet(packet: ResearchEvidencePacket, problem: ProblemSpec) -> None:
        test_names: set[str] = set()
        if problem.dataset:
            test_names.update(split.name for split in problem.dataset.splits if split.purpose.is_test)
        if problem.final_test_policy:
            test_names.update(problem.final_test_policy.split_names)
        bad_results = sorted({
            result.split_name for result in packet.experiment_results
            if result.split_name in test_names or result.split_purpose.is_test
        })
        if bad_results:
            raise TestLeakageError(
                f"research evidence packet contains test-split results: {bad_results}"
            )
        sensitive_path = _find_sensitive_key(packet.to_dict())
        if sensitive_path:
            raise TestLeakageError(
                f"research evidence packet contains forbidden field {sensitive_path}"
            )

    @staticmethod
    def _guard_sensitive_mapping(value: Mapping[str, Any], location: str) -> None:
        path = _find_sensitive_key(value)
        if path:
            raise TestLeakageError(
                f"{location} contains forbidden test-derived field {path}",
                rule=_LeakageDiagnosticRule.STRUCTURED_TEST_FIELD,
                diagnostic_path=path,
            )

    @staticmethod
    def _guard_semantic_test_measurements(value: Any, location: str) -> None:
        path = _find_semantic_test_measurement(value)
        if path:
            raise TestLeakageError(
                f"{location} contains a test/holdout measurement in free-form value {path}",
                rule=_LeakageDiagnosticRule.SEMANTIC_TEST_MEASUREMENT,
                diagnostic_path=path,
            )


def _safe_leakage_diagnostic_path(path: Any) -> str | None:
    """Retain structural locations without copying arbitrary provider keys.

    The vocabulary comes solely from core typed response declarations, including
    their nested schemas. Dynamic metric names, quoted keys, key-text markers,
    overlong paths, and indices outside the response collection cap are omitted.
    This does not inspect, sanitize, or accept the rejected response itself.
    """
    if not isinstance(path, str) or len(path) > 512:
        return None
    if re.fullmatch(r"\$(?:\.[A-Za-z_][A-Za-z0-9_]{0,63}|\[[0-9]{1,2}\]){1,16}", path) is None:
        return None
    if any(int(index) >= _JSON_ARRAY_MAX_ITEMS for index in re.findall(r"\[([0-9]+)\]", path)):
        return None
    names: set[str] = set()
    visited: set[type[StrictSchema]] = set()
    pending: list[Any] = [
        ProblemCompilerOutput, InvestigationOutput, CriticOutput,
        PlannerOutput, ResultAnalysisOutput,
    ]
    while pending:
        annotation = pending.pop()
        if isinstance(annotation, type) and issubclass(annotation, StrictSchema):
            if annotation in visited:
                continue
            visited.add(annotation)
            names.update(item.name for item in fields(annotation))
            pending.extend(get_type_hints(annotation).values())
        else:
            pending.extend(get_args(annotation))
    if any(name not in names for name in re.findall(r"\.([A-Za-z_][A-Za-z0-9_]*)", path)):
        return None
    rendered = f"schema_path={path}"
    if contains_pre_final_test_measurement(rendered) or contains_high_confidence_credential(rendered):
        return None
    return path


def deduplicate_and_validate_proposals(
    proposals: Sequence[ResearchProposal],
    *,
    prior_proposals: Sequence[ResearchProposal] = (),
    generation_number: int,
    maximum_maturity_level: int,
    known_evidence_references: frozenset[str],
    source_evidence_references: frozenset[str] = frozenset(),
    proposal_rejection_reasons: Mapping[tuple[str, str], str] | None = None,
    require_declared_intent: bool = False,
    expectation_record_ids: frozenset[str] = frozenset(),
) -> tuple[list[ResearchProposal], list[ResearchProposal]]:
    """Deterministically reject vague, unsupported, repeated, or unsafe ideas.

    With ``require_declared_intent`` every new proposal must state why it is
    worth running and register a typed prediction before it runs; without the
    prediction its result could never be recognized as unexpected.
    ``expectation_record_ids`` are the prediction-versus-measurement records a
    follow-up may cite.
    """
    viable: list[ResearchProposal] = []
    rejected: list[ResearchProposal] = []
    seen_ids = {item.proposal_id for item in prior_proposals}
    content_by_hash: dict[str, ResearchProposal] = {
        _proposal_content_signature(item): item for item in prior_proposals
    }
    semantic_by_hash: dict[str, ResearchProposal] = {
        item.semantic_hash: item for item in prior_proposals
    }
    current_id_counts: dict[str, int] = {}
    for proposal in proposals:
        current_id_counts[proposal.proposal_id] = current_id_counts.get(proposal.proposal_id, 0) + 1
    processed_current_ids: set[str] = set()
    for proposal in proposals:
        local_reason = (proposal_rejection_reasons or {}).get(
            (proposal.proposal_id, proposal.content_hash)
        )
        if proposal.proposal_id in processed_current_ids:
            # Reconciliation restores every ambiguous raw slot. Retain a
            # distinct local reason now so it cannot be replaced there by only
            # the generic duplicate-ID outcome.
            if local_reason is not None:
                rejected.append(_reject_proposal(
                    proposal, f"proposal_id {proposal.proposal_id} appeared multiple times "
                    f"in one response wave; {local_reason}",
                ))
            continue
        processed_current_ids.add(proposal.proposal_id)
        reason: str | None = None
        if current_id_counts[proposal.proposal_id] > 1:
            reason = f"proposal_id {proposal.proposal_id} appeared multiple times in one response wave"
        elif proposal.proposal_id in seen_ids:
            reason = f"duplicate proposal_id {proposal.proposal_id}"
        elif proposal.generation_number != generation_number:
            reason = (
                f"proposal generation {proposal.generation_number} does not match "
                f"current generation {generation_number}"
            )
        elif proposal.status != ProposalStatus.PROPOSED:
            reason = f"new proposal arrived with non-proposed status {proposal.status.value}"
        elif not proposal.proposed_search_space:
            reason = NON_BASELINE_SEARCH_SPACE_REQUIRED
        elif int(proposal.maturity_level) > maximum_maturity_level:
            reason = (
                f"maturity level {int(proposal.maturity_level)} exceeds permitted "
                f"level {maximum_maturity_level}"
            )
        else:
            unknown = set(proposal.evidence_references) - known_evidence_references
            if unknown:
                reason = f"unknown evidence reference(s): {sorted(unknown)}"
        if local_reason is not None:
            reason = f"{reason}; {local_reason}" if reason else local_reason
        if reason is None and require_declared_intent:
            reason = undeclared_intent_reason(proposal, expectation_record_ids)
        if reason is None:
            reason = vague_proposal_reason(proposal)
        if reason is None and int(proposal.maturity_level) >= 1:
            if not set(proposal.evidence_references) & source_evidence_references:
                reason = (
                    "level 1+ implementation claim lacks cited repository-source "
                    "evidence with revision/license/reuse provenance"
                )

        content_signature = _proposal_content_signature(proposal)
        duplicate = content_by_hash.get(content_signature) or semantic_by_hash.get(proposal.semantic_hash)
        if reason is None and duplicate is not None:
            if not _is_evidence_driven_retry(proposal, duplicate):
                duplicate_kind = "content" if content_signature in content_by_hash else "semantic"
                reason = f"{duplicate_kind} duplicate of {duplicate.proposal_id}"

        if reason is not None:
            rejected.append(_reject_proposal(proposal, reason))
            seen_ids.add(proposal.proposal_id)
            continue
        viable.append(proposal)
        seen_ids.add(proposal.proposal_id)
        content_by_hash[content_signature] = proposal
        semantic_by_hash[proposal.semantic_hash] = proposal
    return viable, rejected


def _deduplicate_rejected_refill_behavior(
    proposals: Sequence[ResearchProposal], prior: Sequence[ResearchProposal],
    *, generation_number: int,
) -> tuple[list[ResearchProposal], list[ResearchProposal]]:
    """Do not spend refill capacity relabeling a rejected configuration.

    Only identical config operations or proved simple-config equivalence are
    used, never prose similarity or guessed code equivalence. Relabeling tags
    cannot make identical config operations a new intervention. This restriction does not
    alter historical evidence-driven retry semantics. Earlier outcomes remain
    immutable and their exact rejection reason accompanies the new negative.
    """
    previous_rejections = tuple(item for item in prior
                                if item.generation_number == generation_number
                                and item.status == ProposalStatus.REJECTED)

    def config_operations(item: ResearchProposal) -> str | None:
        if item.implementation_kind not in {
            ImplementationKind.CONFIG_ONLY, ImplementationKind.EXISTING_BUT_UNEXPOSED_CAPABILITY,
        } or any((item.source_changes, item.new_files, item.dependency_changes,
                  item.test_additions, item.parent_recipe_ids)):
            return None
        return canonical_hash({
            "configuration_changes": item.configuration_changes,
            "proposed_search_space": item.proposed_search_space,
            "search_parameter_overrides": item.search_parameter_overrides,
        })

    kept, rejected = [], []
    for proposal in proposals:
        operations = config_operations(proposal)
        duplicate = next((item for item in previous_rejections
                          if (operations is not None and operations == config_operations(item))
                          or configuration_behavior_equivalent(proposal, item)), None)
        if duplicate is None:
            kept.append(proposal)
        else:
            rejected.append(_reject_proposal(
                proposal, f"replenishment configuration behavior duplicate of rejected "
                f"{duplicate.proposal_id}; prior rejection: {duplicate.rejection_reason}",
            ))
    return kept, rejected


def _deduplicate_configuration_behavior(
    accepted: Sequence[ResearchProposal], prior: Sequence[ResearchProposal],
) -> tuple[list[ResearchProposal], list[ResearchProposal]]:
    """Keep critic-approved behavior once; preserve every rejected hypothesis.

    Run after independent critique so an invalid broad proposal cannot suppress a
    valid narrower one. Historical scientific rejections do not occupy this slot.
    """
    seen = [item for item in prior if item.status != ProposalStatus.REJECTED]
    kept, rejected = [], []
    for proposal in accepted:
        duplicate = next((item for item in seen if configuration_behavior_equivalent(proposal, item)
                          and not _is_evidence_driven_retry(proposal, item)), None)
        if duplicate is not None:
            rejected.append(_reject_proposal(
                proposal, f"configuration behavior duplicate of {duplicate.proposal_id}; "
                "contained search support requires an evidence-driven later-generation difference",
            ))
        else:
            kept.append(proposal)
            seen.append(proposal)
    return kept, rejected


def undeclared_intent_reason(
    proposal: ResearchProposal, expectation_record_ids: frozenset[str] = frozenset(),
) -> str | None:
    """Return why a proposal's declared purpose or prediction is unusable.

    These are checks on the declaration, never on scientific merit: the intent
    and a typed prediction with a stated basis must be present, and a follow-up
    must name a measured record whose result really left its predicted
    interval. Whether the predicted interval is reasonable is for independent
    critique; its width is recorded as given, and it buys nothing: a result is
    judged against the baseline and measured noise as well as the interval.
    """
    if proposal.research_intent is None:
        return "proposal declares no research_intent"
    prediction = proposal.predicted_effect
    if prediction is None:
        return "proposal registers no typed predicted_effect for the primary metric"
    if len(_normalize_text(prediction.basis)) < 20:
        return "predicted_effect.basis is too vague to judge the prediction"
    if (proposal.research_intent == ResearchIntent.FOLLOW_UP_UNEXPECTED_RESULT
            and not set(proposal.evidence_references) & expectation_record_ids):
        return (
            "follow_up_unexpected_result cites no record of the prior evidence packet whose "
            "measured result left its predicted interval"
        )
    return None


# What to tell a role whose refinement does not carry its parent recipe
# exactly. Keyed by a phrase of the engine's own contract error; the advice is
# fixed text, so nothing a model wrote is repeated to a model.
_PARENT_PRESERVATION_ADVICE = (
    ("omits recipe_parameter_extensions",
     "recipe_parameter_extensions must repeat every extension of the parent recipe exactly as "
     "the parent's view lists it, domain and default included; to search a narrower range of an "
     "inherited parameter, narrow it in proposed_search_space, declare that in "
     "search_parameter_overrides, and leave the extension unchanged"),
    ("omits source_changes",
     "source_changes must begin with every source change of the parent recipe, copied exactly; "
     "a further change is placed after them"),
    ("omits configuration_changes",
     "configuration_changes must repeat every configuration mutation of the parent recipe exactly"),
    ("omits new_files", "new_files must repeat every new file of the parent recipe exactly"),
    ("omits dependency_changes",
     "dependency_changes must repeat every dependency change of the parent recipe exactly"),
    ("omits test_additions", "test_additions must repeat every test addition of the parent recipe exactly"),
    ("omits changed surfaces",
     "changed_surfaces must include every changed surface of the parent recipe"),
    ("omits parent search parameter",
     "proposed_search_space must keep every search parameter of the parent recipe"),
    ("requires an explicit override",
     "an inherited search parameter was changed without an entry in search_parameter_overrides"),
    ("must narrow every parent",
     "an inherited search parameter may only be narrowed, within the parent's range or choices"),
    ("parent parameter hashes",
     "each entry of search_parameter_overrides must carry the parent's parameter hash exactly as "
     "the parent's view lists it under search_parameter_hashes"),
    ("redundant override",
     "search_parameter_overrides must not name an inherited parameter that is left unchanged"),
    ("non-inherited parameters",
     "search_parameter_overrides may name only parameters inherited from the parent recipe"),
    ("does not materially narrow",
     "an entry of search_parameter_overrides must really narrow the inherited range or choices"),
    ("must retain",
     "a narrowed inherited parameter must stay searchable: a real interval or two choices"),
    ("for inherited parameter",
     "an override may narrow an inherited parameter but not change its kind, scale, condition "
     "or checkpoint shape effect"),
    ("lowers parent",
     "maturity_level must not be lower than the parent recipe's"),
    ("understates parent",
     "checkpoint_shape_effect must not understate the parent recipe's"),
    ("omits deployment impact",
     "deployment_impact must contain the parent recipe's deployment impact text"),
    ("compatibility metadata",
     "compatibility_tags and incompatibility_tags must include every tag of the parent recipe"),
    ("conflicting parent configuration mutations",
     "the parents set one configuration path to different values; such parents cannot be combined"),
)
_PARENT_PRESERVATION_FALLBACK = (
    "it does not carry its parent recipe as the engine requires: compare every field of the "
    "proposal with the parent's view, keep what the parent declares, and add only the new part"
)


def _normal_surface(value: str) -> str:
    """The compiler's normal form of a surface name."""
    return value.strip().casefold().replace(".", "/").strip("/")


def _problem_position(problem: str) -> int:
    """Order correction messages by the proposal they are about."""
    match = re.match(r"proposal (\d+) of ", problem)
    return int(match.group(1)) if match else 0


def parent_preservation_advice(contract_error: str) -> str:
    """Return fixed advice for a parent-preservation contract error."""
    for phrase, advice in _PARENT_PRESERVATION_ADVICE:
        if phrase in contract_error:
            return advice
    return _PARENT_PRESERVATION_FALLBACK


_OPEN_EXPLORATION_INTENTS = frozenset({
    ResearchIntent.EXPLORE_UNTESTED_MECHANISM,
    ResearchIntent.CHALLENGE_ASSUMPTION,
    ResearchIntent.CHARACTERIZE_RESPONSE,
})


def _validate_follow_up_proposal(
    proposal: ResearchProposal, unexpected: Sequence[Any],
) -> None:
    """Bind a follow-up to the lead it claims to pursue."""
    if proposal.research_intent != ResearchIntent.FOLLOW_UP_UNEXPECTED_RESULT:
        raise ResearchProposalContractError(
            "follow-up allocation requires research_intent follow_up_unexpected_result"
        )
    cited = {record.record_id: record for record in unexpected
             if record.record_id in proposal.evidence_references}
    if not cited:
        raise ResearchProposalContractError(
            "follow-up proposal cites none of the leads it was given"
        )
    if proposal.parent_recipe_ids and proposal.parent_recipe_ids[0] not in {
        record.recipe_id for record in cited.values()
    }:
        raise ResearchProposalContractError(
            "a follow-up may refine only the recipe of an unexpected result it cites"
        )


def vague_proposal_reason(proposal: ResearchProposal) -> str | None:
    """Return a precise reason when a proposal is non-actionable boilerplate."""
    normalized_parts = {
        "title": _normalize_text(proposal.title),
        "hypothesis": _normalize_text(proposal.hypothesis),
        "implementation_plan": _normalize_text(proposal.implementation_plan),
        "exact_behavior_change": _normalize_text(proposal.exact_behavior_change),
        "why_metric_should_change": _normalize_text(proposal.why_metric_should_change),
        "success_measurement": _normalize_text(proposal.success_measurement),
    }
    for name, value in normalized_parts.items():
        if value in _VAGUE_EXACT:
            return f"vague {name}: {value!r}"
    minimum_lengths = {
        "hypothesis": 35,
        "implementation_plan": 30,
        "exact_behavior_change": 25,
        "why_metric_should_change": 25,
        "success_measurement": 20,
    }
    for name, minimum in minimum_lengths.items():
        if len(normalized_parts[name]) < minimum:
            return f"{name} is too vague to be falsifiable"
    concrete_operations = (
        len(proposal.configuration_changes)
        + len(proposal.source_changes)
        + len(proposal.new_files)
        + len(proposal.dependency_changes)
        + len(proposal.proposed_search_space)
    )
    if proposal.implementation_kind == ImplementationKind.COMPOSITION_OF_RECIPES:
        concrete_operations += len(proposal.parent_recipe_ids)
    if concrete_operations == 0:
        return "proposal has no concrete config, source, dependency, search-space, or composition operation"
    # Schema-validated operations already identify concrete targets. Requiring
    # numeric or English keyword cues in prose discards otherwise actionable
    # hypotheses. Surface labels/file lists alone do not satisfy the operation
    # count above; evidence, critic and compiler authority checks remain separate.
    return None


def _is_evidence_driven_retry(
    proposal: ResearchProposal, previous: ResearchProposal
) -> bool:
    difference = _normalize_text(proposal.evidence_driven_difference or "")
    if len(difference) < 25:
        return False
    if proposal.generation_number <= previous.generation_number:
        return False
    new_references = set(proposal.evidence_references) - set(previous.evidence_references)
    return bool(new_references)


def _proposal_content_signature(proposal: ResearchProposal) -> str:
    excluded = {
        "proposal_id", "generation_number", "content_hash", "status", "rejection_reason",
        "evidence_driven_difference",
    }
    return canonical_hash({
        field.name: getattr(proposal, field.name)
        for field in fields(proposal) if field.name not in excluded
    })


def _reject_proposal(proposal: ResearchProposal, reason: str) -> ResearchProposal:
    return replace(
        proposal,
        status=ProposalStatus.REJECTED,
        rejection_reason=reason,
        content_hash="",
    )


def _normalize_text(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9_.:/+-]+", " ", value.casefold()).split())


def _project_publication_excerpt(record: EvidenceRecord) -> EvidenceRecord:
    """Withhold ambiguous benchmark clauses, never relax the prompt firewall.

    The raw corpus must first pass typed provenance, ancestry, and current-task
    holdout checks. This display-only transformation applies to versioned public
    publications, not user metrics or local artifacts. Citation identity and
    provenance remain unchanged; hashes and clause positions retain the negative
    evidence. Omitted text never enters a query cache or an LLM prompt.
    """
    if (record.kind != EvidenceKind.EXTERNAL_LITERATURE
            or not record.publication_or_modification_date or not record.revision_or_commit
            or not re.match(r"https?://[^/]+/", record.location)):
        return record
    if contains_test_information(record):
        raise TestLeakageError("publication projection cannot remove explicit holdout taint")
    if (_find_secret_material(record.to_dict())
            or contains_high_confidence_credential(record.to_dict())):
        raise ResearchError("publication projection cannot remove credential material")

    def unsafe(text):
        return (contains_pre_final_test_measurement(text)
                or _find_semantic_test_measurement(text) is not None)

    if not unsafe(record.excerpt):
        return record
    key = "publication_excerpt_projection"
    if key in record.structured_finding:
        raise ResearchError("publication projection metadata is already occupied")
    clauses = re.split(r"(?:[;\n]+|(?<=[.!?])\s+)", record.excerpt)
    omitted = [index for index, clause in enumerate(clauses) if unsafe(clause)]
    kept = " ".join(clause for index, clause in enumerate(clauses) if index not in omitted)
    # Correlation across clauses must not create a less strict fallback.
    if unsafe(kept) or not omitted:
        omitted = list(range(len(clauses)))
        kept = ""
    excerpt = kept.strip() or "[PUBLICATION_EXCERPT_WITHHELD]"
    manifest = {
        "version": 1, "policy": "withhold-ambiguous-benchmark-clauses",
        "original_record_content_hash": record.content_hash,
        "original_excerpt_sha256": canonical_hash(record.excerpt),
        "omitted_clauses": [{"index": index, "sha256": canonical_hash(clauses[index])}
                            for index in omitted],
        "reason": "scoped measurement prose withheld from pre-final context",
    }
    return replace(record, excerpt=excerpt, structured_finding={
        **record.structured_finding, key: manifest,
    }, content_hash="")


def _find_semantic_test_measurement(value: Any, path: str = "$") -> str | None:
    """Locate free-form prose that appears to disclose a holdout result.

    This is intentionally narrower than a blanket ``test`` keyword filter: a
    legitimate policy such as "final test runs once after selection" remains
    valid. Rejection requires a holdout marker, metric/result semantics, a
    numeric value, and measurement syntax. Explicit target/threshold prose is
    not treated as an observation unless it also uses a measured-result verb.
    """
    if isinstance(value, str):
        if contains_generic_scoped_measurement_text(value):
            return path
        # Operational diagnostics often concatenate independent gate failures
        # with semicolons.  Never combine a holdout-isolation marker in one
        # clause, a metric-parser name in another, and digits from a SHA into
        # a fabricated leaked measurement.
        clauses = re.split(r"(?:[;\n]+|(?<=[.!?])\s+)", value)
        for clause in clauses:
            marker = _SEMANTIC_TEST_MARKER_RE.search(clause)
            if marker is None:
                continue
            strong_scope = re.search(
                r"\b(?:final[\s_-]*test|test[\s_-]*split|hold[\s_-]*out|"
                r"held[\s_-]*out|final[\s_-]*evaluation)\b",
                clause,
                re.I,
            )
            if strong_scope is None and re.search(
                r"\b(?:unit|smoke|focused|regression)\s+tests?\b",
                clause,
                re.I,
            ):
                continue
            if not (
                _SEMANTIC_METRIC_RE.search(clause)
                and _SEMANTIC_NUMBER_RE.search(clause)
            ):
                continue
            measured = _SEMANTIC_MEASUREMENT_RE.search(clause)
            if not measured:
                # Adjacent "accuracy 0.91"-style reports often omit a verb.
                adjacent = re.search(
                    rf"{_SEMANTIC_METRIC_RE.pattern}\s*(?:of\s*)?"
                    rf"{_SEMANTIC_NUMBER_RE.pattern}",
                    clause,
                    re.I,
                )
                if not adjacent:
                    continue
            if (
                _SEMANTIC_TARGET_RE.search(clause)
                and not re.search(
                    r"\b(?:was|were|measured|observed|reported|achieved|reached|obtained|scored)\b|"
                    r"\bresult\b",
                    clause,
                    re.I,
                )
            ):
                continue
            return path
        return None
    if isinstance(value, Mapping):
        for key, child in value.items():
            found = _find_semantic_test_measurement(
                str(key), f"{path}.<key>"
            )
            if found:
                return found
            found = _find_semantic_test_measurement(child, f"{path}.{key}")
            if found:
                return found
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, child in enumerate(value):
            found = _find_semantic_test_measurement(child, f"{path}[{index}]")
            if found:
                return found
    return None


def _find_sensitive_key(value: Any, path: str = "$", *, test_scope: bool = False) -> str | None:
    if isinstance(value, Mapping):
        local_test_scope = (
            test_scope
            or mapping_declares_test_scope(value)
            or mapping_has_nested_envelope_test_scope(value)
        )
        for key, child in value.items():
            child_path = f"{path}.{key}"
            normalized_key = normalize_structured_key(key)
            if _SENSITIVE_KEY_RE.search(normalized_key):
                return child_path
            typed_contract_metadata = _typed_test_contract_metadata_path(
                child_path, normalized_key
            )
            if local_test_scope and not typed_contract_metadata:
                if is_measurement_key(normalized_key):
                    return child_path
                if is_test_data_payload_key(normalized_key, child):
                    return child_path
                if (
                    is_numeric_measurement_scalar(child)
                    and not is_protocol_coordinate_key(normalized_key)
                ):
                    return child_path
                if (
                    is_protocol_coordinate_key(normalized_key)
                    and contains_structured_result_payload(child)
                ):
                    return child_path
            nested_test_scope = (
                local_test_scope
                or normalized_key in TEST_NAMESPACE_KEYS
                or is_test_scope_key(normalized_key)
            ) and not typed_contract_metadata and not is_test_scope_metadata_key(
                normalized_key, child
            ) and not (
                normalized_key in TEST_NAMESPACE_KEYS
                and is_unit_test_metadata_mapping(child)
            )
            found = _find_sensitive_key(child, child_path, test_scope=nested_test_scope)
            if found:
                return found
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, child in enumerate(value):
            found = _find_sensitive_key(child, f"{path}[{index}]", test_scope=test_scope)
            if found:
                return found
    elif test_scope and isinstance(value, (str, bool, int, float)):
        return path
    return None


def _typed_test_contract_metadata_path(path: str, normalized_key: str) -> bool:
    """Allow identity-only fields in a schema-validated final split contract."""
    if path.endswith(".final_test_policy.split_names"):
        return True
    if normalized_key not in {
        "fingerprint", "identity", "location", "name", "purpose",
    }:
        return False
    return re.fullmatch(
        r"\$(?:\.[^.\[]+)*\.dataset\.splits\[\d+\]\.[^.\[]+", path
    ) is not None


def _holdout_contract_tokens(
    problem: ProblemSpec,
    adapter: TrainerAdapterSpec | None = None,
) -> tuple[str, ...]:
    """Collect exact final-only names and paths before prompt projection.

    Removing the final split object is insufficient when its identity is also
    embedded in a base config or literal command argument.  Only values unique
    to final splits are redacted; a shared repository root or other value used
    by a visible split remains available to the research role.
    """
    test_names: set[str] = set()
    final_values: set[str] = set()
    visible_values: set[str] = set()
    if problem.dataset is not None:
        for split in problem.dataset.splits:
            values = {
                str(value) for value in (
                    split.name, split.identity, split.fingerprint, split.location,
                ) if value is not None and str(value)
            }
            if split.purpose.is_test:
                test_names.add(split.name)
                final_values.update(values)
            else:
                visible_values.update(values)
    if problem.final_test_policy is not None:
        test_names.update(problem.final_test_policy.split_names)
        final_values.update(problem.final_test_policy.split_names)
    visible_folded = {value.casefold() for value in visible_values}
    final_values = {
        value for value in final_values if value.casefold() not in visible_folded
    }

    if adapter is not None:
        normalized_test_names = {
            name.casefold().replace("-", "_") for name in test_names
        }
        final_adapter_paths: set[str] = set()
        visible_adapter_paths: set[str] = set()
        for name, paths in adapter.dataset_fingerprint_inputs.items():
            paths = (*paths, *(path for item in adapter.remote_dataset_inputs.get(name, ())
                               for path in (item.source_path, item.target_path)))
            normalized_name = name.casefold().replace("-", "_")
            if normalized_name in normalized_test_names or normalized_name in {
                "test", "final_test", "holdout", "final_holdout",
            }:
                final_values.add(name)
                final_adapter_paths.update(str(path) for path in paths if str(path))
            else:
                visible_adapter_paths.update(str(path) for path in paths if str(path))
        visible_adapter_folded = {path.casefold() for path in visible_adapter_paths}
        final_values.update(
            path for path in final_adapter_paths
            if path.casefold() not in visible_adapter_folded
        )
    return tuple(sorted(final_values, key=lambda value: (-len(value), value)))


def _generic_holdout_scope_token(value: str) -> bool:
    """Separate ordinary benchmark vocabulary from opaque task identifiers."""
    normalized = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    return normalized in {
        "test",
        "test_set",
        "final_test",
        "test_evaluation",
        "final_evaluation",
        "frozen_final",
        "holdout",
        "final_holdout",
        "held_out",
        "heldout",
        "held_out_test",
        "heldout_test",
    }


def _find_contract_token(
    value: Any,
    tokens: Sequence[str],
    path: str = "$",
) -> str | None:
    """Locate any final-only identifier in an otherwise untrusted payload.

    A final split can have an opaque name, so keyword-based leakage detection
    is insufficient.  The ProblemSpec is the authority for those identifiers;
    any evidence field containing one is withheld in its entirety before a
    pre-final prompt is assembled.
    """
    folded_tokens = tuple(token.casefold() for token in tokens if token)
    if not folded_tokens:
        return None
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_path = f"{path}.{key}"
            folded_key = str(key).casefold()
            if any(token in folded_key for token in folded_tokens):
                return key_path
            found = _find_contract_token(child, tokens, key_path)
            if found:
                return found
        return None
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, child in enumerate(value):
            found = _find_contract_token(child, tokens, f"{path}[{index}]")
            if found:
                return found
        return None
    if isinstance(value, str):
        folded = value.casefold()
        if any(token in folded for token in folded_tokens):
            return path
    return None


def _redact_contract_tokens(value: Any, tokens: Sequence[str]) -> Any:
    """Recursively withhold fields containing exact final-only tokens.

    Replacing just the identifier is unsafe: a value such as
    ``opaque_split_score=0.987`` would retain the measurement.  Therefore the
    whole scalar (or keyed subtree) is replaced whenever a final-only token is
    present.
    """
    folded_tokens = tuple(token.casefold() for token in tokens if token)

    def contains_token(text: str) -> bool:
        folded = text.casefold()
        return any(token in folded for token in folded_tokens)

    if isinstance(value, Mapping):
        redacted: dict[str, Any] = {}
        for key, child in value.items():
            original_key = str(key)
            if contains_token(original_key):
                # Do not preserve a provider-controlled key suffix that can
                # encode a measurement or other final-derived fact.
                safe_key = f"[REDACTED_FINAL_FIELD_{len(redacted)}]"
                redacted[safe_key] = "[REDACTED_FINAL_FIELD]"
                continue
            redacted[original_key] = _redact_contract_tokens(child, tokens)
        return redacted
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_redact_contract_tokens(child, tokens) for child in value]
    if isinstance(value, str):
        return "[REDACTED_FINAL_FIELD]" if contains_token(value) else value
    return value


def _normalize_secret_key(value: str) -> str:
    """Normalize snake, kebab, dotted, and camel-case credential field names."""
    separated = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", value)
    return re.sub(r"[^a-z0-9]+", "_", separated.casefold()).strip("_")


def _is_secret_key(value: str) -> bool:
    normalized = _normalize_secret_key(value)
    # A bare ``token``/``token_id`` is common task data for NLP trainers.  Only
    # credential-qualified token fields are secrets; known opaque token formats
    # and explicit Bearer/Basic schemes remain covered by the text scanners.
    return _SECRET_KEY_PART_RE.search(normalized) is not None


def _redact_secret_text(value: str) -> str:
    """Remove high-confidence inline credentials without retaining suffixes."""
    safe = _PEM_PRIVATE_KEY_RE.sub(_REDACTED_SECRET, value)
    safe = _URL_CREDENTIAL_RE.sub(
        lambda match: match.group(0).split("://", maxsplit=1)[0]
        + "://[REDACTED_SECRET]@",
        safe,
    )
    safe = _INLINE_SECRET_ASSIGNMENT_RE.sub(_REDACTED_SECRET, safe)
    safe = _AUTH_SCHEME_CANDIDATE_RE.sub(_redact_auth_scheme_candidate, safe)
    safe = _KNOWN_TOKEN_RE.sub(_REDACTED_SECRET, safe)
    return safe


def _redact_auth_scheme_candidate(match: re.Match[str]) -> str:
    """Redact credential-shaped auth values without eating ordinary prose.

    Explicit ``Authorization:`` assignments are already handled above.  For
    free-standing prose, require either a long opaque value or token syntax
    that contains a non-letter.  This still catches the common short fixture
    secrets while preserving phrases such as ``basic authentication`` and
    ``bearer authentication`` in scientific evidence.
    """
    # A sentence terminator is not evidence of an opaque credential. The
    # durable store still rejects these ambiguous scheme-shaped phrases before
    # parsing/caching; they can only take the bounded validation-retry path.
    # Internal punctuation, explicit assignments and long opaque values keep
    # their existing terminal credential classification.
    token = match.group("token").rstrip(".")
    if len(token) >= 16 or (len(token) >= 6 and not token.isalpha()):
        return _REDACTED_SECRET
    return match.group(0)


def _has_secret_value(value: Any) -> bool:
    if value is None or value is False or value == "":
        return False
    if isinstance(value, str) and value == _REDACTED_SECRET:
        return False
    return True


def _find_secret_material(value: Any, path: str = "$") -> str | None:
    """Return the first nested location containing likely credential material."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            key_path = f"{path}.{key_text}"
            if _redact_secret_text(key_text) != key_text:
                return f"{path}.<key>"
            if _is_secret_key(key_text) and _has_secret_value(child):
                return key_path
            found = _find_secret_material(child, key_path)
            if found is not None:
                return found
        return None
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, child in enumerate(value):
            found = _find_secret_material(child, f"{path}[{index}]")
            if found is not None:
                return found
        return None
    if isinstance(value, str) and _redact_secret_text(value) != value:
        return path
    return None


def _redact_secrets(value: Any) -> Any:
    """Recursively redact credential fields and inline credential encodings."""
    if isinstance(value, Mapping):
        safe: dict[str, Any] = {}
        for key, child in value.items():
            key_text = str(key)
            redacted_key = _redact_secret_text(key_text)
            safe_key = (
                f"[REDACTED_SECRET_FIELD_{len(safe)}]"
                if redacted_key != key_text else key_text
            )
            safe[safe_key] = (
                _REDACTED_SECRET
                if _is_secret_key(key_text) and _has_secret_value(child)
                else _redact_secrets(child)
            )
        return safe
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_redact_secrets(child) for child in value]
    if isinstance(value, str):
        return _redact_secret_text(value)
    return value


def _prompt_audit_safe_provider_value(value: Any) -> Any:
    """Redact or quarantine provider-owned audit fields before persistence."""
    safe = _redact_secrets(value)
    if contains_high_confidence_credential(safe):
        safe = sanitize_persisted_diagnostic_payload(
            safe, redact_test_measurements=False
        )
    if not contains_pre_final_test_measurement(safe):
        return safe
    digest = canonical_hash(safe)
    if isinstance(safe, Mapping):
        return {"quarantined_provider_value_sha256": digest}
    return f"quarantined-provider-value-sha256:{digest}"


def _frozen_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({
        str(key): _frozen_value(child) for key, child in value.items()
    })


def _frozen_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _frozen_mapping(value)
    if isinstance(value, list):
        return tuple(_frozen_value(item) for item in value)
    return value


def json_schema_for(schema_type: type[StrictSchema]) -> Mapping[str, Any]:
    """Generate a strict inline JSON Schema for a Discovery response dataclass."""
    return _json_schema_type(schema_type)


def evidence_allowlist_for(role: ResearchRole) -> frozenset[str]:
    """Return the immutable default evidence-kind allowlist for ``role``."""
    return _ROLE_EVIDENCE_ALLOWLISTS[role]


def problem_context_reference_id(problem: ProblemSpec) -> str:
    """Return the citation ID of the holdout-redacted problem view."""
    return f"problem_spec:{canonical_hash(ResearchEngine._sanitized_problem(problem))}"


def trainer_adapter_context_reference_id(
    adapter: TrainerAdapterSpec, problem: ProblemSpec
) -> str:
    """Return the citation ID of the holdout-redacted trainer-adapter view."""
    return f"trainer_adapter:{canonical_hash(ResearchEngine._sanitized_adapter(adapter, problem))}"


def _json_schema_type(annotation: Any) -> dict[str, Any]:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (types.UnionType,):
        return {"anyOf": [_json_schema_type(arg) for arg in args]}
    # ``typing.Union`` has an implementation-specific origin on Python 3.10.
    if origin is not None and str(origin) == "typing.Union":
        return {"anyOf": [_json_schema_type(arg) for arg in args]}
    if origin in (tuple, list, Sequence):
        item = args[0] if args else Any
        return {
            "type": "array",
            "items": _json_schema_type(item),
            "maxItems": _JSON_ARRAY_MAX_ITEMS,
        }
    if origin in (dict, Mapping) or str(origin).endswith("collections.abc.Mapping"):
        value_type = args[1] if len(args) == 2 else Any
        return {
            "type": "object",
            "additionalProperties": _json_schema_type(value_type),
        }
    if annotation is Any:
        # Arbitrary JSON remains locally envelope-checked. Avoid provider
        # keywords whose support cannot be assumed for an untyped value.
        return {}
    if annotation is type(None):
        return {"type": "null"}
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        values = [member.value for member in annotation]
        if values and all(isinstance(value, int) and not isinstance(value, bool) for value in values):
            json_type = "integer"
        elif values and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
            json_type = "number"
        else:
            json_type = "string"
        result = {"type": json_type, "enum": values}
        if json_type == "string":
            result["maxLength"] = max(len(str(value)) for value in values)
        return result
    if isinstance(annotation, type) and issubclass(annotation, StrictSchema):
        hints = get_type_hints(annotation)
        properties = {
            field.name: _json_schema_type(hints.get(field.name, Any))
            for field in fields(annotation) if field.init
        }
        # SearchParameter has conditional invariants which cannot be expressed
        # portably across the OpenAI-compatible JSON-Schema gateways supported
        # by TAO.  Requiring every field (with explicit null/empty values where
        # inapplicable) prevents a provider from treating numeric bounds as
        # optional merely because the Python dataclass supplies safe defaults.
        # The strict local decoder remains authoritative for the kind-specific
        # numeric/categorical/boolean rules.
        if annotation is SearchParameter:
            required = [field.name for field in fields(annotation) if field.init]
            description = (
                "All fields are required. float/integer parameters require finite "
                "low and high and empty choices; categorical parameters require "
                "null low/high, at least two choices, and log_scale false; boolean "
                "parameters require null low/high, empty choices, and log_scale false."
            )
        else:
            required = [
                field.name for field in fields(annotation)
                if field.init and field.default is MISSING and field.default_factory is MISSING
            ]
            description = None
        result = {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }
        if description is not None:
            result["description"] = description
            result["allOf"] = [
                {
                    "if": {
                        "properties": {"kind": {"enum": ["float", "integer"]}},
                        "required": ["kind"],
                    },
                    "then": {
                        "properties": {
                            "low": {"type": "number"},
                            "high": {"type": "number"},
                            "choices": {"const": []},
                        },
                    },
                },
                {
                    "if": {
                        "properties": {"kind": {"const": "categorical"}},
                        "required": ["kind"],
                    },
                    "then": {
                        "properties": {
                            "low": {"type": "null"},
                            "high": {"type": "null"},
                            "choices": {
                                "type": "array",
                                "minItems": 2,
                                "maxItems": _JSON_ARRAY_MAX_ITEMS,
                            },
                            "log_scale": {"const": False},
                        },
                    },
                },
                {
                    "if": {
                        "properties": {"kind": {"const": "boolean"}},
                        "required": ["kind"],
                    },
                    "then": {
                        "properties": {
                            "low": {"type": "null"},
                            "high": {"type": "null"},
                            "choices": {"const": []},
                            "log_scale": {"const": False},
                        },
                    },
                },
            ]
        return _specialize_response_object_schema(annotation, result)
    if annotation is str or annotation is dt.datetime:
        return {"type": "string", "maxLength": _JSON_STRING_MAX_LENGTH}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    return {}


def _add_numeric_bounds(
    schema: dict[str, Any],
    *,
    minimum: int | float | None = None,
    maximum: int | float | None = None,
    exclusive_minimum: int | float | None = None,
) -> None:
    """Add bounds to every numeric branch of a generated property schema."""
    branches = schema.get("anyOf")
    if isinstance(branches, list):
        for branch in branches:
            if isinstance(branch, dict):
                _add_numeric_bounds(
                    branch,
                    minimum=minimum,
                    maximum=maximum,
                    exclusive_minimum=exclusive_minimum,
                )
        return
    if schema.get("type") not in {"integer", "number"}:
        return
    if minimum is not None:
        schema["minimum"] = minimum
    if maximum is not None:
        schema["maximum"] = maximum
    if exclusive_minimum is not None:
        schema["exclusiveMinimum"] = exclusive_minimum


def _require_nonempty_array(
    properties: Mapping[str, dict[str, Any]], name: str, minimum: int = 1
) -> None:
    """Add a provider-side lower bound to one generated array property."""
    properties[name]["minItems"] = minimum


def _implementation_mechanism_schema_constraints(
    *,
    source_field: str,
    new_files_field: str,
    tests_field: str,
    dependencies_field: str,
) -> list[dict[str, Any]]:
    """Return portable constraints shared by proposal and plan mechanisms."""
    no_operations = {
        source_field: {"const": []},
        new_files_field: {"const": []},
        tests_field: {"const": []},
        dependencies_field: {"const": []},
    }
    constraints: list[dict[str, Any]] = [
        {
            "if": {
                "properties": {
                    "implementation_kind": {
                        "enum": [
                            ImplementationKind.CONFIG_ONLY.value,
                            ImplementationKind.EXISTING_BUT_UNEXPOSED_CAPABILITY.value,
                            ImplementationKind.REGISTERED_RECIPE_PLUGIN.value,
                        ]
                    }
                },
                "required": ["implementation_kind"],
            },
            "then": {"properties": no_operations},
        },
        {
            "if": {
                "properties": {
                    "implementation_kind": {
                        "const": ImplementationKind.ISOLATED_SOURCE_PATCH.value
                    }
                },
                "required": ["implementation_kind"],
            },
            "then": {
                "anyOf": [
                    {
                        "properties": {source_field: {"minItems": 1}},
                        "required": [source_field],
                    },
                    {
                        "properties": {new_files_field: {"minItems": 1}},
                        "required": [new_files_field],
                    },
                ],
                "properties": {dependencies_field: {"const": []}},
            },
        },
        {
            "if": {
                "properties": {
                    "implementation_kind": {
                        "const": ImplementationKind.DEPENDENCY_INTEGRATION.value
                    }
                },
                "required": ["implementation_kind"],
            },
            "then": {
                "properties": {dependencies_field: {"minItems": 1}},
                "required": [dependencies_field],
            },
        },
        {
            "if": {
                "properties": {
                    "implementation_kind": {
                        "const": ImplementationKind.COMPOSITION_OF_RECIPES.value
                    }
                },
                "required": ["implementation_kind"],
            },
            "then": {
                "properties": {"parent_recipe_ids": {"minItems": 2}},
                "required": ["parent_recipe_ids"],
            },
        },
    ]
    maturity_floors = {
        ImplementationKind.EXISTING_BUT_UNEXPOSED_CAPABILITY: MaturityLevel.EXISTING_CAPABILITY,
        ImplementationKind.REGISTERED_RECIPE_PLUGIN: MaturityLevel.REGISTERED_PLUGIN,
        ImplementationKind.ISOLATED_SOURCE_PATCH: MaturityLevel.ISOLATED_SOURCE_PATCH,
        ImplementationKind.DEPENDENCY_INTEGRATION: MaturityLevel.EXTERNAL_INTEGRATION,
    }
    constraints.extend(
        {
            "if": {
                "properties": {"implementation_kind": {"const": kind.value}},
                "required": ["implementation_kind"],
            },
            "then": {
                "properties": {"maturity_level": {"minimum": int(level)}},
                "required": ["maturity_level"],
            },
        }
        for kind, level in maturity_floors.items()
    )
    for operation_field, floor in (
        (source_field, MaturityLevel.ISOLATED_SOURCE_PATCH),
        (new_files_field, MaturityLevel.ISOLATED_SOURCE_PATCH),
        (tests_field, MaturityLevel.ISOLATED_SOURCE_PATCH),
        (dependencies_field, MaturityLevel.EXTERNAL_INTEGRATION),
    ):
        constraints.append({
            "if": {
                "properties": {operation_field: {"minItems": 1}},
                "required": [operation_field],
            },
            "then": {
                "properties": {"maturity_level": {"minimum": int(floor)}},
                "required": ["maturity_level"],
            },
        })
    return constraints


def _specialize_response_object_schema(
    annotation: type[StrictSchema], result: dict[str, Any]
) -> dict[str, Any]:
    """Project high-probability local invariants into provider JSON Schema.

    Local ``__post_init__`` validation remains authoritative. These constraints
    prevent a structured-output provider from selecting values that are already
    known to be undecodable, while leaving relational and provenance checks that
    require trusted runtime context to the local validation boundary.
    """
    properties: Mapping[str, dict[str, Any]] = result["properties"]
    all_of = list(result.get("allOf", ()))

    if annotation is CompositionAbstention:
        _require_nonempty_array(properties, "candidate_content_hashes")
        properties["candidate_content_hashes"]["uniqueItems"] = True
        properties["candidate_content_hashes"]["items"] = {
            "type": "string", "minLength": 64, "maxLength": 64, "pattern": _LOWERCASE_SHA256_PATTERN,
        }
        _require_nonempty_array(properties, "evidence_references")
        properties["reason"]["minLength"] = 1

    elif annotation is SearchParameter:
        properties["condition"] = {
            "anyOf": [
                {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
                {
                    "type": "object",
                    "properties": {
                        "parent": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": _JSON_STRING_MAX_LENGTH,
                        },
                        "operator": {
                            "type": "string",
                            "maxLength": len("greater_or_equal_parent"),
                            "enum": [
                                "greater_than_parent",
                                "greater_or_equal_parent",
                                "less_than_parent",
                                "less_or_equal_parent",
                            ],
                        },
                    },
                    "required": ["parent", "operator"],
                    "additionalProperties": False,
                },
            ]
        }
        all_of.append({
            "if": {
                "properties": {"log_scale": {"const": True}},
                "required": ["log_scale"],
            },
            "then": {
                "properties": {
                    "low": {"type": "number", "exclusiveMinimum": 0},
                    "high": {"type": "number", "exclusiveMinimum": 0},
                }
            },
        })

    elif annotation is SearchParameterOverride:
        _require_nonempty_array(properties, "evidence_references")
        properties["parent_parameter_hashes"]["minProperties"] = 1
        properties["parent_parameter_hashes"]["additionalProperties"] = {
            "type": "string", "minLength": 64, "maxLength": 64,
            "pattern": _LOWERCASE_SHA256_PATTERN,
        }
        properties["parent_parameter_hashes"]["description"] = (
            "Copy every owning parent's authenticated search_parameter_hashes entry; "
            "do not calculate hashes. The replacement must narrow every parent's range."
        )

    elif annotation is LicenseReview:
        properties["status"] = {
            "type": "string",
            "maxLength": len("not_required"),
            "enum": ["not_required", "pending", "approved", "rejected"],
        }
        all_of.append({
            "if": {
                "properties": {"required": {"const": True}},
                "required": ["required"],
            },
            "then": {
                "properties": {
                    "status": {"enum": ["pending", "approved", "rejected"]}
                },
                "required": ["status"],
            },
        })

    elif annotation is ConfigMutation:
        _require_nonempty_array(properties, "path")
        properties["expected_value_hash"] = {
            "anyOf": [
                {
                    "type": "string",
                    "minLength": 64,
                    "maxLength": 64,
                    "pattern": _LOWERCASE_SHA256_PATTERN,
                },
                {"type": "null"},
            ]
        }
        all_of.append({
            "if": {
                "properties": {"kind": {"const": ConfigMutationKind.DELETE.value}},
                "required": ["kind"],
            },
            "then": {
                "properties": {"value": {"type": "null"}},
                "required": ["value"],
            },
        })

    elif annotation is NewFileOperation:
        # Hashes are deterministically calculated after decoding. Asking a
        # language model to calculate SHA-256 only creates false mismatches.
        properties["content_sha256"] = {"type": "string", "const": ""}

    elif annotation is SourcePatchOperation:
        properties["expected_sha256"] = {
            "anyOf": [
                {
                    "type": "string",
                    "minLength": 64,
                    "maxLength": 64,
                    "pattern": _LOWERCASE_SHA256_PATTERN,
                },
                {"type": "null"},
            ],
            "description": (
                "SHA-256 of the file text this change applies to, as a precondition; not the "
                "digest of the result. For the first change to a file, copy blob_sha256 from the "
                "source attestation of that file's evidence record. For a change placed after a "
                "parent recipe's change to the same file, copy the sha256 listed for that file "
                "under source_after_changes in that parent's view. Required (not null) on every "
                "change to a file that a recipe parameter extension names as a consumer."
            ),
        }

    elif annotation is DependencyChange:
        all_of.extend((
            {
                "if": {
                    "properties": {
                        "action": {
                            "enum": [DependencyAction.ADD.value, DependencyAction.UPDATE.value]
                        }
                    },
                    "required": ["action"],
                },
                "then": {
                    "anyOf": [
                        {
                            "properties": {"version_constraint": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": _JSON_STRING_MAX_LENGTH,
                            }},
                            "required": ["version_constraint"],
                        },
                        {
                            "properties": {"revision": {
                                "type": "string",
                                "minLength": 1,
                                "maxLength": _JSON_STRING_MAX_LENGTH,
                            }},
                            "required": ["revision"],
                        },
                    ]
                },
            },
            {
                "if": {
                    "properties": {"source_location": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": _JSON_STRING_MAX_LENGTH,
                    }},
                    "required": ["source_location"],
                },
                "then": {
                    "properties": {"license": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": _JSON_STRING_MAX_LENGTH,
                    }},
                    "required": ["license"],
                },
            },
        ))

    elif annotation is ResearchProposal:
        for field_name in (
            "evidence_references", "proposed_search_space",
            "likely_failure_modes", "changed_surfaces",
        ):
            _require_nonempty_array(properties, field_name)
        properties["changed_surfaces"]["description"] = (
            "Required non-empty list of concrete trainer surfaces changed by "
            "the declared config, source, data, model, dependency, or composition "
            "operations. Never return an empty list."
        )
        _add_numeric_bounds(properties["generation_number"], minimum=0)
        _add_numeric_bounds(properties["confidence"], minimum=0, maximum=1)
        # Every provider-produced proposal is a new hypothesis. Lifecycle state
        # and content identity are assigned locally after strict decoding.
        properties["status"] = {
            "type": "string",
            "maxLength": len(ProposalStatus.PROPOSED.value),
            "enum": [ProposalStatus.PROPOSED.value],
        }
        properties["rejection_reason"] = {"type": "null"}
        properties["content_hash"] = {"type": "string", "const": ""}
        # Stored records may predate these fields; a newly produced proposal
        # must state its purpose and register its prediction before it runs.
        properties["research_intent"] = {
            **_json_schema_type(ResearchIntent),
            "description": (
                "Why this experiment is worth its budget. address_observed_failure: an "
                "observed failure motivates it. explore_untested_mechanism: the baseline is "
                "adequate and the mechanism has never been measured on this system. "
                "challenge_assumption: it deliberately departs from a default or convention "
                "of the current recipe that has never been tested here. characterize_response: "
                "its purpose is to measure how the system responds to a controlled change, "
                "with no claim that the change helps. follow_up_unexpected_result: it pursues "
                "a cited measured result that disagreed with its prediction."
            ),
        }
        properties["predicted_effect"] = {
            **_json_schema_type(PredictedEffect),
            "description": (
                "Prediction registered before the run. expected_change_low/high bound the "
                "change of the primary metric relative to the measured baseline at the "
                "faithful evaluation horizon, signed so that a positive number is an "
                "improvement whatever the metric's direction; an experiment expected to do "
                "harm declares a negative interval. The interval is your own expectation; say "
                "in basis where it differs from the conventional one. Set "
                "transient_degradation_expected true when you expect this recipe's standing "
                "at an intermediate point of training not to predict its standing at the end."
            ),
        }
        properties["changed_choice"] = {
            **_json_schema_type(SettledChoice),
            "description": (
                "Which settled choice of the current recipe this experiment changes, for the "
                "campaign's coverage count: data (what goes in, and in what form, order and "
                "proportion), objective (what is optimized and how its terms are weighted), "
                "optimization (how it is optimized and with which settings), trained_parts "
                "(which parts are trained), starting_point (from what starting point), "
                "duration_and_stages (how long and in what stages), other (anything "
                "else). Name the one the experiment mainly "
                "tests; a refinement or composition declares what its own addition changes."
            ),
        }
        properties["variation_scope"] = {
            **_json_schema_type(VariationScope),
            "description": (
                "How the change applies: uniform (the same throughout), over_training (it "
                "varies over training), across_examples (it varies across examples), "
                "across_parts (it varies across parts of the model or of the objective). When "
                "more than one fits, name the one the experiment is about. The declaration "
                "sorts the experiment, so that a wave and the campaign's record can tell kinds "
                "of experiment apart. It is not checked and says nothing about an idea's "
                "merit: state what the experiment is."
            ),
        }
        result["required"] = [
            *result["required"], "research_intent", "predicted_effect",
            "changed_choice", "variation_scope",
        ]
        all_of.extend(_implementation_mechanism_schema_constraints(
            source_field="source_changes",
            new_files_field="new_files",
            tests_field="test_additions",
            dependencies_field="dependency_changes",
        ))

    elif annotation is ExperimentPlan:
        _require_nonempty_array(properties, "recipe_search_space")
        _require_nonempty_array(properties, "changed_surfaces")
        properties["changed_surfaces"]["description"] = (
            "Required non-empty list copied from the accepted proposal's exact "
            "implementation surfaces. Never return an empty list."
        )
        all_of.extend(_implementation_mechanism_schema_constraints(
            source_field="source_patch_operations",
            new_files_field="new_source_files",
            tests_field="test_additions",
            dependencies_field="dependency_changes",
        ))

    elif annotation is CritiqueDecision:
        criteria = (
            "relevant", "materially_distinct", "falsifiable",
            "evidence_supported", "task_consistent", "deployment_compliant",
            "trainer_and_hardware_feasible", "repository_support_verified",
            "connected_to_observed_failure", "lowest_sufficient_maturity",
        )
        properties["connected_to_observed_failure"] = {
            **properties["connected_to_observed_failure"],
            "description": GROUNDING_CRITERION_DESCRIPTION,
        }
        all_of.extend((
            {
                "if": {
                    "properties": {"accepted": {"const": True}},
                    "required": ["accepted"],
                },
                "then": {
                    "properties": {
                        **{name: {"const": True} for name in criteria},
                        "rejection_reasons": {"const": []},
                        "duplicate_of": {"type": "null"},
                    }
                },
            },
            {
                "if": {
                    "properties": {"accepted": {"const": False}},
                    "required": ["accepted"],
                },
                "then": {
                    "properties": {"rejection_reasons": {"minItems": 1}},
                    "required": ["rejection_reasons"],
                    "anyOf": [
                        {"properties": {name: {"const": False}}, "required": [name]}
                        for name in criteria
                    ],
                },
            },
            {
                "if": {
                    "properties": {"duplicate_of": {"type": "string", "minLength": 1}},
                    "required": ["duplicate_of"],
                },
                "then": {
                    "properties": {"materially_distinct": {"const": False}}
                },
            },
        ))

    elif annotation is ResearchHypothesis:
        for name in ("evidence_references", "changed_surfaces", "unresolved_requirements"):
            _require_nonempty_array(properties, name)
        properties["unresolved_requirements"]["maxItems"] = 8
        properties["evidence_questions"]["maxItems"] = 3
        _add_numeric_bounds(properties["generation_number"], minimum=0)
        _add_numeric_bounds(properties["confidence"], minimum=0, maximum=1)
        properties["research_intent"] = {
            **_json_schema_type(ResearchIntent),
            "description": (
                "Why this idea is worth investigating; the same values as a proposal's "
                "research_intent. For any value other than address_observed_failure, the "
                "observed_failure field states the grounding that intent requires instead of "
                "a failure."
            ),
        }
        result["required"] = [*result["required"], "research_intent"]

    elif annotation is HypothesisCritiqueDecision:
        _require_nonempty_array(properties, "reasons")
        properties["connected_to_observed_failure"] = {
            **properties["connected_to_observed_failure"],
            "description": GROUNDING_CRITERION_DESCRIPTION,
        }

    elif annotation is HypothesisResolutionDecision:
        _require_nonempty_array(properties, "reasons")

    elif annotation is HypothesisResolution:
        _require_nonempty_array(properties, "evidence_references")

    elif annotation is ResearchFinding:
        _require_nonempty_array(properties, "evidence_references")
        _add_numeric_bounds(properties["generation_number"], minimum=0)
        _add_numeric_bounds(properties["confidence"], minimum=0, maximum=1)

    elif annotation is ProblemFieldResolution:
        for name in ("field_path", "source_reference", "supporting_excerpt"):
            properties[name]["minLength"] = 1

    elif annotation is ResultAnalysisOutput:
        properties["uncertainty"]["minLength"] = 1

    elif annotation is ProblemSpec:
        _require_nonempty_array(properties, "modalities")
        _add_numeric_bounds(properties["target_improvement"], minimum=0)

    elif annotation is DatasetSpec:
        _require_nonempty_array(properties, "splits")

    elif annotation is SplitSpec:
        _add_numeric_bounds(properties["fold"], minimum=0)

    elif annotation is ValidationPolicy:
        _require_nonempty_array(properties, "exploration_split_names")
        _require_nonempty_array(properties, "finalist_seeds")
        _add_numeric_bounds(properties["folds"], minimum=1)
        _add_numeric_bounds(properties["deterministic_fold_seed"], minimum=0)
        _add_numeric_bounds(properties["bootstrap_samples"], minimum=0)
        all_of.append({
            "if": {
                "properties": {"generate_confirmation_folds": {"const": True}},
                "required": ["generate_confirmation_folds"],
            },
            "then": {
                "properties": {
                    "confirmation_split_names": {"const": []},
                    "folds": {"minimum": 2},
                }
            },
        })
        all_of.append({
            "if": {
                "properties": {"generate_confirmation_folds": {"const": False}},
                "required": ["generate_confirmation_folds"],
            },
            "then": {
                "properties": {"confirmation_split_names": {"minItems": 1}}
            },
        })

    elif annotation is FinalTestPolicy:
        all_of.append({
            "if": {"properties": {"disabled": {"const": True}}, "required": ["disabled"]},
            "then": {"properties": {"split_names": {"maxItems": 0}, "max_evaluations": {"const": 0}}},
            "else": {"properties": {"split_names": {"minItems": 1}, "max_evaluations": {"minimum": 1}}},
        })
        properties["frozen_until_selection_sealed"] = {
            "type": "boolean", "const": True
        }

    elif annotation is BudgetEnvelope:
        _require_nonempty_array(properties, "limits")
        _add_numeric_bounds(properties["max_jobs"], minimum=1)
        _add_numeric_bounds(properties["max_concurrency"], minimum=1)
        _add_numeric_bounds(
            properties["exploration_reserve_fraction"], minimum=0, maximum=1
        )

    elif annotation is TrainingConstraints:
        _add_numeric_bounds(properties["max_epochs"], minimum=1)
        _add_numeric_bounds(properties["max_steps"], minimum=1)
        _add_numeric_bounds(properties["max_wall_time_seconds_per_run"], minimum=0)

    elif annotation is DeploymentConstraints:
        for name in (
            "max_inference_latency_ms", "max_inference_memory_bytes",
            "max_checkpoint_bytes",
        ):
            _add_numeric_bounds(properties[name], minimum=0)

    elif annotation is HardwareLimits:
        for name in (
            "accelerator_count", "accelerator_memory_bytes", "cpu_count",
            "cpu_memory_bytes", "disk_bytes",
        ):
            _add_numeric_bounds(properties[name], minimum=0)

    elif annotation is ResourceProfile:
        for name in properties:
            if name != "accelerator_type":
                _add_numeric_bounds(properties[name], minimum=0)

    if all_of:
        result["allOf"] = all_of
    return result


__all__ = [
    "CompositionAbstention", "CompositionAbstentionRecord",
    "CriticOutput", "CritiqueDecision", "DEFAULT_GENERATION_ALLOCATION",
    "EvidenceBudgetExecutor", "EvidenceQueryCache", "GenerationAllocation", "GenerationCategory", "IndependentCriticError",
    "INVESTIGATION_ROLES", "InvestigationOutput", "LLMClientResearchProvider",
    "LeakagePolicy", "ParentRecipeEvidence", "PlannerOutput", "ProblemCompilerOutput", "ProblemFieldResolution", "PromptAuditRecord", "ProposalLedgerOrigin",
    "PromptAuditSink", "RecordedResearchProvider", "ResearchCallCache", "ResearchEngine", "ResearchError",
    "ResearchFinding", "ResearchGeneration", "ResearchProvider", "ResearchProviderError",
    "ResearchProviderResponse", "ResearchRequest", "ResearchResponseError",
    "ResearchResponseValidationError", "ResearchPlanValidationError", "ResearchSynthesisValidationError",
    "ResearchRepairValidationError",
    "SecretLeakageError",
    "ResearchTokenBudgetError",
    "ResearchRole", "ResultAnalysisOutput", "TestLeakageError",
    "deduplicate_and_validate_proposals", "evidence_allowlist_for", "json_schema_for",
    "problem_context_reference_id", "trainer_adapter_context_reference_id",
    "reconcile_explicit_problem_configuration", "research_request_fingerprint",
    "restore_redacted_explicit_problem_configuration",
    "validate_explicit_problem_configuration", "vague_proposal_reason",
]
