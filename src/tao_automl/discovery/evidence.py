# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provenance-bearing evidence providers and the final-test firewall."""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable
from urllib.parse import quote, urlsplit

from tao_automl.discovery.adapter import (
    AdapterError, BatchSourceNotApplicable, CommandTrainerAdapter, TrainerAdapter,
)
from tao_automl.discovery.leakage import (
    TEST_NAMESPACE_KEYS,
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
from tao_automl.discovery.schema import (
    SchemaValidationError,
    SourceEvidenceAttestation,
    SplitPurpose,
    StrictSchema,
    canonical_hash,
    canonical_json,
)
from tao_automl.discovery.source_evidence_safety import (
    PROJECTION_FIELD,
    SOURCE_DISPLAY_PROTOCOL,
    SourceDisplayProjection,
    project_source_excerpt,
)


class EvidenceError(RuntimeError):
    """Evidence could not be loaded or did not have valid provenance."""


class EvidenceLeakageError(EvidenceError):
    """Test-derived evidence attempted to cross a pre-final boundary."""


class EvidenceRetrievalError(EvidenceError):
    """A connector failure with credential-safe, structured diagnostics.

    Diagnostics describe transport, never scientific evidence or measured cost.
    Raw provider exceptions, request text, URLs and response bodies are excluded.
    """

    def __init__(self, diagnostic: Mapping[str, Any]):
        """Retain the wrapper's closed-vocabulary diagnostic, not provider text."""
        self.diagnostic = dict(diagnostic)
        detail = ", ".join(f"{key}={value}" for key, value in self.diagnostic.items())
        super().__init__(f"registered evidence connector retrieval failed ({detail})")


SOURCE_LOCATION_PROTOCOL = "adapter-source-relative-location-v1"


def source_evidence_location(
    source_root: str | Path, revision: str, relative_path: str = "",
    *, forbidden_tokens: Sequence[str] = (),
) -> str:
    """Project a declared source coordinate, never an arbitrary evidence path.

    Built-in producers call this only with their adapter/typed repository root;
    they still authenticate source bytes and keep the exact root in the durable
    contract/attestation. It grants no provenance or leakage exemption. Relative
    file names remain visible and all ordinary content/taint checks still run.
    Explicit holdout/measurement semantics in the root itself remain visible.
    """
    root = str(source_root)
    path = Path(root)
    relative = Path(relative_path)
    if (not path.is_absolute() or ".." in path.parts or not revision
            or relative.is_absolute() or ".." in relative.parts):
        raise EvidenceError("declared absolute source root and confined relative coordinate required")
    location = str(path / relative) if relative_path else root
    if (_strong_test_marker(root) or contains_generic_scoped_measurement_text(root)
            or any(_text_test_marker(part) for part in path.parts)
            or _text_test_marker(relative_path)
            or any(token.casefold() in location.casefold() for token in forbidden_tokens if token)):
        # Do not hide a test-checkpoint directory or an explicit held-out path.
        return location
    identity = canonical_hash({
        "protocol": SOURCE_LOCATION_PROTOCOL, "source_root": root, "revision": revision,
    })
    return f"trainer-source://{identity}/{quote(relative_path, safe='/')}"


class EvidenceKind(str, Enum):
    """Provenance categories understood by the generic evidence layer."""

    PROBLEM_CONTRACT = "problem_contract"
    REPOSITORY_SOURCE = "repository_source"
    REPOSITORY_DOCUMENTATION = "repository_documentation"
    TRAINER_CONFIGURATION = "trainer_configuration"
    TRAINER_SCHEMA = "trainer_schema"
    BASELINE = "baseline"
    BASELINE_RESULT = "baseline"  # compatibility alias
    PRIOR_EXPERIMENT = "prior_experiment"
    METRIC_REPORT = "metric_report"
    FAILURE_SLICE_REPORT = "failure_slice_report"
    USER_DOCUMENT = "user_document"
    EXTERNAL_LITERATURE = "external_literature"
    LITERATURE = "external_literature"  # concise compatibility alias
    INTERNAL_SEARCH = "internal_search"
    HARDWARE_PROFILE = "hardware_profile"
    DEPLOYMENT_CONTRACT = "deployment_contract"
    TEST_RESULT = "test_result"


class EvidenceView(str, Enum):
    """The consumer boundary for an evidence packet."""

    PRE_FINAL = "pre_final"
    CONTEXT_BUILDING = "context_building"
    DIAGNOSIS = "diagnosis"
    PROPOSAL = "proposal"
    CRITIQUE = "critique"
    SCREENING = "screening"
    PROMOTION = "promotion"
    COMPOSITION = "composition"
    HPO = "hpo"
    CHECKPOINT_SELECTION = "checkpoint_selection"
    FINAL_EVALUATION = "final_evaluation"
    AUDIT = "audit"

    @property
    def is_pre_final(self) -> bool:
        """Return whether this consumer must remain final-holdout blind."""
        return self not in {EvidenceView.FINAL_EVALUATION, EvidenceView.AUDIT}


class LeakagePolicy(str, Enum):
    """Fail-closed action for forbidden evidence at pre-final boundaries."""

    REJECT = "reject"
    REDACT = "redact"


@dataclass(frozen=True, slots=True)
class EvidenceProvenance(StrictSchema):
    """Portable source, revision, retrieval, license, and reuse metadata."""

    source_title: str
    source_location: str
    publication_or_modification_date: str | None
    revision_or_commit: str | None
    retrieved_at: dt.datetime
    license: str | None
    reuse_information: str


@dataclass(frozen=True, slots=True)
class EvidenceRecord(StrictSchema):
    """An immutable evidence finding with enough provenance to audit reuse."""

    record_id: str
    kind: EvidenceKind
    title: str
    location: str
    excerpt: str = ""
    structured_finding: Mapping[str, Any] = field(default_factory=dict)
    relevance: str = ""
    publication_or_modification_date: str | None = None
    revision_or_commit: str | None = None
    retrieved_at: dt.datetime = field(default_factory=lambda: dt.datetime.now(dt.timezone.utc))
    license: str | None = None
    reuse_information: str = ""
    split_purposes: tuple[SplitPurpose, ...] = ()
    derived_from_record_ids: tuple[str, ...] = ()
    contains_holdout_data: bool = False
    source_attestation: SourceEvidenceAttestation | None = None
    content_hash: str = ""

    def __post_init__(self) -> None:
        """Validate provenance, split taint, and immutable content identity."""
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,254}", self.record_id):
            raise SchemaValidationError("evidence.record_id must be a portable identifier")
        if not isinstance(self.kind, EvidenceKind):
            raise SchemaValidationError("evidence.kind must be an EvidenceKind")
        for name in ("title", "location", "relevance"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or "\x00" in value:
                raise SchemaValidationError(f"evidence.{name} must be a non-empty string")
        if not self.excerpt and not self.structured_finding:
            raise SchemaValidationError("evidence must include an excerpt or structured finding")
        object.__setattr__(self, "structured_finding", _freeze_mapping(self.structured_finding))
        if self.retrieved_at.tzinfo is None or self.retrieved_at.utcoffset() is None:
            raise SchemaValidationError("evidence.retrieved_at must be timezone-aware")
        if len(self.split_purposes) != len(set(self.split_purposes)):
            raise SchemaValidationError("evidence.split_purposes must be unique")
        if any(not isinstance(item, SplitPurpose) for item in self.split_purposes):
            raise SchemaValidationError("evidence.split_purposes must contain SplitPurpose values")
        if self.source_attestation is not None and not isinstance(
            self.source_attestation, SourceEvidenceAttestation
        ):
            raise SchemaValidationError(
                "evidence.source_attestation must be a SourceEvidenceAttestation"
            )
        if len(self.derived_from_record_ids) != len(set(self.derived_from_record_ids)):
            raise SchemaValidationError("evidence.derived_from_record_ids must be unique")
        for record_id in self.derived_from_record_ids:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,254}", record_id):
                raise SchemaValidationError(
                    "evidence.derived_from_record_ids must contain portable identifiers"
                )
            if record_id == self.record_id:
                raise SchemaValidationError("evidence cannot derive from itself")
        parsed = urlsplit(self.location)
        if parsed.username or parsed.password:
            raise SchemaValidationError("evidence.location must not contain credentials")
        actual = canonical_hash({
            item.name: getattr(self, item.name)
            for item in fields(self) if item.name not in {"content_hash", "retrieved_at"}
        })
        if self.content_hash and self.content_hash != actual:
            raise SchemaValidationError("evidence.content_hash does not match record content")
        object.__setattr__(self, "content_hash", actual)

    @property
    def provenance(self) -> EvidenceProvenance:
        """Return the provenance-only view of this evidence record."""
        return EvidenceProvenance(
            source_title=self.title,
            source_location=self.location,
            publication_or_modification_date=self.publication_or_modification_date,
            revision_or_commit=self.revision_or_commit,
            retrieved_at=self.retrieved_at,
            license=self.license,
            reuse_information=self.reuse_information,
        )

    @property
    def selection_safe(self) -> bool:
        """Return whether this record is safe before final selection."""
        return not contains_test_information(self)

    def redacted(self) -> "EvidenceRecord":
        """Remove every content- and location-bearing field from holdout evidence."""
        return EvidenceRecord(
            # IDs are provider-controlled and can themselves contain a metric
            # value or private dataset name.  Preserve only an opaque audit
            # handle in a prompt-facing redacted view.
            record_id=f"redacted:{self.content_hash[:24]}",
            kind=self.kind,
            title="Redacted final-holdout evidence",
            location="redacted://final-holdout",
            excerpt="[REDACTED: final-holdout evidence is unavailable before selection is sealed]",
            structured_finding={"redacted": True},
            relevance="Presence recorded for audit; contents unavailable to this evidence view.",
            publication_or_modification_date=None,
            revision_or_commit=None,
            retrieved_at=self.retrieved_at,
            license=None,
            reuse_information="No content exposed.",
            # This object is a prompt-safe projection, not the durable source
            # record. The title/sentinel records that redaction occurred; do
            # not forward structural taint flags that the prompt firewall must
            # correctly reject on ordinary provider records.
            split_purposes=(),
            derived_from_record_ids=(),
            contains_holdout_data=False,
        )


@dataclass(frozen=True, slots=True)
class EvidenceQuery(StrictSchema):
    """Typed request for evidence scoped to one workflow consumer."""

    problem_fingerprint: str
    view: EvidenceView
    allowed_kinds: tuple[EvidenceKind, ...] = ()
    selection_sealed: bool = False
    consumer_role: str = "unspecified"
    generation_number: int = 0
    topics: tuple[str, ...] = ()
    residual_context: Mapping[str, Any] = field(default_factory=dict)
    max_records: int = 512
    max_total_bytes: int = 16_777_216

    def __post_init__(self) -> None:
        """Validate the evidence view and final-selection capability."""
        if not self.problem_fingerprint:
            raise SchemaValidationError("evidence query needs a problem fingerprint")
        if not isinstance(self.view, EvidenceView):
            raise SchemaValidationError("evidence query view must be an EvidenceView")
        if any(not isinstance(kind, EvidenceKind) for kind in self.allowed_kinds):
            raise SchemaValidationError("evidence query allowed_kinds must contain EvidenceKind values")
        if self.view == EvidenceView.FINAL_EVALUATION and not self.selection_sealed:
            raise EvidenceLeakageError("final-evaluation evidence is locked until selection is sealed")
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]{0,127}", self.consumer_role):
            raise SchemaValidationError("evidence query consumer_role must be a portable identifier")
        if (
            isinstance(self.generation_number, bool)
            or not isinstance(self.generation_number, int)
            or self.generation_number < 0
        ):
            raise SchemaValidationError("evidence query generation_number must be non-negative")
        if len(self.topics) > 32 or len(self.topics) != len(set(self.topics)):
            raise SchemaValidationError("evidence query topics must be unique and contain at most 32 items")
        for topic in self.topics:
            if (
                not isinstance(topic, str)
                or not topic.strip()
                or len(topic) > 512
                or "\x00" in topic
            ):
                raise SchemaValidationError(
                    "evidence query topics must be non-empty strings of at most 512 characters"
                )
        residual = _freeze_mapping(self.residual_context)
        if len(canonical_json(residual).encode("utf-8")) > 32_768:
            raise SchemaValidationError("evidence query residual_context exceeds 32768 bytes")
        object.__setattr__(self, "residual_context", residual)
        for name in ("max_records", "max_total_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise SchemaValidationError(f"evidence query {name} must be a positive integer")


@runtime_checkable
class EvidenceProvider(Protocol):
    """Extensible evidence source; external search integrations implement this."""

    @property
    def provider_id(self) -> str:
        """Return the stable identifier for this evidence provider."""
        raise NotImplementedError

    @property
    def configuration_fingerprint(self) -> str:
        """Return a canonical SHA-256 identity for all retrieval configuration."""
        raise NotImplementedError

    @property
    def cost_contract_fingerprint(self) -> str:
        """Return a canonical SHA-256 identity for query-cost semantics."""
        raise NotImplementedError

    def collect(self, query: EvidenceQuery) -> tuple[EvidenceRecord, ...]:
        """Return immutable records allowed by the typed query."""
        raise NotImplementedError

    def maximum_query_cost(
        self, query: EvidenceQuery, approved_dimensions: tuple[str, ...],
    ) -> Mapping[str, float]:
        """Return a pure, pre-retrieval upper bound for every approved dimension."""
        raise NotImplementedError


def _zero_query_cost(
    _provider: EvidenceProvider,
    _query: EvidenceQuery,
    approved_dimensions: Sequence[str],
) -> Mapping[str, float]:
    """Return an explicit zero bound for deterministic local providers."""
    return MappingProxyType({name: 0.0 for name in approved_dimensions})


_ZERO_QUERY_COST_FINGERPRINT = canonical_hash({
    "version": 1,
    "cost_contract": "explicit_zero_for_every_approved_dimension",
})


def _zero_query_cost_fingerprint(_provider: EvidenceProvider) -> str:
    return _ZERO_QUERY_COST_FINGERPRINT


def _normalize_query_cost(
    value: Mapping[str, float],
    approved_dimensions: Sequence[str],
    *,
    provider_id: str,
    label: str,
) -> Mapping[str, float]:
    """Validate one complete provider cost declaration without filling omissions."""
    dimensions = tuple(approved_dimensions)
    if not dimensions or len(dimensions) != len(set(dimensions)) or any(
        not isinstance(name, str) or not name for name in dimensions
    ):
        raise EvidenceError("approved evidence-query budget dimensions are invalid")
    if not isinstance(value, Mapping):
        raise EvidenceError(
            f"evidence provider {provider_id!r} {label} must be a mapping"
        )
    if set(value) != set(dimensions):
        missing = sorted(set(dimensions) - set(value))
        unexpected = sorted(set(value) - set(dimensions))
        details = []
        if missing:
            details.append("missing " + ", ".join(missing))
        if unexpected:
            details.append("unapproved " + ", ".join(unexpected))
        raise EvidenceError(
            f"evidence provider {provider_id!r} {label} must declare every and "
            "only approved budget dimension (" + "; ".join(details) + ")"
        )
    normalized: dict[str, float] = {}
    for name in dimensions:
        amount = value[name]
        if (
            isinstance(amount, bool)
            or not isinstance(amount, (int, float))
            or not math.isfinite(float(amount))
            or float(amount) < 0
        ):
            raise EvidenceError(
                f"evidence provider {provider_id!r} {label} has an invalid "
                f"amount for {name!r}"
            )
        normalized[name] = float(amount)
    return MappingProxyType(normalized)


def evidence_provider_query_cost_bound(
    provider: EvidenceProvider,
    query: EvidenceQuery,
    approved_dimensions: Sequence[str],
) -> Mapping[str, float]:
    """Resolve a complete upper bound before invoking a dynamic provider."""
    resolver = getattr(provider, "maximum_query_cost", None)
    if not callable(resolver):
        raise EvidenceError(
            f"dynamic evidence provider {provider.provider_id!r} has no "
            "maximum_query_cost contract"
        )
    value = resolver(query, tuple(approved_dimensions))
    return _normalize_query_cost(
        value,
        approved_dimensions,
        provider_id=provider.provider_id,
        label="maximum_query_cost",
    )


def evidence_provider_measured_query_cost(
    provider: EvidenceProvider,
    query: EvidenceQuery,
    approved_dimensions: Sequence[str],
) -> Mapping[str, float] | None:
    """Return exact post-call usage when a connector exposes a trusted receipt."""
    resolver = getattr(provider, "measured_query_cost", None)
    if not callable(resolver):
        return None
    value = resolver(query, tuple(approved_dimensions))
    if value is None:
        return None
    return _normalize_query_cost(
        value,
        approved_dimensions,
        provider_id=provider.provider_id,
        label="measured_query_cost",
    )


class StaticEvidenceProvider:
    """A deterministic provider useful for recorded evidence and tests."""

    def __init__(self, provider_id: str, records: Iterable[EvidenceRecord]):
        self._provider_id = provider_id
        self._records = tuple(records)
        validate_evidence_provenance(self._records)
        self._configuration_fingerprint = canonical_hash({
            "provider_id": provider_id,
            "records": [record.content_hash for record in self._records],
            "cost_contract": _ZERO_QUERY_COST_FINGERPRINT,
        })

    @property
    def provider_id(self) -> str:
        """Return the configured provider identifier."""
        return self._provider_id

    maximum_query_cost = _zero_query_cost
    cost_contract_fingerprint = property(_zero_query_cost_fingerprint)

    @property
    def configuration_fingerprint(self) -> str:
        """Bind static records and their explicit-zero cost contract."""
        return self._configuration_fingerprint

    def collect(self, query: EvidenceQuery) -> tuple[EvidenceRecord, ...]:
        """Return configured records filtered to the requested kinds."""
        return _allowed_kinds(self._records, query.allowed_kinds)


class RepositoryEvidenceProvider:
    """Read allowlisted repository evidence through an exact trainer adapter."""

    _DOC_SUFFIXES = {".md", ".rst", ".txt"}
    _CONFIG_SUFFIXES = {".cfg", ".ini", ".json", ".toml", ".yaml", ".yml"}

    def __init__(
        self,
        adapter: TrainerAdapter,
        *,
        include_patterns: Sequence[str],
        license: str,
        provider_id: str = "repository",
        max_records: int = 500,
        max_file_bytes: int = 256_000,
    ):
        # pylint: disable=redefined-builtin
        # Both limits are security boundaries and must reject bool-as-int and
        # every non-positive or non-integral representation independently.
        # pylint: disable=too-many-boolean-expressions
        if not isinstance(adapter, TrainerAdapter):
            raise EvidenceError(
                "repository provider requires a TrainerAdapter-bound source identity"
            )
        self.adapter = adapter
        self.root = adapter.source_root.expanduser().resolve()
        self.revision = adapter.source_revision
        self.include_patterns = tuple(include_patterns)
        self.license = license
        self._provider_id = provider_id
        self.max_records = max_records
        self.max_file_bytes = max_file_bytes
        if not self.root.is_dir() or not self.revision or not include_patterns or not license:
            raise EvidenceError(
                "repository provider requires an adapter, patterns, and license"
            )
        if (
            isinstance(max_records, bool)
            or not isinstance(max_records, int)
            or max_records <= 0
            or isinstance(max_file_bytes, bool)
            or not isinstance(max_file_bytes, int)
            or max_file_bytes <= 0
        ):
            raise EvidenceError("repository provider limits must be positive integers")
        self._configuration_fingerprint = canonical_hash({
            "provider_id": provider_id,
            "adapter_fingerprint": adapter.spec.canonical_fingerprint,
            "include_patterns": self.include_patterns,
            "license": license,
            "max_records": max_records,
            "max_file_bytes": max_file_bytes,
            "source_display_protocol": SOURCE_DISPLAY_PROTOCOL,
            "source_location_protocol": SOURCE_LOCATION_PROTOCOL,
            "cost_contract": _ZERO_QUERY_COST_FINGERPRINT,
        })

    @property
    def provider_id(self) -> str:
        """Return the configured repository provider identifier."""
        return self._provider_id

    maximum_query_cost = _zero_query_cost
    cost_contract_fingerprint = property(_zero_query_cost_fingerprint)

    @property
    def configuration_fingerprint(self) -> str:
        """Bind repository selection, source identity, limits, and cost."""
        return self._configuration_fingerprint

    def collect(self, query: EvidenceQuery) -> tuple[EvidenceRecord, ...]:
        """Read source, documentation, and config with pinned provenance."""
        try:
            if not _uses_stock_source_batch(self.adapter):
                self.adapter.verify_source_revision()
        except (AdapterError, OSError, RuntimeError, ValueError) as exc:
            raise EvidenceError(
                f"repository source identity could not be verified: {exc}"
            ) from exc
        paths: set[Path] = set()
        for pattern in self.include_patterns:
            candidate_pattern = Path(pattern)
            if candidate_pattern.is_absolute() or ".." in candidate_pattern.parts:
                raise EvidenceError(f"unsafe repository evidence pattern: {pattern!r}")
            for candidate in self.root.glob(pattern):
                resolved = _confined_file(candidate, self.root)
                if resolved.is_file():
                    paths.add(resolved)
        if len(paths) > self.max_records:
            raise EvidenceError("repository evidence exceeded its record limit")
        selected = sorted(paths)
        if not selected and _uses_stock_source_batch(self.adapter):
            try:
                self.adapter.verify_source_revision()
            except (AdapterError, OSError, RuntimeError, ValueError) as exc:
                raise EvidenceError(f"repository source identity could not be verified: {exc}") from exc
        metadata = {path: path.stat() for path in selected}
        for path, file_stat in metadata.items():
            if file_stat.st_size > self.max_file_bytes:
                raise EvidenceError(f"repository evidence file exceeds byte limit: {path}")
        batch = _read_source_batch(
            self.adapter, tuple(path.relative_to(self.root).as_posix() for path in selected),
        )
        records = []
        for path in selected:
            stat = metadata[path]
            relative = path.relative_to(self.root).as_posix()
            try:
                raw, attestation = (batch[relative] if batch is not None
                                    else self.adapter.read_authenticated_source(relative))
                if len(raw) > self.max_file_bytes:
                    raise AdapterError("repository evidence file exceeds byte limit")
                excerpt = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            except (AdapterError, OSError, RuntimeError, ValueError) as exc:
                raise EvidenceError(
                    f"repository evidence could not authenticate {relative!r}: {exc}"
                ) from exc
            suffix = path.suffix.lower()
            if suffix in self._DOC_SUFFIXES:
                kind = EvidenceKind.REPOSITORY_DOCUMENTATION
            elif suffix in self._CONFIG_SUFFIXES:
                kind = (
                    EvidenceKind.TRAINER_SCHEMA
                    if "schema" in path.stem.casefold()
                    else EvidenceKind.TRAINER_CONFIGURATION
                )
            else:
                kind = EvidenceKind.REPOSITORY_SOURCE
            record = EvidenceRecord(
                record_id=_record_id(self.provider_id, relative, self.revision),
                kind=kind,
                title=relative,
                location=source_evidence_location(self.root, self.revision, relative),
                excerpt=excerpt,
                relevance="Allowlisted trainer repository evidence.",
                publication_or_modification_date=_mtime_iso(stat),
                revision_or_commit=self.revision,
                license=self.license,
                reuse_information="Repository content; preserve declared license and attribution.",
                source_attestation=attestation,
            )
            if kind == EvidenceKind.REPOSITORY_SOURCE:
                excerpt, projection = project_source_excerpt(raw)
                if projection is not None:
                    # Quarantine must not launder final-holdout information
                    # carried on a removed line into selection-safe context.
                    record = replace(
                        record, excerpt=excerpt,
                        structured_finding={PROJECTION_FIELD: projection.to_dict()},
                        contains_holdout_data=contains_test_information(record),
                        content_hash="",
                    )
            records.append(record)
        validate_evidence_provenance(records)
        if batch is None:
            validate_source_evidence_attestations(records, self.adapter, require_all=True)
        else:
            for record in records:
                if record.kind == EvidenceKind.REPOSITORY_SOURCE:
                    _validate_source_record(record, self.adapter, batch[record.title])
        return _allowed_kinds(records, query.allowed_kinds)


class TrainerConfigEvidenceProvider:
    """Expose a resolved trainer config/schema as structured evidence."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        location: str,
        revision: str,
        provider_id: str = "trainer-config",
        kind: EvidenceKind = EvidenceKind.TRAINER_CONFIGURATION,
    ):
        if kind not in {EvidenceKind.TRAINER_CONFIGURATION, EvidenceKind.TRAINER_SCHEMA}:
            raise EvidenceError("trainer config provider kind must be configuration or schema")
        canonical_json(config)
        self.config = _freeze_mapping(config)
        self.location = location
        self.revision = revision
        self.kind = kind
        self._provider_id = provider_id
        self._configuration_fingerprint = canonical_hash({
            "provider_id": provider_id,
            "config": self.config,
            "location": location,
            "revision": revision,
            "kind": kind,
            "cost_contract": _ZERO_QUERY_COST_FINGERPRINT,
        })

    @property
    def provider_id(self) -> str:
        """Return the trainer-config provider identifier."""
        return self._provider_id

    maximum_query_cost = _zero_query_cost
    cost_contract_fingerprint = property(_zero_query_cost_fingerprint)

    @property
    def configuration_fingerprint(self) -> str:
        """Bind the exact trainer configuration evidence and zero cost."""
        return self._configuration_fingerprint

    def collect(self, query: EvidenceQuery) -> tuple[EvidenceRecord, ...]:
        """Return the resolved configuration or schema as one record."""
        record = EvidenceRecord(
            record_id=_record_id(self.provider_id, self.location, self.revision),
            kind=self.kind,
            title="Resolved trainer configuration" if self.kind == EvidenceKind.TRAINER_CONFIGURATION else "Trainer schema",
            location=self.location,
            structured_finding=self.config,
            relevance="Declares trainer behavior and currently available configuration surfaces.",
            revision_or_commit=self.revision,
            reuse_information="User/trainer-provided configuration; no external code copied.",
        )
        return _allowed_kinds((record,), query.allowed_kinds)


class PriorResultsEvidenceProvider:
    """Read baseline/prior experiment JSON or JSONL with an explicit split label."""

    def __init__(
        self,
        path: str | Path,
        *,
        split_purposes: Sequence[SplitPurpose],
        kind: EvidenceKind = EvidenceKind.PRIOR_EXPERIMENT,
        provider_id: str = "prior-results",
    ):
        if kind not in {EvidenceKind.BASELINE_RESULT, EvidenceKind.PRIOR_EXPERIMENT}:
            raise EvidenceError("prior-results kind must be baseline_result or prior_experiment")
        if not split_purposes:
            raise EvidenceError("prior results require explicit split purposes")
        self.path = Path(path).expanduser().resolve()
        self.split_purposes = tuple(split_purposes)
        self.kind = kind
        self._provider_id = provider_id
        self._configuration_fingerprint = canonical_hash({
            "provider_id": provider_id,
            "path": str(self.path),
            "split_purposes": self.split_purposes,
            "kind": kind,
            "cost_contract": _ZERO_QUERY_COST_FINGERPRINT,
        })

    @property
    def provider_id(self) -> str:
        """Return the prior-results provider identifier."""
        return self._provider_id

    maximum_query_cost = _zero_query_cost
    cost_contract_fingerprint = property(_zero_query_cost_fingerprint)

    @property
    def configuration_fingerprint(self) -> str:
        """Bind the prior-results source contract and zero query cost."""
        return self._configuration_fingerprint

    def collect(self, query: EvidenceQuery) -> tuple[EvidenceRecord, ...]:
        """Load split-tainted prior measurements from JSON or JSONL."""
        findings = _read_json_records(self.path)
        stat = self.path.stat()
        records = tuple(
            EvidenceRecord(
                record_id=_record_id(self.provider_id, str(self.path), str(index)),
                kind=self.kind,
                title=f"{self.kind.value} record {index}",
                location=f"{self.path}#{index}",
                structured_finding=finding,
                relevance="Measured historical behavior for the declared split contract.",
                publication_or_modification_date=_mtime_iso(stat),
                reuse_information="Measured result; no source code reused.",
                split_purposes=self.split_purposes,
                contains_holdout_data=any(item.is_test for item in self.split_purposes),
            )
            for index, finding in enumerate(findings)
        )
        validate_evidence_provenance(records)
        return _allowed_kinds(records, query.allowed_kinds)


class MetricReportEvidenceProvider:
    """Read one metric/failure report under an explicit dataset purpose."""

    def __init__(
        self,
        path: str | Path,
        *,
        split_purposes: Sequence[SplitPurpose],
        failure_slices: bool = False,
        provider_id: str = "metric-report",
    ):
        if not split_purposes:
            raise EvidenceError("metric reports require explicit split purposes")
        self.path = Path(path).expanduser().resolve()
        self.split_purposes = tuple(split_purposes)
        self.failure_slices = failure_slices
        self._provider_id = provider_id
        self._configuration_fingerprint = canonical_hash({
            "provider_id": provider_id,
            "path": str(self.path),
            "split_purposes": self.split_purposes,
            "failure_slices": failure_slices,
            "cost_contract": _ZERO_QUERY_COST_FINGERPRINT,
        })

    @property
    def provider_id(self) -> str:
        """Return the metric-report provider identifier."""
        return self._provider_id

    maximum_query_cost = _zero_query_cost
    cost_contract_fingerprint = property(_zero_query_cost_fingerprint)

    @property
    def configuration_fingerprint(self) -> str:
        """Bind the metric-report source contract and zero query cost."""
        return self._configuration_fingerprint

    def collect(self, query: EvidenceQuery) -> tuple[EvidenceRecord, ...]:
        """Load one split-tainted metric or failure-slice report."""
        findings = _read_json_records(self.path)
        stat = self.path.stat()
        kind = EvidenceKind.FAILURE_SLICE_REPORT if self.failure_slices else EvidenceKind.METRIC_REPORT
        record = EvidenceRecord(
            record_id=_record_id(self.provider_id, str(self.path), canonical_hash(findings)),
            kind=kind,
            title=self.path.name,
            location=str(self.path),
            structured_finding={"records": findings},
            relevance="Measured metrics or residual failure slices for the declared split.",
            publication_or_modification_date=_mtime_iso(stat),
            reuse_information="Measured report; no source code reused.",
            split_purposes=self.split_purposes,
            contains_holdout_data=any(item.is_test for item in self.split_purposes),
        )
        validate_evidence_provenance((record,))
        return _allowed_kinds((record,), query.allowed_kinds)


class UserDocumentEvidenceProvider:
    """Read explicitly supplied UTF-8 documents with caller-assigned split taint."""

    def __init__(
        self,
        paths: Sequence[str | Path],
        *,
        split_purposes: Sequence[SplitPurpose] = (),
        provider_id: str = "user-documents",
        max_file_bytes: int = 1_000_000,
    ):
        self.paths = tuple(Path(path).expanduser().resolve() for path in paths)
        self.split_purposes = tuple(split_purposes)
        self._provider_id = provider_id
        self.max_file_bytes = max_file_bytes
        self._configuration_fingerprint = canonical_hash({
            "provider_id": provider_id,
            "paths": [str(path) for path in self.paths],
            "split_purposes": self.split_purposes,
            "max_file_bytes": max_file_bytes,
            "cost_contract": _ZERO_QUERY_COST_FINGERPRINT,
        })

    @property
    def provider_id(self) -> str:
        """Return the user-document provider identifier."""
        return self._provider_id

    maximum_query_cost = _zero_query_cost
    cost_contract_fingerprint = property(_zero_query_cost_fingerprint)

    @property
    def configuration_fingerprint(self) -> str:
        """Bind document paths, taint, limits, and zero query cost."""
        return self._configuration_fingerprint

    def collect(self, query: EvidenceQuery) -> tuple[EvidenceRecord, ...]:
        """Read bounded user-supplied documents with explicit split taint."""
        records = []
        for path in self.paths:
            if not path.is_file():
                raise EvidenceError(f"user document does not exist: {path}")
            stat = path.stat()
            if stat.st_size > self.max_file_bytes:
                raise EvidenceError(f"user document exceeds byte limit: {path}")
            record = EvidenceRecord(
                record_id=_record_id(self.provider_id, str(path), str(stat.st_mtime_ns)),
                kind=EvidenceKind.USER_DOCUMENT,
                title=path.name,
                location=str(path),
                excerpt=path.read_text(encoding="utf-8"),
                relevance="User-provided evidence document.",
                publication_or_modification_date=_mtime_iso(stat),
                reuse_information="User-provided content; reuse remains subject to its declared rights.",
                split_purposes=self.split_purposes,
                contains_holdout_data=any(item.is_test for item in self.split_purposes),
            )
            records.append(record)
        validate_evidence_provenance(records)
        return _allowed_kinds(records, query.allowed_kinds)


class SearchEvidenceProvider:
    """Provider-neutral hook for external literature or organization search.

    Connectors own authentication and retrieval. Core receives only immutable,
    provenance-bearing records and never depends on a particular search API.
    """

    def __init__(
        self,
        provider_id: str,
        kind: EvidenceKind,
        retrieve: Callable[[EvidenceQuery], Sequence[EvidenceRecord]],
        *,
        maximum_query_cost: (
            Mapping[str, float]
            | Callable[[EvidenceQuery, tuple[str, ...]], Mapping[str, float]]
            | None
        ) = None,
        measure_query_cost: (
            Callable[
                [EvidenceQuery, tuple[str, ...]], Mapping[str, float] | None
            ]
            | None
        ) = None,
        configuration_identity: str | None = None,
    ) -> None:
        if kind not in {EvidenceKind.EXTERNAL_LITERATURE, EvidenceKind.INTERNAL_SEARCH}:
            raise EvidenceError("search provider kind must be external_literature or internal_search")
        if not provider_id.strip() or not callable(retrieve):
            raise EvidenceError("search provider requires an ID and callable retriever")
        self._provider_id = provider_id
        self.kind = kind
        self.retrieve = retrieve
        self._maximum_query_cost = maximum_query_cost
        self._measure_query_cost = measure_query_cost
        if maximum_query_cost is not None and not (
            isinstance(maximum_query_cost, Mapping) or callable(maximum_query_cost)
        ):
            raise EvidenceError(
                "search provider maximum_query_cost must be a mapping or callable"
            )
        if measure_query_cost is not None and not callable(measure_query_cost):
            raise EvidenceError("search provider measure_query_cost must be callable")
        if configuration_identity is not None and (
            not isinstance(configuration_identity, str)
            or not configuration_identity.strip()
        ):
            raise EvidenceError(
                "search provider configuration_identity must be a non-empty string"
            )
        if maximum_query_cost is not None and configuration_identity is None:
            raise EvidenceError(
                "a bounded search provider requires configuration_identity"
            )
        cost_identity: Any
        if isinstance(maximum_query_cost, Mapping):
            canonical_json(maximum_query_cost)
            cost_identity = dict(maximum_query_cost)
        elif callable(maximum_query_cost):
            cost_identity = {"callable": configuration_identity}
        else:
            cost_identity = None
        self._cost_contract_fingerprint = canonical_hash({
            "version": 1,
            "configuration_identity": configuration_identity,
            "maximum_query_cost": cost_identity,
            "has_measured_usage": measure_query_cost is not None,
        })
        self._configuration_fingerprint = canonical_hash({
            "provider_id": provider_id,
            "kind": kind,
            "configuration_identity": configuration_identity,
            "cost_contract": self._cost_contract_fingerprint,
        })

    @property
    def provider_id(self) -> str:
        """Return the search connector provider identifier."""
        return self._provider_id

    @property
    def configuration_fingerprint(self) -> str:
        """Bind cache replay to the connector and its declared cost contract."""
        return self._configuration_fingerprint

    @property
    def cost_contract_fingerprint(self) -> str:
        """Bind maximum and measured connector-cost semantics."""
        return self._cost_contract_fingerprint

    def maximum_query_cost(
        self, query: EvidenceQuery, approved_dimensions: tuple[str, ...],
    ) -> Mapping[str, float]:
        """Return the configured pure upper bound without invoking retrieval."""
        resolver = self._maximum_query_cost
        if resolver is None:
            raise EvidenceError(
                f"dynamic evidence provider {self.provider_id!r} has no "
                "maximum_query_cost contract"
            )
        if callable(resolver):
            return resolver(query, approved_dimensions)
        return resolver

    def measured_query_cost(
        self, query: EvidenceQuery, approved_dimensions: tuple[str, ...],
    ) -> Mapping[str, float] | None:
        """Return a connector receipt, or request conservative bound accounting."""
        if self._measure_query_cost is None:
            return None
        return self._measure_query_cost(query, approved_dimensions)

    def collect(self, query: EvidenceQuery) -> tuple[EvidenceRecord, ...]:
        """Retrieve and provenance-check records from a connector callback."""
        records = tuple(self.retrieve(query))
        if any(record.kind != self.kind for record in records):
            raise EvidenceError(
                f"search provider {self.provider_id!r} returned a record of the wrong kind"
            )
        validate_evidence_provenance(records)
        return _allowed_kinds(records, query.allowed_kinds)


@dataclass(frozen=True, slots=True)
class RecordedEvidenceRoute(StrictSchema):
    """One deterministic, query-routed evidence connector response.

    Recorded routes provide a safe public-CLI integration and an auditable
    cache format for organization or literature connectors.  A live connector
    can implement :class:`EvidenceProvider` directly while using the same
    :class:`EvidenceQuery` contract.
    """

    roles: tuple[str, ...]
    records: tuple[EvidenceRecord, ...]
    generations: tuple[int, ...] = ()
    topic_tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Require explicit role routing and bounded, deterministic selectors."""
        if not self.roles or len(self.roles) != len(set(self.roles)):
            raise SchemaValidationError(
                "recorded evidence route roles must be non-empty and unique"
            )
        for role in self.roles:
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]{0,127}", role):
                raise SchemaValidationError(
                    "recorded evidence route roles must be portable identifiers"
                )
        if len(self.generations) != len(set(self.generations)) or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in self.generations
        ):
            raise SchemaValidationError(
                "recorded evidence route generations must be unique non-negative integers"
            )
        if len(self.topic_tags) != len(set(self.topic_tags)):
            raise SchemaValidationError(
                "recorded evidence route topic_tags must be unique"
            )
        for topic in self.topic_tags:
            if not isinstance(topic, str) or not topic.strip() or len(topic) > 512:
                raise SchemaValidationError(
                    "recorded evidence route topic_tags must be non-empty strings "
                    "of at most 512 characters"
                )
        if not self.records:
            raise SchemaValidationError(
                "recorded evidence route records must not be empty"
            )
        validate_evidence_provenance(self.records)

    def matches(self, query: EvidenceQuery) -> bool:
        """Return whether this exact role/generation/topic route is selected."""
        if query.consumer_role not in self.roles:
            return False
        if self.generations and query.generation_number not in self.generations:
            return False
        if self.topic_tags:
            available = {topic.casefold() for topic in query.topics}
            if not available.intersection(topic.casefold() for topic in self.topic_tags):
                return False
        return True


class RoutedRecordedEvidenceProvider:
    """Deterministic generation-aware evidence provider for public workflows."""

    def __init__(
        self,
        provider_id: str,
        kind: EvidenceKind,
        routes: Sequence[RecordedEvidenceRoute],
    ) -> None:
        if kind not in {EvidenceKind.EXTERNAL_LITERATURE, EvidenceKind.INTERNAL_SEARCH}:
            raise EvidenceError(
                "routed recorded provider kind must be external_literature or internal_search"
            )
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]{0,127}", provider_id):
            raise EvidenceError("routed recorded provider ID must be portable")
        if not routes:
            raise EvidenceError("routed recorded provider requires at least one route")
        self._provider_id = provider_id
        self.kind = kind
        self.routes = tuple(routes)
        records = tuple(record for route in self.routes for record in route.records)
        if any(record.kind != kind for record in records):
            raise EvidenceError(
                f"routed recorded provider {provider_id!r} contains a record of the wrong kind"
            )
        # Reusing the same immutable record on several explicit routes is
        # allowed.  Conflicting content under one ID is not.
        identities: dict[str, str] = {}
        for record in records:
            prior = identities.setdefault(record.record_id, record.content_hash)
            if prior != record.content_hash:
                raise EvidenceError(
                    f"routed evidence record {record.record_id!r} has conflicting content"
                )
        validate_evidence_provenance(tuple({
            record.record_id: record for record in records
        }.values()))
        self._configuration_fingerprint = canonical_hash({
            "provider_id": provider_id,
            "kind": kind,
            "routes": self.routes,
            "cost_contract": _ZERO_QUERY_COST_FINGERPRINT,
        })

    @property
    def provider_id(self) -> str:
        """Return the configured connector identity."""
        return self._provider_id

    maximum_query_cost = _zero_query_cost
    cost_contract_fingerprint = property(_zero_query_cost_fingerprint)

    @property
    def configuration_fingerprint(self) -> str:
        """Bind workflow resume identity to every recorded route and record."""
        return self._configuration_fingerprint

    def collect(self, query: EvidenceQuery) -> tuple[EvidenceRecord, ...]:
        """Return only records explicitly routed to this typed query."""
        selected: dict[str, EvidenceRecord] = {}
        for route in self.routes:
            if not route.matches(query):
                continue
            for record in route.records:
                selected.setdefault(record.record_id, record)
        records = _allowed_kinds(tuple(selected.values()), query.allowed_kinds)
        validate_evidence_provenance(records)
        _enforce_query_bounds(records, query)
        return records


# Concise aliases for integrations that use the product requirement names.
ConfigEvidenceProvider = TrainerConfigEvidenceProvider
ReportEvidenceProvider = MetricReportEvidenceProvider


def validate_evidence_provenance(records: Iterable[EvidenceRecord]) -> None:
    """Fail closed on duplicate IDs and incomplete code provenance."""
    seen_ids: set[str] = set()
    seen_hashes: dict[str, str] = {}
    for record in records:
        if not isinstance(record, EvidenceRecord):
            raise EvidenceError(f"provider returned {type(record).__name__}, expected EvidenceRecord")
        if record.record_id in seen_ids:
            raise EvidenceError(f"duplicate evidence record ID: {record.record_id}")
        seen_ids.add(record.record_id)
        previous = seen_hashes.get(record.content_hash)
        if previous and previous != record.record_id:
            raise EvidenceError(
                f"duplicate evidence content under different IDs: {previous}, {record.record_id}"
            )
        seen_hashes[record.content_hash] = record.record_id
        if record.kind == EvidenceKind.REPOSITORY_SOURCE:
            missing = []
            if not record.revision_or_commit:
                missing.append("revision_or_commit")
            if not record.license:
                missing.append("license")
            if not record.reuse_information:
                missing.append("reuse_information")
            if missing:
                raise EvidenceError(
                    f"source evidence {record.record_id!r} lacks provenance: {', '.join(missing)}"
                )
            if (
                record.source_attestation is not None
                and record.revision_or_commit
                != record.source_attestation.source_revision
            ):
                raise EvidenceError(
                    f"source evidence {record.record_id!r} revision disagrees "
                    "with its typed attestation"
                )
        if record.kind in {EvidenceKind.LITERATURE, EvidenceKind.INTERNAL_SEARCH} and not (
            record.publication_or_modification_date or record.revision_or_commit
        ):
            raise EvidenceError(
                f"external evidence {record.record_id!r} needs a publication date or revision"
            )


def _uses_stock_source_batch(adapter: TrainerAdapter) -> bool:
    """Keep optional acceleration outside the runtime-checkable adapter protocol."""
    return (type(adapter) is CommandTrainerAdapter
            and adapter.source_revision.startswith("sha256:")
            and getattr(adapter.read_authenticated_sources, "__self__", None) is adapter
            and getattr(adapter.read_authenticated_sources, "__func__", None)
            is CommandTrainerAdapter.read_authenticated_sources)


def _read_source_batch(
    adapter: TrainerAdapter, paths: tuple[str, ...],
) -> dict[str, tuple[bytes, SourceEvidenceAttestation]] | None:
    if not _uses_stock_source_batch(adapter):
        return None
    if not paths:
        return {}
    try:
        authenticated = adapter.read_authenticated_sources(paths)
    except BatchSourceNotApplicable:
        # Known exclusions retain singular legacy semantics, not manifest
        # membership. Integrity failures never retry through this fallback.
        return None
    except (AdapterError, OSError, RuntimeError, ValueError) as exc:
        raise EvidenceError(f"source evidence failed adapter authentication: {exc}") from exc
    return dict(zip(paths, authenticated))


def validate_source_evidence_record(
    record: EvidenceRecord,
    adapter: TrainerAdapter,
) -> None:
    """Authenticate one repository-source record against an exact adapter.

    Merely serializing an attestation never grants authority.  This function
    resolves the operator-supplied adapter's current root and revision, reads
    the pinned blob again, and compares the record's exact UTF-8 bytes, path,
    revision, and adapter fingerprint. A declared display quarantine is
    recomputed from the authenticated raw blob, never treated as raw source.
    It fails for forged records or a source tree changed after collection.
    """
    _validate_source_record(record, adapter, None)


def _validate_source_record(
    record: EvidenceRecord,
    adapter: TrainerAdapter,
    authenticated: tuple[bytes, SourceEvidenceAttestation] | None,
) -> None:
    if record.kind != EvidenceKind.REPOSITORY_SOURCE:
        raise EvidenceError("source evidence authentication requires repository_source")
    if record.source_attestation is None:
        raise EvidenceError(
            f"source evidence {record.record_id!r} has no adapter-bound attestation"
        )
    projection = None
    if record.structured_finding:
        if set(record.structured_finding) != {PROJECTION_FIELD}:
            raise EvidenceError(
                f"source evidence {record.record_id!r} contains unattested structured findings"
            )
        try:
            projection = SourceDisplayProjection.from_dict(
                record.structured_finding[PROJECTION_FIELD]
            )
        except (SchemaValidationError, TypeError, ValueError) as exc:
            raise EvidenceError("invalid source display projection declaration") from exc
    attestation = record.source_attestation
    if record.title != attestation.relative_path:
        raise EvidenceError(
            f"source evidence {record.record_id!r} title does not match its attested path"
        )
    if record.revision_or_commit != adapter.source_revision:
        raise EvidenceError(
            f"source evidence {record.record_id!r} revision does not match the trainer adapter"
        )
    projected_location = source_evidence_location(
        adapter.source_root, adapter.source_revision, attestation.relative_path,
    )
    try:
        expected_location = (
            adapter.source_root / Path(attestation.relative_path)
        ).resolve(strict=True)
        if urlsplit(record.location).scheme.casefold() == "trainer-source":
            if record.location != projected_location:
                raise EvidenceError("source evidence display identity does not match its declared source")
            supplied_location = expected_location
        else:
            supplied_location = Path(record.location).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise EvidenceError(
            f"source evidence {record.record_id!r} path cannot be authenticated: {exc}"
        ) from exc
    if expected_location != supplied_location:
        raise EvidenceError(
            f"source evidence {record.record_id!r} location does not match its attested path"
        )
    try:
        if projection is None:
            if authenticated is None:
                adapter.verify_source_evidence(attestation, record.excerpt.encode("utf-8"))
            else:
                raw, current = authenticated
                if attestation.adapter_fingerprint != adapter.spec.canonical_fingerprint:
                    raise AdapterError("source evidence adapter fingerprint mismatch")
                if record.excerpt.encode("utf-8") != raw:
                    raise AdapterError("source evidence content digest mismatch")
                if current != attestation:
                    raise AdapterError("source evidence attestation differs from pinned source")
        else:
            raw, current = (authenticated if authenticated is not None else
                            adapter.read_authenticated_source(attestation.relative_path))
            if current != attestation:
                raise AdapterError("source display raw attestation differs from pinned source")
            if authenticated is None:
                adapter.verify_source_evidence(attestation, raw)
            expected_excerpt, expected_projection = project_source_excerpt(raw)
            if projection != expected_projection or record.excerpt != expected_excerpt:
                raise AdapterError("source display differs from exact recomputed projection")
            raw_record = replace(
                record, excerpt=raw.decode("utf-8"), structured_finding={},
                contains_holdout_data=False, content_hash="",
            )
            if contains_test_information(raw_record) and not record.contains_holdout_data:
                raise AdapterError("source display cannot remove original holdout taint")
    except (AdapterError, OSError, RuntimeError, UnicodeError, ValueError) as exc:
        raise EvidenceError(
            f"source evidence {record.record_id!r} failed adapter authentication: {exc}"
        ) from exc


def authenticated_source_evidence_ids(
    records: Iterable[EvidenceRecord],
    adapter: TrainerAdapter,
    *,
    fail_on_invalid_attestation: bool = True,
) -> frozenset[str]:
    """Return only source record IDs re-authenticated by the exact adapter.

    Unattested legacy/user and authenticated display-quarantined records
    remain ordinary context but never independently unlock a source-backed
    maturity level. Claimed attestations still fail closed when invalid.
    """
    if fail_on_invalid_attestation:
        records = tuple(records)
        validate_source_evidence_attestations(records, adapter)
        return frozenset(
            record.record_id for record in records
            if record.kind == EvidenceKind.REPOSITORY_SOURCE
            and record.source_attestation is not None and not record.structured_finding
        )
    authenticated: set[str] = set()
    for record in records:
        if record.kind != EvidenceKind.REPOSITORY_SOURCE:
            continue
        if record.source_attestation is None:
            continue
        try:
            validate_source_evidence_record(record, adapter)
        except EvidenceError:
            if fail_on_invalid_attestation:
                raise
            continue
        if not record.structured_finding:
            authenticated.add(record.record_id)
    return frozenset(authenticated)


def validate_source_evidence_attestations(
    records: Iterable[EvidenceRecord],
    adapter: TrainerAdapter,
    *,
    require_all: bool = False,
) -> None:
    """Validate every claimed attestation and optionally require one per source."""
    records_tuple = tuple(records)
    batch = _read_source_batch(adapter, tuple(
        record.source_attestation.relative_path for record in records_tuple
        if record.kind == EvidenceKind.REPOSITORY_SOURCE and record.source_attestation is not None
    ))
    # Authentication and capability authority are distinct: a quarantined
    # record can be valid context without authorizing hidden source lines.
    authenticated = set()
    for record in records_tuple:
        if record.kind == EvidenceKind.REPOSITORY_SOURCE and record.source_attestation is not None:
            _validate_source_record(
                record, adapter,
                None if batch is None else batch[record.source_attestation.relative_path],
            )
            authenticated.add(record.record_id)
    if require_all:
        missing = sorted(
            record.record_id
            for record in records_tuple
            if (
                record.kind == EvidenceKind.REPOSITORY_SOURCE
                and record.record_id not in authenticated
            )
        )
        if missing:
            raise EvidenceError(
                "repository source evidence lacks adapter-bound attestation: "
                + ", ".join(missing)
            )


def contains_test_information(record: EvidenceRecord) -> bool:
    """Return whether a record contains user final-holdout-derived information."""
    if record.contains_holdout_data or record.kind == EvidenceKind.TEST_RESULT:
        return True
    if any(purpose.is_test for purpose in record.split_purposes):
        return True
    if record.kind in {
        EvidenceKind.BASELINE_RESULT,
        EvidenceKind.PRIOR_EXPERIMENT,
        EvidenceKind.METRIC_REPORT,
        EvidenceKind.FAILURE_SLICE_REPORT,
    } and not record.split_purposes:
        # A measured result with unknown provenance cannot be assumed to be a
        # validation result.  Explicit split taint is part of the metric
        # contract, even for third-party EvidenceProvider implementations.
        return True
    potentially_user_derived_kinds = {
        EvidenceKind.PROBLEM_CONTRACT,
        EvidenceKind.REPOSITORY_DOCUMENTATION,
        EvidenceKind.TRAINER_CONFIGURATION,
        EvidenceKind.TRAINER_SCHEMA,
        EvidenceKind.BASELINE_RESULT,
        EvidenceKind.PRIOR_EXPERIMENT,
        EvidenceKind.METRIC_REPORT,
        EvidenceKind.FAILURE_SLICE_REPORT,
        EvidenceKind.USER_DOCUMENT,
        EvidenceKind.INTERNAL_SEARCH,
        EvidenceKind.HARDWARE_PROFILE,
        EvidenceKind.DEPLOYMENT_CONTRACT,
    }
    if record.kind == EvidenceKind.REPOSITORY_SOURCE:
        # Source evidence may legitimately contain unit tests, so the broad
        # text heuristic below would be too noisy.  Explicit final-holdout
        # paths and complete structured JSON result artifacts are different:
        # allowlisting a file must not relabel measured holdout data as code.
        if any(_strong_test_marker(value) for value in (
            record.title, record.location, record.excerpt, record.relevance,
        )):
            return True
        if _structured_test_marker(record.structured_finding):
            return True
        if _json_text_test_marker(record.excerpt):
            return True
        suffix = Path(urlsplit(record.location).path).suffix.casefold()
        if suffix in {".csv", ".json", ".jsonl", ".tsv", ".yaml", ".yml"}:
            if _text_test_marker(record.excerpt):
                return True
        return False
    if record.kind not in potentially_user_derived_kinds:
        # Repository source and external literature routinely contain words such
        # as ``test`` and public benchmark values.  Their provenance boundary is
        # different from user/task artifacts, so free-text heuristics must not
        # silently discard legitimate implementation or literature evidence.
        return False

    prompt_text = (
        record.record_id,
        record.title,
        record.location,
        record.excerpt,
        record.relevance,
        record.publication_or_modification_date or "",
        record.revision_or_commit or "",
        record.license or "",
        record.reuse_information,
        *record.derived_from_record_ids,
    )
    if any(_text_test_marker(value) for value in prompt_text):
        return True
    if _structured_test_marker(record.structured_finding):
        return True

    # A user-supplied measurement without any declared split provenance is not
    # safe to use for selection.  General research briefs remain usable, while
    # reports/scores must explicitly identify their train/validation/test taint.
    return (
        record.kind == EvidenceKind.USER_DOCUMENT
        and not record.split_purposes
        and (
            any(_measurement_marker(value) for value in prompt_text)
            or _measurement_marker(record.structured_finding)
        )
    )


def declared_holdout_tokens(value: Any) -> tuple[str, ...]:
    """Extract explicit final-only identifiers from a partial problem contract.

    Natural-language compilation happens before a complete ``ProblemSpec``
    exists.  This conservative parser recognizes only operator-authored split
    purposes and final-test policy fields; it does not infer a holdout from a
    filename or from words such as ``eval``.
    """
    tokens: set[str] = set()
    generic = {"test", "final_test", "final-test", "holdout", "final_holdout"}

    def strings(item: Any) -> tuple[str, ...]:
        if isinstance(item, str):
            return (item,)
        if isinstance(item, Mapping):
            return tuple(
                nested
                for child in item.values()
                for nested in strings(child)
            )
        if isinstance(item, (list, tuple)):
            return tuple(nested for child in item for nested in strings(child))
        return ()

    def visit(item: Any, *, final_scope: bool = False) -> None:
        if isinstance(item, Mapping):
            normalized = {
                re.sub(r"[^a-z0-9]+", "_", str(key).casefold()).strip("_"): child
                for key, child in item.items()
            }
            purpose = next(
                (
                    str(normalized[key]).casefold()
                    for key in ("purpose", "split_purpose", "dataset_purpose")
                    if key in normalized and isinstance(normalized[key], str)
                ),
                "",
            )
            local_final = final_scope or purpose in generic
            if local_final:
                # Split identities and locations can legitimately be shared
                # with train/validation records (for example one dataset root).
                # Only operator-authored split names are safe discriminators
                # for pre-compilation redaction.
                for key in ("name", "split", "split_name"):
                    value_at_key = normalized.get(key)
                    if isinstance(value_at_key, str) and value_at_key.strip():
                        tokens.add(value_at_key.strip())
            for key, child in item.items():
                normalized_key = re.sub(
                    r"[^a-z0-9]+", "_", str(key).casefold()
                ).strip("_")
                child_final = local_final or (
                    "holdout" in normalized_key
                    or "final_test" in normalized_key
                    or normalized_key in {
                        "test_split",
                        "test_splits",
                        "test_split_name",
                        "test_split_names",
                    }
                )
                if child_final and normalized_key in {
                    "name",
                    "split",
                    "splits",
                    "split_name",
                    "split_names",
                    "test_split",
                    "test_splits",
                    "test_split_name",
                    "test_split_names",
                }:
                    tokens.update(value.strip() for value in strings(child) if value.strip())
                visit(child, final_scope=child_final)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child, final_scope=final_scope)

    visit(value)
    return tuple(sorted(tokens - generic, key=lambda item: (-len(item), item)))


def find_declared_holdout_measurement(
    value: Any,
    holdout_tokens: Sequence[str],
    *,
    path: str = "$",
) -> str | None:
    """Locate a measured value tied to an explicitly named final-only split."""
    normalized_tokens = tuple(
        token.casefold() for token in holdout_tokens if isinstance(token, str) and token
    )
    if not normalized_tokens:
        return None

    def mentions(item: Any) -> bool:
        return isinstance(item, str) and any(
            token in item.casefold() for token in normalized_tokens
        )

    def has_number(item: Any) -> bool:
        if isinstance(item, bool) or item is None:
            return False
        if isinstance(item, (int, float)):
            return True
        if isinstance(item, str):
            stripped = item.strip()
            if re.fullmatch(
                r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?%?",
                stripped,
            ):
                return True
            # Permit measured prose while avoiding digits that are merely
            # part of a split/version/path token such as ``blind_eval_2026``.
            return re.search(
                r"\b(?:metric|score|result|accuracy|rmse|mae|mse|loss|error|"
                r"auc|precision|recall|f1|map|latency|throughput|perplexity)\b"
                r"\s*(?:(?:was|is|=|:)\s*)?[-+]?(?:\d+(?:\.\d*)?|\.\d+)%?",
                item,
                re.IGNORECASE,
            ) is not None
        if isinstance(item, Mapping):
            return any(has_number(key) or has_number(child) for key, child in item.items())
        if isinstance(item, (list, tuple)):
            return any(has_number(child) for child in item)
        return False

    def has_direct_measurement(item: Mapping[str, Any]) -> bool:
        """Correlate a split mention only within the same record-level field.

        A broad wrapper can legitimately contain a final-split policy in one
        child and exploration metrics in another. Recursion below inspects
        each child independently; this predicate therefore follows only
        explicitly measurement-labelled direct fields or measured prose.
        """
        for key, child in item.items():
            if (
                mentions(str(key))
                and _measurement_marker(child)
                and has_number(child)
            ):
                return True
            key_is_measurement = bool(
                set(_text_tokens(str(key))) & _MEASUREMENT_TERMS
            )
            if key_is_measurement and has_number(child):
                return True
            if (
                isinstance(child, str)
                and _measurement_marker(child)
                and has_number(child)
            ):
                return True
        return False

    def contains_mention(item: Any) -> bool:
        if mentions(item):
            return True
        if isinstance(item, Mapping):
            return any(
                mentions(str(key)) or contains_mention(child)
                for key, child in item.items()
            )
        if isinstance(item, (list, tuple)):
            return any(contains_mention(child) for child in item)
        return False

    split_reference_fields = {
        "split", "splits", "split_name", "split_names",
        "test_split", "test_splits", "test_split_name", "test_split_names",
    }
    baseline_artifact_fields = {
        "checkpoint", "checkpoints", "metric", "metrics", "metric_tolerances",
        "slice_metric", "slice_metrics", "learning_curve", "learning_curves",
        "score", "scores", "result", "results", "value", "values",
    }

    if isinstance(value, Mapping):
        normalized_items = {
            re.sub(r"[^a-z0-9]+", "_", str(key).casefold()).strip("_"): child
            for key, child in value.items()
        }
        explicit_split_scope = any(
            key in split_reference_fields and contains_mention(child)
            for key, child in normalized_items.items()
        )
        direct_scope = explicit_split_scope or any(
            mentions(str(key)) or (isinstance(child, str) and mentions(child))
            for key, child in value.items()
        )
        if direct_scope:
            if any(
                key in baseline_artifact_fields
                and child not in (None, "", (), [], {})
                for key, child in normalized_items.items()
            ):
                return path
            if has_direct_measurement(value):
                return path
        for key, child in value.items():
            found = find_declared_holdout_measurement(
                child, normalized_tokens, path=f"{path}.{key}"
            )
            if found:
                return found
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            found = find_declared_holdout_measurement(
                child, normalized_tokens, path=f"{path}[{index}]"
            )
            if found:
                return found
    elif mentions(value) and _measurement_marker(value) and has_number(value):
        return path
    return None


def redact_declared_holdout(value: Any, holdout_tokens: Sequence[str]) -> Any:
    """Remove values associated with exact operator-declared final identifiers."""
    normalized_tokens = tuple(
        token.casefold() for token in holdout_tokens if isinstance(token, str) and token
    )

    def mentions(item: Any) -> bool:
        return isinstance(item, str) and any(
            token in item.casefold() for token in normalized_tokens
        )

    if isinstance(value, Mapping):
        if any(isinstance(child, str) and mentions(child) for child in value.values()):
            return {"redacted_final_only_record": True}
        return {
            str(key): redact_declared_holdout(child, normalized_tokens)
            for key, child in value.items()
            if not mentions(str(key))
        }
    if isinstance(value, (list, tuple)):
        return [redact_declared_holdout(child, normalized_tokens) for child in value]
    if mentions(value):
        return "[REDACTED_FINAL]"
    return value


def filter_evidence(
    records: Iterable[EvidenceRecord],
    view: EvidenceView,
    *,
    policy: LeakagePolicy = LeakagePolicy.REJECT,
    selection_sealed: bool = False,
    additional_forbidden_record_ids: Sequence[str] = (),
) -> tuple[EvidenceRecord, ...]:
    """Create a consumer view, rejecting or fully redacting forbidden holdout data."""
    if not isinstance(view, EvidenceView):
        raise EvidenceError("view must be an EvidenceView")
    if not isinstance(policy, LeakagePolicy):
        raise EvidenceError("policy must be a LeakagePolicy")
    records_tuple = tuple(records)
    validate_evidence_provenance(records_tuple)
    if view == EvidenceView.FINAL_EVALUATION and not selection_sealed:
        raise EvidenceLeakageError("final-evaluation evidence is locked until selection is sealed")
    if not view.is_pre_final:
        return records_tuple
    present_ids = {record.record_id for record in records_tuple}
    if (isinstance(additional_forbidden_record_ids, (str, bytes))
            or any(not isinstance(item, str) or item not in present_ids for item in additional_forbidden_record_ids)):
        raise EvidenceError("additional forbidden evidence IDs must name records in the complete corpus")
    forbidden_ids = {
        record.record_id for record in records_tuple if contains_test_information(record)
    }
    # A caller may add problem-specific taint, never remove central taint.
    # The same ancestry/redaction pass applies before any kind projection.
    forbidden_ids.update(additional_forbidden_record_ids)
    # An unresolved parent cannot be assumed selection-safe. This also closes
    # an ordering hole where a provider's kind allowlist removes a holdout
    # parent before the central transitive-taint pass sees its derived summary.
    forbidden_ids.update(
        record.record_id
        for record in records_tuple
        if set(record.derived_from_record_ids) - present_ids
    )
    # Holdout taint is transitive.  Otherwise REDACT could hide a raw test
    # result while exposing an aggregate derived from that same result.
    changed = True
    while changed:
        changed = False
        for record in records_tuple:
            if record.record_id in forbidden_ids:
                continue
            if forbidden_ids.intersection(record.derived_from_record_ids):
                forbidden_ids.add(record.record_id)
                changed = True
    forbidden = tuple(
        record for record in records_tuple if record.record_id in forbidden_ids
    )
    if forbidden and policy == LeakagePolicy.REJECT:
        identifiers = ", ".join(record.record_id for record in forbidden)
        raise EvidenceLeakageError(
            f"test/final-test evidence rejected from {view.value} view: {identifiers}"
        )
    if policy == LeakagePolicy.REDACT:
        return tuple(
            record.redacted() if record.record_id in forbidden_ids else record
            for record in records_tuple
        )
    if policy != LeakagePolicy.REJECT:
        raise EvidenceError(f"unsupported leakage policy: {policy!r}")
    return records_tuple


def collect_evidence(
    providers: Iterable[EvidenceProvider],
    query: EvidenceQuery,
    *,
    leakage_policy: LeakagePolicy = LeakagePolicy.REJECT,
) -> tuple[EvidenceRecord, ...]:
    """Collect, deduplicate, provenance-check, and filter multiple providers."""
    records: list[EvidenceRecord] = []
    provider_ids: set[str] = set()
    for provider in providers:
        if provider.provider_id in provider_ids:
            raise EvidenceError(f"duplicate evidence provider ID: {provider.provider_id}")
        provider_ids.add(provider.provider_id)
        provided = tuple(provider.collect(query))
        if query.allowed_kinds:
            unexpected_kinds = sorted({
                record.kind.value
                for record in provided
                if record.kind not in query.allowed_kinds
            })
            if unexpected_kinds:
                raise EvidenceError(
                    f"evidence provider {provider.provider_id!r} returned "
                    "record kind(s) outside the query allowlist: "
                    + ", ".join(unexpected_kinds)
                )
        _enforce_query_bounds(provided, query)
        records.extend(provided)
        _enforce_query_bounds(records, query)
    validate_evidence_provenance(records)
    return filter_evidence(
        records,
        query.view,
        policy=leakage_policy,
        selection_sealed=query.selection_sealed,
    )


def _enforce_query_bounds(
    records: Sequence[EvidenceRecord], query: EvidenceQuery,
) -> None:
    """Fail closed when a connector exceeds its caller-authorized envelope."""
    if len(records) > query.max_records:
        raise EvidenceError(
            "evidence provider response exceeded the query record limit "
            f"({len(records)} > {query.max_records})"
        )
    size = len(canonical_json([record.to_dict() for record in records]).encode("utf-8"))
    if size > query.max_total_bytes:
        raise EvidenceError(
            "evidence provider response exceeded the query byte limit "
            f"({size} > {query.max_total_bytes})"
        )


_MEASUREMENT_TERMS = frozenset({
    "accuracy", "auc", "benchmark", "checkpoint", "checkpoints", "curve", "curves",
    "f1", "label", "labels", "loss", "map", "metric", "metrics", "performance",
    "precision", "prediction", "predictions", "quality", "recall", "result", "results",
    "score", "scores",
})
_DATA_SCOPE_TERMS = frozenset({
    "data", "dataset", "datasets", "eval", "evaluation", "fold", "folds", "partition",
    "partitions", "set", "split", "splits",
})


def _text_tokens(value: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z0-9]+", value.casefold()))


def _prospective_test_wording(value: str) -> str:
    """Disambiguate only explicit proposed-experiment uses for the fallback heuristic.

    This is not a data projection or a record exemption. Strong holdout markers
    and scoped measured scalars are checked on the unchanged original text;
    any other occurrence of test keeps its ordinary conservative treatment.
    """
    value = re.sub(
        r"(^|[.!?;\n])(\s*(?:please\s+)?)test(?=\s+(?:a|an|whether)\b)",
        r"\1\2experiment", value, flags=re.IGNORECASE,
    )

    def comparative_imperative(match: re.Match[str]) -> str:
        clause = match.group("clause")
        # A comparative alone is ambiguous (e.g. "Test higher loss 0.4").
        # Require an operational object and a clause without metric/data scope,
        # payload syntax, or untyped numeric values. Explicit final-evaluation
        # scope must not disappear just because the imperative's Test does.
        forbidden = _MEASUREMENT_TERMS | _DATA_SCOPE_TERMS | {
            "test", "tests", "final", "holdout", "heldout",
        }
        if (len(clause) > 512 or set(_text_tokens(clause)) & forbidden
                or re.fullmatch(r"[A-Za-z0-9 ,\-]+", clause) is None
                or re.search(r"(?<![A-Za-z0-9])final[\s_-]*evaluation(?![A-Za-z0-9])",
                             value, flags=re.IGNORECASE)
                or re.search(r"[/\\\"'`]|[A-Za-z0-9_-]\.[A-Za-z0-9_]", value)):
            return match.group(0)
        coordinates_removed = re.sub(
            r"\b[1-9][0-9]{0,8}[- ](?:update|step|iteration|epoch)s?\b", " ",
            clause, flags=re.IGNORECASE,
        )
        if re.search(r"[0-9]", coordinates_removed):
            return match.group(0)
        return match.group("boundary") + match.group("prefix") + "experiment" + clause

    value = re.sub(
        r"(?P<boundary>^|[.!?;\n])(?P<prefix>\s*(?:please\s+)?)test"
        r"(?P<clause>\s+(?:faster|slower|higher|lower|larger|smaller|stronger|weaker)"
        r"\s+(?:updates|steps|iterations)\b[^.!?;\n]*)",
        comparative_imperative, value, flags=re.IGNORECASE | re.ASCII,
    )
    return re.sub(
        r"\b((?:motivate|motivates|motivated)\s+(?:this|that)\s+)test(?=\s+(?:but|without)\b)",
        r"\1experiment", value, flags=re.IGNORECASE,
    )


def _text_test_marker(value: str) -> bool:
    """Detect final/test measurement semantics without matching ordinary test code."""
    # pylint: disable=too-many-boolean-expressions
    if not isinstance(value, str) or not value:
        return False
    if contains_generic_scoped_measurement_text(value):
        return True
    tokens = _text_tokens(value)
    token_set = set(tokens)
    compact = "".join(tokens)
    if (
        "holdout" in token_set
        or "heldout" in token_set
        or "finaltest" in token_set
        or "finalholdout" in token_set
        or "finaltest" in compact
        or any(left == "held" and right == "out" for left, right in zip(tokens, tokens[1:]))
        or any(
            left == "final" and right in {"test", "holdout"}
            for left, right in zip(tokens, tokens[1:])
        )
    ):
        return True
    # Remove only explicitly qualified code-check phrases at the broad fallback
    # boundary. Strong final scope and measured scoped scalars were checked on
    # the unchanged input above; an independent "test metric" remains visible.
    # Tokenization otherwise turns ordinary "unit-test files" into a bare test
    # marker when the same sentence mentions operational evaluation checks.
    fallback = re.sub(
        r"\b(?:unit|smoke|focused|regression)[\s_-]+tests?\b", " ",
        _prospective_test_wording(value), flags=re.IGNORECASE,
    )
    token_set = set(_text_tokens(fallback))
    if "test" not in token_set:
        return False
    if token_set & (_MEASUREMENT_TERMS - {"result", "results"}):
        return True
    if token_set & _DATA_SCOPE_TERMS:
        return True
    return bool(token_set & {"result", "results"} and re.search(r"\d", value))


def _strong_test_marker(value: str) -> bool:
    """Recognize explicit final-holdout semantics without matching unit tests."""
    if not isinstance(value, str) or not value:
        return False
    tokens = _text_tokens(value)
    token_set = set(tokens)
    compact = "".join(tokens)
    return bool(
        token_set & {"holdout", "heldout", "finaltest", "finalholdout"}
        or "finaltest" in compact
        or "finalholdout" in compact
        or any(left == "held" and right == "out" for left, right in zip(tokens, tokens[1:]))
        or any(
            left == "final" and right in {"test", "holdout"}
            for left, right in zip(tokens, tokens[1:])
        )
    )


def _json_text_test_marker(value: str) -> bool:
    """Inspect a complete JSON source artifact as structured data when possible."""
    if not isinstance(value, str) or not value.lstrip().startswith(("{", "[")):
        return False
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, ValueError):
        return False
    return _structured_test_marker(parsed)


def _measurement_marker(value: Any) -> bool:
    """Return whether an untainted user artifact looks like measured output."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            if set(_text_tokens(str(key))) & _MEASUREMENT_TERMS:
                return True
            if _measurement_marker(item):
                return True
    elif isinstance(value, (list, tuple)):
        return any(_measurement_marker(item) for item in value)
    elif isinstance(value, str):
        return bool(set(_text_tokens(value)) & _MEASUREMENT_TERMS)
    return False


def _structured_key(value: Any) -> str:
    """Normalize structured evidence keys, including camel-case boundaries."""
    return normalize_structured_key(value)


def _structured_measurement_key(normalized: str) -> bool:
    """Recognize generic measured-result keys without task-name conditionals."""
    return is_measurement_key(normalized)


def _structured_test_scope_key(normalized: str) -> bool:
    """Recognize final-holdout scope while excluding ordinary unit-test keys."""
    return is_test_scope_key(normalized)


def _structured_coordinate_key(normalized: str) -> bool:
    """Return whether a numeric descendant is protocol metadata, not a result."""
    return is_protocol_coordinate_key(normalized)


def _structured_test_marker(
    value: Any,
    *,
    parent_key: str = "",
    test_scope: bool = False,
) -> bool:
    explicit_keys = {
        "test_metric", "test_metrics", "test_result", "test_results", "test_score",
        "final_test", "final_test_metric", "final_test_metrics", "holdout_metric",
        "holdout_metrics", "holdout_result", "holdout_results", "holdout_score",
    }
    if isinstance(value, Mapping):
        normalized_items = tuple(
            (_structured_key(key), item) for key, item in value.items()
        )
        local_test_scope = (
            test_scope
            or mapping_declares_test_scope(value)
            or mapping_has_nested_envelope_test_scope(value)
        )
        for normalized, item in normalized_items:
            if normalized in explicit_keys:
                return True
            if (
                _structured_test_scope_key(normalized)
                and (
                    _structured_measurement_key(normalized)
                    or is_test_data_payload_key(normalized, item)
                    or is_numeric_measurement_scalar(item)
                )
            ):
                return True
            if local_test_scope:
                if _structured_measurement_key(normalized):
                    return True
                if is_test_data_payload_key(normalized, item):
                    return True
                if (
                    is_numeric_measurement_scalar(item)
                    and not is_test_scope_metadata_key(normalized, item)
                ):
                    return True
                if (
                    _structured_coordinate_key(normalized)
                    and contains_structured_result_payload(item)
                ):
                    return True
            if _structured_test_marker(
                item,
                parent_key=normalized,
                test_scope=(
                    (
                        local_test_scope
                        or normalized in TEST_NAMESPACE_KEYS
                        or _structured_test_scope_key(normalized)
                    )
                    and not is_test_scope_metadata_key(normalized, item)
                    and not (
                        normalized in TEST_NAMESPACE_KEYS
                        and is_unit_test_metadata_mapping(item)
                    )
                ),
            ):
                return True
    elif isinstance(value, (list, tuple)):
        return any(
            _structured_test_marker(
                item,
                parent_key=parent_key,
                test_scope=test_scope,
            )
            for item in value
        )
    elif (
        test_scope
        and isinstance(value, (str, bool, int, float))
    ):
        return True
    elif isinstance(value, str):
        return _text_test_marker(value)
    return False


def _allowed_kinds(
    records: Iterable[EvidenceRecord], allowed: Sequence[EvidenceKind],
) -> tuple[EvidenceRecord, ...]:
    records_tuple = tuple(records)
    if not allowed:
        return records_tuple
    allowed_set = set(allowed)
    return tuple(record for record in records_tuple if record.kind in allowed_set)


def _freeze_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    # canonical_json validates key types and all nested scalar values first.
    normalized = json.loads(canonical_json(value))

    def freeze(item):
        if isinstance(item, dict):
            return MappingProxyType({key: freeze(nested) for key, nested in item.items()})
        if isinstance(item, list):
            return tuple(freeze(nested) for nested in item)
        return item

    return freeze(normalized)


def _record_id(*components: str) -> str:
    digest = canonical_hash(list(components))[:24]
    prefix = re.sub(r"[^A-Za-z0-9._:-]+", "-", components[0]).strip("-") or "evidence"
    return f"{prefix[:48]}:{digest}"


def _confined_file(path: Path, root: Path) -> Path:
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise EvidenceError(f"evidence path escapes repository root: {path}") from exc
    return resolved


def _mtime_iso(stat) -> str:
    return dt.datetime.fromtimestamp(stat.st_mtime, tz=dt.timezone.utc).isoformat()


def _read_json_records(path: Path) -> tuple[Mapping[str, Any], ...]:
    if not path.is_file():
        raise EvidenceError(f"evidence report does not exist: {path}")
    if path.stat().st_size > 64 * 1024 * 1024:
        raise EvidenceError(f"evidence report exceeds byte limit: {path}")
    raw = path.read_text(encoding="utf-8")

    def reject_constant(value):
        raise ValueError(f"non-finite number {value}")

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate key {key!r}")
            result[key] = value
        return result

    try:
        if path.suffix.lower() == ".jsonl":
            values = [
                json.loads(line, parse_constant=reject_constant, object_pairs_hook=unique_object)
                for line in raw.splitlines() if line.strip()
            ]
        else:
            loaded = json.loads(raw, parse_constant=reject_constant, object_pairs_hook=unique_object)
            values = loaded if isinstance(loaded, list) else [loaded]
    except (json.JSONDecodeError, ValueError) as exc:
        raise EvidenceError(f"invalid JSON evidence report {path}: {exc}") from exc
    if not values or any(not isinstance(value, Mapping) for value in values):
        raise EvidenceError(f"evidence report must contain one or more JSON objects: {path}")
    for value in values:
        canonical_json(value)
    return tuple(values)


__all__ = [
    "ConfigEvidenceProvider", "EvidenceError", "EvidenceKind", "EvidenceLeakageError",
    "EvidenceProvider", "EvidenceProvenance", "EvidenceQuery", "EvidenceRecord",
    "EvidenceView", "LeakagePolicy", "MetricReportEvidenceProvider",
    "PriorResultsEvidenceProvider", "ReportEvidenceProvider", "RepositoryEvidenceProvider",
    "RecordedEvidenceRoute", "RoutedRecordedEvidenceProvider", "SearchEvidenceProvider",
    "StaticEvidenceProvider", "TrainerConfigEvidenceProvider",
    "UserDocumentEvidenceProvider",
    "source_evidence_location",
    "authenticated_source_evidence_ids", "collect_evidence",
    "contains_test_information", "declared_holdout_tokens",
    "evidence_provider_measured_query_cost", "evidence_provider_query_cost_bound",
    "filter_evidence", "find_declared_holdout_measurement",
    "redact_declared_holdout", "validate_evidence_provenance",
    "validate_source_evidence_attestations", "validate_source_evidence_record",
]
