# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strict, domain-neutral records used by AutoML Discovery Mode.

The records in this module form trust boundaries between users, LLMs, the
recipe compiler, and experiment execution.  They intentionally use only the
Python standard library and reject unknown or incorrectly typed fields.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
import types
from collections.abc import Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields, is_dataclass, replace
from enum import Enum, IntEnum
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, ClassVar, NoReturn, TypeVar, Union, get_args, get_origin, get_type_hints


_T = TypeVar("_T", bound="StrictSchema")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,254}$")


class SchemaValidationError(ValueError):
    """A serialized Discovery record does not satisfy its schema."""


class ExecutionBlockedError(SchemaValidationError):
    """A problem contract is valid as a draft but cannot yet be executed."""

    def __init__(self, blockers: Sequence[str]):
        self.blockers = tuple(blockers)
        super().__init__("Discovery execution is blocked: " + "; ".join(self.blockers))


def _fail(path: str, message: str) -> NoReturn:
    raise SchemaValidationError(f"{path}: {message}")


def _require_text(value: str, path: str, *, allow_empty: bool = False) -> None:
    if not isinstance(value, str):
        _fail(path, f"expected string, got {type(value).__name__}")
    if "\x00" in value:
        _fail(path, "NUL bytes are not allowed")
    if not allow_empty and not value.strip():
        _fail(path, "must not be empty")


def _require_identifier(value: str, path: str) -> None:
    _require_text(value, path)
    if not _IDENTIFIER_RE.fullmatch(value):
        _fail(path, "must be a portable identifier")


def _require_nonnegative(value: int | float | None, path: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(path, "must be a number")
    if not math.isfinite(float(value)) or value < 0:
        _fail(path, "must be finite and non-negative")


def _require_optional_nonnegative_integer(value: int | None, path: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        _fail(path, "must be a non-negative integer")


def _require_optional_positive_integer(value: int | None, path: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        _fail(path, "must be a positive integer")


def _validate_contract_tokens(values: Sequence[str], path: str) -> None:
    normalized: list[str] = []
    for index, value in enumerate(values):
        _require_text(value, f"{path}[{index}]")
        normalized.append(" ".join(value.casefold().split()))
    if len(normalized) != len(set(normalized)):
        _fail(path, "must not contain case- or whitespace-equivalent duplicates")


def _validate_dotted_config_path(value: str, path: str) -> None:
    _require_text(value, path)
    components = value.split(".")
    if any(not component or not _IDENTIFIER_RE.fullmatch(component) for component in components):
        _fail(path, "must be a dot-separated sequence of portable config keys")


def _validate_config_path_pattern(value: str, path: str) -> None:
    """Validate a portable dotted config binding pattern.

    Literal bindings cover the named path and its descendants. ``*`` matches
    one component, while a terminal ``**`` matches an arbitrary remainder.
    Keeping wildcards component-scoped avoids ambiguous substring/glob
    matching at this operator-authored trust boundary.
    """
    _require_text(value, path)
    components = value.split(".")
    for index, component in enumerate(components):
        if component == "*":
            continue
        if component == "**":
            if index != len(components) - 1:
                _fail(path, "'**' is permitted only as the final path component")
            continue
        if not component or not _IDENTIFIER_RE.fullmatch(component):
            _fail(
                path,
                "must contain portable dotted config keys, '*' components, "
                "or one terminal '**' component",
            )


def _require_enum(value: Any, enum_type: type[Enum], path: str) -> None:
    if not isinstance(value, enum_type):
        _fail(path, f"must be a {enum_type.__name__} value")


def _validate_relative_path(value: str, path: str) -> None:
    _require_text(value, path)
    if "\\" in value:
        _fail(path, "must use portable '/' separators")
    parsed = PurePosixPath(value)
    if (
        parsed.is_absolute()
        or not parsed.parts
        or parsed.as_posix() != value
        or any(part in {"", ".", ".."} for part in parsed.parts)
    ):
        _fail(path, "must be a normalized relative path without '.' or '..'")


def _freeze(value: Any) -> Any:
    """Deeply freeze JSON-like values held by frozen dataclasses."""
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            _fail("mapping", "keys must be strings")
        frozen = {key: _freeze(item) for key, item in value.items()}
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze(item) for item in value)
    return value


def _primitive(value: Any, *, path: str = "$") -> Any:
    if isinstance(value, Enum):
        return _primitive(value.value, path=path)
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _primitive(getattr(value, field.name), path=f"{path}.{field.name}")
            for field in fields(value)
            if not (
                field.metadata.get("omit_empty_for_compatibility")
                and _empty_compatibility_value(getattr(value, field.name))
                or field.metadata.get("omit_false_for_compatibility")
                and getattr(value, field.name) is False
            )
        }
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                _fail(path, "canonical mappings require string keys")
            result[key] = _primitive(item, path=f"{path}.{key}")
        return result
    if isinstance(value, (tuple, list)):
        return [_primitive(item, path=f"{path}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, (set, frozenset)):
        items = [_primitive(item, path=f"{path}[]") for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dt.datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            _fail(path, "datetime must be timezone-aware")
        return value.astimezone(dt.timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(value, dt.date):
        return value.isoformat()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail(path, "non-finite numbers are not canonical JSON")
        return value
    _fail(path, f"unsupported canonical value type {type(value).__name__}")


def _empty_compatibility_value(value: Any) -> bool:
    """Omit only opt-in absent collections/None, never measured zero/False."""
    return value is None or value == () or (isinstance(value, Mapping) and not value)


def canonical_json(value: Any) -> str:
    """Return stable UTF-8 JSON for a schema or JSON-compatible value."""
    return json.dumps(
        _primitive(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def canonical_hash(value: Any) -> str:
    """Return a SHA-256 hash over :func:`canonical_json`."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _coerce(value: Any, annotation: Any, path: str) -> Any:
    if annotation is Any:
        # Round-tripping through the canonical conversion rejects arbitrary
        # objects, NaN, bytes, and non-string mapping keys.
        return _freeze(_primitive(value, path=path))

    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        non_none = tuple(option for option in args if option is not type(None))
        if len(non_none) == 1:
            return _coerce(value, non_none[0], path)
        # A numeric union permits both JSON representations. Preserve an exact
        # integer before the float alternative can round it or change its
        # canonical identity (including hashes of enclosing recipe records).
        if type(value) is int and int in non_none and float in non_none:
            return _coerce(value, int, path)
        errors: list[str] = []
        for option in non_none:
            try:
                return _coerce(value, option, path)
            except (SchemaValidationError, TypeError, ValueError) as exc:
                errors.append(str(exc))
        _fail(path, "does not match any permitted type")

    if origin in (tuple, TupleCompat):
        if not isinstance(value, (list, tuple)):
            _fail(path, "expected an array")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(item, args[0], f"{path}[{index}]") for index, item in enumerate(value))
        if args and len(value) != len(args):
            _fail(path, f"expected {len(args)} items")
        return tuple(
            _coerce(item, args[index] if args else Any, f"{path}[{index}]")
            for index, item in enumerate(value)
        )

    if origin in (list, Sequence):
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            _fail(path, "expected an array")
        item_type = args[0] if args else Any
        return tuple(_coerce(item, item_type, f"{path}[{index}]") for index, item in enumerate(value))

    if origin in (dict, Mapping):
        if not isinstance(value, Mapping):
            _fail(path, "expected an object")
        key_type, value_type = args if len(args) == 2 else (str, Any)
        if key_type is not str:
            _fail(path, "only string-keyed mappings are supported")
        return {
            _coerce(key, str, f"{path}.<key>"): _coerce(item, value_type, f"{path}.{key}")
            for key, item in value.items()
        }

    if isinstance(annotation, type) and issubclass(annotation, StrictSchema):
        if isinstance(value, annotation):
            return value
        return annotation.from_dict(value, path=path)
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        if isinstance(value, annotation):
            return value
        try:
            return annotation(value)
        except (TypeError, ValueError):
            allowed = ", ".join(repr(member.value) for member in annotation)
            _fail(path, f"expected one of {allowed}")
    if annotation is str:
        if not isinstance(value, str):
            _fail(path, f"expected string, got {type(value).__name__}")
        return value
    if annotation is bool:
        if not isinstance(value, bool):
            _fail(path, f"expected boolean, got {type(value).__name__}")
        return value
    if annotation is int:
        if isinstance(value, bool) or not isinstance(value, int):
            _fail(path, f"expected integer, got {type(value).__name__}")
        return value
    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            _fail(path, f"expected number, got {type(value).__name__}")
        result = float(value)
        if not math.isfinite(result):
            _fail(path, "expected a finite number")
        return result
    if annotation is Path:
        if not isinstance(value, (str, Path)):
            _fail(path, "expected a filesystem path string")
        return Path(value)
    if annotation is dt.datetime:
        if isinstance(value, dt.datetime):
            result = value
        elif isinstance(value, str):
            try:
                result = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                _fail(path, "expected an ISO-8601 datetime")
        else:
            _fail(path, "expected an ISO-8601 datetime")
        if result.tzinfo is None or result.utcoffset() is None:
            _fail(path, "datetime must include a timezone")
        return result
    if value is not None and not isinstance(value, annotation):
        _fail(path, f"expected {getattr(annotation, '__name__', annotation)!s}")
    return value


# ``typing.Tuple`` resolves to ``tuple`` on supported versions.  This alias
# keeps the origin check explicit without importing deprecated typing names.
TupleCompat = tuple


class StrictSchema:
    """Mixin providing strict, recursive ``from_dict`` and canonical output."""

    schema_version: ClassVar[str] = "1.0"

    @classmethod
    def from_dict(cls: type[_T], value: Mapping[str, Any], *, path: str = "$") -> _T:
        """Construct a schema recursively while rejecting unknown fields."""
        if not isinstance(value, Mapping):
            _fail(path, f"expected object for {cls.__name__}")
        schema_fields = {field.name: field for field in fields(cls) if field.init}
        unknown = sorted(set(value) - set(schema_fields))
        if unknown:
            _fail(path, f"unknown field(s): {', '.join(unknown)}")
        missing = [
            name for name, field in schema_fields.items()
            if name not in value and field.default is MISSING and field.default_factory is MISSING
        ]
        if missing:
            _fail(path, f"missing required field(s): {', '.join(missing)}")
        hints = get_type_hints(cls)
        kwargs = {
            name: _coerce(value[name], hints.get(name, Any), f"{path}.{name}")
            for name in schema_fields
            if name in value
        }
        try:
            return cls(**kwargs)
        except SchemaValidationError:
            raise
        except (TypeError, ValueError) as exc:
            _fail(path, str(exc))

    def to_dict(self) -> dict[str, Any]:
        """Return a mutable primitive representation of this schema."""
        return _primitive(self)

    def to_json(self) -> str:
        """Return the canonical JSON representation of this schema."""
        return canonical_json(self)

    @property
    def canonical_fingerprint(self) -> str:
        """Return the stable SHA-256 identity of this schema."""
        return canonical_hash(self)


class MetricDirection(str, Enum):
    """Optimization direction for one metric."""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


class SplitPurpose(str, Enum):
    """Leakage-aware role of a dataset split."""

    TRAIN = "train"
    EXPLORATION_VALIDATION = "exploration_validation"
    CONFIRMATION_VALIDATION = "confirmation_validation"
    VALIDATION = "validation"
    TEST = "test"
    FINAL_TEST = "final_test"

    @property
    def is_test(self) -> bool:
        """Return whether this purpose belongs behind the final-test seal."""
        return self in {SplitPurpose.TEST, SplitPurpose.FINAL_TEST}


class ObjectivePolicy(str, Enum):
    """Deterministic policy for comparing multi-metric candidates."""

    SCALAR = "scalar"
    CONSTRAINED = "constrained"
    LEXICOGRAPHIC = "lexicographic"
    PARETO = "pareto"


class ConfirmationAggregation(str, Enum):
    """Explicit rule for combining repeated confirmation observations."""

    ARITHMETIC_MEAN = "arithmetic_mean"
    WORST_CASE = "worst_case"


class ImplementationKind(str, Enum):
    """Generic mechanism used to materialize a research proposal."""

    CONFIG_ONLY = "config_only"
    EXISTING_BUT_UNEXPOSED_CAPABILITY = "existing_but_unexposed_capability"
    REGISTERED_RECIPE_PLUGIN = "registered_recipe_plugin"
    ISOLATED_SOURCE_PATCH = "isolated_source_patch"
    DEPENDENCY_INTEGRATION = "dependency_integration"
    DATA_PIPELINE_CHANGE = "data_pipeline_change"
    MODEL_OR_CHECKPOINT_CHANGE = "model_or_checkpoint_change"
    COMPOSITION_OF_RECIPES = "composition_of_recipes"


class MaturityLevel(IntEnum):
    """Maximum progressive-widening level required by an implementation."""

    DECLARED_PARAMETER = 0
    EXISTING_CAPABILITY = 1
    REGISTERED_PLUGIN = 2
    ISOLATED_SOURCE_PATCH = 3
    EXTERNAL_INTEGRATION = 4


class SourceEvidenceIdentityKind(str, Enum):
    """Immutable source authority used for repository evidence."""

    GIT_BLOB = "git_blob"
    INSTALLED_SOURCE_MANIFEST = "installed_source_manifest"


@dataclass(frozen=True, slots=True)
class SourceEvidenceAttestation(StrictSchema):
    """Bind one evidence excerpt to an exact trainer source identity.

    The record is intentionally portable and contains no secret.  It becomes
    authoritative only after a live :class:`TrainerAdapter` re-verifies every
    field against its operator-supplied contract and pinned source tree.
    """

    identity_kind: SourceEvidenceIdentityKind
    adapter_fingerprint: str
    source_root: str
    source_revision: str
    resolved_source_revision: str
    relative_path: str
    blob_sha256: str
    size_bytes: int
    git_blob_oid: str | None = None
    source_manifest_sha256: str | None = None

    def __post_init__(self) -> None:
        """Reject malformed or internally contradictory source identities."""
        _require_enum(
            self.identity_kind,
            SourceEvidenceIdentityKind,
            "source_evidence_attestation.identity_kind",
        )
        for name in ("adapter_fingerprint", "blob_sha256"):
            value = getattr(self, name)
            if re.fullmatch(r"[0-9a-f]{64}", value) is None:
                _fail(
                    f"source_evidence_attestation.{name}",
                    "must be a lowercase SHA-256 digest",
                )
        _require_text(self.source_root, "source_evidence_attestation.source_root")
        if not Path(self.source_root).expanduser().is_absolute():
            _fail(
                "source_evidence_attestation.source_root",
                "must be an absolute adapter source path",
            )
        _require_text(
            self.source_revision, "source_evidence_attestation.source_revision"
        )
        _require_text(
            self.resolved_source_revision,
            "source_evidence_attestation.resolved_source_revision",
        )
        _validate_relative_path(
            self.relative_path, "source_evidence_attestation.relative_path"
        )
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int):
            _fail("source_evidence_attestation.size_bytes", "must be an integer")
        if self.size_bytes < 0:
            _fail("source_evidence_attestation.size_bytes", "must be non-negative")

        if self.identity_kind == SourceEvidenceIdentityKind.GIT_BLOB:
            if (
                self.git_blob_oid is None
                or re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", self.git_blob_oid)
                is None
            ):
                _fail(
                    "source_evidence_attestation.git_blob_oid",
                    "must identify the pinned Git blob",
                )
            if self.source_manifest_sha256 is not None:
                _fail(
                    "source_evidence_attestation.source_manifest_sha256",
                    "must be absent for Git blob evidence",
                )
        else:
            if self.git_blob_oid is not None:
                _fail(
                    "source_evidence_attestation.git_blob_oid",
                    "must be absent for installed-source evidence",
                )
            if (
                self.source_manifest_sha256 is None
                or re.fullmatch(
                    r"[0-9a-f]{64}", self.source_manifest_sha256
                )
                is None
            ):
                _fail(
                    "source_evidence_attestation.source_manifest_sha256",
                    "must identify the installed-source manifest",
                )


class ProposalStatus(str, Enum):
    """Lifecycle state of a durable research hypothesis."""

    PROPOSED = "proposed"
    REJECTED = "rejected"
    ACCEPTED = "accepted"
    PLANNED = "planned"
    COMPILED = "compiled"
    GATE_FAILED = "gate_failed"
    EXPERIMENT_FAILED = "experiment_failed"
    SCREENING = "screening"
    SCREENED = "screened"
    PROMOTED = "promoted"
    ARCHIVED = "archived"


class ExperimentStatus(str, Enum):
    """Terminal or in-progress state of one experiment."""

    PLANNED = "planned"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RiskLevel(str, Enum):
    """Qualitative implementation and experimental risk."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ResearchIntent(str, Enum):
    """Why an experiment is worth its budget.

    The intent selects which grounding rule independent critique applies. It
    is not a technique catalog and grants no implementation authority. Records
    written before intents existed have no value and are read as
    ``ADDRESS_OBSERVED_FAILURE``.
    """

    ADDRESS_OBSERVED_FAILURE = "address_observed_failure"
    EXPLORE_UNTESTED_MECHANISM = "explore_untested_mechanism"
    CHALLENGE_ASSUMPTION = "challenge_assumption"
    CHARACTERIZE_RESPONSE = "characterize_response"
    FOLLOW_UP_UNEXPECTED_RESULT = "follow_up_unexpected_result"

    @property
    def is_exploratory(self) -> bool:
        """Return whether the experiment is justified without an observed failure."""
        return self is not ResearchIntent.ADDRESS_OBSERVED_FAILURE


class SettledChoice(str, Enum):
    """Which settled choice of the current recipe an experiment changes.

    The values are the headings of the inventory every exploring role takes.
    They sort experiments for a coverage count; they name no technique and
    grant no authority.
    """

    DATA = "data"
    OBJECTIVE = "objective"
    OPTIMIZATION = "optimization"
    TRAINED_PARTS = "trained_parts"
    STARTING_POINT = "starting_point"
    DURATION_AND_STAGES = "duration_and_stages"
    OTHER = "other"


class VariationScope(str, Enum):
    """How an experiment's change applies."""

    UNIFORM = "uniform"
    OVER_TRAINING = "over_training"
    ACROSS_EXAMPLES = "across_examples"
    ACROSS_PARTS = "across_parts"


def effective_research_intent(value: "ResearchIntent | None") -> ResearchIntent:
    """Read an absent legacy intent as the original failure-driven contract."""
    return ResearchIntent.ADDRESS_OBSERVED_FAILURE if value is None else value


@dataclass(frozen=True, slots=True)
class PredictedEffect(StrictSchema):
    """A prediction registered before the experiment runs.

    Both bounds are changes of the problem's primary metric relative to the
    measured baseline at the faithful evaluation horizon, oriented so that a
    positive number is an improvement whatever the metric's direction. An
    experiment expected to do harm (for example a deliberate disturbance)
    declares a negative interval. The controller compares the measured change
    with this interval; it never edits either.
    """

    expected_change_low: float
    expected_change_high: float
    basis: str
    transient_degradation_expected: bool = False

    def __post_init__(self) -> None:
        """Require a finite ordered interval and a stated basis."""
        for name in ("expected_change_low", "expected_change_high"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                _fail(f"predicted_effect.{name}", "must be a finite number")
        if self.expected_change_low > self.expected_change_high:
            _fail("predicted_effect", "expected_change_low must not exceed expected_change_high")
        _require_text(self.basis, "predicted_effect.basis")
        if not isinstance(self.transient_degradation_expected, bool):
            _fail("predicted_effect.transient_degradation_expected", "must be boolean")


class ParameterKind(str, Enum):
    """Primitive type of an AutoML search-space parameter."""

    FLOAT = "float"
    INTEGER = "integer"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"


class CheckpointShapeEffect(str, Enum):
    """Declared effect on checkpoint tensor shapes and model identity.

    ``PRESERVES`` is an explicit assertion that the operation or search
    parameter cannot alter model/checkpoint shapes. ``CHANGES`` means the
    resulting recipe needs a distinct model identity. ``UNKNOWN`` is the
    fail-closed default for an HPO parameter whose shape behavior has not
    been established.
    """

    PRESERVES = "preserves"
    CHANGES = "changes"
    UNKNOWN = "unknown"


class ConfigMutationKind(str, Enum):
    """Deterministic operation applied to a resolved trainer config."""

    SET = "set"
    DELETE = "delete"
    MERGE = "merge"


class DependencyAction(str, Enum):
    """Requested change to an isolated recipe dependency set."""

    ADD = "add"
    REMOVE = "remove"
    UPDATE = "update"


@dataclass(frozen=True, slots=True)
class MetricSpec(StrictSchema):
    """Immutable metric semantics and optimization direction."""

    name: str
    direction: MetricDirection
    evaluator_key: str = ""
    definition: str = ""
    unit: str | None = None
    minimum_acceptable: float | None = None

    def __post_init__(self) -> None:
        """Validate metric identity and finite acceptance criteria."""
        _require_identifier(self.name, "metric.name")
        _require_enum(self.direction, MetricDirection, "metric.direction")
        if self.evaluator_key:
            _require_text(self.evaluator_key, "metric.evaluator_key")
        if self.definition:
            _require_text(self.definition, "metric.definition")
        if self.minimum_acceptable is not None and not math.isfinite(self.minimum_acceptable):
            _fail("metric.minimum_acceptable", "must be finite")


@dataclass(frozen=True, slots=True)
class SplitSpec(StrictSchema):
    """Immutable identity, purpose, and fingerprint of one data split."""

    name: str
    purpose: SplitPurpose
    identity: str
    fingerprint: str
    location: str | None = None
    fold: int | None = None

    def __post_init__(self) -> None:
        """Validate the split identity and optional fold number."""
        _require_identifier(self.name, "split.name")
        _require_enum(self.purpose, SplitPurpose, "split.purpose")
        _require_text(self.identity, "split.identity")
        _require_text(self.fingerprint, "split.fingerprint")
        if self.fold is not None and self.fold < 0:
            _fail("split.fold", "must be non-negative")
        if self.location is not None:
            _require_text(self.location, "split.location")


@dataclass(frozen=True, slots=True)
class DatasetSpec(StrictSchema):
    """Fingerprint and explicit split contract for one dataset."""

    identity: str
    fingerprint: str
    splits: tuple[SplitSpec, ...]
    revision: str | None = None
    modalities: tuple[str, ...] = ()
    label_contract: str = ""

    def __post_init__(self) -> None:
        """Validate dataset identity and unique explicit splits."""
        _require_text(self.identity, "dataset.identity")
        _require_text(self.fingerprint, "dataset.fingerprint")
        if not self.splits:
            _fail("dataset.splits", "at least one explicit split is required")
        names = [split.name for split in self.splits]
        if len(names) != len(set(names)):
            _fail("dataset.splits", "split names must be unique")
        for index, modality in enumerate(self.modalities):
            _require_text(modality, f"dataset.modalities[{index}]")

    def split(self, name: str) -> SplitSpec:
        """Return a named split or raise ``KeyError`` when absent."""
        for item in self.splits:
            if item.name == name:
                return item
        raise KeyError(name)


@dataclass(frozen=True, slots=True)
class EvaluatorSpec(StrictSchema):
    """Immutable evaluator identity, revision, and metric semantics."""

    identity: str
    fingerprint: str
    semantics: str
    revision: str | None = None
    immutable_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate the evaluator fingerprint and semantic description."""
        _require_text(self.identity, "evaluator.identity")
        _require_text(self.fingerprint, "evaluator.fingerprint")
        _require_text(self.semantics, "evaluator.semantics")
        if len(self.immutable_fields) != len(set(self.immutable_fields)):
            _fail("evaluator.immutable_fields", "must not contain duplicates")
        for index, path in enumerate(self.immutable_fields):
            _validate_dotted_config_path(
                path, f"evaluator.immutable_fields[{index}]"
            )


@dataclass(frozen=True, slots=True)
class RepositorySpec(StrictSchema):
    """Pinned source-tree or installed-distribution identity."""

    source_root: str
    revision: str
    remote_url: str | None = None
    installed_distribution: str | None = None

    def __post_init__(self) -> None:
        """Validate the source root and immutable source revision."""
        _require_text(self.source_root, "repository.source_root")
        _require_text(self.revision, "repository.revision")
        # A local source tree and pinned revision are sufficient; the remote
        # URL and installed-distribution identities are optional provenance.


@dataclass(frozen=True, slots=True)
class TrainerIdentitySpec(StrictSchema):
    """Model, trainer, framework, and version identity."""

    model: str
    trainer: str
    framework: str = ""
    version: str | None = None

    def __post_init__(self) -> None:
        """Validate required model and trainer names."""
        _require_text(self.model, "trainer_identity.model")
        _require_text(self.trainer, "trainer_identity.trainer")


@dataclass(frozen=True, slots=True)
class BaselineSpec(StrictSchema):
    """Known baseline metrics, curves, slices, and optional checkpoint."""

    metrics: Mapping[str, float]
    split_names: tuple[str, ...]
    checkpoint: str | None = None
    metric_tolerances: Mapping[str, float] = field(default_factory=dict)
    slice_metrics: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    learning_curves: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    source: str = ""
    initializer_artifact_id: str | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True},
    )

    def __post_init__(self) -> None:
        """Freeze and validate measured baseline evidence."""
        object.__setattr__(self, "metrics", _freeze(self.metrics))
        object.__setattr__(self, "metric_tolerances", _freeze(self.metric_tolerances))
        object.__setattr__(self, "slice_metrics", _freeze(self.slice_metrics))
        object.__setattr__(self, "learning_curves", _freeze(self.learning_curves))
        if self.initializer_artifact_id is not None:
            _require_identifier(self.initializer_artifact_id, "baseline.initializer_artifact_id")
            _require_text(self.checkpoint, "baseline.checkpoint")
        if not self.split_names:
            _fail("baseline.split_names", "must identify the baseline split(s)")
        _validate_metric_mapping(self.metrics, "baseline.metrics")
        _validate_metric_mapping(self.metric_tolerances, "baseline.metric_tolerances")
        unknown_tolerances = set(self.metric_tolerances) - set(self.metrics)
        if unknown_tolerances:
            _fail(
                "baseline.metric_tolerances",
                f"tolerances lack declared baseline metrics: {sorted(unknown_tolerances)}",
            )
        for name, value in self.metric_tolerances.items():
            _require_nonnegative(value, f"baseline.metric_tolerances.{name}")
        for slice_name, metrics in self.slice_metrics.items():
            _require_text(slice_name, "baseline.slice_metrics.<key>")
            _validate_metric_mapping(metrics, f"baseline.slice_metrics.{slice_name}")
        for curve_name, values in self.learning_curves.items():
            _require_text(curve_name, "baseline.learning_curves.<key>")
            for index, value in enumerate(values):
                _require_finite(value, f"baseline.learning_curves.{curve_name}[{index}]")


@dataclass(frozen=True, slots=True)
class OperationalContract(StrictSchema):
    """Exact operational properties of a trainer or compiled recipe.

    These machine-readable tokens connect user constraints to an
    operator-authored adapter contract or a typed implementation plan.  Gates
    intentionally do not infer them from free-form prose.
    """

    solution_properties: tuple[str, ...] = ()
    training_behaviors: tuple[str, ...] = ()
    deployment_properties: tuple[str, ...] = ()
    deployment_impacts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate all machine-readable operational contract tokens."""
        for name in (
            "solution_properties", "training_behaviors",
            "deployment_properties", "deployment_impacts",
        ):
            _validate_contract_tokens(getattr(self, name), f"operational_contract.{name}")


@dataclass(frozen=True, slots=True)
class SolutionConstraints(StrictSchema):
    """Allowed, prohibited, and required solution properties."""

    allowed_classes: tuple[str, ...] = ()
    prohibited_classes: tuple[str, ...] = ()
    required_properties: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate tokens and reject contradictory solution classes."""
        for name in ("allowed_classes", "prohibited_classes", "required_properties"):
            _validate_contract_tokens(getattr(self, name), f"solution_constraints.{name}")
        allowed = {_normalize_contract_token(item) for item in self.allowed_classes}
        prohibited = {_normalize_contract_token(item) for item in self.prohibited_classes}
        overlap = allowed & prohibited
        if overlap:
            _fail("solution_constraints", f"allowed and prohibited classes overlap: {sorted(overlap)}")


@dataclass(frozen=True, slots=True)
class TrainingConstraints(StrictSchema):
    """Hard training limits and immutable behavioral requirements."""

    max_epochs: int | None = None
    max_steps: int | None = None
    max_wall_time_seconds_per_run: float | None = None
    required_behaviors: tuple[str, ...] = ()
    prohibited_behaviors: tuple[str, ...] = ()
    immutable_config_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate training caps and reject contradictory behaviors."""
        for name in ("max_epochs", "max_steps"):
            _require_optional_positive_integer(
                getattr(self, name), f"training_constraints.{name}",
            )
        _require_nonnegative(self.max_wall_time_seconds_per_run, "training_constraints.max_wall_time_seconds_per_run")
        if self.max_wall_time_seconds_per_run is not None:
            # Direct construction must have the same canonical bytes as the
            # typed JSON decoder, before the problem's identity is frozen.
            object.__setattr__(self, "max_wall_time_seconds_per_run", float(self.max_wall_time_seconds_per_run))
        _validate_contract_tokens(
            self.required_behaviors, "training_constraints.required_behaviors",
        )
        _validate_contract_tokens(
            self.prohibited_behaviors, "training_constraints.prohibited_behaviors",
        )
        overlap = (
            {_normalize_contract_token(item) for item in self.required_behaviors}
            & {_normalize_contract_token(item) for item in self.prohibited_behaviors}
        )
        if overlap:
            _fail(
                "training_constraints",
                f"required and prohibited behaviors overlap: {sorted(overlap)}",
            )


@dataclass(frozen=True, slots=True)
class DeploymentConstraints(StrictSchema):
    """Inference resource caps and required deployment behavior."""

    max_inference_latency_ms: float | None = None
    max_inference_memory_bytes: int | None = None
    max_checkpoint_bytes: int | None = None
    required_properties: tuple[str, ...] = ()
    prohibited_impacts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate deployment caps and contradictory property tokens."""
        _require_nonnegative(self.max_inference_latency_ms, "deployment.max_inference_latency_ms")
        if self.max_inference_latency_ms is not None:
            object.__setattr__(self, "max_inference_latency_ms", float(self.max_inference_latency_ms))
        _require_optional_nonnegative_integer(
            self.max_inference_memory_bytes, "deployment.max_inference_memory_bytes",
        )
        _require_optional_nonnegative_integer(
            self.max_checkpoint_bytes, "deployment.max_checkpoint_bytes",
        )
        _validate_contract_tokens(
            self.required_properties, "deployment.required_properties",
        )
        _validate_contract_tokens(
            self.prohibited_impacts, "deployment.prohibited_impacts",
        )
        overlap = (
            {_normalize_contract_token(item) for item in self.required_properties}
            & {_normalize_contract_token(item) for item in self.prohibited_impacts}
        )
        if overlap:
            _fail(
                "deployment_constraints",
                f"required properties and prohibited impacts overlap: {sorted(overlap)}",
            )


@dataclass(frozen=True, slots=True)
class HardwareLimits(StrictSchema):
    """Available accelerator, CPU, memory, and disk resources."""

    accelerator_type: str | None = None
    accelerator_count: int | None = None
    accelerator_memory_bytes: int | None = None
    cpu_count: int | None = None
    cpu_memory_bytes: int | None = None
    disk_bytes: int | None = None

    def __post_init__(self) -> None:
        """Validate optional hardware identities and non-negative capacities."""
        if self.accelerator_type is not None:
            _require_text(self.accelerator_type, "hardware.accelerator_type")
        for name in (
            "accelerator_count", "accelerator_memory_bytes", "cpu_count",
            "cpu_memory_bytes", "disk_bytes",
        ):
            _require_optional_nonnegative_integer(getattr(self, name), f"hardware.{name}")


@dataclass(frozen=True, slots=True)
class ResourceProfile(StrictSchema):
    """Measured or estimated compute, memory, throughput, and artifact cost.

    ``checkpoint_bytes`` describes the selected checkpoint artifact, including
    its metadata when the adapter selects a directory, not every retained
    training checkpoint. Whole-output storage is a separate ``disk_bytes`` scope.
    """

    gpu_hours: float = 0.0
    cpu_hours: float = 0.0
    wall_time_seconds: float = 0.0
    peak_gpu_memory_bytes: int = 0
    peak_cpu_memory_bytes: int = 0
    throughput_per_second: float | None = None
    checkpoint_bytes: int = 0
    inference_latency_ms: float | None = None
    inference_memory_bytes: int | None = None
    accelerator_type: str | None = None
    accelerator_count: int | None = None
    cpu_count: int | None = None
    disk_bytes: int | None = None

    def __post_init__(self) -> None:
        """Validate finite non-negative resource observations."""
        if self.accelerator_type is not None:
            _require_text(self.accelerator_type, "resource_profile.accelerator_type")
        for schema_field in fields(self):
            if schema_field.name == "accelerator_type":
                continue
            _require_nonnegative(
                getattr(self, schema_field.name), f"resource_profile.{schema_field.name}"
            )
        for name in (
            "peak_gpu_memory_bytes", "peak_cpu_memory_bytes", "checkpoint_bytes",
            "inference_memory_bytes", "accelerator_count", "cpu_count", "disk_bytes",
        ):
            _require_optional_nonnegative_integer(
                getattr(self, name), f"resource_profile.{name}",
            )

    def plus(self, other: "ResourceProfile") -> "ResourceProfile":
        """Combine cumulative costs and peak concurrent resource values."""
        return ResourceProfile(
            gpu_hours=self.gpu_hours + other.gpu_hours,
            cpu_hours=self.cpu_hours + other.cpu_hours,
            wall_time_seconds=self.wall_time_seconds + other.wall_time_seconds,
            peak_gpu_memory_bytes=max(self.peak_gpu_memory_bytes, other.peak_gpu_memory_bytes),
            peak_cpu_memory_bytes=max(self.peak_cpu_memory_bytes, other.peak_cpu_memory_bytes),
            # Throughput is a rate rather than an additive cost.  Retain the
            # slowest available observation as the conservative aggregate;
            # dropping it would let a plan erase a reviewed throughput bound.
            throughput_per_second=min(filter(lambda item: item is not None, (
                self.throughput_per_second, other.throughput_per_second,
            )), default=None),
            checkpoint_bytes=max(self.checkpoint_bytes, other.checkpoint_bytes),
            inference_latency_ms=max(filter(lambda item: item is not None, (
                self.inference_latency_ms, other.inference_latency_ms,
            )), default=None),
            inference_memory_bytes=max(filter(lambda item: item is not None, (
                self.inference_memory_bytes, other.inference_memory_bytes,
            )), default=None),
            accelerator_type=_merge_resource_identity(
                self.accelerator_type, other.accelerator_type, "accelerator_type",
            ),
            accelerator_count=_add_optional_resources(
                self.accelerator_count, other.accelerator_count,
            ),
            cpu_count=_add_optional_resources(self.cpu_count, other.cpu_count),
            disk_bytes=_add_optional_resources(self.disk_bytes, other.disk_bytes),
        )


_RESOURCE_UPPER_BOUND_FIELDS = (
    "gpu_hours",
    "cpu_hours",
    "wall_time_seconds",
    "peak_gpu_memory_bytes",
    "peak_cpu_memory_bytes",
    "checkpoint_bytes",
    "inference_latency_ms",
    "inference_memory_bytes",
    "accelerator_count",
    "cpu_count",
    "disk_bytes",
)


def combined_resource_requirements(
    *profiles: ResourceProfile,
) -> ResourceProfile:
    """Combine separately declared costs into one conservative recipe floor.

    Training and inference estimates describe sequential phases, not concurrent
    allocations. Cumulative work and disk requirements are added; peak memory
    and CPU/accelerator capacity take the maximum. An unknown phase capacity
    remains unknown rather than being replaced by another phase's known count.
    This does not change :meth:`ResourceProfile.plus`, whose additive capacity
    semantics are also used for incremental recipe changes. Throughput is a rate rather than an
    upper-bound cost, so the slowest declared rate is retained instead of being
    silently converted to an optimistic value.
    """
    combined = ResourceProfile()
    throughputs: list[float] = []
    for profile in profiles:
        if not isinstance(profile, ResourceProfile):
            _fail("resource_requirements", "profiles must be ResourceProfile values")
        combined = combined.plus(profile)
        if profile.throughput_per_second is not None:
            throughputs.append(profile.throughput_per_second)
    if profiles:
        capacities = {}
        for name in ("cpu_count", "accelerator_count"):
            values = [getattr(profile, name) for profile in profiles]
            capacities[name] = None if any(value is None for value in values) else max(values)
        combined = replace(combined, **capacities)
    if throughputs:
        combined = replace(combined, throughput_per_second=min(throughputs))
    return combined


def resource_requirement_shortfalls(
    observed: ResourceProfile,
    required: ResourceProfile,
) -> Mapping[str, Mapping[str, Any]]:
    """Return proposal resource requirements absent from a compiled profile.

    Numeric resource fields are upper-bound costs or capacity requirements, so
    an observed value must be at least the proposal's declared total.  For
    throughput, a missing value or a faster (more optimistic) value cannot
    replace the slower proposal estimate.  Accelerator type is an identity and
    therefore must agree exactly after normalizing case and whitespace.
    """
    if not isinstance(observed, ResourceProfile) or not isinstance(
        required, ResourceProfile
    ):
        _fail("resource_requirements", "observed and required profiles are required")
    shortfalls: dict[str, Mapping[str, Any]] = {}
    for name in _RESOURCE_UPPER_BOUND_FIELDS:
        expected = getattr(required, name)
        actual = getattr(observed, name)
        if expected is None or float(expected) <= 0.0:
            continue
        if actual is None or float(actual) + 1e-12 < float(expected):
            shortfalls[name] = MappingProxyType({
                "required": expected,
                "observed": actual,
            })
    if required.throughput_per_second is not None and (
        observed.throughput_per_second is None
        or observed.throughput_per_second > required.throughput_per_second + 1e-12
    ):
        shortfalls["throughput_per_second"] = MappingProxyType({
            "required": required.throughput_per_second,
            "observed": observed.throughput_per_second,
        })
    if required.accelerator_type is not None and (
        observed.accelerator_type is None
        or _normalize_contract_token(observed.accelerator_type)
        != _normalize_contract_token(required.accelerator_type)
    ):
        shortfalls["accelerator_type"] = MappingProxyType({
            "required": required.accelerator_type,
            "observed": observed.accelerator_type,
        })
    return MappingProxyType(shortfalls)


@dataclass(frozen=True, slots=True)
class BudgetValue(StrictSchema):
    """One named, unit-bearing global budget limit."""

    name: str
    limit: float
    unit: str

    def __post_init__(self) -> None:
        """Validate a finite non-negative budget dimension."""
        _require_identifier(self.name, "budget_value.name")
        _require_nonnegative(self.limit, "budget_value.limit")
        _require_text(self.unit, "budget_value.unit")
        # Direct construction and JSON reconstruction must have the same
        # canonical identity (``10`` and ``10.0`` are one budget contract).
        object.__setattr__(self, "limit", float(self.limit))


@dataclass(frozen=True, slots=True)
class BudgetEnvelope(StrictSchema):
    """User-approved global, hierarchical, job, and concurrency envelope."""

    limits: tuple[BudgetValue, ...]
    max_jobs: int
    max_concurrency: int
    exploration_reserve_fraction: float = 0.1
    category_limits: Mapping[str, Mapping[str, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate dimensions, caps, and the exploration reserve."""
        if not self.limits:
            _fail("budget.limits", "at least one finite global limit is required")
        names = [item.name for item in self.limits]
        if len(names) != len(set(names)):
            _fail("budget.limits", "budget dimension names must be unique")
        if not isinstance(self.category_limits, Mapping):
            _fail("budget.category_limits", "must be an object")
        global_limits = {item.name: float(item.limit) for item in self.limits}
        normalized_categories: dict[str, Mapping[str, float]] = {}
        for category_path, category_limit in self.category_limits.items():
            _require_text(category_path, "budget.category_limits.<key>")
            components = category_path.split("/")
            if (
                category_path.strip("/") != category_path
                or any(
                    not component
                    or component in {".", ".."}
                    or _IDENTIFIER_RE.fullmatch(component) is None
                    for component in components
                )
            ):
                _fail(
                    f"budget.category_limits.{category_path}",
                    "category path must contain normalized portable components",
                )
            if not isinstance(category_limit, Mapping) or not category_limit:
                _fail(
                    f"budget.category_limits.{category_path}",
                    "must constrain at least one budget dimension",
                )
            normalized_limits: dict[str, float] = {}
            for dimension, value in category_limit.items():
                if dimension not in global_limits:
                    _fail(
                        f"budget.category_limits.{category_path}.{dimension}",
                        "uses an unapproved budget dimension",
                    )
                _require_nonnegative(
                    value,
                    f"budget.category_limits.{category_path}.{dimension}",
                )
                normalized = float(value)
                if normalized > global_limits[dimension]:
                    _fail(
                        f"budget.category_limits.{category_path}.{dimension}",
                        "cannot exceed the corresponding global limit",
                    )
                normalized_limits[dimension] = normalized
            normalized_categories[category_path] = MappingProxyType(
                normalized_limits
            )
        object.__setattr__(
            self,
            "category_limits",
            MappingProxyType(normalized_categories),
        )
        for name in ("max_jobs", "max_concurrency"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                _fail("budget." + name, "must be a positive integer")
        if self.max_concurrency > self.max_jobs:
            _fail("budget.max_concurrency", "cannot exceed max_jobs")
        fraction = self.exploration_reserve_fraction
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
            _fail("budget.exploration_reserve_fraction", "must be a number")
        if not 0.0 <= fraction <= 1.0 or not math.isfinite(fraction):
            _fail("budget.exploration_reserve_fraction", "must be finite and between zero and one")
        object.__setattr__(self, "exploration_reserve_fraction", float(fraction))


# Public aliases used by callers that prefer compute-specific terminology.
ComputeBudget = BudgetEnvelope
BudgetAmount = BudgetValue


@dataclass(frozen=True, slots=True)
class ConfirmationDecisionPolicy(StrictSchema):
    """Prospective, single-look paired-seed evidence required for improvement.

    Inconclusive results stop after the frozen seed set. Changing seeds or
    thresholds requires a new prospective campaign, never an in-place retry.
    """

    minimum_primary_improvement: float
    secondary_max_regression: Mapping[str, float] = field(default_factory=dict)
    minimum_seeds: int = 5
    confidence_level: float = 0.95
    bootstrap_samples: int = 10000
    comparison_family_size: int = 1
    minimum_positive_seed_fraction: float = 0.8
    inconclusive_action: str = "stop"

    def __post_init__(self) -> None:
        """Reject ambiguous or unbounded scientific acceptance settings."""
        _require_nonnegative(self.minimum_primary_improvement, "confirmation.minimum_primary_improvement")
        if self.minimum_primary_improvement is None:
            _fail("confirmation.minimum_primary_improvement", "an explicit numeric threshold is required")
        object.__setattr__(self, "minimum_primary_improvement", float(self.minimum_primary_improvement))
        for name, bounds in (("minimum_seeds", (3, 1000)), ("bootstrap_samples", (1000, 200000)),
                             ("comparison_family_size", (1, 1000))):
            value = getattr(self, name)
            if type(value) is not int or not bounds[0] <= value <= bounds[1]:
                _fail("confirmation." + name, f"must be an integer in {bounds}")
        for name, lower, upper in (("confidence_level", 0.5, 1.0),
                                   ("minimum_positive_seed_fraction", 0.5, 1.0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                _fail("confirmation." + name, "must be a finite number")
            if not lower < value <= upper or (name == "confidence_level" and value == 1):
                _fail("confirmation." + name, "is outside the supported interval")
            object.__setattr__(self, name, float(value))
        if self.inconclusive_action != "stop":
            _fail("confirmation.inconclusive_action", "only a frozen single-look stop policy is supported")
        if not isinstance(self.secondary_max_regression, Mapping):
            _fail("confirmation.secondary_max_regression", "must be a metric-to-tolerance mapping")
        for name, tolerance in self.secondary_max_regression.items():
            _require_text(name, "confirmation.secondary_max_regression.metric")
            _require_nonnegative(tolerance, "confirmation.secondary_max_regression." + name)
            if tolerance is None:
                _fail("confirmation.secondary_max_regression." + name, "an explicit numeric tolerance is required")
        object.__setattr__(self, "secondary_max_regression", _freeze({
            name: float(tolerance) for name, tolerance in self.secondary_max_regression.items()
        }))
        tail_samples = self.bootstrap_samples * (1 - self.confidence_level) / (
            2 * self.comparison_family_size * (1 + len(self.secondary_max_regression))
        )
        if tail_samples < 10:
            _fail("confirmation.bootstrap_samples", "requires at least ten draws per multiplicity-adjusted tail")


@dataclass(frozen=True, slots=True)
class ValidationPolicy(StrictSchema):
    """Exploration, confirmation, seed, fold, and bootstrap policy."""

    exploration_split_names: tuple[str, ...]
    confirmation_split_names: tuple[str, ...]
    finalist_seeds: tuple[int, ...] = (0,)
    folds: int = 1
    generate_confirmation_folds: bool = False
    deterministic_fold_seed: int = 0
    bootstrap_samples: int = 0
    require_faithful_run: bool = True
    confirmation_aggregation: ConfirmationAggregation | None = None
    exploration_aggregation: ConfirmationAggregation | None = field(default=None, metadata={"omit_empty_for_compatibility": True})
    matched_baseline_confirmation: bool = field(default=False, metadata={"omit_false_for_compatibility": True})
    confirmation_decision_policy: ConfirmationDecisionPolicy | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True},
    )

    def __post_init__(self) -> None:
        """Validate disjoint validation views and deterministic fold settings."""
        if type(self.matched_baseline_confirmation) is not bool:
            _fail("validation.matched_baseline_confirmation", "must be a boolean")
        if not self.exploration_split_names or len(set(self.exploration_split_names)) != len(self.exploration_split_names):
            _fail(
                "validation.exploration_split_names",
                "must contain distinct screening splits",
            )
        if len(self.exploration_split_names) > 1 and self.exploration_aggregation is None:
            _fail("validation.exploration_aggregation", "multiple screening splits require explicit aggregation")
        if self.exploration_aggregation is not None and not isinstance(self.exploration_aggregation, ConfirmationAggregation):
            _fail("validation.exploration_aggregation", "must be arithmetic_mean or worst_case")
        if not self.confirmation_split_names and not self.generate_confirmation_folds:
            _fail(
                "validation.confirmation_split_names",
                "must not be empty unless deterministic confirmation folds are enabled",
            )
        if self.confirmation_split_names and self.generate_confirmation_folds:
            _fail(
                "validation",
                "declare confirmation splits or generate them, but not both",
            )
        if set(self.exploration_split_names) & set(self.confirmation_split_names):
            _fail("validation", "exploration and confirmation splits must be disjoint")
        if self.folds <= 0:
            _fail("validation.folds", "must be positive")
        if self.generate_confirmation_folds and self.folds < 2:
            _fail("validation.folds", "at least two folds are required to generate confirmation folds")
        if self.deterministic_fold_seed < 0:
            _fail("validation.deterministic_fold_seed", "must be non-negative")
        if self.bootstrap_samples < 0:
            _fail("validation.bootstrap_samples", "must be non-negative")
        if not self.finalist_seeds:
            _fail("validation.finalist_seeds", "at least one seed is required")
        decision = self.confirmation_decision_policy
        if decision is not None:
            if not isinstance(decision, ConfirmationDecisionPolicy):
                _fail("validation.confirmation_decision_policy", "requires a typed decision policy")
            if not self.matched_baseline_confirmation:
                _fail("validation", "scientific decisions require matched baseline confirmation")
            if (len(self.finalist_seeds) < decision.minimum_seeds
                    or len(set(self.finalist_seeds)) != len(self.finalist_seeds)
                    or any(type(seed) is not int or seed < 0 for seed in self.finalist_seeds)):
                _fail("validation.finalist_seeds", "requires the declared number of distinct nonnegative seeds")
            if self.confirmation_aggregation != ConfirmationAggregation.ARITHMETIC_MEAN:
                _fail("validation.confirmation_aggregation", "paired-seed bootstrap requires arithmetic_mean")
        if self.confirmation_aggregation is not None and not isinstance(
            self.confirmation_aggregation, ConfirmationAggregation
        ):
            _fail(
                "validation.confirmation_aggregation",
                "must be arithmetic_mean or worst_case",
            )


@dataclass(frozen=True, slots=True)
class FinalTestPolicy(StrictSchema):
    """Frozen final-test splits and the post-selection evaluation cap."""

    split_names: tuple[str, ...]
    max_evaluations: int = 1
    frozen_until_selection_sealed: bool = True
    disabled: bool = field(default=False, metadata={"omit_false_for_compatibility": True})

    def __post_init__(self) -> None:
        """Validate the final split list and mandatory selection seal."""
        if type(self.disabled) is not bool:
            _fail("final_test.disabled", "must be boolean")
        if self.disabled:
            if self.split_names or type(self.max_evaluations) is not int or self.max_evaluations != 0:
                _fail("final_test", "disabled policy requires no splits and exactly zero evaluations")
            if self.frozen_until_selection_sealed is not True:
                _fail("final_test.frozen_until_selection_sealed", "must remain true when disabled")
            return
        if not self.split_names:
            _fail("final_test.split_names", "must identify the frozen final split")
        if self.max_evaluations <= 0:
            _fail("final_test.max_evaluations", "must be positive")
        if not self.frozen_until_selection_sealed:
            _fail("final_test.frozen_until_selection_sealed", "must be true")


@dataclass(frozen=True, slots=True)
class UnresolvedFact(StrictSchema):
    """Explicit missing fact that may block execution."""

    fact_id: str
    field_path: str
    question: str
    blocking: bool = True

    def __post_init__(self) -> None:
        """Validate the fact identity, field location, and user question."""
        _require_identifier(self.fact_id, "unresolved_fact.fact_id")
        _require_text(self.field_path, "unresolved_fact.field_path")
        _require_text(self.question, "unresolved_fact.question")


@dataclass(frozen=True, slots=True)
class InputArtifactProvenance(StrictSchema):
    """Operator-declared ancestry of a training artifact or supplied initializer.

    Dataset consumers bind ``subject`` to a current split name. Initializers
    bind an explicit identity/path, not an inferred configuration key. Upstream
    nodes describe dependencies only; their use by a consumer requires an edge.
    An empty ancestry is unspecified, not a cleanliness or byte attestation.
    """

    artifact_id: str
    fingerprint: str
    usage: str
    subject: str
    parent_ids: tuple[str, ...] = ()
    source_split_names: tuple[str, ...] = ()
    source_split_purposes: tuple[SplitPurpose, ...] = ()

    def __post_init__(self) -> None:
        """Require finite, literal identities and explicit origin purposes."""
        _require_identifier(self.artifact_id, "input_provenance.artifact_id")
        if not isinstance(self.fingerprint, str) or re.fullmatch(r"[0-9a-f]{64}", self.fingerprint) is None:
            _fail("input_provenance.fingerprint", "requires a lowercase SHA-256 identity")
        if self.usage not in {"upstream", "training", "preprocessing", "initializer", "evaluation"}:
            _fail("input_provenance.usage", "requires a declared input use")
        _require_text(self.subject, "input_provenance.subject")
        if len(self.subject) > 4096:
            _fail("input_provenance.subject", "identity is too long")
        for name in ("parent_ids", "source_split_names", "source_split_purposes"):
            values = getattr(self, name)
            if not isinstance(values, (tuple, list)) or len(values) > 1024:
                _fail(f"input_provenance.{name}", "requires a bounded sequence")
            if len(set(values)) != len(values):
                _fail(f"input_provenance.{name}", "duplicates are forbidden")
            for value in values:
                if name == "source_split_purposes":
                    _require_enum(value, SplitPurpose, f"input_provenance.{name}")
                else:
                    _require_identifier(value, f"input_provenance.{name}")
            object.__setattr__(self, name, tuple(values))


@dataclass(frozen=True, slots=True)
class EngineeringReuseApproval(StrictSchema):
    """Operator-only acknowledgement for an exact historical input graph.

    This permits an explicitly qualified engineering demonstration, not a clean
    scientific benchmark, current final-data access or target confirmation.
    The approval is bound to the complete dataset contract and ancestry graph;
    adding or changing an artifact requires a new operator acknowledgement.
    """

    approval_id: str
    dataset_fingerprint: str
    provenance_fingerprint: str
    purpose: str = "engineering_demonstration"

    def __post_init__(self) -> None:
        """Bind the engineering-only acknowledgement to exact input identities."""
        _require_identifier(self.approval_id, "engineering_reuse_approval.approval_id")
        for name in ("dataset_fingerprint", "provenance_fingerprint"):
            value = getattr(self, name)
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                _fail(f"engineering_reuse_approval.{name}", "requires an exact SHA-256 identity")
        if self.purpose != "engineering_demonstration":
            _fail("engineering_reuse_approval.purpose", "only engineering_demonstration is supported")


@dataclass(frozen=True, slots=True)
class ProblemSpec(StrictSchema):
    """Complete task, trainer, data, metric, policy, and budget contract."""

    problem_id: str
    task_description: str
    modalities: tuple[str, ...]
    trainer: TrainerIdentitySpec | None
    repository: RepositorySpec | None
    base_configuration: str | Mapping[str, Any] | None
    primary_metric: MetricSpec | None
    dataset: DatasetSpec | None
    evaluator: EvaluatorSpec | None
    validation_policy: ValidationPolicy | None
    final_test_policy: FinalTestPolicy | None
    global_compute_budget: BudgetEnvelope | None
    secondary_metrics: tuple[MetricSpec, ...] = ()
    target_improvement: float | None = None
    known_baseline: BaselineSpec | None = None
    solution_constraints: SolutionConstraints = SolutionConstraints()
    training_constraints: TrainingConstraints = TrainingConstraints()
    deployment_constraints: DeploymentConstraints = DeploymentConstraints()
    hardware_limits: HardwareLimits = HardwareLimits()
    comparison_protocol: str = ""
    unresolved_facts: tuple[UnresolvedFact, ...] = ()
    maximum_maturity_level: MaturityLevel = MaturityLevel.ISOLATED_SOURCE_PATCH
    training_command: tuple[str, ...] = ()
    evaluation_command: tuple[str, ...] = ()
    input_provenance: tuple[InputArtifactProvenance, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True},
    )
    engineering_reuse_approval: EngineeringReuseApproval | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True},
    )

    def __post_init__(self) -> None:
        """Freeze and validate the supplied problem contract."""
        _require_identifier(self.problem_id, "problem.problem_id")
        if (not isinstance(self.input_provenance, (tuple, list)) or len(self.input_provenance) > 1024
                or any(not isinstance(node, InputArtifactProvenance) for node in self.input_provenance)):
            _fail("problem.input_provenance", "requires at most 1024 typed origin nodes")
        object.__setattr__(self, "input_provenance", tuple(self.input_provenance))
        if self.engineering_reuse_approval is not None and not isinstance(
                self.engineering_reuse_approval, EngineeringReuseApproval):
            _fail("problem.engineering_reuse_approval", "requires a typed operator acknowledgement")
        _require_text(self.task_description, "problem.task_description")
        _require_enum(self.maximum_maturity_level, MaturityLevel, "problem.maximum_maturity_level")
        if not self.modalities:
            _fail("problem.modalities", "at least one modality is required")
        if self.target_improvement is not None:
            _require_nonnegative(self.target_improvement, "problem.target_improvement")
        if isinstance(self.base_configuration, Mapping):
            object.__setattr__(self, "base_configuration", _freeze(self.base_configuration))
        for command_name in ("training_command", "evaluation_command"):
            command = getattr(self, command_name)
            for index, token in enumerate(command):
                _require_text(token, f"problem.{command_name}[{index}]")
                if "\x00" in token or "\n" in token or "\r" in token:
                    _fail(
                        f"problem.{command_name}[{index}]",
                        "command tokens cannot contain control characters",
                    )
        metric_names = [item.name for item in self.secondary_metrics]
        if self.primary_metric is not None:
            metric_names.append(self.primary_metric.name)
        if len(metric_names) != len(set(metric_names)):
            _fail("problem.metrics", "metric names must be unique")
        if self.validation_policy and self.validation_policy.confirmation_decision_policy:
            decision = self.validation_policy.confirmation_decision_policy
            if set(decision.secondary_max_regression) != {item.name for item in self.secondary_metrics}:
                _fail("problem.validation_policy", "declare a non-regression tolerance for every secondary metric")

    @property
    def scientific_qualification(self) -> str | None:
        """An acknowledgement never becomes evidence of scientific validity."""
        return ("engineering_only_historical_input_reuse"
                if self.engineering_reuse_approval is not None else None)

    def execution_blockers(self) -> tuple[str, ...]:
        """Return unresolved or contradictory facts that forbid execution."""
        blockers = [
            f"unresolved fact {fact.fact_id} ({fact.field_path}): {fact.question}"
            for fact in self.unresolved_facts if fact.blocking
        ]
        required = {
            "trainer identity": self.trainer,
            "repository and pinned revision": self.repository,
            "base configuration": self.base_configuration,
            "primary metric and direction": self.primary_metric,
            "dataset and split contract": self.dataset,
            "immutable evaluator semantics": self.evaluator,
            "validation policy": self.validation_policy,
            "final test policy": self.final_test_policy,
            "global compute budget": self.global_compute_budget,
        }
        blockers.extend(f"missing {name}" for name, value in required.items() if value is None)
        if self.primary_metric is not None:
            if not self.primary_metric.evaluator_key:
                blockers.append("primary metric evaluator_key is unresolved")
            if not self.primary_metric.definition:
                blockers.append("primary metric semantics are unresolved")
        for metric in self.secondary_metrics:
            if not metric.evaluator_key or not metric.definition:
                blockers.append(f"secondary metric {metric.name!r} semantics are unresolved")
        if not self.comparison_protocol.strip():
            blockers.append("comparison protocol is unresolved")
        if self.dataset and self.validation_policy:
            by_name = {split.name: split for split in self.dataset.splits}
            if not any(split.purpose == SplitPurpose.TRAIN for split in self.dataset.splits):
                blockers.append("dataset contract has no train split")
            for name in self.validation_policy.exploration_split_names:
                split = by_name.get(name)
                if split is None:
                    blockers.append(f"exploration split {name!r} is absent")
                elif split.purpose.is_test:
                    blockers.append(f"exploration split {name!r} is test-labelled")
                elif split.purpose not in {
                    SplitPurpose.EXPLORATION_VALIDATION, SplitPurpose.VALIDATION,
                }:
                    blockers.append(f"exploration split {name!r} has purpose {split.purpose.value!r}")
            for name in self.validation_policy.confirmation_split_names:
                split = by_name.get(name)
                if split is None:
                    blockers.append(f"confirmation split {name!r} is absent")
                elif split.purpose.is_test:
                    blockers.append(f"confirmation split {name!r} is test-labelled")
                elif split.purpose not in {
                    SplitPurpose.CONFIRMATION_VALIDATION, SplitPurpose.VALIDATION,
                }:
                    blockers.append(f"confirmation split {name!r} has purpose {split.purpose.value!r}")
            if self.final_test_policy is not None and self.final_test_policy.disabled:
                if any(split.purpose.is_test for split in self.dataset.splits):
                    blockers.append("disabled final policy forbids test-labelled dataset splits")
            for name in self.final_test_policy.split_names if self.final_test_policy is not None else ():
                split = by_name.get(name)
                if split is None:
                    blockers.append(f"final test split {name!r} is absent")
                elif not split.purpose.is_test:
                    blockers.append(f"final test split {name!r} is not test-labelled")
            if self.known_baseline:
                for name in self.known_baseline.split_names:
                    split = by_name.get(name)
                    if split is None:
                        blockers.append(f"known baseline split {name!r} is absent")
                    elif split.purpose.is_test:
                        blockers.append(f"known baseline exposes test split {name!r}")
                if (self.primary_metric and self.primary_metric.name not in self.known_baseline.metrics
                        and not (isinstance(self.known_baseline.checkpoint, str)
                                 and self.known_baseline.checkpoint.strip())):
                    blockers.append("known baseline omits the primary metric")
        blockers.extend(self.input_origin_blockers())
        return tuple(dict.fromkeys(blockers))

    def input_origin_blockers(self) -> tuple[str, ...]:
        """Return only declared input-origin failures, including partial drafts."""
        from .input_provenance import input_origin_blockers

        return input_origin_blockers(self)

    @property
    def executable(self) -> bool:
        """Return whether every required execution contract is resolved."""
        return not self.execution_blockers()

    def assert_executable(self) -> None:
        """Raise with every blocker when the contract cannot execute safely."""
        blockers = self.execution_blockers()
        if blockers:
            raise ExecutionBlockedError(blockers)


@dataclass(frozen=True, slots=True)
class CommandTemplate(StrictSchema):
    """Operator-authored shell-free command template."""

    argv: tuple[str, ...]
    cwd: str = "{source_root}"
    environment: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate command tokens, working directory, and environment names."""
        if not self.argv:
            _fail("command_template.argv", "must not be empty")
        object.__setattr__(self, "environment", _freeze(self.environment))
        for index, token in enumerate(self.argv):
            _require_text(token, f"command_template.argv[{index}]")
        _require_text(self.cwd, "command_template.cwd")
        for key, value in self.environment.items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                _fail("command_template.environment", f"invalid variable name {key!r}")
            _require_text(value, f"command_template.environment.{key}", allow_empty=True)


@dataclass(frozen=True, slots=True)
class CommandInvocation(StrictSchema):
    """Fully rendered shell-free command ready for an execution backend."""

    argv: tuple[str, ...]
    cwd: str
    environment: Mapping[str, str] = field(default_factory=dict)
    intention: str = ""

    def __post_init__(self) -> None:
        """Validate tokens and prohibit shell command-string launchers."""
        if not self.argv:
            _fail("command.argv", "must not be empty")
        object.__setattr__(self, "environment", _freeze(self.environment))
        for index, token in enumerate(self.argv):
            _require_text(token, f"command.argv[{index}]")
            if "\n" in token or "\r" in token:
                _fail(f"command.argv[{index}]", "newlines are not allowed")
        executable = Path(self.argv[0]).name.lower()
        if executable in {"sh", "bash", "zsh", "cmd", "cmd.exe", "powershell", "pwsh"}:
            dangerous_flags = {"-c", "/c", "-command", "--command"}
            if any(token.lower() in dangerous_flags for token in self.argv[1:]):
                _fail("command.argv", "shell command-string launchers are prohibited")
        _require_text(self.cwd, "command.cwd")
        for key, value in self.environment.items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                _fail("command.environment", f"invalid variable name {key!r}")
            _require_text(value, f"command.environment.{key}", allow_empty=True)


@dataclass(frozen=True, slots=True)
class MetricParserSpec(StrictSchema):
    """Declarative extraction contract for structured trainer results.

    ``metric_paths`` retains the original scalar-metric API.  The optional
    result paths progressively add nested slice metrics, ordered learning
    curves, and trainer-measured resources without allowing trainer output to
    select code or commands.
    """

    source: str
    format: str
    metric_paths: Mapping[str, str]
    file_path: str | None = None
    required_metrics: tuple[str, ...] = ()
    allow_extra_metrics: bool = False
    maximum_bytes: int = 1_048_576
    slice_metrics_path: str | None = None
    learning_curve_path: str | None = None
    learning_curve_step_path: str = "step"
    learning_curve_metric_paths: Mapping[str, str] = field(default_factory=dict)
    learning_curve_wall_time_path: str | None = None
    resource_paths: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate source, format, paths, and output-size limits."""
        if self.source not in {"stdout", "stderr", "file"}:
            _fail("metric_parser.source", "must be stdout, stderr, or file")
        if self.format not in {"json", "json_lines"}:
            _fail("metric_parser.format", "must be json or json_lines")
        if self.source == "file" and not self.file_path:
            _fail("metric_parser.file_path", "is required for file sources")
        if self.source != "file" and self.file_path is not None:
            _fail("metric_parser.file_path", "is only valid for file sources")
        if not self.metric_paths:
            _fail("metric_parser.metric_paths", "must not be empty")
        object.__setattr__(self, "metric_paths", _freeze(self.metric_paths))
        object.__setattr__(
            self,
            "learning_curve_metric_paths",
            _freeze(self.learning_curve_metric_paths),
        )
        object.__setattr__(self, "resource_paths", _freeze(self.resource_paths))
        for name, path in self.metric_paths.items():
            _require_text(name, "metric_parser.metric_paths.<key>")
            _require_text(path, f"metric_parser.metric_paths.{name}", allow_empty=True)
        for name, path in self.learning_curve_metric_paths.items():
            _require_text(name, "metric_parser.learning_curve_metric_paths.<key>")
            _require_text(
                path,
                f"metric_parser.learning_curve_metric_paths.{name}",
                allow_empty=True,
            )
        resource_fields = set(ResourceProfile.__dataclass_fields__)
        unknown_resource_fields = sorted(set(self.resource_paths) - resource_fields)
        if unknown_resource_fields:
            _fail(
                "metric_parser.resource_paths",
                f"unknown ResourceProfile field(s): {unknown_resource_fields}",
            )
        for name, path in self.resource_paths.items():
            _require_text(path, f"metric_parser.resource_paths.{name}", allow_empty=True)
        if self.maximum_bytes <= 0:
            _fail("metric_parser.maximum_bytes", "must be positive")
        missing = set(self.required_metrics) - set(self.metric_paths)
        if missing:
            _fail("metric_parser.required_metrics", f"missing parser paths for {sorted(missing)}")
        _validate_contract_tokens(
            self.required_metrics, "metric_parser.required_metrics"
        )
        if self.slice_metrics_path is not None:
            _require_text(
                self.slice_metrics_path,
                "metric_parser.slice_metrics_path",
                allow_empty=True,
            )
        if self.learning_curve_path is None:
            if self.learning_curve_metric_paths or self.learning_curve_wall_time_path is not None:
                _fail(
                    "metric_parser.learning_curve_path",
                    "is required when learning-curve field paths are declared",
                )
        else:
            _require_text(
                self.learning_curve_path,
                "metric_parser.learning_curve_path",
                allow_empty=True,
            )
            _require_text(
                self.learning_curve_step_path,
                "metric_parser.learning_curve_step_path",
                allow_empty=True,
            )
            if not self.learning_curve_metric_paths:
                _fail(
                    "metric_parser.learning_curve_metric_paths",
                    "must not be empty when a learning curve is declared",
                )
            if self.learning_curve_wall_time_path is not None:
                _require_text(
                    self.learning_curve_wall_time_path,
                    "metric_parser.learning_curve_wall_time_path",
                    allow_empty=True,
                )


CONFIRMATION_RESERVED_METADATA_FIELDS = frozenset({
    "checkpoint_role", "selection_method", "selected_context_sha256", "selected_configuration_hash",
    "validation_disabled", "training_completed", "full_state_resume_proven", "metric_best_score",
})


@dataclass(frozen=True, slots=True)
class CheckpointPolicy(StrictSchema):
    """Distinct selection, progress-latest, and full-resume semantics."""

    best_patterns: tuple[str, ...]
    latest_patterns: tuple[str, ...]
    resume_argv: tuple[str, ...] = ()
    required_resume_state: tuple[str, ...] = (
        "model", "optimizer", "scheduler", "epoch", "global_step",
    )
    metadata_filename: str | None = None
    model_fingerprint_key: str = "model_fingerprint"
    model_fingerprint_config_path: str | None = None
    supports_save_reload: bool = True
    supports_full_state_resume: bool = True
    selected_training_metadata_fields: tuple[str, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True},
    )
    confirmation_selected_patterns: tuple[str, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True},
    )
    confirmation_final_seed: int | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True},
    )
    fixed_endpoint_patterns: tuple[str, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True},
    )
    latest_pointer_filename: str | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True},
    )

    @property
    def selection_checkpoint_role(self) -> str:
        """Name the declared selection rule without inventing a metric-best score."""
        return "fixed_endpoint" if self.fixed_endpoint_patterns else "metric_best"

    def __post_init__(self) -> None:
        """Validate checkpoint roles and the required resume state."""
        if not isinstance(self.fixed_endpoint_patterns, (tuple, list)):
            _fail("checkpoint_policy.fixed_endpoint_patterns", "requires a sequence of relative patterns")
        object.__setattr__(self, "fixed_endpoint_patterns", tuple(self.fixed_endpoint_patterns))
        if self.fixed_endpoint_patterns and self.best_patterns:
            _fail("checkpoint_policy", "fixed-endpoint and metric-best selection are mutually exclusive")
        if not (self.best_patterns or self.fixed_endpoint_patterns) or not self.latest_patterns:
            _fail("checkpoint_policy", "separate best and latest patterns are required")
        for group_name in ("best_patterns", "latest_patterns", "confirmation_selected_patterns", "fixed_endpoint_patterns"):
            for index, pattern in enumerate(getattr(self, group_name)):
                _validate_relative_path(pattern, f"checkpoint_policy.{group_name}[{index}]")
        if self.latest_pointer_filename is not None:
            _validate_relative_path(
                self.latest_pointer_filename, "checkpoint_policy.latest_pointer_filename",
            )
            if any(character in self.latest_pointer_filename for character in "*?[]\x00"):
                _fail("checkpoint_policy.latest_pointer_filename", "requires a literal relative filename")
        if set(self.best_patterns) & set(self.latest_patterns):
            _fail("checkpoint_policy", "best and latest patterns must be distinct")
        if set(self.fixed_endpoint_patterns) & set(self.latest_patterns):
            _fail("checkpoint_policy", "fixed-endpoint and latest patterns must be distinct")
        if self.confirmation_selected_patterns:
            if set(self.confirmation_selected_patterns) & set((
                *self.best_patterns, *self.fixed_endpoint_patterns, *self.latest_patterns,
            )):
                _fail("checkpoint_policy", "confirmation-selected patterns must be distinct from best/latest")
            if "global_step" not in self.selected_training_metadata_fields:
                _fail("checkpoint_policy", "fixed-duration confirmation requires selected global_step metadata")
            if CONFIRMATION_RESERVED_METADATA_FIELDS.intersection(self.selected_training_metadata_fields):
                _fail("checkpoint_policy", "selected metadata includes reserved terminal confirmation fields")
        _require_optional_nonnegative_integer(self.confirmation_final_seed, "checkpoint_policy.confirmation_final_seed")
        if self.confirmation_final_seed is not None and not self.confirmation_selected_patterns:
            _fail("checkpoint_policy", "confirmation final seed requires the explicit terminal checkpoint policy")
        if self.model_fingerprint_config_path is not None:
            _validate_dotted_config_path(
                self.model_fingerprint_config_path,
                "checkpoint_policy.model_fingerprint_config_path",
            )
        if self.selected_training_metadata_fields:
            if self.metadata_filename is None:
                _fail("checkpoint_policy.metadata_filename", "selected training metadata requires a bound filename")
            _validate_relative_path(self.metadata_filename, "checkpoint_policy.metadata_filename")
            if any(character in self.metadata_filename for character in "*?[]"):
                _fail("checkpoint_policy.metadata_filename", "selected metadata filename cannot contain wildcards")
            if len(set(self.selected_training_metadata_fields)) != len(self.selected_training_metadata_fields):
                _fail("checkpoint_policy.selected_training_metadata_fields", "fields must be unique")
            for selected_field in self.selected_training_metadata_fields:
                _validate_dotted_config_path(selected_field, "checkpoint_policy.selected_training_metadata_fields")
        required = set(self.required_resume_state)
        if self.supports_full_state_resume and not {
            "model", "optimizer", "scheduler", "epoch", "global_step",
        }.issubset(required):
            _fail("checkpoint_policy.required_resume_state", "does not describe full-state resume")


@dataclass(frozen=True, slots=True)
class AdapterCapabilities(StrictSchema):
    """Behavioral capabilities exposed by a generic trainer adapter."""

    schema_inspection: bool = True
    dataclass_inspection: bool = True
    one_batch_smoke: bool = True
    checkpoint_save_reload: bool = True
    full_state_resume: bool = True
    resource_preflight: bool = True
    plugin_extensions: bool = False


@dataclass(frozen=True, slots=True)
class TrustedFeasibilityHarnessSpec(StrictSchema):
    """Hash-pinned operator code that independently judges recipe smoke work.

    The harness files live in the pinned base source but are never copied from
    or executed inside the LLM-patchable recipe tree.  Runtime isolation mounts
    only these verified files and the isolated recipe inputs.
    """

    entrypoint: str
    files: Mapping[str, str]
    command: CommandTemplate
    reference_evaluation_split: str | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True},
    )

    def __post_init__(self) -> None:
        """Validate every trusted harness file and required command token."""
        _validate_relative_path(self.entrypoint, "trusted_feasibility_harness.entrypoint")
        if self.reference_evaluation_split is not None:
            _require_identifier(self.reference_evaluation_split,
                                "trusted_feasibility_harness.reference_evaluation_split")
        object.__setattr__(self, "files", _freeze(self.files))
        if self.entrypoint not in self.files:
            _fail(
                "trusted_feasibility_harness.entrypoint",
                "must be included in the hash-pinned files mapping",
            )
        for relative_path, digest in self.files.items():
            _validate_relative_path(
                relative_path, "trusted_feasibility_harness.files.<key>"
            )
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                _fail(
                    f"trusted_feasibility_harness.files.{relative_path}",
                    "must be a lowercase SHA-256 digest",
                )
        rendered = canonical_json(self.command)
        for required in ("{trusted_harness}", "{source_root}", "{config}", "{output_dir}"):
            if required not in rendered:
                _fail(
                    "trusted_feasibility_harness.command",
                    f"must reference {required}",
                )


@dataclass(frozen=True, slots=True)
class TrustedFoldPartitionerSpec(StrictSchema):
    """Hash-pinned operator code that materializes generated validation folds.

    A recipe checkout is intentionally allowed to contain LLM-authored code,
    so it cannot be trusted to attest which examples it consumed.  This
    adapter-owned helper remains outside that checkout and creates two
    physically disjoint artifacts before either trainer process starts.
    """

    entrypoint: str
    files: Mapping[str, str]
    command: CommandTemplate

    def __post_init__(self) -> None:
        """Validate the pinned implementation and its typed command inputs."""
        _validate_relative_path(self.entrypoint, "trusted_fold_partitioner.entrypoint")
        object.__setattr__(self, "files", _freeze(self.files))
        if self.entrypoint not in self.files:
            _fail(
                "trusted_fold_partitioner.entrypoint",
                "must be included in the hash-pinned files mapping",
            )
        for relative_path, digest in self.files.items():
            _validate_relative_path(
                relative_path, "trusted_fold_partitioner.files.<key>"
            )
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                _fail(
                    f"trusted_fold_partitioner.files.{relative_path}",
                    "must be a lowercase SHA-256 digest",
                )
        rendered = canonical_json(self.command)
        if "{source_root}" in rendered:
            _fail(
                "trusted_fold_partitioner.command",
                "must not mount or reference the trainer source root",
            )
        if self.command.cwd != "{output_dir}":
            _fail(
                "trusted_fold_partitioner.command.cwd",
                "must be exactly {output_dir}",
            )
        for required in (
            "{trusted_fold_partitioner}", "{partition_request}", "{output_dir}",
        ):
            if required not in rendered:
                _fail(
                    "trusted_fold_partitioner.command",
                    f"must reference {required}",
                )


@dataclass(frozen=True, slots=True)
class RegisteredRecipePlugin(StrictSchema):
    """Operator-authored identity for one approved in-tree recipe plugin.

    The identifier is stable user-facing metadata.  ``relative_path`` is the
    actual source object that the compiler must resolve beneath the pinned
    trainer root and authenticate before a Level-2 recipe can use it.
    """

    plugin_id: str
    relative_path: str

    def __post_init__(self) -> None:
        """Validate the portable identity and repository-relative location."""
        _require_identifier(self.plugin_id, "registered_recipe_plugin.plugin_id")
        _validate_relative_path(
            self.relative_path, "registered_recipe_plugin.relative_path"
        )


@dataclass(frozen=True, slots=True)
class ConfigFieldBinding(StrictSchema):
    """Operator-authored trust binding for one config path family.

    Discovery treats proposal/plan labels as untrusted.  These declarations
    are the adapter authority for the generic trainer surfaces and checkpoint
    shape behavior affected by config mutations and recipe-local search
    parameters.  A literal ``path_pattern`` covers that path and descendants;
    ``*`` matches one component and terminal ``**`` matches any remainder.
    """

    path_pattern: str
    changed_surfaces: tuple[str, ...]
    checkpoint_shape_effect: CheckpointShapeEffect
    public_hpo_exposed: bool = False
    registered_recipe_plugin: RegisteredRecipePlugin | None = None

    def __post_init__(self) -> None:
        """Validate the config pattern and affected generic surfaces."""
        _validate_config_path_pattern(
            self.path_pattern, "config_field_binding.path_pattern"
        )
        if not self.changed_surfaces:
            _fail(
                "config_field_binding.changed_surfaces",
                "must declare at least one affected generic surface",
            )
        normalized: list[str] = []
        for index, surface in enumerate(self.changed_surfaces):
            _require_text(
                surface, f"config_field_binding.changed_surfaces[{index}]"
            )
            value = surface.strip().casefold().replace(".", "/").strip("/")
            if not value or any(not component for component in value.split("/")):
                _fail(
                    f"config_field_binding.changed_surfaces[{index}]",
                    "must be a normalized generic surface path",
                )
            normalized.append(value)
        if len(normalized) != len(set(normalized)):
            _fail(
                "config_field_binding.changed_surfaces",
                "must not contain normalization-equivalent duplicates",
            )
        touches_plugin = any(
            surface == "plugin" or surface.startswith("plugin/")
            for surface in normalized
        )
        if (
            self.registered_recipe_plugin is not None
            and not isinstance(self.registered_recipe_plugin, RegisteredRecipePlugin)
        ):
            _fail(
                "config_field_binding.registered_recipe_plugin",
                "must be a RegisteredRecipePlugin value",
            )
        if touches_plugin and self.registered_recipe_plugin is None:
            _fail(
                "config_field_binding.registered_recipe_plugin",
                "a plugin surface requires a typed registered plugin identity/path",
            )
        if self.registered_recipe_plugin is not None and not touches_plugin:
            _fail(
                "config_field_binding.changed_surfaces",
                "must include the plugin surface for a registered recipe plugin",
            )
        _require_enum(
            self.checkpoint_shape_effect,
            CheckpointShapeEffect,
            "config_field_binding.checkpoint_shape_effect",
        )


@dataclass(frozen=True, slots=True)
class RecipeConfigExtensionPoint(StrictSchema):
    """Operator permission for new scalar children of one literal namespace.

    This is not a config wildcard: each recipe still declares exact bounded
    parameters and edits an approved consumer. Existing config paths cannot be
    reclassified by this permission. It supplies no runtime/behavior proof.
    """

    namespace: str
    consumer_files: tuple[str, ...]
    changed_surfaces: tuple[str, ...]
    checkpoint_shape_effect: CheckpointShapeEffect
    max_parameters: int = 8

    def __post_init__(self) -> None:
        """Validate a finite, exact operator-authored extension boundary."""
        _validate_dotted_config_path(self.namespace, "recipe_extension_point.namespace")
        if not self.consumer_files or len(self.consumer_files) > 32:
            _fail("recipe_extension_point.consumer_files", "requires 1..32 exact files")
        if len(set(self.consumer_files)) != len(self.consumer_files):
            _fail("recipe_extension_point.consumer_files", "must be unique")
        for path in self.consumer_files:
            _validate_relative_path(path, "recipe_extension_point.consumer_files")
            if any(char in path for char in "*?[]{}"):
                _fail("recipe_extension_point.consumer_files", "wildcards are not authority")
        ConfigFieldBinding(
            self.namespace, self.changed_surfaces, self.checkpoint_shape_effect,
        )
        forbidden = {"evaluation", "evaluator", "deployment", "inference", "export", "split", "splits"}
        if any(surface.casefold().replace(".", "/").split("/")[0] in forbidden
               for surface in self.changed_surfaces):
            _fail("recipe_extension_point.changed_surfaces", "cannot authorize protected evaluation/deployment/split surfaces")
        if type(self.max_parameters) is not int or not 1 <= self.max_parameters <= 32:
            _fail("recipe_extension_point.max_parameters", "must be an integer from 1 to 32")


@dataclass(frozen=True, slots=True)
class RemoteInputFile(StrictSchema):
    """Operator-declared remote bytes; actual files still require SDK stage admission."""

    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        """Require an exact finite regular-file identity, not a filesystem observation."""
        if not isinstance(self.sha256, str) or re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None:
            _fail("remote_input_file.sha256", "must be a lowercase SHA-256 digest")
        if type(self.size_bytes) is not int or not 0 <= self.size_bytes <= 64 * 1024 ** 3:
            _fail("remote_input_file.size_bytes", "must be an integer between zero and 64 GiB")


def _remote_input_path(value: str, label: str) -> PurePosixPath:
    """Check a lexical remote path without claiming that it exists or has no aliases."""
    if not isinstance(value, str) or any(char in value for char in "\\\x00\r\n,:{}"):
        _fail(label, "must be canonical absolute remote path text")
    path = PurePosixPath(value)
    if (not path.is_absolute() or str(path) != value or len(path.parts) < 3
            or ".." in path.parts):
        _fail(label, "must name a scoped canonical absolute path")
    if any(path == root or root in path.parents for root in map(
            PurePosixPath, ("/usr", "/dev", "/proc", "/sys", "/etc", "/run/tao-remote"))):
        _fail(label, "cannot replace image, device, kernel or protected runtime inputs")
    return path


@dataclass(frozen=True, slots=True)
class RemoteInputManifest(StrictSchema):
    """Exact remote-existing input inventory, separate from any admission receipt."""

    source_path: str
    target_path: str
    kind: str
    files: Mapping[str, RemoteInputFile]
    maximum_bytes: int
    maximum_files: int

    def __post_init__(self) -> None:
        """Validate finite inventory shape and distinct file/directory namespaces."""
        _remote_input_path(self.source_path, "remote_input.source_path")
        _remote_input_path(self.target_path, "remote_input.target_path")
        if self.kind not in {"file", "directory"}:
            _fail("remote_input.kind", "must be file or directory")
        if type(self.maximum_files) is not int or not 1 <= self.maximum_files <= 100000:
            _fail("remote_input.maximum_files", "must be an integer between one and 100000")
        if type(self.maximum_bytes) is not int or not 1 <= self.maximum_bytes <= 256 * 1024 ** 3:
            _fail("remote_input.maximum_bytes", "must be an integer between one and 256 GiB")
        if not isinstance(self.files, Mapping) or not 1 <= len(self.files) <= self.maximum_files:
            _fail("remote_input.files", "must be a nonempty bounded exact inventory")
        if self.kind == "file" and set(self.files) != {""}:
            _fail("remote_input.files", "a single file requires the sole empty relative key")
        names = set()
        for name, row in self.files.items():
            if self.kind == "directory":
                _validate_relative_path(name, "remote_input.files.<key>")
                if PurePosixPath(name).as_posix() != name or any(char in name for char in "\\\x00\r\n,:{}"):
                    _fail("remote_input.files.<key>", "must be canonical relative path text")
            if not isinstance(row, RemoteInputFile):
                _fail("remote_input.files", "requires typed remote file identities")
            names.add(PurePosixPath(name))
        if any(parent in names for name in names for parent in name.parents):
            _fail("remote_input.files", "an inventory file cannot also be a directory ancestor")
        if sum(row.size_bytes for row in self.files.values()) > self.maximum_bytes:
            _fail("remote_input.files", "inventory exceeds its finite byte ceiling")
        object.__setattr__(self, "files", _freeze(self.files))

    def external_files(self) -> dict[str, dict[str, Any]]:
        """Return the SDK namespace mapping; this confers no observed-byte authority."""
        return {
            str(PurePosixPath(self.target_path) / name): {
                "source": str(PurePosixPath(self.source_path) / name),
                "sha256": row.sha256, "bytes": row.size_bytes,
            }
            for name, row in self.files.items()
        }


@dataclass(frozen=True, slots=True)
class SharedReferenceInput(StrictSchema):
    """Explicit unlabeled reference bytes shared only by named standalone evaluations."""

    reference_id: str
    content_role: str
    input_manifest: RemoteInputManifest
    evaluation_split_names: tuple[str, ...]

    def __post_init__(self) -> None:
        """Keep operator semantic declarations distinct from query/label split permissions."""
        _require_identifier(self.reference_id, "shared_reference.reference_id")
        if self.content_role != "unlabeled_reference":
            _fail("shared_reference.content_role", "must explicitly declare unlabeled_reference")
        if not isinstance(self.input_manifest, RemoteInputManifest):
            _fail("shared_reference.input_manifest", "requires a typed exact remote manifest")
        if (not isinstance(self.evaluation_split_names, (tuple, list)) or not self.evaluation_split_names
                or any(not isinstance(name, str) for name in self.evaluation_split_names)
                or len(set(self.evaluation_split_names)) != len(self.evaluation_split_names)):
            _fail("shared_reference.evaluation_split_names", "requires distinct explicitly named evaluation splits")
        for name in self.evaluation_split_names:
            _require_identifier(name, "shared_reference.evaluation_split_names")
        object.__setattr__(self, "evaluation_split_names", tuple(self.evaluation_split_names))


@dataclass(frozen=True, slots=True)
class TrainingValidationInput(StrictSchema):
    """Opt into a reference gallery beside labelled exploration validation during a fit."""

    reference_id: str
    exploration_split_names: tuple[str, ...]
    evaluator_contract_sha256: str
    intent: str = "fit_with_exploration_validation"

    def __post_init__(self) -> None:
        """Require explicit immutable identities; phase names do not themselves confer access."""
        _require_identifier(self.reference_id, "training_validation.reference_id")
        if self.intent != "fit_with_exploration_validation":
            _fail("training_validation.intent", "requires fit_with_exploration_validation")
        names = self.exploration_split_names
        if (not isinstance(names, (tuple, list)) or not names
                or any(not isinstance(name, str) for name in names) or len(set(names)) != len(names)):
            _fail("training_validation.exploration_split_names", "requires distinct explicitly named splits")
        for name in names:
            _require_identifier(name, "training_validation.exploration_split_names")
        if (not isinstance(self.evaluator_contract_sha256, str)
                or re.fullmatch(r"[0-9a-f]{64}", self.evaluator_contract_sha256) is None):
            _fail("training_validation.evaluator_contract_sha256", "requires an exact lowercase SHA-256")
        object.__setattr__(self, "exploration_split_names", tuple(names))


@dataclass(frozen=True, slots=True)
class ResourcePlanningEstimate(StrictSchema):
    """Operator-declared phase estimate, never a measurement or execution grant."""

    resource_profile: ResourceProfile
    workload: str
    basis: str

    def __post_init__(self) -> None:
        """Require an explicit workload and justification for numeric estimates."""
        if not isinstance(self.resource_profile, ResourceProfile):
            _fail("resource_planning_estimate.resource_profile", "requires a typed profile")
        _require_text(self.workload, "resource_planning_estimate.workload")
        _require_text(self.basis, "resource_planning_estimate.basis")


@dataclass(frozen=True, slots=True)
class TrainerAdapterSpec(StrictSchema):
    """Complete declarative contract for operating an arbitrary trainer."""

    adapter_id: str
    source_root: str
    source_revision: str
    base_config: str
    train_command: CommandTemplate
    evaluation_command: CommandTemplate
    metric_parser: MetricParserSpec
    checkpoint_policy: CheckpointPolicy
    trusted_feasibility_harness: TrustedFeasibilityHarnessSpec
    trusted_fold_partitioner: TrustedFoldPartitionerSpec | None = None
    smoke_command: CommandTemplate | None = None
    config_format: str = "auto"
    schema_paths: tuple[str, ...] = ()
    immutable_config_fields: tuple[str, ...] = ()
    dataset_fingerprint_inputs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    relevant_source_files: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    plugin_locations: tuple[str, ...] = ()
    runtime_roots: tuple[str, ...] = ()
    device_paths: tuple[str, ...] = ()
    model_identity: str = ""
    model_fingerprint: str = ""
    default_resource_profile: ResourceProfile = ResourceProfile()
    capabilities: AdapterCapabilities = AdapterCapabilities()
    training_budget_config_paths: Mapping[str, str] = field(default_factory=dict)
    config_field_bindings: tuple[ConfigFieldBinding, ...] = ()
    operational_contract: OperationalContract = OperationalContract()
    remote_dataset_inputs: Mapping[str, tuple[RemoteInputManifest, ...]] = field(
        default_factory=dict, metadata={"omit_empty_for_compatibility": True},
    )
    shared_reference_inputs: tuple[SharedReferenceInput, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True},
    )
    training_validation_inputs: tuple[TrainingValidationInput, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True},
    )
    recipe_config_extension_points: tuple[RecipeConfigExtensionPoint, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True},
    )
    resource_planning_estimates: Mapping[str, ResourcePlanningEstimate] = field(
        default_factory=dict, metadata={"omit_empty_for_compatibility": True},
    )

    def __post_init__(self) -> None:
        """Validate source, commands, bindings, datasets, and capabilities."""
        _require_identifier(self.adapter_id, "trainer_adapter.adapter_id")
        _require_text(self.source_root, "trainer_adapter.source_root")
        _require_text(self.source_revision, "trainer_adapter.source_revision")
        _require_text(self.base_config, "trainer_adapter.base_config")
        _validate_relative_path(self.base_config, "trainer_adapter.base_config")
        if self.config_format not in {"auto", "json", "yaml"}:
            _fail("trainer_adapter.config_format", "must be auto, json, or yaml")
        if self.capabilities.one_batch_smoke and self.smoke_command is None:
            _fail("trainer_adapter.smoke_command", "is required when one_batch_smoke is supported")
        if self.capabilities.checkpoint_save_reload != self.checkpoint_policy.supports_save_reload:
            _fail("trainer_adapter.capabilities", "checkpoint save/reload declarations disagree")
        if self.capabilities.full_state_resume != self.checkpoint_policy.supports_full_state_resume:
            _fail("trainer_adapter.capabilities", "full-state resume declarations disagree")
        _require_text(self.model_identity, "trainer_adapter.model_identity")
        _require_text(self.model_fingerprint, "trainer_adapter.model_fingerprint")
        if (not isinstance(self.resource_planning_estimates, Mapping)
                or set(self.resource_planning_estimates) - {"training", "evaluation"}
                or any(not isinstance(item, ResourcePlanningEstimate)
                       for item in self.resource_planning_estimates.values())):
            _fail("trainer_adapter.resource_planning_estimates",
                  "requires typed training/evaluation estimates with explicit scope")
        object.__setattr__(self, "resource_planning_estimates", _freeze(self.resource_planning_estimates))
        object.__setattr__(self, "dataset_fingerprint_inputs", _freeze(self.dataset_fingerprint_inputs))
        if not isinstance(self.remote_dataset_inputs, Mapping):
            _fail("trainer_adapter.remote_dataset_inputs", "requires a split-to-manifests mapping")
        object.__setattr__(self, "remote_dataset_inputs", _freeze(self.remote_dataset_inputs))
        object.__setattr__(self, "shared_reference_inputs", _freeze(self.shared_reference_inputs))
        object.__setattr__(self, "training_validation_inputs", _freeze(self.training_validation_inputs))
        if self.checkpoint_policy.fixed_endpoint_patterns and self.training_validation_inputs:
            _fail("trainer_adapter.training_validation_inputs", "fixed endpoints require independently isolated evaluation")
        for split_name, manifests in self.remote_dataset_inputs.items():
            if (split_name not in self.dataset_fingerprint_inputs or self.dataset_fingerprint_inputs[split_name]
                    or not manifests or any(not isinstance(item, RemoteInputManifest) for item in manifests)):
                _fail("trainer_adapter.remote_dataset_inputs", "requires a named split with only exact remote manifests")
        if (any(not isinstance(item, SharedReferenceInput) for item in self.shared_reference_inputs)
                or len({item.reference_id for item in self.shared_reference_inputs}) != len(self.shared_reference_inputs)):
            _fail("trainer_adapter.shared_reference_inputs", "requires distinct typed shared references")
        if any(not set(item.evaluation_split_names) <= set(self.dataset_fingerprint_inputs)
               for item in self.shared_reference_inputs):
            _fail("trainer_adapter.shared_reference_inputs", "references an undeclared evaluation split")
        if (any(not isinstance(item, TrainingValidationInput) for item in self.training_validation_inputs)
                or len({item.reference_id for item in self.training_validation_inputs})
                != len(self.training_validation_inputs)):
            _fail("trainer_adapter.training_validation_inputs", "requires distinct typed training-validation inputs")
        references = {item.reference_id: item for item in self.shared_reference_inputs}
        for item in self.training_validation_inputs:
            if (item.reference_id not in references or not set(item.exploration_split_names)
                    <= set(references[item.reference_id].evaluation_split_names)):
                _fail("trainer_adapter.training_validation_inputs", "requires an existing reference and its named splits")
        manifests = [item for rows in self.remote_dataset_inputs.values() for item in rows]
        manifests.extend(item.input_manifest for item in self.shared_reference_inputs)
        for index, item in enumerate(manifests):
            identities = (PurePosixPath(item.source_path), PurePosixPath(item.target_path))
            for other in manifests[index + 1:]:
                for left in identities:
                    for right in (PurePosixPath(other.source_path), PurePosixPath(other.target_path)):
                        if left == right or left in right.parents or right in left.parents:
                            _fail("trainer_adapter.remote_inputs", "controlled input roots must be disjoint")
        object.__setattr__(self, "relevant_source_files", _freeze(self.relevant_source_files))
        object.__setattr__(
            self, "training_budget_config_paths", _freeze(self.training_budget_config_paths),
        )
        unsupported_limits = sorted(
            set(self.training_budget_config_paths) - {"max_epochs", "max_steps"}
        )
        if unsupported_limits:
            _fail(
                "trainer_adapter.training_budget_config_paths",
                f"unsupported training limit keys: {unsupported_limits}",
            )
        for name, config_path in self.training_budget_config_paths.items():
            _validate_dotted_config_path(
                config_path, f"trainer_adapter.training_budget_config_paths.{name}",
            )
        patterns = [binding.path_pattern for binding in self.config_field_bindings]
        if len(patterns) != len(set(patterns)):
            _fail(
                "trainer_adapter.config_field_bindings",
                "path patterns must be unique",
            )
        points = self.recipe_config_extension_points
        if len(points) > 32 or any(not isinstance(point, RecipeConfigExtensionPoint) for point in points):
            _fail("trainer_adapter.recipe_config_extension_points", "requires at most 32 typed extension points")
        roots = [point.namespace for point in points]
        for index, root in enumerate(roots):
            if any(root == other or root.startswith(other + ".") or other.startswith(root + ".")
                   for other in roots[index + 1:]):
                _fail("trainer_adapter.recipe_config_extension_points", "namespaces must be disjoint")
            protected = (*self.immutable_config_fields, *self.training_budget_config_paths.values())
            if any(root == path or root.startswith(path + ".") or path.startswith(root + ".")
                   for path in protected):
                _fail("trainer_adapter.recipe_config_extension_points", "namespace overlaps an immutable or training-budget field")
        if len(self.plugin_locations) != len(set(self.plugin_locations)):
            _fail(
                "trainer_adapter.plugin_locations",
                "must not contain duplicate registered locations",
            )
        registered_by_id: dict[str, str] = {}
        registered_by_path: dict[str, str] = {}
        for binding in self.config_field_bindings:
            plugin = binding.registered_recipe_plugin
            if plugin is None:
                continue
            if not self.capabilities.plugin_extensions:
                _fail(
                    "trainer_adapter.capabilities.plugin_extensions",
                    "must be enabled for registered recipe plugin bindings",
                )
            if not self.plugin_locations:
                _fail(
                    "trainer_adapter.plugin_locations",
                    "must declare a location for registered recipe plugin bindings",
                )
            if plugin.relative_path not in self.plugin_locations:
                _fail(
                    "config_field_binding.registered_recipe_plugin.relative_path",
                    "must name one of trainer_adapter.plugin_locations",
                )
            prior_path = registered_by_id.setdefault(
                plugin.plugin_id, plugin.relative_path
            )
            if prior_path != plugin.relative_path:
                _fail(
                    "trainer_adapter.config_field_bindings",
                    f"plugin ID {plugin.plugin_id!r} maps to multiple locations",
                )
            prior_id = registered_by_path.setdefault(
                plugin.relative_path, plugin.plugin_id
            )
            if prior_id != plugin.plugin_id:
                _fail(
                    "trainer_adapter.config_field_bindings",
                    f"plugin location {plugin.relative_path!r} maps to multiple IDs",
                )
        for path in (*self.schema_paths, *self.plugin_locations):
            _validate_relative_path(path, "trainer_adapter.path")
        for index, path in enumerate(self.runtime_roots):
            _require_text(path, f"trainer_adapter.runtime_roots[{index}]")
            if not Path(path).expanduser().is_absolute():
                _fail(
                    f"trainer_adapter.runtime_roots[{index}]",
                    "must be an absolute operator-approved path",
                )
        for index, path in enumerate(self.device_paths):
            _require_text(path, f"trainer_adapter.device_paths[{index}]")
            parsed = Path(path)
            if not parsed.is_absolute() or parsed == Path("/dev") or Path("/dev") not in parsed.parents:
                _fail(
                    f"trainer_adapter.device_paths[{index}]",
                    "must name one exact absolute path beneath /dev",
                )
        for split_name, paths in self.dataset_fingerprint_inputs.items():
            _require_identifier(split_name, "trainer_adapter.dataset_fingerprint_inputs.<key>")
            for path in paths:
                _require_text(path, f"trainer_adapter.dataset_fingerprint_inputs.{split_name}")
        for surface, patterns in self.relevant_source_files.items():
            _require_identifier(surface, "trainer_adapter.relevant_source_files.<key>")
            if not patterns:
                _fail(f"trainer_adapter.relevant_source_files.{surface}", "must not be empty")
            for pattern in patterns:
                _validate_relative_path(pattern, f"trainer_adapter.relevant_source_files.{surface}")
        if not self.dataset_fingerprint_inputs:
            _fail("trainer_adapter.dataset_fingerprint_inputs", "must declare at least one split")
        required_surfaces = {
            "model", "loss", "data", "optimizer", "scheduler", "evaluation", "checkpointing",
        }
        missing_surfaces = sorted(required_surfaces - set(self.relevant_source_files))
        if missing_surfaces:
            _fail(
                "trainer_adapter.relevant_source_files",
                f"missing required inspection surfaces: {missing_surfaces}",
            )


@dataclass(frozen=True, slots=True)
class SearchParameter(StrictSchema):
    """One typed recipe-specific AutoML search parameter."""

    name: str
    kind: ParameterKind
    low: float | int | None = None
    high: float | int | None = None
    choices: tuple[Any, ...] = ()
    log_scale: bool = False
    condition: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""
    checkpoint_shape_effect: CheckpointShapeEffect = CheckpointShapeEffect.UNKNOWN

    def __post_init__(self) -> None:
        """Validate ranges, choices, conditions, and checkpoint effects."""
        _require_text(self.name, "search_parameter.name")
        _require_enum(self.kind, ParameterKind, "search_parameter.kind")
        _require_enum(
            self.checkpoint_shape_effect,
            CheckpointShapeEffect,
            "search_parameter.checkpoint_shape_effect",
        )
        if self.kind in {ParameterKind.FLOAT, ParameterKind.INTEGER}:
            if self.low is None or self.high is None:
                _fail("search_parameter", "numeric parameters require low and high")
            _require_finite(self.low, "search_parameter.low")
            _require_finite(self.high, "search_parameter.high")
            if self.kind == ParameterKind.INTEGER:
                for field_name in ("low", "high"):
                    if not _is_finite_integral_number(getattr(self, field_name)):
                        _fail(f"search_parameter.{field_name}", "integer bounds must be whole numbers")
            if self.low > self.high:
                _fail("search_parameter", "low cannot exceed high")
            if self.choices:
                _fail("search_parameter.choices", "numeric parameters cannot declare choices")
            if self.log_scale and (self.low <= 0 or self.high <= 0):
                _fail(
                    "search_parameter.log_scale",
                    "requires strictly positive numeric bounds",
                )
        elif self.kind == ParameterKind.CATEGORICAL:
            if len(self.choices) < 2:
                _fail("search_parameter.choices", "categorical parameters need at least two choices")
            if self.low is not None or self.high is not None or self.log_scale:
                _fail("search_parameter", "categorical parameters cannot declare a numeric range")
        elif self.kind == ParameterKind.BOOLEAN:
            if self.low is not None or self.high is not None or self.choices or self.log_scale:
                _fail("search_parameter", "boolean parameters do not take range fields")
        condition = _primitive(self.condition, path="search_parameter.condition")
        if condition:
            expected_fields = {"parent", "operator"}
            if set(condition) != expected_fields:
                _fail(
                    "search_parameter.condition",
                    "must contain exactly parent and operator",
                )
            _validate_dotted_config_path(
                condition["parent"], "search_parameter.condition.parent"
            )
            operators = {
                "greater_than_parent", "greater_or_equal_parent",
                "less_than_parent", "less_or_equal_parent",
            }
            if condition["operator"] not in operators:
                _fail(
                    "search_parameter.condition.operator",
                    f"must be one of {sorted(operators)}",
                )
        object.__setattr__(self, "condition", _freeze(condition))


def validate_recipe_parameter_value(parameter: SearchParameter, value: Any) -> None:
    """Validate an exact scalar default/mutation against an extension domain."""
    label = "recipe_parameter_extension.default"
    if parameter.kind == ParameterKind.BOOLEAN:
        valid = type(value) is bool
    elif parameter.kind == ParameterKind.INTEGER:
        valid = type(value) is int and parameter.low <= value <= parameter.high
    elif parameter.kind == ParameterKind.FLOAT:
        valid = (type(value) in (int, float) and math.isfinite(value)
                 and parameter.low <= value <= parameter.high)
    else:
        valid = any(type(value) is type(choice) and value == choice for choice in parameter.choices)
    if not valid:
        _fail(label, "value has the wrong scalar type or is outside its declared domain")


@dataclass(frozen=True, slots=True)
class RecipeParameterExtension(StrictSchema):
    """Untrusted exact parameter request; authority comes only from the adapter."""

    parameter: SearchParameter
    default: Any
    consumer_files: tuple[str, ...]

    def __post_init__(self) -> None:
        """Require finite scalar domains/defaults and explicit source consumers."""
        if not isinstance(self.parameter, SearchParameter):
            _fail("recipe_parameter_extension.parameter", "must be a typed SearchParameter")
        parameter = self.parameter
        _validate_dotted_config_path(parameter.name, "recipe_parameter_extension.parameter.name")
        if parameter.condition:
            _fail("recipe_parameter_extension.parameter.condition", "extension domains must be unconditional")
        if parameter.kind == ParameterKind.CATEGORICAL:
            if len(parameter.choices) > 32:
                _fail("recipe_parameter_extension.parameter.choices", "at most 32 scalar choices are permitted")
            for choice in parameter.choices:
                if (type(choice) not in (str, int, float, bool)
                        or isinstance(choice, str) and len(choice) > 256
                        or type(choice) in (int, float) and not math.isfinite(choice)):
                    _fail("recipe_parameter_extension.parameter.choices", "requires bounded finite JSON scalars")
            if len({canonical_json(choice) for choice in parameter.choices}) != len(parameter.choices):
                _fail("recipe_parameter_extension.parameter.choices", "choices must be distinct")
        validate_recipe_parameter_value(parameter, self.default)
        if not self.consumer_files or len(self.consumer_files) > 32 or len(set(self.consumer_files)) != len(self.consumer_files):
            _fail("recipe_parameter_extension.consumer_files", "requires 1..32 distinct exact files")
        for path in self.consumer_files:
            _validate_relative_path(path, "recipe_parameter_extension.consumer_files")
            if any(char in path for char in "*?[]{}"):
                _fail("recipe_parameter_extension.consumer_files", "wildcards are not permitted")


def _is_finite_integral_number(value: Any) -> bool:
    """Recognize integral values without normalizing stored numeric identities."""
    return not isinstance(value, bool) and (
        isinstance(value, int)
        or isinstance(value, float) and math.isfinite(value) and value.is_integer()
    )


@dataclass(frozen=True, slots=True)
class SearchParameterOverride(StrictSchema):
    """Reviewed narrowing of a parameter inherited from immutable parents.

    The parent map must identify *every* parent defining this name, including
    parents with identical definitions. Hashes are copied from authenticated
    parent context, never calculated or inferred by a research provider.
    """

    name: str
    parent_parameter_hashes: Mapping[str, str]
    replacement: SearchParameter
    evidence_references: tuple[str, ...]
    rationale: str

    def __post_init__(self) -> None:
        """Validate explicit provenance and bind the resulting parameter."""
        _validate_dotted_config_path(self.name, "search_override.name")
        if not isinstance(self.replacement, SearchParameter):
            _fail("search_override.replacement", "must be a typed SearchParameter")
        if self.replacement.name != self.name:
            _fail("search_override.replacement", "cannot rename an inherited parameter")
        if not self.parent_parameter_hashes:
            _fail("search_override.parent_parameter_hashes", "must identify every owning parent")
        for parent_id, digest in self.parent_parameter_hashes.items():
            _require_identifier(parent_id, "search_override.parent_parameter_hashes.<key>")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                _fail("search_override.parent_parameter_hashes", "requires lowercase SHA-256 hashes")
        if not self.evidence_references:
            _fail("search_override.evidence_references", "must cite evidence for narrowing")
        for reference in self.evidence_references:
            _require_text(reference, "search_override.evidence_references")
        _require_text(self.rationale, "search_override.rationale")
        object.__setattr__(self, "parent_parameter_hashes", _freeze(self.parent_parameter_hashes))


def _validate_search_overrides(
    parameters: Sequence[SearchParameter],
    overrides: Sequence[SearchParameterOverride],
    parent_recipe_ids: Sequence[str],
    path: str,
) -> None:
    """Check proposal-local override intent before parent authentication."""
    by_name = {parameter.name: parameter for parameter in parameters}
    seen: set[str] = set()
    for override in overrides:
        if not isinstance(override, SearchParameterOverride):
            _fail(path, "overrides must be typed SearchParameterOverride records")
        if override.name in seen:
            _fail(path, "override names must be unique")
        seen.add(override.name)
        if not set(override.parent_parameter_hashes) <= set(parent_recipe_ids):
            _fail(path, "override names a parent outside parent_recipe_ids")
        if by_name.get(override.name) != override.replacement:
            _fail(path, "replacement must occur exactly once in the resulting search space")


def validate_inherited_search_space(
    parent_spaces: Mapping[str, Sequence[SearchParameter]],
    parameters: Sequence[SearchParameter],
    overrides: Sequence[SearchParameterOverride],
) -> tuple[Mapping[str, Any], ...]:
    """Authenticate inherited parameters or an explicit common narrowing.

    No parameter may disappear. Conflicting parent ranges require one reviewed
    replacement within *all* parent ranges. Kinds, conditions, sampling scale,
    and checkpoint effects remain unchanged. This is intentionally not an
    escape hatch for overriding parent implementation or deployment contracts.
    """
    _validate_search_space_dependencies(parameters, "inherited_search_space")
    _validate_search_overrides(parameters, overrides, tuple(parent_spaces), "search_overrides")
    child = {parameter.name: parameter for parameter in parameters}
    reviewed = {override.name: override for override in overrides}
    inherited: dict[str, dict[str, SearchParameter]] = {}
    for parent_id, parent_parameters in parent_spaces.items():
        _validate_search_space_dependencies(parent_parameters, "parent_search_space")
        for parameter in parent_parameters:
            inherited.setdefault(parameter.name, {})[parent_id] = parameter
    extra = set(reviewed) - set(inherited)
    if extra:
        _fail("search_overrides", f"cannot override non-inherited parameters: {sorted(extra)}")
    audit = []
    for name, owners in sorted(inherited.items()):
        replacement = child.get(name)
        if replacement is None:
            _fail("inherited_search_space", f"omits parent search parameter {name!r}")
        old_hashes = {parent: canonical_hash(parameter) for parent, parameter in owners.items()}
        changed = any(canonical_hash(replacement) != digest for digest in old_hashes.values())
        override = reviewed.get(name)
        if override is None:
            if changed:
                _fail(
                    "inherited_search_space",
                    f"changed or conflicting parent search parameter {name!r} requires an explicit override",
                )
            continue
        if dict(override.parent_parameter_hashes) != old_hashes:
            _fail("search_overrides", f"stale or incomplete parent parameter hashes for {name!r}")
        if not changed:
            _fail("search_overrides", f"redundant override for unchanged parameter {name!r}")
        materially_narrowed = False
        for previous in owners.values():
            for attribute in ("kind", "log_scale", "condition", "checkpoint_shape_effect"):
                if getattr(previous, attribute) != getattr(replacement, attribute):
                    _fail("search_overrides", f"cannot change {attribute} for inherited parameter {name!r}")
            if previous.kind in {ParameterKind.FLOAT, ParameterKind.INTEGER}:
                if replacement.low == replacement.high:
                    _fail("search_overrides", f"replacement for {name!r} must retain a non-degenerate HPO interval")
                if replacement.low < previous.low or replacement.high > previous.high:
                    _fail("search_overrides", f"replacement for {name!r} must narrow every parent range")
                materially_narrowed |= replacement.low > previous.low or replacement.high < previous.high
            elif previous.kind == ParameterKind.CATEGORICAL:
                new_choices = {canonical_hash(value) for value in replacement.choices}
                old_choices = {canonical_hash(value) for value in previous.choices}
                if len(new_choices) < 2:
                    _fail("search_overrides", f"replacement for {name!r} must retain two distinct HPO choices")
                if not new_choices <= old_choices:
                    _fail("search_overrides", f"replacement for {name!r} must narrow every parent's choices")
                materially_narrowed |= new_choices < old_choices
        if not materially_narrowed:
            _fail("search_overrides", f"replacement for {name!r} does not materially narrow search behavior")
        audit.append({
            "name": name,
            "parent_parameter_hashes": dict(sorted(old_hashes.items())),
            "replacement_parameter_hash": canonical_hash(replacement),
            "override_hash": canonical_hash(override),
            "evidence_references": override.evidence_references,
            "rationale": override.rationale,
        })
    return tuple(audit)


def _validate_search_space_dependencies(
    parameters: Sequence[SearchParameter], path: str
) -> None:
    """Require lossless, acyclic, parent-first relational parameters."""
    names = [parameter.name for parameter in parameters]
    if len(names) != len(set(names)):
        _fail(path, "parameter names must be unique")
    seen: dict[str, SearchParameter] = {}
    for index, parameter in enumerate(parameters):
        if parameter.condition:
            parent = parameter.condition["parent"]
            if parent not in seen:
                _fail(
                    f"{path}[{index}].condition.parent",
                    "must name an earlier parameter in the same search space",
                )
            parent_parameter = seen[parent]
            if (
                parameter.kind not in {ParameterKind.FLOAT, ParameterKind.INTEGER}
                or parameter.kind != parent_parameter.kind
                or parameter.log_scale
                or parent_parameter.log_scale
            ):
                _fail(
                    f"{path}[{index}].condition",
                    "relational conditions require two same-kind non-log numeric parameters",
                )
            operator = parameter.condition["operator"]
            if operator == "greater_than_parent":
                feasible_for_every_parent = parameter.high > parent_parameter.high
            elif operator == "greater_or_equal_parent":
                feasible_for_every_parent = parameter.high >= parent_parameter.high
            elif operator == "less_than_parent":
                feasible_for_every_parent = parameter.low < parent_parameter.low
            else:
                feasible_for_every_parent = parameter.low <= parent_parameter.low
            if not feasible_for_every_parent:
                _fail(
                    f"{path}[{index}].condition",
                    "declared bounds cannot satisfy the relation for every parent value",
                )
        seen[parameter.name] = parameter


@dataclass(frozen=True, slots=True)
class ConfigMutation(StrictSchema):
    """Typed set, merge, or delete against a resolved config path."""

    path: tuple[str, ...]
    kind: ConfigMutationKind
    value: Any = None
    expected_value_hash: str | None = None

    def __post_init__(self) -> None:
        """Validate the path, operation kind, and canonical mutation value."""
        _require_enum(self.kind, ConfigMutationKind, "config_mutation.kind")
        if not self.path or any(not isinstance(part, str) or not part for part in self.path):
            _fail("config_mutation.path", "must contain non-empty path components")
        if self.kind == ConfigMutationKind.DELETE and self.value is not None:
            _fail("config_mutation.value", "delete mutations cannot carry a value")
        if self.expected_value_hash is not None and not re.fullmatch(
            r"[0-9a-f]{64}", self.expected_value_hash
        ):
            _fail(
                "config_mutation.expected_value_hash",
                "must be a lowercase SHA-256 digest",
            )
        if self.kind != ConfigMutationKind.DELETE:
            object.__setattr__(self, "value", _freeze(_primitive(self.value, path="config_mutation.value")))


@dataclass(frozen=True, slots=True)
class SourcePatchOperation(StrictSchema):
    """Hash-guarded unified diff against one isolated source file."""

    relative_path: str
    unified_diff: str
    expected_sha256: str | None = None

    def __post_init__(self) -> None:
        """Validate the relative target, diff text, and optional base hash."""
        _validate_relative_path(self.relative_path, "source_patch.relative_path")
        _require_text(self.unified_diff, "source_patch.unified_diff")
        if self.expected_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", self.expected_sha256):
            _fail("source_patch.expected_sha256", "must be a lowercase SHA-256 digest")


@dataclass(frozen=True, slots=True)
class NewFileOperation(StrictSchema):
    """Content-addressed new file created inside an isolated recipe."""

    relative_path: str
    content: str
    executable: bool = False
    content_sha256: str = ""

    def __post_init__(self) -> None:
        """Validate the path and bind its declared hash to content."""
        _validate_relative_path(self.relative_path, "new_file.relative_path")
        _require_text(self.content, "new_file.content", allow_empty=True)
        actual = hashlib.sha256(self.content.encode("utf-8")).hexdigest()
        if self.content_sha256 and self.content_sha256 != actual:
            _fail("new_file.content_sha256", "does not match content")
        object.__setattr__(self, "content_sha256", actual)


@dataclass(frozen=True, slots=True)
class DependencyChange(StrictSchema):
    """Pinned dependency mutation with source and license provenance."""

    name: str
    action: DependencyAction
    version_constraint: str | None = None
    source_location: str | None = None
    revision: str | None = None
    license: str | None = None
    reuse_notes: str = ""

    def __post_init__(self) -> None:
        """Validate dependency pinning and external license disclosure."""
        _require_identifier(self.name, "dependency.name")
        _require_enum(self.action, DependencyAction, "dependency.action")
        if self.action != DependencyAction.REMOVE and not self.version_constraint and not self.revision:
            _fail("dependency", "added or updated dependencies must be pinned by version or revision")
        if self.source_location and not self.license:
            _fail("dependency.license", "is required for externally sourced implementations")


@dataclass(frozen=True, slots=True)
class LicenseReview(StrictSchema):
    """Recorded review state for code or dependency reuse."""

    required: bool
    status: str
    licenses: tuple[str, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        """Validate the review lifecycle against whether review is required."""
        if self.status not in {"not_required", "pending", "approved", "rejected"}:
            _fail("license_review.status", "has an unsupported value")
        if self.required and self.status == "not_required":
            _fail("license_review", "required review cannot be marked not_required")


def required_maturity_level(
    implementation_kind: ImplementationKind,
    *,
    source_patch_operations: Sequence[SourcePatchOperation] = (),
    new_source_files: Sequence[NewFileOperation] = (),
    test_additions: Sequence[NewFileOperation] = (),
    dependency_changes: Sequence[DependencyChange] = (),
    parent_maturity_levels: Sequence[MaturityLevel | int] = (),
) -> MaturityLevel:
    """Derive the fail-closed minimum maturity from concrete mechanisms.

    This calculation deliberately ignores LLM prose and surface labels.  The
    compiler augments it with operator-authored config bindings and
    authenticated parent bundles, while schema and feasibility layers reuse
    the same operation-based floor for defense in depth.
    """
    _require_enum(
        implementation_kind, ImplementationKind, "implementation_kind"
    )
    kind_floor = {
        ImplementationKind.CONFIG_ONLY: MaturityLevel.DECLARED_PARAMETER,
        ImplementationKind.EXISTING_BUT_UNEXPOSED_CAPABILITY:
            MaturityLevel.EXISTING_CAPABILITY,
        ImplementationKind.REGISTERED_RECIPE_PLUGIN:
            MaturityLevel.REGISTERED_PLUGIN,
        ImplementationKind.ISOLATED_SOURCE_PATCH:
            MaturityLevel.ISOLATED_SOURCE_PATCH,
        ImplementationKind.DEPENDENCY_INTEGRATION:
            MaturityLevel.EXTERNAL_INTEGRATION,
        # These kinds name the affected semantic surface, not how that change
        # is realized. Their operations/config bindings establish the floor.
        ImplementationKind.DATA_PIPELINE_CHANGE:
            MaturityLevel.DECLARED_PARAMETER,
        ImplementationKind.MODEL_OR_CHECKPOINT_CHANGE:
            MaturityLevel.DECLARED_PARAMETER,
        ImplementationKind.COMPOSITION_OF_RECIPES:
            MaturityLevel.DECLARED_PARAMETER,
    }[implementation_kind]
    required = int(kind_floor)
    if source_patch_operations or new_source_files or test_additions:
        required = max(required, int(MaturityLevel.ISOLATED_SOURCE_PATCH))
    if dependency_changes:
        required = max(required, int(MaturityLevel.EXTERNAL_INTEGRATION))
    for level in parent_maturity_levels:
        try:
            required = max(required, int(MaturityLevel(level)))
        except (TypeError, ValueError) as exc:
            _fail("parent_maturity_levels", f"contains invalid maturity level {level!r}")
            raise AssertionError from exc  # pragma: no cover
    return MaturityLevel(required)


def validate_implementation_mechanism(
    implementation_kind: ImplementationKind,
    maturity_level: MaturityLevel,
    *,
    source_patch_operations: Sequence[SourcePatchOperation] = (),
    new_source_files: Sequence[NewFileOperation] = (),
    test_additions: Sequence[NewFileOperation] = (),
    dependency_changes: Sequence[DependencyChange] = (),
    parent_recipe_ids: Sequence[str] = (),
    parent_maturity_levels: Sequence[MaturityLevel | int] = (),
    path: str = "implementation",
) -> MaturityLevel:
    """Reject kind/operation contradictions and maturity under-labeling."""
    _require_enum(implementation_kind, ImplementationKind, f"{path}.kind")
    _require_enum(maturity_level, MaturityLevel, f"{path}.maturity_level")
    behavior_source = bool(source_patch_operations or new_source_files)
    any_source = bool(behavior_source or test_additions)
    if implementation_kind in {
        ImplementationKind.CONFIG_ONLY,
        ImplementationKind.EXISTING_BUT_UNEXPOSED_CAPABILITY,
        ImplementationKind.REGISTERED_RECIPE_PLUGIN,
    } and (any_source or dependency_changes):
        _fail(
            path,
            f"{implementation_kind.value} cannot contain source, test, or "
            "dependency operations",
        )
    if implementation_kind == ImplementationKind.ISOLATED_SOURCE_PATCH:
        if not behavior_source:
            _fail(path, "isolated_source_patch requires a source patch or new source file")
        if dependency_changes:
            _fail(
                path,
                "source patches with dependency changes must use dependency_integration",
            )
    if (
        implementation_kind == ImplementationKind.DEPENDENCY_INTEGRATION
        and not dependency_changes
    ):
        _fail(path, "dependency_integration requires at least one dependency change")
    if implementation_kind == ImplementationKind.COMPOSITION_OF_RECIPES:
        if len(parent_recipe_ids) < 2:
            _fail(path, "composition_of_recipes requires at least two parent recipe IDs")
    required = required_maturity_level(
        implementation_kind,
        source_patch_operations=source_patch_operations,
        new_source_files=new_source_files,
        test_additions=test_additions,
        dependency_changes=dependency_changes,
        parent_maturity_levels=parent_maturity_levels,
    )
    if maturity_level < required:
        _fail(
            f"{path}.maturity_level",
            f"level {int(maturity_level)} understates the concrete mechanism; "
            f"minimum is level {int(required)}",
        )
    return required


NON_BASELINE_SEARCH_SPACE_REQUIRED = (
    "non-baseline recipes require at least one recipe-specific search-space "
    "parameter for bounded micro-HPO"
)


@dataclass(frozen=True, slots=True)
class ResearchProposal(StrictSchema):
    """Evidence-backed, falsifiable, implementation-ready technique hypothesis.

    ``estimated_training_cost`` and ``estimated_inference_cost`` are total
    recipe estimates, not deltas from the base trainer.  The implementation
    plan's ``expected_resource_changes`` is instead a non-negative delta.  A
    compiled recipe must conservatively cover the combined proposal totals.
    """

    proposal_id: str
    generation_number: int
    title: str
    mechanism_category: str
    hypothesis: str
    baseline_observation: str
    expected_metric_or_slice_effect: str
    evidence_references: tuple[str, ...]
    implementation_kind: ImplementationKind
    maturity_level: MaturityLevel
    implementation_plan: str
    configuration_changes: tuple[ConfigMutation, ...]
    source_changes: tuple[SourcePatchOperation, ...]
    new_files: tuple[NewFileOperation, ...]
    dependency_changes: tuple[DependencyChange, ...]
    files_or_modules_affected: tuple[str, ...]
    proposed_search_space: tuple[SearchParameter, ...]
    smoke_test_plan: str
    compatibility_tags: tuple[str, ...]
    incompatibility_tags: tuple[str, ...]
    checkpoint_compatibility: str
    estimated_training_cost: ResourceProfile
    estimated_inference_cost: ResourceProfile
    deployment_impact: str
    risk: RiskLevel
    confidence: float
    success_measurement: str
    likely_failure_modes: tuple[str, ...]
    why_metric_should_change: str
    exact_behavior_change: str
    parent_recipe_ids: tuple[str, ...] = ()
    changed_surfaces: tuple[str, ...] = ()
    test_additions: tuple[NewFileOperation, ...] = ()
    checkpoint_shape_effect: CheckpointShapeEffect = CheckpointShapeEffect.UNKNOWN
    license_review: LicenseReview = LicenseReview(False, "not_required")
    status: ProposalStatus = ProposalStatus.PROPOSED
    rejection_reason: str | None = None
    evidence_driven_difference: str | None = None
    resulting_operational_contract: OperationalContract | None = None
    search_parameter_overrides: tuple[SearchParameterOverride, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True}
    )
    recipe_parameter_extensions: tuple[RecipeParameterExtension, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True}
    )
    # Absent on records written before intents and typed predictions existed.
    research_intent: ResearchIntent | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True}
    )
    predicted_effect: PredictedEffect | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True}
    )
    # Absent on records written before exploration coverage was counted.
    changed_choice: SettledChoice | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True}
    )
    variation_scope: VariationScope | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True}
    )
    content_hash: str = ""

    def __post_init__(self) -> None:
        """Validate scientific content and bind immutable proposal identity."""
        _require_identifier(self.proposal_id, "proposal.proposal_id")
        if self.changed_choice is not None:
            _require_enum(self.changed_choice, SettledChoice, "proposal.changed_choice")
        if self.variation_scope is not None:
            _require_enum(self.variation_scope, VariationScope, "proposal.variation_scope")
        if self.research_intent is not None:
            _require_enum(self.research_intent, ResearchIntent, "proposal.research_intent")
        if self.predicted_effect is not None and not isinstance(self.predicted_effect, PredictedEffect):
            _fail("proposal.predicted_effect", "must be a typed PredictedEffect")
        _require_enum(self.implementation_kind, ImplementationKind, "proposal.implementation_kind")
        _require_enum(self.maturity_level, MaturityLevel, "proposal.maturity_level")
        _require_enum(
            self.checkpoint_shape_effect,
            CheckpointShapeEffect,
            "proposal.checkpoint_shape_effect",
        )
        _require_enum(self.risk, RiskLevel, "proposal.risk")
        _require_enum(self.status, ProposalStatus, "proposal.status")
        if isinstance(self.generation_number, bool) or self.generation_number < 0:
            _fail("proposal.generation_number", "must be non-negative")
        required_text = (
            "title", "mechanism_category", "hypothesis", "baseline_observation",
            "expected_metric_or_slice_effect", "implementation_plan", "smoke_test_plan",
            "checkpoint_compatibility", "deployment_impact", "success_measurement",
            "why_metric_should_change", "exact_behavior_change",
        )
        for name in required_text:
            _require_text(getattr(self, name), f"proposal.{name}")
        if not self.evidence_references:
            _fail("proposal.evidence_references", "at least one provenance record is required")
        if not self.likely_failure_modes:
            _fail("proposal.likely_failure_modes", "must identify falsifiable failure modes")
        if not self.changed_surfaces:
            _fail("proposal.changed_surfaces", "must identify the affected trainer surfaces")
        dependency_names = [item.name.casefold() for item in self.dependency_changes]
        if len(dependency_names) != len(set(dependency_names)):
            _fail(
                "proposal.dependency_changes",
                "dependency names must be unique within one resulting environment",
            )
        _validate_search_space_dependencies(
            self.proposed_search_space, "proposal.proposed_search_space"
        )
        _validate_search_overrides(
            self.proposed_search_space, self.search_parameter_overrides,
            self.parent_recipe_ids, "proposal.search_parameter_overrides",
        )
        for override in self.search_parameter_overrides:
            if not set(override.evidence_references) <= set(self.evidence_references):
                _fail("proposal.search_parameter_overrides", "override evidence must be cited by the proposal")
        if self.search_parameter_overrides and not self.evidence_driven_difference:
            _fail("proposal.evidence_driven_difference", "is required for inherited parameter refinement")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(float(self.confidence))
            or not 0.0 <= self.confidence <= 1.0
        ):
            _fail("proposal.confidence", "must be between zero and one")
        if set(self.compatibility_tags) & set(self.incompatibility_tags):
            _fail("proposal", "compatibility and incompatibility tags overlap")
        validate_implementation_mechanism(
            self.implementation_kind,
            self.maturity_level,
            source_patch_operations=self.source_changes,
            new_source_files=self.new_files,
            test_additions=self.test_additions,
            dependency_changes=self.dependency_changes,
            parent_recipe_ids=self.parent_recipe_ids,
            path="proposal",
        )
        failed_statuses = {
            ProposalStatus.REJECTED,
            ProposalStatus.GATE_FAILED,
            ProposalStatus.EXPERIMENT_FAILED,
        }
        if self.status in failed_statuses and not self.rejection_reason:
            _fail(
                "proposal.rejection_reason",
                "is required for rejected or experiment-failed proposals",
            )
        if self.status not in failed_statuses and self.rejection_reason:
            _fail(
                "proposal.rejection_reason",
                "is only valid for rejected or experiment-failed proposals",
            )
        payload = self._hash_payload()
        actual = canonical_hash(payload)
        if self.content_hash and self.content_hash != actual:
            _fail("proposal.content_hash", "does not match canonical proposal content")
        object.__setattr__(self, "content_hash", actual)

    def _hash_payload(self) -> Mapping[str, Any]:
        payload = {
            field.name: getattr(self, field.name)
            for field in fields(self)
            if field.name not in {"content_hash", "status", "rejection_reason"}
            and not (
                field.metadata.get("omit_empty_for_compatibility")
                and _empty_compatibility_value(getattr(self, field.name))
            )
        }
        return payload

    @property
    def semantic_hash(self) -> str:
        """Return a normalized mechanism identity used for deduplication.

        Implementation maturity is deliberately excluded: expressing the same
        behavior as a generated patch instead of an existing trainer capability
        does not make it a scientifically distinct hypothesis.
        """
        return canonical_hash({
            "mechanism_category": self.mechanism_category.strip().casefold(),
            "hypothesis": " ".join(self.hypothesis.casefold().split()),
            "exact_behavior_change": " ".join(self.exact_behavior_change.casefold().split()),
            "changed_surfaces": sorted(set(self.changed_surfaces)),
        })

    @property
    def total_estimated_resource_requirements(self) -> ResourceProfile:
        """Return the conservative train-plus-inference resource floor."""
        return combined_resource_requirements(
            self.estimated_training_cost,
            self.estimated_inference_cost,
        )


@dataclass(frozen=True, slots=True)
class ExperimentPlan(StrictSchema):
    """Typed, shell-free implementation and experiment-plan DSL.

    ``expected_resource_changes`` is the non-negative resource delta relative
    to the trainer adapter's declared base profile.  It cannot replace or lower
    the associated proposal's total training and inference estimates.
    """

    plan_id: str
    proposal_id: str
    base_source_revision: str
    maturity_level: MaturityLevel
    implementation_kind: ImplementationKind
    configuration_mutations: tuple[ConfigMutation, ...]
    source_patch_operations: tuple[SourcePatchOperation, ...]
    new_source_files: tuple[NewFileOperation, ...]
    dependency_changes: tuple[DependencyChange, ...]
    test_additions: tuple[NewFileOperation, ...]
    training_intention: str
    evaluation_intention: str
    recipe_search_space: tuple[SearchParameter, ...]
    expected_resource_changes: ResourceProfile
    changed_surfaces: tuple[str, ...]
    checkpoint_shape_effect: CheckpointShapeEffect = CheckpointShapeEffect.UNKNOWN
    parent_recipe_ids: tuple[str, ...] = ()
    resulting_operational_contract: OperationalContract | None = None
    search_parameter_overrides: tuple[SearchParameterOverride, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True}
    )
    recipe_parameter_extensions: tuple[RecipeParameterExtension, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True}
    )

    def __post_init__(self) -> None:
        """Validate exact implementation operations and required maturity."""
        _require_identifier(self.plan_id, "experiment_plan.plan_id")
        _require_identifier(self.proposal_id, "experiment_plan.proposal_id")
        _require_enum(self.maturity_level, MaturityLevel, "experiment_plan.maturity_level")
        _require_enum(self.implementation_kind, ImplementationKind, "experiment_plan.implementation_kind")
        _require_enum(
            self.checkpoint_shape_effect,
            CheckpointShapeEffect,
            "experiment_plan.checkpoint_shape_effect",
        )
        _require_text(self.base_source_revision, "experiment_plan.base_source_revision")
        _require_text(self.training_intention, "experiment_plan.training_intention")
        _require_text(self.evaluation_intention, "experiment_plan.evaluation_intention")
        if not self.changed_surfaces:
            _fail("experiment_plan.changed_surfaces", "must not be empty")
        validate_implementation_mechanism(
            self.implementation_kind,
            self.maturity_level,
            source_patch_operations=self.source_patch_operations,
            new_source_files=self.new_source_files,
            test_additions=self.test_additions,
            dependency_changes=self.dependency_changes,
            parent_recipe_ids=self.parent_recipe_ids,
            path="experiment_plan",
        )
        dependency_names = [item.name.casefold() for item in self.dependency_changes]
        if len(dependency_names) != len(set(dependency_names)):
            _fail(
                "experiment_plan.dependency_changes",
                "dependency names must be unique within one resulting environment",
            )
        _validate_search_space_dependencies(
            self.recipe_search_space, "experiment_plan.recipe_search_space"
        )
        _validate_search_overrides(
            self.recipe_search_space, self.search_parameter_overrides,
            self.parent_recipe_ids, "experiment_plan.search_parameter_overrides",
        )


@dataclass(frozen=True, slots=True)
class CompatibilityMetadata(StrictSchema):
    """Recipe surfaces and identities used by compatibility analysis."""

    changed_surfaces: tuple[str, ...]
    compatibility_tags: tuple[str, ...] = ()
    incompatibility_tags: tuple[str, ...] = ()
    checkpoint_shape_fingerprint: str | None = None
    processor_fingerprint: str | None = None
    dependency_identity: str = ""
    deployment_properties: tuple[str, ...] = ()
    deployment_impacts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate deployment properties and impact tokens."""
        _validate_contract_tokens(
            self.deployment_properties,
            "compatibility.deployment_properties",
        )
        _validate_contract_tokens(
            self.deployment_impacts,
            "compatibility.deployment_impacts",
        )


@dataclass(frozen=True, slots=True)
class RecipeBundle(StrictSchema):
    """Immutable compiled recipe, source, commands, contracts, and hashes."""

    recipe_id: str
    parent_recipe_ids: tuple[str, ...]
    base_source_revision: str
    resulting_model_fingerprint: str
    checkpoint_shape_effect: CheckpointShapeEffect
    source_patch_plugin_hash: str
    isolated_source_path: str
    dependency_identity: str
    resolved_base_config: Mapping[str, Any]
    recipe_search_space: tuple[SearchParameter, ...]
    training_command: CommandInvocation
    evaluation_command: CommandInvocation
    dataset_contract: DatasetSpec
    evaluator_contract: EvaluatorSpec
    resource_profile: ResourceProfile
    checkpoint_policy: CheckpointPolicy
    compatibility: CompatibilityMetadata
    output_root: str
    implementation_kind: ImplementationKind
    maturity_level: MaturityLevel
    experiment_plan_hash: str = ""
    compilation_manifest_hash: str = ""
    compiler_control_hashes: Mapping[str, str] = field(default_factory=dict)
    disabled_final_test_policy: FinalTestPolicy | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True},
    )
    scientific_qualification: str | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True},
    )
    content_hash: str = ""

    def __post_init__(self) -> None:
        """Validate recipe isolation and bind the complete bundle content."""
        _require_identifier(self.recipe_id, "recipe.recipe_id")
        if self.scientific_qualification is not None:
            if (self.scientific_qualification != "engineering_only_historical_input_reuse"
                    or self.disabled_final_test_policy is None):
                _fail("recipe.scientific_qualification", "engineering reuse requires disabled final evaluation")
        _require_enum(self.implementation_kind, ImplementationKind, "recipe.implementation_kind")
        _require_enum(self.maturity_level, MaturityLevel, "recipe.maturity_level")
        if self.disabled_final_test_policy is not None:
            if (
                not isinstance(self.disabled_final_test_policy, FinalTestPolicy)
                or not self.disabled_final_test_policy.disabled
                or any(split.purpose.is_test for split in self.dataset_contract.splits)
            ):
                _fail("recipe.disabled_final_test_policy", "requires explicit disabled policy and no test splits")
        _require_enum(
            self.checkpoint_shape_effect,
            CheckpointShapeEffect,
            "recipe.checkpoint_shape_effect",
        )
        _require_text(self.base_source_revision, "recipe.base_source_revision")
        _require_text(
            self.resulting_model_fingerprint,
            "recipe.resulting_model_fingerprint",
        )
        if (
            self.checkpoint_shape_effect != CheckpointShapeEffect.PRESERVES
            and not re.fullmatch(r"[0-9a-f]{64}", self.resulting_model_fingerprint)
        ):
            _fail(
                "recipe.resulting_model_fingerprint",
                "changed or unknown checkpoint shapes require a deterministic SHA-256 identity",
            )
        for name in ("source_patch_plugin_hash", "dependency_identity"):
            value = getattr(self, name)
            if not re.fullmatch(r"[0-9a-f]{64}", value):
                _fail(f"recipe.{name}", "must be a lowercase SHA-256 digest")
        for name in ("experiment_plan_hash", "compilation_manifest_hash"):
            value = getattr(self, name)
            if value and not re.fullmatch(r"[0-9a-f]{64}", value):
                _fail(f"recipe.{name}", "must be empty or a lowercase SHA-256 digest")
        if not isinstance(self.compiler_control_hashes, Mapping):
            _fail("recipe.compiler_control_hashes", "must be an object")
        control_hashes = dict(self.compiler_control_hashes)
        for relative_path, digest in control_hashes.items():
            if not isinstance(relative_path, str):
                _fail(
                    "recipe.compiler_control_hashes",
                    "record paths must be strings",
                )
            parsed = PurePosixPath(relative_path)
            if (
                not relative_path
                or "\\" in relative_path
                or parsed.is_absolute()
                or ".." in parsed.parts
                or parsed.as_posix() != relative_path
            ):
                _fail(
                    "recipe.compiler_control_hashes",
                    f"contains unsafe relative path {relative_path!r}",
                )
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                _fail(
                    f"recipe.compiler_control_hashes.{relative_path}",
                    "must be a lowercase SHA-256 digest",
                )
        object.__setattr__(
            self, "compiler_control_hashes", MappingProxyType(control_hashes)
        )
        _validate_search_space_dependencies(
            self.recipe_search_space, "recipe.recipe_search_space"
        )
        _require_text(self.isolated_source_path, "recipe.isolated_source_path")
        _require_text(self.output_root, "recipe.output_root")
        object.__setattr__(self, "resolved_base_config", _freeze(self.resolved_base_config))
        if Path(self.isolated_source_path).resolve() == Path(self.output_root).resolve():
            _fail("recipe.output_root", "must be isolated from source")
        payload = {
            field.name: getattr(self, field.name)
            for field in fields(self) if field.name != "content_hash"
            and not (
                field.metadata.get("omit_empty_for_compatibility")
                and _empty_compatibility_value(getattr(self, field.name))
            )
        }
        actual = canonical_hash(payload)
        if self.content_hash and self.content_hash != actual:
            _fail("recipe.content_hash", "does not match bundle content")
        object.__setattr__(self, "content_hash", actual)


@dataclass(frozen=True, slots=True)
class LearningCurvePoint(StrictSchema):
    """Metrics and elapsed time observed at one training step."""

    step: int
    metrics: Mapping[str, float]
    wall_time_seconds: float = 0.0

    def __post_init__(self) -> None:
        """Validate the step, metric mapping, and elapsed time."""
        if self.step < 0:
            _fail("curve.step", "must be non-negative")
        object.__setattr__(self, "metrics", _freeze(self.metrics))
        _validate_metric_mapping(self.metrics, "curve.metrics")
        _require_nonnegative(self.wall_time_seconds, "curve.wall_time_seconds")


def _validate_learning_curve(
    points: Sequence[LearningCurvePoint], path: str,
) -> None:
    """Require emitted curve records to be strictly ordered and unambiguous."""
    previous_step: int | None = None
    previous_wall_time: float | None = None
    for index, point in enumerate(points):
        if previous_step is not None and point.step <= previous_step:
            relation = "duplicate" if point.step == previous_step else "unordered"
            _fail(
                f"{path}[{index}].step",
                f"{relation} learning-curve step {point.step}; steps must increase",
            )
        if (
            previous_wall_time is not None
            and point.wall_time_seconds < previous_wall_time
        ):
            _fail(
                f"{path}[{index}].wall_time_seconds",
                "learning-curve elapsed time must be non-decreasing",
            )
        previous_step = point.step
        previous_wall_time = point.wall_time_seconds


@dataclass(frozen=True, slots=True)
class ParsedTrainerResult(StrictSchema):
    """Validated evidence parsed from one trainer evaluation result."""

    metrics: Mapping[str, float]
    slice_metrics: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    learning_curve: tuple[LearningCurvePoint, ...] = ()
    resource_usage: ResourceProfile = ResourceProfile()
    resource_provenance: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Freeze result mappings and validate every measured value."""
        object.__setattr__(self, "metrics", _freeze(self.metrics))
        object.__setattr__(self, "slice_metrics", _freeze(self.slice_metrics))
        object.__setattr__(
            self, "resource_provenance", _freeze(self.resource_provenance)
        )
        if not self.metrics:
            _fail("parsed_trainer_result.metrics", "must not be empty")
        _validate_metric_mapping(self.metrics, "parsed_trainer_result.metrics")
        for name, values in self.slice_metrics.items():
            _require_text(name, "parsed_trainer_result.slice_metrics.<key>")
            _validate_metric_mapping(
                values, f"parsed_trainer_result.slice_metrics.{name}"
            )
        _validate_learning_curve(
            self.learning_curve, "parsed_trainer_result.learning_curve"
        )
        resource_fields = set(ResourceProfile.__dataclass_fields__)
        unknown = sorted(set(self.resource_provenance) - resource_fields)
        if unknown:
            _fail(
                "parsed_trainer_result.resource_provenance",
                f"unknown ResourceProfile field(s): {unknown}",
            )
        for name, provenance in self.resource_provenance.items():
            _require_text(
                provenance,
                f"parsed_trainer_result.resource_provenance.{name}",
            )


@dataclass(frozen=True, slots=True)
class ExperimentResult(StrictSchema):
    """Typed metrics, slices, curves, costs, and checkpoints from one run."""

    experiment_id: str
    recipe_id: str
    status: ExperimentStatus
    split_name: str
    split_purpose: SplitPurpose
    metrics: Mapping[str, float]
    resource_usage: ResourceProfile
    seed: int
    fold: int | None = None
    fidelity: Mapping[str, Any] = field(default_factory=dict)
    slice_metrics: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    learning_curve: tuple[LearningCurvePoint, ...] = ()
    resource_provenance: Mapping[str, str] = field(default_factory=dict)
    checkpoint_best: str | None = None
    checkpoint_latest: str | None = None
    failure_reason: str | None = None
    faithful: bool = False
    started_at: dt.datetime | None = None
    completed_at: dt.datetime | None = None
    trial_parameters: Mapping[str, Any] = field(default_factory=dict, metadata={"omit_empty_for_compatibility": True})
    split_metrics: Mapping[str, Mapping[str, float]] = field(default_factory=dict, metadata={"omit_empty_for_compatibility": True})

    def __post_init__(self) -> None:
        """Validate metric evidence and terminal failure semantics."""
        _require_identifier(self.experiment_id, "experiment.experiment_id")
        _require_identifier(self.recipe_id, "experiment.recipe_id")
        _require_enum(self.status, ExperimentStatus, "experiment.status")
        _require_enum(self.split_purpose, SplitPurpose, "experiment.split_purpose")
        _require_identifier(self.split_name, "experiment.split_name")
        object.__setattr__(self, "metrics", _freeze(self.metrics))
        object.__setattr__(self, "slice_metrics", _freeze(self.slice_metrics))
        object.__setattr__(
            self, "resource_provenance", _freeze(self.resource_provenance)
        )
        object.__setattr__(self, "fidelity", _freeze(self.fidelity))
        object.__setattr__(self, "trial_parameters", _freeze(self.trial_parameters))
        canonical_json(self.trial_parameters)
        object.__setattr__(self, "split_metrics", _freeze(self.split_metrics))
        for split, values in self.split_metrics.items():
            _require_identifier(split, "experiment.split_metrics.split_name")
            _validate_metric_mapping(values, f"experiment.split_metrics.{split}")
        _validate_metric_mapping(self.metrics, "experiment.metrics")
        for name, values in self.slice_metrics.items():
            _validate_metric_mapping(values, f"experiment.slice_metrics.{name}")
        _validate_learning_curve(self.learning_curve, "experiment.learning_curve")
        unknown_resource_fields = sorted(
            set(self.resource_provenance) - set(ResourceProfile.__dataclass_fields__)
        )
        if unknown_resource_fields:
            _fail(
                "experiment.resource_provenance",
                f"unknown ResourceProfile field(s): {unknown_resource_fields}",
            )
        for name, provenance in self.resource_provenance.items():
            _require_text(provenance, f"experiment.resource_provenance.{name}")
        failed = self.status in {ExperimentStatus.FAILED, ExperimentStatus.CANCELLED}
        if failed != bool(self.failure_reason):
            _fail("experiment.failure_reason", "must be present exactly for failed or cancelled results")
        if self.started_at and self.completed_at and self.completed_at < self.started_at:
            _fail("experiment.completed_at", "cannot precede started_at")


class ExpectationOutcome(str, Enum):
    """How a measured result compares with the prediction registered for it."""

    AS_PREDICTED = "as_predicted"
    UNEXPECTED_IMPROVEMENT = "unexpected_improvement"
    UNEXPECTED_DEGRADATION = "unexpected_degradation"
    NOT_COMPARABLE = "not_comparable"

    @property
    def is_unexpected(self) -> bool:
        """Return whether the measurement left the predicted interval."""
        return self in {
            ExpectationOutcome.UNEXPECTED_IMPROVEMENT,
            ExpectationOutcome.UNEXPECTED_DEGRADATION,
        }


@dataclass(frozen=True, slots=True)
class ExpectationRecord(StrictSchema):
    """Controller-computed comparison of one recipe with its own prediction.

    Every number is a measurement or a declared input; nothing is produced by a
    research model. Changes are oriented so that a positive value is better.

    ``tolerance`` is the amount by which the measured change must leave the
    predicted interval before the outcome is called unexpected, and
    ``tolerance_basis`` says what it rests on. On the improvement side
    ``selection_allowance`` is added, because the measured value is the best of
    ``selected_from_trials`` tuned runs. ``incumbent_change`` is the best
    measured change among the recipe's parents (zero without parents): a
    refinement that merely matches the recipe it refines has found nothing.

    ``candidate`` marks a result that passed a deliberately loose first screen.
    The controller then trains the same configuration again under the seeds of
    the baseline repeats; ``replication_runs``, ``replicated_change`` (the mean
    paired difference from the baseline run of the same seed) and
    ``replication_margin`` record what that showed. ``lead`` marks the only
    records that reserve follow-up experiments: after replication, the lower
    bound of the paired improvement exceeds the prediction, the baseline and
    the incumbent; without replication, the single screening result exceeds
    them by the stricter single-run margin. Either way the judgement rests on
    a run-to-run noise scale that was measured or declared. A lead is not a
    confirmed effect; confirmation on separate data and seeds remains the test.
    """

    record_id: str
    recipe_id: str
    proposal_id: str
    research_intent: ResearchIntent
    metric: str
    outcome: ExpectationOutcome
    tolerance: float
    tolerance_basis: str
    baseline_value: float | None = None
    observed_value: float | None = None
    observed_change: float | None = None
    predicted_change_low: float | None = None
    predicted_change_high: float | None = None
    transient_degradation_predicted: bool | None = None
    transient_degradation_observed: bool | None = None
    largest_interim_shortfall: float | None = None
    largest_interim_shortfall_step: int | None = None
    experiment_id: str | None = None
    note: str = ""
    generation_number: int = 0
    lead: bool = False
    noise_standard_deviation: float | None = None
    noise_runs: int | None = None
    selection_allowance: float = 0.0
    selected_from_trials: int | None = None
    baseline_source: str = ""
    method: str = ""
    incumbent_change: float = 0.0
    candidate: bool = False
    replication_runs: int | None = None
    replicated_change: float | None = None
    replication_margin: float | None = None

    def __post_init__(self) -> None:
        """Validate identities, enums and finite measurements."""
        for name in ("record_id", "recipe_id", "proposal_id"):
            _require_identifier(getattr(self, name), f"expectation_record.{name}")
        if (isinstance(self.generation_number, bool) or not isinstance(self.generation_number, int)
                or self.generation_number < 0):
            _fail("expectation_record.generation_number", "must be a non-negative integer")
        if not isinstance(self.lead, bool):
            _fail("expectation_record.lead", "must be boolean")
        if self.lead and (
            self.outcome != ExpectationOutcome.UNEXPECTED_IMPROVEMENT
            or self.noise_standard_deviation is None
        ):
            _fail(
                "expectation_record.lead",
                "requires an unexpected improvement judged against a noise scale",
            )
        if not isinstance(self.candidate, bool):
            _fail("expectation_record.candidate", "must be boolean")
        _require_finite(self.incumbent_change, "expectation_record.incumbent_change")
        for name in ("replicated_change", "replication_margin"):
            value = getattr(self, name)
            if value is not None:
                _require_finite(value, f"expectation_record.{name}")
        if (self.replication_runs is None) != (self.replicated_change is None) or (
            self.replication_runs is None
        ) != (self.replication_margin is None):
            _fail("expectation_record", "replication fields are recorded together or not at all")
        for name in ("noise_runs", "selected_from_trials", "replication_runs"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                _fail(f"expectation_record.{name}", "must be a positive integer or null")
        _require_finite(self.selection_allowance, "expectation_record.selection_allowance")
        if self.selection_allowance < 0:
            _fail("expectation_record.selection_allowance", "must be non-negative")
        if self.noise_standard_deviation is not None:
            _require_finite(
                self.noise_standard_deviation, "expectation_record.noise_standard_deviation"
            )
            if self.noise_standard_deviation < 0:
                _fail("expectation_record.noise_standard_deviation", "must be non-negative")
        for name in ("baseline_source", "method"):
            if not isinstance(getattr(self, name), str):
                _fail(f"expectation_record.{name}", "must be text")
        _require_enum(self.research_intent, ResearchIntent, "expectation_record.research_intent")
        _require_enum(self.outcome, ExpectationOutcome, "expectation_record.outcome")
        _require_text(self.metric, "expectation_record.metric")
        _require_text(self.tolerance_basis, "expectation_record.tolerance_basis")
        _require_finite(self.tolerance, "expectation_record.tolerance")
        if self.tolerance < 0:
            _fail("expectation_record.tolerance", "must be non-negative")
        for name in (
            "baseline_value", "observed_value", "observed_change", "predicted_change_low",
            "predicted_change_high", "largest_interim_shortfall",
        ):
            value = getattr(self, name)
            if value is not None:
                _require_finite(value, f"expectation_record.{name}")
        for name in ("transient_degradation_predicted", "transient_degradation_observed"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                _fail(f"expectation_record.{name}", "must be boolean or null")
        if self.outcome != ExpectationOutcome.NOT_COMPARABLE and (
            self.observed_change is None or self.predicted_change_low is None
            or self.predicted_change_high is None
        ):
            _fail("expectation_record", "a compared outcome requires a measured change and a prediction")


@dataclass(frozen=True, slots=True)
class ResearchEvidencePacket(StrictSchema):
    """Complete cross-recipe evidence supplied to the next generation."""

    generation_number: int
    proposal_ids: tuple[str, ...]
    proposal_statuses: Mapping[str, ProposalStatus]
    implementation_statuses: Mapping[str, str]
    experiment_results: tuple[ExperimentResult, ...]
    exact_failures: Mapping[str, str]
    overall_metrics: Mapping[str, Mapping[str, float]]
    secondary_metrics: Mapping[str, Mapping[str, float]]
    slice_metrics: Mapping[str, Mapping[str, Mapping[str, float]]]
    learning_curves: Mapping[str, tuple[LearningCurvePoint, ...]]
    recipe_hpo_sensitivity: Mapping[str, Mapping[str, float]]
    seed_fold_variance: Mapping[str, Mapping[str, float]]
    cost_evidence: Mapping[str, ResourceProfile]
    compatibility_findings: tuple[str, ...]
    remaining_failure_modes: tuple[str, ...]
    pareto_frontier_recipe_ids: tuple[str, ...]
    confidence: float | None
    uncertainty: str
    evidence_record_ids: tuple[str, ...] = ()
    analysis_notes: Mapping[str, str] = field(default_factory=dict, metadata={"omit_empty_for_compatibility": True})
    # Predictions against measurements; empty for packets written before predictions existed.
    expectation_ledger: tuple[ExpectationRecord, ...] = field(
        default=(), metadata={"omit_empty_for_compatibility": True}
    )

    def __post_init__(self) -> None:
        """Freeze generation evidence and validate proposal coverage."""
        if isinstance(self.generation_number, bool) or self.generation_number < 0:
            _fail("evidence_packet.generation_number", "must be non-negative")
        ledger_ids = [record.record_id for record in self.expectation_ledger]
        if len(ledger_ids) != len(set(ledger_ids)):
            _fail("evidence_packet.expectation_ledger", "record identities must be unique")
        if any(record.proposal_id not in self.proposal_ids for record in self.expectation_ledger):
            _fail("evidence_packet.expectation_ledger", "must refer only to packet proposals")
        for name in (
            "proposal_statuses", "implementation_statuses", "exact_failures",
            "overall_metrics", "secondary_metrics", "slice_metrics", "learning_curves",
            "recipe_hpo_sensitivity", "seed_fold_variance", "cost_evidence", "analysis_notes",
        ):
            object.__setattr__(self, name, _freeze(getattr(self, name)))
        if set(self.proposal_ids) != set(self.proposal_statuses):
            _fail("evidence_packet.proposal_statuses", "must cover every and only packet proposal")
        if any(not isinstance(status, ProposalStatus) for status in self.proposal_statuses.values()):
            _fail("evidence_packet.proposal_statuses", "must contain ProposalStatus values")
        for recipe_id, metrics in self.overall_metrics.items():
            _validate_metric_mapping(metrics, f"evidence_packet.overall_metrics.{recipe_id}")
        for recipe_id, metrics in self.secondary_metrics.items():
            _validate_metric_mapping(metrics, f"evidence_packet.secondary_metrics.{recipe_id}")
        for recipe_id, slices in self.slice_metrics.items():
            for slice_name, metrics in slices.items():
                _validate_metric_mapping(
                    metrics, f"evidence_packet.slice_metrics.{recipe_id}.{slice_name}"
                )
        for group_name in ("recipe_hpo_sensitivity", "seed_fold_variance"):
            for recipe_id, values in getattr(self, group_name).items():
                _validate_metric_mapping(values, f"evidence_packet.{group_name}.{recipe_id}")
        test_results = [
            result.experiment_id for result in self.experiment_results
            if result.split_purpose.is_test
        ]
        if test_results:
            _fail(
                "evidence_packet.experiment_results",
                f"test-derived results are forbidden in research generations: {test_results}",
            )
        if self.confidence is not None and (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(float(self.confidence))
            or not 0.0 <= self.confidence <= 1.0
        ):
            _fail("evidence_packet.confidence", "must be between zero and one")
        _require_text(self.uncertainty, "evidence_packet.uncertainty")


def _require_finite(value: Any, path: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        _fail(path, "must be a finite number")


def _validate_metric_mapping(values: Mapping[str, Any], path: str) -> None:
    for name, value in values.items():
        _require_identifier(name, f"{path}.<key>")
        _require_finite(value, f"{path}.{name}")


def _normalize_contract_token(value: str) -> str:
    return " ".join(value.casefold().split())


def _add_optional_resources(left: int | None, right: int | None) -> int | None:
    if left is None:
        return right
    if right is None:
        return left
    return left + right


def _merge_resource_identity(
    left: str | None, right: str | None, name: str,
) -> str | None:
    if left is None:
        return right
    if right is None:
        return left
    if _normalize_contract_token(left) != _normalize_contract_token(right):
        _fail(
            f"resource_profile.{name}",
            f"cannot add incompatible resource identities {left!r} and {right!r}",
        )
    return left


__all__ = [
    "AdapterCapabilities", "BaselineSpec", "BudgetAmount", "BudgetEnvelope",
    "BudgetValue", "CheckpointPolicy", "CheckpointShapeEffect", "CommandInvocation", "CommandTemplate",
    "ConfirmationAggregation", "ConfirmationDecisionPolicy",
    "CompatibilityMetadata", "ComputeBudget", "ConfigFieldBinding", "ConfigMutation",
    "ConfigMutationKind", "DatasetSpec", "DependencyAction", "DependencyChange",
    "DeploymentConstraints", "EngineeringReuseApproval", "EvaluatorSpec", "ExecutionBlockedError",
    "ExpectationOutcome", "ExpectationRecord", "PredictedEffect", "ResearchIntent",
    "SettledChoice", "VariationScope",
    "effective_research_intent",
    "ExperimentPlan", "ExperimentResult", "ExperimentStatus", "FinalTestPolicy",
    "HardwareLimits", "ImplementationKind", "InputArtifactProvenance", "LearningCurvePoint", "LicenseReview",
    "MaturityLevel", "MetricDirection", "MetricParserSpec", "MetricSpec",
    "NewFileOperation", "ObjectivePolicy", "OperationalContract", "ParameterKind",
    "ParsedTrainerResult",
    "ProblemSpec",
    "ProposalStatus", "RecipeBundle", "RecipeConfigExtensionPoint",
    "RecipeParameterExtension", "RegisteredRecipePlugin", "RepositorySpec",
    "RemoteInputFile", "RemoteInputManifest", "SharedReferenceInput", "TrainingValidationInput",
    "ResearchEvidencePacket",
    "ResearchProposal", "ResourceProfile", "ResourcePlanningEstimate", "RiskLevel", "SchemaValidationError",
    "SearchParameter", "SearchParameterOverride", "SolutionConstraints", "SourceEvidenceAttestation",
    "SourceEvidenceIdentityKind", "SourcePatchOperation", "SplitPurpose",
    "SplitSpec", "StrictSchema", "TrainerAdapterSpec", "TrainerIdentitySpec",
    "TrustedFeasibilityHarnessSpec", "TrustedFoldPartitionerSpec",
    "TrainingConstraints", "UnresolvedFact", "ValidationPolicy", "canonical_hash",
    "canonical_json", "combined_resource_requirements",
    "required_maturity_level", "resource_requirement_shortfalls",
    "validate_implementation_mechanism",
    "validate_inherited_search_space",
    "validate_recipe_parameter_value",
]
