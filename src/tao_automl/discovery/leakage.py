# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared structured-data semantics for the final-test firewall.

This module intentionally contains no discovery-model or task-specific metric
names.  Evidence collection, prompt construction, and durable diagnostics use
the same normalization and scope vocabulary so a spelling accepted at one
boundary cannot bypass another one.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any


TEST_PURPOSE_KEYS = frozenset({
    "split",
    "split_name",
    "split_purpose",
    "split_role",
    "split_type",
    "data_split",
    "dataset_split",
    "dataset_purpose",
    "purpose",
    "eval_split",
    "evaluation_split",
    "evaluation_dataset",
    "evaluation_partition",
    "partition",
    "partition_name",
    "subset",
    "subset_name",
    "phase",
    "evaluation_phase",
    "evaluation_stage",
    "lifecycle_phase",
    "run_phase",
    "stage",
})

TEST_PURPOSE_VALUES = frozenset({
    "test",
    "test_set",
    "test_split",
    "test_data",
    "testing",
    "private_test",
    "blind_test",
    "final_test",
    "test_evaluation",
    "final_evaluation",
    "frozen_final",
    "holdout",
    "hold_out",
    "final_holdout",
    "final_hold_out",
    "held_out",
    "heldout",
    "held_out_test",
    "heldout_test",
})

TEST_NAMESPACE_KEYS = TEST_PURPOSE_VALUES

NESTED_SCOPE_CONTAINER_KEYS = frozenset({
    "context",
    "eval",
    "evaluation",
    "meta",
    "metadata",
    "partition",
    "provenance",
    "run",
    "scope",
    "split",
})

MEASUREMENT_TOKENS = frozenset({
    "accuracy", "auc", "auroc", "bleu", "cer", "curve", "curves", "dice",
    "error", "errors", "f1", "fitness", "iou", "latency", "loss", "mae",
    "map", "metric", "metrics", "mse", "objective", "objectives",
    "performance", "perplexity", "precision", "prediction", "predictions",
    "quality", "recall", "result", "results", "reward", "rewards", "rmse",
    "rouge", "score", "scores", "throughput", "wer",
})

TEST_DATA_TOKENS = frozenset({
    "analysis", "analyses", "artifact", "artifacts", "checkpoint", "checkpoints",
    "data", "dataset", "datum", "diagnosis", "diagnostic", "example", "examples",
    "failure", "failures", "feature", "features", "finding", "findings", "instance",
    "instances", "label", "labels", "note", "notes", "observation", "observations",
    "output", "outputs", "pattern", "patterns", "payload", "raw", "recommendation",
    "recommendations", "record", "records", "report", "reports", "row", "rows",
    "sample", "samples", "slice", "slices", "summary", "summaries", "target",
    "targets", "value", "values",
})

PROTOCOL_COORDINATE_TOKENS = frozenset({
    "batch", "batches", "count", "counts", "epoch", "epochs", "fold", "folds",
    "id", "ids", "index", "indices", "limit", "max", "maximum", "min",
    "minimum", "num", "number", "sample", "samples", "second", "seconds",
    "seed", "seeds", "size", "sizes", "step", "steps", "timeout", "version",
    "versions", "code", "duration", "elapsed", "exit", "return", "status",
})

_NUMERIC_TEXT_RE = re.compile(
    r"^[\s]*[-+]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?%?|"
    r"nan|inf(?:inity)?)[\s]*$",
    re.IGNORECASE,
)
_SCOPED_TEXT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:final[\s_-]*test|test(?:[\s_-]*split)?|"
    r"hold[\s_-]*out|held[\s_-]*out|final[\s_-]*evaluation)"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_STRONG_SCOPED_TEXT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:final[\s_-]*test|test[\s_-]*split|"
    r"hold[\s_-]*out|held[\s_-]*out|final[\s_-]*evaluation)"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_TEXT_NUMBER_PATTERN = (
    r"(?<![A-Za-z0-9_])[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
    r"(?:[eE][-+]?\d+)?%?(?![A-Za-z0-9_])"
)
_TEXT_NUMBER_RE = re.compile(_TEXT_NUMBER_PATTERN)
_MEASURED_VERB_RE = re.compile(
    r"\b(?:was|were|measured|observed|reported|achieved|reached|obtained|"
    r"scored|result)\b",
    re.IGNORECASE,
)
_TARGET_SUBJECT_RE = re.compile(
    r"\b(?:target|goal|required|requirement|minimum|maximum|threshold|must)\s*$|"
    r"^\s*(?:(?:the|our|a)\s+)?(?:target|goal|requirement|minimum|maximum|threshold)"
    r"\s+(?:for|of)\b|^\s*(?:(?:the|our|a)\s+)?required\b",
    re.IGNORECASE,
)
_GENERIC_ASSIGNMENT_RE = re.compile(
    rf"(?P<name>[A-Za-z][A-Za-z0-9 _./-]{{0,96}}?)\s*(?:[:=]|\bis\b|\bare\b)\s*"
    rf"(?P<number>{_TEXT_NUMBER_PATTERN})",
    re.IGNORECASE,
)


def normalize_structured_key(value: Any) -> str:
    """Normalize punctuation and camel-case boundaries identically everywhere."""
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(value))
    return re.sub(r"[^a-z0-9]+", "_", text.casefold()).strip("_")


def is_test_purpose_value(value: Any) -> bool:
    """Return whether a scalar declares a final/test-only lifecycle scope."""
    return isinstance(value, str) and normalize_structured_key(value) in TEST_PURPOSE_VALUES


def mapping_declares_test_scope(value: Mapping[Any, Any]) -> bool:
    """Recognize a direct typed split/phase declaration in one object."""
    return any(
        normalize_structured_key(key) in TEST_PURPOSE_KEYS
        and is_test_purpose_value(child)
        for key, child in value.items()
    )


def _contains_scope_declaration(value: Any) -> bool:
    if isinstance(value, Mapping):
        if mapping_declares_test_scope(value):
            return True
        return any(_contains_scope_declaration(child) for child in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(_contains_scope_declaration(child) for child in value)
    return False


def mapping_has_nested_envelope_test_scope(value: Mapping[Any, Any]) -> bool:
    """Recognize metadata/split/run envelopes whose result is a sibling field."""
    return any(
        normalize_structured_key(key) in NESTED_SCOPE_CONTAINER_KEYS
        and _contains_scope_declaration(child)
        for key, child in value.items()
    )


def is_measurement_key(value: Any) -> bool:
    """Return whether a structured key denotes a measured result."""
    return bool(set(normalize_structured_key(value).split("_")) & MEASUREMENT_TOKENS)


def is_test_scope_key(value: Any) -> bool:
    """Recognize scoped keys while excluding ordinary unit-test metadata keys."""
    normalized = normalize_structured_key(value)
    tokens = tuple(part for part in normalized.split("_") if part)
    token_set = set(tokens)
    if token_set & {
        "holdout", "heldout", "finaltest", "finalholdout",
    }:
        return True
    if normalized in TEST_NAMESPACE_KEYS:
        return True
    return "test" in token_set and not token_set <= {
        "test", "tests", "smoke", "unit", "integration", "plan", "plans",
        "addition", "additions", "command", "commands", "path", "paths",
    }


def is_protocol_coordinate_key(value: Any) -> bool:
    """Return whether a key denotes non-result experiment coordinates."""
    if is_measurement_key(value):
        return False
    return bool(
        set(normalize_structured_key(value).split("_"))
        & PROTOCOL_COORDINATE_TOKENS
    )


def is_numeric_measurement_scalar(value: Any) -> bool:
    """Recognize numeric values, including common evaluator string encodings."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    return isinstance(value, str) and bool(_NUMERIC_TEXT_RE.fullmatch(value))


def has_material_payload(value: Any) -> bool:
    """Return whether a payload contains data rather than an empty placeholder."""
    if value is None:
        return False
    if isinstance(value, (str, bytes, bytearray)):
        return bool(value)
    if isinstance(value, Mapping):
        return bool(value)
    if isinstance(value, Sequence):
        return bool(value)
    return True


def is_test_data_payload_key(key: Any, value: Any) -> bool:
    """Recognize labels/examples/artifacts under an already-established test scope."""
    normalized = normalize_structured_key(key)
    if normalized in {
        "contains_holdout_data",
        "contains_test_data",
        "has_holdout_data",
        "has_test_data",
    } and value is False:
        # Explicit negative taint metadata appears on every EvidenceRecord and
        # is evidence that the payload is safe, not a hidden data artifact.
        return False
    tokens = set(normalized.split("_"))
    if not tokens & TEST_DATA_TOKENS or not has_material_payload(value):
        return False
    # A scalar sample count is protocol metadata. A collection under the same
    # key is actual data and must remain behind the final-selection seal.
    if tokens <= {"sample", "samples", "count", "counts", "num", "number"}:
        return isinstance(value, (Mapping, Sequence)) and not isinstance(
            value, (str, bytes, bytearray)
        )
    return True


def is_test_scope_metadata_key(key: Any, value: Any = None) -> bool:
    """Identify protocol metadata that may remain visible inside a test namespace."""
    normalized = normalize_structured_key(key)
    if normalized in TEST_PURPOSE_KEYS:
        if not isinstance(value, str):
            return False
        return normalize_structured_key(value) in TEST_PURPOSE_VALUES | {
            "confirmation", "confirmation_validation", "exploration_validation",
            "feasibility", "feasibility_gates", "full_hpo", "micro_hpo",
            "smoke", "smoke_test", "train", "training", "val", "validation",
        }
    if normalized in {
        "contains_holdout_data",
        "contains_test_data",
        "has_holdout_data",
        "has_test_data",
    } and value is False:
        return True
    # Coordinate *names* alone do not make an arbitrary value safe.  In
    # particular, provider-controlled ``status`` and ``id`` strings can carry
    # labels, recommendations, or even measured values.  Permit only scalar or
    # collection shapes that cannot be used as a free-text side channel.
    if is_protocol_coordinate_key(normalized):
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, float)):
            return True
        if isinstance(value, str):
            if normalized in {"status", "state"}:
                return normalize_structured_key(value) in {
                    "cancelled", "complete", "completed", "error", "failed",
                    "failure", "passed", "pending", "running", "skipped",
                    "success", "timed_out", "timeout",
                }
            return bool(_NUMERIC_TEXT_RE.fullmatch(value))
        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            return all(
                not isinstance(item, bool)
                and (
                    isinstance(item, (int, float))
                    or (
                        isinstance(item, str)
                        and bool(_NUMERIC_TEXT_RE.fullmatch(item))
                    )
                )
                for item in value
            )
        return False
    if normalized in {
        "configured", "enabled", "frozen_until_selection_sealed", "required",
    }:
        return isinstance(value, bool)
    if normalized in {"split_name", "split_names"}:
        # Prompt projections replace final split identities with this exact
        # access-control sentinel.  No user-derived value is retained.
        return value == "[REDACTED_UNTIL_FINAL_SELECTION]"
    return False


def is_unit_test_metadata_mapping(value: Any) -> bool:
    """Recognize a narrow, non-result unit-test execution record.

    Some diagnostics historically used a bare ``test`` namespace for the
    command that exercised a feasibility gate.  Keep that ordinary metadata
    usable without treating every arbitrary string below ``test`` as safe.
    """
    if not isinstance(value, Mapping) or not value:
        return False
    normalized = {
        normalize_structured_key(key): child for key, child in value.items()
    }
    if not {"command", "path"}.issubset(normalized):
        return False
    if not set(normalized).issubset({"command", "path", "exit_code", "status"}):
        return False
    if not all(isinstance(normalized[key], str) for key in ("command", "path")):
        return False
    if contains_generic_scoped_measurement_text(normalized["command"]):
        return False
    status = normalized.get("status")
    if status is not None and (
        not isinstance(status, str)
        or normalize_structured_key(status) not in {
            "cancelled", "complete", "completed", "error", "failed", "failure",
            "passed", "pending", "running", "skipped", "success", "timed_out",
            "timeout",
        }
    ):
        return False
    exit_code = normalized.get("exit_code")
    return exit_code is None or (
        isinstance(exit_code, int) and not isinstance(exit_code, bool)
    )


def contains_structured_result_payload(value: Any) -> bool:
    """Find result/data objects nested below a protocol-coordinate collection."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            if is_measurement_key(key) or is_test_data_payload_key(key, child):
                return True
            if (
                is_numeric_measurement_scalar(child)
                and not is_protocol_coordinate_key(key)
            ):
                return True
            if contains_structured_result_payload(child):
                return True
        return False
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(
            contains_structured_result_payload(child)
            for child in value
            if isinstance(child, (Mapping, list, tuple))
        )
    return False


def contains_generic_scoped_measurement_text(value: Any) -> bool:
    """Detect operator-defined holdout metrics without a metric-name catalog."""
    if not isinstance(value, str) or not value:
        return False
    for clause in re.split(r"(?:[;\n]+|(?<=[.!?])\s+)", value):
        # Ignore only code-test scope phrases, not an entire clause that may
        # also contain an independent scientific test-set measurement.
        code_test_pattern = r"\b(?:unit|smoke|focused|regression)[\s_-]+tests?\b"
        scoped_clause = re.sub(code_test_pattern, " ", clause, flags=re.IGNORECASE)
        if _SCOPED_TEXT_RE.search(scoped_clause) is None or _TEXT_NUMBER_RE.search(clause) is None:
            continue
        measured = _MEASURED_VERB_RE.search(clause) is not None
        for match in _GENERIC_ASSIGNMENT_RE.finditer(clause):
            # A goal in a preceding proposition does not turn this assignment
            # into a target. Inspect only its local subject, retaining code-test
            # qualifiers so unrelated scientific scope cannot turn a unit-test
            # scalar into a measured scientific result.
            subject = re.split(
                r"\b(?:and|but|while|whereas|however|although|because|since|given|where|"
                r"is|are|was|were|be)\b",
                match.group("name"), flags=re.IGNORECASE,
            )[-1]
            if re.search(code_test_pattern, subject, flags=re.IGNORECASE) and (
                _SCOPED_TEXT_RE.search(re.sub(
                    code_test_pattern, " ", subject, flags=re.IGNORECASE,
                )) is None
            ):
                continue
            if _TARGET_SUBJECT_RE.search(subject) and not measured:
                continue
            name = normalize_structured_key(subject)
            if is_protocol_coordinate_key(name):
                continue
            if "policy" in name.split("_") and not measured:
                continue
            # A concrete scalar assignment is itself a report, including
            # copular prose with a plain test scope and an unknown metric.
            # Local targets and non-result coordinates were excluded above.
            return True
        if not measured:
            continue
        # Measured prose often omits punctuation: "reported test utility 0.9".
        # Inspect the nearest word before each number and exempt typed protocol
        # coordinates such as seeds, folds, epochs, and status codes.
        for match in _TEXT_NUMBER_RE.finditer(clause):
            prefix_words = re.findall(r"[A-Za-z][A-Za-z0-9_-]*", clause[:match.start()])
            if not prefix_words:
                continue
            candidate = normalize_structured_key(prefix_words[-1])
            if candidate in {"test", "split", "holdout", "heldout", "evaluation"}:
                continue
            if not is_protocol_coordinate_key(candidate):
                return True
    return False


def contains_final_scoped_artifact_reference(value: Any) -> bool:
    """Recognize explicit final/test data paths without rejecting unit-test code."""
    if not isinstance(value, str):
        return False
    for clause in re.split(r"(?:[;\n]+|(?<=[.!?])\s+)", value):
        path_pattern = (
            r"(?:[A-Za-z][A-Za-z0-9+.-]*://|(?:[A-Za-z]:)?[/\\]|\.\.?[/\\])[^\s<>\"']+"
        )
        if re.search(path_pattern, clause) is None:
            continue
        if _STRONG_SCOPED_TEXT_RE.search(clause) is not None:
            return True
        # Paths may contain test_*.py, and ordinary unit-test reports are not
        # scientific test-set artifacts. Inspect the remaining prose for a
        # separate test scope plus explicit data/result meaning.
        prose = re.sub(path_pattern, " ", clause)
        prose = re.sub(r"\b(?:unit|smoke|focused|regression|integration)[\s_-]+tests?\b",
                       " ", prose, flags=re.IGNORECASE)
        if _SCOPED_TEXT_RE.search(prose) is not None and (
            set(normalize_structured_key(prose).split("_"))
            & (TEST_DATA_TOKENS | MEASUREMENT_TOKENS)
        ):
            return True
    return False


__all__ = [
    "MEASUREMENT_TOKENS",
    "NESTED_SCOPE_CONTAINER_KEYS",
    "PROTOCOL_COORDINATE_TOKENS",
    "TEST_DATA_TOKENS",
    "TEST_NAMESPACE_KEYS",
    "TEST_PURPOSE_KEYS",
    "TEST_PURPOSE_VALUES",
    "has_material_payload",
    "contains_structured_result_payload",
    "contains_generic_scoped_measurement_text",
    "contains_final_scoped_artifact_reference",
    "is_measurement_key",
    "is_numeric_measurement_scalar",
    "is_protocol_coordinate_key",
    "is_test_data_payload_key",
    "is_test_purpose_value",
    "is_test_scope_key",
    "is_test_scope_metadata_key",
    "is_unit_test_metadata_mapping",
    "mapping_declares_test_scope",
    "mapping_has_nested_envelope_test_scope",
    "normalize_structured_key",
]
