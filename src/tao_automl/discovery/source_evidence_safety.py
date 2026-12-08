# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic display-only quarantine of credential-like repository text."""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass

from tao_automl.discovery.schema import SchemaValidationError, StrictSchema


SOURCE_DISPLAY_PROTOCOL = "credential-source-display-v1"
PROJECTION_FIELD = "source_display_projection"
_MARKER = "# [source text quarantined]"
_PRIVATE_BEGIN = re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----", re.IGNORECASE)
_PRIVATE_END = re.compile(r"-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class SourceDisplayProjection(StrictSchema):
    """Describe removed lines, never their contents or independent authority."""

    protocol: str
    line_count: int
    redacted_lines: tuple[int, ...]
    excerpt_sha256: str

    def __post_init__(self) -> None:
        """Require a closed, canonical, nonempty quarantine declaration."""
        if (
            self.protocol != SOURCE_DISPLAY_PROTOCOL
            or type(self.line_count) is not int
            or self.line_count < 1
            or type(self.redacted_lines) is not tuple
            or not self.redacted_lines
        ):
            raise SchemaValidationError("invalid source display projection")
        if (
            any(type(line) is not int or not 1 <= line <= self.line_count
                for line in self.redacted_lines)
            or self.redacted_lines != tuple(sorted(set(self.redacted_lines)))
            or not isinstance(self.excerpt_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", self.excerpt_sha256) is None
        ):
            raise SchemaValidationError("invalid source display projection")


def _display(lines: list[str], removed: set[int]) -> str:
    """Keep line ordering and endings while revealing none of a removed line."""
    result = []
    for number, line in enumerate(lines, 1):
        if number not in removed:
            result.append(line)
            continue
        ending = "\r\n" if line.endswith("\r\n") else (
            "\n" if line.endswith("\n") else "\r" if line.endswith("\r") else ""
        )
        result.append(_MARKER + ending)
    return "".join(result)


def _labelled_value_lines(tree: ast.AST) -> set[int]:
    """Apply the unchanged structured-field guard to Python literal values."""
    from tao_automl.discovery.store import contains_high_confidence_credential

    result: set[int] = set()

    def check(name: str | None, value: ast.AST | None, line: int) -> None:
        if name is None or value is None:
            return
        try:
            literal = ast.literal_eval(value)
        except (ValueError, TypeError, SyntaxError, RecursionError):
            # No evaluation/import: a labelled nonliteral expression remains
            # opaque and is conservatively quarantined, never called.
            literal = "unresolved-source-expression"
        if contains_high_confidence_credential({name: literal}):
            result.add(line)

    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
            for target in targets:
                name = target.id if isinstance(target, ast.Name) else (
                    target.attr if isinstance(target, ast.Attribute) else None
                )
                check(name, node.value, node.lineno)
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    check(key.value, value, key.lineno)
        elif isinstance(node, ast.keyword):
            check(node.arg, node.value, node.lineno)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arguments = (*node.args.posonlyargs, *node.args.args)
            defaults = node.args.defaults
            for argument, default in zip(arguments[len(arguments) - len(defaults):], defaults):
                check(argument.arg, default, argument.lineno)
            for argument, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
                check(argument.arg, default, argument.lineno)
    return result


def project_source_excerpt(raw: bytes) -> tuple[str, SourceDisplayProjection | None]:
    """Derive safe display text without changing raw source or its attestation.

    The existing scanner remains the authority for credential-like content.
    Syntax is used only to enlarge removal, never to exempt an annotation,
    default, or documentation string. Ambiguous/non-Python text is quarantined
    in full. Raw bytes exist only in memory; errors never quote source text.
    """
    # Deferred because store imports evidence. No scanner rule is overridden.
    from tao_automl.discovery.store import (
        _CREDENTIAL_ASSIGNMENT_RE, contains_high_confidence_credential,
    )

    if not isinstance(raw, bytes):
        raise ValueError("source display requires exact bytes")
    text = raw.decode("utf-8")
    # AST locations count physical CR/LF lines, not Unicode separators inside
    # a string. Using str.splitlines would shift the quarantine coordinates.
    lines = re.findall(r"[^\r\n]*(?:\r\n|\r|\n|$)", text)
    if lines and not lines[-1]:
        lines.pop()
    all_lines = set(range(1, len(lines) + 1))
    scanner_positive = contains_high_confidence_credential(text)
    removed = {
        number for number, line in enumerate(lines, 1)
        if contains_high_confidence_credential(line)
    }
    private_block = False
    for number, line in enumerate(lines, 1):
        if _PRIVATE_BEGIN.search(line):
            private_block = True
        if private_block:
            removed.add(number)
        if private_block and _PRIVATE_END.search(line):
            private_block = False
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        if scanner_positive or _CREDENTIAL_ASSIGNMENT_RE.search(text):
            removed = all_lines
    else:
        removed.update(_labelled_value_lines(tree))
        # A default/string value can continue beyond the line containing its
        # label. Quarantine its complete enclosing statement, not just a token.
        statements = tuple(
            node for node in ast.walk(tree)
            if isinstance(node, ast.stmt) and node.end_lineno is not None
        )
        for number in tuple(removed):
            containing = [node for node in statements
                          if node.lineno <= number <= node.end_lineno]
            if containing:
                node = min(containing, key=lambda item: item.end_lineno - item.lineno)
                removed.update(range(node.lineno, node.end_lineno + 1))
    if not removed and not scanner_positive:
        return text, None
    projected = _display(lines, removed)
    if not removed or contains_high_confidence_credential(projected):
        removed = all_lines
        projected = _display(lines, removed)
    if contains_high_confidence_credential(projected):
        raise ValueError("source display could not be safely quarantined")
    projection = SourceDisplayProjection(
        protocol=SOURCE_DISPLAY_PROTOCOL,
        line_count=len(lines),
        redacted_lines=tuple(sorted(removed)),
        excerpt_sha256=hashlib.sha256(projected.encode("utf-8")).hexdigest(),
    )
    return projected, projection
