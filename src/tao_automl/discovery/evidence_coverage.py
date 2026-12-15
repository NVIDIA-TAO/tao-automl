# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether a proposal's cited source evidence covers what it claims to change.

One rule, used in two places: the feasibility gate that refuses a recipe, and
the check on a research answer that tells the role what to add while it can
still answer again. Keeping one implementation means the role is never told
something the gate does not hold, nor the other way round.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from .adapter import AdapterError
from .config_extensions import resolve_recipe_parameter_extensions
from .schema import ImplementationKind


def _normalize_surface(value: str) -> str:
    return str(value).strip().casefold().replace(".", "/").strip("/")


@dataclass(frozen=True)
class SourceEvidenceCoverage:
    """The outcome of the rule.

    ``error`` is the gate's exact refusal, or None when the evidence covers
    the proposal. The two tuples say which part of the rule failed, in terms
    that are safe to repeat to a role: ``uncovered_surfaces`` are surface
    names the operator declared, and ``uncited_patch_targets`` is only ever
    counted, because the paths come from the answer itself.
    """

    error: str | None = None
    uncited_patch_targets: tuple[str, ...] = ()
    uncovered_surfaces: tuple[str, ...] = ()


def source_evidence_coverage(
    adapter: Any,
    problem: Any,
    proposal: Any,
    cited_records: tuple[Any, ...],
) -> SourceEvidenceCoverage:
    """Bind source authority to the exact path or trusted behavior surface.

    A valid blob from an unrelated file must never authorize an LLM claim
    about another implementation target. Existing files changed by a patch
    require exact-path evidence. For capability/config/new-file mechanisms,
    the operator-authored adapter manifest supplies the behavioral surface
    binding; LLM-authored surface labels are not an authority.
    """
    attested_paths = {
        record.source_attestation.relative_path
        for record in cited_records
        if record.source_attestation is not None
    }
    patch_paths = {
        operation.relative_path for operation in proposal.source_changes
    }
    uncovered_paths = sorted(patch_paths - attested_paths)
    if uncovered_paths:
        return SourceEvidenceCoverage(
            error=(
                "source evidence is not bound to every existing patch target: "
                f"{uncovered_paths}"
            ),
            uncited_patch_targets=tuple(uncovered_paths),
        )

    try:
        cited_bindings = adapter.source_surface_bindings(attested_paths)
    except (AdapterError, OSError, RuntimeError, TypeError, ValueError) as exc:
        return SourceEvidenceCoverage(
            error=f"cited source surfaces could not be authenticated: {exc}"
        )
    cited_surfaces = {
        _normalize_surface(surface)
        for surfaces in cited_bindings.values()
        for surface in surfaces
    }

    required_surfaces: set[str] = set()
    # Exact attested patch targets already bind the behavior-bearing edit.
    # An unexposed config capability is a separate implementation claim,
    # even when the same proposal also contains a source patch. Public HPO
    # fields remain authenticated by the compiler's config binding record;
    # only non-public bindings need repository implementation evidence.
    config_paths = {
        ".".join(operation.path)
        for operation in proposal.configuration_changes
    } | {parameter.name for parameter in proposal.proposed_search_space}
    try:
        config_bindings = dict(adapter.config_path_bindings(config_paths))
        extensions = resolve_recipe_parameter_extensions(
            adapter, proposal, problem=problem,
        )
        for path, binding in extensions.items():
            config_bindings[path] = (binding,)
    except (AdapterError, OSError, RuntimeError, TypeError, ValueError) as exc:
        return SourceEvidenceCoverage(
            error=f"claimed config surfaces could not be authenticated: {exc}"
        )
    for bindings in config_bindings.values():
        for binding in bindings:
            if not binding.public_hpo_exposed:
                required_surfaces.update(
                    _normalize_surface(surface)
                    for surface in binding.changed_surfaces
                )

    new_paths = {
        operation.relative_path for operation in proposal.new_files
    }
    if new_paths:
        try:
            new_bindings = adapter.source_surface_bindings(new_paths)
        except (AdapterError, OSError, RuntimeError, TypeError, ValueError) as exc:
            return SourceEvidenceCoverage(
                error=f"new-file source surfaces could not be authenticated: {exc}"
            )
        required_surfaces.update(
            _normalize_surface(surface)
            for surfaces in new_bindings.values()
            for surface in surfaces
        )

    if (
        proposal.implementation_kind == ImplementationKind.DEPENDENCY_INTEGRATION
        or proposal.dependency_changes
    ):
        integration_paths = set(proposal.files_or_modules_affected)
        if not integration_paths:
            return SourceEvidenceCoverage(error=(
                "dependency integration must name an existing adapter-bound "
                "source integration point in files_or_modules_affected"
            ))
        source_root = adapter.source_root.expanduser().resolve()
        invalid_paths: list[str] = []
        for value in sorted(integration_paths):
            path = PurePosixPath(value)
            if (
                path.is_absolute()
                or not path.parts
                or path.as_posix() != value
                or any(part in {"", ".", ".."} for part in path.parts)
            ):
                invalid_paths.append(value)
                continue
            lexical = source_root.joinpath(*path.parts)
            try:
                resolved = lexical.resolve(strict=True)
            except (OSError, RuntimeError, ValueError):
                invalid_paths.append(value)
                continue
            if resolved != lexical or not resolved.is_file():
                invalid_paths.append(value)
        if invalid_paths:
            return SourceEvidenceCoverage(error=(
                "dependency integration names unsafe or nonexistent source "
                f"integration point(s): {invalid_paths}"
            ))
        try:
            integration_bindings = adapter.source_surface_bindings(
                integration_paths
            )
        except (AdapterError, OSError, RuntimeError, TypeError, ValueError) as exc:
            return SourceEvidenceCoverage(error=(
                "dependency integration source surfaces could not be "
                f"authenticated: {exc}"
            ))
        unbound_integration_paths = sorted(
            path
            for path, surfaces in integration_bindings.items()
            if not surfaces
        )
        if unbound_integration_paths:
            return SourceEvidenceCoverage(error=(
                "dependency integration point is outside the adapter-bound "
                f"source surface manifest: {unbound_integration_paths}"
            ))
        uncited_integration_paths = sorted(
            integration_paths - attested_paths
        )
        if uncited_integration_paths:
            return SourceEvidenceCoverage(error=(
                "dependency integration lacks exact cited source evidence for "
                f"integration point(s): {uncited_integration_paths}"
            ))

    uncovered_surfaces = sorted(
        required
        for required in required_surfaces
        if not any(
            required == cited
            or required.startswith(cited + "/")
            or cited.startswith(required + "/")
            for cited in cited_surfaces
        )
    )
    if uncovered_surfaces:
        return SourceEvidenceCoverage(
            error=(
                "source evidence does not cover the adapter-bound implementation "
                f"surface(s): {uncovered_surfaces}"
            ),
            uncovered_surfaces=tuple(uncovered_surfaces),
        )
    return SourceEvidenceCoverage()
