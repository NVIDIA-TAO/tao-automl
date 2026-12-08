# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Conservative, domain-agnostic equivalence of configuration recipe behavior.

This complements independent scientific critique; it does not infer mechanisms
from technique names or prose. Only simple, unconditional, scalar SET recipes
with identical changed parameter paths and operational context are comparable.
Unproved equivalence leaves the proposals for ordinary scientific evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .schema import (
    ConfigMutationKind,
    ImplementationKind,
    ParameterKind,
    ResearchProposal,
    SearchParameter,
    canonical_hash,
)


@dataclass(frozen=True)
class _Domain:
    """A scalar configuration support, not its optimizer sampling prior."""

    kind: str
    values: tuple[Any, ...] = ()
    low: float | int | None = None
    high: float | int | None = None


def _scalar(value: Any) -> bool:
    """Limit equivalence to exact JSON scalar types, never containers."""
    return value is None or type(value) in (str, bool, int, float)


def _search_domain(parameter: SearchParameter) -> _Domain | None:
    """Exclude conditions whose support needs trainer-specific interpretation."""
    if parameter.condition:
        return None
    if parameter.kind in (ParameterKind.FLOAT, ParameterKind.INTEGER):
        return _Domain(parameter.kind.value, low=parameter.low, high=parameter.high)
    if parameter.kind == ParameterKind.BOOLEAN:
        return _Domain('categorical', (False, True))
    if all(_scalar(value) for value in parameter.choices):
        return _Domain('categorical', parameter.choices)
    return None


def _contains(outer: _Domain, inner: _Domain) -> bool:
    """Prove support containment while keeping Boolean and numeric types apart."""
    if outer.kind == 'categorical':
        return inner.kind == 'categorical' and {
            canonical_hash(value) for value in inner.values
        } <= {canonical_hash(value) for value in outer.values}
    if inner.kind == outer.kind:
        return outer.low <= inner.low and inner.high <= outer.high
    if inner.kind != 'categorical':
        return False
    expected_type = float if outer.kind == 'float' else int
    return all(type(value) is expected_type and outer.low <= value <= outer.high
               for value in inner.values)


def _domains(proposal: ResearchProposal) -> dict[str, _Domain] | None:
    """Resolve fixed and searched paths only when their simple supports are proved."""
    allowed = {ImplementationKind.CONFIG_ONLY, ImplementationKind.EXISTING_BUT_UNEXPOSED_CAPABILITY}
    if proposal.implementation_kind not in allowed or proposal.parent_recipe_ids:
        return None
    if (proposal.source_changes or proposal.new_files or proposal.dependency_changes
            or proposal.test_additions or proposal.search_parameter_overrides):
        return None
    domains = {}
    for mutation in proposal.configuration_changes:
        if (mutation.kind != ConfigMutationKind.SET or not _scalar(mutation.value)
                or any('.' in part for part in mutation.path)):
            return None
        name = '.'.join(mutation.path)
        if name in domains:
            return None
        domains[name] = _Domain('categorical', (mutation.value,))
    for parameter in proposal.proposed_search_space:
        domain = _search_domain(parameter)
        if domain is None:
            return None
        fixed = domains.get(parameter.name)
        if fixed is not None and not _contains(domain, fixed):
            # A smoke/default behavior outside the HPO range is material.
            return None
        domains[parameter.name] = domain
    paths = set(domains)
    if any('.'.join(parts[:index]) in paths for name in paths
           for parts in (name.split('.'),) for index in range(1, len(parts))):
        return None
    return domains


def _context(proposal: ResearchProposal) -> str:
    """Bind operational effects and mutation preconditions, not generated prose."""
    shape_effects = {'.'.join(item.path): proposal.checkpoint_shape_effect.value
                     for item in proposal.configuration_changes}
    shape_effects.update({item.name: item.checkpoint_shape_effect.value
                          for item in proposal.proposed_search_space})
    return canonical_hash({
        'implementation_kind': proposal.implementation_kind,
        'maturity_level': proposal.maturity_level,
        'changed_surfaces': sorted(proposal.changed_surfaces),
        'compatibility_tags': sorted(proposal.compatibility_tags),
        'incompatibility_tags': sorted(proposal.incompatibility_tags),
        'checkpoint_shape_effect': proposal.checkpoint_shape_effect,
        'resulting_operational_contract': proposal.resulting_operational_contract,
        'mutation_preconditions': sorted(
            ('.'.join(item.path), item.expected_value_hash)
            for item in proposal.configuration_changes if item.expected_value_hash is not None
        ),
        'field_shape_effects': sorted(shape_effects.items()),
    })


def configuration_behavior_equivalent(left: ResearchProposal, right: ResearchProposal) -> bool:
    """Recognize redundant pure-config research, including unsupported range retries.

    One complete support must contain the other across the SAME parameter paths;
    overlap alone, a new ablation surface, a different contract, or source changes
    never suffice. Log/linear priors do not create a new training mechanism. A
    caller must separately allow an evidence-driven later-generation refinement.
    """
    if _context(left) != _context(right):
        return False
    left_domains, right_domains = _domains(left), _domains(right)
    if not left_domains or not right_domains or left_domains.keys() != right_domains.keys():
        return False
    return (all(_contains(left_domains[name], right_domains[name]) for name in left_domains)
            or all(_contains(right_domains[name], left_domains[name]) for name in left_domains))
