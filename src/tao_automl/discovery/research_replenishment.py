# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Finite proposal-capacity replenishment, without scientific or execution authority."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from .research import ResearchGeneration


MAX_REPLENISHMENT_ROUNDS = 3
_RoleT = TypeVar("_RoleT")


def validate_replenishment_rounds(value: int) -> int:
    """Require explicit finite opt-in; booleans cannot enable more research."""
    if type(value) is not int or not 0 <= value <= MAX_REPLENISHMENT_ROUNDS:
        raise ValueError(
            f"replenishment_rounds must be an integer between zero and {MAX_REPLENISHMENT_ROUNDS}"
        )
    return value


def initial_refill_counts(
    roles: Sequence[_RoleT], remaining: int, round_number: int,
) -> dict[_RoleT, int]:
    """Request only empty capacity, rotating the starting investigator across refill waves."""
    if not roles or type(remaining) is not int or remaining <= 0 or round_number <= 0:
        raise ValueError("refill requires roles, positive remaining capacity and a positive round")
    counts = {role: 0 for role in roles}
    start = (round_number - 1) % len(roles)
    for index in range(remaining):
        counts[roles[(start + index) % len(roles)]] += 1
    return counts


def category_refill_counts(
    cumulative: ResearchGeneration, latest: ResearchGeneration,
) -> dict[str, int]:
    """Keep original category ceilings; abstention or an empty response alone earns no refill."""
    rejected_categories = {
        latest.proposal_categories[item.proposal_id]
        for item in latest.rejected_proposals
        if item.proposal_id in latest.proposal_categories
    }
    # A composition abstention is a deliberate scientific decision, not a failed
    # proposal that should be reissued until the model invents a combination.
    if latest.composition_abstentions:
        rejected_categories.discard("compose_complementary_winners")
    accepted_counts = {category: 0 for category in cumulative.allocation_counts}
    for item in cumulative.proposals:
        category = cumulative.proposal_categories.get(item.proposal_id)
        if category not in accepted_counts:
            raise ValueError("accepted refill proposal lacks its original allocation category")
        accepted_counts[category] += 1
    return {
        category: max(0, count - accepted_counts[category]) if category in rejected_categories else 0
        for category, count in cumulative.allocation_counts.items()
    }


def merge_refill(
    previous: ResearchGeneration, current: ResearchGeneration, maximum_proposals: int,
) -> ResearchGeneration:
    """Retain every actual outcome and origin; never replace rejected or accepted history."""
    if previous.generation_number != current.generation_number:
        raise ValueError("refill cannot change the scientific generation")
    proposals = (*previous.proposals, *current.proposals)
    if len(proposals) > maximum_proposals:
        raise ValueError("refill exceeded the original generation capacity")
    findings = {item.finding_id: item for item in previous.findings}
    for item in current.findings:
        if item.finding_id in findings and findings[item.finding_id] != item:
            raise ValueError("refill changed an earlier finding")
        findings[item.finding_id] = item
    return replace(
        previous,
        proposals=proposals,
        rejected_proposals=(*previous.rejected_proposals, *current.rejected_proposals),
        findings=tuple(findings.values()),
        critiques=(*previous.critiques, *current.critiques),
        plans=(*previous.plans, *current.plans),
        proposal_categories={**previous.proposal_categories, **current.proposal_categories},
        # These are scientific capacity, not the sum of repeated requests.
        allocation_counts=previous.allocation_counts,
        audit_request_ids=(*previous.audit_request_ids, *current.audit_request_ids),
        proposal_origins=(*previous.proposal_origins, *current.proposal_origins),
        finding_origins=(*previous.finding_origins, *current.finding_origins),
        composition_abstentions=(*previous.composition_abstentions, *current.composition_abstentions),
        hypothesis_records=(*previous.hypothesis_records, *current.hypothesis_records),
        hypothesis_resolutions=(*previous.hypothesis_resolutions, *current.hypothesis_resolutions),
    )
