# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, loss-declaring projection of retrieval-only context.

Callers must apply the leakage firewall to the COMPLETE input before projection.
The original typed findings and measurements remain in the research context and
ledger. This helper does not summarize, round or synthesize evidence.
"""

from collections.abc import Mapping
from typing import Any

from .schema import canonical_hash, canonical_json


def bounded_retrieval_context(context: Mapping[str, Any]) -> dict[str, Any]:
    """Fit the query's 32-KiB envelope, retaining complete values and provenance.

    Prefer current questions and residuals over old upstream discussion. When
    necessary, remove complete oldest upstream findings, then complete values
    from the other large collections. Omitted values remain authenticated by the
    original context digest; they are NOT claimed to have reached the provider.
    """
    limit = 32_768
    encoded = canonical_json(context).encode("utf-8")
    result = dict(context)
    if len(encoded) <= limit:
        return result
    manifest = {
        "policy": "complete-values-recent-upstream-v1",
        "original_canonical_sha256": canonical_hash(context),
        "original_bytes": len(encoded),
        "omitted_value_counts": {},
    }
    result["retrieval_projection"] = manifest
    protected = {"generation_category", "replenishment_round", "evidence_followup_round"}
    # Only query data is shortened; round/category authority is always retained.
    order = ["upstream_findings", "exact_failures", "overall_metrics", "slice_metrics",
             "pareto_frontier_recipe_ids", "analysis_compatibility_findings",
             "remaining_failure_modes", "analysis_remaining_failure_modes",
             "topic_projection", "evidence_followup_findings"]
    order.extend(sorted(set(context) - set(order) - protected))
    for key in order:
        while key in result and len(canonical_json(result).encode("utf-8")) > limit:
            value = result[key]
            if isinstance(value, (list, tuple)) and len(value) > 1:
                # Current explicit questions retain their earlier priority;
                # upstream discussion instead retains its most recent findings.
                result[key] = list(value[1:] if key == "upstream_findings" else value[:-1])
            elif isinstance(value, Mapping) and len(value) > 1:
                removed = sorted(value)[-1]
                result[key] = {name: item for name, item in value.items() if name != removed}
            else:
                del result[key]
            omitted = manifest["omitted_value_counts"]
            omitted[key] = omitted.get(key, 0) + 1
        if len(canonical_json(result).encode("utf-8")) <= limit:
            return result
    # The fixed-size round markers and manifest must fit. Never weaken the
    # EvidenceQuery limit if a future caller expands those protected fields.
    raise ValueError("retrieval context authority exceeds the query byte envelope")
