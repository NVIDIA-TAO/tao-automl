# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure admission checks for declared input origins, never inferred cleanliness."""

import re
from collections.abc import Mapping


_SCOPE_TEXT = r"(?:(?<!unit )(?<!unit-)(?<!unit_)test|final[ _-]*test|held[ _-]*out|hold[ _-]*out)"
_ORIGIN = re.compile(
    r"\b(?:vocab\w*|preprocess\w*|normaliz\w*|scaler\w*|checkpoint\w*|weights?|"
    r"train\w*|pretrain\w*|construct\w*|deriv\w*|fit|fitted|learn\w*|"
    r"initializ\w*|augment\w*|sampl\w*|label[ _-]*mapping)\b", re.I,
)
_NEGATION = r"(?:never|do not|must not|will not|shall not)"
_HELD_INPUT = (
    r"(?:the\s+)?SCOPE"
    r"(?:[- ]derived)?\s+(?:data|labels|checkpoints|weights|inputs|examples)"
)
_CONSTRUCTION = r"(?:training|preprocessing|initialization|vocabulary construction|normalization|fitting)"
_EXCLUSION_TEXT = (
    rf"(?:{_NEGATION}\s+(?:use|read|access|include)\s+{_HELD_INPUT}"
    rf"(?:\s+for\s+{_CONSTRUCTION})?"
    rf"|{_NEGATION}\s+(?:fit|derive|build|construct|learn)\s+(?:the\s+)?"
    rf"(?:vocabulary|scaler|model|checkpoint|label mapping)\s+(?:from|on|using)\s+{_HELD_INPUT}"
    rf"|{_HELD_INPUT}\s+(?:must not|will not|shall not)\s+be\s+used"
    rf"(?:\s+for\s+{_CONSTRUCTION})?)[.!]?"
)


def origin_text_is_ambiguous(value, final_identifiers=(), *, statement=False):
    """Refuse declared/ambiguous holdout construction, not prospective exclusions.

    This guards origin-bearing prose and explicit compiler instructions, not
    a general natural-language proof or a scan of research hypotheses/metrics.
    Explicit graph declarations never override a conflicting prose statement.
    """
    if not isinstance(value, str):
        return True
    names = [r"(?<![A-Za-z0-9./:])" + _SCOPE_TEXT
             + r"(?=$|[^A-Za-z0-9_./:-]|\.(?:\s|$)|[-_](?:derived|informed|trained)(?:\b|_))"]
    names.extend(r"(?<![\w./:-])" + re.escape(name) + r"(?![\w./:-])" for name in final_identifiers)
    scope_text = "(?:" + "|".join(names) + ")"
    scope = re.compile(scope_text, re.I)
    exclusion = re.compile(_EXCLUSION_TEXT.replace("SCOPE", scope_text), re.I)
    for clause in re.split(r"[;\n]+|(?<=[.!?])\s+", value):
        # Raw compiler instructions also include legitimate training followed
        # by final evaluation. Only a declared construction dependency belongs
        # to this narrow pre-schema guard, not generic train/test co-occurrence.
        construction = _ORIGIN.search(clause)
        if statement:
            construction = re.search(
                rf"{_ORIGIN.pattern}\s+(?:(?:a|an|the)\s+)?"
                rf"(?:(?:model|network|vocabulary|weights|checkpoint|scaler|labels|data)\s+)?"
                rf"(?:(?:was|were|is|are)\s+)?"
                rf"(?:(?:constructed|created|built|derived|learned|fitted|trained)\s+)?"
                rf"(?:on|from|using|with)\s+(?:the\s+)?"
                rf"(?:(?:train|training|validation|exploration-validation)"
                rf"(?:\s+(?:data|labels|inputs|samples))?\s*(?:and|,|/)\s*){{0,2}}"
                rf"{scope_text}"
                rf"|{scope_text}[- _](?:derived|informed|trained)\b"
                rf"|{scope_text}(?:\s+[A-Za-z][A-Za-z-]*){{0,4}}\s+to\s+"
                rf"(?:build|construct|derive|fit|train|initialize|learn)\b", clause, re.I,
            )
        if scope.search(clause) and construction:
            if exclusion.fullmatch(clause.strip()) is None:
                return True
    return False


def final_origin_identifiers(problem):
    """Return exact operator-declared final split identifiers, never substrings."""
    if problem.dataset is None:
        return ()
    return tuple(sorted({value for split in problem.dataset.splits if split.purpose.is_test
                         for value in (split.name, split.identity, split.location) if value}))


def project_input_origins(value):
    """Omit operator-only origin identities from an already validated view."""
    result = dict(value)
    result.pop("input_provenance", None)
    result.pop("engineering_reuse_approval", None)
    baseline = result.get("known_baseline")
    if isinstance(baseline, Mapping):
        result["known_baseline"] = dict(baseline)
        result["known_baseline"].pop("initializer_artifact_id", None)
    return result


def input_origin_blockers(problem):
    """Validate bounded declared ancestry and propagate forbidden origin taint.

    Digests are operator assertions bound into the problem identity. This
    function does not authenticate input bytes or reconstruct unknown history.
    """
    blockers = []
    identifiers = final_origin_identifiers(problem)
    if origin_text_is_ambiguous(problem.task_description, identifiers, statement=True):
        blockers.append("input provenance: task_description declares held-out-derived construction")
    if problem.dataset and origin_text_is_ambiguous(problem.dataset.label_contract, identifiers):
        blockers.append("input provenance: dataset.label_contract declares ambiguous or test-derived construction")
    if problem.known_baseline and origin_text_is_ambiguous(problem.known_baseline.source, identifiers):
        blockers.append("input provenance: known_baseline.source declares ambiguous or test-derived initialization")
    nodes = {node.artifact_id: node for node in problem.input_provenance}
    approval = problem.engineering_reuse_approval
    qualified = False
    if approval is not None:
        from .schema import canonical_hash

        # Historical ancestry acknowledgement cannot enable current final-data
        # ingestion, alter comparison semantics, or silently become a new run's
        # acknowledgement. Keep all ordinary graph and direct-origin checks.
        if (not nodes or problem.dataset is None
                or approval.dataset_fingerprint != problem.dataset.canonical_fingerprint
                or approval.provenance_fingerprint != canonical_hash(problem.input_provenance)):
            blockers.append("engineering reuse approval differs from the exact dataset and input ancestry")
        elif (problem.final_test_policy is None or not problem.final_test_policy.disabled
                or any(split.purpose.is_test for split in problem.dataset.splits)
                or problem.target_improvement is not None):
            blockers.append("engineering reuse requires no current final splits, disabled final evaluation and no target claim")
        else:
            qualified = True
    if len(nodes) != len(problem.input_provenance):
        blockers.append("input provenance: duplicate artifact identities")
    if len({node.fingerprint for node in nodes.values()}) != len(nodes):
        blockers.append("input provenance: duplicate artifact fingerprints must use one shared ancestry node")
    splits = {split.name: split for split in problem.dataset.splits} if problem.dataset else {}
    final_fingerprints = {split.fingerprint for split in splits.values() if split.purpose.is_test
                          and re.fullmatch(r"[0-9a-f]{64}", split.fingerprint)}
    for node in nodes.values():
        if set(node.parent_ids) - set(nodes):
            blockers.append(f"input provenance: {node.artifact_id!r} has unknown parents")
        if set(node.source_split_names) - set(splits):
            blockers.append(f"input provenance: {node.artifact_id!r} references unknown source splits")
        if node.usage in {"training", "preprocessing", "evaluation"}:
            if node.subject not in splits:
                blockers.append(f"input provenance: {node.artifact_id!r} has an unknown dataset subject")
            elif node.usage in {"training", "preprocessing"} and splits[node.subject].purpose.is_test:
                blockers.append(f"input provenance: {node.artifact_id!r} consumes a test-labelled subject")
    reference = problem.known_baseline.initializer_artifact_id if problem.known_baseline else None
    if reference is not None:
        node = nodes.get(reference)
        if (node is None or node.usage != "initializer"
                or node.subject != problem.known_baseline.checkpoint):
            blockers.append("input provenance: baseline initializer reference does not bind its exact checkpoint")
    # Iterative topological evaluation keeps even a maximum-depth graph bounded
    # without depending on Python's recursion limit or caller ordering.
    pending = dict(nodes)
    taint = {}
    while pending:
        ready = [node for node in pending.values() if set(node.parent_ids) <= set(taint)]
        if not ready:
            blockers.append("input provenance: ancestry is cyclic or unresolved")
            break
        for node in ready:
            purposes = (*node.source_split_purposes, *(
                splits[name].purpose for name in node.source_split_names if name in splits
            ))
            direct = (any(purpose.is_test for purpose in purposes)
                      or node.subject in identifiers or node.fingerprint in final_fingerprints)
            if node.usage in {"training", "preprocessing", "evaluation"} and node.subject in splits:
                direct = direct or splits[node.subject].purpose.is_test
            taint[node.artifact_id] = direct or any(taint[parent] for parent in node.parent_ids)
            # Only historical upstream origins may be acknowledged. A consumer
            # explicitly naming final data remains forbidden even in this mode.
            acknowledged = qualified and not direct
            if qualified and direct and node.usage != "upstream":
                blockers.append(f"input provenance: {node.artifact_id!r} directly consumes a forbidden origin")
            if (taint[node.artifact_id] and problem.known_baseline and problem.known_baseline.checkpoint
                    and node.subject == problem.known_baseline.checkpoint and not acknowledged):
                blockers.append(f"input provenance: {node.artifact_id!r} taints the declared pre-final baseline checkpoint")
            if (taint[node.artifact_id] and not acknowledged
                    and node.usage in {"training", "preprocessing", "initializer"}):
                blockers.append(f"input provenance: {node.artifact_id!r} has test/final-test-derived ancestry")
            if (taint[node.artifact_id] and not acknowledged and node.usage == "evaluation"
                    and node.subject in splits and not splits[node.subject].purpose.is_test):
                blockers.append(f"input provenance: {node.artifact_id!r} relabels test ancestry as non-final evaluation")
            del pending[node.artifact_id]
    return tuple(dict.fromkeys(blockers))
