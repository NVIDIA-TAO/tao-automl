# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic recipe compatibility graph and bounded composition search."""

from __future__ import annotations

import itertools
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from tao_automl.discovery.schema import (
    CheckpointShapeEffect,
    DeploymentConstraints,
    HardwareLimits,
    ParameterKind,
    RecipeBundle,
    ResourceProfile,
    SearchParameter,
    canonical_hash,
)


class CompatibilityError(RuntimeError):
    """A compatibility graph or composition request is invalid."""


class ConflictKind(str, Enum):
    """Generic reason that two immutable recipes cannot be composed."""

    SURFACE = "surface"
    TAG = "tag"
    CHECKPOINT = "checkpoint"
    PROCESSOR = "processor"
    DEPENDENCY = "dependency"
    GPU_MEMORY = "gpu_memory"
    CPU_MEMORY = "cpu_memory"
    HARDWARE = "hardware"
    DISK = "disk"
    DEPLOYMENT = "deployment"
    PARENT_DAG = "parent_dag"


@dataclass(frozen=True, slots=True)
class CompatibilityConflict:
    """One deterministic incompatibility finding for a recipe pair."""

    kind: ConflictKind
    code: str
    detail: str


@dataclass(frozen=True, slots=True)
class CompatibilityDecision:
    """Pairwise compatibility verdict and its combined resource profile."""

    left_recipe_id: str
    right_recipe_id: str
    compatible: bool
    conflicts: tuple[CompatibilityConflict, ...]
    combined_resource_profile: ResourceProfile
    content_hash: str
    search_overlap_evidence: tuple[Mapping[str, object], ...] = ()
    config_overlap_evidence: tuple[Mapping[str, object], ...] = ()

    @property
    def reasons(self) -> tuple[str, ...]:
        """Return human-readable details for all detected conflicts."""
        return tuple(conflict.detail for conflict in self.conflicts)


@dataclass(frozen=True, slots=True)
class CompositionCandidate:
    """A bounded compatible parent set offered to the research loop."""

    composition_id: str
    parent_recipe_ids: tuple[str, ...]
    changed_surfaces: tuple[str, ...]
    compatibility_tags: tuple[str, ...]
    combined_resource_profile: ResourceProfile
    rationale: str
    content_hash: str


@dataclass(frozen=True, slots=True)
class RecipeOperationFootprint:
    """Internal compiler-returned projection, not a standalone authority token.

    Only the protected controller supplies these in-process values after the
    compiler authenticates their records. Never deserialize provider/user
    metadata into a footprint; its dataclass type alone authenticates nothing.
    """

    recipe_id: str
    bundle_content_hash: str
    experiment_plan_hash: str
    control_record_hashes: tuple[tuple[str, str], ...]
    search_only_surfaces: tuple[tuple[str, tuple[str, ...]], ...]
    scalar_set_surfaces: tuple[
        tuple[str, tuple[tuple[str, str], ...], tuple[str, ...]], ...
    ] = ()
    # Exact typed records, in original order and retaining multiplicity. Only
    # the authenticating compiler populates these; absence proves nothing.
    composition_record_hashes: tuple[tuple[str, tuple[str, ...]], ...] = ()
    parent_recipe_ids: tuple[str, ...] = ()


class CompatibilityGraph:
    """A recipe DAG augmented with conservative pairwise conflict edges.

    Surface names and tags are intentionally generic.  Core does not know any
    named training technique.  Integrations can make an otherwise overlapping
    surface composable by putting ``composable:<surface>`` on both recipes.
    Optional operation footprints must come directly from the trusted compiler
    in the same controller process. This graph checks their recipe binding,
    not their origin; it is not a standalone provenance/authentication gate.
    Generic tag conventions understood by this graph are:

    * ``exclusive:<group>:<choice>`` -- different choices in one group conflict;
    * ``requires:<capability>`` / ``provides:<capability>``;
    * ``impact:<deployment-impact>``;
    * a recipe's ``incompatibility_tags`` against another's compatibility tags.
    """

    def __init__(
        self,
        recipes: Iterable[RecipeBundle] = (),
        *,
        hardware_limits: HardwareLimits | None = None,
        deployment_constraints: DeploymentConstraints | None = None,
        available_tags: Iterable[str] = (),
        deployment_impacts: Mapping[str, Iterable[str]] | None = None,
        dependency_manifests: Mapping[str, Mapping[str, str]] | None = None,
        operation_footprints: Mapping[str, RecipeOperationFootprint] | None = None,
    ):
        self.hardware_limits = hardware_limits or HardwareLimits()
        self.deployment_constraints = deployment_constraints or DeploymentConstraints()
        self.available_tags = frozenset(_normalize_tag(item) for item in available_tags)
        self.deployment_impacts = {
            recipe_id: frozenset(_normalize_tag(item) for item in impacts)
            for recipe_id, impacts in (deployment_impacts or {}).items()
        }
        self.dependency_manifests = {
            recipe_id: {
                str(name).strip().casefold(): str(version)
                for name, version in manifest.items()
            }
            for recipe_id, manifest in (dependency_manifests or {}).items()
        }
        self.operation_footprints = dict(operation_footprints or {})
        self._recipes: dict[str, RecipeBundle] = {}
        self._node_conflicts: dict[str, tuple[CompatibilityConflict, ...]] = {}
        self._edges: dict[tuple[str, str], CompatibilityDecision] = {}
        for recipe in sorted(recipes, key=lambda item: item.recipe_id):
            self.add_recipe(recipe)
        self.validate_dag()

    def add_recipe(self, recipe: RecipeBundle) -> None:
        """Add an immutable recipe and update all pairwise graph edges."""
        footprint = self.operation_footprints.get(recipe.recipe_id)
        if footprint is not None:
            if not isinstance(footprint, RecipeOperationFootprint):
                raise CompatibilityError("operation footprint must be compiler-derived")
            if any((
                footprint.recipe_id != recipe.recipe_id,
                footprint.bundle_content_hash != recipe.content_hash,
                footprint.experiment_plan_hash != recipe.experiment_plan_hash,
                dict(footprint.control_record_hashes) != dict(recipe.compiler_control_hashes),
            )):
                raise CompatibilityError("operation footprint differs from its authenticated recipe")
        existing = self._recipes.get(recipe.recipe_id)
        if existing:
            if existing.content_hash != recipe.content_hash:
                raise CompatibilityError(
                    f"recipe {recipe.recipe_id!r} already has different immutable content"
                )
            return
        if recipe.recipe_id in recipe.parent_recipe_ids:
            raise CompatibilityError("a recipe cannot be its own parent")
        self._recipes[recipe.recipe_id] = recipe
        self._node_conflicts[recipe.recipe_id] = self._evaluate_single(recipe)
        try:
            self.validate_dag(allow_missing_parents=True)
        except Exception:
            self._recipes.pop(recipe.recipe_id, None)
            self._node_conflicts.pop(recipe.recipe_id, None)
            raise
        for other_id in sorted(set(self._recipes) - {recipe.recipe_id}):
            left, right = sorted((recipe.recipe_id, other_id))
            self._edges[(left, right)] = self._evaluate_pair(
                self._recipes[left], self._recipes[right]
            )

    def recipe(self, recipe_id: str) -> RecipeBundle:
        """Return one recipe by identifier."""
        try:
            return self._recipes[recipe_id]
        except KeyError:
            raise KeyError(f"unknown recipe {recipe_id!r}") from None

    def recipes(self) -> tuple[RecipeBundle, ...]:
        """Return recipes in deterministic identifier order."""
        return tuple(self._recipes[key] for key in sorted(self._recipes))

    def decision(self, left_recipe_id: str, right_recipe_id: str) -> CompatibilityDecision:
        """Return or compute the deterministic verdict for a recipe pair."""
        left, right = sorted((left_recipe_id, right_recipe_id))
        if left == right:
            raise CompatibilityError("pairwise compatibility requires two distinct recipes")
        try:
            return self._edges[(left, right)]
        except KeyError:
            missing = sorted({left, right} - set(self._recipes))
            if missing:
                raise KeyError(f"unknown recipe(s): {', '.join(missing)}") from None
            decision = self._evaluate_pair(self._recipes[left], self._recipes[right])
            self._edges[(left, right)] = decision
            return decision

    # Concise alias for callers expressing a predicate.
    compare = decision

    def compatible(self, recipe_ids: Iterable[str]) -> bool:
        """Return whether a complete recipe set is jointly compatible.

        Intrinsic conflicts are pairwise, but a declared ``requires:`` tag is
        resolved against the union of the complete composition. A third recipe
        may therefore satisfy a requirement that neither member of one pair
        provides on its own.
        """
        identifiers = tuple(dict.fromkeys(recipe_ids))
        unknown = sorted(set(identifiers) - set(self._recipes))
        if unknown:
            raise KeyError(f"unknown recipe(s): {', '.join(unknown)}")
        if not identifiers:
            return True
        if len(identifiers) == 1:
            return not self._node_conflicts[identifiers[0]]
        for left, right in itertools.combinations(identifiers, 2):
            if any(
                conflict.code != "missing_required_capability"
                for conflict in self.decision(left, right).conflicts
            ):
                return False

        recipes = tuple(self._recipes[identifier] for identifier in identifiers)
        tags_by_recipe = {
            recipe.recipe_id: {
                _normalize_tag(item)
                for item in recipe.compatibility.compatibility_tags
            }
            for recipe in recipes
        }
        all_tags = set(self.available_tags)
        for tags in tags_by_recipe.values():
            all_tags.update(tags)
            all_tags.update(
                tag.removeprefix("provides:")
                for tag in tags if tag.startswith("provides:")
            )
        for tags in tags_by_recipe.values():
            for tag in tags:
                if not tag.startswith("requires:"):
                    continue
                requirement = tag.removeprefix("requires:")
                if (
                    requirement not in all_tags
                    and f"provides:{requirement}" not in all_tags
                ):
                    return False
        combined = combine_resource_profiles(
            recipe.resource_profile for recipe in recipes
        )
        if _violates_resource_contract(
            combined,
            self.hardware_limits,
            self.deployment_constraints,
        ):
            return False
        return True

    def recipe_conflicts(
        self, recipe_id: str
    ) -> tuple[CompatibilityConflict, ...]:
        """Return deterministic conflicts that make a recipe invalid alone."""
        if recipe_id not in self._recipes:
            raise KeyError(f"unknown recipe {recipe_id!r}")
        return self._node_conflicts[recipe_id]

    def evaluate_recipe(
        self, recipe: RecipeBundle
    ) -> tuple[CompatibilityConflict, ...]:
        """Evaluate one bundle without requiring its parent DAG to be loaded."""
        return self._evaluate_single(recipe)

    def conflicts(self) -> tuple[CompatibilityDecision, ...]:
        """Return all incompatible graph edges."""
        return tuple(
            self._edges[key] for key in sorted(self._edges) if not self._edges[key].compatible
        )

    def edges(self) -> tuple[CompatibilityDecision, ...]:
        """Return all pairwise graph edges in deterministic order."""
        return tuple(self._edges[key] for key in sorted(self._edges))

    def parent_dag(self) -> Mapping[str, tuple[str, ...]]:
        """Return the immutable recipe parent adjacency mapping."""
        return MappingProxyType({
            recipe_id: tuple(recipe.parent_recipe_ids)
            for recipe_id, recipe in sorted(self._recipes.items())
        })

    def validate_dag(self, *, allow_missing_parents: bool = False) -> None:
        """Reject missing parents or cycles in recipe ancestry."""
        missing = sorted({
            parent
            for recipe in self._recipes.values()
            for parent in recipe.parent_recipe_ids
            if parent not in self._recipes
        })
        if missing and not allow_missing_parents:
            raise CompatibilityError(f"recipe DAG has missing parent(s): {', '.join(missing)}")
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(recipe_id: str) -> None:
            if recipe_id in visiting:
                raise CompatibilityError(f"recipe parent relationship contains a cycle at {recipe_id!r}")
            if recipe_id in visited:
                return
            visiting.add(recipe_id)
            for parent in self._recipes[recipe_id].parent_recipe_ids:
                if parent in self._recipes:
                    visit(parent)
            visiting.remove(recipe_id)
            visited.add(recipe_id)

        for recipe_id in sorted(self._recipes):
            visit(recipe_id)

    def composition_candidates(
        self,
        strong_recipe_ids: Sequence[str],
        *,
        max_candidates: int = 8,
        max_parents: int = 2,
        score_by_recipe: Mapping[str, float] | None = None,
        require_complementary_surfaces: bool = True,
    ) -> tuple[CompositionCandidate, ...]:
        """Enumerate a bounded, deterministic set of compatible compositions."""
        if max_candidates < 0:
            raise ValueError("max_candidates must be non-negative")
        if max_parents < 2:
            raise ValueError("max_parents must be at least two")
        unique_ids = tuple(dict.fromkeys(strong_recipe_ids))
        unknown = sorted(set(unique_ids) - set(self._recipes))
        if unknown:
            raise KeyError(f"unknown strong recipe(s): {', '.join(unknown)}")
        scores = score_by_recipe or {}
        for recipe_id, score in scores.items():
            if recipe_id in unique_ids and (
                isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)
            ):
                raise CompatibilityError(f"score for {recipe_id!r} must be finite")
        ordered = tuple(sorted(
            unique_ids,
            key=lambda recipe_id: (-float(scores.get(recipe_id, 0.0)), recipe_id),
        ))
        candidates: list[CompositionCandidate] = []
        upper = min(max_parents, len(ordered))
        for size in range(2, upper + 1):
            for parent_ids in itertools.combinations(ordered, size):
                canonical_parents = tuple(sorted(parent_ids))
                if not self.compatible(canonical_parents):
                    continue
                recipes = [self._recipes[item] for item in canonical_parents]
                surface_sets = [set(item.compatibility.changed_surfaces) for item in recipes]
                union_surfaces = set().union(*surface_sets)
                if require_complementary_surfaces:
                    if len(union_surfaces) < 2 or len({frozenset(item) for item in surface_sets}) < 2:
                        continue
                combined = combine_resource_profiles(item.resource_profile for item in recipes)
                if _violates_resource_contract(
                    combined, self.hardware_limits, self.deployment_constraints,
                ):
                    continue
                rationale = (
                    "Pairwise-compatible strong recipes modify complementary "
                    f"surfaces: {', '.join(sorted(union_surfaces))}."
                )
                payload = {
                    "parents": canonical_parents,
                    "surfaces": sorted(union_surfaces),
                    "tags": sorted(set().union(*(
                        set(item.compatibility.compatibility_tags) for item in recipes
                    ))),
                    "resource_profile": combined,
                    "rationale": rationale,
                }
                digest = canonical_hash(payload)
                candidates.append(CompositionCandidate(
                    composition_id=f"composition-{digest[:16]}",
                    parent_recipe_ids=canonical_parents,
                    changed_surfaces=tuple(payload["surfaces"]),
                    compatibility_tags=tuple(payload["tags"]),
                    combined_resource_profile=combined,
                    rationale=rationale,
                    content_hash=digest,
                ))
        # Prefer higher summed evidence score, then smaller compositions, then
        # canonical IDs.  The final bound is applied only after all constraints.
        candidates.sort(key=lambda item: (
            -sum(float(scores.get(parent, 0.0)) for parent in item.parent_recipe_ids),
            len(item.parent_recipe_ids), item.parent_recipe_ids,
        ))
        return tuple(candidates[:max_candidates])

    # Architecture wording alias.
    propose_compositions = composition_candidates

    def _evaluate_pair(self, left: RecipeBundle, right: RecipeBundle) -> CompatibilityDecision:
        # Static single-recipe contradictions remain invalid in every
        # composition.  Missing capabilities/properties are evaluated below
        # against the pair so one recipe may deliberately provide another's
        # declared requirement.
        conflicts: list[CompatibilityConflict] = [
            *self._evaluate_single(left, include_resolvable_requirements=False),
            *self._evaluate_single(right, include_resolvable_requirements=False),
        ]
        left_meta = left.compatibility
        right_meta = right.compatibility
        left_tags = {_normalize_tag(item) for item in left_meta.compatibility_tags}
        right_tags = {_normalize_tag(item) for item in right_meta.compatibility_tags}
        left_incompatible = {_normalize_tag(item) for item in left_meta.incompatibility_tags}
        right_incompatible = {_normalize_tag(item) for item in right_meta.incompatibility_tags}

        for tag in sorted((left_incompatible & right_tags) | (right_incompatible & left_tags)):
            conflicts.append(CompatibilityConflict(
                ConflictKind.TAG, "explicit_tag_conflict",
                f"compatibility tag {tag!r} is explicitly incompatible",
            ))

        left_exclusive = _exclusive_tags(left_tags)
        right_exclusive = _exclusive_tags(right_tags)
        for group in sorted(set(left_exclusive) & set(right_exclusive)):
            if left_exclusive[group] != right_exclusive[group]:
                conflicts.append(CompatibilityConflict(
                    ConflictKind.TAG, "exclusive_choice_conflict",
                    f"exclusive group {group!r} selects both "
                    f"{left_exclusive[group]!r} and {right_exclusive[group]!r}",
                ))

        capabilities = self.available_tags | left_tags | right_tags | {
            tag.removeprefix("provides:")
            for tag in left_tags | right_tags if tag.startswith("provides:")
        }
        for owner, tags in ((left.recipe_id, left_tags), (right.recipe_id, right_tags)):
            for tag in sorted(tags):
                if tag.startswith("requires:"):
                    requirement = tag.removeprefix("requires:")
                    if requirement not in capabilities and f"provides:{requirement}" not in capabilities:
                        conflicts.append(CompatibilityConflict(
                            ConflictKind.TAG, "missing_required_capability",
                            f"recipe {owner!r} requires unavailable capability {requirement!r}",
                        ))

        search_overlap_evidence = []
        config_overlap_evidence = []
        for left_surface in sorted(set(left_meta.changed_surfaces)):
            for right_surface in sorted(set(right_meta.changed_surfaces)):
                if not _surfaces_overlap(left_surface, right_surface):
                    continue
                search_proof = self._search_only_overlap(left, right, left_surface, right_surface)
                if search_proof is not None:
                    search_overlap_evidence.append(search_proof)
                    continue
                config_proof = self._config_union_overlap(left, right, left_surface, right_surface)
                if config_proof is not None:
                    config_overlap_evidence.append(config_proof)
                    continue
                allowed = {
                    f"composable:{_normalize_surface(left_surface)}",
                    f"composable:{_normalize_surface(right_surface)}",
                }
                if not any(tag in left_tags and tag in right_tags for tag in allowed):
                    conflicts.append(CompatibilityConflict(
                        ConflictKind.SURFACE, "overlapping_source_surface",
                        f"recipes both change overlapping surfaces {left_surface!r} and {right_surface!r}",
                    ))

        checkpoint_fingerprints_differ = (
            left_meta.checkpoint_shape_fingerprint
            and right_meta.checkpoint_shape_fingerprint
            and left_meta.checkpoint_shape_fingerprint != right_meta.checkpoint_shape_fingerprint
        )
        if checkpoint_fingerprints_differ and not _can_recompile_shape_extension(
            left, right,
        ):
            conflicts.append(CompatibilityConflict(
                ConflictKind.CHECKPOINT, "checkpoint_shape_mismatch",
                "recipes require incompatible checkpoint shapes",
            ))
        processor_fingerprints_differ = (
            left_meta.processor_fingerprint
            and right_meta.processor_fingerprint
            and left_meta.processor_fingerprint != right_meta.processor_fingerprint
        )
        if processor_fingerprints_differ and not _can_recompile_processor_extension(
            left, right,
        ):
            conflicts.append(CompatibilityConflict(
                ConflictKind.PROCESSOR, "processor_mismatch",
                "recipes require incompatible processor identities",
            ))

        dependency_conflicts = self._dependency_conflicts(left, right)
        conflicts.extend(dependency_conflicts)

        combined = combine_resource_profiles((left.resource_profile, right.resource_profile))
        left_accelerator = left.resource_profile.accelerator_type
        right_accelerator = right.resource_profile.accelerator_type
        if (
            left_accelerator is not None
            and right_accelerator is not None
            and _normalize_tag(left_accelerator) != _normalize_tag(right_accelerator)
        ):
            conflicts.append(CompatibilityConflict(
                ConflictKind.HARDWARE, "accelerator_type_conflict",
                f"recipes require incompatible accelerator types "
                f"{left_accelerator!r} and {right_accelerator!r}",
            ))
        required_accelerator = self.hardware_limits.accelerator_type
        if required_accelerator is not None and (
            combined.accelerator_type is None
            or _normalize_tag(combined.accelerator_type)
            != _normalize_tag(required_accelerator)
        ):
            conflicts.append(CompatibilityConflict(
                ConflictKind.HARDWARE, "accelerator_type_limit",
                "combined recipe cannot verify the required accelerator type",
            ))
        for limit, value, code, detail in (
            (
                self.hardware_limits.accelerator_count,
                combined.accelerator_count,
                "accelerator_count_limit",
                "combined accelerator count exceeds or cannot verify the hardware contract",
            ),
            (
                self.hardware_limits.cpu_count,
                combined.cpu_count,
                "cpu_count_limit",
                "combined CPU count exceeds or cannot verify the hardware contract",
            ),
            (
                self.hardware_limits.disk_bytes,
                combined.disk_bytes,
                "disk_limit",
                "combined disk usage exceeds or cannot verify the hardware contract",
            ),
        ):
            if limit is not None and (value is None or value > limit):
                conflicts.append(CompatibilityConflict(
                    ConflictKind.DISK if code == "disk_limit" else ConflictKind.HARDWARE,
                    code,
                    detail,
                ))
        if (
            self.hardware_limits.accelerator_memory_bytes is not None
            and combined.peak_gpu_memory_bytes > self.hardware_limits.accelerator_memory_bytes
        ):
            conflicts.append(CompatibilityConflict(
                ConflictKind.GPU_MEMORY, "gpu_memory_limit",
                "conservative combined peak GPU memory exceeds the hardware contract",
            ))
        if (
            self.hardware_limits.cpu_memory_bytes is not None
            and combined.peak_cpu_memory_bytes > self.hardware_limits.cpu_memory_bytes
        ):
            conflicts.append(CompatibilityConflict(
                ConflictKind.CPU_MEMORY, "cpu_memory_limit",
                "conservative combined peak CPU memory exceeds the hardware contract",
            ))
        deployment = self.deployment_constraints
        if (
            deployment.max_inference_latency_ms is not None
            and (
                combined.inference_latency_ms is None
                or combined.inference_latency_ms > deployment.max_inference_latency_ms
            )
        ):
            conflicts.append(CompatibilityConflict(
                ConflictKind.DEPLOYMENT, "inference_latency_limit",
                "combined inference latency exceeds the deployment contract",
            ))
        if (
            deployment.max_inference_memory_bytes is not None
            and (
                combined.inference_memory_bytes is None
                or combined.inference_memory_bytes > deployment.max_inference_memory_bytes
            )
        ):
            conflicts.append(CompatibilityConflict(
                ConflictKind.DEPLOYMENT, "inference_memory_limit",
                "combined inference memory exceeds the deployment contract",
            ))
        if (
            deployment.max_checkpoint_bytes is not None
            and combined.checkpoint_bytes > deployment.max_checkpoint_bytes
        ):
            conflicts.append(CompatibilityConflict(
                ConflictKind.DEPLOYMENT, "checkpoint_size_limit",
                "combined checkpoint size exceeds the deployment contract",
            ))
        impacts = (
            self.deployment_impacts.get(left.recipe_id, frozenset())
            | self.deployment_impacts.get(right.recipe_id, frozenset())
            | {_normalize_tag(item) for item in left_meta.deployment_impacts}
            | {_normalize_tag(item) for item in right_meta.deployment_impacts}
            | {tag.removeprefix("impact:") for tag in left_tags | right_tags if tag.startswith("impact:")}
        )
        prohibited = {_normalize_tag(item) for item in deployment.prohibited_impacts}
        for impact in sorted(impacts & prohibited):
            conflicts.append(CompatibilityConflict(
                ConflictKind.DEPLOYMENT, "prohibited_deployment_impact",
                f"composition has prohibited deployment impact {impact!r}",
            ))
        provided_properties = (
            self.available_tags
            | left_tags
            | right_tags
            | {_normalize_tag(item) for item in left_meta.deployment_properties}
            | {_normalize_tag(item) for item in right_meta.deployment_properties}
        )
        for required in sorted({_normalize_tag(item) for item in deployment.required_properties}):
            if required not in provided_properties and f"property:{required}" not in provided_properties:
                conflicts.append(CompatibilityConflict(
                    ConflictKind.DEPLOYMENT, "missing_required_deployment_property",
                    f"composition cannot verify required deployment property {required!r}",
                ))

        # Stable de-duplication matters when parent surfaces overlap through
        # several path representations.
        unique = {
            (item.kind.value, item.code, item.detail): item for item in conflicts
        }
        ordered_conflicts = tuple(unique[key] for key in sorted(unique))
        payload = {
            "left": left.recipe_id,
            "right": right.recipe_id,
            "conflicts": [
                {"kind": item.kind.value, "code": item.code, "detail": item.detail}
                for item in ordered_conflicts
            ],
            "combined_resource_profile": combined,
        }
        if search_overlap_evidence:
            payload["search_overlap_evidence"] = search_overlap_evidence
        if config_overlap_evidence:
            payload["config_overlap_evidence"] = config_overlap_evidence
        return CompatibilityDecision(
            left_recipe_id=left.recipe_id,
            right_recipe_id=right.recipe_id,
            compatible=not ordered_conflicts,
            conflicts=ordered_conflicts,
            combined_resource_profile=combined,
            content_hash=canonical_hash(payload),
            search_overlap_evidence=tuple(search_overlap_evidence),
            config_overlap_evidence=tuple(config_overlap_evidence),
        )

    def _config_union_overlap(
        self, left: RecipeBundle, right: RecipeBundle, left_surface: str, right_surface: str,
    ) -> Mapping[str, object] | None:
        """Recognize shape-preserving config assignments, not a whole-recipe merge.

        Compiler footprints prove the affected config operations independently
        of source operations on other surfaces. Global checkpoint/model
        compatibility is still checked separately by the pair evaluator.
        """
        surfaces = (_normalize_surface(left_surface), _normalize_surface(right_surface))
        if (not _surfaces_overlap(*surfaces)
                or left.base_source_revision != right.base_source_revision
                or any(item.checkpoint_shape_effect == CheckpointShapeEffect.UNKNOWN
                       for item in (left, right))):
            return None
        footprints = [self.operation_footprints.get(item.recipe_id) for item in (left, right)]
        if any(item is None for item in footprints):
            return None
        rows = []
        # Each parent proves its own surface. Hierarchical labels may overlap
        # while their authenticated, source-free config paths remain independent.
        for item, surface in zip(footprints, surfaces):
            row = {name: (mutations, paths) for name, mutations, paths in item.scalar_set_surfaces}.get(surface)
            if row is None and surface in dict(item.search_only_surfaces):
                row = ((), dict(item.search_only_surfaces)[surface])
            rows.append(row)
        if any(row is None for row in rows) or not any(row[0] for row in rows):
            return None
        assignments = [dict(row[0]) for row in rows]
        if any(len(assignments[index]) != len(row[0]) for index, row in enumerate(rows)):
            return None
        if any(assignments[0][name] != assignments[1][name]
               for name in assignments[0].keys() & assignments[1].keys()):
            return None
        all_paths = {name for row in rows for name in (*dict(row[0]), *row[1])}
        if _has_path_ancestry(all_paths):
            return None
        search_proof = _search_union_evidence((left, right), [row[1] for row in rows], unconditional=True)
        if search_proof is None:
            return None
        proof = {
            "surface": surfaces[0],
            "mutation_hashes": tuple(sorted((assignments[0] | assignments[1]).items())),
            "parent_footprint_hashes": tuple(canonical_hash(item) for item in footprints),
            **search_proof,
        }
        if surfaces[0] != surfaces[1]:
            proof["parent_surfaces"] = surfaces
        if rows[0] != rows[1]:
            proof["parent_mutation_hashes"] = tuple(row[0] for row in rows)
        return MappingProxyType(proof)

    def _search_only_overlap(
        self, left: RecipeBundle, right: RecipeBundle, left_surface: str, right_surface: str,
    ) -> Mapping[str, object] | None:
        """Recognize potential common tuning, not a merged implementation or range."""
        surfaces = (_normalize_surface(left_surface), _normalize_surface(right_surface))
        if not _surfaces_overlap(*surfaces) or left.base_source_revision != right.base_source_revision:
            return None
        footprints = [self.operation_footprints.get(item.recipe_id) for item in (left, right)]
        if any(item is None for item in footprints):
            return None
        paths = [dict(item.search_only_surfaces).get(surface, ())
                 for item, surface in zip(footprints, surfaces)]
        if not all(paths):
            return None
        search_proof = _search_union_evidence((left, right), paths, unconditional=paths[0] != paths[1])
        if search_proof is None:
            return None
        proof = {
            "surface": surfaces[0],
            "parent_footprint_hashes": tuple(canonical_hash(item) for item in footprints),
            **search_proof,
        }
        if surfaces[0] != surfaces[1]:
            proof["parent_surfaces"] = surfaces
        return MappingProxyType(proof)

    def _evaluate_single(
        self,
        recipe: RecipeBundle,
        *,
        include_resolvable_requirements: bool = True,
    ) -> tuple[CompatibilityConflict, ...]:
        """Validate constraints that apply even without a recipe pair."""
        conflicts: list[CompatibilityConflict] = []
        metadata = recipe.compatibility
        tags = {_normalize_tag(item) for item in metadata.compatibility_tags}
        incompatible = {
            _normalize_tag(item) for item in metadata.incompatibility_tags
        }

        reserved_arity = {
            "composable": 2,
            "exclusive": 3,
            "impact": 2,
            "property": 2,
            "provides": 2,
            "requires": 2,
        }
        for tag in sorted(tags | incompatible):
            prefix = tag.split(":", 1)[0]
            expected = reserved_arity.get(prefix)
            if expected is None:
                continue
            pieces = tag.split(":")
            if len(pieces) != expected or any(not piece.strip() for piece in pieces):
                conflicts.append(CompatibilityConflict(
                    ConflictKind.TAG,
                    "malformed_reserved_tag",
                    f"recipe {recipe.recipe_id!r} has malformed reserved tag {tag!r}",
                ))

        for tag in sorted(tags & incompatible):
            conflicts.append(CompatibilityConflict(
                ConflictKind.TAG,
                "self_incompatible_tag",
                f"recipe {recipe.recipe_id!r} both provides and forbids tag {tag!r}",
            ))

        exclusive_choices: dict[str, set[str]] = {}
        for tag in tags:
            pieces = tag.split(":", 2)
            if len(pieces) == 3 and pieces[0] == "exclusive":
                exclusive_choices.setdefault(pieces[1], set()).add(pieces[2])
        for group, choices in sorted(exclusive_choices.items()):
            if len(choices) > 1:
                conflicts.append(CompatibilityConflict(
                    ConflictKind.TAG,
                    "internal_exclusive_choice_conflict",
                    f"recipe {recipe.recipe_id!r} selects multiple choices in "
                    f"exclusive group {group!r}: {', '.join(sorted(choices))}",
                ))

        if include_resolvable_requirements:
            capabilities = self.available_tags | tags | {
                tag.removeprefix("provides:")
                for tag in tags | self.available_tags
                if tag.startswith("provides:")
            }
            for tag in sorted(tags):
                if not tag.startswith("requires:"):
                    continue
                requirement = tag.removeprefix("requires:")
                if (
                    requirement not in capabilities
                    and f"provides:{requirement}" not in capabilities
                ):
                    conflicts.append(CompatibilityConflict(
                        ConflictKind.TAG,
                        "missing_required_capability",
                        f"recipe {recipe.recipe_id!r} requires unavailable "
                        f"capability {requirement!r}",
                    ))

        profile = recipe.resource_profile
        hardware = self.hardware_limits
        deployment = self.deployment_constraints
        required_accelerator = hardware.accelerator_type
        if required_accelerator is not None and (
            profile.accelerator_type is None
            or _normalize_tag(profile.accelerator_type)
            != _normalize_tag(required_accelerator)
        ):
            conflicts.append(CompatibilityConflict(
                ConflictKind.HARDWARE,
                "accelerator_type_limit",
                f"recipe {recipe.recipe_id!r} cannot verify the required accelerator type",
            ))
        for limit, value, kind, code, detail in (
            (
                hardware.accelerator_count, profile.accelerator_count,
                ConflictKind.HARDWARE, "accelerator_count_limit",
                "accelerator count",
            ),
            (
                hardware.cpu_count, profile.cpu_count,
                ConflictKind.HARDWARE, "cpu_count_limit", "CPU count",
            ),
            (
                hardware.disk_bytes, profile.disk_bytes,
                ConflictKind.DISK, "disk_limit", "disk usage",
            ),
        ):
            if limit is not None and (value is None or value > limit):
                conflicts.append(CompatibilityConflict(
                    kind, code,
                    f"recipe {recipe.recipe_id!r} {detail} exceeds or cannot "
                    f"verify the hardware contract (declared={value!r}, limit={limit!r}; "
                    f"{'missing declaration' if value is None else 'declared requirement exceeds limit'})",
                ))
        if (
            hardware.accelerator_memory_bytes is not None
            and profile.peak_gpu_memory_bytes > hardware.accelerator_memory_bytes
        ):
            conflicts.append(CompatibilityConflict(
                ConflictKind.GPU_MEMORY, "gpu_memory_limit",
                f"recipe {recipe.recipe_id!r} peak GPU memory exceeds the hardware contract "
                f"(declared={profile.peak_gpu_memory_bytes}, limit={hardware.accelerator_memory_bytes})",
            ))
        if (
            hardware.cpu_memory_bytes is not None
            and profile.peak_cpu_memory_bytes > hardware.cpu_memory_bytes
        ):
            conflicts.append(CompatibilityConflict(
                ConflictKind.CPU_MEMORY, "cpu_memory_limit",
                f"recipe {recipe.recipe_id!r} peak CPU memory exceeds the hardware contract "
                f"(declared={profile.peak_cpu_memory_bytes}, limit={hardware.cpu_memory_bytes})",
            ))
        if (
            deployment.max_inference_latency_ms is not None
            and (
                profile.inference_latency_ms is None
                or profile.inference_latency_ms > deployment.max_inference_latency_ms
            )
        ):
            conflicts.append(CompatibilityConflict(
                ConflictKind.DEPLOYMENT, "inference_latency_limit",
                f"recipe {recipe.recipe_id!r} inference latency violates the deployment contract",
            ))
        if (
            deployment.max_inference_memory_bytes is not None
            and (
                profile.inference_memory_bytes is None
                or profile.inference_memory_bytes > deployment.max_inference_memory_bytes
            )
        ):
            conflicts.append(CompatibilityConflict(
                ConflictKind.DEPLOYMENT, "inference_memory_limit",
                f"recipe {recipe.recipe_id!r} inference memory violates the deployment contract",
            ))
        if (
            deployment.max_checkpoint_bytes is not None
            and profile.checkpoint_bytes > deployment.max_checkpoint_bytes
        ):
            conflicts.append(CompatibilityConflict(
                ConflictKind.DEPLOYMENT, "checkpoint_size_limit",
                f"recipe {recipe.recipe_id!r} checkpoint size violates the deployment contract",
            ))

        impacts = (
            self.deployment_impacts.get(recipe.recipe_id, frozenset())
            | {_normalize_tag(item) for item in metadata.deployment_impacts}
            | {
                tag.removeprefix("impact:")
                for tag in tags if tag.startswith("impact:")
            }
        )
        prohibited = {
            _normalize_tag(item) for item in deployment.prohibited_impacts
        }
        for impact in sorted(impacts & prohibited):
            conflicts.append(CompatibilityConflict(
                ConflictKind.DEPLOYMENT, "prohibited_deployment_impact",
                f"recipe {recipe.recipe_id!r} has prohibited deployment impact {impact!r}",
            ))

        if include_resolvable_requirements:
            properties = (
                self.available_tags
                | tags
                | {
                    _normalize_tag(item)
                    for item in metadata.deployment_properties
                }
            )
            for required in sorted({
                _normalize_tag(item) for item in deployment.required_properties
            }):
                if required not in properties and f"property:{required}" not in properties:
                    conflicts.append(CompatibilityConflict(
                        ConflictKind.DEPLOYMENT,
                        "missing_required_deployment_property",
                        f"recipe {recipe.recipe_id!r} cannot verify required "
                        f"deployment property {required!r}",
                    ))

        unique = {
            (item.kind.value, item.code, item.detail): item for item in conflicts
        }
        return tuple(unique[key] for key in sorted(unique))

    def _dependency_conflicts(
        self,
        left: RecipeBundle,
        right: RecipeBundle,
    ) -> list[CompatibilityConflict]:
        left_manifest = self.dependency_manifests.get(left.recipe_id)
        right_manifest = self.dependency_manifests.get(right.recipe_id)
        if left_manifest is None:
            left_manifest = _parse_dependency_identity(left.dependency_identity)
        if right_manifest is None:
            right_manifest = _parse_dependency_identity(right.dependency_identity)
        if left_manifest is None or right_manifest is None:
            if left.dependency_identity != right.dependency_identity:
                return [CompatibilityConflict(
                    ConflictKind.DEPENDENCY, "opaque_dependency_identity_mismatch",
                    "opaque dependency environments differ and cannot be safely merged",
                )]
            return []
        conflicts = []
        for name in sorted(set(left_manifest) & set(right_manifest)):
            if left_manifest[name] != right_manifest[name]:
                conflicts.append(CompatibilityConflict(
                    ConflictKind.DEPENDENCY, "dependency_version_conflict",
                    f"dependency {name!r} requires both {left_manifest[name]!r} "
                    f"and {right_manifest[name]!r}",
                ))
        return conflicts


def _has_path_ancestry(paths: Iterable[str]) -> bool:
    """Do not treat a container and any dotted descendant as independent fields."""
    names = sorted(set(paths))
    return any(right.startswith(left + ".") for left in names for right in names if left != right)


def _search_union_evidence(
    recipes: Sequence[RecipeBundle], paths: Sequence[tuple[str, ...]], *, unconditional: bool,
) -> dict[str, object] | None:
    """Prove common tuning on shared paths and retain each independent parameter."""
    if _has_path_ancestry(name for row in paths for name in row):
        return None
    spaces = [{item.name: item for item in recipe.recipe_search_space} for recipe in recipes]
    if any(name not in spaces[index] for index, row in enumerate(paths) for name in row):
        return None
    if unconditional and any(
        spaces[index][name].condition
        or spaces[index][name].checkpoint_shape_effect != CheckpointShapeEffect.PRESERVES
        for index, row in enumerate(paths) for name in row
    ):
        return None
    shared = sorted(set(paths[0]) & set(paths[1]))
    if not all(_search_domains_can_share(spaces[0][name], spaces[1][name]) for name in shared):
        return None
    proof = {
        "parameter_hashes": tuple(
            (name, canonical_hash(spaces[0][name]), canonical_hash(spaces[1][name])) for name in shared
        ),
        "requires_explicit_common_narrowing": any(spaces[0][name] != spaces[1][name] for name in shared),
    }
    if paths[0] != paths[1]:
        proof["independent_parameter_hashes"] = tuple(
            (recipes[index].recipe_id, name, canonical_hash(spaces[index][name]))
            for index, row in enumerate(paths) for name in row if name not in shared
        )
    return proof


def _search_domains_can_share(left: SearchParameter, right: SearchParameter) -> bool:
    """Prove a legal common domain exists without constructing the child override."""
    if any(getattr(left, name) != getattr(right, name) for name in (
        "name", "kind", "log_scale", "condition", "checkpoint_shape_effect",
    )):
        return False
    # Conditional narrowing needs a joint parent/child-domain proof, not this
    # local overlap exception. Exact inherited conditional parameters are safe.
    if left.condition and left != right:
        return False
    if left.kind in {ParameterKind.FLOAT, ParameterKind.INTEGER}:
        low, high = max(left.low, right.low), min(left.high, right.high)
        if left.kind == ParameterKind.INTEGER:
            low, high = math.ceil(low), math.floor(high)
        if low >= high:
            return False
        if left == right:
            return True
        if left.low != right.low or left.high != right.high:
            return True
        # A description-only difference still requires a materially narrower
        # override under the existing contract. Two integer values cannot shrink.
        return left.kind == ParameterKind.FLOAT or high - low >= 2
    if left.kind == ParameterKind.CATEGORICAL:
        choices = [{canonical_hash(value) for value in parameter.choices} for parameter in (left, right)]
        common = choices[0] & choices[1]
        return len(common) >= 2 and (left == right or choices[0] != choices[1] or len(common) >= 3)
    return left == right and left.kind == ParameterKind.BOOLEAN


def _normalize_tag(value: str) -> str:
    return " ".join(str(value).strip().casefold().split())


def _normalize_surface(value: str) -> str:
    return re.sub(r"/+", "/", str(value).strip().casefold().replace(".", "/")).strip("/")


def _touches_any_surface(recipe: RecipeBundle, roots: Iterable[str]) -> bool:
    normalized_roots = tuple(_normalize_surface(root) for root in roots)
    return any(
        surface == root or surface.startswith(root + "/")
        for raw_surface in recipe.compatibility.changed_surfaces
        for surface in (_normalize_surface(raw_surface),)
        for root in normalized_roots
    )


def _can_recompile_shape_extension(
    left: RecipeBundle,
    right: RecipeBundle,
) -> bool:
    """Allow one independent shape-preserving mechanism to join a new bundle.

    Composition recompiles both mechanisms from their common pinned base; it
    does not resume one parent's checkpoint into the other parent.  Therefore
    a loss/data/optimizer recipe that proves it preserves checkpoint shape can
    accompany exactly one shape-changing model recipe.  Competing model or
    checkpoint replacements, and every unknown shape claim, remain
    incompatible.
    """
    pairs = ((left, right), (right, left))
    for preserving, changing in pairs:
        if (
            preserving.checkpoint_shape_effect == CheckpointShapeEffect.PRESERVES
            and changing.checkpoint_shape_effect == CheckpointShapeEffect.CHANGES
            and not _touches_any_surface(
                preserving,
                ("model", "architecture", "checkpoint", "checkpointing"),
            )
        ):
            return True
    return False


def _can_recompile_processor_extension(
    left: RecipeBundle,
    right: RecipeBundle,
) -> bool:
    """Allow exactly one processor-changing mechanism in a new composition.

    A model/loss recipe retaining the base processor does not conflict with a
    single data/processor extension.  Two independently changed processor
    identities still conflict because core has no typed merge rule for them.
    """
    roots = (
        "data", "data_loader", "data/loader", "augmentation", "processor",
        "preprocessor", "data/processor",
    )
    return _touches_any_surface(left, roots) != _touches_any_surface(right, roots)


def _surfaces_overlap(left: str, right: str) -> bool:
    left_value = _normalize_surface(left)
    right_value = _normalize_surface(right)
    return (
        left_value == right_value
        or left_value.startswith(right_value + "/")
        or right_value.startswith(left_value + "/")
    )


def _exclusive_tags(tags: Iterable[str]) -> dict[str, str]:
    result = {}
    for tag in tags:
        pieces = tag.split(":", 2)
        if len(pieces) == 3 and pieces[0] == "exclusive":
            group, choice = pieces[1:]
            if group in result and result[group] != choice:
                # A recipe internally expressing two exclusive choices will
                # still conflict with any peer carrying either choice.  Recipe
                # schema/gates should reject the internal inconsistency first.
                result[group] = f"{result[group]}|{choice}"
            else:
                result[group] = choice
    return result


def _parse_dependency_identity(value: str) -> dict[str, str] | None:
    text = value.strip()
    if not text:
        return {}
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, dict) or not all(
            isinstance(name, str) and isinstance(version, str)
            for name, version in parsed.items()
        ):
            return None
        return dict(parsed)
    result: dict[str, str] = {}
    for token in re.split(r"[,;]", text):
        token = token.strip()
        if not token:
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)(==|@)([^\s,;]+)", token)
        if not match:
            return None
        result[match.group(1).casefold()] = match.group(3)
    return result


def combine_resource_profiles(profiles: Iterable[ResourceProfile]) -> ResourceProfile:
    """Conservatively combine simultaneous recipe resource requirements."""
    profiles_tuple = tuple(profiles)
    if not profiles_tuple:
        return ResourceProfile()
    throughput_values = [item.throughput_per_second for item in profiles_tuple]
    latency_values = [item.inference_latency_ms for item in profiles_tuple]
    inference_memory_values = [item.inference_memory_bytes for item in profiles_tuple]
    accelerator_types = {
        _normalize_tag(item.accelerator_type): item.accelerator_type
        for item in profiles_tuple if item.accelerator_type is not None
    }

    def maximum_optional(name: str) -> int | None:
        values = [getattr(item, name) for item in profiles_tuple]
        if any(value is None for value in values):
            return None
        return max(values) if values else None

    def sum_optional(name: str) -> int | None:
        values = [getattr(item, name) for item in profiles_tuple]
        if any(value is None for value in values):
            return None
        return sum(values) if values else None

    return ResourceProfile(
        gpu_hours=sum(item.gpu_hours for item in profiles_tuple),
        cpu_hours=sum(item.cpu_hours for item in profiles_tuple),
        wall_time_seconds=sum(item.wall_time_seconds for item in profiles_tuple),
        # Additive is intentionally conservative until a composed recipe is profiled.
        peak_gpu_memory_bytes=sum(item.peak_gpu_memory_bytes for item in profiles_tuple),
        peak_cpu_memory_bytes=sum(item.peak_cpu_memory_bytes for item in profiles_tuple),
        throughput_per_second=(
            min(throughput_values)
            if throughput_values and all(item is not None for item in throughput_values)
            else None
        ),
        checkpoint_bytes=sum(item.checkpoint_bytes for item in profiles_tuple),
        inference_latency_ms=(
            sum(latency_values)
            if latency_values and all(item is not None for item in latency_values)
            else None
        ),
        inference_memory_bytes=(
            sum(inference_memory_values)
            if inference_memory_values
            and all(item is not None for item in inference_memory_values)
            else None
        ),
        accelerator_type=(
            next(iter(accelerator_types.values()))
            if len(accelerator_types) == 1 else None
        ),
        accelerator_count=maximum_optional("accelerator_count"),
        cpu_count=maximum_optional("cpu_count"),
        disk_bytes=sum_optional("disk_bytes"),
    )


def _violates_resource_contract(
    profile: ResourceProfile,
    hardware: HardwareLimits,
    deployment: DeploymentConstraints,
) -> bool:
    return any((
        hardware.accelerator_type is not None
        and (
            profile.accelerator_type is None
            or _normalize_tag(profile.accelerator_type)
            != _normalize_tag(hardware.accelerator_type)
        ),
        hardware.accelerator_count is not None
        and (
            profile.accelerator_count is None
            or profile.accelerator_count > hardware.accelerator_count
        ),
        hardware.accelerator_memory_bytes is not None
        and profile.peak_gpu_memory_bytes > hardware.accelerator_memory_bytes,
        hardware.cpu_count is not None
        and (profile.cpu_count is None or profile.cpu_count > hardware.cpu_count),
        hardware.cpu_memory_bytes is not None
        and profile.peak_cpu_memory_bytes > hardware.cpu_memory_bytes,
        hardware.disk_bytes is not None
        and (profile.disk_bytes is None or profile.disk_bytes > hardware.disk_bytes),
        deployment.max_inference_latency_ms is not None
        and (
            profile.inference_latency_ms is None
            or profile.inference_latency_ms > deployment.max_inference_latency_ms
        ),
        deployment.max_inference_memory_bytes is not None
        and (
            profile.inference_memory_bytes is None
            or profile.inference_memory_bytes > deployment.max_inference_memory_bytes
        ),
        deployment.max_checkpoint_bytes is not None
        and profile.checkpoint_bytes > deployment.max_checkpoint_bytes,
    ))


__all__ = [
    "CompatibilityConflict", "CompatibilityDecision", "CompatibilityError",
    "CompatibilityGraph", "CompositionCandidate", "ConflictKind",
    "combine_resource_profiles",
]
