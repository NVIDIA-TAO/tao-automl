# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recipe-local scalar schema requests within exact operator permissions.

These checks authenticate declarations, not whether arbitrary source code
really consumes a parameter. Materialized-source and config checks belong to
the compiler; existing trusted runtime gates still qualify execution.
"""

from __future__ import annotations

from typing import Any

from tao_automl.discovery.schema import (
    CheckpointShapeEffect, ConfigFieldBinding, ConfigMutationKind,
    ExperimentPlan, MaturityLevel, ParameterKind, ProblemSpec,
    RecipeParameterExtension, ResearchProposal, canonical_json,
    validate_recipe_parameter_value,
)


def _surface(value: str) -> str:
    return value.strip().casefold().replace(".", "/").strip("/")


def _overlaps(left: str, right: str) -> bool:
    return left == right or left.startswith(right + ".") or right.startswith(left + ".")


def _within_domain(parameter: Any, domain: Any) -> bool:
    if (parameter.kind != domain.kind or parameter.condition or
            parameter.log_scale != domain.log_scale or
            parameter.checkpoint_shape_effect != domain.checkpoint_shape_effect):
        return False
    if parameter.kind in {ParameterKind.INTEGER, ParameterKind.FLOAT}:
        return domain.low <= parameter.low <= parameter.high <= domain.high
    if parameter.kind == ParameterKind.CATEGORICAL:
        return {canonical_json(value) for value in parameter.choices} <= {
            canonical_json(value) for value in domain.choices
        }
    return True


def validate_recipe_config_extension_points(adapter: Any) -> None:
    """Reject contradictory operator permissions before research or execution.

    Source classifications are conservative authority, not just documentation.
    In particular a shared module or schema file can bind several surfaces.
    Listing that filename must not conceal a missing surface permission.
    """
    forbidden = {"evaluation", "evaluator", "deployment", "inference", "export", "split", "splits"}
    protected = {adapter.spec.base_config, *adapter.spec.trusted_feasibility_harness.files}
    for point in adapter.spec.recipe_config_extension_points:
        consumers = set(point.consumer_files)
        bindings = adapter.source_surface_bindings(consumers)
        prefix = f"recipe extension namespace {point.namespace!r}: "
        if set(bindings) != consumers or any(not value for value in bindings.values()):
            raise ValueError(prefix + "consumer lacks trusted source-surface authority")
        if consumers & protected:
            raise ValueError(prefix + "consumer includes a protected base config or harness")
        actual = {_surface(value) for values in bindings.values() for value in values}
        if any(value.split("/")[0] in forbidden for value in actual):
            raise ValueError(prefix + "consumer touches protected evaluation/deployment/split code")
        declared = {_surface(value) for value in point.changed_surfaces}
        uncovered = sorted(value for value in actual if not any(
            value == root or value.startswith(root + "/") for root in declared
        ))
        if uncovered:
            raise ValueError(
                prefix + "operator extension surfaces do not cover consumer files; "
                f"uncovered surfaces={uncovered!r}; source bindings={dict(bindings)!r}"
            )


def resolve_recipe_parameter_extensions(
    adapter: Any,
    recipe: ResearchProposal | ExperimentPlan,
    *,
    problem: ProblemSpec | None = None,
) -> dict[str, ConfigFieldBinding]:
    """Return exact bindings only for authenticated, changed-source requests.

    A returned binding is recipe-local and must never be installed globally
    into the adapter. Existing paths/bindings are not overridden. Callers must
    still reject every other unknown config path and retain ordinary gates.
    """
    declarations = recipe.recipe_parameter_extensions
    if not declarations:
        return {}
    if len(declarations) > 32 or any(not isinstance(item, RecipeParameterExtension) for item in declarations):
        raise ValueError("recipe parameter extensions require at most 32 typed declarations")
    if recipe.maturity_level < MaturityLevel.ISOLATED_SOURCE_PATCH:
        raise ValueError("recipe parameter extensions require isolated-source maturity")
    if isinstance(recipe, ResearchProposal):
        patches, new_files = recipe.source_changes, recipe.new_files
        parameters, mutations = recipe.proposed_search_space, recipe.configuration_changes
    else:
        patches, new_files = recipe.source_patch_operations, recipe.new_source_files
        parameters, mutations = recipe.recipe_search_space, recipe.configuration_mutations
    operations = {item.relative_path: item for item in (*patches, *new_files)}
    added = [item.relative_path for item in new_files]
    patched = [item.relative_path for item in patches]
    if len(set(added)) != len(added) or set(added) & set(patched):
        raise ValueError("extension source operations must have distinct exact destinations")
    # One file may be changed more than once, as when a refinement places a
    # change after its parent's. Every change after the first must state the
    # exact text it applies to, so the sequence has one possible result. A
    # composition of several parents is assembled from changes that each start
    # from the original file, so it keeps one change per file.
    changed: set[str] = set()
    for item in patches:
        if item.relative_path in changed:
            if len(recipe.parent_recipe_ids) > 1:
                raise ValueError("extension source operations must have distinct exact destinations")
            if item.expected_sha256 is None:
                raise ValueError(
                    "a further extension source change to one file requires its exact base SHA-256"
                )
        changed.add(item.relative_path)
    names = [item.parameter.name for item in declarations]
    if len(set(names)) != len(names):
        raise ValueError("recipe parameter extension paths must be unique")
    parameter_map = {item.name: item for item in parameters}
    if len(parameter_map) != len(parameters):
        raise ValueError("recipe search parameters must have unique names")
    spec = adapter.spec
    regular = adapter.config_path_bindings(names)
    if set(regular) != set(names) or any(regular.values()):
        raise ValueError("extensions cannot replace existing operator config bindings")
    protected = [*spec.immutable_config_fields, *spec.training_budget_config_paths.values()]
    if spec.checkpoint_policy.model_fingerprint_config_path:
        protected.append(spec.checkpoint_policy.model_fingerprint_config_path)
    if problem is not None:
        protected.extend(problem.training_constraints.immutable_config_fields)
        if problem.evaluator is not None:
            protected.extend(problem.evaluator.immutable_fields)
    protected_sources = {spec.base_config, *spec.trusted_feasibility_harness.files}
    points = spec.recipe_config_extension_points
    result: dict[str, ConfigFieldBinding] = {}
    counts: dict[str, int] = {}
    shape_rank = {CheckpointShapeEffect.PRESERVES: 0, CheckpointShapeEffect.CHANGES: 1,
                  CheckpointShapeEffect.UNKNOWN: 2}
    forbidden = {"evaluation", "evaluator", "deployment", "inference", "export", "split", "splits"}
    for declaration in declarations:
        parameter = declaration.parameter
        name = parameter.name
        matches = [point for point in points if name.rpartition(".")[0] == point.namespace]
        if len(matches) != 1:
            raise ValueError(f"extension {name!r} requires one exact operator namespace")
        point = matches[0]
        counts[point.namespace] = counts.get(point.namespace, 0) + 1
        if counts[point.namespace] > point.max_parameters:
            raise ValueError("recipe exceeds its operator extension parameter limit")
        if any(_overlaps(name, path) for path in protected):
            raise ValueError("recipe extension overlaps protected configuration")
        if name not in parameter_map or not _within_domain(parameter_map[name], parameter):
            raise ValueError("extension domain must contain its exact recipe search parameter")
        if shape_rank[parameter.checkpoint_shape_effect] < shape_rank[point.checkpoint_shape_effect]:
            raise ValueError("recipe extension understates operator checkpoint-shape effect")
        consumers = set(declaration.consumer_files)
        if not consumers <= set(point.consumer_files) or not consumers <= set(operations):
            raise ValueError("extension consumers must be operator-approved changed source files")
        if consumers & protected_sources:
            raise ValueError("extension cannot use a protected config/harness as its consumer")
        for patch in patches:
            if patch.relative_path in consumers and patch.expected_sha256 is None:
                raise ValueError("an extension consumer patch requires its exact base SHA-256")
        source_bindings = adapter.source_surface_bindings(consumers)
        if set(source_bindings) != consumers or any(not value for value in source_bindings.values()):
            raise ValueError("extension consumer lacks trusted source-surface authority")
        actual = {_surface(value) for values in source_bindings.values() for value in values}
        if any(value.split("/")[0] in forbidden for value in actual):
            raise ValueError("extension consumer touches protected evaluation/deployment/split code")
        declared = {_surface(value) for value in point.changed_surfaces}
        if any(not any(value == root or value.startswith(root + "/") for root in declared)
               for value in actual):
            raise ValueError("operator extension surfaces do not cover its consumer files")
        for mutation in mutations:
            path = ".".join(mutation.path)
            if not _overlaps(path, name):
                continue
            if path != name or mutation.kind != ConfigMutationKind.SET:
                raise ValueError("extension mutations must be exact scalar SET operations")
            validate_recipe_parameter_value(parameter, mutation.value)
        result[name] = ConfigFieldBinding(
            name, tuple(sorted(declared | actual)), point.checkpoint_shape_effect,
            public_hpo_exposed=False,
        )
    return result
