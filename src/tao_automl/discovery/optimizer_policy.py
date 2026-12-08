# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Descriptive, controller-owned optimizer facts, never an execution capability."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .hpo_bridge import InnerOptimizerSelector
from .schema import StrictSchema, _validate_dotted_config_path


@dataclass(frozen=True, slots=True)
class OptimizerPhasePolicy(StrictSchema):
    """Configured phase policy before recipe-dependent optimizer admission."""

    configured_optimizer: str
    maximum_trials: int
    optimizer_race: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Keep exact normalized controller settings and positive physical limits."""
        if self.configured_optimizer != "auto":
            normalized = InnerOptimizerSelector.validate_explicit(self.configured_optimizer)
            if normalized != self.configured_optimizer:
                raise ValueError("optimizer policy requires normalized configured optimizer")
        if (isinstance(self.maximum_trials, bool) or not isinstance(self.maximum_trials, int)
                or self.maximum_trials <= 0):
            raise ValueError("optimizer maximum_trials must be a positive integer")
        if not isinstance(self.optimizer_race, tuple):
            raise ValueError("optimizer_race must be an immutable tuple")
        if self.optimizer_race and self.configured_optimizer != "auto":
            raise ValueError("optimizer race cannot override an explicit optimizer")
        if len(self.optimizer_race) != len(set(self.optimizer_race)):
            raise ValueError("optimizer_race entries must be unique")
        for algorithm in self.optimizer_race:
            if InnerOptimizerSelector.validate_explicit(algorithm) != algorithm:
                raise ValueError("optimizer race requires normalized algorithms")

    def prompt_view(self) -> dict[str, Any]:
        """Expose configuration without pretending an automatic choice is resolved."""
        algorithms = self.optimizer_race or (
            () if self.configured_optimizer == "auto" else (self.configured_optimizer,)
        )
        single_fidelity = any(
            algorithm not in InnerOptimizerSelector.PROMOTION_ALGORITHMS
            for algorithm in algorithms
        )
        return {
            **self.to_dict(),
            "selected_optimizer": None if self.configured_optimizer == "auto" else self.configured_optimizer,
            "selection_status": (
                "configured_race_not_yet_run" if self.optimizer_race
                else "automatic_recipe_dependent_unresolved" if self.configured_optimizer == "auto"
                else "explicitly_configured_not_yet_admitted"
            ),
            "fidelity_search_policy": (
                "forbidden_by_at_least_one_configured_single_fidelity_optimizer"
                if single_fidelity else "requires_recipe_specific_promotion_admission"
            ),
        }


@dataclass(frozen=True, slots=True)
class ResearchOptimizationPolicy(StrictSchema):
    """Trusted in-process projection; construction alone proves no provenance."""

    adapter_fingerprint: str
    micro_hpo: OptimizerPhasePolicy
    full_hpo: OptimizerPhasePolicy
    training_budget_config_paths: Mapping[str, str]
    fidelity_parameter: str | None
    promotion_aware_evaluator: bool
    checkpoint_save_reload_declared: bool
    full_state_resume_declared: bool
    resume_command_declared: bool
    baseline_checkpoint_contract_verified: bool

    def __post_init__(self) -> None:
        """Validate finite typed facts without inferring missing capabilities."""
        if not isinstance(self.adapter_fingerprint, str) or re.fullmatch(
            r"[0-9a-f]{64}", self.adapter_fingerprint
        ) is None:
            raise ValueError("optimizer policy requires an adapter fingerprint")
        if not isinstance(self.micro_hpo, OptimizerPhasePolicy) or not isinstance(self.full_hpo, OptimizerPhasePolicy):
            raise ValueError("optimizer policy requires typed phase policies")
        if self.micro_hpo.optimizer_race:
            raise ValueError("a full-HPO race must not authorize micro-HPO")
        if self.micro_hpo.configured_optimizer != self.full_hpo.configured_optimizer:
            raise ValueError("micro/full configured optimizer must match controller policy")
        if not isinstance(self.training_budget_config_paths, Mapping):
            raise ValueError("training budget paths must be a mapping")
        paths = dict(self.training_budget_config_paths)
        if set(paths) - {"max_epochs", "max_steps"}:
            raise ValueError("optimizer policy contains invalid training budget paths")
        for key, value in paths.items():
            _validate_dotted_config_path(value, f"optimizer_policy.training_budget_config_paths.{key}")
        if self.fidelity_parameter is not None and (
            not isinstance(self.fidelity_parameter, str) or self.fidelity_parameter not in paths.values()
        ):
            raise ValueError("resolved evaluator fidelity path is not adapter-declared")
        for name in (
            "promotion_aware_evaluator", "checkpoint_save_reload_declared", "full_state_resume_declared",
            "resume_command_declared", "baseline_checkpoint_contract_verified",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        if self.baseline_checkpoint_contract_verified and not all((
            self.checkpoint_save_reload_declared, self.full_state_resume_declared, self.resume_command_declared,
        )):
            raise ValueError("verified baseline checkpoint facts require declared save/reload and full resume")
        object.__setattr__(self, "training_budget_config_paths", MappingProxyType(paths))

    def prompt_view(self) -> dict[str, Any]:
        """Exclude opaque adapter identity and retain prerequisite-versus-admission scope."""
        view = self.to_dict()
        del view["adapter_fingerprint"]
        view["micro_hpo"] = self.micro_hpo.prompt_view()
        view["full_hpo"] = self.full_hpo.prompt_view()
        view["descriptive_only"] = True
        view["candidate_checkpoint_compatibility"] = "requires_recipe_specific_validation"
        view["promotion_admission"] = "not_granted_by_this_context"
        view["baseline_verification_scope"] = "baseline_only_not_modified_recipe"
        return view
