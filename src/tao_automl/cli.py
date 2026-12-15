# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Backward-compatible CLI router for HPO and closed-loop Discovery modes."""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import logging
import math
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from tao_automl.brain.llm_client import LLMClient, LLMConfig
from tao_automl.discovery.adapter import (
    AdapterError,
    CommandTrainerAdapter,
    validate_base_configuration_identity,
    validate_discovery_search_authority,
)
from tao_automl.discovery.static_evidence import StaticEvidenceProjection
from tao_automl.discovery.evidence_retry import EvidenceRetryPolicy
from tao_automl.discovery.budget import BudgetManager, BudgetState
from tao_automl.discovery.context_gate_evidence import (
    ContextEvidenceAuthorityError,
    validate_problem_statement_evidence,
)
from tao_automl.discovery.controller import (
    DiscoveryController,
    DiscoveryControllerError,
    DiscoveryLoopConfig,
)
from tao_automl.discovery.compiler import (
    RecipeCompilationError,
    RecipeCompiler,
    compiler_control_record_hash,
    compiled_source_identity,
)
from tao_automl.discovery.dependency import (
    AuthenticatedDependencyEnvironment,
    DependencyResolutionError,
    authenticate_dependency_environment,
    inspect_environment_tree,
)
from tao_automl.discovery.evidence import (
    EvidenceError,
    EvidenceKind,
    EvidenceQuery,
    EvidenceRecord,
    EvidenceView,
    RecordedEvidenceRoute,
    RepositoryEvidenceProvider,
    RoutedRecordedEvidenceProvider,
    TrainerConfigEvidenceProvider,
    UserDocumentEvidenceProvider,
    collect_evidence,
    declared_holdout_tokens,
    find_declared_holdout_measurement,
    redact_declared_holdout,
    source_evidence_location,
    validate_evidence_provenance,
)
from tao_automl.discovery.execution import (
    ExecutionBackendComponents,
    ExecutionBackendManifest,
    ExecutionBackendRequest,
    build_execution_backend,
    execution_backend_manifest,
    reconcile_execution_backend,
    validate_discovery_workspace,
)
from tao_automl.discovery.gates import (
    ConfiguredDependencyChecker,
    FeasibilityGateConfig,
    FeasibilityGateRunner,
)
from tao_automl.discovery.hpo_bridge import (
    CHECKPOINT_CONTENT_IDENTITY_SCHEME,
    HPOBridgeError,
    authenticate_checkpoint_content,
    authenticate_hpo_trial_checkpoints,
)
from tao_automl.discovery.research import (
    LLMClientResearchProvider,
    RecordedResearchProvider,
    ResearchEngine,
    restore_redacted_explicit_problem_configuration,
    validate_explicit_problem_configuration,
)
from tao_automl.discovery.research_mailbox import MailboxResearchProvider
from tao_automl.discovery.schema import (
    BudgetEnvelope,
    ExperimentPlan,
    ExperimentStatus,
    ProblemSpec,
    ProposalStatus,
    RecipeBundle,
    ResearchProposal,
    ResourceProfile,
    SplitPurpose,
    canonical_hash,
    canonical_json,
)
from tao_automl.discovery.store import DiscoveryStore
from tao_automl.discovery.secure_io import atomic_write_text, ensure_directory_nofollow
from tao_automl.runner import run_automl_plan, supported_platforms


class CLIError(RuntimeError):
    """A command is incomplete or inconsistent."""


class _DiscoveryAuthorityBlocked(CLIError):
    """Carry a no-call structured preflight without fabricating a compiled problem."""

    def __init__(self, message: str, report: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.report = report


@dataclass(frozen=True, slots=True)
class _DiscoveryCLIExecution:
    """Trusted backend objects retained outside LLM-authored contracts."""

    workspace: Path
    components: ExecutionBackendComponents
    manifest: ExecutionBackendManifest
    resume_requested: bool
    reconciliation: Mapping[str, Any] | None = None
    recorded_provider: RecordedResearchProvider | None = None
    operational_compute_envelope: bool = False


def _load(path: str | Path) -> Any:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise CLIError(f"input file does not exist: {source}")
    text = source.read_text(encoding="utf-8")
    try:
        if source.suffix.lower() == ".json":
            return json.loads(text, object_pairs_hook=_unique_json_object)
        return yaml.load(text, Loader=_UniqueSafeLoader)
    except (json.JSONDecodeError, yaml.YAMLError, TypeError, ValueError) as exc:
        raise CLIError(f"invalid structured input {source}: {exc}") from exc


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Construct one JSON object while rejecting duplicate keys at any depth."""
    value: dict[str, Any] = {}
    for key, child in pairs:
        if key in value:
            raise CLIError(f"duplicate JSON key {key!r}")
        value[key] = child
    return value


class _UniqueSafeLoader(yaml.SafeLoader):
    """Safe YAML loader whose mappings reject duplicate keys recursively."""


def _construct_unique_yaml_mapping(loader, node, deep=False):
    loader.flatten_mapping(node)
    value: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in value:
            raise CLIError(f"duplicate YAML key {key!r}")
        value[key] = loader.construct_object(value_node, deep=deep)
    return value


_UniqueSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_yaml_mapping,
)


def _dump(payload: Any) -> None:
    # ``canonical_json`` recursively materializes immutable mapping proxies,
    # tuples, enums, datetimes, paths, and strict-schema records.  A
    # ``default=str`` fallback is unsafe for a machine-readable CLI because a
    # nested authenticated object can silently become a Python repr string.
    materialized = json.loads(canonical_json(payload))
    print(json.dumps(materialized, indent=2, sort_keys=True, allow_nan=False))


def _config_value(args, config: dict[str, Any], name: str, default=None):
    value = getattr(args, name, None)
    if value is not None:
        return value
    return config.get(name.replace("_", "-"), config.get(name, default))


_HPO_AUTOML_CONFIG_FIELDS = frozenset({"mode", "platform", "plan"})
_DISCOVERY_AUTOML_CONFIG_FIELDS = frozenset({
    "mode",
    "platform",
    "problem",
    "trainer_adapter",
    "base_config",
    "budget",
    "workspace",
    "discovery_config",
    "gate_config",
    "recorded_research",
    "repository_license",
    "evidence",
    "evidence_providers",
    "user_document",
    "policy",
    "execution_provider",
    "execution_options",
    "execution_backend",
    "trial_timeout_seconds",
    "discovery",
    "global_compute_budget",
    "feasibility_gates",
    "research",
})


def _validate_automl_config(
    value: Mapping[str, Any], *, mode: str,
) -> dict[str, Any]:
    """Normalize documented aliases and reject fail-open config mistakes."""
    if not isinstance(value, Mapping):
        raise CLIError("automl configuration must be an object")
    if any(not isinstance(key, str) for key in value):
        raise CLIError("automl configuration field names must be strings")
    allowed = (
        _HPO_AUTOML_CONFIG_FIELDS
        if mode == "hpo" else _DISCOVERY_AUTOML_CONFIG_FIELDS
    )
    aliases = {
        canonical: tuple(dict.fromkeys((
            canonical,
            canonical.replace("_", "-"),
        )))
        for canonical in allowed
    }
    recognized = {
        alias for variants in aliases.values() for alias in variants
    }
    unknown = sorted(set(value) - recognized)
    if unknown:
        raise CLIError(
            "unknown automl configuration field(s): " + ", ".join(unknown)
        )

    normalized: dict[str, Any] = {}
    for canonical, variants in aliases.items():
        supplied = [name for name in variants if name in value]
        if len(supplied) > 1:
            raise CLIError(
                f"automl.{canonical} was supplied through conflicting aliases: "
                + ", ".join(supplied)
            )
        if supplied:
            normalized[canonical] = value[supplied[0]]

    for name in (
        "mode", "platform", "problem", "trainer_adapter", "base_config",
        "workspace", "discovery_config", "gate_config", "recorded_research",
        "repository_license", "policy", "execution_provider", "plan",
    ):
        if name in normalized and (
            not isinstance(normalized[name], str) or not normalized[name].strip()
        ):
            raise CLIError(f"automl.{name} must be a non-empty string")
    if "mode" in normalized and normalized["mode"] not in {"hpo", "discovery"}:
        raise CLIError("automl.mode must be 'hpo' or 'discovery'")
    if "policy" in normalized and normalized["policy"] not in {
        "reviewed", "autonomous",
    }:
        raise CLIError("automl.policy must be 'reviewed' or 'autonomous'")
    for name in (
        "execution_backend", "discovery", "global_compute_budget",
        "feasibility_gates", "research",
    ):
        if name in normalized and not isinstance(normalized[name], Mapping):
            raise CLIError(f"automl.{name} must be an object")
    if "budget" in normalized and not isinstance(
        normalized["budget"], (str, Mapping)
    ):
        raise CLIError("automl.budget must be a path string or budget object")
    if "execution_options" in normalized and not isinstance(
        normalized["execution_options"], (str, Mapping)
    ):
        raise CLIError(
            "automl.execution_options must be a path string or options object"
        )
    for name in ("evidence", "user_document"):
        if name not in normalized:
            continue
        items = normalized[name]
        if not isinstance(items, (list, tuple)) or any(
            not isinstance(item, str) or not item.strip() for item in items
        ):
            raise CLIError(
                f"automl.{name} must be an array of non-empty path strings"
            )
    if "evidence_providers" in normalized:
        providers = normalized["evidence_providers"]
        if not isinstance(providers, (list, tuple)) or any(
            not isinstance(item, Mapping) for item in providers
        ):
            raise CLIError(
                "automl.evidence_providers must be an array of provider objects"
            )
    if "trial_timeout_seconds" in normalized:
        timeout = normalized["trial_timeout_seconds"]
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(float(timeout))
            or timeout <= 0
        ):
            raise CLIError(
                "automl.trial_timeout_seconds must be finite and positive"
            )
    return normalized


def _validate_ready_hpo_plan_shape(plan: Mapping[str, Any], platform: str) -> None:
    """Validate fields the legacy runner dereferences before its first launch."""
    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps or not isinstance(steps[0], Mapping):
        raise CLIError("ready HPO plan.steps must contain at least one step object")
    params = steps[0].get("params")
    if not isinstance(params, Mapping):
        raise CLIError("ready HPO plan.steps[0].params must be an object")
    for field_name in ("skill_dir", "train_dataset_uri"):
        value = params.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise CLIError(
                f"ready HPO plan.steps[0].params.{field_name} must be a non-empty string"
            )
    for field_name in ("platform_kwargs", "sdk_kwargs"):
        value = params.get(field_name, {})
        if value is not None and not isinstance(value, Mapping):
            raise CLIError(
                f"ready HPO plan.steps[0].params.{field_name} must be an object"
            )
    if platform == "virtualenv":
        sdk_kwargs = params.get("sdk_kwargs") or {}
        venv_path = sdk_kwargs.get("venv_path")
        if not isinstance(venv_path, str) or not venv_path.strip():
            raise CLIError(
                "ready virtualenv HPO plan requires a non-empty "
                "steps[0].params.sdk_kwargs.venv_path"
            )


def _research_provider(args, root_config: dict[str, Any]):
    trace_path = _config_value(args, root_config, "recorded_research")
    if trace_path:
        trace = _load(trace_path)
        replay = getattr(args, "command", None) == "replay"
        trace_version: int | None = None
        trace_hash: str | None = None
        if isinstance(trace, dict) and "responses" in trace:
            allowed = {"responses", "trace_version", "content_hash"}
            unknown = sorted(set(trace) - allowed)
            if unknown:
                raise CLIError(
                    "recorded research trace has unknown wrapper fields: "
                    + ", ".join(unknown)
                )
            responses = trace["responses"]
            trace_version = trace.get("trace_version")
            trace_hash = trace.get("content_hash")
            if replay and (trace_version != 2 or not isinstance(trace_hash, str)):
                raise CLIError(
                    "replay requires a version 2 recorded trace with content_hash "
                    "and request-bound response entries"
                )
            if trace_hash is not None or trace_version is not None:
                if trace_version not in {1, 2}:
                    raise CLIError("recorded research trace_version must be 1 or 2")
                expected = canonical_hash({
                    "trace_version": trace_version,
                    "responses": responses,
                })
                if trace_hash != expected:
                    raise CLIError("recorded research trace content_hash is invalid")
        else:
            if replay:
                raise CLIError(
                    "replay requires a version 2 recorded trace wrapper"
                )
            responses = trace
        if not isinstance(responses, dict):
            raise CLIError("recorded research trace must be a role-to-response mapping")
        identity_hash = trace_hash or canonical_hash({
            "trace_version": trace_version or 0,
            "responses": responses,
        })
        return RecordedResearchProvider(
            responses,
            provider_id=f"recorded:{identity_hash[:24]}",
            strict_request_matching=trace_version == 2,
        )
    research = root_config.get("research", {})
    if not isinstance(research, dict):
        raise CLIError("research configuration must be an object")
    mailbox = research.get("mailbox")
    if mailbox is not None:
        # Research answered through request folders by an external agent; the
        # engine's prompts, typed checks and audit apply exactly as for an endpoint.
        if not isinstance(mailbox, str) or not mailbox.strip():
            raise CLIError("Discovery research.mailbox must be a folder path")
        timeout = research.get("mailbox_timeout_seconds", 6 * 3600)
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout) or timeout <= 0):
            raise CLIError("Discovery research.mailbox_timeout_seconds must be a finite positive number")
        return MailboxResearchProvider(Path(mailbox).expanduser(), timeout_seconds=float(timeout))
    configured_retries = research.get("llm_max_retries", 1)
    try:
        configured_retries = int(configured_retries)
    except (TypeError, ValueError) as exc:
        raise CLIError("Discovery research.llm_max_retries must be 1") from exc
    if configured_retries != 1:
        raise CLIError(
            "Discovery research.llm_max_retries must be 1; transport retries "
            "cannot occur behind one audit record. Use the separately budgeted "
            "llm_schema_validation_retries setting for structural responses"
        )
    # Override the legacy client's environment-derived default. Discovery
    # accounts every physical provider attempt, so an in-client retry must
    # never occur behind one prompt-audit/budget record.
    client = LLMClient(config=LLMConfig.from_params({
        **research,
        "llm_max_retries": 1,
    }))
    return LLMClientResearchProvider(client)


def _research_validation_retries(
    root_config: Mapping[str, Any], provider: Any,
) -> int:
    """Resolve separately budgeted structural-response repair attempts."""
    research = root_config.get("research", {})
    if not isinstance(research, Mapping):
        raise CLIError("research configuration must be an object")
    configured = research.get("llm_schema_validation_retries")
    if configured is None:
        if isinstance(provider, MailboxResearchProvider):
            # A file is not constrained by a structured-output endpoint.
            return ResearchEngine.MAX_VALIDATION_RETRIES
        return 1 if isinstance(provider, LLMClientResearchProvider) else 0
    if (
        isinstance(configured, bool)
        or not isinstance(configured, int)
        or not 0 <= configured <= ResearchEngine.MAX_VALIDATION_RETRIES
    ):
        raise CLIError(
            "Discovery research.llm_schema_validation_retries must be an "
            f"integer from 0 to {ResearchEngine.MAX_VALIDATION_RETRIES}"
        )
    return configured


def _configured_static_evidence_projection(root_config: Mapping[str, Any]) -> StaticEvidenceProjection | None:
    """Read only explicit operator routing policy, before provider construction."""
    research = root_config.get("research", {})
    if not isinstance(research, Mapping):
        raise CLIError("research configuration must be an object")
    raw = research.get("static_evidence_projection")
    if raw is None:
        return None
    return StaticEvidenceProjection.from_dict(raw)


def _research_loop_rounds(
    root_config: Mapping[str, Any], name: str, maximum: int, *, default: int = 0,
) -> int:
    """Read a bounded expansion without overriding an explicit zero."""
    research = root_config.get("research", {})
    if not isinstance(research, Mapping):
        raise CLIError("research configuration must be an object")
    value = research.get(name, default)
    if type(value) is not int or not 0 <= value <= maximum:
        raise CLIError(f"Discovery research.{name} must be an integer from zero to {maximum}")
    return value


def _research_fraction(root_config: Mapping[str, Any], name: str, default: float) -> float:
    """Read a share of a research wave, between zero and one."""
    research = root_config.get("research", {})
    if not isinstance(research, Mapping):
        raise CLIError("research configuration must be an object")
    value = research.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        raise CLIError(f"Discovery research.{name} must be a number from zero to one")
    return float(value)


def _configured_dynamic_evidence_kinds(root_config: Mapping[str, Any]) -> tuple[EvidenceKind, ...]:
    """Local diagnostic retrieval is explicit; it never expands role allowlists."""
    research = root_config.get("research", {})
    if not isinstance(research, Mapping):
        raise CLIError("research configuration must be an object")
    raw = research.get("dynamic_evidence_kinds", ["external_literature", "internal_search"])
    allowed = {EvidenceKind.EXTERNAL_LITERATURE, EvidenceKind.INTERNAL_SEARCH,
               EvidenceKind.METRIC_REPORT, EvidenceKind.FAILURE_SLICE_REPORT}
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise CLIError("research.dynamic_evidence_kinds must be an array of evidence kind names")
    try:
        kinds = tuple(EvidenceKind(item) for item in raw)
    except ValueError as exc:
        raise CLIError("research.dynamic_evidence_kinds contains an unknown evidence kind") from exc
    if len(set(kinds)) != len(kinds) or not set(kinds) <= allowed:
        raise CLIError("research.dynamic_evidence_kinds requires distinct search or diagnostic kinds")
    return kinds


def _configured_evidence_providers(
    args, root_config: Mapping[str, Any],
) -> tuple[Any, ...]:
    """Build recorded search or explicitly installed evidence connectors."""
    from tao_automl.discovery.evidence_plugins import load_registered_evidence_provider
    configured = list(root_config.get("evidence_providers", ()) or ())
    for descriptor_path in getattr(args, "evidence_provider_configs", None) or ():
        loaded = _load(descriptor_path)
        if isinstance(loaded, Mapping) and "providers" in loaded:
            if set(loaded) != {"providers"}:
                raise CLIError(
                    "evidence provider config wrapper permits only 'providers'"
                )
            loaded = loaded["providers"]
        if isinstance(loaded, Mapping):
            configured.append(loaded)
        elif isinstance(loaded, list):
            configured.extend(loaded)
        else:
            raise CLIError(
                "evidence provider config must contain a provider object or array"
            )

    providers: list[Any] = []
    for index, descriptor in enumerate(configured):
        path = f"automl.evidence_providers[{index}]"
        if not isinstance(descriptor, Mapping):
            raise CLIError(f"{path} must be an object")
        if descriptor.get("type") == "registered":
            try:
                providers.append(load_registered_evidence_provider(descriptor))
            except (EvidenceError, TypeError, ValueError) as exc:
                raise CLIError(f"invalid {path}: {exc}") from exc
            continue
        unknown = sorted(
            set(descriptor) - {"type", "provider_id", "kind", "routes", "path"}
        )
        if unknown:
            raise CLIError(f"{path} has unknown field(s): {', '.join(unknown)}")
        if descriptor.get("type") != "routed_recorded":
            raise CLIError(f"{path}.type must be 'routed_recorded' or 'registered'")
        provider_id = descriptor.get("provider_id")
        if not isinstance(provider_id, str) or not provider_id.strip():
            raise CLIError(f"{path}.provider_id must be a non-empty string")
        try:
            kind = EvidenceKind(descriptor.get("kind"))
        except (EvidenceError, TypeError, ValueError) as exc:
            raise CLIError(
                f"{path}.kind must be external_literature or internal_search"
            ) from exc
        if kind not in {
            EvidenceKind.EXTERNAL_LITERATURE, EvidenceKind.INTERNAL_SEARCH,
        }:
            raise CLIError(
                f"{path}.kind must be external_literature or internal_search"
            )
        has_routes = "routes" in descriptor
        has_path = "path" in descriptor
        if has_routes == has_path:
            raise CLIError(f"{path} must provide exactly one of routes or path")
        route_payload: Any
        if has_path:
            route_path = descriptor["path"]
            if not isinstance(route_path, str) or not route_path.strip():
                raise CLIError(f"{path}.path must be a non-empty string")
            route_payload = _load(route_path)
            if isinstance(route_payload, Mapping) and "routes" in route_payload:
                if set(route_payload) != {"routes"}:
                    raise CLIError(
                        f"{path}.path wrapper permits only the routes field"
                    )
                route_payload = route_payload["routes"]
        else:
            route_payload = descriptor["routes"]
        if not isinstance(route_payload, list) or not route_payload:
            raise CLIError(f"{path}.routes must be a non-empty array")
        try:
            routes = tuple(
                RecordedEvidenceRoute.from_dict(item, path=f"{path}.routes[{route_index}]")
                for route_index, item in enumerate(route_payload)
            )
            providers.append(RoutedRecordedEvidenceProvider(provider_id, kind, routes))
        except (EvidenceError, TypeError, ValueError) as exc:
            raise CLIError(f"invalid {path}: {exc}") from exc
    return tuple(providers)


def _adapter_with_base_config(adapter_path: str, base_config: str | None):
    adapter = CommandTrainerAdapter.from_file(adapter_path)
    if not base_config:
        return adapter
    requested = Path(base_config).expanduser().resolve()
    try:
        relative = requested.relative_to(adapter.source_root).as_posix()
    except ValueError as exc:
        raise CLIError(
            "--base-config must be inside the pinned trainer source; point the adapter at "
            "an installed-source bundle when using an external configuration"
        ) from exc
    if not requested.is_file():
        raise CLIError(f"base configuration does not exist: {requested}")
    return CommandTrainerAdapter(replace(adapter.spec, base_config=relative))


def _raw_problem_contract(
    raw: Mapping[str, Any],
) -> tuple[Mapping[str, Any], str]:
    """Return the operator-authored ProblemSpec-shaped portion of an input."""
    if "problem_spec" in raw:
        value = raw["problem_spec"]
        if not isinstance(value, Mapping):
            raise CLIError("problem_spec must be an object")
        return value, "problem_spec"
    if "problem_statement" in raw:
        value = raw.get("explicit_configuration", {})
        if not isinstance(value, Mapping):
            raise CLIError("explicit_configuration must be an object")
        return value, "explicit_configuration"
    return raw, "problem"


def _validate_raw_problem_adapter_identity(
    raw: Mapping[str, Any], adapter: CommandTrainerAdapter,
    *,
    authoritative_base_override: bool = False,
) -> None:
    """Reject explicit provenance conflicts before evidence or LLM research."""
    contract, path = _raw_problem_contract(raw)
    if "base_configuration" in contract and not authoritative_base_override:
        try:
            validate_base_configuration_identity(
                contract["base_configuration"],
                adapter,
                path=f"{path}.base_configuration",
            )
        except AdapterError as exc:
            raise CLIError(str(exc)) from exc

    repository = contract.get("repository")
    if repository is not None:
        if not isinstance(repository, Mapping):
            raise CLIError(f"{path}.repository must be an object")
        revision = repository.get("revision")
        if revision is not None and revision != adapter.source_revision:
            raise CLIError(
                f"{path}.repository.revision disagrees with the trainer adapter"
            )
        source_root = repository.get("source_root")
        if source_root is not None:
            if not isinstance(source_root, str) or not source_root.strip():
                raise CLIError(
                    f"{path}.repository.source_root must be a non-empty string"
                )
            if Path(source_root).expanduser().resolve() != adapter.source_root:
                raise CLIError(
                    f"{path}.repository.source_root disagrees with the trainer adapter"
                )

    expected_commands = {
        "training_command": tuple(adapter.spec.train_command.argv),
        "evaluation_command": tuple(adapter.spec.evaluation_command.argv),
    }
    for name, expected in expected_commands.items():
        if name not in contract:
            continue
        supplied = contract[name]
        if not isinstance(supplied, (list, tuple)) or any(
            not isinstance(token, str) for token in supplied
        ):
            raise CLIError(f"{path}.{name} must be an array of strings")
        if supplied and tuple(supplied) != expected:
            raise CLIError(f"{path}.{name} disagrees with the trainer adapter")


def _require_discovery_search_authority(
    adapter: CommandTrainerAdapter, problem_path: str | None,
) -> None:
    """Report missing adapter authority before provider construction or compilation."""
    try:
        validate_discovery_search_authority(adapter)
    except AdapterError as exc:
        if not problem_path:
            raise CLIError(str(exc)) from exc
        raw = _load(problem_path)
        if not isinstance(raw, dict):
            raise CLIError("problem file must contain an object") from exc
        natural = "problem_statement" in raw and "problem_spec" not in raw
        report = {
            "status": "blocked",
            "adapter_fingerprint": adapter.spec.canonical_fingerprint,
            "execution_blockers": [str(exc)],
            "unresolved_facts": [{
                "fact_id": "adapter-configuration-authority",
                "field_path": "trainer_adapter.config_field_bindings",
                "question": "Which configuration families does the operator authorize for mutation/search?",
                "blocking": True,
            }],
            "problem_input": {
                "path": str(Path(problem_path).expanduser().resolve()),
                "canonical_sha256": canonical_hash(raw),
                "kind": "natural_language" if natural else "typed",
            },
            "problem_compilation": "uncompiled" if natural else "not_required",
            "metered_research_calls": 0,
            "training_jobs_submitted": 0,
        }
        if natural:
            # Preserve the supplied context identity, not a fabricated typed
            # result or a prompt sent to an unneeded metered compiler.
            report["uncompiled_problem_statement"] = raw["problem_statement"]
            report["explicit_configuration_sha256"] = canonical_hash(raw.get("explicit_configuration", {}))
        else:
            report["supplied_problem_spec"] = ProblemSpec.from_dict(raw.get("problem_spec", raw)).to_dict()
        raise _DiscoveryAuthorityBlocked(str(exc), report) from exc


def _authenticate_discovery_source_and_workspace(
    args, automl_config: Mapping[str, Any],
) -> tuple[CommandTrainerAdapter, Path]:
    """Authenticate the two pre-problem filesystem trust roots."""
    adapter_path = _config_value(args, dict(automl_config), "trainer_adapter")
    workspace = _config_value(args, dict(automl_config), "workspace")
    if not adapter_path or not workspace:
        raise CLIError("discovery requires --trainer-adapter and --workspace")
    adapter = _adapter_with_base_config(
        adapter_path, _config_value(args, dict(automl_config), "base_config")
    )
    adapter.verify_source_revision()
    trusted_workspace = validate_discovery_workspace(
        workspace,
        adapter=adapter,
        problem=None,
    )
    _require_discovery_search_authority(
        adapter, _config_value(args, dict(automl_config), "problem")
    )
    return adapter, trusted_workspace


def _automatic_evidence(
    adapter: CommandTrainerAdapter,
    problem: ProblemSpec | None,
    *,
    user_evidence_paths: list[str],
    repository_license: str | None,
    declared_test_tokens: tuple[str, ...] = (),
    redaction_tokens: tuple[str, ...] = (),
) -> tuple[EvidenceRecord, ...]:
    fingerprint = problem.canonical_fingerprint if problem else "uncompiled-problem"
    query = EvidenceQuery(problem_fingerprint=fingerprint, view=EvidenceView.DIAGNOSIS)
    inspection = adapter.inspect()
    resolved_config = adapter.resolve_base_config()
    prompt_redaction_tokens = tuple(dict.fromkeys((
        *declared_test_tokens,
        *redaction_tokens,
    )))
    for label, value in (
        ("resolved trainer configuration", resolved_config),
        ("trainer inspection", inspection.to_dict()),
    ):
        location = find_declared_holdout_measurement(value, prompt_redaction_tokens)
        if location is not None:
            raise CLIError(
                f"{label} contains a measurement tied to an explicitly declared "
                f"final-only split at {location}; no research call was made"
            )
    test_names = {
        split.name.casefold()
        for split in (problem.dataset.splits if problem and problem.dataset else ())
        if split.purpose.is_test
    }
    providers = [
        TrainerConfigEvidenceProvider(
            _redact_holdout_fields(
                redact_declared_holdout(resolved_config, prompt_redaction_tokens),
                test_names,
            ),
            location=source_evidence_location(
                adapter.source_root, adapter.source_revision, adapter.spec.base_config,
                forbidden_tokens=prompt_redaction_tokens,
            ),
            revision=adapter.source_revision,
            provider_id="resolved-trainer-config",
        ),
        TrainerConfigEvidenceProvider(
            _redact_holdout_fields(
                redact_declared_holdout(inspection.to_dict(), prompt_redaction_tokens),
                test_names,
            ),
            location=source_evidence_location(
                adapter.source_root, adapter.source_revision, "inspected-schema",
                forbidden_tokens=prompt_redaction_tokens,
            ),
            revision=adapter.source_revision,
            provider_id="inspected-trainer-schema",
            kind=EvidenceKind.TRAINER_SCHEMA,
        ),
    ]
    if user_evidence_paths:
        providers.append(UserDocumentEvidenceProvider(user_evidence_paths))
    if repository_license:
        patterns = tuple(dict.fromkeys(
            pattern
            for values in adapter.spec.relevant_source_files.values()
            for pattern in values
        )) + ("README*", "docs/**/*.md", "docs/**/*.rst")
        providers.append(RepositoryEvidenceProvider(
            adapter,
            include_patterns=patterns,
            license=repository_license,
        ))
    records = list(collect_evidence(providers, query))
    safe_records: list[EvidenceRecord] = []
    normalized_tokens = tuple(token.casefold() for token in prompt_redaction_tokens)
    for record in records:
        raw_record = record.to_dict()
        location = find_declared_holdout_measurement(raw_record, declared_test_tokens)
        if location is not None:
            raise CLIError(
                f"evidence record {record.record_id!r} contains a measurement tied "
                f"to an explicitly declared final-only split at {location}; no "
                "research call was made"
            )
        serialized = canonical_json(raw_record).casefold()
        if normalized_tokens and any(token in serialized for token in normalized_tokens):
            # A source that mixes ordinary evidence with an explicitly named
            # final-only split is excluded as a unit.  Partial text surgery can
            # leave derived labels or measurements behind.
            continue
        safe_records.append(record)
    records = safe_records
    if problem and problem.known_baseline:
        purposes = tuple(
            problem.dataset.split(name).purpose
            for name in problem.known_baseline.split_names
        )
        records.append(EvidenceRecord(
            record_id=f"problem-baseline-{problem.canonical_fingerprint[:20]}",
            kind=EvidenceKind.BASELINE,
            title="Declared baseline behavior",
            location=f"problem://{problem.problem_id}/known-baseline",
            structured_finding={
                "metrics": dict(problem.known_baseline.metrics),
                "slice_metrics": {
                    key: dict(value) for key, value in problem.known_baseline.slice_metrics.items()
                },
                "learning_curves": {
                    key: list(value) for key, value in problem.known_baseline.learning_curves.items()
                },
            },
            relevance="Measured baseline for diagnosis and comparison.",
            revision_or_commit=problem.repository.revision if problem.repository else None,
            reuse_information="User-provided measurements; no external code reused.",
            split_purposes=purposes,
        ))
    validate_evidence_provenance(records)
    return tuple(records)


def _redact_holdout_fields(value: Any, test_names: set[str]) -> Any:
    """Remove holdout paths/identities from automatically constructed prompts."""
    if isinstance(value, dict) or hasattr(value, "items"):
        result = {}
        for key, item in value.items():
            normalized = str(key).casefold().replace("-", "_")
            components = set(normalized.replace(".", "_").split("_"))
            if (
                normalized in test_names
                or "final_test" in normalized
                or "holdout" in components
                or normalized == "test"
            ):
                continue
            result[str(key)] = _redact_holdout_fields(item, test_names)
        return result
    if isinstance(value, (list, tuple)):
        return [_redact_holdout_fields(item, test_names) for item in value]
    return value


def _load_supplied_evidence(paths: list[str]) -> tuple[EvidenceRecord, ...]:
    records = []
    for path in paths:
        raw = _load(path)
        values = raw if isinstance(raw, list) else raw.get("evidence", [raw])
        if isinstance(values, dict):
            values = [values]
        records.extend(EvidenceRecord.from_dict(value, path=str(path)) for value in values)
    validate_evidence_provenance(records)
    return tuple(records)


def _compile_problem(
    raw: dict[str, Any],
    engine: ResearchEngine,
    evidence: tuple[EvidenceRecord, ...],
) -> ProblemSpec:
    if "problem_spec" in raw:
        return ProblemSpec.from_dict(raw["problem_spec"])
    if "problem_statement" in raw:
        raise CLIError("natural-language problem compilation must use budgeted CLI orchestration")
    return ProblemSpec.from_dict(raw)


def _problem_compiler_projection(
    statement: str,
    explicit: Mapping[str, Any],
    *,
    redaction_tokens: tuple[str, ...] = (),
) -> tuple[str, dict[str, Any]]:
    """Remove final-only artifacts from the natural compiler's prompt view."""
    tokens = tuple(dict.fromkeys((
        *declared_holdout_tokens({"explicit_configuration": explicit}),
        *redaction_tokens,
    )))
    normalized = tuple(token.casefold() for token in tokens)

    def mentions(value: Any) -> bool:
        return isinstance(value, str) and any(
            token in value.casefold() for token in normalized
        )

    def final_policy(value: Any) -> Any:
        if not isinstance(value, Mapping):
            return visit(value)
        safe_fields = {
            "split_names", "max_evaluations", "frozen_until_selection_sealed",
        }
        return {
            str(key): visit(child, preserve_names=str(key) == "split_names")
            if str(key) in safe_fields else {"redacted_final_only_record": True}
            for key, child in value.items()
        }

    def visit(value: Any, *, preserve_names: bool = False) -> Any:
        if isinstance(value, Mapping):
            purpose = str(value.get("purpose", "")).casefold()
            if purpose in {SplitPurpose.TEST.value, SplitPurpose.FINAL_TEST.value}:
                projected: dict[str, Any] = {}
                for key, child in value.items():
                    name = str(key)
                    if name in {"identity", "fingerprint"}:
                        projected[name] = f"redacted-final-only-{name}"
                    elif name == "location":
                        projected[name] = "redacted-final-only-location"
                    elif name in {"name", "purpose", "fold"}:
                        projected[name] = child
                    else:
                        projected[name] = {"redacted_final_only_record": True}
                return projected
            raw_splits = value.get("splits")
            has_final_split = isinstance(raw_splits, (tuple, list)) and any(
                isinstance(item, Mapping)
                and str(item.get("purpose", "")).casefold()
                in {SplitPurpose.TEST.value, SplitPurpose.FINAL_TEST.value}
                for item in raw_splits
            )
            projected = {}
            for key, child in value.items():
                name = str(key)
                if name in {"final_test_policy", "final_test"}:
                    projected[name] = final_policy(child)
                elif name == "fingerprint" and has_final_split:
                    projected[name] = "redacted-final-inclusive-dataset-fingerprint"
                elif mentions(name):
                    projected[name] = {"redacted_final_only_record": True}
                elif isinstance(child, str) and mentions(child) and not preserve_names:
                    projected[name] = "[REDACTED_FINAL_ONLY]"
                else:
                    projected[name] = visit(child, preserve_names=preserve_names)
            return projected
        if isinstance(value, (tuple, list)):
            return [visit(child, preserve_names=preserve_names) for child in value]
        if mentions(value) and not preserve_names:
            return "[REDACTED_FINAL_ONLY]"
        return value

    safe_statement = statement
    for token in sorted(tokens, key=len, reverse=True):
        safe_statement = re.sub(
            re.escape(token), "[FINAL_SPLIT]", safe_statement,
            flags=re.IGNORECASE,
        )
    return safe_statement, visit(explicit)


def _final_artifact_redaction_tokens(
    problem_value: Mapping[str, Any],
    adapter: CommandTrainerAdapter,
) -> tuple[str, ...]:
    """Collect final-only identities and adapter paths absent from other splits.

    Split names remain visible where the compiler needs the final-test policy,
    but unique locations, identities, fingerprints, and fingerprint-input paths
    are tainted everywhere else, including prose and neutral configuration keys.
    """
    final_values: set[str] = set(declared_holdout_tokens(problem_value))
    ordinary_values: set[str] = set()
    artifact_fields = {"name", "split", "split_name", "identity", "location", "fingerprint"}

    def normalize(value: Any) -> str:
        return re.sub(r"[^a-z0-9]+", "_", str(value).casefold()).strip("_")

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            normalized = {normalize(key): child for key, child in value.items()}
            purpose = str(normalized.get("purpose", "")).casefold().replace("-", "_")
            is_final = purpose in {SplitPurpose.TEST.value, SplitPurpose.FINAL_TEST.value}
            is_split = purpose in {item.value for item in SplitPurpose}
            if is_final or is_split:
                target = final_values if is_final else ordinary_values
                for key, child in normalized.items():
                    if key in artifact_fields and isinstance(child, str) and child.strip():
                        target.add(child.strip())
            for child in value.values():
                visit(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                visit(child)

    visit(problem_value)
    final_names = {
        value.casefold()
        for value in final_values
        if value and "/" not in value and "\\" not in value
    }
    final_paths: set[str] = set()
    ordinary_paths: set[str] = set()
    for split_name, paths in adapter.spec.dataset_fingerprint_inputs.items():
        paths = (*paths, *(path for item in adapter.spec.remote_dataset_inputs.get(split_name, ())
                           for path in (item.source_path, item.target_path)))
        normalized_name = split_name.casefold().replace("-", "_")
        target = final_paths if (
            normalized_name in final_names
            or normalized_name in {"test", "final_test", "holdout", "final_holdout"}
        ) else ordinary_paths
        target.update(path.strip() for path in paths if path.strip())
    final_values.update(final_paths - ordinary_paths)
    final_values.difference_update(ordinary_values)
    return tuple(sorted(final_values, key=lambda item: (-len(item), item)))


def _discovery_loop_config(args, automl_config: dict[str, Any]) -> DiscoveryLoopConfig:
    loop_raw = automl_config.get("discovery", {})
    discovery_config = _config_value(args, automl_config, "discovery_config")
    if discovery_config:
        loop_raw = _load(discovery_config)
    if not isinstance(loop_raw, dict):
        raise CLIError("discovery loop configuration must be an object")
    policy = _config_value(args, automl_config, "policy")
    if policy:
        loop_raw = {**loop_raw, "execution_policy": policy}
    return DiscoveryLoopConfig.from_dict(loop_raw)


def _budget_envelope(value: Any, *, source: str) -> BudgetEnvelope:
    if isinstance(value, dict) and set(value) == {"global_compute_budget"}:
        value = value["global_compute_budget"]
    if not isinstance(value, dict):
        raise CLIError(f"{source} must contain a budget object")
    return BudgetEnvelope.from_dict(value)


def _approved_budget(
    args,
    automl_config: dict[str, Any],
    problem_raw: dict[str, Any],
) -> BudgetEnvelope | None:
    supplied = _config_value(args, automl_config, "budget")
    if supplied is not None:
        raw = supplied if isinstance(supplied, dict) else _load(supplied)
        return _budget_envelope(raw, source="approved budget")
    inline = automl_config.get("global_compute_budget")
    if inline is not None:
        return _budget_envelope(inline, source="automl.global_compute_budget")
    explicit = problem_raw.get("explicit_configuration")
    if isinstance(explicit, dict) and explicit.get("global_compute_budget") is not None:
        return _budget_envelope(
            explicit["global_compute_budget"],
            source="explicit_configuration.global_compute_budget",
        )
    return None


def _problem_compilation_estimate(
    manager: BudgetManager,
    loop: DiscoveryLoopConfig,
    engine: ResearchEngine,
) -> dict[str, float]:
    general = dict(loop.phase_estimates.get("llm_research", {}))
    dedicated = dict(loop.phase_estimates.get("problem_compilation", {}))
    unknown = sorted(set(dedicated) - set(manager.dimensions))
    if unknown:
        raise CLIError(
            "problem_compilation phase estimate uses unapproved budget dimensions: "
            f"{unknown}"
        )
    configured = {**general, **dedicated}
    attempts = engine.maximum_response_attempts
    estimate: dict[str, float] = {}
    for dimension in manager.dimensions:
        if dimension == "llm_calls":
            configured_calls = configured.get(dimension, 1.0)
            if not math.isclose(float(configured_calls), 1.0):
                raise CLIError(
                    "problem compilation performs one logical LLM call; its "
                    "per-attempt llm_calls estimate must be 1"
                )
            estimate[dimension] = float(attempts)
        elif dimension in configured:
            estimate[dimension] = float(configured[dimension]) * attempts
        elif dimension in ResourceProfile.__dataclass_fields__:
            estimate[dimension] = 0.0
        else:
            raise CLIError(
                "natural-language problem compilation has no fail-closed estimate for "
                f"budget dimension {dimension!r}; set "
                "discovery.phase_estimates.problem_compilation"
            )
    return estimate


def _problem_compilation_actual(
    engine: ResearchEngine,
    estimate: Mapping[str, float],
    audit_start: int,
) -> dict[str, float]:
    """Reconcile one compiler call from its immutable prompt audit."""
    audits = engine.audit_records[audit_start:]
    actual = {
        name: (float(value) if audits else 0.0)
        for name, value in estimate.items()
    }
    if "llm_calls" in actual:
        actual["llm_calls"] = float(len(audits))
    if "llm_tokens" in actual:
        measured = engine.audited_token_usage(audits)
        actual["llm_tokens"] = (
            float(estimate["llm_tokens"])
            if measured is None
            else float(measured)
        )
    return actual


def _atomic_json(path: Path, payload: Any) -> None:
    atomic_write_text(
        path,
        json.dumps(json.loads(canonical_json(payload)), indent=2, sort_keys=True) + "\n",
    )


def _execution_backend_config(
    args,
    automl_config: dict[str, Any],
    *,
    adapter: CommandTrainerAdapter,
    problem: ProblemSpec,
    workspace: str | Path,
    loop: DiscoveryLoopConfig,
    resume_requested: bool,
    require_explicit_timeout: bool = False,
) -> _DiscoveryCLIExecution:
    """Resolve only operator-authored backend configuration and build it safely."""
    raw = automl_config.get("execution_backend", {})
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise CLIError("automl.execution_backend must be an object")
    unknown = sorted(set(raw) - {"platform", "provider", "options"})
    if unknown:
        raise CLIError(
            "unknown automl.execution_backend field(s): " + ", ".join(unknown)
        )

    platform = getattr(args, "platform", None)
    if platform is None:
        platform = raw.get("platform", automl_config.get("platform"))
    platform = "local" if platform is None else platform
    if not isinstance(platform, str):
        raise CLIError("Discovery execution platform must be a string")

    provider_name = getattr(args, "execution_provider", None)
    if provider_name is None:
        provider_name = raw.get("provider", automl_config.get("execution_provider"))
    normalized_platform = platform.strip().casefold()
    if provider_name is None:
        provider_name = (
            "local-command"
            if normalized_platform in {"local", "local-command"}
            else normalized_platform
        )
    if not isinstance(provider_name, str):
        raise CLIError("Discovery execution provider must be a string")

    options_value = getattr(args, "execution_options", None)
    if options_value is None:
        options_value = raw.get("options", automl_config.get("execution_options", {}))
    if isinstance(options_value, (str, Path)):
        options_value = _load(options_value)
        if isinstance(options_value, dict) and set(options_value) == {
            "execution_backend_options"
        }:
            options_value = options_value["execution_backend_options"]
    if not isinstance(options_value, dict):
        raise CLIError("Discovery execution backend options must be an object")

    if require_explicit_timeout and "trial_timeout_seconds" not in automl_config:
        raise CLIError(
            "Discovery execute requires operator-authored "
            "automl.trial_timeout_seconds; the bound covers train and evaluation "
            "within each logical attempt"
        )
    timeout = automl_config.get("trial_timeout_seconds", 3600)
    request = ExecutionBackendRequest(
        platform=platform,
        workspace_root=Path(workspace),
        adapter=adapter,
        problem=problem,
        seed=loop.deterministic_seed,
        timeout_seconds=timeout,
        options=options_value,
        resume=resume_requested,
    )
    components = build_execution_backend(
        request,
        provider_name=provider_name,
        # The persisted workspace binding must be authenticated before a
        # scheduler is even reconciled. _run performs that ordered sequence.
        reconcile_on_resume=False,
    )
    manifest = execution_backend_manifest(
        request, components, provider_name=provider_name
    )
    return _DiscoveryCLIExecution(
        workspace=Path(workspace).expanduser().resolve(),
        components=components,
        manifest=manifest,
        resume_requested=resume_requested,
        operational_compute_envelope=(
            request.platform == "slurm"
            and request.options.get("termination_policy") == {
                "mode": "operational", "acknowledge_unbounded_scheduler_tail": True,
            }
        ),
    )


def _load_execution_backend_manifest(path: Path) -> ExecutionBackendManifest:
    """Load and authenticate a canonical workspace backend manifest."""
    if path.is_symlink():
        raise CLIError("execution backend manifest must not be a symlink")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {"manifest", "manifest_hash"}:
        raise CLIError("execution backend manifest has an invalid schema")
    manifest = ExecutionBackendManifest.from_dict(raw["manifest"])
    if raw["manifest_hash"] != manifest.manifest_hash:
        raise CLIError("execution backend manifest hash is invalid")
    return manifest


def _bind_execution_backend(
    execution: _DiscoveryCLIExecution,
) -> Path:
    """Persist a first-run backend identity or verify it before resume."""
    path = execution.workspace / "controller-state" / "execution-backend.json"
    if path.is_file():
        persisted = _load_execution_backend_manifest(path)
        if persisted.to_dict() != execution.manifest.to_dict():
            raise CLIError(
                "execution backend identity/options differ from the workspace manifest"
            )
        return path
    if path.exists() or path.is_symlink():
        raise CLIError("execution backend manifest path is not a regular file")
    if execution.resume_requested:
        raise CLIError("cannot resume without an authenticated execution backend manifest")
    _atomic_json(path, execution.manifest.public_record())
    return path


def _authenticate_existing_execution_backend(
    execution: _DiscoveryCLIExecution,
    *,
    require_existing: bool = True,
) -> Path | None:
    """Read and compare an existing backend binding without mutating it."""
    path = execution.workspace / "controller-state" / "execution-backend.json"
    if path.is_file():
        persisted = _load_execution_backend_manifest(path)
        if persisted.to_dict() != execution.manifest.to_dict():
            raise CLIError(
                "execution backend identity/options differ from the workspace manifest"
            )
        return path
    if path.exists() or path.is_symlink():
        raise CLIError("execution backend manifest path is not a regular file")
    if require_existing:
        raise CLIError("cannot resume without an authenticated execution backend manifest")
    return None


def _reconcile_scheduler_backend(
    execution: _DiscoveryCLIExecution,
) -> Mapping[str, Any] | None:
    """Persist scheduler reconciliation proof before controller resume."""
    if not execution.resume_requested or not execution.components.scheduler_managed:
        return None
    receipt = reconcile_execution_backend(execution.components)
    payload = {
        "backend_manifest_hash": execution.manifest.manifest_hash,
        "receipt": receipt.to_dict(),
        "receipt_hash": receipt.canonical_fingerprint,
    }
    path = (
        execution.workspace
        / "controller-state"
        / "execution-reconciliations"
        / f"{receipt.reconciliation_id}.json"
    )
    if path.is_file():
        current = json.loads(path.read_text(encoding="utf-8"))
        if canonical_json(current) != canonical_json(payload):
            raise CLIError(
                "scheduler reused a reconciliation ID for different durable state"
            )
    elif path.exists() or path.is_symlink():
        raise CLIError("scheduler reconciliation receipt path is not a regular file")
    else:
        _atomic_json(path, payload)
    return payload


@contextmanager
def _problem_compilation_lock(path: Path):
    """Serialize compiler calls without treating a stale file as a live lock."""
    ensure_directory_nofollow(path.parent)
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError as exc:
        raise CLIError(f"cannot open problem compilation lock: {exc}") from exc
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CLIError(
                "problem compilation for these inputs is already active; retry later"
            ) from exc
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


@contextmanager
def _export_lock(path: Path):
    """Serialize atomic no-clobber exports while permitting crash-safe retry."""
    ensure_directory_nofollow(path.parent)
    flags = os.O_RDWR | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError as exc:
        raise CLIError(f"cannot open recipe export lock: {exc}") from exc
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CLIError("recipe destination is already being exported") from exc
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def _restore_cli_budget(
    workspace: Path, envelope: BudgetEnvelope, *, problem_id: str | None = None,
) -> BudgetManager:
    path = workspace / "controller-state" / "budget.json"
    if path.is_symlink():
        raise CLIError("budget snapshot must not be a symlink")
    snapshot = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    if problem_id is not None and (workspace / "discovery.sqlite3").is_file():
        from .discovery import compute_allowance, job_allowance, recipe_execution
        store = DiscoveryStore(workspace / "discovery.sqlite3")
        recipe_policy = recipe_execution.resolve_policy(store, problem_id, None)
        job_policy = job_allowance.resolve_policy(store, problem_id, None)
        compute_policy = compute_allowance.resolve_policy(store, problem_id, None)
        snapshot = store.get_latest_budget_snapshot(problem_id) or snapshot
        if recipe_policy is not None or job_policy is not None or compute_policy is not None:
            if snapshot is None:
                raise CLIError("operational allowance has no persisted budget")
            return compute_allowance.restore_budget(
                envelope, snapshot, recipe_policy,
                store.get_artifact(problem_id, "recipe_execution_policy", "operator"),
                job_policy, store.get_artifact(problem_id, "job_allowance_policy", "operator"),
                compute_policy, store.get_artifact(problem_id, "compute_allowance_policy", "operator"),
            )
    return BudgetManager.from_snapshot(envelope, snapshot) if snapshot is not None else BudgetManager(envelope)


def _persist_cli_budget(workspace: Path, manager: BudgetManager) -> None:
    _atomic_json(workspace / "controller-state" / "budget.json", manager.snapshot())


def _load_compiled_problem_artifact(
    path: Path,
    *,
    input_hash: str,
    allocation_prefix: str,
    envelope: BudgetEnvelope,
) -> tuple[ProblemSpec, str]:
    if path.is_symlink():
        raise CLIError("compiled problem artifact must not be a symlink")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise CLIError("compiled problem artifact must be an object")
    expected_fields = {
        "version",
        "input_hash",
        "allocation_id",
        "budget_envelope_fingerprint",
        "compiled_at",
        "problem_fingerprint",
        "problem_spec",
        "content_hash",
    }
    if set(raw) != expected_fields:
        raise CLIError("compiled problem artifact has an invalid schema")
    content_hash = raw.pop("content_hash")
    if not isinstance(content_hash, str) or canonical_hash(raw) != content_hash:
        raise CLIError("compiled problem artifact content hash is invalid")
    if raw["version"] != 1 or raw["input_hash"] != input_hash:
        raise CLIError("compiled problem artifact belongs to different inputs")
    allocation_id = raw["allocation_id"]
    if not isinstance(allocation_id, str) or not (
        allocation_id == allocation_prefix
        or allocation_id.startswith(allocation_prefix + "-retry-")
    ):
        raise CLIError("compiled problem artifact has an invalid allocation identity")
    if raw["budget_envelope_fingerprint"] != envelope.canonical_fingerprint:
        raise CLIError("compiled problem artifact belongs to a different approved budget")
    problem = ProblemSpec.from_dict(raw["problem_spec"])
    if raw["problem_fingerprint"] != problem.canonical_fingerprint:
        raise CLIError("compiled problem artifact fingerprint is invalid")
    return problem, allocation_id


def _validate_artifact_allocation(
    workspace: Path,
    manager: BudgetManager,
    allocation_id: str,
    *,
    input_hash: str,
) -> None:
    try:
        allocation = manager.get(allocation_id)
    except KeyError:
        raise CLIError(
            "compiled problem artifact has no matching budget allocation"
        ) from None
    if allocation.category_path != "llm_research/problem_compilation":
        raise CLIError("problem compilation allocation has an invalid category")
    if allocation.metadata.get("input_hash") != input_hash:
        raise CLIError("compiled problem budget allocation belongs to different inputs")
    if allocation.outcome is None:
        manager.settle(
            allocation_id,
            allocation.estimate,
            outcome=BudgetState.COMPLETED,
            reason="reconciled immutable compiled-problem artifact",
        )
        _persist_cli_budget(workspace, manager)
    elif allocation.outcome != BudgetState.COMPLETED:
        raise CLIError("compiled problem artifact has a failed budget allocation")


def _next_compilation_allocation(
    workspace: Path,
    manager: BudgetManager,
    allocation_prefix: str,
    *,
    input_hash: str,
    allow_retry: bool,
) -> str:
    matches = [
        item for item in manager.allocations()
        if item.allocation_id == allocation_prefix
        or item.allocation_id.startswith(allocation_prefix + "-retry-")
    ]
    for allocation in matches:
        if allocation.category_path != "llm_research/problem_compilation":
            raise CLIError("problem compilation allocation has an invalid category")
        if allocation.metadata.get("input_hash") != input_hash:
            raise CLIError("problem compilation budget allocation belongs to different inputs")
        if allocation.outcome is None:
            if allocation.accounting_state != BudgetState.RESERVED:
                raise CLIError("interrupted problem compilation has invalid budget state")
            manager.settle(
                allocation.allocation_id,
                allocation.estimate,
                outcome=BudgetState.FAILED,
                reason="interrupted problem compilation had no immutable result",
            )
            _persist_cli_budget(workspace, manager)
    if not matches:
        return allocation_prefix
    if not allow_retry:
        raise CLIError(
            "problem compilation was already attempted for these inputs but has no valid "
            "artifact; use resume or --resume for an explicitly budgeted retry"
        )
    return f"{allocation_prefix}-retry-{len(matches)}"


def _compile_natural_problem(
    raw: dict[str, Any],
    engine: ResearchEngine,
    evidence: tuple[EvidenceRecord, ...],
    adapter: CommandTrainerAdapter,
    workspace_value: str | Path,
    envelope: BudgetEnvelope,
    loop: DiscoveryLoopConfig,
    *,
    allow_retry: bool,
    redaction_tokens: tuple[str, ...] = (),
    authoritative_base_override: bool = False,
) -> tuple[ProblemSpec, BudgetManager]:
    unknown = sorted(set(raw) - {"problem_statement", "explicit_configuration"})
    if unknown:
        raise CLIError(f"unknown natural problem input fields: {unknown}")
    explicit = raw.get("explicit_configuration", {})
    if not isinstance(explicit, dict):
        raise CLIError("explicit_configuration must be an object")
    # Validate every supplied ProblemSpec field before reserving budget or
    # invoking provider transport. Missing top-level facts remain the compiler's
    # job, while malformed typed subcontracts fail without transport side effects.
    explicit = dict(validate_explicit_problem_configuration({
        **explicit,
        # A separately supplied/validated envelope supersedes a stale inline
        # value before validation as well as before prompt construction.
        "global_compute_budget": envelope.to_dict(),
    }))
    statement = raw.get("problem_statement")
    if not isinstance(statement, str) or not statement.strip():
        raise CLIError("problem_statement must be a non-empty string")
    workspace = Path(workspace_value).expanduser().resolve()
    input_payload = {
        "raw_problem": raw,
        "evidence": [
            {"record_id": item.record_id, "content_hash": item.content_hash}
            for item in evidence
        ],
        "adapter_fingerprint": adapter.spec.canonical_fingerprint,
        "budget_envelope_fingerprint": envelope.canonical_fingerprint,
    }
    input_hash = canonical_hash(input_payload)
    allocation_prefix = f"problem-compilation-{input_hash[:20]}"
    artifact = (
        workspace / "controller-state" / "problem-compilation" / f"{input_hash}.json"
    )
    if artifact.is_file():
        problem, allocation_id = _load_compiled_problem_artifact(
            artifact,
            input_hash=input_hash,
            allocation_prefix=allocation_prefix,
            envelope=envelope,
        )
        manager = _restore_cli_budget(workspace, envelope, problem_id=problem.problem_id)
        _validate_artifact_allocation(
            workspace,
            manager,
            allocation_id,
            input_hash=input_hash,
        )
        return problem, manager
    lock_path = artifact.with_suffix(".lock")
    with _problem_compilation_lock(lock_path):
        # Re-read both durable objects after acquiring the lock: another
        # process may have completed between the optimistic check and lock.
        if artifact.is_file():
            problem, allocation_id = _load_compiled_problem_artifact(
                artifact,
                input_hash=input_hash,
                allocation_prefix=allocation_prefix,
                envelope=envelope,
            )
            manager = _restore_cli_budget(workspace, envelope, problem_id=problem.problem_id)
            _validate_artifact_allocation(
                workspace,
                manager,
                allocation_id,
                input_hash=input_hash,
            )
            return problem, manager
        manager = _restore_cli_budget(workspace, envelope)
        estimate = _problem_compilation_estimate(manager, loop, engine)
        allocation_id = _next_compilation_allocation(
            workspace,
            manager,
            allocation_prefix,
            input_hash=input_hash,
            allow_retry=allow_retry,
        )
        manager.propose(
            allocation_id,
            "llm_research/problem_compilation",
            estimate,
            metadata={
                "input_hash": input_hash,
                "research_role": "problem_compiler",
                "llm_call_count": engine.maximum_response_attempts,
            },
        )
        manager.reserve(allocation_id)
        manager.submit(allocation_id)
        manager.mark_running(allocation_id)
        _persist_cli_budget(workspace, manager)
        audit_start = len(engine.audit_records)
        try:
            compiler_explicit = explicit
            compiler_statement, prompt_explicit = _problem_compiler_projection(
                statement, compiler_explicit, redaction_tokens=redaction_tokens
            )
            token_limit = (
                int(math.floor(estimate["llm_tokens"]))
                if "llm_tokens" in estimate
                else None
            )
            with engine.enforce_token_budget(token_limit):
                problem = engine.compile_problem(
                    compiler_statement,
                    prompt_explicit,
                    evidence=evidence,
                )
            problem = restore_redacted_explicit_problem_configuration(
                problem,
                compiler_explicit,
                prompt_explicit,
            )
            _validate_raw_problem_adapter_identity(
                problem.to_dict(),
                adapter,
                authoritative_base_override=authoritative_base_override,
            )
        except Exception:
            actual = _problem_compilation_actual(engine, estimate, audit_start)
            if any(
                actual[name] > reserved
                for name, reserved in estimate.items()
            ):
                _atomic_json(
                    artifact.with_suffix(".budget-overrun.json"),
                    {
                        "allocation_id": allocation_id,
                        "approved_reservation": estimate,
                        "measured_actual": actual,
                        "outcome": "rejected_and_stopped",
                    },
                )
                actual = dict(estimate)
            manager.settle(
                allocation_id,
                actual,
                outcome=BudgetState.FAILED,
                reason="problem compiler call failed or returned an invalid contract",
            )
            _persist_cli_budget(workspace, manager)
            raise
        artifact_payload = {
            "version": 1,
            "input_hash": input_hash,
            "allocation_id": allocation_id,
            "budget_envelope_fingerprint": envelope.canonical_fingerprint,
            "compiled_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "problem_fingerprint": problem.canonical_fingerprint,
            "problem_spec": problem.to_dict(),
        }
        artifact_payload["content_hash"] = canonical_hash(artifact_payload)
        _atomic_json(artifact, artifact_payload)
        manager.settle(
            allocation_id,
            _problem_compilation_actual(engine, estimate, audit_start),
            outcome=BudgetState.COMPLETED,
            reason="immutable compiled-problem artifact persisted",
        )
        _persist_cli_budget(workspace, manager)
        return problem, manager


def _include_problem_compilation_budget(
    plan: dict[str, Any],
    manager: BudgetManager,
) -> None:
    allocations = [
        item for item in manager.allocations()
        if item.category_path == "llm_research/problem_compilation"
    ]
    if not allocations:
        return
    plan["problem_compilation_budget"] = [
        {
            "allocation_id": item.allocation_id,
            "estimate": dict(item.estimate),
            "actual": dict(item.actual),
            "state": item.state.value,
            "accounting_state": item.accounting_state.value,
            "outcome": item.outcome.value if item.outcome else None,
        }
        for item in allocations
    ]
    committed = {name: 0.0 for name in manager.dimensions}
    for item in allocations:
        values = item.estimate if item.outcome is None else item.actual
        for name in committed:
            committed[name] += values[name]
    envelope = plan.get("maximum_resource_envelope")
    if not isinstance(envelope, dict):
        return
    worst_case = envelope.get("worst_case")
    limits = envelope.get("limits")
    if not isinstance(worst_case, dict) or not isinstance(limits, dict):
        return
    scenario = envelope.get("base_profile_scenario")
    if isinstance(scenario, dict):
        for name, value in committed.items():
            if name in scenario:
                scenario[name] = float(scenario[name]) + value
    envelope["already_committed_problem_compilation"] = committed
    comparison = scenario if isinstance(scenario, dict) else worst_case
    envelope["would_exceed"] = {
        name: float(comparison[name]) > float(limit)
        for name, limit in limits.items()
    }


def _feasibility_gate_runner(
    args,
    automl_config: dict[str, Any],
    problem: ProblemSpec,
    adapter: CommandTrainerAdapter,
    *,
    command_executor=None,
) -> FeasibilityGateRunner:
    """Compile operator-authored gate policy separately from LLM artifacts."""
    raw = automl_config.get("feasibility_gates", {})
    gate_config_path = _config_value(args, automl_config, "gate_config")
    if gate_config_path:
        raw = _load(gate_config_path)
        if isinstance(raw, dict) and set(raw) == {"feasibility_gates"}:
            raw = raw["feasibility_gates"]
    config = FeasibilityGateConfig.from_dict(raw)
    dependency_checker = (
        ConfiguredDependencyChecker(config.dependency_check, config.policy)
        if config.dependency_check is not None
        else None
    )
    return FeasibilityGateRunner(
        problem,
        adapter,
        policy=config.policy,
        command_executor=command_executor,
        dependency_checker=dependency_checker,
    )


def _blocked_discovery_plan(
    problem: ProblemSpec,
    adapter: CommandTrainerAdapter,
    evidence: tuple[EvidenceRecord, ...],
    loop: DiscoveryLoopConfig,
    blockers: tuple[str, ...],
    execution_manifest: ExecutionBackendManifest,
) -> dict[str, Any]:
    """Return the complete no-job plan shape even when execution is blocked."""
    try:
        objective_policy = dict(loop.resolved_objective_policy(problem))
    except DiscoveryControllerError:
        # An unresolved primary metric is already an explicit execution
        # blocker.  Preserve the operator-authored policy without inventing
        # metric semantics so the blocked plan remains inspectable.
        if problem.primary_metric is not None:
            raise
        objective_policy = {
            "kind": loop.objective_policy.value,
            **({"portfolio_selection": dict(loop.resolved_portfolio_selection())}
               if loop.portfolio_selection is not None else {}),
            "objective_metrics": "unresolved",
            "scalar_weights": dict(loop.scalar_objective_weights),
            "constraints": dict(loop.objective_constraints),
            "lexicographic_metric_names": list(
                loop.lexicographic_metric_names
            ),
            "minimum_improvement": float(loop.minimum_improvement),
        }
    roles = (
        "problem_compiler", "baseline_diagnostician", "data_and_label_diagnostician",
        "metric_and_loss_diagnostician", "model_and_architecture_researcher",
        "optimization_researcher", "task_specialist_researcher",
        "literature_and_evidence_researcher", "systems_and_deployment_researcher",
        "exploratory_researcher",
        "scientific_critic", "implementation_planner", "experiment_result_analyst",
        "next_generation_synthesizer",
    )
    dag = {
        f"generation-{generation}:candidate-{index}": ()
        for generation in range(loop.max_generations)
        for index in range(loop.proposals_per_generation)
    }
    dag.update({
        f"composition:candidate-{index}": ("promoted-parent-a", "promoted-parent-b")
        for index in range(loop.max_compositions)
    })
    budget = problem.global_compute_budget
    limits = (
        {item.name: float(item.limit) for item in budget.limits}
        if budget is not None else {}
    )
    return {
        "problem_fingerprint": problem.canonical_fingerprint,
        "adapter_fingerprint": adapter.spec.canonical_fingerprint,
        "compiled_problem_spec": problem.to_dict(),
        "unresolved_facts": [item.to_dict() for item in problem.unresolved_facts],
        "execution_blockers": blockers,
        "evidence_sources": [item.provenance.to_dict() for item in evidence],
        "research_roles": roles,
        "inner_optimizer": loop.inner_optimizer,
        "optimizer_race": list(loop.optimizer_race),
        "objective_policy": objective_policy,
        "candidate_budget_allocation": {
            "max_generations": loop.max_generations,
            "proposals_per_generation": loop.proposals_per_generation,
            "micro_hpo_trials_per_viable_recipe": loop.micro_hpo_trials,
            "full_hpo_trials_per_promoted_recipe": loop.full_hpo_trials,
            "full_hpo_seed_from_screening": loop.full_hpo_seed_from_screening,
            "screening_initialization_algorithms": ["bayesian", "bfbo"],
            "max_promoted_recipes": loop.max_portfolio_size,
            "max_compositions": loop.max_compositions,
            "generation_shares": loop.generation_allocation.to_dict(),
            "phase_estimates": {
                phase: dict(values) for phase, values in loop.phase_estimates.items()
            },
            "confirmation_enabled": loop.confirmation_enabled,
            "final_evaluation_enabled": loop.final_evaluation_enabled,
        },
        "expected_recipe_dag": dag,
        "maximum_resource_envelope": {
            "limits": limits,
            "category_limits": (
                {
                    path: dict(values)
                    for path, values in budget.category_limits.items()
                }
                if budget is not None else {}
            ),
            "worst_case": dict(limits),
            "base_profile_scenario": None,
            "would_exceed": {name: False for name in limits},
            "unresolved_until_contract_complete": True,
            "unresolved_candidate_resource_deltas": True,
            "max_jobs": budget.max_jobs if budget is not None else None,
            "max_concurrency": budget.max_concurrency if budget is not None else None,
        },
        "execution_backend": dict(execution_manifest.public_record()),
        "training_jobs_submitted": 0,
    }


def _discovery_context(
    args,
    *,
    prepare_execution: bool = False,
    source_preflight: tuple[CommandTrainerAdapter, Path] | None = None,
) -> tuple[
    DiscoveryController | None,
    ProblemSpec,
    dict[str, Any] | _DiscoveryCLIExecution,
]:
    evidence_retry_policy = (
        EvidenceRetryPolicy.from_dict(_load(args.evidence_retry_policy))
        if getattr(args, "evidence_retry_policy", None) else None
    )
    from .discovery.recipe_execution import RecipeExecutionPolicy
    from .discovery.slurm_node_failure import policy as node_failure_policy
    node_failure_recovery = (node_failure_policy(_load(args.node_failure_recovery_policy))
                             if getattr(args, "node_failure_recovery_policy", None) else None)
    recipe_execution_policy = (
        RecipeExecutionPolicy.from_dict(_load(args.recipe_execution_policy))
        if getattr(args, "recipe_execution_policy", None) else None
    )
    from .discovery.job_allowance import JobAllowancePolicy
    job_allowance_policy = (
        JobAllowancePolicy.from_dict(_load(args.job_allowance_policy))
        if getattr(args, "job_allowance_policy", None) else None
    )
    from .discovery.compute_allowance import ComputeAllowancePolicy
    compute_allowance_policy = (
        ComputeAllowancePolicy.from_dict(_load(args.compute_allowance_policy))
        if getattr(args, "compute_allowance_policy", None) else None
    )
    from .discovery.execution_revision import ExecutionRevisionPolicy
    execution_revision_policy = (
        ExecutionRevisionPolicy.from_dict(_load(args.execution_revision_policy))
        if getattr(args, "execution_revision_policy", None) else None
    )
    from .discovery.confirmation_retry import ConfirmationRetryPolicy
    confirmation_retry_policy = (
        ConfirmationRetryPolicy.from_dict(_load(args.confirmation_retry_policy))
        if getattr(args, "confirmation_retry_policy", None) else None
    )
    from .discovery.evaluation_config_repair import EvaluationConfigRepairPolicy
    evaluation_config_repairs = tuple(EvaluationConfigRepairPolicy.from_dict(_load(path))
                                      for path in (getattr(args, "evaluation_config_repair", None) or ()))
    if evaluation_config_repairs and not _resume_requested(args):
        raise CLIError("evaluation configuration repair requires explicit resume of an existing campaign")
    if execution_revision_policy is not None and prepare_execution and not _resume_requested(args):
        raise CLIError("an execution revision requires explicit resume of the existing campaign")
    root_config = _load(args.config) if args.config else {}
    if root_config is None:
        root_config = {}
    automl_config = root_config.get("automl", root_config)
    automl_config = _validate_automl_config(automl_config, mode="discovery")
    problem_path = _config_value(args, automl_config, "problem")
    adapter_path = _config_value(args, automl_config, "trainer_adapter")
    workspace = _config_value(args, automl_config, "workspace")
    if not problem_path or not adapter_path or not workspace:
        raise CLIError("discovery requires --problem, --trainer-adapter, and --workspace")
    configured_adapter = _adapter_with_base_config(
        adapter_path, _config_value(args, automl_config, "base_config")
    )
    if source_preflight is None:
        adapter = configured_adapter
        # The pinned source and destination must be authenticated before any
        # problem/evidence/source inspection, provider construction, budget
        # reservation, or durable workspace mutation on plan, execute, resume,
        # and replay paths.
        adapter.verify_source_revision()
        workspace = validate_discovery_workspace(
            workspace,
            adapter=adapter,
            problem=None,
        )
    else:
        adapter, trusted_workspace = source_preflight
        if (
            configured_adapter.spec.canonical_fingerprint
            != adapter.spec.canonical_fingerprint
            or configured_adapter.source_root != adapter.source_root
            or Path(workspace).expanduser().resolve() != trusted_workspace
        ):
            raise CLIError(
                "Discovery source/workspace inputs changed after authentication"
            )
        workspace = trusted_workspace
    _require_discovery_search_authority(adapter, problem_path)
    problem_raw = _load(problem_path)
    if not isinstance(problem_raw, dict):
        raise CLIError("problem file must contain an object")
    base_config_override = _config_value(args, automl_config, "base_config")
    _validate_raw_problem_adapter_identity(
        problem_raw,
        adapter,
        authoritative_base_override=bool(base_config_override),
    )
    loop = _discovery_loop_config(args, automl_config)
    approved_budget = _approved_budget(args, automl_config, problem_raw)
    declared_test_tokens = declared_holdout_tokens(problem_raw)
    initial_redaction_tokens = _final_artifact_redaction_tokens(problem_raw, adapter)
    raw_holdout_measurement = find_declared_holdout_measurement(
        problem_raw,
        tuple(dict.fromkeys((*declared_test_tokens, *initial_redaction_tokens))),
    )
    if raw_holdout_measurement is not None:
        raise CLIError(
            "problem input contains a measurement tied to an explicitly "
            "declared final-only split at "
            f"{raw_holdout_measurement}; no research call was made"
        )
    static_projection = _configured_static_evidence_projection(automl_config)
    provider = _research_provider(args, automl_config)
    evidence_providers = _configured_evidence_providers(args, automl_config)
    hypothesis_limit = _research_loop_rounds(
        automl_config, "hypotheses_per_role", 8, default=3,
    )
    if hypothesis_limit == 0:
        raise CLIError("Discovery research.hypotheses_per_role must be an integer from one to eight")
    engine = ResearchEngine(
        provider,
        hypotheses_per_role=hypothesis_limit,
        static_evidence_projection=static_projection,
        evidence_providers=evidence_providers,
        validation_retries=_research_validation_retries(
            automl_config, provider
        ),
        replenishment_rounds=_research_loop_rounds(automl_config, "replenishment_rounds", 3),
        evidence_followup_rounds=_research_loop_rounds(
            automl_config, "evidence_followup_rounds", 2,
            default=1 if evidence_providers else 0,
        ),
        dynamic_evidence_kinds=_configured_dynamic_evidence_kinds(automl_config),
        exploration_floor_fraction=_research_fraction(automl_config, "exploration_floor_fraction", 0.25),
        exploration_cap_fraction=_research_fraction(automl_config, "exploration_cap_fraction", 0.5),
    )
    if isinstance(provider, MailboxResearchProvider):
        # A retried request can then tell the answering agent what to correct.
        provider.validation_error_source = (
            lambda: engine.audit_records[-1].validation_error if engine.audit_records else None
        )
    user_docs = list(_config_value(args, automl_config, "user_document", []) or [])
    initial_evidence = _automatic_evidence(
        adapter, None,
        user_evidence_paths=user_docs,
        repository_license=_config_value(args, automl_config, "repository_license"),
        declared_test_tokens=declared_test_tokens,
        redaction_tokens=initial_redaction_tokens,
    )
    supplied_paths = list(_config_value(args, automl_config, "evidence", []) or [])
    supplied_records = _load_supplied_evidence(supplied_paths)
    safe_supplied: list[EvidenceRecord] = []
    normalized_declared_tokens = tuple(
        token.casefold()
        for token in tuple(dict.fromkeys((
            *declared_test_tokens,
            *initial_redaction_tokens,
        )))
    )
    for record in supplied_records:
        serialized = canonical_json(record.to_dict()).casefold()
        location = find_declared_holdout_measurement(
            record.to_dict(),
            tuple(dict.fromkeys((*declared_test_tokens, *initial_redaction_tokens))),
        )
        if location is not None:
            raise CLIError(
                f"supplied evidence record {record.record_id!r} contains a "
                f"measurement tied to an explicitly declared final-only split "
                f"at {location}; no research call was made"
            )
        if normalized_declared_tokens and any(
            token in serialized for token in normalized_declared_tokens
        ):
            continue
        safe_supplied.append(record)
    supplied = tuple(safe_supplied)
    compiler_evidence = (*initial_evidence, *supplied)
    compilation_budget: BudgetManager | None = None
    if "problem_statement" in problem_raw:
        if approved_budget is None:
            raise CLIError(
                "natural-language problem compilation requires a user-approved budget "
                "from --budget, automl.global_compute_budget, or "
                "explicit_configuration.global_compute_budget"
            )
        problem, compilation_budget = _compile_natural_problem(
            problem_raw,
            engine,
            compiler_evidence,
            adapter,
            workspace,
            approved_budget,
            loop,
            allow_retry=_resume_requested(args),
            redaction_tokens=initial_redaction_tokens,
            authoritative_base_override=bool(base_config_override),
        )
    else:
        problem = _compile_problem(problem_raw, engine, compiler_evidence)
    if base_config_override:
        # An explicit operator CLI/config override is authoritative for both
        # sides of the contract; never leave the compiled ProblemSpec naming
        # the superseded file.
        problem = replace(problem, base_configuration=adapter.spec.base_config)
    _validate_raw_problem_adapter_identity(problem.to_dict(), adapter)
    try:
        validate_base_configuration_identity(
            problem.base_configuration,
            adapter,
            path="problem.base_configuration",
        )
    except AdapterError as exc:
        raise CLIError(str(exc)) from exc
    adapter_train = tuple(adapter.spec.train_command.argv)
    adapter_evaluate = tuple(adapter.spec.evaluation_command.argv)
    if problem.training_command and problem.training_command != adapter_train:
        raise CLIError("problem training command disagrees with the trainer adapter")
    if problem.evaluation_command and problem.evaluation_command != adapter_evaluate:
        raise CLIError("problem evaluation command disagrees with the trainer adapter")
    problem = replace(
        problem,
        training_command=problem.training_command or adapter_train,
        evaluation_command=problem.evaluation_command or adapter_evaluate,
    )
    if approved_budget is not None:
        problem = replace(problem, global_compute_budget=approved_budget)
    static_context_blockers = []
    if not problem.execution_blockers():
        # Validate names, directions, constraints, and optimizer policy before
        # any execution backend or controller state is constructed.
        loop.resolved_objective_policy(problem)
        try:
            validate_problem_statement_evidence(problem)
        except ContextEvidenceAuthorityError as exc:
            static_context_blockers.append(str(exc))
    compiled_test_tokens = tuple(dict.fromkeys((
        *declared_test_tokens,
        *declared_holdout_tokens(problem.to_dict()),
    )))
    compiled_redaction_tokens = _final_artifact_redaction_tokens(
        problem.to_dict(), adapter
    )
    final_evidence = _automatic_evidence(
        adapter, problem,
        user_evidence_paths=user_docs,
        repository_license=_config_value(args, automl_config, "repository_license"),
        declared_test_tokens=compiled_test_tokens,
        redaction_tokens=compiled_redaction_tokens,
    )
    final_supplied: list[EvidenceRecord] = []
    normalized_compiled_tokens = tuple(
        token.casefold()
        for token in tuple(dict.fromkeys((
            *compiled_test_tokens,
            *compiled_redaction_tokens,
        )))
    )
    for record in supplied:
        raw_record = record.to_dict()
        location = find_declared_holdout_measurement(
            raw_record,
            tuple(dict.fromkeys((*compiled_test_tokens, *compiled_redaction_tokens))),
        )
        if location is not None:
            raise CLIError(
                f"supplied evidence record {record.record_id!r} contains a "
                f"measurement tied to a compiled final-only split at {location}"
            )
        serialized = canonical_json(raw_record).casefold()
        if normalized_compiled_tokens and any(
            token in serialized for token in normalized_compiled_tokens
        ):
            continue
        final_supplied.append(record)
    evidence = (*final_evidence, *final_supplied)
    resume_requested = _resume_requested(args)
    execution = _execution_backend_config(
        args,
        automl_config,
        adapter=adapter,
        problem=problem,
        workspace=workspace,
        loop=loop,
        resume_requested=resume_requested,
        require_explicit_timeout=prepare_execution,
    )
    execution = replace(
        execution,
        recorded_provider=(
            provider if isinstance(provider, RecordedResearchProvider) else None
        ),
    )
    if resume_requested and not prepare_execution:
        # A resume plan must reject a changed provider, option set, problem,
        # adapter, seed, or deadline just as execution would.  This comparison
        # is read-only; scheduler reconciliation remains execution-only.
        _authenticate_existing_execution_backend(execution, require_existing=False)
    gate_runner = _feasibility_gate_runner(
        args,
        automl_config,
        problem,
        adapter,
        command_executor=execution.components.feasibility_command_executor,
    )
    blockers = list(problem.execution_blockers())
    blockers.extend(static_context_blockers)
    if (
        execution.manifest.provider_name == "local-command"
        and shutil.which("bwrap") is None
    ):
        blockers.append(
            "local Discovery execution requires Linux Bubblewrap (bwrap)"
        )
    if blockers:
        blocked_plan = _blocked_discovery_plan(
            problem, adapter, evidence, loop, tuple(blockers), execution.manifest
        )
        if compilation_budget is not None:
            # Natural-language compilation has already consumed and durably
            # committed budget even when its typed result is not executable.
            # Report the authenticated ledger exactly as a normal dry-run does.
            _include_problem_compilation_budget(blocked_plan, compilation_budget)
        return None, problem, blocked_plan
    if prepare_execution:
        # Authenticate the immutable provider binding and reconcile durable
        # scheduler state before controller construction can open or create
        # any run-state database.
        _bind_execution_backend(execution)
        if node_failure_recovery is not None:
            _authenticate_existing_execution_backend(execution, require_existing=True)
            configure = execution.components.configure_node_failure_recovery
            if not callable(configure):
                raise CLIError("execution backend does not support explicit node-failure recovery")
            configure(node_failure_recovery)
        if getattr(args, "retire_unsubmitted", None):
            _authenticate_existing_execution_backend(execution, require_existing=True)
            retirement = execution.components.retire_unsubmitted
            if not callable(retirement):
                raise CLIError("execution backend does not support unsubmitted retirement")
            retirement(args.retire_unsubmitted, args.retirement_reason)
        if getattr(args, "recover_submissions", False):
            _authenticate_existing_execution_backend(execution, require_existing=True)
            recovery = execution.components.recover_submissions
            if not callable(recovery):
                raise CLIError("execution backend does not support explicit submission recovery")
            recovery()
        execution = replace(
            execution,
            reconciliation=_reconcile_scheduler_backend(execution),
        )
    execution_revision = None
    if execution_revision_policy is not None:
        builder = execution.components.build_execution_revision
        if not callable(builder):
            raise CLIError("this execution provider does not support operator execution revisions")
        # Building must only resolve immutable contracts. Authorization and
        # every physical execution remain under the controller's run lease.
        execution_revision = builder(execution_revision_policy)
    controller = DiscoveryController(
        problem,
        adapter,
        engine,
        workspace,
        evidence=evidence,
        config=loop,
        budget_manager=compilation_budget,
        gate_runner=gate_runner,
        trial_evaluator=execution.components.trial_evaluator,
        phase_evaluator=execution.components.phase_evaluator,
        scheduler_managed_execution=execution.components.scheduler_managed,
        scheduler_reconciliation_hash=(
            str(execution.reconciliation["receipt_hash"])
            if execution.reconciliation is not None
            else None
        ),
        scheduler_reconciliation_receipt=(
            execution.reconciliation["receipt"]
            if execution.reconciliation is not None
            else None
        ),
        evidence_retry_policy=evidence_retry_policy,
        recipe_execution_policy=recipe_execution_policy,
        job_allowance_policy=job_allowance_policy,
        compute_allowance_policy=compute_allowance_policy,
        execution_revision=execution_revision,
        evaluation_config_repairs=evaluation_config_repairs,
        confirmation_retry_policy=confirmation_retry_policy,
    )
    return controller, problem, execution


def _resume_requested(args) -> bool:
    """Return whether existing durable state may be adopted by this command."""
    return bool(
        args.command == "resume"
        or (args.command == "run" and getattr(args, "resume", False))
    )


def _require_fresh_replay_workspace(args, automl: Mapping[str, Any]) -> None:
    """Reject replay before any provider call or durable workspace mutation."""
    workspace_value = _config_value(args, dict(automl), "workspace")
    if not workspace_value:
        return
    requested = Path(workspace_value).expanduser()
    if requested.is_symlink():
        raise CLIError("replay workspace must not be a symlink")
    workspace = requested.resolve()
    if not workspace.exists():
        return
    if not workspace.is_dir():
        raise CLIError("replay workspace must be an unused directory")
    if any(workspace.iterdir()):
        raise CLIError(
            "replay requires a fresh empty workspace and never resumes existing state"
        )


def _run(args, *, force_resume: bool = False) -> int:
    root = _load(args.config) if args.config else {}
    if not isinstance(root, Mapping):
        raise CLIError("configuration must contain an object")
    automl_raw = root.get("automl", root)
    if not isinstance(automl_raw, Mapping):
        raise CLIError("automl configuration must be an object")
    configured_mode = automl_raw.get("mode")
    if configured_mode is not None and not isinstance(configured_mode, str):
        raise CLIError("automl.mode must be a string")
    mode = args.mode or configured_mode or "hpo"
    if mode not in {"hpo", "discovery"}:
        raise CLIError("automl.mode must be 'hpo' or 'discovery'")
    automl = _validate_automl_config(automl_raw, mode=mode)
    if mode == "hpo":
        if getattr(args, "evaluation_config_repair", None):
            raise CLIError("evaluation configuration repair is only available in Discovery mode")
        if getattr(args, "node_failure_recovery_policy", None):
            raise CLIError("node-failure recovery is only available in Discovery mode")
        if getattr(args, "confirmation_retry_policy", None):
            raise CLIError("confirmation retry is only available in Discovery mode")
        if getattr(args, "compute_allowance_policy", None):
            raise CLIError("compute allowance policy is only available in Discovery mode")
        if getattr(args, "job_allowance_policy", None):
            raise CLIError("job allowance policy is only available in Discovery mode")
        if getattr(args, "recipe_execution_policy", None):
            raise CLIError("recipe execution policy is only available in Discovery mode")
        if getattr(args, "evidence_retry_policy", None):
            raise CLIError("evidence retry policy is only available in Discovery mode")
        if args.command in {"resume", "replay"}:
            raise CLIError(f"{args.command} is a Discovery-mode command")
        plan_path = args.legacy_plan or (automl.get("plan") if isinstance(automl, dict) else None)
        platform = args.platform or (automl.get("platform") if isinstance(automl, dict) else None)
        if not plan_path or not platform:
            raise CLIError("HPO mode requires --legacy-plan and --platform")
        if platform not in supported_platforms():
            raise CLIError(
                f"unsupported HPO platform {platform!r}; choose one of: "
                + ", ".join(supported_platforms())
            )
        plan = _load(plan_path)
        if not isinstance(plan, Mapping):
            raise CLIError("HPO plan must contain an object")
        ready = plan.get("ready")
        if not isinstance(ready, bool):
            raise CLIError("HPO plan.ready must be a boolean")
        raw_blockers = plan.get("blocking_issues", ())
        if (
            not isinstance(raw_blockers, (list, tuple))
            or any(not isinstance(item, str) or not item.strip() for item in raw_blockers)
        ):
            raise CLIError("HPO plan.blocking_issues must be an array of non-empty strings")
        blockers = list(raw_blockers)
        if ready and blockers:
            raise CLIError(
                "HPO plan cannot be ready while blocking_issues are present"
            )
        if not ready and not blockers:
            raise CLIError(
                "an unready HPO plan must explain at least one blocking issue"
            )
        if ready:
            _validate_ready_hpo_plan_shape(plan, platform)
        if args.dry_run:
            _dump({
                "mode": "hpo",
                "legacy_plan": str(Path(plan_path).expanduser().resolve()),
                "platform": platform,
                "ready": ready,
                "blocking_issues": blockers,
                "training_jobs_submitted": 0,
            })
            return 0 if ready else 2
        run_automl_plan(plan, platform)
        return 0
    if args.command == "replay" and not _config_value(args, automl, "recorded_research"):
        raise CLIError("replay requires --recorded-research or automl.recorded_research")
    source_preflight = None
    if args.command == "replay":
        if getattr(args, "evidence_retry_policy", None):
            raise CLIError("recorded replay does not accept live evidence recovery")
        if getattr(args, "resume", False):
            raise CLIError("replay is fresh-only and cannot be combined with --resume")
        source_preflight = _authenticate_discovery_source_and_workspace(args, automl)
        # Preserve the public guarantee that malformed/unbound replay traces
        # are rejected before context construction, but only after source and
        # workspace authentication.
        _research_provider(args, automl)
        _require_fresh_replay_workspace(args, automl)
    execute = bool(
        not args.dry_run
        and (
            args.execute
            or force_resume
            or _resume_requested(args)
            or args.command == "replay"
        )
    )
    if getattr(args, "recover_submissions", False) and (
        args.command != "resume" or not args.execute or args.dry_run
    ):
        raise CLIError("submission recovery requires explicit resume --execute")
    if getattr(args, "node_failure_recovery_policy", None) and (
        args.command != "resume" or not args.execute or args.dry_run
    ):
        raise CLIError("node-failure recovery requires explicit resume --execute")
    if getattr(args, "confirmation_retry_policy", None) and (
        args.command != "resume" or not args.execute or args.dry_run
    ):
        raise CLIError("confirmation retry requires explicit resume --execute")
    if getattr(args, "retire_unsubmitted", None) and (
        args.command != "resume" or not args.execute or args.dry_run
        or not getattr(args, "retirement_reason", None)
    ):
        raise CLIError("retirement requires resume --execute and an explicit --retirement-reason")
    planning_workspace: tempfile.TemporaryDirectory[str] | None = None
    context_args = args
    context_source_preflight = source_preflight
    if args.command == "replay" and not execute:
        # Replay execution is fresh-only.  DiscoveryController construction
        # initializes its SQLite store, so planning against the configured
        # workspace would make the subsequent real replay reject that workspace
        # as non-empty.  Build the same plan in an ephemeral workspace instead.
        # The lifetime intentionally spans context construction and plan
        # serialization; the matching ``finally`` below closes it on every
        # return and exception path.
        planning_workspace = tempfile.TemporaryDirectory(  # pylint: disable=consider-using-with
            prefix="tao-automl-replay-plan-"
        )
        context_args = argparse.Namespace(**vars(args))
        context_args.workspace = planning_workspace.name
        if source_preflight is not None:
            preflight_adapter, _ = source_preflight
            context_source_preflight = (
                preflight_adapter,
                validate_discovery_workspace(
                    planning_workspace.name,
                    adapter=preflight_adapter,
                    problem=None,
                ),
            )
    try:
        controller, problem, partial = _discovery_context(
            context_args,
            prepare_execution=execute,
            source_preflight=context_source_preflight,
        )
        if controller is None:
            _dump(partial)
            return 2
        if not isinstance(partial, _DiscoveryCLIExecution):
            raise CLIError("Discovery execution context is internally inconsistent")
        execution_context = partial
        if not execute:
            plan = controller.plan().to_dict()
            plan["compiled_problem_spec"] = problem.to_dict()
            plan["execution_backend"] = dict(
                execution_context.manifest.public_record()
            )
            if execution_context.operational_compute_envelope:
                envelope = plan["maximum_resource_envelope"]
                envelope["hard_total_compute_guarantee"] = False
                envelope["admission_envelope"] = envelope.pop("worst_case")
                envelope["actual_scheduler_worst_case"] = "unbounded-termination-tail"
                envelope["assumption"] = (
                    "Finite admission limits and per-command grace remain reserved. "
                    "The approved operational termination policy does not guarantee "
                    "allocation release; scheduler failure can exceed these limits. "
                    "Unknown accounting blocks submission and measured overruns stop progress."
                )
            _include_problem_compilation_budget(plan, controller.budget)
            _dump(plan)
            return 0
        upgrade_file = getattr(args, "research_protocol_upgrade", None)
        if upgrade_file is not None and args.command != "resume":
            raise CLIError("research protocol upgrade is available only on explicit resume")
        summary = controller.execute(
            resume=execution_context.resume_requested,
            **({"research_protocol_upgrade": _load(upgrade_file)} if upgrade_file else {}),
        )
        if args.command == "replay":
            recorded = execution_context.recorded_provider
            if recorded is None:
                raise CLIError("replay did not construct a recorded research provider")
            try:
                recorded.assert_exhausted()
            except AssertionError as exc:
                raise CLIError(str(exc)) from exc
        payload = summary.to_dict()
        if execution_context.operational_compute_envelope:
            payload["execution_limits"] = {
                "termination_policy": "operational",
                "hard_total_compute_guarantee": False,
                "actual_scheduler_worst_case": "unbounded-termination-tail",
            }
        payload["execution_backend"] = dict(
            execution_context.manifest.public_record()
        )
        if execution_context.reconciliation is not None:
            payload["execution_reconciliation"] = execution_context.reconciliation
        _dump(payload)
        return 0
    finally:
        if planning_workspace is not None:
            planning_workspace.cleanup()


def _store(args) -> DiscoveryStore:
    path = Path(args.workspace).expanduser().resolve() / "discovery.sqlite3"
    if not path.is_file():
        raise CLIError(f"Discovery state database does not exist: {path}")
    return DiscoveryStore(path)


def _inspect(args) -> int:
    store = _store(args)
    if args.command == "status":
        payload = store.status(args.problem_id)
        problem = store.get_problem(args.problem_id)
        if problem and problem.validation_policy.confirmation_decision_policy is not None:
            payload = {**payload, "confirmation_decisions": {
                recipe.recipe_id: decision
                for recipe in store.list_recipes(args.problem_id)
                if (decision := store.get_artifact(
                    args.problem_id, "confirmation_decision", recipe.recipe_id
                )) is not None
            }}
    elif args.command == "inspect-proposals":
        payload = [
            item.to_dict() for item in store.list_proposals(
                args.problem_id, generation_number=args.generation
            )
        ]
    elif args.command == "inspect-hypotheses":
        if store.get_problem(args.problem_id) is None:
            raise CLIError(f"unknown problem {args.problem_id!r}")
        payload = store.list_hypotheses(
            args.problem_id, generation_number=args.generation
        )
    elif args.command == "inspect-recipes":
        payload = [item.to_dict() for item in store.list_recipes(args.problem_id)]
    elif args.command == "inspect-generation":
        if store.get_problem(args.problem_id) is None:
            raise CLIError(f"unknown problem {args.problem_id!r}")
        research = store.get_artifact(
            args.problem_id, "research_generation", str(args.generation)
        )
        evidence_packet = store.get_generation_payload(
            args.problem_id, args.generation
        )
        if research is None or evidence_packet is None:
            raise CLIError(
                f"generation {args.generation} is incomplete or unknown"
            )
        payload = {
            "research": research,
            "evidence_packet": evidence_packet,
        }
    else:  # pragma: no cover - parser restricts this helper.
        raise CLIError(f"unsupported inspect command: {args.command}")
    _dump(payload)
    return 0


def _recipe_export_eligibility(
    store: DiscoveryStore,
    problem: ProblemSpec,
    recipe: RecipeBundle,
    proposal: ResearchProposal | None,
) -> dict[str, Any]:
    """Authenticate whether a recipe completed successful screening.

    A compiled bundle is useful diagnostic material, but compilation alone is
    not a successful Discovery result.  Normal export therefore binds the
    proposal lifecycle state to durable, selection-safe micro-HPO evidence.
    Keeping both requirements prevents a stale status or a manually inserted
    result from independently promoting an unvalidated recipe.
    """
    successful_statuses = {
        ProposalStatus.SCREENED,
        ProposalStatus.PROMOTED,
    }
    experiments = store.list_experiments(
        problem.problem_id,
        recipe_id=recipe.recipe_id,
        phase="micro_hpo",
        for_selection=True,
    )
    exploration_splits = {
        split_name: problem.dataset.split(split_name).purpose
        for split_name in problem.validation_policy.exploration_split_names
    }
    successful_experiment_ids = tuple(
        result.experiment_id
        for result in experiments
        if result.status == ExperimentStatus.COMPLETED
        and result.faithful
        and result.split_name in exploration_splits
        and result.split_purpose == exploration_splits[result.split_name]
        and problem.primary_metric.name in result.metrics
    )
    reasons: list[str] = []
    if proposal is None:
        proposal_status = None
        reasons.append("recipe has no authenticated linked research proposal")
    else:
        proposal_status = proposal.status.value
        if proposal.status not in successful_statuses:
            reasons.append(
                "linked proposal status is "
                f"{proposal.status.value!r}, not 'screened' or 'promoted'"
            )
    if not successful_experiment_ids:
        reasons.append(
            "recipe has no selection-safe faithful completed micro-HPO result "
            f"containing primary metric {problem.primary_metric.name!r}"
        )
    scientific_decision = None
    if problem.validation_policy.confirmation_decision_policy is not None:
        from .discovery.confirmation_decision import decide_confirmation
        scientific_decision = store.get_artifact(
            problem.problem_id, "confirmation_decision", recipe.recipe_id
        )
        if scientific_decision is None:
            reasons.append("recipe has no completed scientific confirmation decision")
        else:
            observed = decide_confirmation(
                problem,
                store.list_experiments(problem.problem_id, recipe_id=recipe.recipe_id,
                                       phase="confirmation", for_selection=True),
                store.list_experiments(problem.problem_id, recipe_id="baseline",
                                       phase="confirmation_baseline", for_selection=True),
                protocol_constraints_satisfied=scientific_decision["protocol_constraints_satisfied"],
                minimum_improvement=scientific_decision["minimum_primary_improvement"],
            )
            if canonical_hash(observed) != canonical_hash(scientific_decision):
                raise CLIError("scientific confirmation decision disagrees with authenticated measurements")
            if not observed["improvement_demonstrated"]:
                reasons.append("scientific confirmation outcome is " + observed["decision"])
    return {
        "eligible": not reasons,
        "scientific_outcome": scientific_decision or {
            "decision": "not_assessed", "improvement_demonstrated": False,
            "reason": "legacy screening export is not evidence of confirmed improvement",
        },
        **({"scientific_qualification": problem.scientific_qualification}
           if problem.scientific_qualification is not None else {}),
        "proposal_status": proposal_status,
        "required_proposal_statuses": sorted(
            status.value for status in successful_statuses
        ),
        "faithful_micro_hpo_experiment_ids": list(successful_experiment_ids),
        "reasons": reasons,
    }


def _export_recipe(args) -> int:
    store = _store(args)
    recipe = store.get_recipe(args.problem_id, args.recipe_id)
    if recipe is None:
        raise CLIError(f"unknown recipe {args.recipe_id!r}")
    logical_recipe = recipe
    revision_route = None
    from .discovery.execution_revision_store import load as load_execution_revision
    from .discovery.execution_revision import ExecutionRevisionPolicy
    revision_record = load_execution_revision(store, args.problem_id)
    if revision_record is not None:
        revision_policy = ExecutionRevisionPolicy.from_dict(revision_record["policy"])
        revision_route = next((route for route in revision_policy.routes
                               if route.original.recipe_id == args.recipe_id), None)
        if revision_route is not None:
            if revision_route.original != logical_recipe:
                raise CLIError("execution-revision export differs from the original recipe ledger")
            recipe = revision_route.revised
    workspace = Path(args.workspace).expanduser().resolve()
    recipe_root = (Path(recipe.isolated_source_path).parent if revision_route is not None
                   else workspace / "recipes" / args.recipe_id)
    isolated_source = Path(recipe.isolated_source_path).expanduser().resolve()
    if isolated_source != (recipe_root / "source").resolve():
        raise CLIError("recipe source path disagrees with its workspace identity")
    plan_path = recipe_root / "experiment_plan.json"
    bundle_path = recipe_root / "recipe_bundle.json"
    if plan_path.is_symlink() or not plan_path.is_file():
        raise CLIError("immutable recipe experiment plan is absent or unsafe")
    if bundle_path.is_symlink() or not bundle_path.is_file():
        raise CLIError("immutable recipe bundle record is absent or unsafe")
    authenticated_dependency: AuthenticatedDependencyEnvironment | None
    try:
        plan = ExperimentPlan.from_dict(_load(plan_path))
        disk_recipe = type(recipe).from_dict(_load(bundle_path))
        if disk_recipe.to_dict() != recipe.to_dict():
            raise CLIError("recipe bundle file disagrees with durable state")
        if (
            compiled_source_identity(plan, isolated_source)
            != recipe.source_patch_plugin_hash
        ):
            raise CLIError("isolated recipe source changed after feasibility gates")
        authenticated_dependency = authenticate_dependency_environment(recipe, plan)
    except (RecipeCompilationError, DependencyResolutionError) as exc:
        raise CLIError(f"recipe export authentication failed: {exc}") from exc
    if recipe_root.is_symlink() or any(
        path.is_symlink() for path in recipe_root.rglob("*")
    ):
        raise CLIError("recipe export refuses symlinks in the immutable bundle tree")
    source = recipe_root
    destination = Path(args.destination).expanduser().resolve()
    if not source.is_dir():
        raise CLIError(f"immutable recipe bundle directory is absent: {source}")
    try:
        destination.relative_to(source)
    except ValueError:
        pass
    else:
        raise CLIError("export destination cannot be inside the recipe bundle")
    full_hpo_identity = args.recipe_id
    if revision_route is not None and revision_policy.repair is not None:
        full_hpo_identity += "@execution-revision-" + revision_record["revision"]
    full_hpo = store.get_artifact(args.problem_id, "full_hpo", full_hpo_identity)
    if revision_route is not None and full_hpo is None and not args.allow_unsuccessful:
        raise CLIError("revised recipe export requires its completed, authenticated full-HPO result")
    selected_checkpoint_identity = None
    selected_trial = None
    if full_hpo is not None:
        try:
            winner = full_hpo.get("winner")
            if not isinstance(winner, Mapping):
                raise CLIError("full-HPO export record has no winner")
            if winner.get("recipe_id") != logical_recipe.recipe_id:
                raise CLIError("full-HPO export record belongs to another recipe")
            best_rec_id = winner.get("best_rec_id")
            trials = winner.get("trials")
            if isinstance(best_rec_id, bool) or not isinstance(best_rec_id, int):
                raise CLIError("full-HPO export record has no selected trial")
            if not isinstance(trials, (list, tuple)):
                raise CLIError("full-HPO export trial records are malformed")
            selected = [
                trial for trial in trials
                if isinstance(trial, Mapping)
                and trial.get("status") == "success"
                and trial.get("faithful") is True
                and trial.get("rec_id") == best_rec_id
            ]
            if not selected:
                raise CLIError(
                    "full-HPO export record has no faithful selected trial"
                )
            selected_trial = max(
                selected,
                key=lambda trial: (
                    int(trial.get("checkpoint_window", 0)),
                    str(trial.get("completed_at", "")),
                    str(trial.get("execution_id", "")),
                ),
            )
            if revision_route is not None and not revision_route.authenticate_trial(
                    selected_trial, revision_record["revision"]):
                raise CLIError("export winner lacks the approved physical execution revision")
            if selected_trial.get("checkpoint_best") is not None:
                authenticated = authenticate_hpo_trial_checkpoints(selected_trial)
                if authenticated.get("best") is None:
                    raise CLIError(
                        "full-HPO export selected checkpoint has no content attestation"
                    )
                selected_checkpoint_identity = dict(authenticated["best"])
        except HPOBridgeError as exc:
            raise CLIError(
                f"recipe export checkpoint authentication failed: {exc}"
            ) from exc
    problem = store.get_problem(args.problem_id)
    if problem is None:  # Defensive: the recipe foreign key normally guarantees this.
        raise CLIError(f"unknown problem {args.problem_id!r}")
    if recipe.checkpoint_policy.confirmation_final_seed is not None:
        from tao_automl.discovery.confirmation_checkpoint import sealed_confirmation_identity
        try:
            selected_checkpoint_identity = dict(sealed_confirmation_identity(store, problem, recipe))
        except (ValueError, HPOBridgeError) as exc:
            raise CLIError(f"recipe export confirmation authentication failed: {exc}") from exc
    proposal = store.get_recipe_proposal(args.problem_id, args.recipe_id)
    export_eligibility = _recipe_export_eligibility(
        store, problem, logical_recipe, proposal
    )
    unsuccessful_override = bool(
        args.allow_unsuccessful and not export_eligibility["eligible"]
    )
    if not export_eligibility["eligible"] and not unsuccessful_override:
        reasons = "; ".join(export_eligibility["reasons"])
        raise CLIError(
            "recipe is not eligible for successful export: "
            f"{reasons}. Use --allow-unsuccessful only for an explicit "
            "reviewed diagnostic export"
        )
    experiments = store.list_experiments(
        args.problem_id, recipe_id=args.recipe_id, for_selection=False
    )
    evidence = store.list_evidence(args.problem_id, for_selection=True)
    knowledge = {
        "problem_spec": problem.to_dict(),
        "fingerprints": dict(store.problem_fingerprints(args.problem_id)),
        "recipe_bundle": recipe.to_dict(),
        "research_proposal": proposal.to_dict() if proposal is not None else None,
        "measured_results": [item.to_dict() for item in experiments],
        "evidence_provenance": [
            {
                **item.provenance.to_dict(),
                "record_id": item.record_id,
                "content_hash": item.content_hash,
                "relevance": item.relevance,
            }
            for item in evidence
        ],
        "dependency_identity": recipe.dependency_identity,
        "checkpoint_policy": recipe.checkpoint_policy.to_dict(),
        "full_hpo_result": full_hpo,
        "selected_checkpoint_identity": selected_checkpoint_identity,
        "export_eligibility": export_eligibility,
    }
    compilation_problem_fingerprint = None
    export_training_config = None
    if (full_hpo is not None and revision_route is None and selected_trial is not None
            and selected_trial.get("execution_evidence", {}).get(
                "trusted_runner.evaluation.evaluation_config_repair_sha256") is not None):
        from .discovery.hpo_bridge import _materialize_trial_model_identity
        export_training_config, _ = _materialize_trial_model_identity(
            recipe, full_hpo["winner"]["best_config"])
    if revision_route is not None:
        compilation = _load(recipe_root / "compilation_manifest.json")
        if canonical_hash(compilation) != recipe.compilation_manifest_hash:
            raise CLIError("execution-revision compiler manifest changed")
        compilation_problem_fingerprint = compilation["problem_fingerprint"]
        knowledge.update(logical_recipe_bundle=logical_recipe.to_dict(), execution_revision=revision_record,
                         compilation_problem_fingerprint=compilation_problem_fingerprint)
        if full_hpo is not None:
            _, effective_config = revision_route.materialize(
                logical_recipe, full_hpo["winner"]["best_config"], revision_record["revision"])
            knowledge["selected_effective_configuration"] = effective_config
            export_training_config = effective_config
    if recipe.checkpoint_policy.confirmation_final_seed is not None:
        sealed = store.get_artifact(args.problem_id, "selection_manifest", "frozen")
        knowledge["confirmation_selection"] = sealed["selected_checkpoints"][args.recipe_id]
        knowledge["selection_manifest_hash"] = canonical_hash(sealed)
    checkpoint_evaluation = None
    if (selected_trial is not None and selected_checkpoint_identity is not None
            and recipe.checkpoint_policy.confirmation_final_seed is None):
        from .discovery import checkpoint_evaluation_export
        from .discovery.schema import TrainerAdapterSpec
        adapter_path = getattr(args, "trainer_adapter", None)
        try:
            adapter_spec = TrainerAdapterSpec.from_dict(_load(adapter_path)) if adapter_path else None
            compilation = _load(recipe_root / "compilation_manifest.json")
            if canonical_hash(compilation) != recipe.compilation_manifest_hash:
                raise ValueError("checkpoint export compiler manifest changed")
            checkpoint_evaluation = checkpoint_evaluation_export.prepare(
                store, problem, recipe, selected_trial, export_training_config,
                selected_checkpoint_identity, adapter_spec=adapter_spec,
                adapter_fingerprint=(revision_route.adapter_fingerprint if revision_route is not None
                                     else compilation["adapter_fingerprint"]),
                execution_revision=(revision_record["revision"] if revision_route is not None else None))
        except (ValueError, OSError, KeyError, HPOBridgeError) as exc:
            raise CLIError(f"checkpoint evaluation export authentication failed: {exc}") from exc
        if checkpoint_evaluation is not None:
            knowledge["selected_checkpoint_evaluation"] = checkpoint_evaluation
    knowledge_hash = canonical_hash(knowledge)
    manifest = {
        "exported_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "problem_id": args.problem_id,
        "recipe_id": recipe.recipe_id,
        "recipe_content_hash": recipe.content_hash,
        "source_revision": recipe.base_source_revision,
        "knowledge_hash": knowledge_hash,
        "successful_recipe_export": bool(export_eligibility["eligible"]),
        "unsuccessful_export_override": unsuccessful_override,
    }
    if revision_route is not None:
        manifest.update(logical_recipe_id=logical_recipe.recipe_id,
                        execution_revision_sha256=revision_record["revision"])
    if checkpoint_evaluation is not None:
        manifest["checkpoint_evaluation_config"] = checkpoint_evaluation_export.configuration_manifest(
            checkpoint_evaluation)
    if selected_checkpoint_identity is not None:
        checkpoint_name = Path(str(selected_checkpoint_identity["path"])).name
        if not checkpoint_name or checkpoint_name in {".", ".."}:
            raise CLIError("selected checkpoint has no portable export name")
        manifest["selected_checkpoint"] = {
            "identity_scheme": CHECKPOINT_CONTENT_IDENTITY_SCHEME,
            "relative_path": f"selected-checkpoint/{checkpoint_name}",
            "sha256": selected_checkpoint_identity["sha256"],
            "size_bytes": selected_checkpoint_identity["size_bytes"],
        }
    ensure_directory_nofollow(destination.parent)
    lock_path = destination.parent / f".{destination.name}.export.lock"
    with _export_lock(lock_path):
        if destination.exists() or destination.is_symlink():
            raise CLIError(f"export destination already exists: {destination}")
        staging_root = Path(tempfile.mkdtemp(
            prefix=f".{destination.name}.export-",
            dir=destination.parent,
        ))
        staged = staging_root / "payload"
        try:
            _copy_recipe_export_payload(
                source,
                staged,
                recipe=recipe,
                authenticated_dependency=authenticated_dependency,
            )
            if selected_checkpoint_identity is not None:
                checkpoint_source = Path(str(selected_checkpoint_identity["path"]))
                checkpoint_relative = Path(
                    str(manifest["selected_checkpoint"]["relative_path"])
                )
                checkpoint_destination = staged / checkpoint_relative
                checkpoint_destination.parent.mkdir(mode=0o700, exist_ok=False)
                if checkpoint_source.is_dir():
                    shutil.copytree(
                        checkpoint_source, checkpoint_destination, symlinks=False,
                    )
                else:
                    shutil.copy2(checkpoint_source, checkpoint_destination)
                if checkpoint_evaluation is not None:
                    checkpoint_evaluation_export.copy_metadata(
                        checkpoint_source, checkpoint_destination, checkpoint_evaluation)
            if checkpoint_evaluation is not None:
                (staged / checkpoint_evaluation_export.CONFIG_FILE).write_bytes(
                    checkpoint_evaluation_export.encoded_config(checkpoint_evaluation))
            _atomic_json(staged / "discovery_knowledge.json", knowledge)
            _atomic_json(staged / "export_manifest.json", manifest)
            _authenticate_staged_recipe_export(
                staged,
                source_recipe_root=recipe_root,
                recipe=recipe,
                plan=plan,
                problem=problem,
                proposal=proposal,
                authenticated_dependency=authenticated_dependency,
                knowledge=knowledge,
                export_manifest=manifest,
                selected_checkpoint_identity=selected_checkpoint_identity,
                compilation_problem_fingerprint=compilation_problem_fingerprint,
            )
            os.rename(staged, destination)
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)
    _dump({"destination": str(destination), **manifest})
    return 0


def _copy_recipe_export_payload(
    source: Path,
    staged: Path,
    *,
    recipe: RecipeBundle,
    authenticated_dependency: AuthenticatedDependencyEnvironment | None,
) -> None:
    """Copy only authenticated recipe material, excluding mutable run output."""
    if (
        not recipe.experiment_plan_hash
        or not recipe.compilation_manifest_hash
        or not recipe.compiler_control_hashes
    ):
        raise CLIError(
            "recipe uses a legacy bundle format without compiler-record identities; "
            "recompile it before export"
        )
    staged.mkdir(mode=0o700, parents=False, exist_ok=False)

    source_tree = source / "source"
    if source_tree.is_symlink() or not source_tree.is_dir():
        raise CLIError("authenticated recipe source tree is absent or unsafe")
    shutil.copytree(source_tree, staged / "source", symlinks=False)

    record_names = {
        "compilation_manifest.json",
        "experiment_plan.json",
        "recipe_bundle.json",
        *recipe.compiler_control_hashes,
    }
    for relative_name in sorted(record_names):
        relative = Path(relative_name)
        source_path = source / relative
        destination_path = staged / relative
        if source_path.is_symlink() or not source_path.is_file():
            raise CLIError(
                f"authenticated compiler record is absent or unsafe: {relative_name}"
            )
        ensure_directory_nofollow(destination_path.parent)
        shutil.copy2(source_path, destination_path)

    if authenticated_dependency is None:
        return
    for dependency_path in (
        authenticated_dependency.manifest_path,
        authenticated_dependency.receipt_path,
    ):
        relative = dependency_path.relative_to(source)
        destination_path = staged / relative
        ensure_directory_nofollow(destination_path.parent)
        shutil.copy2(dependency_path, destination_path)
    environment_relative = authenticated_dependency.environment_root.relative_to(source)
    environment_destination = staged / environment_relative
    ensure_directory_nofollow(environment_destination.parent)
    shutil.copytree(
        authenticated_dependency.environment_root,
        environment_destination,
        symlinks=False,
    )


def _authenticate_staged_recipe_export(
    staged: Path,
    *,
    source_recipe_root: Path,
    recipe: RecipeBundle,
    plan: ExperimentPlan,
    problem: ProblemSpec,
    proposal: ResearchProposal | None,
    authenticated_dependency: AuthenticatedDependencyEnvironment | None,
    knowledge: Mapping[str, Any],
    export_manifest: Mapping[str, Any],
    selected_checkpoint_identity: Mapping[str, Any] | None,
    compilation_problem_fingerprint: str | None = None,
) -> None:
    """Re-authenticate copied recipe bytes immediately before atomic publish.

    The source recipe is intentionally treated as mutable adversarial input
    during the copy.  Validating only before ``copytree`` leaves a TOCTOU
    window in which an export can contain bytes that were never authenticated.
    This check is performed against the staged tree and binds every compiler
    control record, the complete materialized source tree, and any resolved
    dependency environment to their durable identities.
    """
    if staged.is_symlink() or not staged.is_dir() or any(
        path.is_symlink() for path in staged.rglob("*")
    ):
        raise CLIError("staged recipe export contains an unsafe symlink")

    def load_record(name: str) -> Any:
        path = staged / name
        if path.is_symlink() or not path.is_file():
            raise CLIError(f"staged recipe export is missing immutable {name}")
        try:
            return _load(path)
        except (OSError, ValueError, TypeError) as exc:
            raise CLIError(f"staged recipe export has invalid {name}: {exc}") from exc

    try:
        staged_plan = ExperimentPlan.from_dict(load_record("experiment_plan.json"))
        staged_recipe = RecipeBundle.from_dict(load_record("recipe_bundle.json"))
    except (ValueError, TypeError) as exc:
        raise CLIError(f"staged recipe export schema authentication failed: {exc}") from exc
    if staged_plan.to_dict() != plan.to_dict():
        raise CLIError("staged recipe experiment plan differs from authenticated plan")
    if staged_recipe.to_dict() != recipe.to_dict():
        raise CLIError("staged recipe bundle differs from durable state")
    if not recipe.experiment_plan_hash or (
        canonical_hash(staged_plan) != recipe.experiment_plan_hash
    ):
        raise CLIError("staged recipe experiment plan differs from durable identity")
    if load_record("discovery_knowledge.json") != dict(knowledge):
        raise CLIError("staged recipe knowledge record changed before publication")
    if load_record("export_manifest.json") != dict(export_manifest):
        raise CLIError("staged recipe export manifest changed before publication")
    if canonical_hash(knowledge) != export_manifest.get("knowledge_hash"):
        raise CLIError("staged recipe knowledge hash differs from export manifest")
    from .discovery.checkpoint_evaluation_export import authenticate_staged as authenticate_evaluation_config
    try:
        authenticate_evaluation_config(staged, knowledge, export_manifest)
    except (ValueError, OSError) as exc:
        raise CLIError(f"staged checkpoint evaluation export changed: {exc}") from exc

    compilation = load_record("compilation_manifest.json")
    expected_compilation_keys = {
        "compiler_version", "recipe_id", "plan_hash", "problem_fingerprint",
        "adapter_fingerprint", "base_source_revision",
    }
    if (
        not isinstance(compilation, Mapping)
        or set(compilation) != expected_compilation_keys
    ):
        raise CLIError("staged recipe compilation manifest is malformed")
    if (
        not recipe.compilation_manifest_hash
        or canonical_hash(compilation) != recipe.compilation_manifest_hash
    ):
        raise CLIError("staged recipe compilation manifest differs from durable identity")
    compiler_version = compilation.get("compiler_version")
    if compiler_version != RecipeCompiler.VERSION:
        raise CLIError("staged recipe compilation manifest has an invalid version")
    expected_compilation = {
        "recipe_id": recipe.recipe_id,
        "plan_hash": canonical_hash(plan),
        "problem_fingerprint": compilation_problem_fingerprint or problem.canonical_fingerprint,
        "base_source_revision": recipe.base_source_revision,
    }
    if any(compilation.get(key) != value for key, value in expected_compilation.items()):
        raise CLIError("staged recipe compilation manifest differs from durable identity")
    adapter_fingerprint = compilation.get("adapter_fingerprint")
    if (
        not isinstance(adapter_fingerprint, str)
        or re.fullmatch(r"[0-9a-f]{64}", adapter_fingerprint) is None
    ):
        raise CLIError("staged recipe compilation manifest has an invalid adapter identity")

    if not recipe.compiler_control_hashes:
        raise CLIError("recipe lacks authenticated compiler control records")
    for relative_name, expected_hash in recipe.compiler_control_hashes.items():
        record_path = staged / relative_name
        if record_path.is_symlink() or not record_path.is_file():
            raise CLIError(
                f"staged recipe export is missing immutable {relative_name}"
            )
        try:
            actual_hash = compiler_control_record_hash(
                relative_name, record_path.read_bytes()
            )
        except (OSError, UnicodeError, ValueError, TypeError) as exc:
            raise CLIError(
                f"staged recipe export has invalid {relative_name}: {exc}"
            ) from exc
        if actual_hash != expected_hash:
            raise CLIError(
                f"staged compiler control record changed: {relative_name}"
            )

    raw_proposal = load_record("research_proposal.json")
    if proposal is None:
        if raw_proposal is not None:
            raise CLIError("staged recipe unexpectedly contains a research proposal")
    else:
        try:
            staged_proposal = ResearchProposal.from_dict(raw_proposal)
        except (ValueError, TypeError) as exc:
            raise CLIError(f"staged recipe research proposal is invalid: {exc}") from exc
        if (
            staged_proposal.proposal_id != proposal.proposal_id
            or staged_proposal.proposal_id != plan.proposal_id
            or staged_proposal.content_hash != proposal.content_hash
        ):
            raise CLIError("staged recipe research proposal differs from durable identity")

    dependency_changes = load_record("dependency_changes.json")
    if dependency_changes != [item.to_dict() for item in plan.dependency_changes]:
        raise CLIError("staged recipe dependency intent differs from authenticated plan")
    config_records = [
        name for name in recipe.compiler_control_hashes
        if name in {"config/resolved_config.json", "config/resolved_config.yaml"}
    ]
    if len(config_records) != 1:
        raise CLIError(
            "staged recipe must identify exactly one immutable resolved configuration"
        )
    resolved_config = load_record(config_records[0])
    if canonical_hash(resolved_config) != canonical_hash(recipe.resolved_base_config):
        raise CLIError("staged recipe resolved configuration differs from bundle")

    staged_source = staged / "source"
    try:
        source_identity = compiled_source_identity(plan, staged_source)
    except RecipeCompilationError as exc:
        raise CLIError(f"staged recipe source authentication failed: {exc}") from exc
    if source_identity != recipe.source_patch_plugin_hash:
        raise CLIError("staged recipe source differs from authenticated source identity")

    if selected_checkpoint_identity is not None:
        exported_checkpoint = export_manifest.get("selected_checkpoint")
        if not isinstance(exported_checkpoint, Mapping) or set(exported_checkpoint) != {
            "identity_scheme", "relative_path", "sha256", "size_bytes",
        }:
            raise CLIError("staged selected checkpoint manifest is malformed")
        if (
            exported_checkpoint.get("identity_scheme")
            != CHECKPOINT_CONTENT_IDENTITY_SCHEME
        ):
            raise CLIError("staged selected checkpoint identity scheme is unsupported")
        relative_value = exported_checkpoint.get("relative_path")
        if not isinstance(relative_value, str):
            raise CLIError("staged selected checkpoint path is malformed")
        checkpoint_relative = Path(relative_value)
        if checkpoint_relative.is_absolute() or ".." in checkpoint_relative.parts:
            raise CLIError("staged selected checkpoint path escapes export root")
        copied_checkpoint = staged / checkpoint_relative
        copied_identity = {
            **dict(selected_checkpoint_identity),
            "path": str(copied_checkpoint.resolve()),
        }
        try:
            authenticate_checkpoint_content(
                copied_checkpoint,
                copied_identity,
                label="staged selected",
            )
        except HPOBridgeError as exc:
            raise CLIError(f"staged selected checkpoint authentication failed: {exc}") from exc

    if authenticated_dependency is None:
        return
    for original, expected in (
        (
            authenticated_dependency.manifest_path,
            authenticated_dependency.manifest.to_dict(),
        ),
        (
            authenticated_dependency.receipt_path,
            authenticated_dependency.receipt.to_dict(),
        ),
    ):
        try:
            relative = original.relative_to(source_recipe_root)
        except ValueError as exc:  # Defensive; dependency auth already enforces this.
            raise CLIError("authenticated dependency record escapes recipe root") from exc
        copied = staged / relative
        if copied.is_symlink() or not copied.is_file() or _load(copied) != expected:
            raise CLIError("staged dependency authentication record changed during export")
    try:
        environment_relative = authenticated_dependency.environment_root.relative_to(
            source_recipe_root
        )
        copied_environment = inspect_environment_tree(staged / environment_relative)
    except (ValueError, DependencyResolutionError) as exc:
        raise CLIError(f"staged dependency environment authentication failed: {exc}") from exc
    if copied_environment.sha256 != authenticated_dependency.manifest.environment_tree_hash:
        raise CLIError("staged dependency environment changed during export")


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--node-failure-recovery-policy",
                        help="Explicit YAML/JSON authorization for complete allocated-node-failure accounting and one bounded evaluation retry; "
                             "optional max_training_continuations also allows bounded latest-progress training continuation.")
    parser.add_argument("--confirmation-retry-policy",
                        help="Explicit YAML/JSON operator authority to reopen exact infrastructure-interrupted "
                             "confirmation fits from latest progress under new charged reservations; resume --execute only.")
    parser.add_argument("--retire-unsubmitted", metavar="REQUEST_SHA256",
                        help="Explicitly retire one proven never-submitted terminal SDK request before resume.")
    parser.add_argument("--retirement-reason", help="Operator reason for retiring the exact unsubmitted request.")
    parser.add_argument("--config", help="Unified YAML/JSON with automl.mode and paths.")
    parser.add_argument("--mode", choices=("hpo", "discovery"))
    parser.add_argument("--problem")
    parser.add_argument("--trainer-adapter", dest="trainer_adapter")
    parser.add_argument("--base-config", dest="base_config")
    parser.add_argument("--budget")
    parser.add_argument("--workspace")
    parser.add_argument("--discovery-config", dest="discovery_config")
    parser.add_argument(
        "--gate-config",
        dest="gate_config",
        help="Trusted feasibility-gate YAML/JSON (overrides automl.feasibility_gates).",
    )
    parser.add_argument("--recorded-research", dest="recorded_research")
    parser.add_argument("--repository-license", dest="repository_license")
    parser.add_argument(
        "--evidence-retry-policy",
        help="Operator-approved YAML/JSON bounded transient retrieval recovery; persists across resume.",
    )
    parser.add_argument(
        "--recipe-execution-policy",
        help="Operator-authorized concurrent recipe HPO policy; persists across resume without resetting compute budgets.",
    )
    parser.add_argument(
        "--job-allowance-policy",
        help="Explicit command-count increase; preserves cost limits, charges, concurrency and scientific state on resume.",
    )
    parser.add_argument(
        "--compute-allowance-policy",
        help="Explicit finite compute-limit increase for an existing Discovery run; retains charges, reservations and scientific state.",
    )
    parser.add_argument(
        "--execution-revision-policy",
        help="Explicit verified physical execution amendment; requires a compatible trusted provider and preserves logical HPO history.",
    )
    parser.add_argument(
        "--evaluation-config-repair", action="append",
        help="Exact operator-approved checkpoint-bound evaluation configuration projection; repeatable, Discovery resume only.",
    )
    parser.add_argument("--evidence", action="append")
    parser.add_argument("--user-document", action="append")
    parser.add_argument(
        "--evidence-provider-config",
        dest="evidence_provider_configs",
        action="append",
        help=(
            "YAML/JSON recorded or registered literature/internal-search provider "
            "configuration; may be repeated."
        ),
    )
    parser.add_argument("--policy", choices=("reviewed", "autonomous"))
    parser.add_argument("--legacy-plan", dest="legacy_plan")
    parser.add_argument("--platform")
    parser.add_argument(
        "--execution-provider",
        dest="execution_provider",
        help=(
            "Trusted Discovery execution provider. 'slurm' selects the "
            "built-in TAO SDK provider; other nonlocal names select an "
            "installed execution-provider entry point."
        ),
    )
    parser.add_argument(
        "--execution-options",
        dest="execution_options",
        help="Operator-authored YAML/JSON options for the execution provider.",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    """Build the backward-compatible HPO and Discovery command parser."""
    parser = argparse.ArgumentParser(prog="tao-automl")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Plan or execute HPO/Discovery mode.")
    _add_run_arguments(run)
    resume = subparsers.add_parser("resume", help="Idempotently resume Discovery mode.")
    _add_run_arguments(resume)
    resume.add_argument(
        "--research-protocol-upgrade",
        help="Exact operator approval for one pre-recipe or explicitly bound completed-generation protocol transition.",
    )
    resume.add_argument(
        "--recover-submissions", action="store_true",
        help="Retry only existing reserved staged requests through backend idempotency; requires --execute.",
    )
    replay = subparsers.add_parser(
        "replay", help="Execute a recorded trace in a fresh empty workspace."
    )
    _add_run_arguments(replay)
    for name in ("status", "inspect-proposals", "inspect-hypotheses", "inspect-recipes"):
        command = subparsers.add_parser(name)
        command.add_argument("--workspace", required=True)
        command.add_argument("--problem-id", required=True)
        if name in {"inspect-proposals", "inspect-hypotheses"}:
            command.add_argument("--generation", type=int)
    generation = subparsers.add_parser("inspect-generation")
    generation.add_argument("--workspace", required=True)
    generation.add_argument("--problem-id", required=True)
    generation.add_argument("--generation", required=True, type=int)
    export = subparsers.add_parser("export-recipe")
    export.add_argument("--workspace", required=True)
    export.add_argument("--problem-id", required=True)
    export.add_argument("--recipe-id", required=True)
    export.add_argument("--destination", required=True)
    export.add_argument("--trainer-adapter",
                        help="Verified adapter used for a selected checkpoint with an evaluation-only config repair.")
    export.add_argument(
        "--allow-unsuccessful",
        action="store_true",
        help=(
            "Permit an explicit reviewed diagnostic export of a recipe that "
            "has not completed successful screening; bundle authentication "
            "and all export safety checks remain mandatory."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the public AutoML command-line interface."""
    from tao_automl.discovery.recovery import (
        DeferredSubmissionError, DEFERRED_SUBMISSION_EXIT_CODE,
        DeferredEvaluationError, DEFERRED_EVALUATION_EXIT_CODE,
        NeverAllocatedError, CheckpointContinuationError, DeferredObservationError,
        DeferredBackendIdentityError, DeferredTerminalObservationError,
        DeferredSubmissionReconciliationError,
        DeferredControlStoreError,
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = build_parser().parse_args(argv)
    try:
        if args.command == "run":
            return _run(args)
        if args.command == "resume":
            return _run(args, force_resume=True)
        if args.command == "replay":
            return _run(args)
        if args.command == "export-recipe":
            return _export_recipe(args)
        return _inspect(args)
    except _DiscoveryAuthorityBlocked as exc:
        _dump(exc.report)
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except DeferredEvaluationError as exc:
        print(str(exc), file=sys.stderr)
        return DEFERRED_EVALUATION_EXIT_CODE
    except (DeferredSubmissionError, NeverAllocatedError, CheckpointContinuationError,
            DeferredObservationError, DeferredBackendIdentityError,
            DeferredTerminalObservationError, DeferredSubmissionReconciliationError,
            DeferredControlStoreError) as exc:
        print(f"retryable: {exc}", file=sys.stderr)
        return DEFERRED_SUBMISSION_EXIT_CODE
    except (CLIError, DiscoveryControllerError, ValueError, KeyError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
