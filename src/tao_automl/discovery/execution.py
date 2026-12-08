# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trusted execution-backend boundary for Discovery trainer operations.

The research model never selects or imports a backend.  An operator selects a
local backend or an installed Python entry point, and the resulting provider
supplies the same typed trial and phase evaluator contracts used by the core
controller.  Scheduler-specific submission, polling, cancellation, and
restart reconciliation consequently remain outside proposal text and recipe
patches.
"""

from __future__ import annotations

from importlib import metadata
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from tao_automl.discovery.adapter import AdapterError, TrainerAdapter
from tao_automl.discovery.hpo_bridge import (
    CommandRecipePhaseEvaluator,
    CommandRecipeTrialEvaluator,
    ExecutionControlPlaneError,
    TrialEvaluator,
)
from tao_automl.discovery.isolation import (
    IsolationError,
    validate_discovery_workspace as _validate_discovery_workspace,
)
from tao_automl.discovery.schema import (
    ProblemSpec,
    StrictSchema,
    canonical_hash,
    canonical_json,
)


ENTRY_POINT_GROUP = "tao_automl.discovery_execution_backends"
RECONCILIATION_PROTOCOL = "durable-idempotent-v1"
REMOTE_SANDBOX_PROTOCOL = "authenticated-remote-sandbox-v1"
REMOTE_STAGED_SANDBOX_PROTOCOL = "authenticated-remote-sandbox-v2"
REMOTE_SAME_USERNS_PROTOCOL = "authenticated-remote-sandbox-v3"
LOCAL_SANDBOX_PROTOCOL = "authenticated-local-sandbox-v1"
LOGICAL_ATTEMPT_RECOVERY_PROTOCOL = (
    "logical-attempt-terminal-recovery-v2"
)
_PORTABLE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _freeze_json(value: Any) -> Any:
    """Recursively freeze a value already normalized through canonical JSON."""
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


class ExecutionBackendError(ExecutionControlPlaneError):
    """An execution provider was missing, ambiguous, or contract-invalid."""


def _validate_feasibility_protocol(
    execution: str,
    *,
    platform: str,
    scheduler_managed: bool,
    remote_protocol: str | None,
    local_protocol: str | None,
) -> None:
    """Keep trusted local backend admission distinct from remote protocols.

    Declaring a protocol is an operator-selected provider contract, not proof
    that a particular process, resource observation, or command was admitted.
    The executor must still enforce that contract for each invocation.
    """
    if execution not in {"local", "backend"}:
        raise ExecutionBackendError("feasibility_execution must be 'local' or 'backend'")
    if execution == "local":
        if remote_protocol is not None or local_protocol is not None:
            raise ExecutionBackendError(
                "local feasibility execution cannot declare a backend preflight protocol"
            )
        return
    if local_protocol is not None:
        if remote_protocol is not None:
            raise ExecutionBackendError("local and remote preflight protocols are mutually exclusive")
        if local_protocol != LOCAL_SANDBOX_PROTOCOL:
            raise ExecutionBackendError("backend feasibility requires the authenticated local sandbox protocol")
        if scheduler_managed or platform not in {"local", "local-command"}:
            raise ExecutionBackendError("local backend preflight requires nonscheduler local execution")
        return
    if remote_protocol not in (
        REMOTE_SANDBOX_PROTOCOL, REMOTE_STAGED_SANDBOX_PROTOCOL, REMOTE_SAME_USERNS_PROTOCOL,
    ):
        raise ExecutionBackendError(
            "backend feasibility execution requires the authenticated remote sandbox preflight "
            "protocol or an explicit local backend preflight protocol"
        )


def validate_discovery_workspace(
    workspace_root: str | Path,
    *,
    adapter: TrainerAdapter,
    problem: ProblemSpec | None = None,
) -> Path:
    """Public execution-boundary wrapper for workspace isolation validation."""
    try:
        return _validate_discovery_workspace(
            workspace_root, adapter=adapter, problem=problem
        )
    except IsolationError as exc:
        raise ExecutionBackendError(str(exc)) from exc


@dataclass(frozen=True, slots=True)
class ExecutionBackendRequest:
    """Trusted inputs supplied to one execution provider.

    ``options`` are operator configuration.  They are never populated from an
    LLM response or an :class:`~tao_automl.discovery.schema.ExperimentPlan`.
    """

    platform: str
    workspace_root: Path
    adapter: TrainerAdapter
    problem: ProblemSpec
    seed: int
    timeout_seconds: float
    options: Mapping[str, Any] = field(default_factory=dict)
    resume: bool = False

    def __post_init__(self) -> None:
        """Normalize and validate trusted backend configuration."""
        if not isinstance(self.platform, str):
            raise ExecutionBackendError("execution platform must be a string")
        platform = self.platform.strip().casefold()
        if not _PORTABLE_NAME.fullmatch(platform):
            raise ExecutionBackendError("execution platform must be a portable name")
        if platform == "local-command":
            platform = "local"
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ExecutionBackendError("execution seed must be a non-negative integer")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(float(self.timeout_seconds))
            or float(self.timeout_seconds) <= 0
        ):
            raise ExecutionBackendError("execution timeout must be finite and positive")
        if not isinstance(self.resume, bool):
            raise ExecutionBackendError("execution resume flag must be boolean")
        try:
            self.adapter.verify_source_revision()
        except AdapterError as exc:
            raise ExecutionBackendError(
                f"trainer source revision authentication failed: {exc}"
            ) from exc
        root = validate_discovery_workspace(
            self.workspace_root, adapter=self.adapter, problem=self.problem
        )
        if not isinstance(self.options, Mapping):
            raise ExecutionBackendError("execution backend options must be an object")
        try:
            options = json.loads(canonical_json(self.options))
        except (TypeError, ValueError) as exc:
            raise ExecutionBackendError("execution backend options must be JSON-safe") from exc
        object.__setattr__(self, "platform", platform)
        object.__setattr__(self, "workspace_root", root)
        object.__setattr__(self, "timeout_seconds", float(self.timeout_seconds))
        object.__setattr__(self, "options", _freeze_json(options))


@dataclass(frozen=True, slots=True)
class ExecutionReconciliationReceipt(StrictSchema):
    """Durable, repeatable scheduler-state reconciliation result.

    A scheduler provider returns the same ``reconciliation_id`` for the same
    durable scheduler view.  Core persists this receipt before allowing a
    resumed controller to submit any additional work.
    """

    backend_id: str
    reconciliation_id: str
    durable_state_revision: str
    observed_state: Mapping[str, Any]
    idempotent: bool = True

    def __post_init__(self) -> None:
        """Validate the provider's durable reconciliation attestation."""
        for name in ("backend_id", "reconciliation_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _PORTABLE_NAME.fullmatch(value):
                raise ExecutionBackendError(f"{name} must be a portable name")
        if (
            not isinstance(self.durable_state_revision, str)
            or not self.durable_state_revision.strip()
        ):
            raise ExecutionBackendError(
                "durable_state_revision must be a non-empty string"
            )
        if self.idempotent is not True:
            raise ExecutionBackendError(
                "scheduler reconciliation must explicitly attest idempotence"
            )
        if not isinstance(self.observed_state, Mapping):
            raise ExecutionBackendError("reconciliation state must be an object")
        try:
            frozen = _freeze_json(json.loads(canonical_json(self.observed_state)))
        except (TypeError, ValueError) as exc:
            raise ExecutionBackendError(
                "reconciliation state must be JSON-safe"
            ) from exc
        object.__setattr__(self, "observed_state", frozen)


@dataclass(frozen=True, slots=True)
class ExecutionBackendManifest(StrictSchema):
    """Canonical execution identity bound to one Discovery workspace."""

    manifest_version: int
    platform: str
    provider_name: str
    backend_id: str
    backend_version: str
    scheduler_managed: bool
    resume_safe: bool
    reconciliation_protocol: str | None
    provenance: Mapping[str, str]
    options_fingerprint: str
    problem_fingerprint: str
    adapter_fingerprint: str
    execution_seed: int
    timeout_seconds: float
    feasibility_execution: str = "local"
    remote_preflight_protocol: str | None = None
    local_preflight_protocol: str | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True}
    )

    def __post_init__(self) -> None:
        """Validate stable identity fields and immutable provenance."""
        if (
            isinstance(self.manifest_version, bool)
            or not isinstance(self.manifest_version, int)
            or self.manifest_version != 1
        ):
            raise ExecutionBackendError("unsupported execution manifest version")
        for name in ("platform", "provider_name", "backend_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _PORTABLE_NAME.fullmatch(value):
                raise ExecutionBackendError(f"{name} must be a portable name")
        if not isinstance(self.backend_version, str) or not self.backend_version.strip():
            raise ExecutionBackendError("backend_version must be non-empty")
        for name in (
            "options_fingerprint",
            "problem_fingerprint",
            "adapter_fingerprint",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise ExecutionBackendError(f"{name} must be a SHA-256 digest")
        for name in ("scheduler_managed", "resume_safe"):
            if not isinstance(getattr(self, name), bool):
                raise ExecutionBackendError(f"{name} must be boolean")
        if self.scheduler_managed and (
            not self.resume_safe
            or self.reconciliation_protocol != RECONCILIATION_PROTOCOL
        ):
            raise ExecutionBackendError(
                "scheduler execution manifest requires durable resume reconciliation"
            )
        if not self.scheduler_managed and self.reconciliation_protocol is not None:
            raise ExecutionBackendError(
                "local execution manifest cannot declare scheduler reconciliation"
            )
        _validate_feasibility_protocol(
            self.feasibility_execution,
            platform=self.platform,
            scheduler_managed=self.scheduler_managed,
            remote_protocol=self.remote_preflight_protocol,
            local_protocol=self.local_preflight_protocol,
        )
        if (
            isinstance(self.execution_seed, bool)
            or not isinstance(self.execution_seed, int)
            or self.execution_seed < 0
        ):
            raise ExecutionBackendError("execution_seed must be non-negative")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(float(self.timeout_seconds))
            or self.timeout_seconds <= 0
        ):
            raise ExecutionBackendError("timeout_seconds must be finite and positive")
        if not isinstance(self.provenance, Mapping):
            raise ExecutionBackendError("execution manifest provenance must be an object")
        provenance = dict(self.provenance)
        missing = sorted({"provider", "version", "source"} - set(provenance))
        if any(
            not isinstance(key, str)
            or not isinstance(value, str)
            or not value.strip()
            for key, value in provenance.items()
        ) or missing:
            raise ExecutionBackendError("execution manifest provenance is invalid")
        object.__setattr__(self, "provenance", MappingProxyType(provenance))

    @property
    def manifest_hash(self) -> str:
        """Return the canonical identity persisted beside the run state."""
        return canonical_hash(self)

    def public_record(self) -> Mapping[str, Any]:
        """Return the canonical, secret-free manifest and its integrity hash."""
        return MappingProxyType({
            "manifest": self.to_dict(),
            "manifest_hash": self.manifest_hash,
        })


@dataclass(frozen=True, slots=True)
class ExecutionBackendComponents:
    """Concrete evaluators and durable capabilities returned by a provider."""

    backend_id: str
    backend_version: str
    trial_evaluator: TrialEvaluator
    phase_evaluator: Callable[..., Any]
    execution_platform: str
    scheduler_managed: bool
    resume_safe: bool
    provenance: Mapping[str, str]
    reconciliation_protocol: str | None = None
    reconcile: Callable[[], ExecutionReconciliationReceipt] | None = None
    feasibility_command_executor: Any | None = None
    feasibility_execution: str = "local"
    remote_preflight_protocol: str | None = None
    local_preflight_protocol: str | None = field(
        default=None, metadata={"omit_empty_for_compatibility": True}
    )
    recover_submissions: Callable[[], None] | None = None
    retire_unsubmitted: Callable[[str, str], None] | None = None
    configure_node_failure_recovery: Callable[[Mapping[str, Any]], None] | None = None
    build_execution_revision: Callable[[Any], Any] | None = None

    def __post_init__(self) -> None:
        """Validate evaluator capabilities and immutable provenance."""
        for name in ("backend_id", "execution_platform"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _PORTABLE_NAME.fullmatch(value):
                raise ExecutionBackendError(f"{name} must be a portable non-empty name")
        if not isinstance(self.backend_version, str) or not self.backend_version.strip():
            raise ExecutionBackendError("backend_version must be a non-empty string")
        for name in ("scheduler_managed", "resume_safe"):
            if not isinstance(getattr(self, name), bool):
                raise ExecutionBackendError(f"{name} must be boolean")
        if not callable(self.trial_evaluator) or not callable(self.phase_evaluator):
            raise ExecutionBackendError("execution provider must return callable evaluators")
        if self.reconcile is not None and not callable(self.reconcile):
            raise ExecutionBackendError("execution reconciler must be callable")
        if self.build_execution_revision is not None and not callable(self.build_execution_revision):
            raise ExecutionBackendError("execution revision builder must be a trusted callable")
        if self.recover_submissions is not None and (
            not callable(self.recover_submissions) or not self.scheduler_managed
        ):
            raise ExecutionBackendError("submission recovery requires a scheduler-managed callable")
        if self.retire_unsubmitted is not None and (
            not callable(self.retire_unsubmitted) or not self.scheduler_managed
        ):
            raise ExecutionBackendError("unsubmitted retirement requires a scheduler-managed callable")
        if self.configure_node_failure_recovery is not None and (
            not callable(self.configure_node_failure_recovery) or not self.scheduler_managed
        ):
            raise ExecutionBackendError("node-failure recovery requires a scheduler-managed callable")
        if self.scheduler_managed and (
            not self.resume_safe
            or self.reconcile is None
            or self.reconciliation_protocol != RECONCILIATION_PROTOCOL
        ):
            raise ExecutionBackendError(
                "scheduler execution requires durable, idempotent resume reconciliation"
            )
        if not self.scheduler_managed and (
            self.reconcile is not None or self.reconciliation_protocol is not None
        ):
            raise ExecutionBackendError(
                "only scheduler-managed execution may declare reconciliation"
            )
        if self.feasibility_execution not in {"local", "backend"}:
            raise ExecutionBackendError(
                "feasibility_execution must be 'local' or 'backend'"
            )
        if self.feasibility_execution == "backend":
            runner = getattr(self.feasibility_command_executor, "run", None)
            if not callable(runner):
                raise ExecutionBackendError(
                    "backend feasibility execution requires a command executor"
                )
        elif self.feasibility_command_executor is not None:
            raise ExecutionBackendError(
                "local feasibility execution cannot expose remote execution capabilities"
            )
        _validate_feasibility_protocol(
            self.feasibility_execution,
            platform=self.execution_platform,
            scheduler_managed=self.scheduler_managed,
            remote_protocol=self.remote_preflight_protocol,
            local_protocol=self.local_preflight_protocol,
        )
        if not isinstance(self.provenance, Mapping):
            raise ExecutionBackendError("execution provider provenance must be an object")
        provenance = dict(self.provenance)
        required = {"provider", "version", "source"}
        missing = sorted(required - set(provenance))
        if missing or any(
            not isinstance(key, str)
            or not isinstance(value, str)
            or not value.strip()
            for key, value in provenance.items()
        ):
            raise ExecutionBackendError(
                "execution provider provenance is incomplete"
                + (f": {missing}" if missing else "")
            )
        object.__setattr__(self, "provenance", MappingProxyType(provenance))

    def public_manifest(self) -> Mapping[str, Any]:
        """Return a secret-free execution description for plans and state."""
        return MappingProxyType({
            "backend_id": self.backend_id,
            "backend_version": self.backend_version,
            "execution_platform": self.execution_platform,
            "scheduler_managed": self.scheduler_managed,
            "resume_safe": self.resume_safe,
            "reconciliation_protocol": self.reconciliation_protocol,
            "feasibility_execution": self.feasibility_execution,
            "remote_preflight_protocol": self.remote_preflight_protocol,
            **({"local_preflight_protocol": self.local_preflight_protocol}
               if self.local_preflight_protocol is not None else {}),
            "provenance": dict(self.provenance),
        })


@runtime_checkable
class DiscoveryExecutionProvider(Protocol):
    """Protocol implemented by trusted local or scheduler integrations."""

    @property
    def provider_id(self) -> str:
        """Return the stable provider identity persisted with the run."""

    def build(self, request: ExecutionBackendRequest) -> ExecutionBackendComponents:
        """Construct evaluators without launching jobs or mutating durable state."""


class LocalCommandExecutionProvider:
    """Run the command adapter locally through its hardened sandbox."""

    provider_id = "local-command"

    def build(self, request: ExecutionBackendRequest) -> ExecutionBackendComponents:
        """Build local command evaluators; no subprocess runs during this call."""
        if request.platform not in {"local", "local-command"}:
            raise ExecutionBackendError(
                f"local-command provider cannot execute platform {request.platform!r}"
            )
        if request.options:
            raise ExecutionBackendError("local-command backend does not accept options")
        trial = CommandRecipeTrialEvaluator(
            request.adapter,
            problem=request.problem,
            seed=request.seed,
            timeout_seconds=request.timeout_seconds,
        )
        phase = CommandRecipePhaseEvaluator(
            request.adapter,
            problem=request.problem,
            seed=request.seed,
            timeout_seconds=request.timeout_seconds,
        )
        return ExecutionBackendComponents(
            backend_id=self.provider_id,
            backend_version="1",
            trial_evaluator=trial,
            phase_evaluator=phase,
            execution_platform="local",
            scheduler_managed=False,
            resume_safe=True,
            provenance={
                "provider": "nvidia-tao-automl",
                "version": "0.1.0",
                "source": (
                    "built-in:tao_automl.discovery.execution:"
                    "LocalCommandExecutionProvider"
                ),
            },
        )


def _entry_points(name: str) -> tuple[metadata.EntryPoint, ...]:
    discovered = metadata.entry_points()
    if hasattr(discovered, "select"):
        return tuple(discovered.select(group=ENTRY_POINT_GROUP, name=name))
    return tuple(  # pragma: no cover - compatibility with old importlib metadata.
        item for item in discovered.get(ENTRY_POINT_GROUP, ()) if item.name == name
    )


def _plugin_provenance(entry_point: metadata.EntryPoint) -> Mapping[str, str]:
    distribution = getattr(entry_point, "dist", None)
    project = getattr(distribution, "name", None)
    version = getattr(distribution, "version", None)
    value = getattr(entry_point, "value", None)
    name = getattr(entry_point, "name", None)
    if not all(
        isinstance(item, str) and item.strip()
        for item in (project, version, value, name)
    ):
        raise ExecutionBackendError(
            "execution provider entry point lacks installed distribution provenance"
        )
    return {
        "provider": str(project),
        "version": str(version),
        "source": f"python-entry-point:{value}",
        "distribution_name": str(project),
        "distribution_version": str(version),
        "entry_point_group": ENTRY_POINT_GROUP,
        "entry_point_name": str(name),
        "entry_point_value": str(value),
    }


def load_execution_provider(name: str) -> tuple[DiscoveryExecutionProvider, Mapping[str, str]]:
    """Load exactly one installed provider by entry-point name.

    Arbitrary ``module:attribute`` strings are deliberately unsupported.  The
    package installer and its recorded distribution metadata form the trust
    boundary for provider code.
    """
    if not isinstance(name, str):
        raise ExecutionBackendError("execution provider name must be a string")
    normalized = name.strip().casefold()
    if not _PORTABLE_NAME.fullmatch(normalized):
        raise ExecutionBackendError("execution provider name must be portable")
    matches = _entry_points(normalized)
    if not matches:
        raise ExecutionBackendError(
            f"no installed Discovery execution provider named {normalized!r} "
            f"in entry-point group {ENTRY_POINT_GROUP!r}"
        )
    if len(matches) != 1:
        raise ExecutionBackendError(
            f"multiple Discovery execution providers are registered as {normalized!r}"
        )
    entry_point = matches[0]
    loaded = entry_point.load()
    provider = loaded() if isinstance(loaded, type) else loaded
    if not isinstance(provider, DiscoveryExecutionProvider):
        raise ExecutionBackendError(
            f"entry point {normalized!r} does not implement DiscoveryExecutionProvider"
        )
    provider_id = provider.provider_id
    if not isinstance(provider_id, str) or provider_id.strip().casefold() != normalized:
        raise ExecutionBackendError(
            "execution provider identity does not match its installed entry-point name"
        )
    return provider, _plugin_provenance(entry_point)


def build_execution_backend(
    request: ExecutionBackendRequest,
    *,
    provider_name: str | None = None,
    reconcile_on_resume: bool = True,
) -> ExecutionBackendComponents:
    """Resolve and build one operator-selected backend without launching work."""
    selected_value = provider_name or request.platform
    if not isinstance(selected_value, str):
        raise ExecutionBackendError("execution provider name must be a string")
    selected = selected_value.strip().casefold()
    if selected in {"local", "local-command"}:
        components = LocalCommandExecutionProvider().build(request)
    elif selected == "slurm":
        # The built-in provider imports tao-sdk only on its first execution or
        # reconciliation call. Merely compiling or dry-running a Discovery
        # plan therefore remains scheduler- and filesystem-side-effect free.
        from tao_automl.discovery.slurm_execution import (
            SlurmDiscoveryExecutionProvider,
        )

        components = SlurmDiscoveryExecutionProvider().build(request)
    else:
        provider, installed = load_execution_provider(selected)
        components = provider.build(request)
        if components.backend_id != provider.provider_id:
            raise ExecutionBackendError(
                "execution component identity differs from its provider identity"
            )
        actual = dict(components.provenance)
        if actual != dict(installed):
            raise ExecutionBackendError(
                "execution provider returned provenance that differs from its "
                "installed distribution"
            )
    if components.execution_platform != request.platform:
        raise ExecutionBackendError(
            "execution provider platform differs from the operator-selected platform"
        )
    if request.resume and components.scheduler_managed and reconcile_on_resume:
        reconcile_execution_backend(components)
    return components


def reconcile_execution_backend(
    components: ExecutionBackendComponents,
) -> ExecutionReconciliationReceipt:
    """Reconcile durable scheduler state and validate its idempotent receipt."""
    if not components.scheduler_managed or components.reconcile is None:
        raise ExecutionBackendError(
            "execution backend does not provide scheduler reconciliation"
        )
    receipt = components.reconcile()
    if not isinstance(receipt, ExecutionReconciliationReceipt):
        raise ExecutionBackendError(
            "scheduler reconciler must return ExecutionReconciliationReceipt"
        )
    if receipt.backend_id != components.backend_id:
        raise ExecutionBackendError(
            "scheduler reconciliation receipt belongs to a different backend"
        )
    return receipt


def execution_backend_manifest(
    request: ExecutionBackendRequest,
    components: ExecutionBackendComponents,
    *,
    provider_name: str | None = None,
) -> ExecutionBackendManifest:
    """Derive a canonical backend identity without retaining operator options."""
    selected_value = provider_name or request.platform
    if not isinstance(selected_value, str):
        raise ExecutionBackendError("execution provider name must be a string")
    selected = selected_value.strip().casefold()
    problem_fingerprint = getattr(request.problem, "canonical_fingerprint", None)
    adapter_spec = getattr(request.adapter, "spec", None)
    adapter_fingerprint = getattr(adapter_spec, "canonical_fingerprint", None)
    if not all(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
        for value in (problem_fingerprint, adapter_fingerprint)
    ):
        raise ExecutionBackendError(
            "backend manifests require typed problem and trainer-adapter fingerprints"
        )
    return ExecutionBackendManifest(
        manifest_version=1,
        platform=request.platform,
        provider_name=(
            "local-command" if selected in {"local", "local-command"} else selected
        ),
        backend_id=components.backend_id,
        backend_version=components.backend_version,
        scheduler_managed=components.scheduler_managed,
        resume_safe=components.resume_safe,
        reconciliation_protocol=components.reconciliation_protocol,
        provenance=components.provenance,
        options_fingerprint=canonical_hash(request.options),
        problem_fingerprint=problem_fingerprint,
        adapter_fingerprint=adapter_fingerprint,
        execution_seed=request.seed,
        timeout_seconds=request.timeout_seconds,
        feasibility_execution=components.feasibility_execution,
        remote_preflight_protocol=components.remote_preflight_protocol,
        local_preflight_protocol=components.local_preflight_protocol,
    )


__all__ = [
    "DiscoveryExecutionProvider",
    "ENTRY_POINT_GROUP",
    "LOGICAL_ATTEMPT_RECOVERY_PROTOCOL",
    "RECONCILIATION_PROTOCOL",
    "REMOTE_SANDBOX_PROTOCOL",
    "REMOTE_STAGED_SANDBOX_PROTOCOL",
    "REMOTE_SAME_USERNS_PROTOCOL",
    "LOCAL_SANDBOX_PROTOCOL",
    "ExecutionBackendComponents",
    "ExecutionBackendError",
    "ExecutionBackendManifest",
    "ExecutionBackendRequest",
    "ExecutionReconciliationReceipt",
    "LocalCommandExecutionProvider",
    "build_execution_backend",
    "execution_backend_manifest",
    "load_execution_provider",
    "reconcile_execution_backend",
    "validate_discovery_workspace",
]
