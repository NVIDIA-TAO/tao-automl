# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Built-in trusted TAO SDK SLURM execution for Discovery Mode.

The LLM-facing workflow can describe training intentions, but it never
constructs a scheduler command.  The hardened evaluator supplies an exact
``argv`` tuple and this module quotes that tuple with :func:`shlex.join`,
submits it through the TAO SDK, and durably binds the resulting scheduler job
to an authenticated request identity.

Construction is intentionally side-effect free.  Importing this module or
building a provider does not import the SLURM SDK, create a directory, open a
database, contact a cluster, or submit a job.  Those actions begin only when
``run`` or ``reconcile`` is called by an executing controller.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import secrets
import shlex
import sqlite3
import stat
import time
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from subprocess import TimeoutExpired
from types import MappingProxyType
from typing import Any, NoReturn

from tao_automl.discovery.bounded_subprocess import (
    DEFAULT_MAX_CAPTURE_BYTES,
    validate_capture_limit,
)
from tao_automl.discovery.execution import (
    LOGICAL_ATTEMPT_RECOVERY_PROTOCOL,
    RECONCILIATION_PROTOCOL,
    REMOTE_SANDBOX_PROTOCOL,
    ExecutionBackendComponents,
    ExecutionBackendError,
    ExecutionBackendRequest,
    ExecutionReconciliationReceipt,
)
from tao_automl.discovery.hpo_bridge import (
    CommandRecipePhaseEvaluator,
    CommandRecipeTrialEvaluator,
    CommandRunRequest,
    CommandRunResult,
    RetryableTrialError,
)
from tao_automl.discovery.gates import CommandResult
from tao_automl.discovery.recipe_execution import check_controller_handoff
from tao_automl.discovery import slurm_accounting, slurm_accounting_census, slurm_terminal_census
from tao_automl.discovery import slurm_terminal_census_v5
from tao_automl.discovery import slurm_terminal_census_v6
from tao_automl.discovery import slurm_admin_cancellation
from tao_automl.discovery.slurm_resource_observations import (
    PROTOCOL as TERMINAL_RESOURCE_OBSERVATIONS_PROTOCOL,
    terminal_resource_observations,
)
from tao_automl.discovery.remote_namespace import (
    PreparedRemoteNamespace,
    RemoteNamespaceDeclaration,
    RemoteNamespaceError,
    image_reference,
    DEVICE_BIND_SLOT,
)
from tao_automl.discovery.remote_staging import (
    prepare_stage_request, staging_options, validate_stage_receipt, validate_collection_receipt,
)
from tao_automl.discovery.remote_bootstrap import (
    PROTOCOL as SAME_USERNS_PROTOCOL, CONTROL_SOURCE_MODULES,
    CHECKPOINT_FEATURE, CHECKPOINT_SOURCE_MODULE, validate_admission_receipt, memory_observation,
    PHYSICAL_MAPPING_SOURCE_MODULE, allocation_mapping_profile,
    TRUSTED_SCHEDULER_MAPPING_FEATURE, TRUSTED_SCHEDULER_MAPPING_SOURCE_MODULE,
    TRUSTED_SCHEDULER_SET_FEATURE,
)
from tao_automl.discovery.schema import ResourceProfile, canonical_hash, canonical_json
from tao_automl.discovery.recovery import (
    DeferredSubmissionError, QueuedDeadlineError, NeverAllocatedInfrastructureError,
    TerminalInterruptionError, is_never_allocated_failure, DeferredObservationError,
    DeferredBackendIdentityError, DeferredTerminalObservationError,
    DeferredSubmissionReconciliationError,
)
from tao_automl.discovery import unsubmitted, slurm_host_deadline
from tao_automl.discovery.secure_io import open_directory_nofollow, ensure_directory_nofollow
from tao_automl.discovery.trusted_invocation import (
    TrustedFeasibilityRoute, TrustedFeasibilityContext, PreparedTrustedFeasibility,
    MAX_MANIFEST_BYTES, validate_manifest_bytes,
)


_OCI_DIGEST = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._:/-]*@sha256:[0-9a-f]{64}$"
)
_PORTABLE_OPTION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:,/@+-]*$")
_SECRET_NAME = re.compile(
    r"(?:^|_)(?:API_?KEY|AUTH|BEARER|CREDENTIALS?|PASSWORD|PASSWD|"
    r"PRIVATE_?KEY|SECRET|SESSION|TOKEN)(?:_|$)",
    re.IGNORECASE,
)
_SECRET_VALUE = re.compile(
    r"(?:-----BEGIN [A-Z ]*PRIVATE KEY-----|Bearer\s+[A-Za-z0-9._~+/=-]+|"
    r"\b(?:sk|gh[opusr])_[A-Za-z0-9_-]{12,}|\bAKIA[A-Z0-9]{16}\b|"
    r"[a-z][a-z0-9+.-]*://[^\s/:]+:[^\s/@]+@)",
    re.IGNORECASE,
)
_SECRET_ARGUMENT = re.compile(
    r"^--?(?:api-?key|auth|bearer|credentials?|password|passwd|"
    r"private-?key|secret|session|token)(?:=|$)",
    re.IGNORECASE,
)
_ALLOWED_OPTIONS = frozenset(
    {
        "trusted_feasibility_route",
        "account",
        "allowed_nodes",
        "memory_bytes_per_node",
        "cancellation_grace_seconds",
        "termination_policy",
        "terminal_observation_seconds",
        "resource_accounting_protocol",
        "resource_observation_protocol",
        "controller_queue_wait_seconds",
        "expected_backend_identity",
        "gpu_count",
        "image",
        "log_tail_lines",
        "max_cancel_attempts",
        "max_log_chars",
        "max_output_bytes",
        "max_resume_attempts",
        "num_nodes",
        "partition",
        "partition_routes",
        "poll_interval_seconds",
        "sdk_poll_interval_seconds",
        "shared_filesystem_paths",
        "remote_namespace",
        "image_identity",
        "staging",
    }
)

_PENDING_STATES = frozenset(
    {"created", "pending", "queued", "submitted", "configuring"}
)
_RUNNING_STATES = frozenset({"running", "completing"})
_SUCCESS_STATES = frozenset({"complete", "completed", "success", "succeeded"})
_ERROR_STATES = frozenset(
    {"error", "failed", "failure"}
)
_TIMEOUT_STATES = frozenset({"timeout", "timedout", "deadlineexceeded"})
_PREEMPTED_STATES = frozenset({"preempted", "preemption", "evicted"})
_CANCELED_STATES = frozenset({"canceled", "cancelled", "revoked"})

_REMOTE_ATTESTATION_CHECKS = frozenset(
    {
        "bubblewrap_available",
        "empty_root_supported",
        "network_namespace_supported",
        "pid_namespace_supported",
        "working_directory_enforced",
        "declared_mounts_present",
        "declared_mount_modes_enforced",
        "forbidden_control_paths_absent",
        "credential_shaped_environment_absent",
        "hardware_allocation_validated",
        "cpu_allocation_validated",
    }
)
_SDK_CAPABILITY_VERSION = 1
_SDK_CAPABILITY_FIELDS = frozenset(
    {
        "capability_version",
        "distribution",
        "version",
        "implementation",
        "sdk_source_sha256",
        "handler_source_sha256",
        "authenticated_execution_source_sha256",
        "strict_control_source_sha256",
        "source_revision",
        "authenticated_execution_protocols",
        "features",
    }
)
_REQUIRED_SDK_FEATURES = frozenset(
    {
        slurm_accounting.FEATURE,
        "absolute-deadline-bounded-cancellation-rpc",
        "absolute-deadline-bounded-observation-rpcs",
        "byte-bounded-job-logs",
        "caller-request-idempotency",
        "explicit-no-default-mounts",
        "independent-descriptor-state-files",
        "no-ambient-credentials",
        "same-job-remote-attestation",
        "scheduler-hard-time-limit",
        "scheduler-absolute-deadline",
        "scheduler-exact-cpu-envelope",
        "scheduler-resource-provenance",
        "same-job-cpu-allocation-attestation",
        "typed-terminal-cause",
        "no-hidden-scheduler-retries",
        "authenticated-guard-source-provenance",
        "no-sdk-owned-container-mounts",
        "optional-trusted-operator-termination-tail-declaration",
        "strict-batch-environment-scrub",
        "single-node-authenticated-execution-v1",
        "strict-direct-pinned-oci-image",
    }
)
_CANCELLATION_DEADLINE_PROTOCOL = "slurm-absolute-cancellation-deadline-v1"
_TERMINATION_TAIL_PROTOCOL = "slurm-operator-termination-tail-v1"
_STRICT_CONTROL_SOURCE_MODULES = frozenset(
    {
        "tao_sdk.artifacts",
        "tao_sdk.checkpoints",
        "tao_sdk.job_store",
        "tao_sdk.models",
        "tao_sdk.monitor",
        "tao_sdk.platforms.base",
        "tao_sdk.platforms.slurm.authenticated_execution",
        "tao_sdk.platforms.slurm.allocation_accounting",
        "tao_sdk.platforms.slurm.handler",
        "tao_sdk.platforms.slurm.sdk",
        "tao_sdk.spec_serialization",
    }
)
_V2_SOURCE_MODULES = _STRICT_CONTROL_SOURCE_MODULES | {
    "tao_sdk.platforms.slurm." + name for name in (
        "staged_protocol", "staged_files", "staged_remote", "staged_transport", "staged_api",
        "allocation_namespace", "allocation_cgroup", "allocation_observer", "allocation_contract",
        "allocation_wire", "allocation_bootstrap", "allocation_container", "allocation_host", "allocation_launcher",
    )
}
_V2_REQUIRED_FEATURES = (_REQUIRED_SDK_FEATURES - {
    "strict-direct-pinned-oci-image", "single-node-authenticated-execution-v1",
}) | {
    "strict-typed-immutable-image", "single-node-authenticated-execution-v2",
    "authenticated-staged-projections-v1", "bounded-content-stage-collect",
    "immutable-artifact-image", "allocated-physical-device-admission-v1",
}
_V3_SOURCE_MODULES = _V2_SOURCE_MODULES | CONTROL_SOURCE_MODULES
_V3_REQUIRED_FEATURES = (_V2_REQUIRED_FEATURES - {
    "single-node-authenticated-execution-v2", "allocated-physical-device-admission-v1",
}) | {
    "single-node-authenticated-execution-v3", "allocated-current-child-admission-v3",
    "mapped-zero-same-userns-private-proc-v1", "immutable-descriptor-locator-v3",
    "selected-only-kernel-hardware-oracle-v1", "pinned-readonly-runtime-overlays-v1",
}
_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_ATTESTATION_PREFIX = "tao-discovery-attestation"
_MAX_ATTESTATION_BYTES = 131_072
_MAX_RESOURCE_RECEIPT_BYTES = 262_144
_BWRAP_FLAGS = frozenset(
    {
        "--as-pid-1",
        "--clearenv",
        "--die-with-parent",
        "--new-session",
        "--unshare-net",
        "--unshare-pid",
    }
)
_BWRAP_ONE_ARGUMENT = frozenset(
    {"--chdir", "--dev", "--dir", "--proc", "--tmpfs"}
)
_BWRAP_TWO_ARGUMENTS = frozenset(
    {"--bind", "--dev-bind", "--ro-bind", "--setenv", "--symlink"}
)
_SYSTEM_PROJECTION_ROOTS = (
    Path("/usr"),
    Path("/bin"),
    Path("/sbin"),
    Path("/lib"),
    Path("/lib64"),
    Path("/etc"),
    Path("/dev"),
    Path("/proc"),
)


def _memory_bytes_per_node(value):
    """Validate an optional exact per-node RAM ceiling in whole mebibytes."""
    if value is not None and (type(value) is not int or not 2 ** 20 <= value <= 2 ** 50
                              or value % (2 ** 20)):
        raise ExecutionBackendError("memory_bytes_per_node must be a positive MiB-aligned integer at most 1 PiB")
    return value


def _allowed_nodes(value):
    """Canonicalize an explicit finite set of literal hostnames; never read ambient defaults."""
    if value is None:
        return None
    if type(value) not in (list, tuple) or not 1 <= len(value) <= 64:
        raise ExecutionBackendError("allowed_nodes must contain one through 64 literal hostnames")
    label = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    for name in value:
        if (type(name) is not str or len(name) > 253
                or re.fullmatch(label + r"(?:\." + label + r")*", name) is None):
            raise ExecutionBackendError("allowed_nodes requires lowercase literal DNS-style hostnames")
    if len(set(value)) != len(value):
        raise ExecutionBackendError("allowed_nodes must not contain duplicates")
    return tuple(sorted(value))


def _finite_positive(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExecutionBackendError(f"SLURM option {field!r} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ExecutionBackendError(
            f"SLURM option {field!r} must be finite and positive"
        )
    return result


def _positive_integer(value: Any, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ExecutionBackendError(
            f"SLURM option {field!r} must be a positive integer"
        )
    return value


def _validate_public_string(
    value: Any,
    *,
    field: str,
    required: bool = False,
) -> str | None:
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ExecutionBackendError(f"SLURM option {field!r} must be a string")
    result = value.strip()
    if "\x00" in result or "\n" in result or "\r" in result:
        raise ExecutionBackendError(
            f"SLURM option {field!r} contains invalid characters"
        )
    if _SECRET_VALUE.search(result):
        raise ExecutionBackendError(
            f"SLURM option {field!r} contains a credential-like value"
        )
    return result


def _walk_values(value: Any) -> Sequence[tuple[str | None, Any]]:
    result: list[tuple[str | None, Any]] = []

    def visit(item: Any, name: str | None = None, trail: tuple[str, ...] = ()) -> None:
        result.append((name, item))
        if isinstance(item, Mapping):
            # These keys are typed paths, not credential field names. Their
            # canonical path, exact row schema and content pins are validated
            # by RemoteNamespaceDeclaration below; values remain secret-scanned.
            inventory = trail in {
                ("remote_namespace", "files"), ("remote_namespace", "external_files"),
                ("remote_namespace", "controlled_inputs"),
            } or (len(trail) == 4 and trail[:2] == ("remote_namespace", "controlled_inputs")
                  and trail[-1] == "files")
            for key, child in item.items():
                if inventory:
                    result.append((None, str(key)))
                visit(child, None if inventory else str(key), (*trail, str(key)))
        elif isinstance(item, (tuple, list)):
            for child in item:
                visit(child, trail=trail)

    visit(value)
    return tuple(result)


def _partition_routes(value: Any) -> tuple[Mapping[str, Any], ...]:
    """Freeze unambiguous, operator-approved wall-time routes before submission."""
    if not isinstance(value, (tuple, list)) or len(value) > 16:
        raise ExecutionBackendError("partition_routes must be a list of at most 16 routes")
    result = []
    previous = 0
    for row in value:
        if not isinstance(row, Mapping) or set(row) != {"partition", "max_time_seconds"}:
            raise ExecutionBackendError("each partition route requires partition and max_time_seconds")
        partition, limit = row["partition"], row["max_time_seconds"]
        if type(partition) is not str or re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", partition) is None:
            raise ExecutionBackendError("each partition route requires one literal partition")
        if type(limit) is not int or not previous < limit <= 2**31 - 1:
            raise ExecutionBackendError("partition route limits must be positive, strictly increasing integers")
        result.append(MappingProxyType({"partition": partition, "max_time_seconds": limit}))
        previous = limit
    return tuple(result)


@dataclass(frozen=True, slots=True)
class SlurmExecutionOptions:
    """Strict, secret-free operator configuration for one SLURM workspace."""

    image: str
    partition: str | None = None
    account: str | None = None
    gpu_count: int = 1
    num_nodes: int = 1
    shared_filesystem_paths: tuple[Path, ...] = ()
    poll_interval_seconds: float = 5.0
    sdk_poll_interval_seconds: int = 30
    cancellation_grace_seconds: float = 30.0
    log_tail_lines: int = 200
    max_log_chars: int = 65_536
    max_output_bytes: int = DEFAULT_MAX_CAPTURE_BYTES
    expected_backend_identity: str | None = None
    max_resume_attempts: int = 8
    max_cancel_attempts: int = 2
    remote_namespace: RemoteNamespaceDeclaration | None = None
    image_identity: Mapping[str, Any] | None = None
    staging: Mapping[str, Any] | None = None
    trusted_feasibility_route: TrustedFeasibilityRoute | None = None
    controller_queue_wait_seconds: float = 0.0
    terminal_observation_seconds: float | None = None
    resource_accounting_protocol: str | None = None
    resource_observation_protocol: str | None = None
    allowed_nodes: tuple[str, ...] | None = None
    memory_bytes_per_node: int | None = None
    termination_policy: Mapping[str, Any] | None = None
    partition_routes: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        """Require explicit prospective acknowledgement for operational limits."""
        routes = _partition_routes(self.partition_routes)
        if routes and (type(self.partition) is not str
                       or re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", self.partition) is None):
            raise ExecutionBackendError("partition_routes require one explicit fallback partition")
        object.__setattr__(self, "partition_routes", routes)
        if self.resource_observation_protocol is not None:
            # Admit the observation protocol only with its complete prerequisite set.
            # pylint: disable-next=too-many-boolean-expressions
            if (self.resource_observation_protocol != TERMINAL_RESOURCE_OBSERVATIONS_PROTOCOL
                    or self.staging is None or self.remote_namespace is None
                    or self.resource_accounting_protocol is None
                    or not isinstance(self.image_identity, Mapping)
                    or self.image_identity.get("kind") != "artifact"):
                raise ExecutionBackendError(
                    "terminal resource observations require the supported protocol, "
                    "staging, complete accounting and a pinned image artifact"
                )
        if self.resource_accounting_protocol is not None:
            for name in ("partition", "account"):
                value = getattr(self, name)
                if value is not None and (
                    type(value) is not str
                    or re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value) is None
                ):
                    raise ExecutionBackendError(
                        f"SLURM complete-allocation accounting requires one literal {name}; "
                        "resolve scheduler lists before preparing the execution workspace"
                    )
        if self.termination_policy is not None:
            policy = self.termination_policy
            if (not isinstance(policy, Mapping)
                    or set(policy) != {"mode", "acknowledge_unbounded_scheduler_tail"}
                    or policy["mode"] != "operational"
                    or policy["acknowledge_unbounded_scheduler_tail"] is not True):
                raise ExecutionBackendError(
                    "operational termination_policy requires explicit acknowledgement "
                    "that scheduler allocation release has no guaranteed time bound"
                )
            object.__setattr__(self, "termination_policy", MappingProxyType(dict(policy)))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "SlurmExecutionOptions":
        """Validate operator options without filesystem or SDK side effects."""
        values = dict(raw)
        for name, value in _walk_values(values):
            if name is not None and _SECRET_NAME.search(name):
                raise ExecutionBackendError(
                    f"SLURM options contain a secret-like field: {name!r}"
                )
            if isinstance(value, str) and _SECRET_VALUE.search(value):
                label = name or "value"
                raise ExecutionBackendError(
                    f"SLURM option {label!r} contains a credential-like value"
                )
        unknown = sorted(set(values) - _ALLOWED_OPTIONS)
        if unknown:
            raise ExecutionBackendError(
                "unknown SLURM execution option(s): " + ", ".join(unknown)
            )
        if "cancellation_grace_seconds" not in values:
            raise ExecutionBackendError(
                "SLURM execution requires an operator-authored finite "
                "cancellation_grace_seconds bound"
            )
        queue_wait = values.get("controller_queue_wait_seconds", 0.0)
        if (isinstance(queue_wait, bool) or not isinstance(queue_wait, (int, float))
                or not math.isfinite(queue_wait) or not 0 <= queue_wait <= 86400):
            raise ExecutionBackendError("controller queue allowance must be finite and within zero to one day")
        observation = None
        accounting_protocol = values.get("resource_accounting_protocol")
        if accounting_protocol is not None and (type(accounting_protocol) is not str or accounting_protocol not in {
                slurm_accounting.PROTOCOL, slurm_accounting_census.PROTOCOL, slurm_terminal_census.PROTOCOL,
                slurm_terminal_census_v5.PROTOCOL, slurm_terminal_census_v6.PROTOCOL}):
            raise ExecutionBackendError("unsupported SLURM complete allocation accounting protocol")
        if "terminal_observation_seconds" in values:
            observation = _finite_positive(values["terminal_observation_seconds"],
                                           field="terminal_observation_seconds")
            if observation > 3600:
                raise ExecutionBackendError("terminal observation allowance must not exceed one hour")

        image = _validate_public_string(
            values.get("image"), field="image", required=True
        )
        assert image is not None
        image_identity = (json.loads(canonical_json(values["image_identity"]))
                          if "image_identity" in values else None)
        if image_identity is not None:
            try:
                if "remote_namespace" not in values or image_reference(image_identity) != image:
                    raise RemoteNamespaceError("image identity differs from remote execution option")
            except RemoteNamespaceError as exc:
                raise ExecutionBackendError(str(exc)) from exc
        elif _OCI_DIGEST.fullmatch(image) is None:
            raise ExecutionBackendError(
                "SLURM image must be an OCI reference pinned by @sha256:<64 hex>"
            )

        partition = _validate_public_string(values.get("partition"), field="partition")
        account = _validate_public_string(values.get("account"), field="account")
        for field_name, value in (("partition", partition), ("account", account)):
            if value is not None and _PORTABLE_OPTION.fullmatch(value) is None:
                raise ExecutionBackendError(
                    f"SLURM option {field_name!r} contains unsupported characters"
                )

        raw_paths = values.get("shared_filesystem_paths", ())
        if not isinstance(raw_paths, (tuple, list)) or any(
            not isinstance(item, str) or not item for item in raw_paths
        ):
            raise ExecutionBackendError(
                "SLURM option 'shared_filesystem_paths' must be a list of paths"
            )
        home = Path.home().resolve()
        paths: list[Path] = []
        for item in raw_paths:
            path = Path(item).expanduser()
            if not path.is_absolute():
                raise ExecutionBackendError(
                    "SLURM shared filesystem paths must be absolute"
                )
            resolved = path.resolve()
            if resolved in {Path("/"), home}:
                raise ExecutionBackendError(
                    "SLURM shared filesystem paths must be scoped below a root"
                )
            paths.append(resolved)

        expected_identity = _validate_public_string(
            values.get("expected_backend_identity"),
            field="expected_backend_identity",
        )
        gpu_count = _positive_integer(values.get("gpu_count", 1), field="gpu_count")
        num_nodes = _positive_integer(values.get("num_nodes", 1), field="num_nodes")
        if num_nodes != 1:
            raise ExecutionBackendError(
                "authenticated SLURM execution protocol v1 supports exactly one node"
            )
        try:
            max_output_bytes = validate_capture_limit(
                values.get("max_output_bytes", DEFAULT_MAX_CAPTURE_BYTES)
            )
        except ValueError as exc:
            raise ExecutionBackendError(
                "SLURM option 'max_output_bytes' is invalid"
            ) from exc
        try:
            namespace = (
                RemoteNamespaceDeclaration.from_mapping(values["remote_namespace"])
                if "remote_namespace" in values else None
            )
        except (RemoteNamespaceError, TypeError, ValueError) as exc:
            raise ExecutionBackendError("invalid protected remote namespace declaration") from exc
        if namespace is not None and expected_identity is None:
            raise ExecutionBackendError("remote namespace requires an explicit expected backend identity")
        if namespace is not None and namespace.to_dict()["image"] != image_identity:
            raise ExecutionBackendError("remote namespace and actual image identity differ")
        if namespace is not None and namespace.to_dict()["allocation_policy"] is not None:
            policy = namespace.to_dict()["allocation_policy"]
            cleanup = _finite_positive(values["cancellation_grace_seconds"], field="cancellation_grace_seconds")
            if gpu_count != policy.get("device_count", 1) or num_nodes != 1 or cleanup < policy["cleanup_seconds"]:
                raise ExecutionBackendError("allocation profile requires its exact GPU count, one node and reserved cleanup time")
            if namespace.to_dict()["version"] == 3 and cleanup < namespace.to_dict()["bootstrap_policy"]["cleanup_seconds"]:
                raise ExecutionBackendError("bootstrap cleanup exceeds the approved cancellation allowance")
        staging = None
        if namespace is not None or "staging" in values:
            try:
                if namespace is None:
                    raise RemoteNamespaceError("staging requires independently bound remote namespace")
                staging = staging_options(values.get("staging"))
            except RemoteNamespaceError as exc:
                raise ExecutionBackendError(str(exc)) from exc
        return cls(
            image=image,
            partition=partition,
            account=account,
            gpu_count=gpu_count,
            num_nodes=num_nodes,
            shared_filesystem_paths=tuple(dict.fromkeys(paths)),
            poll_interval_seconds=_finite_positive(
                values.get("poll_interval_seconds", 5.0),
                field="poll_interval_seconds",
            ),
            sdk_poll_interval_seconds=_positive_integer(
                values.get("sdk_poll_interval_seconds", 30),
                field="sdk_poll_interval_seconds",
            ),
            cancellation_grace_seconds=_finite_positive(
                values["cancellation_grace_seconds"],
                field="cancellation_grace_seconds",
            ),
            log_tail_lines=_positive_integer(
                values.get("log_tail_lines", 200), field="log_tail_lines"
            ),
            max_log_chars=_positive_integer(
                values.get("max_log_chars", 65_536), field="max_log_chars"
            ),
            max_output_bytes=max_output_bytes,
            expected_backend_identity=expected_identity,
            max_resume_attempts=_positive_integer(
                values.get("max_resume_attempts", 8),
                field="max_resume_attempts",
            ),
            max_cancel_attempts=_positive_integer(
                values.get("max_cancel_attempts", 2),
                field="max_cancel_attempts",
            ),
            remote_namespace=namespace,
            image_identity=image_identity,
            staging=staging,
            trusted_feasibility_route=(TrustedFeasibilityRoute.from_mapping(values["trusted_feasibility_route"])
                                       if "trusted_feasibility_route" in values else None),
            controller_queue_wait_seconds=float(queue_wait),
            terminal_observation_seconds=observation,
            resource_accounting_protocol=accounting_protocol,
            resource_observation_protocol=values.get("resource_observation_protocol"),
            allowed_nodes=_allowed_nodes(values.get("allowed_nodes")),
            memory_bytes_per_node=_memory_bytes_per_node(values.get("memory_bytes_per_node")),
            termination_policy=values.get("termination_policy"),
            partition_routes=values.get("partition_routes", ()),
        )

    def partition_for_time_limit(self, time_limit_seconds: float) -> str | None:
        """Choose once from the original request limit, never queue age or LLM output."""
        duration = _finite_positive(time_limit_seconds, field="partition request time limit")
        for route in self.partition_routes:
            if duration <= route["max_time_seconds"]:
                return route["partition"]
        return self.partition

    def identity_payload(self, workspace_root: Path) -> Mapping[str, Any]:
        """Return the complete immutable, secret-free configuration identity."""
        result = {
            "image": self.image,
            "partition": self.partition,
            "account": self.account,
            "gpu_count": self.gpu_count,
            "num_nodes": self.num_nodes,
            "shared_filesystem_paths": tuple(
                str(item) for item in self.shared_filesystem_paths
            ),
            "poll_interval_seconds": self.poll_interval_seconds,
            "sdk_poll_interval_seconds": self.sdk_poll_interval_seconds,
            "cancellation_grace_seconds": self.cancellation_grace_seconds,
            "log_tail_lines": self.log_tail_lines,
            "max_log_chars": self.max_log_chars,
            "max_output_bytes": self.max_output_bytes,
            "expected_backend_identity": self.expected_backend_identity,
            "max_resume_attempts": self.max_resume_attempts,
            "max_cancel_attempts": self.max_cancel_attempts,
            "workspace_root": str(workspace_root),
        }
        if self.remote_namespace is not None:
            result["remote_namespace"] = self.remote_namespace.to_dict()
            result["image_identity"] = self.image_identity
            result["staging"] = self.staging
        if self.trusted_feasibility_route is not None:
            result["trusted_feasibility_route"] = self.trusted_feasibility_route.to_dict()
        if self.controller_queue_wait_seconds:
            result["controller_queue_wait_seconds"] = self.controller_queue_wait_seconds
        if self.terminal_observation_seconds is not None:
            result["terminal_observation_seconds"] = self.terminal_observation_seconds
        if self.resource_accounting_protocol is not None:
            result["resource_accounting_protocol"] = self.resource_accounting_protocol
        if self.resource_observation_protocol is not None:
            result["resource_observation_protocol"] = self.resource_observation_protocol
        if self.allowed_nodes is not None:
            result["allowed_nodes"] = _allowed_nodes(self.allowed_nodes)
        if self.memory_bytes_per_node is not None:
            result["memory_bytes_per_node"] = _memory_bytes_per_node(self.memory_bytes_per_node)
        if self.termination_policy is not None:
            result["termination_policy"] = dict(self.termination_policy)
        if self.partition_routes:
            result["partition_routes"] = [dict(row) for row in self.partition_routes]
        return result

    def require_complete_accounting(self) -> None:
        """Legacy identities remain readable, but never authorize new execution."""
        if (type(self.resource_accounting_protocol) is not str
                or self.resource_accounting_protocol not in {
                    slurm_accounting.PROTOCOL, slurm_accounting_census.PROTOCOL, slurm_terminal_census.PROTOCOL,
                    slurm_terminal_census_v5.PROTOCOL, slurm_terminal_census_v6.PROTOCOL}):
            raise ExecutionBackendError(
                "Discovery execution requires resource_accounting_protocol="
                f"{slurm_accounting.PROTOCOL!r}, {slurm_accounting_census.PROTOCOL!r} or "
                f"{slurm_terminal_census.PROTOCOL!r}, {slurm_terminal_census_v5.PROTOCOL!r} or "
                f"{slurm_terminal_census_v6.PROTOCOL!r}; "
                "unsupported legacy accounting must "
                "retain its state and reservation, not relaunch or relabel"
            )

    @property
    def accounting_module(self) -> Any:
        """Select only the explicit fingerprinted protocol, never observed receipt shape."""
        self.require_complete_accounting()
        if self.resource_accounting_protocol == slurm_terminal_census_v6.PROTOCOL:
            return slurm_terminal_census_v6
        if self.resource_accounting_protocol == slurm_terminal_census_v5.PROTOCOL:
            return slurm_terminal_census_v5
        if self.resource_accounting_protocol == slurm_terminal_census.PROTOCOL:
            return slurm_terminal_census
        return (slurm_accounting_census if self.resource_accounting_protocol == slurm_accounting_census.PROTOCOL
                else slurm_accounting)


@dataclass(frozen=True, slots=True)
class _FilesystemProjection:
    """One exact host path projected into the outer scheduler container."""

    source: Path
    read_only: bool

    def record(self) -> Mapping[str, Any]:
        """Return the strict TAO SDK mount record and its enforced mode."""
        return {
            "source": str(self.source),
            "target": str(self.source),
            "read_only": self.read_only,
        }


class SlurmCommandRunner:
    """Submit evaluator-owned commands through TAO SDK with durable identity."""

    ledger_schema_version = "5"

    def __init__(
        self,
        *,
        workspace_root: Path,
        options: SlurmExecutionOptions,
        hardware_limits: Any,
        sdk_factory: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        remote_namespace: PreparedRemoteNamespace | None = None,
        trusted_feasibility_preparer: Any | None = None,
    ) -> None:
        # Retain the lexical identity until `_secure_state_root` authenticates
        # every component. Resolving here would hide an ancestor symlink from
        # the scheduler control-plane boundary.
        try:
            self.workspace_root = Path(
                os.path.abspath(os.fspath(Path(workspace_root).expanduser()))
            )
        except (OSError, TypeError, ValueError) as exc:
            raise ExecutionBackendError(
                "SLURM workspace root must be a valid filesystem path"
            ) from exc
        if (
            not self.workspace_root.is_absolute()
            or self.workspace_root == Path(self.workspace_root.anchor)
        ):
            raise ExecutionBackendError(
                "SLURM workspace root must be a non-root absolute path"
            )
        self.options = options
        queue_wait = options.controller_queue_wait_seconds
        if (isinstance(queue_wait, bool) or not isinstance(queue_wait, (int, float))
                or not math.isfinite(queue_wait) or not 0 <= queue_wait <= 86400):
            raise ExecutionBackendError("controller queue allowance must be finite and within zero to one day")
        if (options.remote_namespace is None) != (remote_namespace is None):
            raise ExecutionBackendError("remote namespace requires actual provider request binding")
        if remote_namespace is not None and remote_namespace.declaration != options.remote_namespace:
            raise ExecutionBackendError("prepared remote namespace differs from operator options")
        if remote_namespace is not None and json.loads(remote_namespace.binding_document)["workspace_root"] != str(
                self.workspace_root):
            raise ExecutionBackendError("prepared remote namespace belongs to another controller workspace")
        self.remote_namespace = remote_namespace
        self.trusted_feasibility_preparer = trusted_feasibility_preparer
        route = options.trusted_feasibility_route
        if (route is None) != (trusted_feasibility_preparer is None):
            raise ExecutionBackendError("trusted route requires the independently selected installed preparer")
        if route is not None:
            if (remote_namespace is None or remote_namespace.execution_protocol != SAME_USERNS_PROTOCOL
                    or remote_namespace.declaration.to_dict()["bootstrap_policy"]["version"] != 1
                    or getattr(trusted_feasibility_preparer, "identity", None)
                    != route.to_dict()["preparer_identity_sha256"]
                    or not callable(getattr(trusted_feasibility_preparer, "prepare", None))):
                raise ExecutionBackendError("trusted route requires ordinary v3 and exact installed preparer identity")
            # Identity alone does not prove that the installed implementation
            # came from the operator-pinned source location. Reject a relocated
            # or changed preparer before staging or paying for any other gates.
            try:
                route.authenticate_preparer(trusted_feasibility_preparer)
            except (OSError, TypeError, ValueError) as exc:
                raise ExecutionBackendError(
                    "trusted route preparer source authentication failed before execution"
                ) from exc
            self.ledger_schema_version = "6"
        if options.controller_queue_wait_seconds:
            self.ledger_schema_version = "7"
        self._sdk_factory = sdk_factory
        self._clock = clock
        self._wall_clock = (
            wall_clock
            if wall_clock is not None
            else (time.time if clock is time.monotonic else clock)
        )
        self._sleep = sleeper
        self._sdk: Any | None = None
        self._sdk_initialization_lock = threading.Lock()
        # The SDK receives a capability path below this descriptor.  Retain it
        # for exactly as long as the runner so later monitor-state writes do
        # not reopen a mutable ancestor pathname.
        self._sdk_state_directory_descriptor: int | None = None
        self._sdk_state_file_descriptors: tuple[int, ...] = ()
        self.state_root = (
            self.workspace_root / ".discovery-execution" / "slurm"
        )
        self.state_file = self.state_root / "tao-sdk-state.json"
        self.ledger_path = self.state_root / "command-ledger.sqlite3"
        self.authentication_key_path = self.state_root / "request-auth.key"
        self.attestation_root = self.state_root / "remote-attestations"
        sdk_database = self.state_file.with_suffix(".db")
        self._protected_paths = (
            self.state_root,
            self.workspace_root / "controller-state",
            self.workspace_root / "discovery.sqlite3",
            self.workspace_root / "discovery.sqlite3-wal",
            self.workspace_root / "discovery.sqlite3-shm",
        )
        self._forbidden_worker_paths = (
            self.authentication_key_path,
            self.ledger_path,
            Path(str(self.ledger_path) + "-wal"),
            Path(str(self.ledger_path) + "-shm"),
            self.state_file,
            sdk_database,
            Path(str(sdk_database) + "-wal"),
            Path(str(sdk_database) + "-shm"),
            self.workspace_root / "controller-state",
            self.workspace_root / "discovery.sqlite3",
            self.workspace_root / "discovery.sqlite3-wal",
            self.workspace_root / "discovery.sqlite3-shm",
        )
        self.hardware_contract = self._validate_hardware_limits(hardware_limits)
        for shared in self.options.shared_filesystem_paths:
            if self._paths_overlap(shared, self.workspace_root):
                raise ExecutionBackendError(
                    "SLURM shared filesystem roots must not encompass the Discovery "
                    "workspace or control-plane"
                )
        self.options_fingerprint = canonical_hash(
            {
                **dict(self.options.identity_payload(self.workspace_root)),
                "hardware_contract": self.hardware_contract,
            }
        )

    @property
    def supports_shared_execution_budget(self) -> bool:
        """Expose opt-in authenticated cumulative allocation accounting to the evaluator."""
        return self.options.controller_queue_wait_seconds > 0

    # ------------------------------------------------------------------
    # Lazy authority construction
    # ------------------------------------------------------------------

    def prepare_trusted_feasibility(self, context: TrustedFeasibilityContext) -> PreparedTrustedFeasibility | None:
        """Materialize only a pinned data preparer's exact per-attempt manifest."""
        # pylint: disable=too-many-boolean-expressions
        route = self.options.trusted_feasibility_route
        if route is None:
            return None
        if type(context) is not TrustedFeasibilityContext or self.remote_namespace is None:
            raise ExecutionBackendError("typed trusted gate context and ordinary namespace required")
        row = context.to_dict()
        if row["logical_attempt_id"] is None or row["logical_deadline_epoch_seconds"] <= self._wall_time():
            raise RetryableTrialError("trusted feasibility preparation has no remaining durable attempt")
        source = Path(row["bundle"]["isolated_source_path"])
        configuration = row["configuration"]
        # The durable ledger, not the caller's path, owns retry isolation.
        # Legacy attempts retain their original root; new attempts must use
        # exactly their authenticated namespace, never a sibling's directory.
        output = source.parent / "outputs" / "feasibility"
        namespace = self.feasibility_output_namespace(row["logical_attempt_id"])
        if namespace is not None:
            output = output / "attempts" / namespace
        config_controls = {name: pin for name, pin in row["bundle"]["compiler_control_hashes"].items()
                           if name in {"config/resolved_config.json", "config/resolved_config.yaml"}}
        if (source.parent.parent != self.workspace_root / "recipes" or source.name != "source"
                or source.resolve(strict=True) != source
                or Path(row["output_root"]) != output / "smoke"
                or len(config_controls) != 1 or canonical_hash({
                    "resolved_config": row["bundle"]["resolved_base_config"],
                    "serialized_sha256": configuration["sha256"]}) not in config_controls.values()
                or Path(configuration["path"]).parent != source.parent / "authenticated-config"):
            raise ExecutionBackendError("trusted feasibility context is outside its exact compiled recipe")
        route.authenticate_preparer(self.trusted_feasibility_preparer)
        context.authenticate_inputs()
        raw = self.trusted_feasibility_preparer.prepare(context)
        validate_manifest_bytes(raw, context)
        route.authenticate_preparer(self.trusted_feasibility_preparer)
        context.authenticate_inputs()
        if row["logical_deadline_epoch_seconds"] <= self._wall_time():
            raise RetryableTrialError("trusted preparation consumed its original absolute deadline")
        path = source.parent / "sandbox-manifests" / ("checkpoint-" + context.fingerprint + ".json")
        descriptor = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        namespace = self.remote_namespace.derive_trusted_feasibility(
            manifest=descriptor, module_sha256=route.to_dict()["checkpoint_module_sha256"])
        prepared = PreparedTrustedFeasibility(context, route.fingerprint, path, raw, namespace)
        connection = self._connect()
        try:
            self._transfer_state(connection, row["logical_attempt_id"], prepared.record(), kind="trusted-attempt")
        finally:
            connection.close()
        ensure_directory_nofollow(path.parent)
        directory = open_directory_nofollow(path.parent)
        try:
            try:
                target = os.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o400,
                                 dir_fd=directory)
            except FileExistsError:
                from tao_automl.discovery.remote_runtime_worker import read_regular
                if read_regular(str(path), maximum=MAX_MANIFEST_BYTES, contents=True, require_readonly=False) != raw:
                    raise ExecutionBackendError("existing trusted manifest differs; refusing overwrite") from None
            else:
                with os.fdopen(target, "wb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.fsync(directory)
        finally:
            os.close(directory)
        return prepared

    def _prepared_namespace(self, connection: sqlite3.Connection, request: CommandRunRequest,
                            preparation: PreparedTrustedFeasibility | None) -> PreparedRemoteNamespace | None:
        """Authenticate persisted preparation, not a caller's namespace or role string."""
        # pylint: disable=too-many-boolean-expressions
        if preparation is None:
            return self.remote_namespace
        route = self.options.trusted_feasibility_route
        if type(preparation) is not PreparedTrustedFeasibility or route is None or self.remote_namespace is None:
            raise ExecutionBackendError("trusted preparation was not enabled by this runner")
        row = preparation.context.to_dict()
        if (preparation.route_sha256 != route.fingerprint or row["logical_attempt_id"] != request.logical_attempt_id
                or row["logical_deadline_epoch_seconds"] != request.logical_deadline_epoch_seconds
                or row["cwd"] != str(request.cwd) or row["environment"] != dict(request.environment)
                or self._transfer_state(connection, request.logical_attempt_id, kind="trusted-attempt")
                != preparation.record()):
            raise ExecutionBackendError("trusted command differs from its durable gate-owned preparation")
        route.authenticate_preparer(self.trusted_feasibility_preparer)
        preparation.context.authenticate_inputs()
        validate_manifest_bytes(preparation.manifest, preparation.context)
        from tao_automl.discovery.remote_runtime_worker import read_regular
        if read_regular(str(preparation.manifest_path), maximum=MAX_MANIFEST_BYTES,
                        contents=True, require_readonly=False) != preparation.manifest:
            raise ExecutionBackendError("actual locally materialized manifest changed before staging")
        expected = self.remote_namespace.derive_trusted_feasibility(
            manifest={"path": str(preparation.manifest_path), "sha256": hashlib.sha256(preparation.manifest).hexdigest(),
                      "bytes": len(preparation.manifest)}, module_sha256=route.to_dict()["checkpoint_module_sha256"])
        if preparation.namespace != expected:
            raise ExecutionBackendError("trusted invocation changes more than its exact manifest/module addition")
        control = expected.authenticate_command(tuple(request.argv[-9:]), cwd=request.cwd)
        if control["argv"] != row["argv"]:
            raise ExecutionBackendError("trusted sandbox command differs from the prepared actual harness")
        return expected

    @staticmethod
    def _paths_overlap(left: Path, right: Path) -> bool:
        """Return whether either absolute path contains the other."""
        left = left.resolve()
        right = right.resolve()
        return left == right or left in right.parents or right in left.parents

    def _validate_hardware_limits(self, limits: Any) -> Mapping[str, Any]:
        """Bind scheduler allocation to an explicit, complete accelerator cap."""
        count = getattr(limits, "accelerator_count", None)
        accelerator_type = getattr(limits, "accelerator_type", None)
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count <= 0
        ):
            raise ExecutionBackendError(
                "SLURM execution requires a positive explicit hardware "
                "accelerator_count"
            )
        if not isinstance(accelerator_type, str) or not accelerator_type.strip():
            raise ExecutionBackendError(
                "SLURM execution requires an explicit hardware accelerator_type"
            )
        requested_total = self.options.gpu_count * self.options.num_nodes
        if requested_total > count:
            raise ExecutionBackendError(
                "SLURM requested accelerator allocation exceeds the compiled "
                "hardware limit"
            )
        cpu_count = getattr(limits, "cpu_count", None)
        if (
            isinstance(cpu_count, bool)
            or not isinstance(cpu_count, int)
            or cpu_count <= 0
        ):
            raise ExecutionBackendError(
                "SLURM execution requires a positive explicit hardware cpu_count"
            )
        optional_limits: dict[str, int | None] = {}
        for name in ("accelerator_memory_bytes", "cpu_memory_bytes", "disk_bytes"):
            value = getattr(limits, name, None)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ExecutionBackendError(
                    f"SLURM hardware limit {name!r} must be a non-negative integer"
                )
            optional_limits[name] = value
        memory = _memory_bytes_per_node(self.options.memory_bytes_per_node)
        if memory is not None:
            if (self.remote_namespace is None or self.remote_namespace.execution_protocol != SAME_USERNS_PROTOCOL
                    or self.options.num_nodes != 1 or type(optional_limits["cpu_memory_bytes"]) is not int
                    or memory > optional_limits["cpu_memory_bytes"]):
                raise ExecutionBackendError("per-node memory ceiling requires v3 and a matching hardware RAM limit")
            optional_limits["memory_bytes_per_node"] = memory
        return {
            "accelerator_type": accelerator_type.strip(),
            "maximum_accelerator_count": count,
            "gpu_count_per_node": self.options.gpu_count,
            "num_nodes": self.options.num_nodes,
            "requested_accelerator_count": requested_total,
            "cpu_count": cpu_count,
            **optional_limits,
        }

    def _wall_time(self) -> float:
        """Return a finite persistent-clock reading suitable for durable deadlines."""
        value = self._wall_clock()
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < 0
        ):
            raise ExecutionBackendError(
                "SLURM persistent wall clock returned an invalid value"
            )
        return float(value)

    def resource_upper_bound_seconds(
        self,
        *,
        time_limit_seconds: float,
        command_count: int,
    ) -> float:
        """Return the operator-approved scheduler envelope for commands."""
        # pylint: disable=too-many-boolean-expressions
        if (
            isinstance(time_limit_seconds, bool)
            or not isinstance(time_limit_seconds, (int, float))
            or not math.isfinite(float(time_limit_seconds))
            or time_limit_seconds <= 0
            or isinstance(command_count, bool)
            or not isinstance(command_count, int)
            or command_count < 0
        ):
            raise ExecutionBackendError(
                "SLURM resource upper bound requires a positive time limit "
                "and non-negative command count"
            )
        return command_count * (
            math.ceil(float(time_limit_seconds))
            + self.options.cancellation_grace_seconds
        )

    def _secure_state_root(self) -> None:
        try:
            descriptor = open_directory_nofollow(
                self.state_root, create=True, mode=stat.S_IRWXU
            )
        except OSError as exc:
            raise ExecutionBackendError(
                "SLURM execution state directory is unsafe"
            ) from exc
        try:
            metadata = os.fstat(descriptor)
            if (
                not stat.S_ISDIR(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
            ):
                raise ExecutionBackendError(
                    "SLURM execution state directory ownership is unsafe"
                )
            os.fchmod(descriptor, stat.S_IRWXU)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def _same_file_identity(
        left: os.stat_result, right: os.stat_result,
    ) -> bool:
        """Return whether two metadata records identify the same inode."""
        return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)

    def _validate_sdk_state_entry(
        self,
        state_descriptor: int,
        name: str,
        *,
        expected: os.stat_result | None = None,
        required: bool = False,
    ) -> os.stat_result | None:
        """Authenticate one SDK state name relative to the held state root."""
        try:
            metadata = os.stat(
                name,
                dir_fd=state_descriptor,
                follow_symlinks=False,
            )
        except FileNotFoundError as exc:
            if required:
                raise ExecutionBackendError(
                    "TAO SLURM SDK state file disappeared during construction"
                ) from exc
            return None
        except OSError as exc:
            raise ExecutionBackendError(
                "TAO SLURM SDK state file is unsafe"
            ) from exc
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or metadata.st_nlink != 1
        ):
            raise ExecutionBackendError(
                "TAO SLURM SDK state file is unsafe"
            )
        if expected is not None and not self._same_file_identity(
            metadata, expected
        ):
            raise ExecutionBackendError(
                "TAO SLURM SDK state identity changed during construction"
            )
        return metadata

    def _prepare_sdk_state_entries(
        self, state_descriptor: int,
    ) -> tuple[
        Mapping[str, os.stat_result | None],
        Mapping[str, int],
    ]:
        """Create private primary SDK files and snapshot every state identity."""
        sdk_database_name = self.state_file.with_suffix(".db").name
        primary_names = (self.state_file.name, sdk_database_name)
        snapshots: dict[str, os.stat_result | None] = {}
        descriptors: dict[str, int] = {}
        descriptor = -1
        prepared = False
        try:
            for name in primary_names:
                descriptor = os.open(
                    name,
                    os.O_RDWR
                    | os.O_CREAT
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_CLOEXEC", 0),
                    stat.S_IRUSR | stat.S_IWUSR,
                    dir_fd=state_descriptor,
                )
                metadata = os.fstat(descriptor)
                if (
                    not stat.S_ISREG(metadata.st_mode)
                    or metadata.st_uid != os.geteuid()
                    or metadata.st_nlink != 1
                ):
                    raise ExecutionBackendError(
                        "TAO SLURM SDK state file is unsafe"
                    )
                os.fchmod(descriptor, stat.S_IRUSR | stat.S_IWUSR)
                snapshots[name] = os.fstat(descriptor)
                descriptors[name] = descriptor
                descriptor = -1
            for name in (
                sdk_database_name + "-wal", sdk_database_name + "-shm"
            ):
                snapshots[name] = self._validate_sdk_state_entry(
                    state_descriptor, name
                )
            os.fsync(state_descriptor)
            prepared = True
            return MappingProxyType(snapshots), MappingProxyType(descriptors)
        except OSError as exc:
            raise ExecutionBackendError(
                "TAO SLURM SDK state file is unsafe"
            ) from exc
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            if not prepared:
                for opened in descriptors.values():
                    os.close(opened)

    def _verify_sdk_state_after_construction(
        self,
        state_descriptor: int,
        state_root_metadata: os.stat_result,
        snapshots: Mapping[str, os.stat_result | None],
    ) -> None:
        """Bind factory side effects to the same directory and file names."""
        try:
            lexical_descriptor = open_directory_nofollow(self.state_root)
        except OSError as exc:
            raise ExecutionBackendError(
                "SLURM SDK state directory identity changed during construction"
            ) from exc
        try:
            lexical_metadata = os.fstat(lexical_descriptor)
            if not self._same_file_identity(
                lexical_metadata, state_root_metadata
            ):
                raise ExecutionBackendError(
                    "SLURM SDK state directory identity changed during construction"
                )
        finally:
            os.close(lexical_descriptor)
        for name, expected in snapshots.items():
            self._validate_sdk_state_entry(
                state_descriptor,
                name,
                expected=expected,
                required=expected is not None,
            )

    def __del__(self) -> None:
        """Release the SDK state-directory capability at runner teardown."""
        descriptor = getattr(
            self, "_sdk_state_directory_descriptor", None
        )
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
            self._sdk_state_directory_descriptor = None
        for descriptor in getattr(self, "_sdk_state_file_descriptors", ()):
            try:
                os.close(descriptor)
            except OSError:
                pass
        self._sdk_state_file_descriptors = ()

    def _authentication_key(self) -> bytes:
        self._secure_state_root()
        try:
            state_descriptor = open_directory_nofollow(self.state_root)
        except OSError as exc:
            raise ExecutionBackendError(
                "SLURM execution state directory is unsafe"
            ) from exc
        key_name = self.authentication_key_path.name
        read_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        key_descriptor: int | None = None
        try:
            try:
                key_descriptor = os.open(
                    key_name, read_flags, dir_fd=state_descriptor
                )
            except FileNotFoundError:
                try:
                    descriptor = os.open(
                        key_name,
                        os.O_WRONLY
                        | os.O_CREAT
                        | os.O_EXCL
                        | getattr(os, "O_NOFOLLOW", 0),
                        stat.S_IRUSR | stat.S_IWUSR,
                        dir_fd=state_descriptor,
                    )
                except FileExistsError:
                    # A concurrent creator must pass the same descriptor-relative,
                    # no-follow validation as the original process.
                    pass
                else:
                    with os.fdopen(descriptor, "wb") as stream:
                        stream.write(secrets.token_bytes(32))
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.fsync(state_descriptor)
                key_descriptor = os.open(
                    key_name, read_flags, dir_fd=state_descriptor
                )
            metadata = os.fstat(key_descriptor)
            mode = stat.S_IMODE(metadata.st_mode)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
                or metadata.st_nlink != 1
                or mode & (stat.S_IRWXG | stat.S_IRWXO)
            ):
                raise ExecutionBackendError(
                    "SLURM request authentication key permissions are unsafe"
                )
            key = b""
            while len(key) <= 32:
                chunk = os.read(key_descriptor, 33 - len(key))
                if not chunk:
                    break
                key += chunk
        except OSError as exc:
            raise ExecutionBackendError(
                "SLURM request authentication key is unsafe"
            ) from exc
        finally:
            if key_descriptor is not None:
                os.close(key_descriptor)
            os.close(state_descriptor)
        if len(key) != 32:
            raise ExecutionBackendError(
                "SLURM request authentication key is invalid"
            )
        return key

    def _connect(self) -> sqlite3.Connection:
        self._secure_state_root()
        # Create and validate the signing key before opening mutable SQLite
        # state. Every command row is authenticated with this key.
        self._authentication_key()
        state_descriptor = -1
        ledger_descriptor = -1
        connection: sqlite3.Connection | None = None

        def validate_sidecars() -> None:
            for sidecar in (
                self.ledger_path.name + "-wal",
                self.ledger_path.name + "-shm",
            ):
                try:
                    sidecar_metadata = os.stat(
                        sidecar,
                        dir_fd=state_descriptor,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    continue
                if (
                    not stat.S_ISREG(sidecar_metadata.st_mode)
                    or sidecar_metadata.st_uid != os.geteuid()
                    or sidecar_metadata.st_nlink != 1
                ):
                    raise ExecutionBackendError(
                        "SLURM execution ledger sidecar is unsafe"
                    )

        def validate_ledger_name(expected: os.stat_result) -> None:
            try:
                current = os.stat(
                    self.ledger_path.name,
                    dir_fd=state_descriptor,
                    follow_symlinks=False,
                )
            except OSError as exc:
                raise ExecutionBackendError(
                    "SLURM execution ledger is unsafe"
                ) from exc
            if (
                not stat.S_ISREG(current.st_mode)
                or current.st_uid != os.geteuid()
                or current.st_nlink != 1
                or (current.st_dev, current.st_ino)
                != (expected.st_dev, expected.st_ino)
            ):
                raise ExecutionBackendError(
                    "SLURM execution ledger identity changed during open"
                )

        try:
            state_descriptor = open_directory_nofollow(self.state_root)
            validate_sidecars()
            ledger_descriptor = os.open(
                self.ledger_path.name,
                os.O_RDWR
                | os.O_CREAT
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0),
                stat.S_IRUSR | stat.S_IWUSR,
                dir_fd=state_descriptor,
            )
            ledger_metadata = os.fstat(ledger_descriptor)
            if (
                not stat.S_ISREG(ledger_metadata.st_mode)
                or ledger_metadata.st_uid != os.geteuid()
                or ledger_metadata.st_nlink != 1
            ):
                raise ExecutionBackendError(
                    "SLURM execution ledger ownership is unsafe"
                )
            os.fchmod(ledger_descriptor, stat.S_IRUSR | stat.S_IWUSR)
            connection = sqlite3.connect(
                f"/proc/self/fd/{ledger_descriptor}", timeout=30.0
            )
            # sqlite3 opened the held inode rather than a mutable pathname.
            # Require the lexical control-plane name to still identify that
            # inode before any PRAGMA or schema write.
            validate_ledger_name(ledger_metadata)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            validate_ledger_name(ledger_metadata)
            validate_sidecars()
        except OSError as exc:
            if connection is not None:
                connection.close()
            raise ExecutionBackendError(
                "SLURM execution ledger is unsafe"
            ) from exc
        except BaseException:
            if connection is not None:
                connection.close()
            raise
        finally:
            if ledger_descriptor >= 0:
                os.close(ledger_descriptor)
            if state_descriptor >= 0:
                os.close(state_descriptor)
        assert connection is not None
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS logical_attempts (
                attempt_id TEXT PRIMARY KEY,
                time_limit_seconds REAL NOT NULL,
                created_at_epoch REAL NOT NULL,
                deadline_epoch REAL NOT NULL,
                row_hmac TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS command_runs (
                request_id TEXT PRIMARY KEY,
                logical_attempt_id TEXT,
                request_digest TEXT NOT NULL,
                contract_digest TEXT NOT NULL,
                capability_digest TEXT NOT NULL,
                attestation_digest TEXT,
                resource_receipt_json TEXT,
                resource_receipt_digest TEXT,
                sdk_job_id TEXT,
                backend_job_id TEXT,
                state TEXT NOT NULL,
                returncode INTEGER,
                timed_out INTEGER NOT NULL DEFAULT 0,
                created_at_epoch REAL NOT NULL,
                deadline_epoch REAL NOT NULL,
                time_limit_seconds REAL NOT NULL,
                cancellation_deadline_epoch REAL,
                terminal_at_epoch REAL,
                resume_attempts INTEGER NOT NULL DEFAULT 0,
                cancel_attempts INTEGER NOT NULL DEFAULT 0,
                gpu_count INTEGER NOT NULL,
                num_nodes INTEGER NOT NULL,
                max_output_bytes INTEGER NOT NULL,
                revision INTEGER NOT NULL,
                row_hmac TEXT NOT NULL
            );
            """
        )
        try:
            expected_attempt_columns = (
                "attempt_id", "time_limit_seconds", "created_at_epoch",
                "deadline_epoch", "row_hmac",
            )
            actual_attempt_columns = tuple(
                row["name"]
                for row in connection.execute("PRAGMA table_info(logical_attempts)")
            )
            if actual_attempt_columns != expected_attempt_columns:
                raise ExecutionBackendError(
                    "SLURM logical-attempt ledger schema is absent or ambiguous"
                )
            expected_columns = (
                "request_id", "logical_attempt_id", "request_digest", "contract_digest",
                "capability_digest", "attestation_digest",
                "resource_receipt_json", "resource_receipt_digest",
                "sdk_job_id", "backend_job_id", "state",
                "returncode", "timed_out", "created_at_epoch", "deadline_epoch",
                "time_limit_seconds",
                "cancellation_deadline_epoch", "terminal_at_epoch",
                "resume_attempts", "cancel_attempts", "gpu_count", "num_nodes",
                "max_output_bytes", "revision", "row_hmac",
            )
            actual_columns = tuple(
                row["name"]
                for row in connection.execute("PRAGMA table_info(command_runs)")
            )
            if actual_columns != expected_columns:
                raise ExecutionBackendError(
                    "SLURM command ledger schema is absent, legacy, or ambiguous"
                )
            with connection:
                expected = {
                    "schema_version": self.ledger_schema_version,
                    "options_fingerprint": self.options_fingerprint,
                }
                for key, value in expected.items():
                    row = connection.execute(
                        "SELECT value FROM metadata WHERE key = ?", (key,)
                    ).fetchone()
                    if row is None:
                        connection.execute(
                            "INSERT INTO metadata(key, value) VALUES (?, ?)",
                            (key, value),
                        )
                    elif row["value"] != value:
                        raise ExecutionBackendError(
                            "SLURM workspace execution options or ledger schema changed"
                        )
        except BaseException:
            connection.close()
            raise
        return connection

    def _logical_attempt_hmac(self, payload: Mapping[str, Any]) -> str:
        return hmac.new(
            self._authentication_key(),
            canonical_json(payload).encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def prepare_logical_attempt(
        self, attempt_id: str, time_limit_seconds: float,
        *, isolate_feasibility_outputs: bool = False,
    ) -> tuple[float, float]:
        """Create or authenticate one scheduler-side shared command deadline."""
        # Reuse the typed request's portable identity and duration validation.
        if (
            not isinstance(attempt_id, str)
            or not attempt_id
            or any(
                character not in
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
                for character in attempt_id
            )
        ):
            raise ExecutionBackendError(
                "SLURM logical attempt ID must be a portable name"
            )
        duration = _finite_positive(
            time_limit_seconds, field="logical_attempt_time_limit_seconds"
        )
        if type(isolate_feasibility_outputs) is not bool:
            raise ExecutionBackendError("feasibility output isolation must be explicit")
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM logical_attempts WHERE attempt_id = ?",
                (attempt_id,),
            ).fetchone()
            if row is None:
                created = self._wall_time()
                payload = {
                    "attempt_id": attempt_id,
                    "time_limit_seconds": duration,
                    "created_at_epoch": created,
                    "deadline_epoch": created + duration + self.options.controller_queue_wait_seconds,
                }
                connection.execute(
                    "INSERT INTO logical_attempts VALUES (?, ?, ?, ?, ?)",
                    (*payload.values(), self._logical_attempt_hmac(payload)),
                )
                if isolate_feasibility_outputs:
                    self._transfer_state(connection, attempt_id, {
                        "version": 1, "logical_attempt_id": attempt_id,
                        "namespace": canonical_hash(payload),
                    }, kind="feasibility-output-namespace")
                connection.commit()
                deadline = float(payload["deadline_epoch"])
            else:
                payload = {
                    "attempt_id": row["attempt_id"],
                    "time_limit_seconds": row["time_limit_seconds"],
                    "created_at_epoch": row["created_at_epoch"],
                    "deadline_epoch": row["deadline_epoch"],
                }
                recorded = row["row_hmac"]
                expected = self._logical_attempt_hmac(payload)
                if (
                    not isinstance(recorded, str)
                    or not hmac.compare_digest(recorded, expected)
                    or float(row["time_limit_seconds"]) != duration
                ):
                    raise ExecutionBackendError(
                        "SLURM logical-attempt deadline authentication failed"
                    )
                connection.commit()
                deadline = float(row["deadline_epoch"])
            if self._wall_time() >= deadline:
                raise RetryableTrialError(
                    "SLURM logical-attempt deadline is exhausted; a fresh "
                    "budget allocation is required"
                )
            return duration, deadline
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise
        finally:
            connection.close()

    def feasibility_output_namespace(self, attempt_id: str) -> str | None:
        """Read the authenticated output scope; legacy attempts keep their paths."""
        connection = self._connect()
        try:
            row = connection.execute("SELECT * FROM logical_attempts WHERE attempt_id=?", (attempt_id,)).fetchone()
            if row is None:
                raise ExecutionBackendError("feasibility output scope has no logical attempt")
            payload = {name: row[name] for name in (
                "attempt_id", "time_limit_seconds", "created_at_epoch", "deadline_epoch")}
            if not hmac.compare_digest(row["row_hmac"], self._logical_attempt_hmac(payload)):
                raise ExecutionBackendError("feasibility output scope has an invalid logical attempt")
            value = self._transfer_state(connection, attempt_id, kind="feasibility-output-namespace")
            if value is None:
                return None
            expected = {"version": 1, "logical_attempt_id": attempt_id, "namespace": canonical_hash(payload)}
            if value != expected:
                raise ExecutionBackendError("feasibility output namespace changed")
            return value["namespace"]
        finally:
            connection.close()

    @staticmethod
    def _row_payload(row: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return every mutable ledger field covered by its HMAC."""
        return {
            name: row[name]
            for name in (
                "request_id", "logical_attempt_id", "request_digest", "contract_digest",
                "capability_digest", "attestation_digest",
                "resource_receipt_json", "resource_receipt_digest",
                "sdk_job_id", "backend_job_id", "state",
                "returncode", "timed_out", "created_at_epoch", "deadline_epoch",
                "time_limit_seconds",
                "cancellation_deadline_epoch", "terminal_at_epoch",
                "resume_attempts", "cancel_attempts", "gpu_count", "num_nodes",
                "max_output_bytes", "revision",
            )
        }

    def _row_hmac(self, row: Mapping[str, Any]) -> str:
        encoded = canonical_json(self._row_payload(row)).encode("utf-8")
        return hmac.new(
            self._authentication_key(), encoded, hashlib.sha256
        ).hexdigest()

    def _verify_row(self, row: sqlite3.Row | Mapping[str, Any]) -> sqlite3.Row | Mapping[str, Any]:
        """Fail closed whenever a durable command row lacks a valid HMAC."""
        try:
            expected = self._row_hmac(row)
            recorded = row["row_hmac"]
            digests = (
                row["request_id"], row["request_digest"],
                row["contract_digest"], row["capability_digest"], recorded,
            )
            if any(
                not isinstance(value, str)
                or re.fullmatch(r"[0-9a-f]{64}", value) is None
                for value in digests
            ):
                raise ValueError("invalid digest field")
            if not hmac.compare_digest(recorded, expected):
                raise ValueError("HMAC mismatch")
            for name in ("attestation_digest", "resource_receipt_digest"):
                value = row[name]
                if value is not None and (
                    not isinstance(value, str) or _DIGEST.fullmatch(value) is None
                ):
                    raise ValueError(f"invalid {name}")
            resource_json = row["resource_receipt_json"]
            resource_digest = row["resource_receipt_digest"]
            if (resource_json is None) != (resource_digest is None):
                raise ValueError("incomplete resource receipt")
            if resource_json is not None:
                if (
                    not isinstance(resource_json, str)
                    or len(resource_json.encode("utf-8")) > _MAX_RESOURCE_RECEIPT_BYTES
                    or canonical_hash(json.loads(resource_json)) != resource_digest
                ):
                    raise ValueError("invalid resource receipt")
            if row["timed_out"] not in {0, 1}:
                raise ValueError("invalid timed_out marker")
            logical_attempt_id = row["logical_attempt_id"]
            if logical_attempt_id is not None and (
                not isinstance(logical_attempt_id, str)
                or not logical_attempt_id
                or any(
                    character not in
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
                    for character in logical_attempt_id
                )
            ):
                raise ValueError("invalid logical_attempt_id")
            for name in (
                "resume_attempts", "cancel_attempts", "gpu_count", "num_nodes",
                "max_output_bytes", "revision",
            ):
                value = row[name]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"invalid {name}")
            if row["num_nodes"] <= 0 or row["revision"] <= 0:
                raise ValueError("invalid positive counter")
            if (
                row["gpu_count"] != self.options.gpu_count
                or row["num_nodes"] != self.options.num_nodes
            ):
                raise ValueError("allocation differs from options")
            validate_capture_limit(row["max_output_bytes"])
            if row["max_output_bytes"] > self.options.max_output_bytes:
                raise ValueError("output limit exceeds configured ceiling")
            created = float(row["created_at_epoch"])
            deadline = float(row["deadline_epoch"])
            time_limit = float(row["time_limit_seconds"])
            if not all(
                math.isfinite(value) and value >= 0
                for value in (created, deadline, time_limit)
            ) or time_limit <= 0:
                raise ValueError("invalid durable clock")
            if deadline <= created:
                raise ValueError("deadline does not follow creation")
            for name in ("cancellation_deadline_epoch", "terminal_at_epoch"):
                value = row[name]
                if value is not None and (
                    not math.isfinite(float(value)) or float(value) < created
                ):
                    raise ValueError(f"invalid {name}")
        except (KeyError, TypeError, ValueError) as exc:
            raise ExecutionBackendError(
                "SLURM command ledger row authentication failed"
            ) from exc
        return row

    def _rows(
        self, connection: sqlite3.Connection, query: str, parameters: tuple[Any, ...] = (),
    ) -> tuple[sqlite3.Row, ...]:
        rows = tuple(connection.execute(query, parameters).fetchall())
        for row in rows:
            self._verify_row(row)
        return rows

    def _make_sdk(self) -> Any:
        """Construct the SDK once, at first scheduler operation only."""
        with self._sdk_initialization_lock:
            return self._make_sdk_unlocked()

    def _make_sdk_unlocked(self) -> Any:
        """Construct under the process-local initialization lock."""
        if self._sdk is not None:
            return self._sdk
        self._secure_state_root()
        state_descriptor = -1
        state_file_descriptors: Mapping[str, int] = {}
        retain_state_file_descriptors = False
        sdk: Any | None = None
        try:
            state_descriptor = open_directory_nofollow(self.state_root)
        except OSError as exc:
            raise ExecutionBackendError(
                "SLURM execution state directory is unsafe"
            ) from exc
        try:
            state_root_metadata = os.fstat(state_descriptor)
            snapshots, state_file_descriptors = self._prepare_sdk_state_entries(
                state_descriptor
            )
            proc_directory = Path(f"/proc/self/fd/{state_descriptor}")
            try:
                proc_metadata = os.stat(proc_directory)
            except OSError as exc:
                raise ExecutionBackendError(
                    "SLURM requires descriptor-backed SDK state paths"
                ) from exc
            if not self._same_file_identity(proc_metadata, state_root_metadata):
                raise ExecutionBackendError(
                    "SLURM SDK state descriptor alias is invalid"
                )
            factory = self._sdk_factory
            if factory is None:
                try:
                    from tao_sdk.platforms.slurm import SlurmSDK
                except ImportError as exc:  # pragma: no cover - environment dependent.
                    raise ExecutionBackendError(
                        "TAO SLURM SDK is unavailable; install "
                        "nvidia-tao-automl[slurm]"
                    ) from exc
                factory = SlurmSDK
            monitor_descriptor = state_file_descriptors[self.state_file.name]
            database_name = self.state_file.with_suffix(".db").name
            database_descriptor = state_file_descriptors[database_name]
            for descriptor, expected in (
                (monitor_descriptor, snapshots[self.state_file.name]),
                (database_descriptor, snapshots[database_name]),
            ):
                proc_metadata = os.stat(f"/proc/self/fd/{descriptor}")
                if (
                    expected is None
                    or not self._same_file_identity(proc_metadata, expected)
                ):
                    raise ExecutionBackendError(
                        "SLURM SDK state file descriptor alias is invalid"
                    )
            try:
                sdk = factory(
                    state_file=f"/proc/self/fd/{monitor_descriptor}",
                    state_database_file=f"/proc/self/fd/{database_descriptor}",
                    poll_interval=self.options.sdk_poll_interval_seconds,
                )
            except TypeError as exc:
                if "state_database_file" not in str(exc):
                    raise
                raise ExecutionBackendError(
                    "TAO SLURM SDK lacks descriptor-anchored state support"
                ) from exc
            self._verify_sdk_state_after_construction(
                state_descriptor, state_root_metadata, snapshots
            )
            self._sdk = sdk
            self._sdk_state_directory_descriptor = state_descriptor
            self._sdk_state_file_descriptors = tuple(
                state_file_descriptors.values()
            )
            state_descriptor = -1
            retain_state_file_descriptors = True
            return sdk
        except BaseException:
            # A real SDK starts its monitor in the constructor. If a post-open
            # identity check rejects it, stop those best-effort internals before
            # dropping the untrusted instance and directory capability.
            monitor = getattr(sdk, "_monitor", None)
            stop = getattr(monitor, "stop", None)
            if callable(stop):
                try:
                    stop()
                except Exception:  # pragma: no cover - defensive cleanup.
                    pass
            store = getattr(sdk, "_store", None)
            close = getattr(store, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # pragma: no cover - defensive cleanup.
                    pass
            raise
        finally:
            if state_descriptor >= 0:
                os.close(state_descriptor)
            if not retain_state_file_descriptors:
                for descriptor in state_file_descriptors.values():
                    os.close(descriptor)

    @staticmethod
    def _sdk_backend_identity(sdk: Any) -> str:
        getter = getattr(sdk, "get_backend_identity", None)
        if not callable(getter):
            raise ExecutionBackendError(
                "TAO SLURM SDK lacks the public backend identity contract"
            )
        cause = None
        # This public SDK operation is read-only. A fresh controller must not
        # abandon durable work on one transient identity lookup failure, nor
        # accept an old cached identity as a substitute. Retry only this lookup,
        # finitely; never retry create_job or an ambiguous scheduler write here.
        # A nonempty mismatching identity is returned immediately and refused by
        # _bind_backend, rather than being retried until a desirable value appears.
        for _attempt in range(3):
            try:
                identity = getter()
            except Exception as exc:
                cause = exc
                continue
            if isinstance(identity, str) and identity.strip():
                return identity.strip()
        raise DeferredBackendIdentityError(
            "TAO SLURM backend identity is unavailable after three read-only lookups; "
            "retain existing work and retry identity verification before any scheduler operation"
        ) from cause

    def _bind_backend(self, connection: sqlite3.Connection, sdk: Any) -> str:
        identity = self._sdk_backend_identity(sdk)
        expected = self.options.expected_backend_identity
        if expected is not None and not hmac.compare_digest(identity, expected):
            raise ExecutionBackendError(
                "TAO SLURM backend identity differs from operator configuration"
            )
        identity_digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        with connection:
            row = connection.execute(
                "SELECT value FROM metadata WHERE key = 'backend_identity_sha256'"
            ).fetchone()
            if row is None:
                connection.execute(
                    "INSERT INTO metadata(key, value) VALUES "
                    "('backend_identity_sha256', ?)",
                    (identity_digest,),
                )
            elif not hmac.compare_digest(row["value"], identity_digest):
                raise ExecutionBackendError(
                    "TAO SLURM backend identity differs from the workspace ledger"
                )
        return identity_digest

    def _validated_sdk_capability(
        self, connection: sqlite3.Connection, sdk: Any,
        *, remote_directory_inputs: bool = False, checkpoint: bool | None = None,
    ) -> tuple[Mapping[str, Any], str, Mapping[str, Any]]:
        """Require and durably bind the exact strict SDK implementation."""
        # pylint: disable=too-many-boolean-expressions
        getter = getattr(sdk, "get_execution_capabilities", None)
        if not callable(getter):
            raise ExecutionBackendError(
                "TAO SLURM SDK lacks authenticated execution capability negotiation"
            )
        same_userns = self.remote_namespace is not None and self.remote_namespace.execution_protocol == SAME_USERNS_PROTOCOL
        mapping_profile = (allocation_mapping_profile(
            self.remote_namespace.declaration.to_dict()["allocation_policy"]) if same_userns else None)
        delegated = mapping_profile in {TRUSTED_SCHEDULER_MAPPING_FEATURE, TRUSTED_SCHEDULER_SET_FEATURE}
        mapped = mapping_profile is not None
        checkpoint_resume = (same_userns
                             and self.remote_namespace.declaration.to_dict()["bootstrap_policy"]["version"] == 2)
        if checkpoint is not None:
            checkpoint_resume = checkpoint
        try:
            if mapped:
                opt_in = "trusted_scheduler_gpu_mapping" if delegated else "physical_gpu_mapping"
                arguments = {"protocol": self.remote_namespace.execution_protocol, opt_in: True}
                if checkpoint_resume:
                    arguments["checkpoint_resume"] = True
                raw = getter(**arguments)
            elif checkpoint_resume:
                raw = getter(protocol=self.remote_namespace.execution_protocol, checkpoint_resume=True)
            else:
                raw = getter() if self.remote_namespace is None else getter(protocol=self.remote_namespace.execution_protocol)
        except Exception as exc:
            raise RetryableTrialError(
                "TAO SLURM SDK capability negotiation is unavailable"
            ) from exc
        if not isinstance(raw, Mapping) or set(raw) != _SDK_CAPABILITY_FIELDS:
            raise ExecutionBackendError(
                "TAO SLURM SDK returned an invalid execution capability schema"
            )
        try:
            capability = json.loads(canonical_json(raw))
        except (TypeError, ValueError) as exc:
            raise ExecutionBackendError(
                "TAO SLURM SDK capability record is not canonical JSON"
            ) from exc
        strings = (
            "distribution", "version", "implementation", "source_revision",
            "sdk_source_sha256", "handler_source_sha256",
            "authenticated_execution_source_sha256",
        )
        if any(not isinstance(capability[name], str) for name in strings):
            raise ExecutionBackendError(
                "TAO SLURM SDK capability provenance contains invalid fields"
            )
        if any(
            not capability[name].strip()
            for name in ("distribution", "version", "implementation")
        ):
            raise ExecutionBackendError(
                "TAO SLURM SDK capability provenance is incomplete"
            )
        if any(
            _DIGEST.fullmatch(capability[name]) is None
            for name in (
                "sdk_source_sha256", "handler_source_sha256",
                "authenticated_execution_source_sha256",
            )
        ):
            raise ExecutionBackendError(
                "TAO SLURM SDK capability source hashes are invalid"
            )
        strict_sources = capability["strict_control_source_sha256"]
        expected_sources = (_V3_SOURCE_MODULES if same_userns else
                            _STRICT_CONTROL_SOURCE_MODULES if self.remote_namespace is None else _V2_SOURCE_MODULES)
        if checkpoint_resume:
            expected_sources = expected_sources | {CHECKPOINT_SOURCE_MODULE}
        if mapped:
            expected_sources = expected_sources | {PHYSICAL_MAPPING_SOURCE_MODULE}
        if delegated:
            expected_sources = expected_sources | {TRUSTED_SCHEDULER_MAPPING_SOURCE_MODULE}
        # A successor SDK declares this exact extra executable even for its v2
        # API path. No arbitrary extra source or implicit receipt downgrade is accepted.
        if (isinstance(capability.get("features"), list)
                and slurm_accounting_census.FEATURE in capability["features"]):
            expected_sources = expected_sources | {"tao_sdk.platforms.slurm.allocation_census"}
        if (isinstance(capability.get("features"), list)
                and slurm_terminal_census.FEATURE in capability["features"]):
            expected_sources = expected_sources | {"tao_sdk.platforms.slurm.terminal_census"}
        if (isinstance(capability.get("features"), list)
                and slurm_terminal_census_v5.FEATURE in capability["features"]):
            expected_sources = expected_sources | {"tao_sdk.platforms.slurm.terminal_census_v5"}
        if (isinstance(capability.get("features"), list)
                and slurm_terminal_census_v6.FEATURE in capability["features"]):
            expected_sources = expected_sources | {"tao_sdk.platforms.slurm.terminal_census_v6"}
        if (
            not isinstance(strict_sources, Mapping)
            or set(strict_sources) != expected_sources
            or any(
                not isinstance(value, str) or _DIGEST.fullmatch(value) is None
                for value in strict_sources.values()
            )
        ):
            raise ExecutionBackendError(
                "TAO SLURM SDK strict-control source hashes are invalid"
            )
        reader_pins = (self.remote_namespace.declaration.to_dict()["bootstrap_module_sha256"] if same_userns else {})
        if checkpoint_resume and self.options.trusted_feasibility_route is not None:
            reader_pins[CHECKPOINT_SOURCE_MODULE] = self.options.trusted_feasibility_route.to_dict()["checkpoint_module_sha256"]
        if same_userns and any(strict_sources[name] != digest for name, digest in reader_pins.items()):
            raise ExecutionBackendError("SDK v3 reader source differs from independently pinned namespace")
        protocols = capability["authenticated_execution_protocols"]
        features = capability["features"]
        if (
            type(capability["capability_version"]) is not int
            or capability["capability_version"] != (3 if same_userns else 1 if self.remote_namespace is None else 2)
            or not isinstance(protocols, list)
            or (REMOTE_SANDBOX_PROTOCOL if self.remote_namespace is None
                else self.remote_namespace.execution_protocol) not in protocols
            or any(not isinstance(item, str) or not item for item in protocols)
            or len(set(protocols)) != len(protocols)
            or not isinstance(features, list)
            or any(not isinstance(item, str) or not item for item in features)
            or len(set(features)) != len(features)
            or not (_V3_REQUIRED_FEATURES if same_userns else _REQUIRED_SDK_FEATURES
                    if self.remote_namespace is None else _V2_REQUIRED_FEATURES).issubset(features)
        ):
            raise ExecutionBackendError(
                "TAO SLURM SDK does not attest every required execution feature"
            )
        if remote_directory_inputs and "bounded-remote-existing-directories-v1" not in features:
            raise ExecutionBackendError("SDK lacks bounded remote-existing directory admission")
        if self.options.allowed_nodes is not None and "operator-allowed-nodes-v1" not in features:
            raise ExecutionBackendError("SDK lacks explicitly bound allowed-node selection")
        if (self.options.memory_bytes_per_node is not None
                and "operator-per-node-memory-hard-limit-v1" not in features):
            raise ExecutionBackendError("SDK lacks authenticated per-node memory hard-limit enforcement")
        if (self.options.resource_accounting_protocol == slurm_accounting_census.PROTOCOL
                and slurm_accounting_census.FEATURE not in features):
            raise ExecutionBackendError("SDK lacks the explicitly selected complete allocation census profile")
        if (self.options.resource_accounting_protocol == slurm_terminal_census.PROTOCOL
                and not {slurm_terminal_census.FEATURE, slurm_accounting_census.FEATURE} <= set(features)):
            raise ExecutionBackendError("SDK lacks the explicitly selected terminal allocation census profile")
        if (self.options.resource_accounting_protocol == slurm_terminal_census_v5.PROTOCOL
                and not {slurm_terminal_census_v5.FEATURE, slurm_terminal_census.FEATURE,
                         slurm_accounting_census.FEATURE} <= set(features)):
            raise ExecutionBackendError("SDK lacks the explicitly selected deadline terminal census profile")
        if (self.options.resource_accounting_protocol == slurm_terminal_census_v6.PROTOCOL
                and not {slurm_terminal_census_v6.FEATURE, slurm_terminal_census_v5.FEATURE,
                         slurm_terminal_census.FEATURE, slurm_accounting_census.FEATURE} <= set(features)):
            raise ExecutionBackendError("SDK lacks the explicitly selected infrastructure nonallocation profile")
        if checkpoint_resume and CHECKPOINT_FEATURE not in features:
            raise ExecutionBackendError("SDK lacks fixed checkpoint/resume current-child admission")
        if mapped and mapping_profile not in features:
            raise ExecutionBackendError("SDK lacks the explicitly selected GPU identity admission profile")
        for method_name in (
            "create_job", "job_id_for_request_key", "get_job_status",
            "get_job_logs", "get_job_resource_usage", "get_job_allocation_usage", "cancel_job",
            "get_cancellation_contract",
        ):
            if not callable(getattr(sdk, method_name, None)):
                raise ExecutionBackendError(
                    f"TAO SLURM SDK capability is missing method {method_name!r}"
                )
        cancellation_contract = self._validated_cancellation_contract(sdk)
        if self.remote_namespace is not None and any(
                not callable(getattr(sdk, name, None))
                for name in ("stage_execution_inputs", "collect_execution_outputs")):
            raise ExecutionBackendError("SDK v2 lacks protected stage/collect methods")
        return capability, canonical_hash(capability), cancellation_contract

    def _bind_sdk_capability(self, connection: sqlite3.Connection, sdk: Any, *,
                             remote_directory_inputs: bool = False, checkpoint: bool = False
                             ) -> tuple[Mapping[str, Any], str]:
        """Bind one legacy capability or one finite immutable two-profile catalog."""
        ordinary, digest, cancellation = self._validated_sdk_capability(
            connection, sdk, remote_directory_inputs=remote_directory_inputs)
        catalog = None
        if self.options.trusted_feasibility_route is not None:
            extended, extended_digest, extended_cancellation = self._validated_sdk_capability(
                connection, sdk, remote_directory_inputs=remote_directory_inputs, checkpoint=True)
            common = {key: value for key, value in extended.items()
                      if key not in {"features", "strict_control_source_sha256"}}
            if (common != {key: value for key, value in ordinary.items()
                           if key not in {"features", "strict_control_source_sha256"}}
                    or extended_cancellation != cancellation
                    or set(extended["features"]) != set(ordinary["features"]) | {CHECKPOINT_FEATURE}
                    or {key: value for key, value in extended["strict_control_source_sha256"].items()
                        if key != CHECKPOINT_SOURCE_MODULE} != ordinary["strict_control_source_sha256"]):
                raise ExecutionBackendError("trusted route capabilities do not share one exact SDK authority")
            catalog = {"version": 1, "route_sha256": self.options.trusted_feasibility_route.fingerprint,
                       "profiles": {"ordinary": {"sha256": digest, "capability": ordinary},
                                    "trusted_feasibility": {"sha256": extended_digest, "capability": extended}}}
            self._transfer_state(connection, "workspace", catalog, kind="sdk-catalog")
        elif checkpoint:
            raise ExecutionBackendError("per-invocation checkpoint route is not enabled")
        # Existing schema5 keys/receipts remain byte-identical. Schema6 records
        # the ordinary entry here plus one authenticated complete catalog;
        # these keys never switch to the most recently executed route.
        with connection:
            for key, value in (
                ("sdk_capability_sha256", digest), ("sdk_capability_json", canonical_json(ordinary)),
                ("sdk_cancellation_contract_sha256", canonical_hash(cancellation)),
                ("sdk_cancellation_contract_json", canonical_json(cancellation)),
            ):
                row = connection.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()
                if row is None:
                    connection.execute("INSERT INTO metadata(key, value) VALUES (?, ?)", (key, value))
                elif not hmac.compare_digest(row["value"], value):
                    raise ExecutionBackendError("TAO SLURM SDK execution capability changed for this workspace")
        if checkpoint:
            return catalog["profiles"]["trusted_feasibility"]["capability"], catalog["profiles"]["trusted_feasibility"]["sha256"]
        return ordinary, digest

    def _validated_cancellation_contract(self, sdk: Any) -> Mapping[str, Any]:
        """Require bounded RPCs; strict mode also requires an attested tail.

        Operational mode records the actual SDK declaration unchanged. Its
        grace is a reservation/observation allowance, not an allocation-release
        guarantee. All accounting, uncertain-job fences and overrun stops remain.
        """
        # pylint: disable=too-many-boolean-expressions
        try:
            raw = sdk.get_cancellation_contract()
        except Exception as exc:
            raise RetryableTrialError(
                "TAO SLURM cancellation contract is unavailable"
            ) from exc
        expected_fields = {
            "protocol", "deadline_clock", "deadline_scope", "result_semantics",
            "rpc_deadline_is_scheduler_termination_sla",
            "bounded_observation_methods",
            "operator_scheduler_termination_tail",
        }
        if not isinstance(raw, Mapping) or set(raw) != expected_fields:
            raise ExecutionBackendError(
                "TAO SLURM cancellation contract schema is invalid"
            )
        try:
            contract = json.loads(canonical_json(raw))
        except (TypeError, ValueError) as exc:
            raise ExecutionBackendError(
                "TAO SLURM cancellation contract is not canonical JSON"
            ) from exc
        scope = contract["deadline_scope"]
        semantics = contract["result_semantics"]
        observations = contract["bounded_observation_methods"]
        tail = contract["operator_scheduler_termination_tail"]
        required_scope = {
            "lifecycle-lock", "backend-identity-ssh", "status-ssh",
            "scancel-ssh", "terminal-polling",
            "job-store-lock-and-sqlite-busy-wait",
            "legacy-sidecar-file-lock", "monitor-lock",
        }
        required_observations = {
            "get_job_status", "get_job_logs", "get_job_resource_usage",
            "get_job_allocation_usage",
        }
        if (
            contract["protocol"] != _CANCELLATION_DEADLINE_PROTOCOL
            or contract["deadline_clock"] != "unix-epoch-seconds"
            or contract["rpc_deadline_is_scheduler_termination_sla"] is not False
            or isinstance(scope, (str, bytes))
            or not isinstance(scope, list)
            or any(not isinstance(item, str) or not item for item in scope)
            or len(scope) != len(set(scope))
            or not required_scope.issubset(scope)
            or not isinstance(semantics, Mapping)
            or set(semantics) != {"true", "false"}
            or any(
                not isinstance(value, str) or not value
                for value in semantics.values()
            )
            or isinstance(observations, (str, bytes))
            or not isinstance(observations, list)
            or set(observations) != required_observations
            or len(observations) != len(required_observations)
            or not isinstance(tail, Mapping)
            or set(tail) != {
                "protocol", "operator_attested", "maximum_seconds", "source",
                "attestation_basis", "scheduler_verified", "sdk_enforced",
            }
        ):
            raise ExecutionBackendError(
                "TAO SLURM cancellation contract values are invalid"
            )
        if self.options.termination_policy is not None:
            # No manufactured attestation: missing policy must use the SDK's
            # exact explicit unknown representation. An existing declaration
            # must still be structurally sound, even though it is not relied on.
            unknown_tail = {
                "protocol": _TERMINATION_TAIL_PROTOCOL,
                "operator_attested": False,
                "maximum_seconds": None,
                "source": None,
                "attestation_basis": None,
                "scheduler_verified": False,
                "sdk_enforced": False,
            }
            if (tail == unknown_tail and tail["operator_attested"] is False
                    and tail["scheduler_verified"] is False
                    and tail["sdk_enforced"] is False):
                return MappingProxyType(contract)
        maximum = tail["maximum_seconds"]
        if (
            tail["protocol"] != _TERMINATION_TAIL_PROTOCOL
            or tail["operator_attested"] is not True
            or isinstance(maximum, bool)
            or not isinstance(maximum, (int, float))
            or not math.isfinite(float(maximum))
            or maximum <= 0
            or (self.options.termination_policy is None
                and maximum > self.options.cancellation_grace_seconds)
            or not isinstance(tail["source"], str)
            or not tail["source"]
            or tail["attestation_basis"] != "trusted-operator-configuration"
            or tail["scheduler_verified"] is not False
            or tail["sdk_enforced"] is not False
        ):
            raise ExecutionBackendError(
                "SLURM cancellation_grace_seconds does not cover an "
                "explicit trusted operator termination-tail declaration"
            )
        return MappingProxyType(contract)

    # ------------------------------------------------------------------
    # Request and scheduler state
    # ------------------------------------------------------------------

    @staticmethod
    def _is_system_projection(path: Path) -> bool:
        return any(path == root or root in path.parents for root in _SYSTEM_PROJECTION_ROOTS)

    @staticmethod
    def _canonical_bwrap_path(token: str, *, label: str) -> Path:
        """Require one canonical absolute path in the future bwrap namespace."""
        if not isinstance(token, str) or any(character in token for character in "\x00\r\n"):
            raise ExecutionBackendError(f"SLURM Bubblewrap {label} is invalid")
        pure = PurePosixPath(token)
        if (
            not pure.is_absolute()
            or pure.anchor != "/"
            or token != pure.as_posix()
            or any(component in {".", ".."} for component in pure.parts)
        ):
            raise ExecutionBackendError(
                f"SLURM Bubblewrap {label} must be a canonical absolute path"
            )
        return Path(pure.as_posix())

    @staticmethod
    def _canonical_bwrap_symlink_source(token: str) -> PurePosixPath:
        """Validate the relative /usr alias used by compiler-built sandboxes."""
        if not isinstance(token, str) or any(character in token for character in "\x00\r\n"):
            raise ExecutionBackendError("SLURM Bubblewrap symlink source is invalid")
        pure = PurePosixPath(token)
        if (
            pure.is_absolute()
            or not pure.parts
            or token != pure.as_posix()
            or any(component in {".", ".."} for component in pure.parts)
            or pure.parts[0] != "usr"
        ):
            raise ExecutionBackendError(
                "SLURM Bubblewrap symlink source must be canonical beneath usr"
            )
        return pure

    @staticmethod
    def _lexical_paths_overlap(left: Path, right: Path) -> bool:
        """Compare canonical future-namespace paths without filesystem lookup."""
        return left == right or left in right.parents or right in left.parents

    def _assert_safe_projection_target(self, target: Path) -> None:
        """Reject binds that overlay broad or controller-owned namespace paths."""
        if target in {Path("/"), Path.home().resolve(), self.workspace_root}:
            raise ExecutionBackendError("SLURM filesystem projection target is too broad")
        if any(
            self._lexical_paths_overlap(target, protected)
            for protected in self._protected_paths
        ):
            raise ExecutionBackendError(
                "SLURM filesystem projection target overlaps the Discovery control-plane"
            )

    def _assert_safe_projected_path(self, path: Path) -> None:
        if path in {Path("/"), Path.home().resolve(), self.workspace_root}:
            raise ExecutionBackendError(
                "SLURM filesystem projection is too broad"
            )
        if self.workspace_root in path.parents:
            if any(self._paths_overlap(path, protected) for protected in self._protected_paths):
                raise ExecutionBackendError(
                    "SLURM filesystem projection overlaps the Discovery control-plane"
                )
            return
        if not any(
            path == root or root in path.parents
            for root in self.options.shared_filesystem_paths
        ):
            raise ExecutionBackendError(
                "SLURM filesystem projection is outside operator-authenticated roots"
            )

    def _filesystem_projections(
        self, request: CommandRunRequest, *, namespace: PreparedRemoteNamespace | None = None,
    ) -> tuple[_FilesystemProjection, ...]:
        """Derive exact outer mounts from the authenticated inner sandbox argv."""
        namespace = self.remote_namespace if namespace is None else namespace
        if namespace is not None:
            namespace = namespace._for_operation()
        argv = request.argv
        launcher = self._canonical_bwrap_path(argv[0], label="launcher")
        if launcher.name != "bwrap":
            raise ExecutionBackendError(
                "SLURM commands require an absolute Bubblewrap sandbox invocation"
            )
        seen_flags: set[str] = set()
        tmpfs_targets: set[str] = set()
        chdirs: list[Path] = []
        projected_modes: dict[Path, bool] = {}
        if namespace is not None:
            expected_launcher = namespace._declared("sandbox_launcher")
            if str(launcher) != expected_launcher:
                raise ExecutionBackendError("remote sandbox launcher differs from protected image/input identity")
            if namespace.external_files(launcher):
                projected_modes[launcher] = True
        target_modes: dict[Path, bool] = {}
        bind_sequence: list[tuple[Path, bool]] = []
        runtime_control = None
        index = 1
        command_seen = False
        device_slots = 0
        same_userns = namespace is not None and namespace.execution_protocol == SAME_USERNS_PROTOCOL
        bootstrap_flags = set()
        while index < len(argv):
            option = argv[index]
            if option in {"--cap-drop", "--remount-ro"}:
                expected = "ALL" if option == "--cap-drop" else "/"
                if (not same_userns or option in bootstrap_flags or index + 1 >= len(argv)
                        or argv[index + 1] != expected):
                    raise ExecutionBackendError("exact v3 capability drop and readonly root required")
                bootstrap_flags.add(option)
                index += 2
                continue
            if option == DEVICE_BIND_SLOT:
                if (namespace is None or not namespace.dynamic_devices
                        or device_slots != 0):
                    raise ExecutionBackendError("unbound or repeated dynamic device slot")
                device_slots += 1
                index += 1
                continue
            if option == "--":
                if index + 1 >= len(argv):
                    raise ExecutionBackendError(
                        "SLURM Bubblewrap contract lacks an inner command"
                    )
                command_seen = True
                if namespace is not None:
                    try:
                        runtime_control = namespace.authenticate_command(
                            tuple(argv[index + 1:]), cwd=request.cwd)
                    except (RemoteNamespaceError, OSError, ValueError) as exc:
                        raise ExecutionBackendError("remote runtime handoff failed authentication") from exc
                break
            if option in _BWRAP_FLAGS:
                if option in seen_flags:
                    raise ExecutionBackendError(
                        f"SLURM Bubblewrap flag {option!r} is duplicated"
                    )
                seen_flags.add(option)
                index += 1
                continue
            if option in _BWRAP_ONE_ARGUMENT:
                if index + 1 >= len(argv):
                    raise ExecutionBackendError(
                        f"SLURM Bubblewrap option {option!r} lacks an argument"
                    )
                argument = argv[index + 1]
                projected_argument = self._canonical_bwrap_path(
                    argument, label=f"{option} target"
                )
                if option in {"--tmpfs", "--dev", "--proc"} and any(
                        target == projected_argument or projected_argument in target.parents
                        for target in target_modes):
                    raise ExecutionBackendError("late empty namespace overlay hides authenticated inputs")
                if projected_argument != Path("/"):
                    if option in {"--dir", "--tmpfs", "--dev", "--proc"}:
                        if any(projected_argument == protected or protected in projected_argument.parents
                               for protected in self._protected_paths):
                            raise ExecutionBackendError("empty namespace path enters protected control-plane")
                    else:
                        self._assert_safe_projection_target(projected_argument)
                if option == "--tmpfs":
                    tmpfs_targets.add(str(projected_argument))
                elif option == "--chdir":
                    chdirs.append(projected_argument)
                index += 2
                continue
            if option in _BWRAP_TWO_ARGUMENTS:
                if index + 2 >= len(argv):
                    raise ExecutionBackendError(
                        f"SLURM Bubblewrap option {option!r} lacks arguments"
                    )
                source_token, target_token = argv[index + 1:index + 3]
                if option in {"--bind", "--ro-bind", "--dev-bind"}:
                    source = self._canonical_bwrap_path(
                        source_token, label=f"{option} source"
                    )
                    target = self._canonical_bwrap_path(
                        target_token, label=f"{option} target"
                    )
                    self._assert_safe_projection_target(target)
                    if option == "--dev-bind":
                        if namespace is not None and namespace.dynamic_devices:
                            raise ExecutionBackendError("dynamic allocation forbids static device grants")
                        if (
                            source != target
                            or source == Path("/dev")
                            or Path("/dev") not in source.parents
                        ):
                            raise ExecutionBackendError(
                                "SLURM Bubblewrap device binds must be same-path entries below /dev"
                            )
                    else:
                        bind_sequence.append((target, option == "--ro-bind"))
                        if namespace is not None and namespace.system_bind(source, target):
                            if option != "--ro-bind":
                                raise ExecutionBackendError("remote image system paths must remain readonly")
                            target_modes[target] = True
                            index += 3
                            continue
                        remote_files = {} if namespace is None else namespace.external_files(source)
                        if remote_files:
                            if option != "--ro-bind" or source != target:
                                raise ExecutionBackendError("remote-existing inputs require unchanged readonly targets")
                            directory = namespace.external_directory(source)
                            projected = (source,) if directory is not None else tuple(Path(name) for name in remote_files)
                            for item in projected:
                                self._assert_safe_projection_target(item)
                                projected_modes[item] = True
                            target_modes[target] = True
                            index += 3
                            continue
                        try:
                            resolved = source.resolve(strict=True)
                        except OSError as exc:
                            raise ExecutionBackendError(
                                f"SLURM projected path is unavailable: {source}"
                            ) from exc
                        source_is_system = self._is_system_projection(source)
                        resolved_is_system = self._is_system_projection(resolved)
                        if resolved != source and not (
                            source_is_system and resolved_is_system
                        ):
                            raise ExecutionBackendError(
                                "SLURM projected paths must be canonical and symlink-free"
                            )
                        if not resolved_is_system:
                            self._assert_safe_projected_path(resolved)
                        readonly = option == "--ro-bind"
                        if not resolved_is_system:
                            prior = projected_modes.get(resolved)
                            # A path needed writable by any inner bind must be
                            # writable in the outer container; the inner sandbox
                            # still re-overlays exact read-only descendants.
                            projected_modes[resolved] = (
                                readonly if prior is None else prior and readonly
                            )
                        target_prior = target_modes.get(target)
                        target_modes[target] = (
                            readonly
                            if target_prior is None else target_prior and readonly
                        )
                elif option == "--symlink":
                    self._canonical_bwrap_symlink_source(source_token)
                    target = self._canonical_bwrap_path(
                        target_token, label="--symlink target"
                    )
                    if target not in {
                        Path("/bin"), Path("/sbin"), Path("/lib"), Path("/lib64")
                    }:
                        raise ExecutionBackendError(
                            "SLURM Bubblewrap symlink target is not a reserved runtime alias"
                        )
                    if (namespace is not None and
                            namespace._declared("system_aliases").get(target_token)
                            != source_token):
                        raise ExecutionBackendError("remote image alias differs from the protected declaration")
                # The exact opt-in keeps the legacy accepted environment unchanged.
                # pylint: disable-next=too-many-boolean-expressions
                elif (option == "--setenv" and namespace is not None and namespace.dynamic_devices
                      and (source_token == "CUDA_VISIBLE_DEVICES"
                           or source_token == "CUDA_DEVICE_ORDER"
                           and allocation_mapping_profile(namespace._declared("allocation_policy"))
                           in {TRUSTED_SCHEDULER_MAPPING_FEATURE, TRUSTED_SCHEDULER_SET_FEATURE})):
                    raise ExecutionBackendError("dynamic allocation forbids caller-selected CUDA visibility")
                index += 3
                continue
            raise ExecutionBackendError(
                f"SLURM Bubblewrap contract contains unsupported option {option!r}"
            )

        required_flags = {
            "--as-pid-1", "--clearenv", "--die-with-parent",
            "--new-session", "--unshare-net", "--unshare-pid",
        }
        if not command_seen or not required_flags.issubset(seen_flags):
            raise ExecutionBackendError(
                "SLURM Bubblewrap contract lacks required namespace isolation"
            )
        if namespace is not None and namespace.dynamic_devices and device_slots != 1:
            raise ExecutionBackendError("prepared allocation requires exactly one device bind slot")
        if same_userns and bootstrap_flags != {"--cap-drop", "--remount-ro"}:
            raise ExecutionBackendError("v3 sandbox must drop all capabilities and make its root readonly")
        if runtime_control is not None:
            required_paths = [*runtime_control["shared_readonly_files"], argv[-5], argv[-3]]
            if same_userns:
                policy = namespace._declared("bootstrap_policy")
                required_paths.extend(policy[name]["path"] for name in ("bubblewrap", "overlay_control", "kernel_control"))
                if policy["version"] == 2:
                    required_paths.append(policy["checkpoint_resume"]["path"])
            for name in required_paths:
                path = Path(name)
                modes = [readonly for target, readonly in bind_sequence
                         if target == path or target in path.parents]
                if not modes or modes[-1] is not True:
                    raise ExecutionBackendError("prepared runtime input lacks its final readonly projection")
        if "/" not in tmpfs_targets:
            raise ExecutionBackendError(
                "SLURM Bubblewrap contract must construct an empty tmpfs root"
            )
        if len(chdirs) != 1 or chdirs[0] != request.cwd:
            raise ExecutionBackendError(
                "SLURM Bubblewrap working directory differs from CommandRunRequest.cwd"
            )
        if not target_modes or all(target_modes.values()):
            raise ExecutionBackendError(
                "SLURM sandbox requires at least one exact writable output projection"
            )
        if not any(
            path == request.cwd or path in request.cwd.parents
            for path in target_modes
        ):
            raise ExecutionBackendError(
                "SLURM command cwd is absent from authenticated filesystem projections"
            )
        return tuple(
            _FilesystemProjection(path, projected_modes[path])
            for path in sorted(projected_modes, key=str)
        )

    def _request_identity(
        self,
        request: CommandRunRequest,
        *,
        backend_identity_digest: str,
        capability_digest: str,
    ) -> tuple[str, str]:
        """Bind a scheduler request before deriving its deterministic job ID."""
        effective_max_output_bytes = min(
            self.options.max_output_bytes,
            request.max_output_bytes,
        )
        fallback_attempt = "command-" + canonical_hash({
            "argv": request.argv,
            "cwd": str(request.cwd),
            "environment": dict(sorted(request.environment.items())),
        })
        payload = {
            "argv": request.argv,
            "cwd": str(request.cwd),
            "environment": dict(sorted(request.environment.items())),
            "logical_attempt_id": request.logical_attempt_id or fallback_attempt,
            "logical_deadline_epoch_seconds": (
                request.logical_deadline_epoch_seconds
                if request.logical_attempt_id is not None
                else None
            ),
            "logical_time_limit_seconds": (
                request.logical_time_limit_seconds
                if request.logical_attempt_id is not None
                else None
            ),
            "fallback_timeout_seconds": (
                request.timeout_seconds
                if request.logical_attempt_id is None
                else None
            ),
            "requested_max_output_bytes": request.max_output_bytes,
            "effective_max_output_bytes": effective_max_output_bytes,
            "options_fingerprint": self.options_fingerprint,
            "backend_identity_sha256": backend_identity_digest,
            "sdk_capability_sha256": capability_digest,
        }
        if request.logical_execution_budget_seconds is not None:
            payload["logical_execution_budget_seconds"] = request.logical_execution_budget_seconds
        encoded = canonical_json(payload).encode("utf-8")
        return (
            hmac.new(self._authentication_key(), encoded, hashlib.sha256).hexdigest(),
            hashlib.sha256(encoded).hexdigest(),
        )

    def _queue_cap_records(self, connection: sqlite3.Connection, request: CommandRunRequest) -> list[Mapping[str, Any]]:
        """Read a finite ordered immutable cap journal from the existing authenticated ledger."""
        # pylint: disable=too-many-boolean-expressions
        prefix = "queued-command-budget:" + request.logical_attempt_id + ":"
        rows = connection.execute("SELECT key, value FROM metadata WHERE key GLOB ? ORDER BY key LIMIT 257",
                                  (prefix + "*",)).fetchall()
        if len(rows) > 256:
            raise ExecutionBackendError("shared execution attempt exceeds the finite command bound")
        records = []
        fields = {"version", "logical_attempt_id", "shared_execution_budget_seconds", "deadline_epoch_seconds",
                  "original_request_id", "original_request_digest", "original_time_limit_seconds", "sequence",
                  "prior_resource_receipts", "effective_time_limit_seconds", "effective_request_id",
                  "effective_request_digest"}
        for row in rows:
            key = row["key"][len(prefix):]
            if re.fullmatch(r"[0-9a-f]{64}", key) is None or len(row["value"].encode()) > 65536:
                raise ExecutionBackendError("invalid bounded shared execution cap record")
            record = self._transfer_state(connection, request.logical_attempt_id + ":" + key,
                                          kind="queued-command-budget")
            if (not isinstance(record, dict) or set(record) != fields or type(record["version"]) is not int
                    or record["version"] != 1 or record["original_request_id"] != key
                    or record["logical_attempt_id"] != request.logical_attempt_id
                    or record["shared_execution_budget_seconds"] != request.logical_execution_budget_seconds
                    or record["deadline_epoch_seconds"] != request.logical_deadline_epoch_seconds
                    or type(record["sequence"]) is not int or not 0 <= record["sequence"] < 256
                    or not isinstance(record["prior_resource_receipts"], dict)
                    or any(not isinstance(record[name], str) or re.fullmatch(r"[0-9a-f]{64}", record[name]) is None
                           for name in ("original_request_digest", "effective_request_id", "effective_request_digest"))
                    or any(type(record[name]) not in (int, float) or not math.isfinite(record[name])
                           or record[name] <= 0 for name in ("original_time_limit_seconds", "effective_time_limit_seconds"))
                    or record["effective_time_limit_seconds"] > record["original_time_limit_seconds"]):
                raise ExecutionBackendError("shared execution policy or cap identity differs")
            records.append(record)
        records.sort(key=lambda item: item["sequence"])
        if [record["sequence"] for record in records] != list(range(len(records))):
            raise ExecutionBackendError("shared execution command sequence is ambiguous")
        return records

    def _require_within_resource_bound(self, row: Mapping[str, Any]) -> None:
        """Retain measured overruns without granting another command or clamping."""
        resources, _provenance, _evidence = self._trusted_command_accounting(row)
        if resources.wall_time_seconds > math.ceil(float(row["time_limit_seconds"])) + self.options.cancellation_grace_seconds:
            raise ExecutionBackendError("complete allocation exceeded its reserved envelope; measured usage retained")

    def _queue_consumption(self, row: sqlite3.Row) -> float:
        """Debit whole authenticated terminal allocation elapsed, never a guessed zero or fallback."""
        if row["state"] != "Complete" or row["returncode"] != 0 or row["terminal_at_epoch"] is None:
            raise RetryableTrialError("another shared-execution command is active, uncertain, or unsuccessful")
        if row["resource_receipt_json"] is None or row["resource_receipt_digest"] is None:
            raise RetryableTrialError("shared execution lacks a complete authenticated allocation receipt")
        resources, _provenance, _evidence = self._trusted_command_accounting(row)
        self._require_within_resource_bound(row)
        receipt = json.loads(row["resource_receipt_json"])
        if (receipt["accounting"]["basis"] != self.options.accounting_module.BASIS
                or not isinstance(receipt.get("sdk_receipt"), dict)
                or receipt["sdk_receipt"].get("elapsed_seconds") != resources.wall_time_seconds):
            raise RetryableTrialError("shared execution requires actual authenticated allocation elapsed")
        return float(resources.wall_time_seconds)

    def _queue_execution_request(self, connection: sqlite3.Connection, request: CommandRunRequest,
                                 *, backend_identity_digest: str, capability_digest: str,
                                 replay_only: bool = False) -> CommandRunRequest | None:
        """Freeze the remaining compute cap before staging; replay never renews or debits itself."""
        if not self.options.controller_queue_wait_seconds:
            return request
        identity = {"backend_identity_digest": backend_identity_digest, "capability_digest": capability_digest}
        original_id, original_digest = self._request_identity(request, **identity)
        budget = request.logical_execution_budget_seconds
        assert budget is not None
        connection.execute("BEGIN IMMEDIATE")
        try:
            records = self._queue_cap_records(connection, request)
            command_rows = self._rows(connection, "SELECT * FROM command_runs WHERE logical_attempt_id = ?",
                                      (request.logical_attempt_id,))
            by_id = {row["request_id"]: row for row in command_rows}
            if set(by_id) - {row["effective_request_id"] for row in records}:
                raise ExecutionBackendError("shared attempt contains a command without its frozen compute cap")
            continuation = self._evaluation_continuation(connection, request.logical_attempt_id)
            if request.logical_attempt_id.endswith("-evaluation") and continuation is None:
                raise ExecutionBackendError("evaluation continuation lacks its authenticated training debit")
            prior = ({continuation["request_identity"]: continuation["resource_receipt_sha256"]}
                     if continuation else {})
            if continuation and continuation.get("version") == 3:
                interrupted = continuation["interrupted_evaluation"]
                prior[interrupted["request_identity"]] = interrupted["resource_receipt_sha256"]
            seconds = [continuation["consumed_seconds"]] if continuation else []
            if continuation and continuation["execution_budget_seconds"] != budget:
                raise ExecutionBackendError("evaluation continuation changed its shared execution budget")
            selected = None
            for record in records:
                if record["prior_resource_receipts"] != prior:
                    raise ExecutionBackendError("shared execution predecessor receipts changed")
                remaining = budget - math.fsum(seconds)
                expected_cap = min(record["original_time_limit_seconds"], remaining)
                if remaining <= 0 or record["effective_time_limit_seconds"] != expected_cap:
                    raise ExecutionBackendError("frozen command cap differs from authenticated prior consumption")
                current = record["original_request_id"] == original_id
                if current:
                    if (record["original_request_digest"] != original_digest
                            or record["original_time_limit_seconds"] != request.logical_time_limit_seconds):
                        raise ExecutionBackendError("queued command replay changed its original request")
                    selected = record
                row = by_id.get(record["effective_request_id"])
                if row is not None and (row["request_digest"] != record["effective_request_digest"]
                                        or row["time_limit_seconds"] != record["effective_time_limit_seconds"]
                                        or row["deadline_epoch"] != request.logical_deadline_epoch_seconds):
                    raise ExecutionBackendError("shared command row differs from frozen cap")
                # The last command may be unsubmitted or awaiting evidence.
                # Replaying it, or an earlier authenticated completion, grants
                # no NEW allocation. Earlier selected commands still pass
                # _queue_consumption below; all successor caps/predecessor
                # receipts remain authenticated. A brand-new command has no
                # selected record and must debit the last allocation as well.
                if selected is not None and record is records[-1]:
                    continue
                if row is None:
                    raise RetryableTrialError("another shared command has a frozen cap but no terminal record")
                seconds.append(self._queue_consumption(row))
                prior[record["effective_request_id"]] = row["resource_receipt_digest"]
            if selected is None:
                if replay_only:
                    connection.rollback()
                    return None
                remaining = budget - math.fsum(seconds)
                if remaining <= 0:
                    raise RetryableTrialError("shared allocation execution budget is exhausted; no further job allowed")
                now = self._wall_time()
                if (request.logical_deadline_epoch_seconds <= now or
                        (not records and request.logical_deadline_epoch_seconds >
                         now + budget + self.options.controller_queue_wait_seconds)):
                    raise RetryableTrialError("queue allowance cannot renew or exceed its finite controller deadline")
                effective = replace(request, logical_time_limit_seconds=min(request.logical_time_limit_seconds, remaining))
                effective_id, effective_digest = self._request_identity(effective, **identity)
                selected = {"version": 1, "logical_attempt_id": request.logical_attempt_id,
                            "shared_execution_budget_seconds": budget,
                            "deadline_epoch_seconds": request.logical_deadline_epoch_seconds,
                            "original_request_id": original_id, "original_request_digest": original_digest,
                            "original_time_limit_seconds": request.logical_time_limit_seconds,
                            "sequence": len(records), "prior_resource_receipts": dict(prior),
                            "effective_time_limit_seconds": effective.logical_time_limit_seconds,
                            "effective_request_id": effective_id, "effective_request_digest": effective_digest}
                if len(records) >= 256:
                    raise ExecutionBackendError("shared execution attempt exceeds the finite command bound")
                self._transfer_state(connection, request.logical_attempt_id + ":" + original_id, selected,
                                     kind="queued-command-budget")
            effective = replace(request, logical_time_limit_seconds=selected["effective_time_limit_seconds"])
            if self._request_identity(effective, **identity) != (
                    selected["effective_request_id"], selected["effective_request_digest"]):
                raise ExecutionBackendError("effective shared-execution request identity differs")
            connection.commit()
            return effective
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise

    def _completed_training_census(self, connection, attempt_id):
        """Require one successful allocation and at most one proven no-launch command.

        NeverSubmitted is produced only by explicit, capability-bound retirement;
        a missing allocation ID or scheduler row is not equivalent evidence.
        """
        rows = self._rows(connection, "SELECT * FROM command_runs WHERE logical_attempt_id = ?", (attempt_id,))
        completed = [row for row in rows if row["state"] == "Complete"]
        unsubmitted_rows = [row for row in rows if row["state"] == "NeverSubmitted"]
        if len(completed) != 1 or len(unsubmitted_rows) > 1 or len(rows) != 1 + len(unsubmitted_rows):
            raise RetryableTrialError("continuation requires completed training and no launched evaluation")
        retired = None
        if unsubmitted_rows:
            row = unsubmitted_rows[0]
            resources, _, _ = self._trusted_command_accounting(row)
            receipt = self._transfer_state(connection, row["request_id"], kind="never-submitted-retirement")
            if (receipt is None or canonical_hash(receipt) != row["resource_receipt_digest"]
                    or any(getattr(resources, key) != 0 for key in ("wall_time_seconds", "gpu_hours", "cpu_hours"))
                    or row["created_at_epoch"] < completed[0]["created_at_epoch"]
                    or row["deadline_epoch"] != completed[0]["deadline_epoch"]):
                raise ExecutionBackendError("unsubmitted evaluation lacks exact authenticated zero-allocation evidence")
            retired = {"request_identity": row["request_id"],
                       "resource_receipt_sha256": row["resource_receipt_digest"]}
        return completed[0], retired

    def _evaluation_continuation(self, connection, attempt_id):
        """Authenticate the one permitted completed-training debit for a new attempt."""
        if not attempt_id.endswith("-evaluation"):
            return None
        original = attempt_id.removesuffix("-evaluation")
        record = self._transfer_state(connection, original, kind="completed-training-retirement")
        if record is None:
            return None
        if record.get("version") == 3:
            if record.get("original_attempt_id") != original:
                raise ExecutionBackendError("evaluation continuation changed its original logical attempt")
            from tao_automl.discovery.evaluation_recovery import interrupted_continuation
            return interrupted_continuation(self, connection, record)
        row, retired = self._completed_training_census(connection, original)
        if (
            record["version"] != (2 if retired else 1)
            or record.get("unsubmitted_evaluation") != retired
            or record["original_attempt_id"] != original
            or record["continuation_attempt_id"] != attempt_id
        ):
            raise ExecutionBackendError("evaluation continuation differs from completed training")
        if (
            record["request_identity"] != row["request_id"]
            or record["resource_receipt_sha256"] != row["resource_receipt_digest"]
            or record["original_deadline_epoch"] != row["deadline_epoch"]
        ):
            raise ExecutionBackendError("evaluation continuation differs from completed training")
        if (
            record["consumed_seconds"] != self._queue_consumption(row)
            or record["retired_epoch"] < row["deadline_epoch"]
        ):
            raise ExecutionBackendError("evaluation continuation differs from completed training")
        return record

    def continuation_execution_debit(self, attempt_id):
        """Return authenticated prior compute, without renewing a request or submitting."""
        if not attempt_id.endswith("-evaluation"):
            return 0.0
        connection = self._connect()
        try:
            record = self._evaluation_continuation(connection, attempt_id)
            if record is None:
                raise ExecutionBackendError("evaluation continuation lacks its authenticated training debit")
            return record["consumed_seconds"]
        finally:
            connection.close()

    def retire_completed_training_attempt(self, attempt_id, training_evidence, execution_budget_seconds):
        """Authorize only a distinct evaluation attempt, after completed training was adopted.

        This records no new job or budget authority. The controller must reserve
        the new logical attempt under the existing live parent before execution.
        One continuation is allowed; pending/ambiguous or already evaluated
        attempts cannot be retired by this narrowly scoped operation.
        """
        if (not self.options.controller_queue_wait_seconds or attempt_id.endswith("-evaluation")
                or not isinstance(training_evidence, Mapping)):
            raise RetryableTrialError("completed-training continuation is unavailable for this attempt")
        connection = self._connect()
        try:
            row, retired = self._completed_training_census(connection, attempt_id)
            caps = connection.execute("SELECT key FROM metadata WHERE key GLOB ?",
                                      ("queued-command-budget:" + attempt_id + ":*",)).fetchall()
            records = [self._transfer_state(connection, item["key"].removeprefix("queued-command-budget:"),
                                            kind="queued-command-budget") for item in caps]
            if (len(records) != (2 if retired else 1)
                    or {item["effective_request_id"] for item in records} !=
                    {row["request_id"]} | ({retired["request_identity"]} if retired else set())
                    or any(item["shared_execution_budget_seconds"] != execution_budget_seconds for item in records)):
                raise RetryableTrialError("continuation command census differs from frozen compute caps")
            cap = next(item for item in records if item["effective_request_id"] == row["request_id"])
            consumed = self._queue_consumption(row)
            if (
                row["deadline_epoch"] > self._wall_time()
                or training_evidence.get("request_identity") != row["request_id"]
                or training_evidence.get("resource_receipt_hash") != row["resource_receipt_digest"]
            ):
                raise RetryableTrialError("completed training lacks expired authority or remaining authenticated compute")
            if (
                cap["effective_request_id"] != row["request_id"]
                or cap["shared_execution_budget_seconds"] != execution_budget_seconds
                or not 0 < consumed < execution_budget_seconds
            ):
                raise RetryableTrialError("completed training lacks expired authority or remaining authenticated compute")
            old = self._transfer_state(connection, attempt_id, kind="completed-training-retirement")
            record = {"version": 2 if retired else 1, "original_attempt_id": attempt_id,
                      "continuation_attempt_id": attempt_id + "-evaluation",
                      "request_identity": row["request_id"],
                      "resource_receipt_sha256": row["resource_receipt_digest"],
                      "original_deadline_epoch": row["deadline_epoch"],
                      "retired_epoch": old["retired_epoch"] if old else self._wall_time(),
                      "consumed_seconds": consumed, "execution_budget_seconds": execution_budget_seconds,
                      **({"unsubmitted_evaluation": retired} if retired else {})}
            self._transfer_state(connection, attempt_id, record, kind="completed-training-retirement")
        finally:
            connection.close()

    @staticmethod
    def _expected_sdk_job_id(sdk: Any, request_id: str) -> str:
        """Resolve the SDK's deterministic request-key identity."""
        try:
            job_id = sdk.job_id_for_request_key(request_id)
        except Exception as exc:
            raise ExecutionBackendError(
                "TAO SLURM SDK rejected the authenticated request identity"
            ) from exc
        if not isinstance(job_id, str) or not job_id.strip():
            raise ExecutionBackendError(
                "TAO SLURM SDK returned an invalid deterministic job identity"
            )
        return job_id.strip()

    def _attestation_projection(self, request_id: str) -> _FilesystemProjection:
        """Create one private, request-specific remote receipt directory."""
        if re.fullmatch(r"[0-9a-f]{64}", request_id) is None:
            raise ExecutionBackendError(
                "SLURM request attestation identity is unsafe"
            )
        self._secure_state_root()
        root = self.attestation_root
        directory = root / request_id
        try:
            descriptor = open_directory_nofollow(
                directory, create=True, mode=stat.S_IRWXU
            )
        except OSError as exc:
            raise ExecutionBackendError(
                "SLURM request attestation directory is unsafe"
            ) from exc
        try:
            metadata = os.fstat(descriptor)
            if (
                not stat.S_ISDIR(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
            ):
                raise ExecutionBackendError(
                    "SLURM request attestation directory ownership is unsafe"
                )
            os.fchmod(descriptor, stat.S_IRWXU)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return _FilesystemProjection(directory, False)

    def _remote_contract(
        self,
        request: CommandRunRequest,
        projections: tuple[_FilesystemProjection, ...],
        attestation_projection: _FilesystemProjection,
        *,
        request_id: str,
        sdk_job_id: str,
        backend_identity_digest: str,
        capability_digest: str,
        time_limit_seconds: float,
        deadline_epoch_seconds: float,
        staged: Mapping[str, Any] | None = None,
        namespace: PreparedRemoteNamespace | None = None,
    ) -> Mapping[str, Any]:
        """Compile the exact contract enforced inside the accounted job."""
        namespace = self.remote_namespace if namespace is None else namespace
        command = shlex.join(request.argv)
        all_projections = (*projections, attestation_projection)
        token = hmac.new(
            self._authentication_key(),
            f"remote-attestation:{request_id}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        unsigned = {
            "protocol": REMOTE_SANDBOX_PROTOCOL,
            "request_identity": request_id,
            "sdk_job_id": sdk_job_id,
            "backend_identity_sha256": backend_identity_digest,
            "sdk_capability_sha256": capability_digest,
            "cpu_count": self.hardware_contract["cpu_count"],
            "time_limit_seconds": time_limit_seconds,
            "deadline_epoch_seconds": deadline_epoch_seconds,
            "image": self.options.image,
            "command_sha256": hashlib.sha256(command.encode("utf-8")).hexdigest(),
            "working_directory": str(request.cwd),
            "sandbox_argv": list(request.argv),
            "filesystem_projections": [item.record() for item in all_projections],
            "forbidden_paths": [str(item) for item in self._forbidden_worker_paths],
            "attestation": {
                "directory": str(attestation_projection.source),
                "filename_prefix": _ATTESTATION_PREFIX,
                "token": token,
            },
            "hardware": dict(self.hardware_contract),
            "sandbox_requirements": {
                "launcher": request.argv[0],
                "empty_root": True,
                "network_namespace": "unshared",
                "pid_namespace": "unshared-command-as-pid-1",
                "sdk_mount_policy": (
                    "caller-declared-projections-no-sdk-or-home-mounts"
                ),
                "outer_environment_policy": (
                    "credential-shaped-values-rejected-before-empty-workload-env"
                ),
                "working_directory": str(request.cwd),
            },
        }
        if staged is not None:
            if namespace is None:
                raise ExecutionBackendError("staged contract lacks provider-bound namespace")
            runtime = namespace.authenticate_command(tuple(request.argv[-9:]), cwd=request.cwd)
            unsigned.update({
                "protocol": namespace.execution_protocol,
                "image_identity": self.options.image_identity,
                "stage_request_sha256": staged["request"]["request_sha256"],
                "stage_receipt_sha256": staged["receipt"]["receipt_sha256"],
                "runtime_namespace_sha256": namespace.declaration.fingerprint,
                "runtime_contract_sha256": request.argv[-1],
                "recipe_content_hash": runtime["recipe_identity"]["content_hash"],
                "source_identity": staged["request"]["source_identity"],
                "allocation_policy": namespace.declaration.to_dict()["allocation_policy"],
                "filesystem_projections": staged["receipt"]["mounts"],
            })
            if namespace.execution_protocol == SAME_USERNS_PROTOCOL:
                unsigned["bootstrap_policy"] = namespace.declaration.to_dict()["bootstrap_policy"]
        return {**unsigned, "contract_hash": canonical_hash(unsigned)}

    def _transfer_state(self, connection: sqlite3.Connection, request_id: str,
                        payload: Mapping[str, Any] | None = None, *, kind: str = "staged-transfer"
                        ) -> Mapping[str, Any] | None:
        """Persist immutable stage inputs/receipt under the existing parent-only authentication key."""
        if kind not in {"staged-transfer", "staged-contract", "trusted-attempt", "invocation-route", "sdk-catalog",
                        "queued-command-budget", "accounting-terminal-observed", "submission-recovery",
                        "submission-deferred", "submission-failure-diagnostic",
                        "never-submitted-retirement", "completed-training-retirement",
                        "evaluation-dispatch-authority", "host-terminal", "terminal-status-correction",
                        "evaluation-config-repair",
                        "terminal-status-correction-applied", "node-failure-recovery",
                        "training-node-failure-recovery", "training-dispatch-authority",
                        "feasibility-output-namespace"}:
            raise ExecutionBackendError("unknown protected transfer state domain")
        key = kind + ":" + request_id
        existing = connection.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()
        if existing is not None:
            encoded = json.loads(existing["value"])
            expected = hmac.new(self._authentication_key(), canonical_json(encoded["payload"]).encode(),
                                hashlib.sha256).hexdigest()
            if not hmac.compare_digest(expected, encoded["hmac"]):
                raise ExecutionBackendError("staged transfer state failed parent authentication")
            if payload is not None and encoded["payload"] != json.loads(canonical_json(payload)):
                raise ExecutionBackendError("staged transfer identity changed; refusing overwrite")
            return encoded["payload"]
        if payload is None:
            return None
        signature = hmac.new(self._authentication_key(), canonical_json(payload).encode(), hashlib.sha256).hexdigest()
        with connection:
            connection.execute("INSERT INTO metadata(key, value) VALUES (?, ?)",
                               (key, canonical_json({"payload": payload, "hmac": signature})))
        return payload

    def _incomplete_accounting(self, connection: sqlite3.Connection) -> tuple[str, ...]:
        """Authenticate durable terminal-observation fences, independent of status labels."""
        prefix = "accounting-terminal-observed:"
        markers = connection.execute("SELECT key FROM metadata WHERE key LIKE ? ORDER BY key", (prefix + "%",)).fetchall()
        incomplete = []
        for marker in markers:
            request_id = marker["key"][len(prefix):]
            if _DIGEST.fullmatch(request_id) is None:
                raise ExecutionBackendError("invalid terminal accounting fence identity")
            row = self._row(connection, request_id)
            value = self._transfer_state(connection, request_id, kind="accounting-terminal-observed")
            expected = {"version": 1, "request_identity": request_id, "sdk_job_id": row["sdk_job_id"],
                        "accounting_profile": self.options.accounting_module.PROFILE}
            if value != expected or type(value.get("version")) is not int:
                raise ExecutionBackendError("terminal accounting fence differs from its authenticated command")
            if row["resource_receipt_json"] is None:
                incomplete.append(request_id)
            else:
                self._require_within_resource_bound(row)
        for row in self._rows(connection, "SELECT * FROM command_runs WHERE state = 'AccountingUncertain'"):
            if self._transfer_state(connection, row["request_id"], kind="accounting-terminal-observed") is None:
                raise ExecutionBackendError("durable incomplete accounting fence was removed")
        return tuple(incomplete)

    def _stage_inputs(self, connection: sqlite3.Connection, sdk: Any, request: CommandRunRequest,
                      projections: tuple[_FilesystemProjection, ...], attestation: _FilesystemProjection,
                      *, request_id: str, sdk_job_id: str, deadline: float,
                      namespace: PreparedRemoteNamespace | None = None) -> Mapping[str, Any]:
        """Stage before scheduler submission; an uncertain transfer never authorizes a new job."""
        namespace = self.remote_namespace if namespace is None else namespace
        if namespace is None or self.options.staging is None:
            raise ExecutionBackendError("staging lacks actual provider preparation")
        method = getattr(sdk, "stage_execution_inputs", None)
        if not callable(method):
            raise ExecutionBackendError("SDK lacks protected staged input support")
        control = namespace.authenticate_command(tuple(request.argv[-9:]), cwd=request.cwd)
        previous = self._transfer_state(connection, request_id)
        if previous is not None:
            validate_stage_receipt(previous["request"], previous["receipt"])
            return previous
        stage_request = previous["request"] if previous is not None else prepare_stage_request(
            options=self.options.staging, namespace=namespace, request_identity=request_id,
            sdk_job_id=sdk_job_id, recipe_identity=control["recipe_identity"],
            projections=projections, attestation=attestation,
        )
        try:
            receipt = validate_stage_receipt(stage_request, method(stage_request, deadline_epoch_seconds=deadline))
        except (RemoteNamespaceError, ValueError) as exc:
            raise ExecutionBackendError("staged input identity failed authentication") from exc
        except Exception as exc:
            raise RetryableTrialError("staged input transfer is incomplete; no submission authorized") from exc
        payload = {"request": stage_request, "receipt": receipt}
        self._transfer_state(connection, request_id, payload)
        return payload

    def _collect_staged_outputs(self, connection: sqlite3.Connection, sdk: Any, row: sqlite3.Row,
                                *, deadline: float, terminal_status: str) -> Mapping[str, Any]:
        """Collect exact terminal outputs before reading attestation or handing metrics to the evaluator."""
        stage = self._transfer_state(connection, row["request_id"])
        method = getattr(sdk, "collect_execution_outputs", None)
        if stage is None or not callable(method):
            raise ExecutionBackendError("terminal staged execution lacks protected stage/collect support")
        resource_json, resource_digest = self._resource_receipt(
            connection, sdk, row, terminal_status, deadline_epoch_seconds=deadline,
        )
        scheduler = json.loads(resource_json).get("sdk_receipt")
        if not isinstance(scheduler, dict):
            raise ExecutionBackendError("staged collection requires authenticated numeric scheduler identity")
        self._update_row(
            connection, row["request_id"], state=row["state"],
            resource_receipt_json=resource_json, resource_receipt_digest=resource_digest,
        )
        try:
            observed = method(stage["request"], deadline_epoch_seconds=deadline)
            return validate_collection_receipt(
                stage, observed, contract_sha256=row["contract_digest"], sdk_job_id=row["sdk_job_id"],
                slurm_job_id=scheduler["slurm_job_id"], terminal_status=terminal_status,
            )
        except (RemoteNamespaceError, ValueError) as exc:
            raise ExecutionBackendError("terminal staged outputs failed identity authentication") from exc
        except Exception as exc:
            raise DeferredTerminalObservationError(
                "terminal staged output readback is incomplete; retry collection of the same job"
            ) from exc

    def _validate_request(self, request: CommandRunRequest) -> None:
        if bool(self.options.controller_queue_wait_seconds) != (request.logical_execution_budget_seconds is not None):
            raise ExecutionBackendError("explicit queue policy and shared execution request must agree")
        if (
            request.logical_attempt_id is None
            or request.logical_deadline_epoch_seconds is None
            or request.logical_time_limit_seconds is None
        ):
            raise ExecutionBackendError(
                "SLURM commands require a durable logical-attempt ID, absolute "
                "deadline, and stable time limit"
            )
        if request.cwd == self.workspace_root or any(
            self._paths_overlap(request.cwd, protected)
            for protected in self._protected_paths
        ):
            raise ExecutionBackendError(
                "SLURM command cwd overlaps the Discovery control-plane"
            )
        for name, value in request.environment.items():
            if _SECRET_NAME.search(name):
                raise ExecutionBackendError(
                    f"SLURM command environment has a secret-like field: {name!r}"
                )
            if _SECRET_VALUE.search(value):
                raise ExecutionBackendError(
                    f"SLURM command environment {name!r} has a credential-like value"
                )
        for token in request.argv:
            if "\x00" in token:
                raise ExecutionBackendError("SLURM command argv contains a NUL byte")
            if _SECRET_ARGUMENT.search(token) or _SECRET_VALUE.search(token):
                raise ExecutionBackendError(
                    "SLURM command argv contains credential-like material"
                )

    def _claim(
        self,
        connection: sqlite3.Connection,
        request_id: str,
        request_digest: str,
        contract_digest: str,
        capability_digest: str,
        sdk_job_id: str,
        logical_attempt_id: str | None,
        created_at_epoch: float,
        deadline_epoch: float,
        time_limit_seconds: float,
        max_output_bytes: int,
    ) -> tuple[sqlite3.Row, bool]:
        connection.execute("BEGIN IMMEDIATE")
        try:
            row = connection.execute(
                "SELECT * FROM command_runs WHERE request_id = ?", (request_id,)
            ).fetchone()
            created = row is None
            if row is None:
                if self._incomplete_accounting(connection):
                    raise DeferredTerminalObservationError(
                        "incomplete allocation accounting retains a reservation; "
                        "retry reconciliation only before any new command"
                    )
                record = {
                    "request_id": request_id,
                    "logical_attempt_id": logical_attempt_id,
                    "request_digest": request_digest,
                    "contract_digest": contract_digest,
                    "capability_digest": capability_digest,
                    "attestation_digest": None,
                    "resource_receipt_json": None,
                    "resource_receipt_digest": None,
                    "sdk_job_id": sdk_job_id,
                    "backend_job_id": None,
                    "state": "Submitting",
                    "returncode": None,
                    "timed_out": 0,
                    "created_at_epoch": created_at_epoch,
                    "deadline_epoch": deadline_epoch,
                    "time_limit_seconds": time_limit_seconds,
                    "cancellation_deadline_epoch": None,
                    "terminal_at_epoch": None,
                    "resume_attempts": 0,
                    "cancel_attempts": 0,
                    "gpu_count": self.options.gpu_count,
                    "num_nodes": self.options.num_nodes,
                    "max_output_bytes": max_output_bytes,
                    "revision": 1,
                }
                connection.execute(
                    """
                    INSERT INTO command_runs(
                        request_id, logical_attempt_id, request_digest, contract_digest,
                        capability_digest, attestation_digest,
                        resource_receipt_json, resource_receipt_digest,
                        sdk_job_id, backend_job_id, state,
                        returncode, timed_out, created_at_epoch, deadline_epoch,
                        time_limit_seconds,
                        cancellation_deadline_epoch, terminal_at_epoch,
                        resume_attempts, cancel_attempts, gpu_count, num_nodes,
                        max_output_bytes, revision, row_hmac
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        *self._row_payload(record).values(),
                        self._row_hmac(record),
                    ),
                )
                row = connection.execute(
                    "SELECT * FROM command_runs WHERE request_id = ?", (request_id,)
                ).fetchone()
            else:
                self._verify_row(row)
            if row is not None and any(
                not hmac.compare_digest(row[name], expected)
                for name, expected in (
                    ("request_digest", request_digest),
                    ("contract_digest", contract_digest),
                    ("capability_digest", capability_digest),
                    ("sdk_job_id", sdk_job_id),
                )
            ):
                raise ExecutionBackendError(
                    "authenticated SLURM request identity collision"
                )
            if row is not None and row["logical_attempt_id"] != logical_attempt_id:
                raise ExecutionBackendError(
                    "authenticated SLURM logical-attempt identity collision"
                )
            if row is not None and float(row["time_limit_seconds"]) != float(
                time_limit_seconds
            ):
                raise ExecutionBackendError(
                    "authenticated SLURM time-limit identity collision"
                )
            if row is not None and row["max_output_bytes"] != max_output_bytes:
                raise ExecutionBackendError(
                    "authenticated SLURM output-limit identity collision"
                )
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        assert row is not None
        return self._verify_row(row), created

    def _row(self, connection: sqlite3.Connection, request_id: str) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM command_runs WHERE request_id = ?", (request_id,)
        ).fetchone()
        if row is None:
            raise ExecutionBackendError("SLURM command ledger row disappeared")
        return self._verify_row(row)  # type: ignore[return-value]

    def _update_row(
        self,
        connection: sqlite3.Connection,
        request_id: str,
        *,
        state: str,
        sdk_job_id: str | None = None,
        backend_job_id: str | None = None,
        attestation_digest: str | None = None,
        resource_receipt_json: str | None = None,
        resource_receipt_digest: str | None = None,
        returncode: int | None = None,
        timed_out: bool | None = None,
        cancellation_deadline_epoch: float | None = None,
        terminal_at_epoch: float | None = None,
        resume_attempts: int | None = None,
        cancel_attempts: int | None = None,
    ) -> sqlite3.Row:
        current = self._row(connection, request_id)
        values = dict(self._row_payload(current))
        values.update({
            "attestation_digest": (
                attestation_digest
                if attestation_digest is not None
                else current["attestation_digest"]
            ),
            "resource_receipt_json": (
                resource_receipt_json
                if resource_receipt_json is not None
                else current["resource_receipt_json"]
            ),
            "resource_receipt_digest": (
                resource_receipt_digest
                if resource_receipt_digest is not None
                else current["resource_receipt_digest"]
            ),
            "sdk_job_id": (
                sdk_job_id if sdk_job_id is not None else current["sdk_job_id"]
            ),
            "backend_job_id": (
                backend_job_id
                if backend_job_id is not None
                else current["backend_job_id"]
            ),
            "state": state,
            "returncode": (
                returncode if returncode is not None else current["returncode"]
            ),
            "timed_out": (
                int(timed_out)
                if timed_out is not None
                else int(current["timed_out"])
            ),
            "revision": int(current["revision"]) + 1,
            "cancellation_deadline_epoch": (
                cancellation_deadline_epoch
                if cancellation_deadline_epoch is not None
                else current["cancellation_deadline_epoch"]
            ),
            "terminal_at_epoch": (
                terminal_at_epoch
                if terminal_at_epoch is not None
                else current["terminal_at_epoch"]
            ),
            "resume_attempts": (
                resume_attempts
                if resume_attempts is not None
                else current["resume_attempts"]
            ),
            "cancel_attempts": (
                cancel_attempts
                if cancel_attempts is not None
                else current["cancel_attempts"]
            ),
        })
        accounting_marker = self._transfer_state(connection, request_id, kind="accounting-terminal-observed")
        if current["state"] == "AccountingUncertain" and accounting_marker is None:
            raise ExecutionBackendError("durable incomplete accounting fence was removed")
        if accounting_marker is not None:
            if values["resource_receipt_json"] is None:
                values.update(state="AccountingUncertain", returncode=None, terminal_at_epoch=None)
            else:
                # A new receipt clears the display fence only after independent
                # whole-allocation validation. The immutable marker remains.
                self._trusted_command_accounting(values)
        if all(
            values[name] == current[name]
            for name in (
                "attestation_digest",
                "resource_receipt_json",
                "resource_receipt_digest",
                "sdk_job_id",
                "backend_job_id",
                "state",
                "returncode",
                "timed_out",
                "cancellation_deadline_epoch",
                "terminal_at_epoch",
                "resume_attempts",
                "cancel_attempts",
            )
        ):
            return current
        row_hmac = self._row_hmac(values)
        with connection:
            cursor = connection.execute(
                """
                UPDATE command_runs
                SET attestation_digest = ?, resource_receipt_json = ?,
                    resource_receipt_digest = ?, sdk_job_id = ?,
                    backend_job_id = ?, state = ?,
                    returncode = ?, timed_out = ?, cancellation_deadline_epoch = ?,
                    terminal_at_epoch = ?, resume_attempts = ?, cancel_attempts = ?,
                    revision = ?, row_hmac = ?
                WHERE request_id = ? AND revision = ? AND row_hmac = ?
                """,
                (
                    values["attestation_digest"],
                    values["resource_receipt_json"],
                    values["resource_receipt_digest"],
                    values["sdk_job_id"],
                    values["backend_job_id"],
                    values["state"],
                    values["returncode"],
                    values["timed_out"],
                    values["cancellation_deadline_epoch"],
                    values["terminal_at_epoch"],
                    values["resume_attempts"],
                    values["cancel_attempts"],
                    values["revision"],
                    row_hmac,
                    request_id,
                    current["revision"],
                    current["row_hmac"],
                ),
            )
            if cursor.rowcount != 1:
                raise ExecutionBackendError(
                    "SLURM command ledger changed during authenticated update"
                )
        return self._row(connection, request_id)

    @staticmethod
    def _normalized_status(raw: Any) -> str:
        value = getattr(raw, "status", raw)
        if isinstance(value, Mapping):
            value = value.get("status")
        if not isinstance(value, str) or not value.strip():
            return "Uncertain"
        token = re.sub(r"[^a-z]", "", value.casefold())
        if token in _PENDING_STATES:
            return "Pending"
        if token in _RUNNING_STATES:
            return "Running"
        if token in _SUCCESS_STATES:
            return "Complete"
        if token in _TIMEOUT_STATES:
            return "Timeout"
        if token in _PREEMPTED_STATES:
            return "Preempted"
        if token in _ERROR_STATES:
            return "Error"
        if token in _CANCELED_STATES:
            return "Canceled"
        return "Uncertain"

    def _scheduler_status(
        self,
        sdk: Any,
        job_id: str,
        *,
        deadline_epoch_seconds: float,
    ) -> str:
        try:
            return self._normalized_status(sdk.get_job_status(
                job_id,
                deadline_epoch_seconds=deadline_epoch_seconds,
            ))
        except Exception as exc:
            raise RetryableTrialError(
                f"TAO SLURM status for job {job_id} is uncertain"
            ) from exc

    def _bounded_logs(
        self,
        sdk: Any,
        job_id: str,
        *,
        deadline_epoch_seconds: float,
        max_output_bytes: int,
    ) -> str:
        """Retrieve one SDK-source-bounded log tail and verify its byte contract."""
        try:
            validate_capture_limit(max_output_bytes)
        except ValueError as exc:
            raise ExecutionBackendError(
                "authenticated SLURM log limit is invalid"
            ) from exc
        try:
            logs = sdk.get_job_logs(
                job_id,
                tail=self.options.log_tail_lines,
                max_output_bytes=max_output_bytes,
                deadline_epoch_seconds=deadline_epoch_seconds,
            )
        except (TypeError, ValueError) as exc:
            raise ExecutionBackendError(
                "TAO SLURM SDK rejected the bounded log response contract"
            ) from exc
        except Exception as exc:
            raise RetryableTrialError(
                f"TAO SLURM logs for terminal job {job_id} are unavailable"
            ) from exc
        if not isinstance(logs, str):
            raise ExecutionBackendError(
                "TAO SLURM SDK violated the bounded log response contract"
            )
        if len(logs.encode("utf-8")) > max_output_bytes:
            raise ExecutionBackendError(
                "TAO SLURM SDK violated the authenticated log byte ceiling"
            )
        logs = _SECRET_VALUE.sub("[REDACTED]", logs)
        encoded = logs.encode("utf-8")
        if len(encoded) > max_output_bytes:
            logs = encoded[-max_output_bytes:].decode("utf-8", errors="ignore")
        return logs[-self.options.max_log_chars:]

    def _attestation_digest(
        self, row: Mapping[str, Any], *, required: bool,
        expected_contract: Mapping[str, Any] | None = None, scheduler_job_id: str | None = None,
        observations: list[Mapping[str, Any]] | None = None,
    ) -> str | None:
        """Validate exact per-node receipts written before the trainer starts."""
        # pylint: disable=too-many-boolean-expressions
        request_id = row["request_id"]
        job_id = row["sdk_job_id"]
        directory = self.attestation_root / request_id
        expected_names = {
            f"{_ATTESTATION_PREFIX}-{index}.json"
            for index in range(self.options.num_nodes)
        }
        try:
            directory_descriptor = open_directory_nofollow(directory)
        except FileNotFoundError as exc:
            if required:
                raise RetryableTrialError(
                    "TAO SLURM completed without every same-job remote attestation"
                ) from exc
            return None
        except OSError as exc:
            raise ExecutionBackendError(
                "SLURM remote attestation path is unsafe"
            ) from exc
        try:
            directory_before = os.fstat(directory_descriptor)
            if (
                not stat.S_ISDIR(directory_before.st_mode)
                or directory_before.st_uid != os.geteuid()
                or stat.S_IMODE(directory_before.st_mode)
                & (stat.S_IRWXG | stat.S_IRWXO)
            ):
                raise ExecutionBackendError(
                    "SLURM remote attestation path is unsafe"
                )
            try:
                actual_names = set(os.listdir(directory_descriptor))
            except OSError as exc:
                raise ExecutionBackendError(
                    "SLURM remote attestation directory is unreadable"
                ) from exc
            retained_bootstrap = ".allocation-" + request_id[:24]
            has_retained_bootstrap = actual_names == expected_names | {retained_bootstrap}
            if actual_names != expected_names and not has_retained_bootstrap:
                if required and actual_names.issubset(expected_names):
                    raise RetryableTrialError(
                        "TAO SLURM completed without every same-job remote attestation"
                    )
                if actual_names:
                    raise ExecutionBackendError(
                        "TAO SLURM remote attestation directory contains "
                        "unexpected files"
                    )
                return None
            receipts = self._read_attestation_receipts(
                directory_descriptor,
                row=row,
                request_id=request_id,
                job_id=job_id,
                expected_contract=expected_contract, scheduler_job_id=scheduler_job_id,
            )
            if has_retained_bootstrap:
                from .slurm_interrupted_artifacts import validate_retained_bootstrap
                try:
                    validate_retained_bootstrap(
                        self, directory_descriptor, retained_bootstrap, row,
                        expected_contract, scheduler_job_id, receipts,
                    )
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise ExecutionBackendError("interrupted bootstrap artifacts failed authentication") from exc
                expected_names.add(retained_bootstrap)
            directory_after = os.fstat(directory_descriptor)
            try:
                final_names = set(os.listdir(directory_descriptor))
            except OSError as exc:
                raise ExecutionBackendError(
                    "SLURM remote attestation directory is unreadable"
                ) from exc
            stable_fields = (
                "st_dev", "st_ino", "st_mode", "st_uid", "st_nlink",
                "st_mtime_ns", "st_ctime_ns",
            )
            if final_names != expected_names or any(
                getattr(directory_before, field)
                != getattr(directory_after, field)
                for field in stable_fields
            ):
                raise ExecutionBackendError(
                    "SLURM remote attestation directory changed during read"
                )
            try:
                lexical_descriptor = open_directory_nofollow(directory)
            except OSError as exc:
                raise ExecutionBackendError(
                    "SLURM remote attestation directory changed during read"
                ) from exc
            try:
                if not self._same_file_identity(
                    os.fstat(lexical_descriptor), directory_after
                ):
                    raise ExecutionBackendError(
                        "SLURM remote attestation directory changed during read"
                    )
            finally:
                os.close(lexical_descriptor)
            if observations is not None:
                observations.extend(receipts)
            return canonical_hash(receipts)
        finally:
            os.close(directory_descriptor)

    def _read_attestation_receipts(
        self,
        directory_descriptor: int,
        *,
        row: Mapping[str, Any],
        request_id: str,
        job_id: str,
        expected_contract: Mapping[str, Any] | None = None, scheduler_job_id: str | None = None,
    ) -> list[Mapping[str, Any]]:
        """Read every receipt through stable no-follow file descriptors."""
        # pylint: disable=too-many-boolean-expressions
        token = hmac.new(
            self._authentication_key(),
            f"remote-attestation:{request_id}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        receipts: list[Mapping[str, Any]] = []
        required_fields = {
            "protocol", "contract_hash", "attestation_scope",
            "request_identity", "sdk_job_id", "node_index", "checks",
            "hardware", "token",
        }
        if self.remote_namespace is not None:
            if expected_contract is None or scheduler_job_id is None:
                raise ExecutionBackendError("v2 attestation requires actual collected scheduler identity")
            required_fields.add("allocation_admission")
        for index in range(self.options.num_nodes):
            name = f"{_ATTESTATION_PREFIX}-{index}.json"
            descriptor = -1
            try:
                descriptor = os.open(
                    name,
                    os.O_RDONLY
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_CLOEXEC", 0),
                    dir_fd=directory_descriptor,
                )
                before = os.fstat(descriptor)
                if (
                    not stat.S_ISREG(before.st_mode)
                    or before.st_uid != os.geteuid()
                    or before.st_nlink != 1
                    or before.st_size > _MAX_ATTESTATION_BYTES
                    or stat.S_IMODE(before.st_mode)
                    & (stat.S_IRWXG | stat.S_IRWXO)
                ):
                    raise ExecutionBackendError(
                        "SLURM remote attestation is oversized or has unsafe "
                        "permissions"
                    )
                content = bytearray()
                while len(content) <= _MAX_ATTESTATION_BYTES:
                    chunk = os.read(
                        descriptor,
                        min(
                            65_536,
                            _MAX_ATTESTATION_BYTES + 1 - len(content),
                        ),
                    )
                    if not chunk:
                        break
                    content.extend(chunk)
                after = os.fstat(descriptor)
                current = os.stat(
                    name,
                    dir_fd=directory_descriptor,
                    follow_symlinks=False,
                )
                stable_fields = (
                    "st_dev", "st_ino", "st_mode", "st_uid", "st_nlink",
                    "st_size", "st_mtime_ns", "st_ctime_ns",
                )
                if (
                    len(content) > _MAX_ATTESTATION_BYTES
                    or any(
                        getattr(before, field) != getattr(after, field)
                        for field in stable_fields
                    )
                    or not stat.S_ISREG(current.st_mode)
                    or not self._same_file_identity(current, after)
                ):
                    raise ExecutionBackendError(
                        "SLURM remote attestation identity changed during read"
                    )
                receipt = json.loads(bytes(content).decode("utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise ExecutionBackendError(
                    "SLURM remote attestation is unreadable or malformed"
                ) from exc
            finally:
                if descriptor >= 0:
                    os.close(descriptor)
            checks = receipt.get("checks") if isinstance(receipt, Mapping) else None
            hardware = receipt.get("hardware") if isinstance(receipt, Mapping) else None
            if (
                not isinstance(receipt, Mapping)
                or set(receipt) != required_fields
                or receipt.get("protocol") != (
                    REMOTE_SANDBOX_PROTOCOL if self.remote_namespace is None else self.remote_namespace.execution_protocol)
                or receipt.get("contract_hash") != row["contract_digest"]
                or receipt.get("attestation_scope")
                != "same-scheduler-job/remote-worker"
                or receipt.get("request_identity") != request_id
                or receipt.get("sdk_job_id") != job_id
                or receipt.get("node_index") != index
                or receipt.get("token") != token
                or not isinstance(checks, Mapping)
                or set(checks) != _REMOTE_ATTESTATION_CHECKS
                or any(value is not True for value in checks.values())
                or not isinstance(hardware, Mapping)
                or set(hardware) != {
                    "accelerator_type_required", "observed_accelerator_names",
                    "observed_accelerator_count", "gpu_count_per_node", "num_nodes",
                    "cpu_count_required", "cpu_environment",
                    "affinity_cpu_count",
                }
                or hardware.get("accelerator_type_required")
                != self.hardware_contract["accelerator_type"]
                or hardware.get("observed_accelerator_count")
                != self.options.gpu_count
                or hardware.get("gpu_count_per_node") != self.options.gpu_count
                or hardware.get("num_nodes") != self.options.num_nodes
                or hardware.get("cpu_count_required")
                != self.hardware_contract["cpu_count"]
                or hardware.get("affinity_cpu_count")
                != self.hardware_contract["cpu_count"]
                or not isinstance(hardware.get("cpu_environment"), Mapping)
                or hardware["cpu_environment"].get("SLURM_CPUS_PER_TASK")
                != self.hardware_contract["cpu_count"]
                or hardware["cpu_environment"].get("SLURM_CPUS_ON_NODE")
                != self.hardware_contract["cpu_count"]
                or not isinstance(hardware.get("observed_accelerator_names"), list)
                or len(hardware["observed_accelerator_names"])
                != self.options.gpu_count
                or any(
                    not isinstance(name, str) or not name.strip()
                    for name in hardware["observed_accelerator_names"]
                )
            ):
                raise ExecutionBackendError(
                    "TAO SLURM same-job remote attestation is invalid"
                )
            if expected_contract is not None:
                allocation = receipt["allocation_admission"]
                if expected_contract["protocol"] == SAME_USERNS_PROTOCOL:
                    try:
                        validate_admission_receipt(allocation, expected_contract, scheduler_job_id)
                    except (ValueError, KeyError, TypeError) as exc:
                        raise ExecutionBackendError("same-job v3 allocation admission changed execution lineage") from exc
                    receipts.append(json.loads(canonical_json(receipt)))
                    continue
                identity_fields = {
                    "request_identity", "sdk_job_id", "image", "image_identity", "stage_request_sha256",
                    "stage_receipt_sha256", "runtime_namespace_sha256", "runtime_contract_sha256",
                    "recipe_content_hash", "source_identity",
                }
                other_fields = {
                    "version", "profile", "physical_selector", "runtime_cuda_token", "slurm_job_id",
                    "slurm_step_id", "host_origin", "cgroup_binding", "original_sandbox_argv_sha256",
                    "resolved_sandbox_argv_sha256",
                }
                if (not isinstance(allocation, Mapping) or set(allocation) != identity_fields | other_fields
                        or type(allocation["version"]) is not int or allocation["version"] != 1
                        or allocation["profile"] != "slurm-physical-ordinal-or-preserved-cuda-zero-v1"
                        or any(allocation[key] != expected_contract[key] for key in identity_fields)
                        or allocation["slurm_job_id"] != scheduler_job_id
                        or allocation["original_sandbox_argv_sha256"] != canonical_hash(expected_contract["sandbox_argv"])
                        or type(allocation["resolved_sandbox_argv_sha256"]) is not str
                        or _DIGEST.fullmatch(allocation["resolved_sandbox_argv_sha256"]) is None):
                    raise ExecutionBackendError("same-job allocation admission changed execution lineage")
            receipts.append(json.loads(canonical_json(receipt)))
        return receipts

    def _validate_allocation_receipt(self, raw: Any, row: Mapping[str, Any], *,
                                     state: str | None, backend_digest: str | None = None) -> float:
        """Independently join the selected measurement to authenticated command clocks."""
        accounting = self.options.accounting_module
        from . import slurm_node_failure
        if isinstance(raw, Mapping) and raw.get("provenance") == slurm_node_failure.PROVENANCE:
            connection = self._connect()
            try:
                consent = self._transfer_state(connection, self.options_fingerprint, kind="node-failure-recovery")
            finally:
                connection.close()
            authority = raw.get("recovery", {})
            if (
                accounting is not slurm_terminal_census_v6
                or consent is None
                or any(authority.get(key) != value for key, value in consent.items())
            ):
                raise ExecutionBackendError("node-failure receipt lacks authenticated operator authorization")
            if (
                authority.get("request_identity") != row["request_id"]
                or authority.get("contract_sha256") != row["contract_digest"]
                or authority.get("capability_sha256") != row["capability_digest"]
            ):
                raise ExecutionBackendError("node-failure receipt lacks authenticated operator authorization")
            accounting = slurm_node_failure
        if self.options.memory_bytes_per_node is not None:
            if not isinstance(raw, Mapping):
                raise ExecutionBackendError("memory accounting receipt is unavailable")
            raw = dict(raw)
            declared = raw.pop("memory_enforcement", None)
            observed = memory_observation(raw, self.options.memory_bytes_per_node)
            if canonical_json(declared) != canonical_json(observed):
                raise ExecutionBackendError("resident memory observation differs from authenticated census")
        window = ({"created_at_epoch": row["created_at_epoch"], "deadline_epoch": row["deadline_epoch"]}
                  if accounting in (slurm_accounting_census, slurm_terminal_census,
                                    slurm_terminal_census_v5, slurm_terminal_census_v6, slurm_node_failure) else {})
        return accounting.validate_receipt(
            raw, sdk_job_id=row["sdk_job_id"], cpu_count=self.hardware_contract["cpu_count"],
            gpu_count=int(row["gpu_count"]) * int(row["num_nodes"]),
            state=state, backend_digest=backend_digest, **window,
        )

    def _resource_receipt(
        self,
        connection: sqlite3.Connection,
        sdk: Any,
        row: Mapping[str, Any],
        state: str,
        *,
        deadline_epoch_seconds: float,
    ) -> tuple[str, str]:
        """Capture complete allocation evidence, never substitute legacy/fallback."""
        self.options.require_complete_accounting()
        backend_row = connection.execute(
            "SELECT value FROM metadata WHERE key = 'backend_identity_sha256'"
        ).fetchone()
        if backend_row is None:
            raise ExecutionBackendError("SLURM ledger lacks backend identity")
        existing = row["resource_receipt_json"]
        if isinstance(existing, str):
            # Do not silently refresh/relabel a cached root-only receipt.
            self._trusted_command_accounting(row)
            cached = json.loads(existing)
            self._validate_allocation_receipt(cached["sdk_receipt"], row,
                                              state=state, backend_digest=backend_row["value"])
            return existing, row["resource_receipt_digest"]
        # Persist independently of mutable status observations, before querying.
        # Unknown/Pending/Running on a later poll cannot erase this authenticated
        # terminal-observed/incomplete invariant. Only the selected complete evidence can
        # satisfy it; the historical marker itself is never deleted or rewritten.
        self._transfer_state(connection, row["request_id"], {
            "version": 1, "request_identity": row["request_id"], "sdk_job_id": row["sdk_job_id"],
            "accounting_profile": self.options.accounting_module.PROFILE,
        }, kind="accounting-terminal-observed")
        self._update_row(connection, row["request_id"], state="AccountingUncertain")
        try:
            from . import slurm_node_failure
            candidate = (slurm_node_failure.observe(self, connection, sdk, row, deadline_epoch_seconds)
                         if state in {"Error", "Canceled"} else None)
            candidate = candidate if candidate is not None else sdk.get_job_allocation_usage(
                row["sdk_job_id"], deadline_epoch_seconds=deadline_epoch_seconds,
            )
        except (TimeoutError, TimeoutExpired, ConnectionError) as exc:
            raise DeferredTerminalObservationError(
                "terminal allocation observation unavailable; retain reservation and retry observation only"
            ) from exc
        except DeferredTerminalObservationError:
            raise
        except ExecutionBackendError:
            # Preserve the controller-owned refusal boundary for diagnostics;
            # do not expose arbitrary SDK/transport exception contents.
            raise
        except Exception as exc:
            raise ExecutionBackendError("terminal allocation observation failed") from exc
        if candidate is None:
            # The SDK cannot authenticate a complete census yet. This proves
            # neither zero usage nor a transient cause; bounded observation may
            # retry, but execution and budget release remain fenced throughout.
            raise DeferredTerminalObservationError(
                "complete allocation accounting unavailable; retain reservation and retry observation only"
            )
        try:
            encoded_candidate = canonical_json(candidate)
            if len(encoded_candidate.encode("utf-8")) > _MAX_RESOURCE_RECEIPT_BYTES:
                raise ValueError("oversized complete allocation receipt")
            raw = json.loads(encoded_candidate)
            accelerators = int(row["gpu_count"]) * int(row["num_nodes"])
            cpus = self.hardware_contract["cpu_count"]
            # A cached SDK cancellation label can race the scheduler's final
            # TIMEOUT. The complete independently validated census owns the
            # terminal cause; never substitute a root-only status observation.
            seconds = self._validate_allocation_receipt(raw, row, state=None, backend_digest=backend_row["value"])
            from .slurm_terminal_status import reconcile_terminal_cache
            state = reconcile_terminal_cache(
                self, connection, sdk, row, state, raw, deadline_epoch_seconds,
            )
        except (TimeoutError, TimeoutExpired, ConnectionError) as exc:
            raise DeferredTerminalObservationError(
                "terminal-cache reconciliation unavailable; retain reservation and retry observation only"
            ) from exc
        except Exception as exc:
            self._update_row(connection, row["request_id"], state="AccountingUncertain")
            raise ExecutionBackendError(
                "complete allocation accounting unavailable; retain reservation and retry observation only"
            ) from exc
        selected = (slurm_node_failure if raw.get("provenance") == slurm_node_failure.PROVENANCE
                    else self.options.accounting_module)
        receipt = {
            "receipt_kind": selected.RECEIPT_KIND,
            "scheduler_state": state,
            "sdk_receipt": raw,
            "accounting": {
                "basis": selected.BASIS,
                "accounted_seconds": seconds,
                "requested_accelerator_count": accelerators,
                "accounted_gpu_seconds": seconds * accelerators,
                "requested_cpu_count": cpus,
                "accounted_cpu_seconds": seconds * cpus,
            },
        }
        encoded = canonical_json(receipt)
        if len(encoded.encode("utf-8")) > _MAX_RESOURCE_RECEIPT_BYTES:
            raise ExecutionBackendError("SLURM scheduler resource receipt is oversized")
        return encoded, canonical_hash(receipt)

    @staticmethod
    def _terminal_returncode(state: str, *, timed_out: bool) -> int:
        if state == "Complete":
            return 0
        if timed_out or state == "Timeout":
            return 124
        if state == "Preempted":
            return 143
        if state == "Canceled":
            return 130
        return 1

    def _trusted_command_accounting(
        self, row: Mapping[str, Any],
    ) -> tuple[ResourceProfile, Mapping[str, str], Mapping[str, str]]:
        """Translate one authenticated scheduler receipt into typed resources."""
        # pylint: disable=too-many-boolean-expressions
        resource_json = row["resource_receipt_json"]
        resource_digest = row["resource_receipt_digest"]
        if not isinstance(resource_json, str) or not isinstance(resource_digest, str):
            raise ExecutionBackendError(
                "terminal SLURM command lacks authenticated resource accounting"
            )
        try:
            receipt = json.loads(resource_json)
        except json.JSONDecodeError as exc:  # HMAC verification normally catches this.
            raise ExecutionBackendError(
                "terminal SLURM resource accounting is malformed"
            ) from exc
        accounting = receipt.get("accounting")
        if receipt.get("receipt_kind") == unsubmitted.RECEIPT_KIND:
            try:
                unsubmitted.validate_receipt(receipt, row, cpu_count=self.hardware_contract["cpu_count"])
            except (TypeError, ValueError) as exc:
                raise ExecutionBackendError("invalid no-submission accounting proof") from exc
            source = f"authenticated_no_submission_receipt:{resource_digest}"
            return (ResourceProfile(), MappingProxyType({}), MappingProxyType({
                "no_submission_receipt": source, "request_identity": str(row["request_id"]),
            }))
        if not isinstance(accounting, Mapping):
            raise ExecutionBackendError(
                "terminal SLURM resource accounting payload is invalid"
            )
        seconds = accounting.get("accounted_seconds")
        gpu_seconds = accounting.get("accounted_gpu_seconds")
        accelerator_count = accounting.get("requested_accelerator_count")
        cpu_seconds = accounting.get("accounted_cpu_seconds")
        cpu_count = accounting.get("requested_cpu_count")
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not math.isfinite(float(seconds))
            or seconds < 0
            or isinstance(gpu_seconds, bool)
            or not isinstance(gpu_seconds, (int, float))
            or not math.isfinite(float(gpu_seconds))
            or gpu_seconds < 0
            or isinstance(accelerator_count, bool)
            or not isinstance(accelerator_count, int)
            or accelerator_count <= 0
            or isinstance(cpu_seconds, bool)
            or not isinstance(cpu_seconds, (int, float))
            or not math.isfinite(float(cpu_seconds))
            or cpu_seconds < 0
            or isinstance(cpu_count, bool)
            or not isinstance(cpu_count, int)
            or cpu_count != self.hardware_contract["cpu_count"]
            or not math.isclose(
                float(gpu_seconds),
                float(seconds) * accelerator_count,
            )
            or not math.isclose(
                float(cpu_seconds),
                float(seconds) * cpu_count,
            )
        ):
            raise ExecutionBackendError(
                "terminal SLURM resource accounting values are invalid"
            )
        basis = accounting.get("basis")
        if not isinstance(basis, str) or not basis:
            raise ExecutionBackendError(
                "terminal SLURM resource accounting basis is invalid"
            )
        if self.options.resource_accounting_protocol is not None:
            from . import slurm_node_failure
            selected = (slurm_node_failure if receipt.get("receipt_kind") == slurm_node_failure.RECEIPT_KIND
                        else self.options.accounting_module)
            measured = self._validate_allocation_receipt(receipt.get("sdk_receipt"), row,
                                                         state=receipt.get("scheduler_state"))
            if (set(receipt) != {"receipt_kind", "scheduler_state", "sdk_receipt", "accounting"}
                    or receipt["receipt_kind"] != selected.RECEIPT_KIND
                    or receipt["scheduler_state"] not in {"Complete", "Error", "Canceled", "Timeout", "Preempted"}
                    or set(accounting) != {"basis", "accounted_seconds", "requested_accelerator_count",
                                           "accounted_gpu_seconds", "requested_cpu_count", "accounted_cpu_seconds"}
                    or basis != selected.BASIS or seconds != measured
                    or resource_digest != canonical_hash(receipt)
                    or accelerator_count != int(row["gpu_count"]) * int(row["num_nodes"])):
                raise ExecutionBackendError("complete allocation accounting wrapper differs")
        values: dict[str, Any] = {
            "wall_time_seconds": float(seconds),
            "gpu_hours": float(gpu_seconds) / 3600.0,
            "accelerator_count": accelerator_count,
            "cpu_hours": float(cpu_seconds) / 3600.0,
            "cpu_count": cpu_count,
        }
        raw = receipt.get("sdk_receipt")
        if isinstance(raw, Mapping):
            peak_memory = (raw["memory_enforcement"]["peak_rss_bytes"]
                           if self.options.memory_bytes_per_node is not None else raw.get("peak_memory_bytes"))
            if (
                not isinstance(peak_memory, bool)
                and isinstance(peak_memory, int)
                and peak_memory >= 0
            ):
                values["peak_cpu_memory_bytes"] = peak_memory
        source = (
            "authenticated_scheduler_resource_receipt:"
            f"{resource_digest}:{basis}"
        )
        provenance = {name: source for name in values}
        evidence = {
            "request_identity": str(row["request_id"]),
            "sdk_job_id": str(row["sdk_job_id"]),
            "execution_contract_hash": str(row["contract_digest"]),
            "capability_hash": str(row["capability_digest"]),
            "resource_receipt_hash": resource_digest,
            "output_capture_limit_bytes": str(row["max_output_bytes"]),
        }
        if row["backend_job_id"] is not None:
            evidence["backend_job_id"] = str(row["backend_job_id"])
        if row["attestation_digest"] is not None:
            evidence["attestation_receipt_hash"] = str(
                row["attestation_digest"]
            )
        return (
            ResourceProfile(**values),
            MappingProxyType(provenance),
            MappingProxyType(evidence),
        )

    def configure_node_failure_recovery(self, value):
        """Authorize a separate narrow operational recovery without changing SDK pins."""
        from .slurm_node_failure import configure
        configure(self, value)

    def _node_failure_job(self, row):
        """Project authenticated command facts without granting recovery authority."""
        return {
            "scheduler_resource_receipt": json.loads(row["resource_receipt_json"]),
            "scheduler_resource_receipt_sha256": row["resource_receipt_digest"],
            "request_identity": row["request_id"], "contract_sha256": row["contract_digest"],
            "sdk_capability_sha256": row["capability_digest"], "sdk_job_id": row["sdk_job_id"],
            "state": row["state"], "returncode": row["returncode"],
            "requested_cpu_count": self.hardware_contract["cpu_count"],
            "requested_accelerator_count": row["gpu_count"] * row["num_nodes"],
            "created_at_epoch": row["created_at_epoch"], "deadline_epoch": row["deadline_epoch"],
        }

    def _node_failed_evaluation(self, connection, row):
        """Require original evaluator intent and a complete authorized failure charge."""
        from . import slurm_node_failure
        return (row["state"] == "Error" and row["resource_receipt_json"] is not None
                and self._transfer_state(connection, row["request_id"], kind="evaluation-dispatch-authority") is not None
                and slurm_node_failure.from_job(self._node_failure_job(row)))

    def _register_training(self, connection, request, row, created):
        """Bind sealed-lineage training intent before first submission only.

        A row claimed before this intent existed stays without it, so its
        allocated node failure keeps the original terminal classification.
        """
        record = {"version": 1, "logical_attempt_id": request.logical_attempt_id,
                  "request_identity": row["request_id"]}
        if created or self._transfer_state(
                connection, row["request_id"], kind="training-dispatch-authority") is not None:
            self._transfer_state(connection, row["request_id"], record, kind="training-dispatch-authority")

    def _node_failed_training(self, connection, row):
        """Require consented sealed-lineage training and a complete charged allocation."""
        from . import slurm_node_failure
        if (row["state"] != "Error" or row["resource_receipt_json"] is None
                or self._transfer_state(connection, row["request_id"], kind="evaluation-dispatch-authority") is not None):
            return None
        intent = self._transfer_state(connection, row["request_id"], kind="training-dispatch-authority")
        if intent is None:
            return None
        if intent != {"version": 1, "logical_attempt_id": row["logical_attempt_id"],
                      "request_identity": row["request_id"]}:
            raise ExecutionBackendError("training recovery intent differs from its command")
        limit = slurm_node_failure.training_limit(self, connection)
        if limit is None or not slurm_node_failure.training_from_job(self._node_failure_job(row)):
            return None
        return limit

    def _node_failed_startup(self, row):
        """No app launch may reuse its exact dispatched input, never partial output."""
        from . import slurm_node_failure
        return (row["state"] == "Error" and row["resource_receipt_json"] is not None
                and slurm_node_failure.startup_from_job(self._node_failure_job(row)))

    def _memory_returncode(self, returncode, resource_json):
        """Refuse successful execution without erasing complete authenticated allocation usage."""
        if self.options.memory_bytes_per_node is not None:
            observed = json.loads(resource_json)["sdk_receipt"]["memory_enforcement"]
            if observed["within_limit"] is not True and returncode == 0:
                return 1
        return returncode

    def _terminal_observation_deadline(self) -> float:
        """Bound terminal readback identically during execution and public resume."""
        seconds = (self.options.cancellation_grace_seconds
                   if self.options.terminal_observation_seconds is None
                   else self.options.terminal_observation_seconds)
        return self._wall_time() + seconds

    def _host_deadline(self, connection, row, *, state=None, resource_json=None):
        """Authenticate separately retained host cause; never reinterpret sacct."""
        value = self._transfer_state(connection, row["request_id"], kind="host-terminal")
        try:
            # Initial terminal observation has validated accounting in memory,
            # but must not publish a terminal row until outputs are collected.
            # Recovery uses the already authenticated persisted receipt instead.
            encoded = row["resource_receipt_json"] if resource_json is None else resource_json
            accounting = json.loads(encoded) if encoded else {}
            matched = slurm_host_deadline.validate(
                value, request_identity=row["request_id"], sdk_job_id=row["sdk_job_id"],
                slurm_job_id=accounting.get("sdk_receipt", {}).get("slurm_job_id"), contract_hash=row["contract_digest"],
                scheduler_state=row["state"] if state is None else state,
                time_limit_seconds=float(row["time_limit_seconds"]))
            # Only a proven resident-memory violation keeps the interruption
            # nonresumable. Unobservable usage (sacct lost every MaxRSS) does
            # not erase the authenticated host deadline; a missing observation
            # record under an enforced limit is still refused.
            within = accounting.get("sdk_receipt", {}).get("memory_enforcement", {}).get("within_limit", False)
            return matched and (self.options.memory_bytes_per_node is None or within is True or within is None)
        except (TypeError, ValueError) as exc:
            raise ExecutionBackendError("invalid authenticated host deadline evidence") from exc

    def _observe_host_deadline(self, connection, sdk, row, *, state, deadline, resource_json):
        """Read only prospectively declared, protected same-job host evidence."""
        if state != "Error" or self.remote_namespace is None:
            return False
        if self._transfer_state(connection, row["request_id"], kind="host-terminal") is None:
            capability = connection.execute("SELECT value FROM metadata WHERE key = 'sdk_capability_json'").fetchone()
            if capability is None or slurm_host_deadline.FEATURE not in json.loads(capability["value"])["features"]:
                return False
            stage = self._transfer_state(connection, row["request_id"])
            method = getattr(sdk, "get_execution_terminal", None)
            if stage is None or not callable(method):
                raise ExecutionBackendError("declared host terminal observation is unavailable")
            try:
                observed = method(stage["request"], deadline_epoch_seconds=deadline)
            except (ValueError, TypeError) as exc:
                raise ExecutionBackendError("protected host terminal readback is invalid") from exc
            except Exception as exc:
                raise DeferredTerminalObservationError("protected host terminal readback is incomplete") from exc
            if observed is None:
                return False
            self._transfer_state(connection, row["request_id"], observed, kind="host-terminal")
        return self._host_deadline(connection, row, state=state, resource_json=resource_json)

    def _terminal_result(
        self,
        connection: sqlite3.Connection,
        sdk: Any,
        request_id: str,
        state: str,
    ) -> CommandRunResult:
        row = self._row(connection, request_id)
        job_id = row["sdk_job_id"]
        if not isinstance(job_id, str) or not job_id:
            raise RetryableTrialError(
                "terminal SLURM ledger entry lacks a scheduler identity"
            )
        # Scheduler writers are already terminal here. Use a new, bounded
        # control-plane observation window for staged readback/logs/accounting.
        # Large immutable input/image revalidation need not fit the scheduler's
        # cancellation tail. This never extends an allocation or its reservation;
        # omission retains the original timeout and options fingerprint.
        observation_deadline = self._terminal_observation_deadline()
        expected_contract, scheduler_job_id = None, None
        collected = None
        observed_attestations: list[Mapping[str, Any]] = []
        resource_json, resource_digest = self._resource_receipt(
            connection, sdk, row, state, deadline_epoch_seconds=observation_deadline,
        )
        accounting = json.loads(resource_json)
        state = accounting["scheduler_state"]
        timed_out = bool(row["timed_out"]) or state == "Timeout"
        returncode = self._terminal_returncode(state, timed_out=timed_out)
        never_allocated = accounting["sdk_receipt"].get("allocation_outcome") == "never_allocated"
        row = self._row(connection, request_id)
        # A failed/cancelled allocation has no consumable scientific result. Its
        # independently authenticated terminal census still owns accounting;
        # interrupted bootstrap files must not prevent that reconciliation.
        # Leave all outputs untouched for forensics. Timeout/preemption paths
        # retain collection because they may supply authenticated resume state.
        host_deadline = (not never_allocated and self._observe_host_deadline(
            connection, sdk, row, state=state, deadline=observation_deadline, resource_json=resource_json))
        if host_deadline:
            timed_out, returncode = True, 124
        # An authenticated allocated node failure of consented sealed-lineage
        # training keeps its staged outputs: continuation must authenticate
        # the latest-progress checkpoint the interrupted fit produced.
        training_limit = (None if never_allocated or host_deadline else self._node_failed_training(connection, {
            **dict(row), "state": state, "returncode": returncode,
            "resource_receipt_json": resource_json, "resource_receipt_digest": resource_digest}))
        # Root (maintenance) cancellation of an allocation the controller never
        # asked to stop is scheduler-owned, like preemption: keep its outputs.
        admin_cancel = (not never_allocated and state == "Canceled"
                        and slurm_admin_cancellation.from_receipt(accounting, cancel_attempts=row["cancel_attempts"]))
        failed_or_cancelled = (state in {"Error", "Canceled"} and not host_deadline and training_limit is None
                               and not admin_cancel)
        if self.remote_namespace is not None and not never_allocated and not failed_or_cancelled:
            collected = self._collect_staged_outputs(connection, sdk, row, deadline=observation_deadline,
                                                     terminal_status=state)
            expected_contract = self._transfer_state(connection, request_id, kind="staged-contract")
            scheduler_job_id = collected["slurm_job_id"]
            row = self._row(connection, request_id)
        attestation_digest = None if never_allocated or failed_or_cancelled else self._attestation_digest(
            row, required=state == "Complete" or host_deadline, expected_contract=expected_contract, scheduler_job_id=scheduler_job_id,
            **({"observations": observed_attestations}
               if self.options.resource_observation_protocol is not None else {}),
        )
        # Do not publish a terminal row until a complete measurement exists.
        # A delayed/unsupported inventory leaves the original reservation held.
        memory_returncode = self._memory_returncode(returncode, resource_json)
        memory_refused = memory_returncode != returncode
        returncode = memory_returncode
        row = self._update_row(
            connection,
            request_id,
            state=state,
            returncode=returncode,
            timed_out=timed_out,
            terminal_at_epoch=(
                float(row["terminal_at_epoch"])
                if row["terminal_at_epoch"] is not None
                else self._wall_time()
            ),
            attestation_digest=attestation_digest,
            resource_receipt_json=resource_json,
            resource_receipt_digest=resource_digest,
        )
        self._require_within_resource_bound(row)
        logs = self._bounded_logs(
            sdk,
            job_id,
            deadline_epoch_seconds=observation_deadline,
            max_output_bytes=int(row["max_output_bytes"]),
        )
        resources, resource_provenance, execution_evidence = (
            self._trusted_command_accounting(row)
        )
        if host_deadline:
            execution_evidence = {
                **execution_evidence, "interruption_kind": "HostDeadline",
                "host_terminal_receipt_hash": self._transfer_state(
                    connection, request_id, kind="host-terminal")["receipt_sha256"]}
        node_failure = self._node_failed_evaluation(connection, row)
        startup_failure = self._node_failed_startup(row)
        if training_limit is not None and (
                node_failure or startup_failure or self._node_failed_training(connection, row) != training_limit):
            raise ExecutionBackendError("training node-failure classification changed after collection")
        if training_limit is not None:
            execution_evidence = {**execution_evidence, "interruption_kind": "TrainingNodeFailure",
                                  "node_failure_recovery_sha256": resource_digest,
                                  "training_node_failure_continuation_limit": str(training_limit)}
        elif node_failure:
            execution_evidence = {**execution_evidence, "interruption_kind": "EvaluationNodeFailure",
                                  "node_failure_recovery_sha256": resource_digest}
        elif startup_failure:
            execution_evidence = {**execution_evidence, "interruption_kind": "StartupNodeFailure",
                                  "node_failure_recovery_sha256": resource_digest}
        if admin_cancel:
            if not slurm_admin_cancellation.from_row(row) or row["returncode"] != slurm_admin_cancellation.RETURNCODE:
                raise ExecutionBackendError("administrative cancellation classification changed after collection")
            execution_evidence = {**execution_evidence, "interruption_kind": slurm_admin_cancellation.KIND,
                                  "administrative_cancellation_receipt_sha256": resource_digest}
        if self.options.resource_observation_protocol is not None and state == "Complete":
            stage = self._transfer_state(connection, request_id)
            if stage is None or collected is None or attestation_digest is None:
                raise ExecutionBackendError("completed command lacks terminal resource observations")
            try:
                values, sources, evidence = terminal_resource_observations(
                    stage, collected, observed_attestations,
                    attestation_digest=attestation_digest,
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ExecutionBackendError("terminal resource observations are invalid") from exc
            resources = ResourceProfile.from_dict({**resources.to_dict(), **values})
            resource_provenance = {**resource_provenance, **sources}
            execution_evidence = {**execution_evidence, **evidence}
        if row["state"] == "Complete":
            return CommandRunResult(
                returncode=returncode,
                stdout=logs,
                stderr=("resident memory ceiling exceeded or unavailable" if memory_refused else ""),
                resource_usage=resources,
                resource_provenance=resource_provenance,
                execution_evidence=execution_evidence,
            )
        if self._retryable_nonallocation(row):
            cause = json.loads(row["resource_receipt_json"])["sdk_receipt"]["raw"]["records"][0]["State"]
            error = QueuedDeadlineError if cause == "DEADLINE" else NeverAllocatedInfrastructureError
            raise error(
                f"SLURM ended the queued job as {cause} without allocating a worker; "
                "its terminal receipt and original deadline are retained. Resume requires "
                "a new budgeted logical attempt, not replay of a training failure.",
                logical_attempt_id=row["logical_attempt_id"],
                result=CommandRunResult(
                    returncode=returncode, resource_usage=resources,
                    resource_provenance=resource_provenance, execution_evidence=execution_evidence),
            )
        if (
            row["state"] in {"Timeout", "Preempted"}
            or host_deadline
            or node_failure
        ):
            raise TerminalInterruptionError(
                "TAO SLURM worker was interrupted; automatic continuation requires "
                "a sealed compatible latest-progress checkpoint and a new reservation",
                scheduler_state=row["state"], logical_attempt_id=row["logical_attempt_id"],
                result=CommandRunResult(
                    returncode=returncode, resource_usage=resources,
                    resource_provenance=resource_provenance, execution_evidence=execution_evidence),
            )
        if (
            startup_failure
            or training_limit is not None
            or admin_cancel
        ):
            raise TerminalInterruptionError(
                "TAO SLURM worker was interrupted; automatic continuation requires "
                "a sealed compatible latest-progress checkpoint and a new reservation",
                scheduler_state=row["state"], logical_attempt_id=row["logical_attempt_id"],
                result=CommandRunResult(
                    returncode=returncode, resource_usage=resources,
                    resource_provenance=resource_provenance, execution_evidence=execution_evidence),
            )
        if timed_out:
            # Controller-driven cancellation and ordinary errors do not prove
            # that partial outputs were collected. Do not auto-retry them.
            raise RetryableTrialError(
                "TAO SLURM persistent deadline ended without a resumable terminal "
                "worker outcome; retain accounting and reconcile checkpoint availability"
            )
        return CommandRunResult(
            returncode=returncode,
            stderr=logs,
            resource_usage=resources,
            resource_provenance=resource_provenance,
            execution_evidence=execution_evidence,
        )

    def _retryable_nonallocation(self, row: Mapping[str, Any]) -> bool:
        """Recognize independently validated deadline/infrastructure nonallocation."""
        if row["state"] != "Error" or row["resource_receipt_json"] is None:
            return False
        return is_never_allocated_failure(
            json.loads(row["resource_receipt_json"]), sdk_job_id=row["sdk_job_id"],
            cpu_count=self.hardware_contract["cpu_count"],
            gpu_count=int(row["gpu_count"]) * int(row["num_nodes"]),
            created_at_epoch=float(row["created_at_epoch"]),
            deadline_epoch=float(row["deadline_epoch"]),
        )

    def _submit(
        self,
        connection: sqlite3.Connection,
        sdk: Any,
        request_id: str,
        request: CommandRunRequest,
        projections: tuple[_FilesystemProjection, ...],
        attestation_projection: _FilesystemProjection,
        contract: Mapping[str, Any],
    ) -> sqlite3.Row:
        self.options.require_complete_accounting()
        expected_job_id = self._row(connection, request_id)["sdk_job_id"]
        row = self._row(connection, request_id)
        original_time_limit = float(row["time_limit_seconds"])
        if original_time_limit <= 0 or self._wall_time() >= float(row["deadline_epoch"]):
            raise RetryableTrialError(
                "TAO SLURM logical attempt expired before idempotent submission"
            )
        try:
            job = sdk.create_job(
                image=self.options.image,
                command=shlex.join(request.argv),
                gpu_count=self.options.gpu_count,
                # The inner Bubblewrap argv carries its own exact --setenv
                # contract.  Do not broaden the outer scheduler environment.
                env_vars={},
                num_nodes=self.options.num_nodes,
                partition=self.options.partition_for_time_limit(original_time_limit),
                account=self.options.account,
                mounts=list(contract["filesystem_projections"]) if self.remote_namespace is not None else [
                    dict(item.record())
                    for item in (*projections, attestation_projection)
                ],
                execution_contract=dict(contract),
                inherit_ambient_credentials=False,
                request_key=request_id,
                time_limit_seconds=original_time_limit,
                deadline_epoch_seconds=float(row["deadline_epoch"]),
                cpu_count=self.hardware_contract["cpu_count"],
                accounting_profile=self.options.accounting_module.PROFILE,
                **({"allowed_nodes": self.options.allowed_nodes} if self.options.allowed_nodes is not None else {}),
                **({"memory_bytes_per_node": self.options.memory_bytes_per_node}
                   if self.options.memory_bytes_per_node is not None else {}),
            )
        except BaseException as exc:
            possible_id = getattr(exc, "tao_job_id", None)
            if (
                isinstance(possible_id, str)
                and possible_id
                and possible_id != expected_job_id
            ):
                raise ExecutionBackendError(
                    "TAO SLURM SDK reported a conflicting job identity"
                ) from exc
            # Only this exact, capability-authenticated SDK exception proves
            # the timeout preceded the launch fence. Arbitrary exit codes,
            # training errors and ambiguous sbatch failures stay fenced below.
            from tao_sdk.platforms.slurm import sdk as sdk_module
            # An empty type tuple cannot match exceptions on older SDKs.
            deferred_type = getattr(sdk_module, "SubmissionDeferredError", ())
            if isinstance(exc, deferred_type):
                receipt = exc.receipt
                if (
                    possible_id != expected_job_id
                    or receipt.get("request_key") != request_id
                    or receipt.get("sdk_job_id") != expected_job_id
                ):
                    raise ExecutionBackendError("invalid no-submission recovery receipt") from exc
                if (
                    receipt.get("deadline_epoch_seconds") != row["deadline_epoch"]
                    or receipt.get("submission_attempted") is not False
                    or receipt.get("launch_uncertain") is not False
                ):
                    raise ExecutionBackendError("invalid no-submission recovery receipt") from exc
                self._transfer_state(connection, f"{request_id}:{receipt['preflight_timeout_count']}",
                                     receipt, kind="submission-deferred")
                self._update_row(connection, request_id, state="SubmissionDeferred")
                if int(row["resume_attempts"]) >= self.options.max_resume_attempts:
                    raise ExecutionBackendError("pre-submission retry limit exhausted") from exc
                raise DeferredSubmissionError(
                    "SLURM partition lookup timed out before submission; original request "
                    "and budget retained. Resume with --execute --recover-submissions."
                ) from exc
            self._update_row(
                connection,
                request_id,
                state="SubmissionUncertain",
            )
            # Retain the originating failure without exception text, argv,
            # stderr or frame locals: SDK transport exceptions can carry
            # credentials. Each bounded recovery attempt has its own receipt.
            chain = []
            cause = exc
            seen = set()
            while cause is not None and id(cause) not in seen and len(chain) < 8:
                seen.add(id(cause))
                frames = []
                frame = cause.__traceback__
                while frame is not None:
                    code = frame.tb_frame.f_code
                    frames.append({"file": Path(code.co_filename).name,
                                   "function": code.co_name, "line": frame.tb_lineno})
                    frame = frame.tb_next
                item = {"type": type(cause).__module__ + "." + type(cause).__name__,
                        "frames": frames[-16:]}
                returncode = getattr(cause, "returncode", None)
                if type(returncode) is int:
                    item["returncode"] = returncode
                chain.append(item)
                cause = cause.__cause__
            self._transfer_state(connection, f"{request_id}:{row['resume_attempts']}", {
                "request_identity": request_id, "sdk_job_id": expected_job_id,
                "deadline_epoch": row["deadline_epoch"], "exception_chain": chain,
            }, kind="submission-failure-diagnostic")
            if not isinstance(exc, Exception):
                # Retain the submission fence without converting an operator
                # interrupt or process exit into automatic retry authority.
                raise
            raise DeferredSubmissionReconciliationError(
                "TAO SLURM submission outcome is uncertain; duplicate submission "
                "is fenced by the durable request ledger. Resume reconciles only "
                "the original request within its original deadline and retry limit."
            ) from exc
        job_id = getattr(job, "id", None)
        if not isinstance(job_id, str) or job_id != expected_job_id:
            self._update_row(
                connection, request_id, state="SubmissionUncertain"
            )
            raise ExecutionBackendError(
                "TAO SLURM submission returned a different deterministic job identity"
            )
        backend_job_id = getattr(job, "backend_job_id", None)
        return self._update_row(
            connection,
            request_id,
            state="Pending",
            sdk_job_id=job_id,
            backend_job_id=(
                backend_job_id
                if isinstance(backend_job_id, str) and backend_job_id
                else None
            ),
        )

    def _cancel_after_timeout(
        self,
        connection: sqlite3.Connection,
        sdk: Any,
        request_id: str,
        job_id: str,
    ) -> CommandRunResult:
        current = self._row(connection, request_id)
        attempts = int(current["cancel_attempts"])
        if attempts >= self.options.max_cancel_attempts:
            raise RetryableTrialError(
                f"timed-out TAO SLURM job {job_id} exceeded the bounded "
                "cancellation-attempt limit and remains quarantined pending "
                "authenticated terminal reconciliation"
            )
        cancellation_deadline = current["cancellation_deadline_epoch"]
        if cancellation_deadline is None:
            # Never extend the pre-reserved scheduler envelope merely because
            # polling or a controller restart observed the timeout late.
            cancellation_deadline = (
                float(current["deadline_epoch"])
                + self.options.cancellation_grace_seconds
            )
        self._update_row(
            connection,
            request_id,
            state="Canceling",
            timed_out=True,
            cancellation_deadline_epoch=float(cancellation_deadline),
            cancel_attempts=attempts + 1,
        )
        try:
            cancelled = bool(sdk.cancel_job(
                job_id,
                deadline_epoch_seconds=float(cancellation_deadline),
            ))
        except Exception as exc:
            self._update_row(
                connection, request_id, state="CancellationUncertain"
            )
            raise RetryableTrialError(
                f"timed-out TAO SLURM job {job_id} has uncertain cancellation"
            ) from exc

        while True:
            check_controller_handoff()
            try:
                state = self._scheduler_status(
                    sdk,
                    job_id,
                    deadline_epoch_seconds=float(cancellation_deadline),
                )
            except RetryableTrialError:
                state = "Uncertain"
            if state in {"Complete", "Error", "Canceled", "Timeout", "Preempted"}:
                return self._terminal_result(
                    connection, sdk, request_id, state
                )
            if (
                not cancelled
                or state == "Uncertain"
                or self._wall_time() >= float(cancellation_deadline)
            ):
                self._update_row(
                    connection, request_id, state="CancellationUncertain"
                )
                if attempts + 1 >= self.options.max_cancel_attempts:
                    raise RetryableTrialError(
                        f"timed-out TAO SLURM job {job_id} could not be "
                        "terminally confirmed within the bounded cancellation policy; "
                        "it remains quarantined"
                    )
                raise RetryableTrialError(
                    f"timed-out TAO SLURM job {job_id} is not terminal"
                )
            remaining = float(cancellation_deadline) - self._wall_time()
            self._sleep(min(self.options.poll_interval_seconds, remaining))

    def _can_defer_observation(self, row: Mapping[str, Any]) -> bool:
        """Allow only read-only recovery of a previously submitted live request."""
        if row["state"] not in {"Pending", "Running", "Uncertain"}:
            return False
        if not all(isinstance(row[key], str) and row[key]
                   for key in ("sdk_job_id", "backend_job_id")):
            return False
        unsettled = all(row[key] is None for key in (
            "returncode", "terminal_at_epoch", "resource_receipt_json",
            "resource_receipt_digest", "attestation_digest", "cancellation_deadline_epoch"))
        return (unsettled and not bool(row["timed_out"])
                and self._wall_time() < float(row["deadline_epoch"]))

    def _defer_observation(self, connection, request_id, job_id, cause=None) -> NoReturn:
        """Retain uncertain state without granting submission or cancellation."""
        row = self._update_row(connection, request_id, state="Uncertain")
        error = DeferredObservationError if self._can_defer_observation(row) else RetryableTrialError
        raise error(
            f"TAO SLURM job {job_id} has uncertain scheduler state; retain its "
            "original reservation and deadline and re-observe the same job"
        ) from cause

    def _wait(
        self,
        connection: sqlite3.Connection,
        sdk: Any,
        request_id: str,
        request: CommandRunRequest,
    ) -> CommandRunResult:
        row = self._row(connection, request_id)
        job_id = row["sdk_job_id"]
        if not isinstance(job_id, str) or not job_id:
            raise RetryableTrialError(
                "TAO SLURM submission is fenced but its job identity is uncertain"
            )
        deadline = float(row["deadline_epoch"])
        if bool(row["timed_out"]) or row["state"] in {
            "Canceling", "CancellationUncertain",
        }:
            return self._cancel_after_timeout(
                connection, sdk, request_id, job_id
            )
        while True:
            check_controller_handoff()
            try:
                state = self._scheduler_status(
                    sdk,
                    job_id,
                    deadline_epoch_seconds=(
                        deadline + self.options.cancellation_grace_seconds
                    ),
                )
            except RetryableTrialError as exc:
                self._defer_observation(connection, request_id, job_id, exc)
            if state in {"Complete", "Error", "Canceled", "Timeout", "Preempted"}:
                return self._terminal_result(
                    connection, sdk, request_id, state
                )
            if state == "Uncertain":
                self._defer_observation(connection, request_id, job_id)
            self._update_row(connection, request_id, state=state)
            if self._wall_time() >= deadline:
                return self._cancel_after_timeout(
                    connection, sdk, request_id, job_id
                )
            remaining = deadline - self._wall_time()
            self._sleep(min(self.options.poll_interval_seconds, remaining))

    # ------------------------------------------------------------------
    # Public trusted runner and reconciliation contracts
    # ------------------------------------------------------------------

    def completed_result(self, request: CommandRunRequest) -> CommandRunResult | None:
        """Collect an exact authenticated completion; never submit or renew work.

        HPO may not yet have its completion receipt when the controller dies.
        This lookup also works after the original deadline: only an already
        completed scheduler request can be returned, with its original costs.
        Missing/nonterminal requests return None and gain no execution authority.
        """
        return self._observed_terminal_result(request, interrupted=False)

    def terminal_result(self, request: CommandRunRequest) -> CommandRunResult | None:
        """Recover a dispatched terminal command without submission or renewal.

        Interrupted commands raise their typed accounting signal after collection.
        This closes the controller-crash window before progress lineage is sealed.
        """
        return self._observed_terminal_result(request, interrupted=True)

    def retired_pending_result(self, request: CommandRunRequest) -> CommandRunResult:
        """Prove an explicitly cancelled pending command; never authorize a retry."""
        from .execution_revision_handoff import retired_pending_result
        return retired_pending_result(self, request)

    def _observed_terminal_result(self, request, *, interrupted):
        self.options.require_complete_accounting()
        if not isinstance(request, CommandRunRequest):
            raise ExecutionBackendError("completed lookup requires CommandRunRequest")
        self._validate_request(request)
        if not self.ledger_path.is_file():
            return None
        connection = self._connect()
        try:
            namespace = self._prepared_namespace(connection, request, None)
            projections = self._filesystem_projections(request, namespace=namespace)
            sdk = self._make_sdk()
            backend_digest = self._bind_backend(connection, sdk)
            _, capability_digest = self._bind_sdk_capability(
                connection, sdk, remote_directory_inputs=(namespace is not None and any(
                    namespace.external_directory(item.source) is not None for item in projections)))
            request = self._queue_execution_request(
                connection, request, backend_identity_digest=backend_digest,
                capability_digest=capability_digest, replay_only=True)
            if request is None:
                return None
            request_id, request_digest = self._request_identity(
                request, backend_identity_digest=backend_digest, capability_digest=capability_digest)
            rows = self._rows(connection, "SELECT * FROM command_runs WHERE request_id = ?", (request_id,))
            if not rows:
                return None
            state = rows[0]["state"]
            if state != "Complete" and not (interrupted and (
                    state in {"Timeout", "Preempted", "Error"} or self._retryable_nonallocation(rows[0])
                    or slurm_admin_cancellation.from_row(rows[0]))):
                return None
            if rows[0]["request_digest"] != request_digest:
                raise ExecutionBackendError("completed command identity differs")
            return self._terminal_result(connection, sdk, request_id, state)
        finally:
            connection.close()

    def run_evaluation(self, request, *, training_evidence, evaluation_identity):
        """Journal completed-fit evaluation authority before any submission."""
        authority = ({"training_evidence": dict(training_evidence), "evaluation_identity": evaluation_identity}
                     if self.options.controller_queue_wait_seconds else None)
        return self.run(request, evaluation_recovery=authority)

    def retire_interrupted_evaluation_attempt(self, attempt_id, training_evidence,
                                              evaluation_evidence, execution_budget_seconds):
        """Retain exact allocated evaluator costs before a separately leased retry."""
        from tao_automl.discovery.evaluation_recovery import retire_interrupted_evaluation
        retire_interrupted_evaluation(self, attempt_id, training_evidence,
                                      evaluation_evidence, execution_budget_seconds)

    def approve_evaluation_config_repair(self, attempt_id, result, authorization):
        """Append exact operational repair authority, never alter a terminal row."""
        from tao_automl.discovery.evaluation_config_repair import record_failed_dispatch
        return record_failed_dispatch(self, attempt_id, result, authorization)

    def confirmation_retry_interruption(self, *, request_id, logical_attempt_id, resource_receipt_digest,
                                        classification, authorization_sha256, collect):
        """Operator-only: reclassify one terminal training failure with today's rules.

        Without ``collect`` this only validates. With it, the exact staged output
        is collected and the interruption a current runner would have raised is
        returned (not raised). The ledger row, its charge and its returncode are
        never rewritten; only staged-output readback is repeated.
        """
        self.options.require_complete_accounting()
        if (classification not in {"HostDeadline", "TrainingNodeFailure"}
                or not all(isinstance(value, str) and _DIGEST.fullmatch(value) is not None
                           for value in (request_id, resource_receipt_digest, authorization_sha256))):
            raise ExecutionBackendError("confirmation retry requires an exact typed ledger target")
        connection = self._connect()
        try:
            row = self._row(connection, request_id)
            evidence = self._confirmation_retry_cause(
                connection, row, logical_attempt_id=logical_attempt_id,
                resource_receipt_digest=resource_receipt_digest, classification=classification)
            if not collect:
                return MappingProxyType(dict(evidence))
            sdk = self._make_sdk()
            self._bind_backend(connection, sdk)
            collected = self._collect_staged_outputs(
                connection, sdk, row, deadline=self._terminal_observation_deadline(), terminal_status="Error")
            row = self._row(connection, request_id)
            if self._confirmation_retry_cause(
                    connection, row, logical_attempt_id=logical_attempt_id,
                    resource_receipt_digest=resource_receipt_digest, classification=classification) != evidence:
                raise ExecutionBackendError("confirmation retry ledger evidence changed during collection")
            attestation = self._attestation_digest(
                row, required=classification == "HostDeadline",
                expected_contract=self._transfer_state(connection, request_id, kind="staged-contract"),
                scheduler_job_id=collected["slurm_job_id"],
                **({"observations": []} if self.options.resource_observation_protocol is not None else {}))
            if classification == "HostDeadline" and not slurm_host_deadline.from_job({
                    **self._node_failure_job(row), "logical_attempt_id": row["logical_attempt_id"],
                    "host_terminal": self._transfer_state(connection, request_id, kind="host-terminal"),
                    "timed_out": True, "returncode": 124, "remote_attestation_sha256": attestation}):
                raise ExecutionBackendError("collected host deadline is not an authenticated interruption")
            resources, provenance, execution_evidence = self._trusted_command_accounting(row)
            execution_evidence = {**execution_evidence, **evidence,
                                  "confirmation_retry_ledger_returncode": str(row["returncode"]),
                                  "operator_confirmation_retry_sha256": authorization_sha256,
                                  **({"operator_collected_attestation_sha256": attestation} if attestation else {})}
            return TerminalInterruptionError(
                "operator-authorized reopen of an interrupted confirmation fit",
                scheduler_state="Error", logical_attempt_id=row["logical_attempt_id"],
                result=CommandRunResult(
                    returncode=124 if classification == "HostDeadline" else int(row["returncode"]),
                    resource_usage=resources, resource_provenance=provenance,
                    execution_evidence=execution_evidence))
        finally:
            connection.close()

    def _confirmation_retry_cause(self, connection, row, *, logical_attempt_id, resource_receipt_digest,
                                  classification):
        """Refuse genuine training failures and proven memory violations."""
        # pylint: disable=too-many-boolean-expressions
        from . import slurm_node_failure
        if (row["state"] != "Error" or row["terminal_at_epoch"] is None or row["returncode"] in (None, 0)
                or row["logical_attempt_id"] != logical_attempt_id
                or row["resource_receipt_json"] is None
                or row["resource_receipt_digest"] != resource_receipt_digest):
            raise ExecutionBackendError("confirmation retry ledger row differs from the named failed command")
        if self._transfer_state(connection, row["request_id"], kind="evaluation-dispatch-authority") is not None:
            raise ExecutionBackendError("confirmation retry cannot reclassify an evaluation command")
        if self._retryable_nonallocation(row):
            raise ExecutionBackendError("never-allocated commands already have their own recovery")
        if classification == "HostDeadline":
            receipt = json.loads(row["resource_receipt_json"])
            memory = receipt.get("sdk_receipt", {}).get("memory_enforcement")
            within = memory.get("within_limit", False) if isinstance(memory, Mapping) else False
            if self.options.memory_bytes_per_node is not None and within is not True and within is not None:
                raise ExecutionBackendError("a proven resident-memory violation is not resumable")
            if not self._host_deadline(connection, row):
                raise ExecutionBackendError("ledger has no authenticated host deadline; a training failure stays terminal")
            host = self._transfer_state(connection, row["request_id"], kind="host-terminal")
            return {"interruption_kind": "HostDeadline", "host_terminal_receipt_hash": host["receipt_sha256"]}
        if not slurm_node_failure.training_from_job(self._node_failure_job(row)):
            raise ExecutionBackendError("ledger has no authenticated allocated node failure; a training failure stays terminal")
        limit = slurm_node_failure.training_limit(self, connection)
        if limit is None:
            raise ExecutionBackendError(
                "training node-failure continuation requires operator max_training_continuations consent")
        return {"interruption_kind": "TrainingNodeFailure",
                "node_failure_recovery_sha256": row["resource_receipt_digest"],
                "training_node_failure_continuation_limit": str(limit)}

    def run_training(self, request):
        """Journal sealed-lineage training intent before any submission.

        This marks only commands whose caller seals latest-progress lineage.
        It grants no recovery by itself; operator consent and an authenticated
        allocated node-failure charge are still required at terminal time.
        """
        return self.run(request, training_recovery=True)

    def run(self, request: CommandRunRequest, *, preparation: PreparedTrustedFeasibility | None = None,
            evaluation_recovery=None, training_recovery=False) -> CommandRunResult:
        """Run or resume exactly one authenticated evaluator request."""
        if training_recovery and (evaluation_recovery is not None or preparation is not None):
            raise ExecutionBackendError("training recovery intent cannot join another command role")
        check_controller_handoff()
        self.options.require_complete_accounting()
        if not isinstance(request, CommandRunRequest):
            raise ExecutionBackendError(
                "SLURM runner accepts only a typed CommandRunRequest"
            )
        self._validate_request(request)
        if self.remote_namespace is not None and not self.remote_namespace.dynamic_devices:
            raise ExecutionBackendError("remote execution requires protected actual scheduler allocation admission")
        connection = self._connect()
        try:
            namespace = self._prepared_namespace(connection, request, preparation)
            projections = self._filesystem_projections(request, namespace=namespace)
            sdk = self._make_sdk()
            backend_digest = self._bind_backend(connection, sdk)
            _capability, capability_digest = self._bind_sdk_capability(
                connection, sdk, remote_directory_inputs=(
                    namespace is not None and any(
                        namespace.external_directory(item.source) is not None for item in projections)),
                checkpoint=preparation is not None,
            )
            for prior in self._rows(connection, "SELECT * FROM command_runs ORDER BY request_id"):
                if prior["resource_receipt_json"] is not None:
                    self._require_within_resource_bound(prior)
            request = self._queue_execution_request(
                connection, request, backend_identity_digest=backend_digest, capability_digest=capability_digest)
            request_id, request_digest = self._request_identity(
                request,
                backend_identity_digest=backend_digest,
                capability_digest=capability_digest,
            )
            existing_completion = connection.execute(
                "SELECT request_digest FROM command_runs WHERE request_id = ? "
                "AND state = 'Complete' AND returncode = 0 AND terminal_at_epoch IS NOT NULL "
                "AND resource_receipt_json IS NOT NULL AND resource_receipt_digest IS NOT NULL",
                (request_id,),
            ).fetchone()
            if existing_completion is not None and existing_completion["request_digest"] != request_digest:
                raise ExecutionBackendError("completed command identity differs")
            incomplete = self._incomplete_accounting(connection)
            if any(prior != request_id for prior in incomplete) and existing_completion is None:
                # A parallel peer can reach terminal state while this request
                # prepares its next checkpoint continuation. Keep the global
                # spending fence, but allow the supervisor to reconcile the
                # peer's accounting instead of stopping the whole campaign.
                raise DeferredTerminalObservationError(
                    "incomplete allocation accounting retains a reservation; "
                    "retry reconciliation only before any new command"
                )
            if self.options.trusted_feasibility_route is not None:
                self._transfer_state(connection, request_id, {
                    "profile": "ordinary" if preparation is None else "trusted_feasibility",
                    "namespace_sha256": namespace.declaration.fingerprint,
                    "preparation": None if preparation is None else preparation.record(),
                }, kind="invocation-route")
            effective_max_output_bytes = min(
                self.options.max_output_bytes,
                request.max_output_bytes,
            )
            expected_job_id = self._expected_sdk_job_id(sdk, request_id)
            attestation_projection = self._attestation_projection(request_id)
            now = self._wall_time()
            deadline_epoch = request.logical_deadline_epoch_seconds
            time_limit_seconds = request.logical_time_limit_seconds
            assert deadline_epoch is not None and time_limit_seconds is not None
            existing_request = connection.execute(
                "SELECT 1 FROM command_runs WHERE request_id = ?", (request_id,)
            ).fetchone()
            if existing_request is None and deadline_epoch <= now:
                raise RetryableTrialError(
                    "TAO SLURM logical attempt deadline expired before submission"
                )
            staged = None
            if self.remote_namespace is not None:
                staged = self._stage_inputs(
                    connection, sdk, request, projections, attestation_projection,
                    request_id=request_id, sdk_job_id=expected_job_id, deadline=deadline_epoch, namespace=namespace,
                )
            contract = self._remote_contract(
                request,
                projections,
                attestation_projection,
                request_id=request_id,
                sdk_job_id=expected_job_id,
                backend_identity_digest=backend_digest,
                capability_digest=capability_digest,
                time_limit_seconds=time_limit_seconds,
                deadline_epoch_seconds=deadline_epoch,
                staged=staged,
                namespace=namespace,
            )
            contract_digest = str(contract["contract_hash"])
            if staged is not None:
                self._transfer_state(connection, request_id, contract, kind="staged-contract")
            row, created = self._claim(
                connection,
                request_id,
                request_digest,
                contract_digest,
                capability_digest,
                expected_job_id,
                request.logical_attempt_id,
                now,
                deadline_epoch,
                time_limit_seconds,
                effective_max_output_bytes,
            )
            if evaluation_recovery is not None:
                from tao_automl.discovery.evaluation_recovery import register_evaluation
                register_evaluation(self, connection, request, row, created, evaluation_recovery)
            if training_recovery:
                self._register_training(connection, request, row, created)
            if existing_completion is not None and (
                    created or row["state"] != "Complete" or row["returncode"] != 0):
                raise ExecutionBackendError("completed replay changed before result authentication; no new submission")
            if row["state"] == "NeverSubmitted":
                raise RetryableTrialError("retired unsubmitted request requires a new budget-bound logical attempt")
            if row["state"] in {
                "Complete", "Error", "Canceled", "Timeout", "Preempted",
            }:
                try:
                    return self._terminal_result(
                        connection, sdk, request_id, row["state"]
                    )
                except RetryableTrialError as exc:
                    resume_attempts = int(row["resume_attempts"])
                    if resume_attempts >= self.options.max_resume_attempts:
                        raise ExecutionBackendError(
                            "TAO SLURM terminal evidence exceeded the bounded "
                            "same-job resume limit"
                        ) from exc
                    self._update_row(
                        connection,
                        request_id,
                        state=row["state"],
                        resume_attempts=resume_attempts + 1,
                    )
                    raise
            # A controller rollover only reattaches to an authenticated live
            # allocation. It neither submits nor retries that job, and must
            # not exhaust the failure-recovery allowance during long fits.
            # The original command deadline, hosting limit and budget remain
            # authoritative; uncertain/submission recovery stays bounded.
            if not created and row["state"] not in {"Pending", "Running"}:
                resume_attempts = int(row["resume_attempts"])
                if resume_attempts >= self.options.max_resume_attempts:
                    raise RetryableTrialError(
                        "TAO SLURM command exceeded the bounded same-job resume limit "
                        "and remains quarantined pending authenticated terminal "
                        "reconciliation"
                    )
                row = self._update_row(
                    connection,
                    request_id,
                    state=row["state"],
                    resume_attempts=resume_attempts + 1,
                )
            if row["state"] in {"Submitting", "SubmissionUncertain", "SubmissionDeferred"}:
                check_controller_handoff()
                row = self._submit(
                    connection,
                    sdk,
                    request_id,
                    request,
                    projections,
                    attestation_projection,
                    contract,
                )
            return self._wait(connection, sdk, request_id, request)
        finally:
            connection.close()

    def _receipt(self, connection: sqlite3.Connection) -> ExecutionReconciliationReceipt:
        rows = self._rows(
            connection, "SELECT * FROM command_runs ORDER BY request_id"
        )
        jobs = []
        for row in rows:
            if (self.options.resource_accounting_protocol is not None
                    and (row["terminal_at_epoch"] is not None or row["resource_receipt_json"] is not None)):
                # Never expose a terminal zero charge from absent or legacy evidence.
                self._trusted_command_accounting(row)
            terminal_at = row["terminal_at_epoch"]
            created_at = float(row["created_at_epoch"])
            reserved_seconds = (
                math.ceil(float(row["time_limit_seconds"]))
                + self.options.cancellation_grace_seconds
            )
            resource_receipt = (
                json.loads(row["resource_receipt_json"])
                if row["resource_receipt_json"] is not None
                else None
            )
            accounted_seconds = (
                float(resource_receipt["accounting"]["accounted_seconds"])
                if resource_receipt is not None
                else 0.0
            )
            charge_seconds = (
                accounted_seconds
                if terminal_at is not None
                else max(reserved_seconds, accounted_seconds)
            )
            accelerator_count = int(row["gpu_count"]) * int(row["num_nodes"])
            cpu_count = int(self.hardware_contract["cpu_count"])
            jobs.append({
                "request_identity": row["request_id"],
                "logical_attempt_id": row["logical_attempt_id"],
                "contract_sha256": row["contract_digest"],
                "sdk_capability_sha256": row["capability_digest"],
                "remote_attestation_sha256": row["attestation_digest"],
                "scheduler_resource_receipt_sha256": row["resource_receipt_digest"],
                "scheduler_resource_receipt": resource_receipt,
                "sdk_job_id": row["sdk_job_id"],
                "backend_job_id": row["backend_job_id"],
                "state": row["state"],
                "returncode": row["returncode"],
                "timed_out": bool(row["timed_out"]),
                "created_at_epoch": created_at,
                "deadline_epoch": float(row["deadline_epoch"]),
                "cancellation_deadline_epoch": row["cancellation_deadline_epoch"],
                "terminal_at_epoch": terminal_at,
                "resume_attempts": row["resume_attempts"],
                "cancel_attempts": row["cancel_attempts"],
                "requested_gpu_count_per_node": row["gpu_count"],
                "requested_num_nodes": row["num_nodes"],
                "requested_accelerator_count": accelerator_count,
                "requested_cpu_count": cpu_count,
                "max_output_bytes": row["max_output_bytes"],
                "conservative_charge_seconds": charge_seconds,
                "conservative_gpu_seconds": charge_seconds * accelerator_count,
                "conservative_cpu_seconds": charge_seconds * cpu_count,
                "accounting_basis": (
                    "authenticated_durable_no_submission" if row["state"] == "NeverSubmitted"
                    else "authenticated_scheduler_receipt_or_bounded_fallback"
                    if terminal_at is not None
                    else "full_timeout_plus_cancellation_reservation"
                ),
                "row_hmac_verified": True,
                "revision": row["revision"],
            })
            host_terminal = self._transfer_state(connection, row["request_id"], kind="host-terminal")
            if host_terminal is not None:
                jobs[-1]["host_terminal"] = host_terminal
            from tao_automl.discovery.evaluation_config_repair import from_row as evaluation_repair
            repaired = evaluation_repair(self, connection, row)
            if repaired is not None:
                jobs[-1]["evaluation_config_repair"] = repaired
        counts: dict[str, int] = {}
        for job in jobs:
            state = str(job["state"])
            counts[state] = counts.get(state, 0) + 1
        for job in jobs:
            logical_id = job["logical_attempt_id"]
            if logical_id is not None:
                continuation = self._evaluation_continuation(connection, logical_id + "-evaluation")
                if continuation and job["request_identity"] == continuation["request_identity"]:
                    job["evaluation_continuation"] = continuation
        continuation_ids = {job["request_identity"] for job in jobs if "evaluation_continuation" in job}
        recovery_attempts = [
            {
                "logical_attempt_id": row["logical_attempt_id"],
                "request_identity": row["request_id"],
                "scheduler_state": row["state"],
                "scheduler_resource_receipt_sha256": row[
                    "resource_receipt_digest"
                ],
                "terminal_at_epoch": row["terminal_at_epoch"],
            }
            for row in rows
            if row["logical_attempt_id"] is not None
            and (
                row["request_id"] in continuation_ids
                or row["state"] in {"Preempted", "NeverSubmitted"}
                or self._retryable_nonallocation(row)
                or self._node_failed_startup(row)
                or self._node_failed_training(connection, row) is not None
                or slurm_admin_cancellation.from_row(row)
                or (row["state"] == "Error" and bool(row["timed_out"])
                    and row["attestation_digest"] is not None and self._host_deadline(connection, row))
                or (
                    bool(row["timed_out"])
                    and row["state"] in {"Canceled", "Timeout"}
                )
            )
        ]
        capability_row = connection.execute(
            "SELECT value FROM metadata WHERE key = 'sdk_capability_json'"
        ).fetchone()
        capability_digest_row = connection.execute(
            "SELECT value FROM metadata WHERE key = 'sdk_capability_sha256'"
        ).fetchone()
        if capability_row is None or capability_digest_row is None:
            raise ExecutionBackendError(
                "SLURM ledger lacks bound SDK capability provenance"
            )
        capability = json.loads(capability_row["value"])
        if canonical_hash(capability) != capability_digest_row["value"]:
            raise ExecutionBackendError(
                "SLURM SDK capability provenance failed integrity validation"
            )
        cancellation_row = connection.execute(
            "SELECT value FROM metadata WHERE key = 'sdk_cancellation_contract_json'"
        ).fetchone()
        cancellation_digest_row = connection.execute(
            "SELECT value FROM metadata WHERE key = "
            "'sdk_cancellation_contract_sha256'"
        ).fetchone()
        if cancellation_row is None or cancellation_digest_row is None:
            raise ExecutionBackendError(
                "SLURM ledger lacks bound cancellation-contract provenance"
            )
        cancellation_contract = json.loads(cancellation_row["value"])
        if canonical_hash(cancellation_contract) != cancellation_digest_row["value"]:
            raise ExecutionBackendError(
                "SLURM cancellation-contract provenance failed integrity validation"
            )
        observed = {
            "job_count": len(jobs),
            "sdk_capability_sha256": capability_digest_row["value"],
            "sdk_capability": capability,
            "sdk_cancellation_contract_sha256": cancellation_digest_row["value"],
            "sdk_cancellation_contract": cancellation_contract,
            "state_counts": dict(sorted(counts.items())),
            "logical_attempt_recovery": {
                "protocol": LOGICAL_ATTEMPT_RECOVERY_PROTOCOL,
                "attempts": recovery_attempts,
            },
            "resource_accounting": {
                "basis": "scheduler-allocation-times-conservative-wall-clock",
                "requested_accelerator_count": sum(
                    int(job["requested_accelerator_count"]) for job in jobs
                ),
                "conservative_gpu_seconds": sum(
                    float(job["conservative_gpu_seconds"]) for job in jobs
                ),
                "requested_cpu_count": sum(
                    int(job["requested_cpu_count"]) for job in jobs
                ),
                "conservative_cpu_seconds": sum(
                    float(job["conservative_cpu_seconds"]) for job in jobs
                ),
                "conservative_node_seconds": sum(
                    float(job["conservative_charge_seconds"])
                    * int(job["requested_num_nodes"])
                    for job in jobs
                ),
            },
            "jobs": jobs,
        }
        if self.options.termination_policy is not None:
            observed["termination_policy"] = {
                **dict(self.options.termination_policy),
                "hard_total_compute_guarantee": False,
                "on_uncertain_release": "retain-reservation-and-block-submission",
                "on_measured_overrun": "retain-measurement-and-stop",
            }
        if self.options.trusted_feasibility_route is not None:
            observed["sdk_capability_catalog"] = self._transfer_state(connection, "workspace", kind="sdk-catalog")
        revision = canonical_hash(
            {
                "options_fingerprint": self.options_fingerprint,
                "observed_state": observed,
            }
        )
        return ExecutionReconciliationReceipt(
            backend_id="slurm",
            reconciliation_id=f"slurm-{revision[:24]}",
            durable_state_revision=revision,
            observed_state=observed,
        )

    def _routed_row_capability(self, connection: sqlite3.Connection, row: sqlite3.Row) -> str:
        """Reconcile a persisted route without rebuilding a manifest or granting a fresh deadline."""
        # pylint: disable=too-many-boolean-expressions
        catalog = self._transfer_state(connection, "workspace", kind="sdk-catalog")
        invocation = self._transfer_state(connection, row["request_id"], kind="invocation-route")
        if (catalog is None or invocation is None or set(invocation) != {"profile", "namespace_sha256", "preparation"}
                or invocation["profile"] not in {"ordinary", "trusted_feasibility"}):
            raise ExecutionBackendError("routed command lacks authenticated finite catalog/preparation")
        if invocation["profile"] == "ordinary":
            if invocation["preparation"] is not None or invocation["namespace_sha256"] != self.remote_namespace.declaration.fingerprint:
                raise ExecutionBackendError("ordinary command substituted a trusted feasibility preparation")
        else:
            prepared = invocation["preparation"]
            if (prepared is None or self._transfer_state(connection, row["logical_attempt_id"], kind="trusted-attempt") != prepared
                    or prepared["context"]["logical_deadline_epoch_seconds"] != row["deadline_epoch"]
                    or prepared["context"]["logical_attempt_id"] != row["logical_attempt_id"]
                    or prepared["route_sha256"] != self.options.trusted_feasibility_route.fingerprint
                    or canonical_hash(prepared["namespace"]) != invocation["namespace_sha256"]):
                raise ExecutionBackendError("persisted trusted route or original deadline differs")
        contract = self._transfer_state(connection, row["request_id"], kind="staged-contract")
        if contract is None or contract["runtime_namespace_sha256"] != invocation["namespace_sha256"]:
            raise ExecutionBackendError("persisted staged contract belongs to another invocation namespace")
        return catalog["profiles"][invocation["profile"]]["sha256"]

    def retire_unsubmitted(self, request_id: str, reason: str) -> None:
        """Explicitly retire one terminal never-launched request, including old SDK errors.

        Its original deadline, SDK record and all completed commands remain
        immutable. The normal controller recovery protocol may then reserve a
        NEW logical attempt. This never renews the expired request or reopens
        a terminal SDK job, and cannot retire an ambiguous launch.
        """
        self.options.require_complete_accounting()
        if _DIGEST.fullmatch(request_id or "") is None:
            raise ExecutionBackendError("exact request digest required for retirement")
        connection = self._connect()
        try:
            sdk = self._make_sdk()
            self._bind_backend(connection, sdk)
            _, capability = self._bind_sdk_capability(connection, sdk)
            row = self._row(connection, request_id)
            expected = (self._routed_row_capability(connection, row)
                        if self.options.trusted_feasibility_route is not None else capability)
            if row["capability_digest"] != expected:
                raise ExecutionBackendError("retirement cannot change original SDK capability")
            current = unsubmitted.snapshot(sdk.get_job(row["sdk_job_id"]), row)
            if row["state"] == "NeverSubmitted":
                self._trusted_command_accounting(row)
                if json.loads(row["resource_receipt_json"])["sdk_snapshot"] != current:
                    raise ExecutionBackendError("retired SDK request changed")
                return
            if (row["state"] not in {"Submitting", "SubmissionUncertain", "Uncertain", "SubmissionDeferred"}
                    or row["terminal_at_epoch"] is not None or row["resource_receipt_json"] is not None
                    or row["attestation_digest"] is not None
                    or self._transfer_state(connection, request_id, kind="accounting-terminal-observed") is not None):
                raise ExecutionBackendError("only an unlaunched unsettled submission may be retired")
            value = unsubmitted.receipt(row, current, cpu_count=self.hardware_contract["cpu_count"], reason=reason)
            self._transfer_state(connection, request_id, value, kind="never-submitted-retirement")
            self._update_row(connection, request_id, state="NeverSubmitted", returncode=75,
                             terminal_at_epoch=self._wall_time(), resource_receipt_json=canonical_json(value),
                             resource_receipt_digest=canonical_hash(value))
        except (TypeError, ValueError) as exc:
            raise ExecutionBackendError(f"unsubmitted retirement refused: {exc}") from exc
        finally:
            connection.close()

    def recover_submissions(self) -> None:
        """Explicitly retry original staged submissions, never observation-only resume.

        The signed ledger and SDK request key retain the original reservation,
        command, source, deadlines and identity. The SDK's submission lock adopts
        an already submitted job or refuses uncertainty; it cannot retry an
        existing physical allocation. Completed/cancelled jobs are never selected.
        """
        self.options.require_complete_accounting()
        if self.remote_namespace is None or not self.ledger_path.is_file():
            raise ExecutionBackendError("submission recovery requires an existing staged command ledger")
        connection = self._connect()
        try:
            sdk = self._make_sdk()
            self._bind_backend(connection, sdk)
            _, capability = self._bind_sdk_capability(connection, sdk)
            if self._incomplete_accounting(connection):
                # Submission remains forbidden. The public resume path invokes
                # read-only reconciliation immediately after this method; do
                # not prevent it from collecting the missing terminal census.
                # Direct callers gain no submission authority from this no-op.
                return
            rows = self._rows(connection, "SELECT * FROM command_runs WHERE state IN "
                              "('Submitting', 'SubmissionUncertain', 'SubmissionDeferred', 'Uncertain') ORDER BY request_id")
            for row in rows:
                expected_capability = (self._routed_row_capability(connection, row)
                                       if self.options.trusted_feasibility_route is not None else capability)
                contract = self._transfer_state(connection, row["request_id"], kind="staged-contract")
                staged = self._transfer_state(connection, row["request_id"])
                # Recovery must match every original submission identity before any retry.
                # pylint: disable-next=too-many-boolean-expressions
                if (contract is None or staged is None
                        or row["capability_digest"] != expected_capability
                        or contract["sdk_capability_sha256"] != expected_capability
                        or contract["contract_hash"] != row["contract_digest"]
                        or contract["request_identity"] != row["request_id"]
                        or contract["sdk_job_id"] != row["sdk_job_id"]
                        or contract["time_limit_seconds"] != row["time_limit_seconds"]
                        or contract["deadline_epoch_seconds"] != row["deadline_epoch"]
                        or row["logical_attempt_id"] is None):
                    raise ExecutionBackendError("submission recovery differs from its authenticated original request")
                validate_stage_receipt(staged["request"], staged["receipt"])
                if row["state"] == "Uncertain" and row["backend_job_id"]:
                    # Successful submission already returned this authenticated
                    # backend identity. Status loss is not submission authority:
                    # reconcile read-only, even if the original deadline expired.
                    # Do not call create_job or spend a submission-retry slot.
                    continue
                if row["deadline_epoch"] <= self._wall_time():
                    raise ExecutionBackendError("original submission deadline expired; recovery cannot extend it")
                attempt = int(row["resume_attempts"]) + 1
                if attempt > self.options.max_resume_attempts:
                    raise ExecutionBackendError("original submission recovery attempt limit exceeded")
                self._transfer_state(connection, f"{row['request_id']}:{attempt}", {
                    "version": 1, "contract_sha256": row["contract_digest"],
                    "sdk_job_id": row["sdk_job_id"], "deadline_epoch": row["deadline_epoch"],
                    "attempt": attempt, "request_identity": row["request_id"],
                }, kind="submission-recovery")
                self._update_row(connection, row["request_id"], state=row["state"], resume_attempts=attempt)
                request = CommandRunRequest(
                    argv=tuple(contract["sandbox_argv"]), cwd=Path(contract["working_directory"]),
                    environment={}, timeout_seconds=float(row["time_limit_seconds"]),
                    max_output_bytes=int(row["max_output_bytes"]),
                    logical_attempt_id=row["logical_attempt_id"],
                    logical_deadline_epoch_seconds=float(row["deadline_epoch"]),
                    logical_time_limit_seconds=float(row["time_limit_seconds"]),
                )
                self._submit(connection, sdk, row["request_id"], request, (),
                             self._attestation_projection(row["request_id"]), contract)
        finally:
            connection.close()

    def reconcile(self) -> ExecutionReconciliationReceipt:
        """Poll every durable scheduler identity without submitting new work."""
        self.options.require_complete_accounting()
        connection = self._connect()
        uncertain: list[str] = []
        try:
            sdk = self._make_sdk()
            self._bind_backend(connection, sdk)
            _capability, capability_digest = self._bind_sdk_capability(
                connection, sdk
            )
            self._incomplete_accounting(connection)
            rows = self._rows(
                connection, "SELECT * FROM command_runs ORDER BY request_id"
            )
            for row in rows:
                expected_capability = capability_digest
                if self.options.trusted_feasibility_route is not None:
                    expected_capability = self._routed_row_capability(connection, row)
                if row["capability_digest"] != expected_capability:
                    raise ExecutionBackendError(
                        "SLURM command was authorized by a different SDK capability"
                    )
                output_attested = row["state"] != "Complete" or row["attestation_digest"] is not None
                if (row["state"] in {"Complete", "Error", "Canceled", "Timeout", "Preempted"}
                        and row["terminal_at_epoch"] is not None
                        and row["resource_receipt_json"] is not None
                        and row["resource_receipt_digest"] is not None
                        and output_attested):
                    # These parent-authenticated rows already contain complete
                    # terminal allocation census evidence. Reconciliation is an
                    # accounting/ownership operation, not consumption of every
                    # historical checkpoint. Re-collecting all terminal outputs
                    # here makes each restart reread the entire experiment store.
                    # Consumers still call _terminal_result (staged collection
                    # and worker attestation) and authenticate checkpoint bytes
                    # before using a recovered result. Unsettled/uncertain rows
                    # never take this path, nor do unauthenticated old receipts.
                    if json.loads(row["resource_receipt_json"]).get("scheduler_state") != row["state"]:
                        raise ExecutionBackendError("terminal accounting state differs from its authenticated row")
                    self._require_within_resource_bound(row)
                    continue
                if row["state"] == "NeverSubmitted":
                    self._trusted_command_accounting(row)
                    current = unsubmitted.snapshot(sdk.get_job(row["sdk_job_id"]), row)
                    if json.loads(row["resource_receipt_json"])["sdk_snapshot"] != current:
                        raise ExecutionBackendError("retired SDK request changed")
                    continue
                if row["state"] == "SubmissionDeferred":
                    # Observation must not turn a proven unsubmitted request
                    # into a missing/failed scheduler allocation. Recovery is
                    # explicit and happens before this reconciliation pass.
                    raise DeferredSubmissionError(
                        "unsubmitted request awaits --execute --recover-submissions"
                    )
                job_id = row["sdk_job_id"]
                if not isinstance(job_id, str) or not job_id:
                    if row["state"] not in {
                        "Complete", "Error", "Canceled", "Timeout", "Preempted",
                    }:
                        uncertain.append(row["request_id"])
                    continue
                try:
                    state = self._scheduler_status(
                        sdk,
                        job_id,
                        deadline_epoch_seconds=(
                            self._wall_time()
                            + self.options.cancellation_grace_seconds
                        ),
                    )
                except RetryableTrialError:
                    state = "Uncertain"
                if state == "Uncertain":
                    if self._transfer_state(connection, row["request_id"],
                                            kind="accounting-terminal-observed") is not None:
                        raise DeferredTerminalObservationError(
                            "terminal-observed job status unavailable; retain its fence and retry observation only"
                        )
                    self._update_row(
                        connection, row["request_id"], state="Uncertain"
                    )
                    uncertain.append(row["request_id"])
                    continue
                resource_json, resource_digest, observation_deadline = None, None, None
                if state in {"Complete", "Error", "Canceled", "Timeout", "Preempted"}:
                    observation_deadline = self._terminal_observation_deadline()
                    resource_json, resource_digest = self._resource_receipt(
                        connection, sdk, row, state, deadline_epoch_seconds=observation_deadline,
                    )
                    state = json.loads(resource_json)["scheduler_state"]
                    row = self._row(connection, row["request_id"])
                if (
                    state not in {
                        "Complete", "Error", "Canceled", "Timeout", "Preempted",
                    }
                    and self._wall_time() >= float(row["deadline_epoch"])
                ):
                    try:
                        self._cancel_after_timeout(
                            connection, sdk, row["request_id"], job_id
                        )
                    except RetryableTrialError:
                        refreshed = self._row(connection, row["request_id"])
                        if refreshed["state"] not in {
                            "Complete", "Error", "Canceled", "Timeout", "Preempted",
                        }:
                            uncertain.append(row["request_id"])
                    continue
                returncode = None
                timed_out = bool(row["timed_out"]) or state == "Timeout"
                terminal_at = None
                if state == "Error":
                    # Host-owned deadline expiry can race the scheduler's own
                    # TIMEOUT transition. Use the same protected observation,
                    # collection and accounting path after a controller crash.
                    try:
                        self._terminal_result(connection, sdk, row["request_id"], state)
                    except (TerminalInterruptionError, QueuedDeadlineError, NeverAllocatedInfrastructureError):
                        pass  # The caller consumes the sealed recovery census.
                    continue
                if state in {
                    "Complete", "Error", "Canceled", "Timeout", "Preempted",
                }:
                    returncode = self._terminal_returncode(
                        state, timed_out=timed_out
                    )
                    terminal_at = (
                        float(row["terminal_at_epoch"])
                        if row["terminal_at_epoch"] is not None
                        else self._wall_time()
                    )
                    expected_contract, scheduler_job_id = None, None
                    if self.remote_namespace is not None and state not in {"Error", "Canceled"}:
                        collected = self._collect_staged_outputs(
                            connection, sdk, row,
                            deadline=observation_deadline,
                            terminal_status=state,
                        )
                        expected_contract = self._transfer_state(
                            connection, row["request_id"], kind="staged-contract")
                        scheduler_job_id = collected["slurm_job_id"]
                        row = self._row(connection, row["request_id"])
                    # Failure/cancellation reconciliation consumes only terminal
                    # accounting, never application artifacts or checkpoints.
                    attestation_digest = None if state in {"Error", "Canceled"} else self._attestation_digest(
                        row, required=state == "Complete", expected_contract=expected_contract,
                        scheduler_job_id=scheduler_job_id,
                    )
                else:
                    attestation_digest = None
                resource_fields = {}
                if terminal_at is not None:
                    resource_fields = {"resource_receipt_json": resource_json, "resource_receipt_digest": resource_digest}
                    returncode = self._memory_returncode(returncode, resource_json)
                self._update_row(
                    connection,
                    row["request_id"],
                    state=state,
                    returncode=returncode,
                    timed_out=timed_out,
                    terminal_at_epoch=terminal_at,
                    attestation_digest=attestation_digest,
                    **resource_fields,
                )
            if not uncertain:
                from tao_automl.discovery.evaluation_recovery import recover_evaluation_retirements
                recover_evaluation_retirements(self, connection)
            receipt = self._receipt(connection)
            if uncertain:
                error = (DeferredObservationError if all(
                    self._can_defer_observation(self._row(connection, request_id))
                    for request_id in uncertain) else RetryableTrialError)
                raise error(
                    "TAO SLURM reconciliation contains uncertain durable jobs: "
                    + ", ".join(item[:12] for item in uncertain)
                )
            return receipt
        finally:
            connection.close()


class SlurmFeasibilityCommandExecutor:
    """Run feasibility commands through the same authenticated SLURM boundary."""

    commands_consume_scheduler_jobs = True
    commands_reserve_accelerators = True

    def __init__(self, runner: SlurmCommandRunner) -> None:
        self.runner = runner
        self.max_output_bytes = runner.options.max_output_bytes
        self._attempt_context: ContextVar[tuple[str, float, float] | None] = ContextVar(
            "slurm_feasibility_attempt", default=None,
        )
        self._output_namespace_context: ContextVar[str | None] = ContextVar(
            "slurm_feasibility_output_namespace", default=None,
        )

    @property
    def feasibility_output_namespace(self) -> str | None:
        """Stable per-attempt output identity, separate from scientific recipe identity."""
        return self._output_namespace_context.get()

    @property
    def _logical_attempt(self) -> tuple[str, float, float] | None:
        """Keep independent recipe workers' gate deadlines and identities isolated."""
        return self._attempt_context.get()

    @property
    def remote_namespace(self) -> PreparedRemoteNamespace | None:
        """Expose only the namespace bound by the actual selected provider."""
        return self.runner.remote_namespace

    @property
    def trusted_feasibility_routing_enabled(self) -> bool:
        """Select new gate preparation only for an explicit operator route."""
        return self.runner.options.trusted_feasibility_route is not None

    def configure_capture_limit(self, max_output_bytes: int) -> None:
        """Apply the gate policy without exceeding the SLURM operator ceiling."""
        try:
            validated = validate_capture_limit(max_output_bytes)
        except ValueError as exc:
            raise ExecutionBackendError(
                "SLURM feasibility output limit is invalid"
            ) from exc
        self.max_output_bytes = min(
            self.runner.options.max_output_bytes,
            validated,
        )

    @contextmanager
    def logical_attempt(self, attempt_id: str, time_limit_seconds: float):
        """Bind all gate commands to one restart-stable budgeted deadline."""
        if self._logical_attempt is not None:
            raise ExecutionBackendError(
                "SLURM feasibility logical-attempt scopes cannot be nested"
            )
        duration, deadline = self.runner.prepare_logical_attempt(
            attempt_id, time_limit_seconds, isolate_feasibility_outputs=True,
        )
        namespace = self.runner.feasibility_output_namespace(attempt_id)
        token = self._attempt_context.set((attempt_id, duration, deadline))
        output_token = self._output_namespace_context.set(namespace)
        try:
            yield self
        finally:
            self._output_namespace_context.reset(output_token)
            self._attempt_context.reset(token)

    def resource_upper_bound_seconds(
        self,
        *,
        time_limit_seconds: float,
        command_count: int,
    ) -> float:
        """Return the pre-reservation bound for scheduler gate commands."""
        return self.runner.resource_upper_bound_seconds(
            time_limit_seconds=time_limit_seconds,
            command_count=command_count,
        )

    def prepare_trusted_feasibility(self, context: TrustedFeasibilityContext) -> PreparedTrustedFeasibility | None:
        """Select the optional route only through the genuine trusted-smoke gate."""
        if self.runner.options.trusted_feasibility_route is None:
            return None
        if self._logical_attempt is None:
            raise ExecutionBackendError("trusted preparation lacks its existing logical attempt")
        attempt, duration, deadline = self._logical_attempt
        return self.runner.prepare_trusted_feasibility(context.bind_attempt(attempt, duration, deadline))

    def run_prepared_trusted_feasibility(self, preparation: PreparedTrustedFeasibility,
                                         argv: Sequence[str], *, cwd: Path, environment: Mapping[str, str],
                                         timeout_seconds: float) -> CommandResult:
        """Execute the already bound preparation on the same runner and ledger."""
        if type(preparation) is not PreparedTrustedFeasibility:
            raise ExecutionBackendError("explicit typed trusted preparation required")
        return self._run(argv, cwd=cwd, environment=environment, timeout_seconds=timeout_seconds,
                         preparation=preparation)

    def run(
        self,
        argv: Sequence[str],
        *,
        cwd: Path,
        environment: Mapping[str, str],
        timeout_seconds: float,
    ) -> CommandResult:
        """Execute one gate command inside its controller-budgeted scope."""
        return self._run(argv, cwd=cwd, environment=environment, timeout_seconds=timeout_seconds)

    def _run(self, argv: Sequence[str], *, cwd: Path, environment: Mapping[str, str], timeout_seconds: float,
             preparation: PreparedTrustedFeasibility | None = None) -> CommandResult:
        """Retain the original deadline/accounting conversion for both explicit routes."""
        if self._logical_attempt is None:
            raise ExecutionBackendError(
                "SLURM feasibility command lacks a controller-budgeted "
                "logical-attempt scope"
            )
        attempt_id, _duration, deadline = self._logical_attempt
        started = self.runner._clock()
        request = CommandRunRequest(
            argv=tuple(argv),
            cwd=cwd,
            environment=environment,
            timeout_seconds=timeout_seconds,
            max_output_bytes=self.max_output_bytes,
            logical_attempt_id=attempt_id,
            logical_deadline_epoch_seconds=deadline,
            # Gate commands are independent bounded jobs under one aggregate
            # absolute deadline. Their scheduler limit is the stable trusted
            # policy timeout, not the larger aggregate gate duration.
            logical_time_limit_seconds=timeout_seconds,
            logical_execution_budget_seconds=(
                _duration if self.runner.options.controller_queue_wait_seconds else None),
        )
        result = (self.runner.run(request, preparation=preparation) if preparation is not None
                  else self.runner.run(request))
        return CommandResult(
            argv=tuple(argv),
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
            duration_seconds=max(0.0, self.runner._clock() - started),
            resource_usage=result.resource_usage,
            resource_provenance=result.resource_provenance,
            execution_evidence=result.execution_evidence,
        )


class SlurmDiscoveryExecutionProvider:
    """Built-in Discovery execution provider backed by the TAO SLURM SDK."""

    provider_id = "slurm"

    def __init__(
        self,
        *,
        sdk_factory: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        trusted_feasibility_preparer: Any | None = None,
    ) -> None:
        self._sdk_factory = sdk_factory
        self._clock = clock
        self._wall_clock = wall_clock
        self._sleeper = sleeper
        self._trusted_feasibility_preparer = trusted_feasibility_preparer

    def build(self, request: ExecutionBackendRequest) -> ExecutionBackendComponents:
        """Build typed evaluators without importing an SDK or writing execution state."""
        if request.platform != "slurm":
            raise ExecutionBackendError(
                f"built-in SLURM provider cannot execute {request.platform!r}"
            )
        if request.workspace_root in {Path("/"), Path.home().resolve()}:
            raise ExecutionBackendError(
                "SLURM workspace must be a scoped directory below a filesystem root"
            )
        options = SlurmExecutionOptions.from_mapping(request.options)
        options.require_complete_accounting()
        try:
            remote_namespace = (
                PreparedRemoteNamespace.bind(
                    options.remote_namespace, request, image=options.image_identity,
                    backend_identity=options.expected_backend_identity,
                ) if options.remote_namespace is not None else None
            )
        except RemoteNamespaceError as exc:
            raise ExecutionBackendError(str(exc)) from exc
        runner = SlurmCommandRunner(
            workspace_root=request.workspace_root,
            options=options,
            hardware_limits=getattr(request.problem, "hardware_limits", None),
            sdk_factory=self._sdk_factory,
            clock=self._clock,
            wall_clock=self._wall_clock,
            sleeper=self._sleeper,
            remote_namespace=remote_namespace,
            trusted_feasibility_preparer=self._trusted_feasibility_preparer,
        )
        baseline = getattr(request.problem, "known_baseline", None)
        if baseline is not None and baseline.checkpoint:
            # Planning has the operator's complete path authority even when
            # checkpoint bytes are available only on the controller host.
            # Reject missing permission before submitting unrelated GPU gates;
            # declaring a checkpoint never grants filesystem access implicitly.
            checkpoint = Path(baseline.checkpoint).expanduser().resolve()
            try:
                runner._assert_safe_projected_path(checkpoint)
            except ExecutionBackendError as exc:
                raise ExecutionBackendError(
                    "known baseline checkpoint is not an authorized SLURM input: "
                    "use a scoped workspace artifact or declare its exact path "
                    "in shared_filesystem_paths; " + str(exc)
                ) from exc
        trial = CommandRecipeTrialEvaluator(
            request.adapter,
            problem=request.problem,
            seed=request.seed,
            timeout_seconds=request.timeout_seconds,
            command_runner=runner,
            controller_queue_wait_seconds=options.controller_queue_wait_seconds,
        )
        phase = CommandRecipePhaseEvaluator(
            request.adapter,
            problem=request.problem,
            seed=request.seed,
            timeout_seconds=request.timeout_seconds,
            command_runner=runner,
            controller_queue_wait_seconds=options.controller_queue_wait_seconds,
        )
        return ExecutionBackendComponents(
            backend_id=self.provider_id,
            backend_version=("3" if remote_namespace is None else
                             "5" if remote_namespace.execution_protocol == SAME_USERNS_PROTOCOL else "4"),
            trial_evaluator=trial,
            phase_evaluator=phase,
            execution_platform="slurm",
            scheduler_managed=True,
            resume_safe=True,
            reconciliation_protocol=RECONCILIATION_PROTOCOL,
            reconcile=runner.reconcile,
            recover_submissions=runner.recover_submissions,
            retire_unsubmitted=runner.retire_unsubmitted,
            configure_node_failure_recovery=runner.configure_node_failure_recovery,
            feasibility_command_executor=SlurmFeasibilityCommandExecutor(runner),
            feasibility_execution="backend",
            remote_preflight_protocol=(REMOTE_SANDBOX_PROTOCOL if remote_namespace is None
                                       else remote_namespace.execution_protocol),
            provenance={
                "provider": "nvidia-tao-automl",
                "version": "0.1.0",
                "source": (
                    "built-in:tao_automl.discovery.slurm_execution:"
                    "SlurmDiscoveryExecutionProvider"
                ),
            },
        )


__all__ = [
    "SlurmCommandRunner",
    "SlurmDiscoveryExecutionProvider",
    "SlurmExecutionOptions",
    "SlurmFeasibilityCommandExecutor",
]
