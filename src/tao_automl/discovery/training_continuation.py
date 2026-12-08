# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Controller-sealed progress lineage and isolated physical training attempts.

This module does not submit work or choose parameters. Scientific trial identity
remains stable; only a separately budgeted retry gets a new writable directory.
"""
from dataclasses import dataclass
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import stat

from tao_automl.discovery.recovery import CheckpointContinuationError, NeverAllocatedError, QueuedDeadlineError
from tao_automl.discovery.schema import canonical_hash, canonical_json
from tao_automl.discovery.secure_io import ensure_directory_nofollow, open_directory_nofollow


@dataclass(frozen=True)
class TrainingAttemptLayout:
    """One writable physical output and its optional immutable resume input."""

    output: Path
    label: str
    checkpoint: Path | None = None
    checkpoint_mount: Path | None = None


class TrainingContinuation:
    """Finite append-only authority records outside generated-code mounts."""

    def __init__(self, evaluator, bundle, root, identity_hash, *, label="recipe-training"):
        self.evaluator, self.bundle, self.root = evaluator, bundle, Path(root)
        if not isinstance(label, str) or re.fullmatch(r"[a-z-]+", label) is None:
            raise ValueError("training continuation label must be portable")
        self.label = label
        self.binding = {"runtime_bundle_hash": bundle.content_hash,
                        "result_root": str(self.root.resolve()), "input_identity_hash": identity_hash}
        receipt = evaluator._training_command_receipt_path(
            bundle, self.root, receipt_kind="training_interruption", input_identity_hash=identity_hash)
        self.directory = receipt.parent / (receipt.stem + ".interruptions")
        self.dispatch_directory = receipt.parent / (receipt.stem + ".dispatches")

    def _signed_read(self, path):
        from tao_automl.discovery.hpo_bridge import ExecutionControlPlaneError

        descriptor = open_directory_nofollow(path.parent)
        try:
            metadata = os.fstat(descriptor)
            if metadata.st_uid != os.geteuid() or stat.S_IMODE(metadata.st_mode) & 0o077:
                raise ExecutionControlPlaneError("training dispatch authority directory is unsafe")
        finally:
            os.close(descriptor)
        if (path.is_symlink() or not path.is_file() or path.stat().st_size > 262144
                or stat.S_IMODE(path.stat().st_mode) & 0o222):
            raise ExecutionControlPlaneError("training dispatch authority record is unsafe")
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ExecutionControlPlaneError("training dispatch authority record is invalid")
        unsigned = {key: child for key, child in value.items() if key != "authenticator"}
        key = self.evaluator._local_authentication_key(self.bundle, create=False)
        if key is None:
            raise ExecutionControlPlaneError("training dispatch authority key is missing")
        signature = hmac.new(key, canonical_json(unsigned).encode(), hashlib.sha256).hexdigest()
        if not isinstance(value.get("authenticator"), str) or not hmac.compare_digest(value["authenticator"], signature):
            raise ExecutionControlPlaneError("training dispatch authentication failed")
        return unsigned

    def _signed_write(self, path, unsigned):
        from tao_automl.discovery.hpo_bridge import ExecutionControlPlaneError

        if path.exists() or path.is_symlink():
            if self._signed_read(path) != unsigned:
                raise ExecutionControlPlaneError("training dispatch changed after publication")
            return
        key = self.evaluator._local_authentication_key(self.bundle, create=True)
        signature = hmac.new(key, canonical_json(unsigned).encode(), hashlib.sha256).hexdigest()
        ensure_directory_nofollow(path.parent, mode=0o700)
        self.evaluator._write_json(path, {**unsigned, "authenticator": signature}, mode=stat.S_IRUSR)

    def pending_dispatch(self):
        """A crash before sealing must replay this exact command, not a fresh fit."""
        from tao_automl.discovery.hpo_bridge import HPOBridgeError

        if not self.dispatch_directory.exists() and not self.dispatch_directory.is_symlink():
            return None
        descriptor = open_directory_nofollow(self.dispatch_directory)
        os.close(descriptor)
        paths = list(self.dispatch_directory.iterdir())
        if len(paths) > 256:
            raise HPOBridgeError("training dispatches exceed their finite bound")
        retired = {row["attempt_id"] for row in self._records()}
        pending = []
        for path in paths:
            value = self._signed_read(path)
            if (set(value) != {"version", "binding", "attempt_id", "layout", "request_hash"}
                    or type(value["version"]) is not int or value["version"] != 1
                    or value["binding"] != self.binding):
                raise HPOBridgeError("training dispatch binding changed")
            if (not isinstance(value["attempt_id"], str)
                    or re.fullmatch(r"[A-Za-z0-9_.-]+", value["attempt_id"]) is None
                    or path.name != canonical_hash(value["attempt_id"]) + ".json"):
                raise HPOBridgeError("training dispatch binding changed")
            if value["attempt_id"] not in retired:
                pending.append(value)
        if len(pending) > 1:
            raise HPOBridgeError("multiple unretired physical training attempts")
        return pending[0] if pending else None

    def dispatch_layout(self, adapter, record):
        """Authenticate a dispatched command's original resume input and output."""
        from tao_automl.discovery.hpo_bridge import HPOBridgeError

        value = record["layout"]
        if not isinstance(value, dict) or set(value) != {"output", "label", "checkpoint", "checkpoint_mount"}:
            raise HPOBridgeError("training dispatch layout is invalid")
        expected = self.layout(adapter, record["attempt_id"])
        if value["output"] != str(expected.output) or value["label"] != expected.label:
            raise HPOBridgeError("training dispatch output or label changed")
        checkpoint, mount = self._authenticate_snapshot(adapter, value["checkpoint"], value["checkpoint_mount"])
        return TrainingAttemptLayout(expected.output, expected.label, checkpoint, mount)

    def prepare(self, adapter, attempt):
        """Recover any unsealed predecessor before using a new reservation."""
        pending = self.pending_dispatch()
        recovery_only = pending is not None and pending["attempt_id"] != attempt.attempt_id
        if recovery_only:
            attempt = self.evaluator._prepare_logical_attempt_deadline(
                self.bundle, self.root, input_identity_hash=self.binding["input_identity_hash"],
                logical_attempt_id=pending["attempt_id"], allow_completed_lookup=True)
        layout = (self.dispatch_layout(adapter, pending) if pending is not None
                  else self.layout(adapter, attempt.attempt_id))
        return layout, attempt, recovery_only, pending is not None

    def execute(self, adapter, attempt, layout, argv, cwd, environment, *, prepared, recovery_only):
        """Execute or replay a published dispatch, sealing terminal interruptions."""
        from tao_automl.discovery.hpo_bridge import HPOBridgeError
        from tao_automl.discovery.recovery import TerminalInterruptionError

        self.dispatch(attempt, layout, argv, cwd, environment)
        try:
            if recovery_only:
                result = self.evaluator._run(argv, cwd, environment, attempt=attempt, terminal_only=True)
                if result is None:
                    raise HPOBridgeError("prior training dispatch has no recoverable terminal receipt; no new fit allowed")
            else:
                result = (self.evaluator._run(argv, cwd, environment, attempt=attempt, completed_only=True)
                          if prepared else None)
                if result is None:
                    result = self.evaluator._run(argv, cwd, environment, attempt=attempt, training_recovery=True)
            return result
        except (TerminalInterruptionError, NeverAllocatedError) as exc:
            if self.training_node_failures_exhausted(exc):
                # Beyond operator consent the failure stays exactly as without
                # consent: an ordinary failed command, never a fresh fit.
                return exc.result
            self.retain(adapter, attempt.attempt_id, layout.output, exc)
            raise  # retain must either seal-and-defer or refuse.

    def training_node_failures_exhausted(self, interruption):
        """Count consented node-failure continuations already sealed in this lineage."""
        from tao_automl.discovery.hpo_bridge import HPOBridgeError

        if getattr(interruption, "interruption_kind", None) != "TrainingNodeFailure":
            return False
        limit = interruption.result.execution_evidence.get("training_node_failure_continuation_limit")
        if not isinstance(limit, str) or re.fullmatch(r"[1-9][0-9]{0,2}", limit) is None or int(limit) > 255:
            raise HPOBridgeError("training node failure lacks a finite operator continuation bound")
        records = [row for row in self._records() if row["attempt_id"] != interruption.logical_attempt_id]
        return sum(row["scheduler_state"] == "TrainingNodeFailure" for row in records) >= int(limit)

    def dispatch(self, attempt, layout, argv, cwd, environment):
        """Publish exact command identity before any physical submission.

        Only the environment hash is retained; no secret values are journaled.
        """
        from tao_automl.discovery.hpo_bridge import _checkpoint_path_identity

        self._signed_write(self.dispatch_directory / (canonical_hash(attempt.attempt_id) + ".json"), {
            "version": 1, "binding": self.binding, "attempt_id": attempt.attempt_id,
            "layout": {
                "output": str(layout.output), "label": layout.label,
                "checkpoint": dict(_checkpoint_path_identity(layout.checkpoint)) if layout.checkpoint else None,
                "checkpoint_mount": dict(_checkpoint_path_identity(layout.checkpoint_mount)) if layout.checkpoint_mount else None},
            "request_hash": canonical_hash({
                "argv": tuple(argv), "cwd": str(cwd),
                "environment": dict(environment), "deadline": attempt.deadline_epoch_seconds,
                "time_limit": self.evaluator.timeout_seconds})})

    def _authenticate_snapshot(self, adapter, checkpoint, mount):
        from tao_automl.discovery.hpo_bridge import HPOBridgeError, authenticate_checkpoint_content

        if checkpoint is None and mount is None:
            return None, None
        for identity in (checkpoint, mount):
            if not isinstance(identity, dict) or set(identity) != {"path", "sha256", "size_bytes"}:
                raise HPOBridgeError("training continuation checkpoint identity is malformed")
        snapshot = Path(mount["path"])
        expected = self.root / "resume-inputs" / checkpoint["sha256"]
        if snapshot != expected or Path(checkpoint["path"]).parent != snapshot:
            raise HPOBridgeError("training continuation checkpoint escaped its sealed snapshot")
        authenticate_checkpoint_content(snapshot, mount, label="interrupted training snapshot")
        authenticate_checkpoint_content(checkpoint["path"], checkpoint, label="interrupted progress checkpoint")
        compatibility = adapter.check_checkpoint_compatibility(Path(checkpoint["path"]))
        if not compatibility.compatible:
            raise HPOBridgeError("interrupted checkpoint is incompatible: " + compatibility.reason)
        return Path(checkpoint["path"]), snapshot

    def _records(self):
        from tao_automl.discovery.hpo_bridge import HPOBridgeError

        if not self.directory.exists() and not self.directory.is_symlink():
            return []
        descriptor = open_directory_nofollow(self.directory)
        try:
            metadata = os.fstat(descriptor)
            if metadata.st_uid != os.geteuid() or stat.S_IMODE(metadata.st_mode) & 0o077:
                raise HPOBridgeError("training continuation authority directory is unsafe")
        finally:
            os.close(descriptor)
        paths = sorted(self.directory.iterdir())
        if len(paths) > 256:
            raise HPOBridgeError("training continuation exceeds its finite lineage bound")
        key = self.evaluator._local_authentication_key(self.bundle, create=False)
        if key is None:
            raise HPOBridgeError("training continuation authority key is missing")
        records, previous, attempts = [], None, set()
        fields = {"version", "binding", "sequence", "previous_hash", "attempt_id", "training_output",
                  "scheduler_state", "checkpoint", "checkpoint_mount", "command_result", "authenticator"}
        for index, path in enumerate(paths):
            if (path.is_symlink() or not path.is_file() or path.stat().st_size > 262144
                    or stat.S_IMODE(path.stat().st_mode) & 0o222):
                raise HPOBridgeError("training continuation record is unsafe")
            value = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(value, dict) or set(value) != fields:
                raise HPOBridgeError("training continuation record has an invalid schema")
            unsigned = {k: v for k, v in value.items() if k != "authenticator"}
            signature = hmac.new(key, canonical_json(unsigned).encode(), hashlib.sha256).hexdigest()
            if not isinstance(value["authenticator"], str) or not hmac.compare_digest(value["authenticator"], signature):
                raise HPOBridgeError("training continuation authentication failed")
            attempt = value["attempt_id"]
            if (type(value["version"]) is not int or value["version"] != 1
                    or value["binding"] != self.binding):
                raise HPOBridgeError("training continuation binding changed")
            if (type(value["sequence"]) is not int or value["sequence"] != index
                    or value["previous_hash"] != previous):
                raise HPOBridgeError("training continuation sequence changed")
            if (not isinstance(attempt, str) or re.fullmatch(r"[A-Za-z0-9_.-]+", attempt) is None
                    or attempt in attempts or value["scheduler_state"] not in {
                        "Timeout", "Preempted", "HostDeadline", "StartupNodeFailure", "TrainingNodeFailure",
                        "AdministrativeCancellation",
                        "NeverAllocatedDeadline", "NeverAllocatedInfrastructure"}
                    or path.name != f"{index:06d}-{canonical_hash(attempt)}.json"):
                raise HPOBridgeError("training continuation lineage changed")
            expected_output = self.root / (
                "train" if index == 0 else
                "physical-attempts/" + canonical_hash(attempt) + "/train")
            if value["training_output"] != str(expected_output):
                raise HPOBridgeError("training continuation output escaped its physical attempt")
            if value["scheduler_state"] not in {"NeverAllocatedDeadline", "NeverAllocatedInfrastructure", "StartupNodeFailure"} and (
                    value["checkpoint"] is None or value["checkpoint_mount"] is None):
                raise HPOBridgeError("allocated interruption omitted its latest-progress snapshot")
            attempts.add(attempt)
            previous = canonical_hash(value)
            records.append(value)
        return records

    def layout(self, adapter, attempt_id):
        """Allocate a distinct output only after every prior dispatch is sealed."""
        records = self._records()
        if not records:
            return TrainingAttemptLayout(self.root / "train", self.label)
        if attempt_id in {row["attempt_id"] for row in records}:
            raise CheckpointContinuationError("interrupted training requires a new budgeted logical attempt")
        last = records[-1]
        checkpoint, snapshot = self._authenticate_snapshot(adapter, last["checkpoint"], last["checkpoint_mount"])
        token = canonical_hash(attempt_id)
        return TrainingAttemptLayout(self.root / "physical-attempts" / token / "train",
                                     self.label + "-" + token,
                                     checkpoint, snapshot)

    def sealed_progress_handoff(self, adapter):
        """Read exact latest-progress authority for a separately approved revision.

        This is not permission to change the training contract. In particular,
        a queued/running/unreconciled dispatch must first be retired through its
        scheduler accounting path. No maximum-step glob or metric-best artifact
        can stand in for the last authenticated continuation record.
        """
        from tao_automl.discovery.hpo_bridge import HPOBridgeError

        if self.pending_dispatch() is not None:
            raise HPOBridgeError("checkpoint handoff requires every physical dispatch to be reconciled")
        records = self._records()
        if not records:
            raise HPOBridgeError("checkpoint handoff requires sealed full-state progress")
        record = records[-1]
        checkpoint, mount = self._authenticate_snapshot(adapter, record["checkpoint"], record["checkpoint_mount"])
        if checkpoint is None or mount is None:
            raise HPOBridgeError("checkpoint handoff cannot silently initialize a fresh fit")
        return {"version": 1, "kind": "sealed_latest_progress_handoff",
                "binding": dict(self.binding), "continuation_record_hash": canonical_hash(record),
                "last_physical_attempt_id": record["attempt_id"],
                "checkpoint": dict(record["checkpoint"]), "checkpoint_mount": dict(record["checkpoint_mount"]),
                "scheduler_resource_evidence": dict(record["command_result"]["execution_evidence"])}

    def retired_pending_handoff(self, adapter, attempt, argv, cwd, environment, *, operator_intent_sha256):
        """Seal an explicitly retired pending dispatch's original resume input.

        The old dispatch and continuation records remain unchanged. This proof
        grants no ordinary retry authority; only a separately admitted execution
        revision may consume it. An allocated/unknown cancellation is refused.
        """
        from tao_automl.discovery.hpo_bridge import HPOBridgeError

        if (not isinstance(operator_intent_sha256, str)
                or re.fullmatch(r"[0-9a-f]{64}", operator_intent_sha256) is None):
            raise HPOBridgeError("pending handoff requires an exact operator intent hash")
        pending = self.pending_dispatch()
        if pending is None or pending["attempt_id"] != attempt.attempt_id:
            raise HPOBridgeError("pending handoff requires its original sealed dispatch")
        expected_hash = canonical_hash({"argv": tuple(argv), "cwd": str(cwd),
                                        "environment": dict(environment), "deadline": attempt.deadline_epoch_seconds,
                                        "time_limit": self.evaluator.timeout_seconds})
        if pending["request_hash"] != expected_hash:
            raise HPOBridgeError("pending handoff command differs from its sealed dispatch")
        layout = self.dispatch_layout(adapter, pending)
        if layout.checkpoint is None or layout.checkpoint_mount is None:
            raise HPOBridgeError("pending handoff has no sealed full-state progress to import")
        result = self.evaluator._run(argv, cwd, environment, attempt=attempt, retired_pending_only=True)
        if (result is None or result.returncode == 0
                or result.execution_evidence.get("operator_retirement_outcome") != "cancelled_before_allocation"
                or not all(result.execution_evidence.get(key) for key in (
                    "request_identity", "resource_receipt_hash", "sdk_job_id"))
                or any(getattr(result.resource_usage, key) != 0 for key in (
                    "gpu_hours", "cpu_hours", "wall_time_seconds"))):
            raise HPOBridgeError("pending handoff lacks complete zero-allocation evidence")
        value = {"version": 1, "kind": "retired_pending_latest_progress_handoff",
                 "binding": dict(self.binding), "operator_intent_sha256": operator_intent_sha256,
                 "dispatch_record_hash": canonical_hash(pending), "last_physical_attempt_id": attempt.attempt_id,
                 "checkpoint": dict(pending["layout"]["checkpoint"]),
                 "checkpoint_mount": dict(pending["layout"]["checkpoint_mount"]),
                 "scheduler_resource_evidence": dict(result.execution_evidence)}
        path = self.dispatch_directory.parent / (self.dispatch_directory.stem + ".operator-handoffs")
        self._signed_write(path / (canonical_hash(value) + ".json"), value)
        return value

    def authenticate_retired_pending_handoff(self, adapter, value):
        """Authenticate a recorded handoff and its still-unchanged sealed input."""
        from tao_automl.discovery.hpo_bridge import HPOBridgeError

        directory = self.dispatch_directory.parent / (self.dispatch_directory.stem + ".operator-handoffs")
        recorded = self._signed_read(directory / (canonical_hash(value) + ".json"))
        pending = self.pending_dispatch()
        if (
            recorded != value
            or value.get("kind") != "retired_pending_latest_progress_handoff"
            or value.get("version") != 1
            or value.get("binding") != self.binding
        ):
            raise HPOBridgeError("operator handoff differs from its original pending dispatch")
        if (
            pending is None
        ):
            raise HPOBridgeError("operator handoff differs from its original pending dispatch")
        if (
            value.get("dispatch_record_hash") != canonical_hash(pending)
            or value.get("last_physical_attempt_id") != pending["attempt_id"]
            or value.get("checkpoint") != pending["layout"]["checkpoint"]
            or value.get("checkpoint_mount") != pending["layout"]["checkpoint_mount"]
        ):
            raise HPOBridgeError("operator handoff differs from its original pending dispatch")
        checkpoint, mount = self._authenticate_snapshot(adapter, value["checkpoint"], value["checkpoint_mount"])
        if checkpoint is None or mount is None:
            raise HPOBridgeError("operator handoff omitted its full-state checkpoint")
        return checkpoint, mount

    def retain(self, adapter, attempt_id, output, interruption):
        """Retain exact failed-attempt evidence and authorize only safe continuation."""
        from tao_automl.discovery.hpo_bridge import HPOBridgeError, _checkpoint_path_identity

        if interruption.logical_attempt_id != attempt_id:
            raise HPOBridgeError("interrupted command differs from its reserved logical attempt")
        unallocated = isinstance(interruption, NeverAllocatedError)
        startup = getattr(interruption, "interruption_kind", None) == "StartupNodeFailure"
        policy = adapter.spec.checkpoint_policy
        if not unallocated and (not policy.supports_full_state_resume or not policy.resume_argv):
            raise HPOBridgeError("automatic continuation requires adapter-declared full-state resume")
        result = interruption.result
        if result.returncode == 0 or not all(
                result.execution_evidence.get(name) for name in ("request_identity", "resource_receipt_hash")):
            raise HPOBridgeError("interrupted training lacks exact terminal resource evidence")
        records = self._records()
        if any(row["attempt_id"] == attempt_id for row in records):
            raise CheckpointContinuationError("interrupted training checkpoint is already sealed; resume the controller")
        if len(records) >= 256:
            raise HPOBridgeError("training continuation exceeds its finite lineage bound")
        if self.training_node_failures_exhausted(interruption):
            raise HPOBridgeError("training node-failure continuations exceed operator consent")
        if unallocated or startup:
            if unallocated and any(getattr(result.resource_usage, key) != 0 for key in ("gpu_hours", "cpu_hours", "wall_time_seconds")):
                raise HPOBridgeError("nonallocation continuation has nonzero consumption")
            # Startup failure consumed an allocation, but authenticated host
            # evidence proves no model action ran. Reuse only the sealed input
            # in its original dispatch; never infer progress from missing files.
            pending = self.pending_dispatch()
            if pending is None or pending["attempt_id"] != attempt_id:
                raise HPOBridgeError("unstarted training continuation lacks its exact dispatch")
            prior_layout = self.dispatch_layout(adapter, pending)
            checkpoint, mount = prior_layout.checkpoint, prior_layout.checkpoint_mount
        else:
            _, latest = self.evaluator._checkpoint_roles(adapter, Path(output))
            if latest is None:
                raise HPOBridgeError("interrupted training has no latest-progress checkpoint; no automatic fresh fit")
            compatibility = adapter.check_checkpoint_compatibility(Path(latest.path))
            if not compatibility.compatible:
                raise HPOBridgeError("interrupted progress is incompatible: " + compatibility.reason)
            checkpoint, mount = self.evaluator._snapshot_resume_checkpoint(
                adapter, Path(latest.path), self.root / "resume-inputs")
        unsigned = {
            "version": 1, "binding": self.binding, "sequence": len(records),
            "previous_hash": canonical_hash(records[-1]) if records else None,
            "attempt_id": attempt_id, "training_output": str(output),
            "scheduler_state": (
                "NeverAllocatedDeadline" if isinstance(interruption, QueuedDeadlineError)
                else "NeverAllocatedInfrastructure" if unallocated else interruption.interruption_kind),
            "checkpoint": dict(_checkpoint_path_identity(checkpoint)) if checkpoint else None,
            "checkpoint_mount": dict(_checkpoint_path_identity(mount)) if mount else None,
            "command_result": {
                "returncode": result.returncode,
                "resource_usage": result.resource_usage.to_dict(),
                "resource_provenance": dict(result.resource_provenance),
                "execution_evidence": dict(result.execution_evidence)}}
        key = self.evaluator._local_authentication_key(self.bundle, create=True)
        signature = hmac.new(key, canonical_json(unsigned).encode(), hashlib.sha256).hexdigest()
        ensure_directory_nofollow(self.directory, mode=0o700)
        self.evaluator._write_json(
            self.directory / f"{len(records):06d}-{canonical_hash(attempt_id)}.json",
            {**unsigned, "authenticator": signature}, mode=stat.S_IRUSR)
        self._records()
        if unallocated:
            raise interruption
        if startup:
            raise CheckpointContinuationError(
                "pre-launch node failure charged and retained; exact dispatched input sealed for a new budgeted attempt"
            ) from interruption
        raise CheckpointContinuationError(
            "interrupted training and resource evidence retained; compatible latest-progress "
            "snapshot sealed for an isolated, separately budgeted continuation") from interruption


def completed_output(root, completion, fallback):
    """Resolve only a controller-authenticated successful physical output."""
    from tao_automl.discovery.hpo_bridge import HPOBridgeError

    relative = completion.get("training_output_relative")
    if relative is None:
        return fallback
    if not isinstance(relative, str) or re.fullmatch(r"physical-attempts/[0-9a-f]{64}/train", relative) is None:
        raise HPOBridgeError("completed training output lineage is invalid")
    output = Path(root) / relative
    descriptor = open_directory_nofollow(output)
    os.close(descriptor)
    return output
