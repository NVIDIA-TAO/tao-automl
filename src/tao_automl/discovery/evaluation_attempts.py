# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Authenticated physical evaluation outputs, separate from scientific results.

This does not grant retry, budget, or final-test authority. The caller must
already hold those permissions. A terminal interruption is retained unchanged.
"""
from dataclasses import dataclass, replace
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import stat

from tao_automl.discovery.schema import canonical_hash, canonical_json
from tao_automl.discovery.secure_io import ensure_directory_nofollow, open_directory_nofollow


@dataclass(frozen=True)
class EvaluationLayout:
    """Physical directory and sandbox identity for one evaluation command."""

    output: Path
    label: str


class EvaluationAttempts:
    """Retain failed outputs and bind retries to distinct writable directories."""

    def __init__(self, evaluator, bundle, root, identity_hash, checkpoint_identity,
                 *, output, label, training_result=None):
        """Bind physical outputs to immutable inputs and optional completed fit."""
        self.evaluator, self.bundle, self.root = evaluator, bundle, Path(root)
        self.training_result = training_result
        self.output, self.label = Path(output), label
        if not isinstance(label, str) or re.fullmatch(r"[A-Za-z0-9_.-]+", label) is None:
            raise ValueError("evaluation label must be portable")
        self.binding = {"runtime_bundle_hash": bundle.content_hash,
                        "result_root": str(self.root.resolve()),
                        "input_identity_hash": identity_hash,
                        "checkpoint": dict(checkpoint_identity),
                        "initial_output": str(self.output), "initial_label": label}
        receipt = evaluator._training_command_receipt_path(
            bundle, root, receipt_kind="evaluation_attempts_" + label,
            input_identity_hash=identity_hash)
        self.directory = receipt.parent / (receipt.stem + ".evaluations")

    def _read(self, path):
        from tao_automl.discovery.hpo_bridge import HPOBridgeError

        parent = open_directory_nofollow(path.parent)
        try:
            mode = os.fstat(parent)
            if mode.st_uid != os.geteuid() or stat.S_IMODE(mode.st_mode) & 0o077:
                raise HPOBridgeError("evaluation attempt authority directory is unsafe")
            descriptor = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent)
            with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
                metadata = os.fstat(stream.fileno())
                if (not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.geteuid()
                        or metadata.st_size > 524288 or stat.S_IMODE(metadata.st_mode) & 0o222):
                    raise HPOBridgeError("evaluation attempt authority record is unsafe")
                value = json.load(stream)
        finally:
            os.close(parent)
        if not isinstance(value, dict):
            raise HPOBridgeError("evaluation attempt authority record is invalid")
        unsigned = {key: child for key, child in value.items() if key != "authenticator"}
        key = self.evaluator._local_authentication_key(self.bundle, create=False)
        if key is None:
            raise HPOBridgeError("evaluation attempt authority key is missing")
        signature = hmac.new(key, canonical_json(unsigned).encode(), hashlib.sha256).hexdigest()
        if (not isinstance(value.get("authenticator"), str)
                or not hmac.compare_digest(value["authenticator"], signature)):
            raise HPOBridgeError("evaluation attempt authentication failed")
        return unsigned

    def _write(self, path, unsigned):
        from tao_automl.discovery.hpo_bridge import HPOBridgeError

        if path.exists() or path.is_symlink():
            if self._read(path) != unsigned:
                raise HPOBridgeError("evaluation attempt changed after publication")
            return
        key = self.evaluator._local_authentication_key(self.bundle, create=True)
        signature = hmac.new(key, canonical_json(unsigned).encode(), hashlib.sha256).hexdigest()
        ensure_directory_nofollow(path.parent, mode=0o700)
        self.evaluator._write_json(path, {**unsigned, "authenticator": signature}, mode=stat.S_IRUSR)

    def _layout(self, attempt_id, first):
        if first:
            return EvaluationLayout(self.output, self.label)
        token = canonical_hash(attempt_id)
        return EvaluationLayout(self.output.parent / (self.output.name + "-attempts") / token,
                                self.label + "-" + token)

    def _records(self):
        from tao_automl.discovery.hpo_bridge import HPOBridgeError

        if not self.directory.exists() and not self.directory.is_symlink():
            return [], set()
        descriptor = open_directory_nofollow(self.directory)
        os.close(descriptor)
        paths = sorted(self.directory.iterdir())
        if len(paths) > 512:
            raise HPOBridgeError("evaluation attempts exceed their finite bound")
        records, failures = [], {}
        for path in paths:
            # A host can die after fsync but before atomic publication. Such
            # staging bytes are never authority and never authorize execution;
            # retain them and recover the original terminal receipt instead.
            if re.fullmatch(r"\.[0-9a-f]{64}\.(dispatch|interruption)\.json\.[0-9]+\.[0-9a-f]{16}\.tmp", path.name):
                metadata = path.lstat()
                if (not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.geteuid()
                        or stat.S_IMODE(metadata.st_mode) not in {0o400, 0o600}
                        or metadata.st_size > 524288):
                    raise HPOBridgeError("unpublished evaluation authority staging is unsafe")
                continue
            value = self._read(path)
            if (type(value.get("version")) is not int or value["version"] != 1
                    or value.get("binding") != self.binding):
                raise HPOBridgeError("evaluation attempt binding changed")
            attempt_id = value.get("attempt_id")
            if not isinstance(attempt_id, str) or re.fullmatch(r"[A-Za-z0-9_.-]+", attempt_id) is None:
                raise HPOBridgeError("evaluation attempt identity is invalid")
            token = canonical_hash(attempt_id)
            if path.name == token + ".dispatch.json":
                if (set(value) != {"version", "binding", "attempt_id", "sequence", "output", "label", "request_hash"}
                        or type(value["sequence"]) is not int or value["sequence"] < 0
                        or not isinstance(value["request_hash"], str)
                        or re.fullmatch(r"[0-9a-f]{64}", value["request_hash"]) is None):
                    raise HPOBridgeError("evaluation dispatch schema is invalid")
                records.append(value)
            elif path.name == token + ".interruption.json":
                if (set(value) != {"version", "binding", "attempt_id", "dispatch_hash", "state", "command_result"}
                        or value["state"] not in {"Timeout", "Preempted", "HostDeadline", "NeverAllocated",
                                                  "EvaluationNodeFailure", "EvaluationConfigRepair",
                                                  "AdministrativeCancellation"}):
                    raise HPOBridgeError("evaluation interruption schema is invalid")
                failures[attempt_id] = value
            else:
                raise HPOBridgeError("unexpected evaluation authority record")
        records.sort(key=lambda item: item["sequence"])
        for index, record in enumerate(records):
            layout = self._layout(record["attempt_id"], index == 0)
            if record["sequence"] != index or (record["output"], record["label"]) != (str(layout.output), layout.label):
                raise HPOBridgeError("evaluation attempt output lineage changed")
            failure = failures.get(record["attempt_id"])
            if failure is not None and failure["dispatch_hash"] != canonical_hash(record):
                raise HPOBridgeError("evaluation interruption differs from its exact dispatch")
        if set(failures) - {row["attempt_id"] for row in records}:
            raise HPOBridgeError("evaluation interruption has no authenticated dispatch")
        return records, set(failures)

    def prepare(self, attempt):
        """Recover an unsealed predecessor before admitting new physical output."""
        from tao_automl.discovery.hpo_bridge import HPOBridgeError, RetryableTrialError

        records, failed = self._records()
        pending = [row for row in records if row["attempt_id"] not in failed]
        if len(pending) > 1 or (pending and pending[0] != records[-1]):
            raise HPOBridgeError("evaluation has multiple or out-of-order pending attempts")
        if pending:
            row = pending[0]
            recovery_only = row["attempt_id"] != attempt.attempt_id
            if recovery_only:
                attempt = self.evaluator._prepare_logical_attempt_deadline(
                    self.bundle, self.root, input_identity_hash=self.binding["input_identity_hash"],
                    logical_attempt_id=row["attempt_id"], allow_completed_lookup=True)
            return EvaluationLayout(Path(row["output"]), row["label"]), attempt, recovery_only, True
        if attempt.attempt_id in failed:
            raise RetryableTrialError("interrupted evaluation requires a new budgeted logical attempt")
        if len(records) >= 256:
            raise HPOBridgeError("evaluation attempts exceed their finite bound")
        # Do not adopt unjournaled partial output from an older controller or
        # an unknown worker. Completed authenticated outcomes bypass this path.
        if not records and (self.output.exists() or self.output.is_symlink()):
            descriptor = open_directory_nofollow(self.output)
            os.close(descriptor)
            if any(self.output.iterdir()):
                raise HPOBridgeError("existing evaluation output has no physical-attempt authority")
        return self._layout(attempt.attempt_id, not records), attempt, False, False

    def execute(self, attempt, layout, argv, cwd, environment, *, recovery_only, prepared):
        """Persist dispatch before execution; retain exact terminal failure evidence."""
        from tao_automl.discovery.hpo_bridge import HPOBridgeError, authenticate_checkpoint_content
        from tao_automl.discovery.recovery import NeverAllocatedError, TerminalInterruptionError

        records, _ = self._records()
        old = next((row for row in records if row["attempt_id"] == attempt.attempt_id), None)
        dispatch = {
            "version": 1, "binding": self.binding, "attempt_id": attempt.attempt_id,
            "sequence": old["sequence"] if old else len(records),
            "output": str(layout.output), "label": layout.label,
            "request_hash": canonical_hash({
                "argv": tuple(argv), "cwd": str(cwd), "environment": dict(environment),
                "deadline": attempt.deadline_epoch_seconds,
                "time_limit": self.evaluator.timeout_seconds})}
        token = canonical_hash(attempt.attempt_id)
        self._write(self.directory / (token + ".dispatch.json"), dispatch)
        try:
            if recovery_only:
                result = self.evaluator._run(argv, cwd, environment, attempt=attempt, terminal_only=True)
                if result is None:
                    raise HPOBridgeError("prior evaluation has no terminal receipt; no new evaluation allowed")
            elif prepared and not callable(getattr(self.evaluator.command_runner, "completed_result", None)):
                result = self.evaluator._run(argv, cwd, environment, attempt=attempt, terminal_only=True)
                if result is None:
                    raise HPOBridgeError("prepared evaluation requires terminal lookup or a durable execution runner")
            else:
                result = (self.evaluator._run(argv, cwd, environment, attempt=attempt, completed_only=True)
                          if prepared else None)
                if result is None:
                    authority = ({"training_evidence": self.training_result.execution_evidence,
                                  "evaluation_identity": canonical_hash(dispatch)}
                                 if self.training_result is not None else None)
                    result = self.evaluator._run(argv, cwd, environment, attempt=attempt,
                                                 evaluation_recovery=authority)
            repair = getattr(self, "configuration_repair", None)
            if (result.returncode != 0 and repair is not None
                    and repair["target"]["failed_evaluation_request_identity"]
                    == result.execution_evidence.get("request_identity")):
                approve = getattr(self.evaluator.command_runner, "approve_evaluation_config_repair", None)
                retire = getattr(self.evaluator.command_runner, "retire_interrupted_evaluation_attempt", None)
                if not callable(approve) or not callable(retire) or self.training_result is None:
                    raise HPOBridgeError("evaluation repair requires authenticated bounded backend recovery")
                record = approve(attempt.attempt_id, result, repair)
                checkpoint = self.binding["checkpoint"]
                authenticate_checkpoint_content(checkpoint["path"], checkpoint, label="failed evaluation repair input")
                self._write(self.directory / (token + ".interruption.json"), {
                    "version": 1, "binding": self.binding, "attempt_id": attempt.attempt_id,
                    "dispatch_hash": canonical_hash(dispatch), "state": "EvaluationConfigRepair",
                    "command_result": {
                        "returncode": result.returncode, "resource_usage": result.resource_usage.to_dict(),
                        "resource_provenance": dict(result.resource_provenance),
                        "execution_evidence": {**result.execution_evidence,
                            "evaluation_config_repair_sha256": record["policy_sha256"]}}})
                retire(attempt.attempt_id, self.training_result.execution_evidence,
                       result.execution_evidence, self.evaluator.execution_envelope.total_wall_time_seconds)
                from tao_automl.discovery.recovery import DeferredEvaluationError
                raise DeferredEvaluationError(
                    "completed fit and failed evaluation retained; approved configuration repair requires bounded evaluation continuation")
            applied = getattr(self, "configuration_repair_applied", None)
            if applied is not None:
                result = replace(result, execution_evidence={**result.execution_evidence,
                                                             "evaluation_config_repair_sha256": applied})
            try:
                return self._include_prior_costs(attempt.attempt_id, result)
            except HPOBridgeError as error:
                # Receipt reconciliation is controller work, not a measured
                # failure of the scientific recipe. Leave the exact optimizer
                # recommendation pending for authenticated, no-retrain replay.
                from tao_automl.discovery.hpo_bridge import ExecutionControlPlaneError
                raise ExecutionControlPlaneError(
                    "evaluation attempt accounting could not be reconciled: " + str(error)
                ) from error
        except (TerminalInterruptionError, NeverAllocatedError) as error:
            result = error.result
            if (error.logical_attempt_id != attempt.attempt_id or result.returncode == 0
                    or not all(result.execution_evidence.get(key)
                               for key in ("request_identity", "resource_receipt_hash"))):
                raise HPOBridgeError("evaluation interruption lacks exact terminal accounting") from error
            unallocated = isinstance(error, NeverAllocatedError)
            if unallocated and any(getattr(result.resource_usage, key) != 0
                                   for key in ("wall_time_seconds", "gpu_hours", "cpu_hours")):
                raise HPOBridgeError("never-allocated evaluation has nonzero consumption") from error
            checkpoint = self.binding["checkpoint"]
            authenticate_checkpoint_content(checkpoint["path"], checkpoint, label="interrupted evaluation input")
            self._write(self.directory / (token + ".interruption.json"), {
                "version": 1, "binding": self.binding, "attempt_id": attempt.attempt_id,
                "dispatch_hash": canonical_hash(dispatch),
                "state": "NeverAllocated" if unallocated else error.interruption_kind,
                "command_result": {
                    "returncode": result.returncode, "resource_usage": result.resource_usage.to_dict(),
                    "resource_provenance": dict(result.resource_provenance),
                    "execution_evidence": dict(result.execution_evidence)}})
            retire = getattr(self.evaluator.command_runner, "retire_interrupted_evaluation_attempt", None)
            if not unallocated and self.training_result is not None and callable(retire):
                retire(attempt.attempt_id, self.training_result.execution_evidence,
                       result.execution_evidence, self.evaluator.execution_envelope.total_wall_time_seconds)
                from tao_automl.discovery.recovery import DeferredEvaluationError
                raise DeferredEvaluationError(
                    "completed fit retained; interrupted evaluation requires a separately budgeted continuation"
                ) from error
            raise

    def _include_prior_costs(self, attempt_id, result):
        """Preserve failed physical evaluations in the scientific total cost."""
        from tao_automl.discovery.hpo_bridge import CommandRunResult, HPOBridgeError
        from tao_automl.discovery.schema import ResourceProfile

        records, failed = self._records()
        prior = []
        for row in records:
            if row["attempt_id"] == attempt_id:
                break
            if row["attempt_id"] not in failed:
                raise HPOBridgeError("evaluation cost lineage contains an unterminated predecessor")
            path = self.directory / (canonical_hash(row["attempt_id"]) + ".interruption.json")
            value = self._read(path)["command_result"]
            prior.append(("interrupted_" + str(row["sequence"]), CommandRunResult(
                returncode=value["returncode"], stdout="", stderr="",
                resource_usage=ResourceProfile.from_dict(value["resource_usage"]),
                resource_provenance=value["resource_provenance"], execution_evidence=value["execution_evidence"])))
        if not prior:
            return result
        profile, provenance, evidence, _, _ = self.evaluator._trusted_runner_accounting(
            (*prior, ("completed", result)))
        return replace(result, resource_usage=profile, resource_provenance=provenance, execution_evidence=evidence)
