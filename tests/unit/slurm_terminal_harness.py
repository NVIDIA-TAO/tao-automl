# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""In-memory stand-ins for the SLURM runner's ledger around ``_terminal_result``.

Only transport, ledger storage and scheduler accounting are replaced. The
terminal classification, memory gate and node-failure/host-deadline decisions
under test run unchanged.
"""
import hashlib
import json
from types import SimpleNamespace

from tao_automl.discovery import slurm_node_failure
from tao_automl.discovery.schema import ResourceProfile, canonical_hash
from tao_automl.discovery.slurm_execution import SlurmCommandRunner

REQUEST = "1" * 64
CONTRACT = "2" * 64
CAPABILITY = "3" * 64
FINGERPRINT = "f" * 64
SLURM_JOB = "4242"
SDK_JOB = "sdk-job"
ATTEMPT = "attempt-1"
MEMORY = 2 ** 30


def host_terminal(*, request=REQUEST, slurm_job=SLURM_JOB, contract=CONTRACT, elapsed=3600):
    """A self-consistent protected HostDeadlineExceeded record (version 1/terminal 4)."""
    terminal = {
        "version": 4, "request_identity": request, "contract_sha256": contract, "job_id": slurm_job,
        "interruption": {"kind": "owned-runtime-deadline", "signal": 14,
                         "limit_seconds": elapsed, "elapsed_seconds": elapsed},
        "completed": False, "returncode": 124,
        "error": {"type": "HostDeadlineExceeded", "stage": "inner_workload"},
        "cleanup_error": None, "admission_sha256": "5" * 64, "host_origin": "node-1",
        "owned_self_cgroup": True, "elapsed_milliseconds": elapsed * 1000,
    }
    raw = json.dumps(terminal, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    value = {
        "version": 1, "kind": "authenticated-host-terminal-v1", "request_identity": request,
        "sdk_job_id": SDK_JOB, "slurm_job_id": slurm_job, "terminal_status": "Error",
        "execution_contract_sha256": contract, "terminal_sha256": hashlib.sha256(raw).hexdigest(),
        "terminal": terminal,
    }
    return {**value, "receipt_sha256": canonical_hash(value)}


def receipt(*, within_limit=True, node_failure=False, prelaunch=False, memory=True):
    """A scheduler receipt shaped like the persisted ledger value."""
    sdk_receipt = {"slurm_job_id": SLURM_JOB, "allocation_outcome": "allocated"}
    if memory:
        sdk_receipt["memory_enforcement"] = {
            "requested_bytes": MEMORY, "peak_rss_bytes": None if within_limit is None else 1024,
            "within_limit": within_limit}
    if node_failure:
        sdk_receipt["recovery"] = {"prelaunch_host_terminal": {}} if prelaunch else {}
    value = {"scheduler_state": "Error", "sdk_receipt": sdk_receipt,
             "accounting": {"accounted_seconds": 3600.0}}
    if node_failure:
        value["receipt_kind"] = slurm_node_failure.RECEIPT_KIND
    return value


def accepted_node_failure(job):
    """Replace only census revalidation; everything above it is real."""
    return (job["scheduler_resource_receipt"].get("receipt_kind") == slurm_node_failure.RECEIPT_KIND
            and job["state"] == "Error" and job["returncode"] not in (None, 0)
            and job["scheduler_resource_receipt_sha256"] == canonical_hash(job["scheduler_resource_receipt"]))


class Harness:
    """Build a real ``SlurmCommandRunner`` whose I/O boundaries are in memory."""

    def __init__(self, resource, *, memory_bytes_per_node=MEMORY, remote=True):
        self.resource = resource
        self.state = {}
        self.collected = []
        runner = object.__new__(SlurmCommandRunner)
        runner.options = SimpleNamespace(
            memory_bytes_per_node=memory_bytes_per_node, terminal_observation_seconds=60,
            cancellation_grace_seconds=60, resource_observation_protocol=None)
        runner.options_fingerprint = FINGERPRINT
        runner.hardware_contract = {"cpu_count": 8}
        runner.remote_namespace = object() if remote else None
        runner._wall_time = lambda: 1000.0
        runner._transfer_state = self.transfer_state
        runner._row = lambda connection, request_id: dict(self.row)
        runner._resource_receipt = self.resource_receipt
        runner._observe_host_deadline = self.observe_host_deadline
        runner._collect_staged_outputs = self.collect
        runner._attestation_digest = lambda row, *, required, **kwargs: "6" * 64
        runner._update_row = self.update_row
        runner._require_within_resource_bound = lambda row: None
        runner._bounded_logs = lambda *args, **kwargs: "log tail"
        runner._trusted_command_accounting = self.accounting
        runner._retryable_nonallocation = lambda row: False
        self.runner = runner
        self.row = {
            "request_id": REQUEST, "sdk_job_id": SDK_JOB, "contract_digest": CONTRACT,
            "capability_digest": CAPABILITY, "logical_attempt_id": ATTEMPT, "state": "Running",
            "returncode": None, "timed_out": 0, "terminal_at_epoch": None, "time_limit_seconds": 14400.0,
            "resource_receipt_json": None, "resource_receipt_digest": None, "attestation_digest": None,
            "gpu_count": 1, "num_nodes": 1, "created_at_epoch": 10.0, "deadline_epoch": 20000.0,
            "max_output_bytes": 4096, "backend_job_id": None,
        }

    def transfer_state(self, connection, key, payload=None, *, kind="staged-transfer"):
        existing = self.state.get((kind, key))
        if existing is not None:
            if payload is not None and existing != json.loads(json.dumps(payload)):
                raise AssertionError("refusing overwrite")
            return existing
        if payload is not None:
            self.state[(kind, key)] = json.loads(json.dumps(payload))
        return payload

    def resource_receipt(self, connection, sdk, row, state, *, deadline_epoch_seconds):
        encoded = json.dumps(self.resource, sort_keys=True)
        return encoded, canonical_hash(self.resource)

    def observe_host_deadline(self, connection, sdk, row, *, state, deadline, resource_json):
        if self.state.get(("host-terminal", row["request_id"])) is None:
            return False
        return SlurmCommandRunner._host_deadline(self.runner, connection, row, state=state,
                                                 resource_json=resource_json)

    def collect(self, connection, sdk, row, *, deadline, terminal_status):
        self.collected.append(terminal_status)
        return {"slurm_job_id": SLURM_JOB}

    def update_row(self, connection, request_id, **fields):
        self.row.update({key: (int(value) if key == "timed_out" else value) for key, value in fields.items()})
        return dict(self.row)

    def accounting(self, row):
        evidence = {"request_identity": row["request_id"], "sdk_job_id": row["sdk_job_id"],
                    "resource_receipt_hash": row["resource_receipt_digest"]}
        return ResourceProfile(), {}, evidence

    def consent(self, *, training=None):
        policy = {"version": 1, "max_evaluation_retries": 1, "reason": "operator approved"}
        if training is not None:
            policy["max_training_continuations"] = training
        self.configure(policy)

    def configure(self, policy):
        """Run the real operator consent path against the in-memory ledger."""
        connection = SimpleNamespace(close=lambda: None)
        self.runner._connect = lambda: connection
        original = self.runner.options
        self.runner.options = SimpleNamespace(**vars(original), accounting_module=slurm_node_failure.source)
        try:
            slurm_node_failure.configure(self.runner, policy)
        finally:
            self.runner.options = original

    def mark_training(self):
        self.state[("training-dispatch-authority", REQUEST)] = {
            "version": 1, "logical_attempt_id": ATTEMPT, "request_identity": REQUEST}

    def mark_evaluation(self):
        self.state[("evaluation-dispatch-authority", REQUEST)] = {"version": 1}

    def terminal(self, state="Error"):
        return SlurmCommandRunner._terminal_result(self.runner, None, object(), REQUEST, state)
