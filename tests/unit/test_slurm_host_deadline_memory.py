# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A host deadline stays resumable unless memory use is proven over the limit."""
import json

import pytest

from tao_automl.discovery import slurm_host_deadline
from tao_automl.discovery.recovery import TerminalInterruptionError
from tao_automl.discovery.schema import canonical_hash

from slurm_terminal_harness import Harness, REQUEST, CONTRACT, CAPABILITY, SDK_JOB, host_terminal, receipt


def deadline_harness(within_limit, **kwargs):
    harness = Harness(receipt(within_limit=within_limit), **kwargs)
    harness.state[("host-terminal", REQUEST)] = host_terminal()
    return harness


@pytest.mark.parametrize("within_limit", [True, None])
def test_authenticated_host_deadline_resumes_unless_memory_violated(within_limit):
    harness = deadline_harness(within_limit)
    with pytest.raises(TerminalInterruptionError) as raised:
        harness.terminal()
    error = raised.value
    assert error.interruption_kind == "HostDeadline"
    assert error.result.returncode == 124
    assert error.result.execution_evidence["host_terminal_receipt_hash"] == host_terminal()["receipt_sha256"]
    assert harness.row["timed_out"] == 1 and harness.row["returncode"] == 124
    assert harness.collected == ["Error"]


def test_proven_memory_violation_keeps_host_deadline_terminal():
    harness = deadline_harness(False)
    result = harness.terminal()
    assert result.returncode == 1
    assert "interruption_kind" not in result.execution_evidence
    assert harness.row["timed_out"] == 0
    assert harness.collected == []


def test_missing_memory_observation_under_enforced_limit_is_refused():
    harness = Harness(receipt(memory=False))
    harness.state[("host-terminal", REQUEST)] = host_terminal()
    row = {**harness.row, "resource_receipt_json": None}
    assert harness.runner._host_deadline(
        None, row, state="Error", resource_json=json.dumps(receipt(memory=False))) is False


def test_unenforced_memory_ignores_memory_observation():
    harness = deadline_harness(False, memory_bytes_per_node=None)
    with pytest.raises(TerminalInterruptionError):
        harness.terminal()


def test_successful_exit_with_unobservable_memory_is_still_refused():
    harness = Harness(receipt(within_limit=None))
    assert harness.runner._memory_returncode(0, json.dumps(receipt(within_limit=None))) == 1
    assert harness.runner._memory_returncode(124, json.dumps(receipt(within_limit=None))) == 124


def reconciled_job(within_limit, *, memory=True):
    scheduler = receipt(within_limit=within_limit, memory=memory)
    return {
        "host_terminal": host_terminal(), "scheduler_resource_receipt": scheduler,
        "scheduler_resource_receipt_sha256": canonical_hash(scheduler), "request_identity": REQUEST,
        "sdk_job_id": SDK_JOB, "contract_sha256": CONTRACT, "sdk_capability_sha256": CAPABILITY,
        "state": "Error", "timed_out": True, "returncode": 124, "remote_attestation_sha256": "6" * 64,
    }


@pytest.mark.parametrize("within_limit,expected", [(True, True), (None, True), (False, False)])
def test_reconciliation_classifies_memory_consistently(within_limit, expected):
    assert slurm_host_deadline.from_job(reconciled_job(within_limit)) is expected


def test_reconciliation_without_memory_enforcement_is_unchanged():
    assert slurm_host_deadline.from_job(reconciled_job(None, memory=False)) is True
