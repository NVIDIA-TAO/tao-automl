# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Retained bootstrap leftovers are accepted only after a scheduler-owned interruption."""
from types import SimpleNamespace

import pytest

from tao_automl.discovery import slurm_interrupted_artifacts as artifacts
from tao_automl.discovery import slurm_node_failure


def runner():
    return SimpleNamespace(_node_failure_job=lambda row: {"row": row})


@pytest.mark.parametrize("state", ["Timeout", "Preempted"])
def test_walltime_and_preemption_are_interruptions(state):
    assert artifacts._scheduler_interrupted(runner(), {"state": "Error"}, {"scheduler_state": state})


def test_authenticated_allocated_node_failure_is_an_interruption(monkeypatch):
    seen = []
    monkeypatch.setattr(slurm_node_failure, "training_from_job", lambda job: seen.append(job) or True)
    row = {"state": "Error"}
    assert artifacts._scheduler_interrupted(runner(), row, {"scheduler_state": "Error"})
    assert seen == [{"row": row}]


def test_plain_application_error_is_not_an_interruption(monkeypatch):
    monkeypatch.setattr(slurm_node_failure, "training_from_job", lambda job: False)
    assert not artifacts._scheduler_interrupted(runner(), {"state": "Error"}, {"scheduler_state": "Error"})


@pytest.mark.parametrize("scheduler_state,row_state", [
    ("Complete", "Complete"), ("Canceled", "Canceled"), ("Error", "Complete")])
def test_other_terminal_states_are_not_interruptions(monkeypatch, scheduler_state, row_state):
    monkeypatch.setattr(slurm_node_failure, "training_from_job", lambda job: True)
    assert not artifacts._scheduler_interrupted(
        runner(), {"state": row_state, "cancel_attempts": 0}, {"scheduler_state": scheduler_state})


def test_validation_refuses_a_non_interrupted_allocation_before_reading_files(monkeypatch):
    monkeypatch.setattr(slurm_node_failure, "training_from_job", lambda job: False)
    row = {"state": "Error", "request_id": "a" * 64,
           "resource_receipt_json": '{"scheduler_state": "Error", "sdk_receipt": {}}'}
    fake = SimpleNamespace(_verify_row=lambda row: None, _trusted_command_accounting=lambda row: None,
                           _node_failure_job=lambda row: {}, options=SimpleNamespace(num_nodes=1))
    with pytest.raises(ValueError, match="complete interrupted allocation evidence"):
        artifacts.validate_retained_bootstrap(
            fake, -1, ".allocation-" + "a" * 24, row, {"protocol": artifacts.PROTOCOL}, "1", [{}])
