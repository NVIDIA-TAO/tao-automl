# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Root (maintenance) cancellation of an allocated job is a scheduler interruption."""
import json

import pytest

from tao_automl.discovery import slurm_admin_cancellation as admin
from tao_automl.discovery import slurm_interrupted_artifacts as artifacts
from tao_automl.discovery.hpo_bridge import CommandRunResult
from tao_automl.discovery.recovery import TerminalInterruptionError
from tao_automl.discovery.schema import _freeze, canonical_hash


def receipt(state="CANCELLED by 0", *, elapsed="9807", outcome="allocated", cause="Canceled"):
    records = [
        {"JobIDRaw": "38661474", "State": state, "ElapsedRaw": elapsed},
        {"JobIDRaw": "38661474.batch", "State": "CANCELLED", "ElapsedRaw": elapsed},
        {"JobIDRaw": "38661474.extern", "State": "COMPLETED", "ElapsedRaw": elapsed},
        {"JobIDRaw": "38661474.0", "State": "CANCELLED", "ElapsedRaw": elapsed},
    ]
    return {"receipt_kind": "k", "scheduler_state": cause, "accounting": {},
            "sdk_receipt": {"slurm_job_id": "38661474", "allocation_outcome": outcome,
                            "terminal_cause": cause, "complete_step_inventory": True,
                            "execution_observed": True, "raw": {"fields": [], "records": records}}}


def test_root_cancellation_of_allocated_job_is_administrative():
    assert admin.from_receipt(receipt(), cancel_attempts=0)


@pytest.mark.parametrize("value,attempts", [
    (receipt("CANCELLED by 41852"), 0),            # the campaign account's own cancel
    (receipt("CANCELLED"), 0),
    (receipt(), 1),                                # controller requested a cancel
    (receipt(), None),
    (receipt(elapsed="0"), 0),                     # never ran
    (receipt(outcome="never_allocated"), 0),
    (receipt("TIMEOUT", cause="Timeout"), 0),
])
def test_other_cancellations_are_not_administrative(value, attempts):
    assert not admin.from_receipt(value, cancel_attempts=attempts)


def test_row_and_job_views_agree():
    value = receipt()
    row = {"state": "Canceled", "resource_receipt_json": json.dumps(value), "cancel_attempts": 0}
    assert admin.from_row(row)
    assert not admin.from_row({**row, "state": "Error"})
    job = {"state": "Canceled", "returncode": 130, "cancel_attempts": 0,
           "scheduler_resource_receipt": value, "scheduler_resource_receipt_sha256": canonical_hash(value)}
    assert admin.from_job(job)
    assert not admin.from_job({**job, "scheduler_resource_receipt_sha256": "0" * 64})
    assert not admin.from_job({**job, "returncode": 0})


def result(**evidence):
    return CommandRunResult(returncode=130, execution_evidence={"resource_receipt_hash": "a" * 64, **evidence})


def test_terminal_interruption_accepts_authenticated_administrative_cancellation():
    error = TerminalInterruptionError("x", scheduler_state="Canceled", logical_attempt_id="attempt", result=result(
        interruption_kind=admin.KIND, administrative_cancellation_receipt_sha256="a" * 64))
    assert error.interruption_kind == admin.KIND


@pytest.mark.parametrize("evidence", [
    {},
    {"interruption_kind": admin.KIND},
    {"interruption_kind": admin.KIND, "administrative_cancellation_receipt_sha256": "b" * 64},
])
def test_terminal_interruption_refuses_plain_cancellation(evidence):
    with pytest.raises(ValueError):
        TerminalInterruptionError("x", scheduler_state="Canceled", logical_attempt_id="attempt",
                                  result=result(**evidence))


def test_bootstrap_leftovers_accepted_after_administrative_cancellation():
    value = receipt()
    row = {"state": "Canceled", "resource_receipt_json": json.dumps(value), "cancel_attempts": 0}
    assert artifacts._scheduler_interrupted(None, row, value)
    assert not artifacts._scheduler_interrupted(None, {**row, "cancel_attempts": 1}, value)


def test_frozen_reconciliation_job_is_classified():
    """Controller reconciliation hands over frozen mappings and tuples, not lists."""
    value = receipt()
    job = _freeze({"state": "Canceled", "returncode": 130, "cancel_attempts": 0,
                   "scheduler_resource_receipt": value,
                   "scheduler_resource_receipt_sha256": canonical_hash(value)})
    assert isinstance(job["scheduler_resource_receipt"]["sdk_receipt"]["raw"]["records"], tuple)
    assert admin.from_job(job)
