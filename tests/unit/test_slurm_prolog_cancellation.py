# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A node prolog failure cancels the job as root before any step: startup node failure.

The pinned SDK census accepts only one or four writers, so the three-writer
``CANCELLED by 0`` census of a prolog failure was never authenticated and the
controller re-observed it forever. The controller-owned node-failure census now
classifies it as a pre-launch failure; the full census is validated for real.
"""
import calendar
import copy

import pytest

from tao_automl.discovery import slurm_node_failure as nf
from tao_automl.discovery.execution import ExecutionBackendError

POLICY = {"version": 1, "max_evaluation_retries": 1, "reason": "operator approved"}
JOB = "38720735"
SDK = "7672ac49-a12d-56dd-9e03-939e901ab916"
NAME = "tao-job-" + SDK
CPUS, GPUS = 64, 8


def epoch(value):
    return calendar.timegm(__import__("time").strptime(value, "%Y-%m-%dT%H:%M:%S"))


def record(suffix, state, *, user="u", partition="batch", tres="cpu=64,gres/gpu=8"):
    return {"JobIDRaw": JOB + suffix, "JobName": NAME if not suffix else suffix[1:], "User": user,
            "Account": "acct", "Partition": partition, "State": state, "ExitCode": "0:0",
            "ElapsedRaw": "8", "AllocTRES": tres, "Start": "2026-11-18T17:37:27",
            "End": "2026-11-18T17:37:35", "Submit": "2026-11-18T17:37:20", "DBIndex": "991",
            "NNodes": "1", "MaxRSS": "", "MaxVMSize": "", "AllocCPUS": str(CPUS) if not suffix else "0",
            "NodeList": "batch-block7-03736"}


def records(root="CANCELLED by 0"):
    return [record("", root),
            record(".batch", "CANCELLED", user="", partition="", tres="cpu=64,mem=1G"),
            record(".extern", "CANCELLED", user="", partition="", tres="cpu=64,mem=1G")]


ROW = {"sdk_job_id": SDK, "request_id": "1" * 64, "contract_digest": "2" * 64,
       "capability_digest": "3" * 64, "cancel_attempts": 0}
CREATED = epoch("2026-11-18T17:37:10")
DEADLINE = CREATED + 14400.0


def assemble(rows=None, *, administrative=True):
    end = epoch("2026-11-18T17:37:35")
    return nf._assemble(
        records() if rows is None else rows,
        identity={"slurm_job_id": JOB, "job_name": NAME, "account": "acct", "partition": "batch"},
        user="u", backend="backend", auth={"gpu_count": GPUS, "cpu_count": CPUS,
                                           "accounting_profile": nf.source.PROFILE},
        submitted_window={"started_at_epoch_seconds": CREATED, "deadline_epoch_seconds": DEADLINE},
        row=ROW, consent={"policy": POLICY, "options_fingerprint": "f" * 64},
        observations=[{"job_name": NAME, "observed_epoch": end + 5, "returncode": 0, "stdout": ""},
                      {"job_name": NAME, "observed_epoch": end + 9, "returncode": 0, "stdout": ""}],
        prelaunch_administrative=nf.administrative_prelaunch(JOB) if administrative else None)


def validate(raw):
    return nf.validate_receipt(raw, sdk_job_id=SDK, cpu_count=CPUS, gpu_count=GPUS,
                               created_at_epoch=CREATED, deadline_epoch=DEADLINE)


def test_prolog_cancellation_is_an_authenticated_prelaunch_node_failure():
    raw = assemble()
    assert raw["terminal_cause"] == "Error"
    assert raw["expected_step_ids"] == [JOB + ".batch", JOB + ".extern"]
    assert nf.ADMIN_PRELAUNCH in raw["recovery"] and nf.HOST_PRELAUNCH not in raw["recovery"]
    assert validate(raw) == 8.0  # the whole charged allocation is still accounted
    assert nf._prelaunch_kind(raw["recovery"]) == nf.ADMIN_PRELAUNCH


def test_without_administrative_evidence_a_root_cancel_is_not_a_node_failure():
    assert assemble(administrative=False) is None


@pytest.mark.parametrize("mutate", [
    lambda raw: raw["raw"]["records"][0].update(State="CANCELLED by 41852"),  # campaign's own cancel
    lambda raw: raw["raw"]["records"][0].update(State="CANCELLED"),
    lambda raw: raw["raw"]["records"].append(dict(raw["raw"]["records"][1], JobIDRaw=JOB + ".0")),
    lambda raw: raw["recovery"][nf.ADMIN_PRELAUNCH].update(app_step_absent=False),
    lambda raw: raw["recovery"][nf.ADMIN_PRELAUNCH].update(slurm_job_id="1"),
    lambda raw: raw["recovery"].update({nf.HOST_PRELAUNCH: {}}),
    lambda raw: raw.update(terminal_cause="Canceled"),
])
def test_altered_prolog_census_is_refused(mutate):
    raw = copy.deepcopy(assemble())
    mutate(raw)
    with pytest.raises(ExecutionBackendError):
        validate(raw)


def test_node_failure_census_is_unchanged():
    rows = records(root="NODE_FAIL")
    rows.append(dict(rows[1], JobIDRaw=JOB + ".0", JobName="python"))
    raw = assemble(rows, administrative=False)
    assert raw["expected_step_ids"] == [JOB + ".batch", JOB + ".extern", JOB + ".0"]
    assert nf._prelaunch_kind(raw["recovery"]) is None
    assert validate(raw) == 8.0


def test_classifiers_route_prolog_cancellation_to_startup(monkeypatch):
    monkeypatch.setattr(nf, "from_job", lambda job: True)
    job = {"scheduler_resource_receipt": {"sdk_receipt": {"recovery": {nf.ADMIN_PRELAUNCH: {}}}}}
    assert nf.startup_from_job(job) and not nf.training_from_job(job)
