# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Controller requeue transport accepts the supervisor's unlimited hosting policy."""
import json
import math
import os
import sqlite3
import stat

import pytest

from tao_automl.discovery import slurm_controller_requeue as transport

BINDING = "a" * 64


def request(tmp_path, deadline):
    return {"version": 1, "job_id": "123", "restart_count": 4, "state_directory": str(tmp_path),
            "supervisor_binding": BINDING, "deadline_epoch": deadline}


@pytest.mark.parametrize("deadline", [None, 1.0e12, 5])
def test_unlimited_or_finite_deadline_is_valid(tmp_path, deadline):
    assert transport.validate_request(request(tmp_path, deadline))["deadline_epoch"] == deadline


@pytest.mark.parametrize("deadline", [math.inf, math.nan, "1", True])
def test_nonfinite_or_untyped_deadline_is_refused(tmp_path, deadline):
    with pytest.raises(transport.RequeueRefused):
        transport.validate_request(request(tmp_path, deadline))


def supervisor(tmp_path):
    os.chmod(tmp_path, 0o700)
    database = tmp_path / "supervisor.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE state(id INTEGER PRIMARY KEY, binding, restarts, phase, ready_at, returncode)")
        connection.execute("CREATE TABLE events(sequence INTEGER PRIMARY KEY, at, event, payload)")
        connection.execute("INSERT INTO state VALUES(1,?,7,'waiting',0,NULL)", (BINDING,))
        connection.execute("INSERT INTO events(at,event,payload) VALUES(0,'controller_requeue_requested',?)",
                           (json.dumps({"slurm_job_id": "123", "slurm_restart_count": 4}),))
    os.chmod(database, 0o600)


def fake_scontrol(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    script = bin_dir / "scontrol"
    script.write_text(
        "#!/bin/sh\n"
        "echo \"$*\" >> " + str(calls) + "\n"
        "if [ \"$1\" = show ]; then echo \"JobId=123 UserId=me(" + str(os.getuid()) + ") "
        "Restarts=4 JobState=RUNNING\"; fi\n")
    script.chmod(stat.S_IRWXU)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    return calls


def test_unlimited_deadline_requeues_waiting_controller(tmp_path, monkeypatch):
    state = tmp_path / "state"
    state.mkdir()
    supervisor(state)
    calls = fake_scontrol(tmp_path, monkeypatch)
    result = transport.request_native(request(state, None))
    assert result["status"] == "accepted" and result["native_mutations"] == 1
    assert "requeue 123" in calls.read_text()
    # A revisit is answered from the durable receipt without another mutation.
    again = transport.request_native(request(state, None))
    assert again["status"] == "accepted" and again["native_mutations"] == 0
    assert calls.read_text().count("requeue 123") == 1


def test_expired_finite_deadline_is_still_refused(tmp_path, monkeypatch):
    state = tmp_path / "state"
    state.mkdir()
    supervisor(state)
    calls = fake_scontrol(tmp_path, monkeypatch)
    with pytest.raises(transport.RequeueRefused, match="deadline exhausted"):
        transport.request_native(request(state, 1.0))
    assert "requeue" not in calls.read_text()
