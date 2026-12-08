# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An evaluation-only execution successor terminates under its own identity.

The controller (and every store reader) names that terminal record
``final@execution-revision-<revision>`` so it never overwrites the
predecessor's ``final`` report, but the operational-artifact write gate only
accepted ``final``: the first such successor to finish its scientific work
crashed right after sealing selection. The gate now accepts exactly the
current workflow's terminal identity and nothing else.
"""
from types import SimpleNamespace

import pytest

from tao_automl.discovery import execution_revision as er
from tao_automl.discovery import execution_revision_store as ers
from tao_automl.discovery.store import DiscoveryStore, StoreError

PROBLEM = "problem"
REVISION = "5c" * 32
SUMMARY = {"problem_id": PROBLEM}


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(DiscoveryStore, "_verified_problem", classmethod(lambda cls, c, p: None))
    store = DiscoveryStore(tmp_path / "discovery.sqlite3")
    with store._connection() as c:  # the problem payload itself is out of scope here
        c.execute("INSERT INTO problems(problem_id,fingerprint,payload_json,created_at) VALUES (?,?,?,?)",
                  (PROBLEM, "f" * 64, "{}", "2026-11-20T00:00:00Z"))
    return store


def revision(monkeypatch, *, evaluation_only):
    repair = SimpleNamespace(evaluation_only=evaluation_only)
    monkeypatch.setattr(ers, "load", lambda store, problem_id, connection=None: {
        "revision": REVISION, "policy": {"repair": evaluation_only}})
    monkeypatch.setattr(er.ExecutionRevisionPolicy, "from_dict",
                        classmethod(lambda cls, raw: SimpleNamespace(repair=repair)))


def kept(store):
    with store._connection() as c:
        return [r[0] for r in c.execute("SELECT artifact_id FROM artifacts WHERE artifact_kind='termination'")]


def test_evaluation_only_successor_terminates_under_its_revision_identity(store, monkeypatch):
    revision(monkeypatch, evaluation_only=True)
    identity = "final@execution-revision-" + REVISION
    assert store.put_operational_artifact(PROBLEM, "termination", identity, SUMMARY)
    assert not store.put_operational_artifact(PROBLEM, "termination", identity, SUMMARY)  # idempotent
    assert kept(store) == [identity]


@pytest.mark.parametrize("identity", ["final", "final@execution-revision-" + "0" * 64, "other", "final@"])
def test_evaluation_only_successor_cannot_use_another_identity(store, monkeypatch, identity):
    revision(monkeypatch, evaluation_only=True)
    with pytest.raises(StoreError):
        store.put_operational_artifact(PROBLEM, "termination", identity, SUMMARY)
    assert kept(store) == []


@pytest.mark.parametrize("evaluation_only", [None, False])
def test_other_workflows_still_terminate_only_under_final(store, monkeypatch, evaluation_only):
    if evaluation_only is None:
        monkeypatch.setattr(ers, "load", lambda store, problem_id, connection=None: None)
    else:
        revision(monkeypatch, evaluation_only=False)
    with pytest.raises(StoreError):
        store.put_operational_artifact(PROBLEM, "termination", "final@execution-revision-" + REVISION, SUMMARY)
    assert store.put_operational_artifact(PROBLEM, "termination", "final", SUMMARY)
    assert kept(store) == ["final"]


def test_budget_exhaustion_still_requires_final(store):
    with pytest.raises(StoreError):
        store.put_operational_artifact(PROBLEM, "budget_exhaustion", "final@execution-revision-" + REVISION, {})
