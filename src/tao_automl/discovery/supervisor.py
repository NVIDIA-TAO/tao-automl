# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded durable hosting for the public Discovery CLI, never another brain.

Dedicated never-submitted/never-allocated, known-job observation, authenticated terminal-interruption
and completed-training continuation exit statuses trigger bounded automatic recovery. Optional
SLURM wall-time rollover stops the local controller before its allocation ends,
then resumes through the public CLI's existing scheduler reconciliation.
Ordinary errors (including ambiguous launches) stop for reconciliation. The
original CLI arguments, request deadlines, budget and optimizer stores survive.
No LLM-generated shell or executable is accepted. An operator may select an
installed Python hosting module (for credential-safe site entry points).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sqlite3
import subprocess
import sys
import time

from tao_automl.discovery.recovery import DEFERRED_SUBMISSION_EXIT_CODE, DEFERRED_EVALUATION_EXIT_CODE


def _stop_controller(child):
    """Stop an owned local process group, never cancel independent worker jobs."""
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    # A hosting module can have local descendants even after its leader exits.
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait(timeout=10)


@contextmanager
def _controller_process(arguments):
    """Own a child session and terminate it before closing process resources."""
    with subprocess.Popen(arguments, start_new_session=True) as child:
        try:
            yield child
        finally:
            if child.poll() is None:
                _stop_controller(child)


def _request_requeue(job_id):
    """Bound the scheduler client and its descendants; a timeout is ambiguous."""
    with _controller_process(["scontrol", "requeue", job_id]) as command:
        try:
            # Leave room for an operator proxy's shorter transport deadline and
            # cleanup. Killing only the proxy can otherwise orphan its SSH child.
            return command.wait(timeout=45)
        except subprocess.TimeoutExpired:
            _stop_controller(command)
            return None
        except BaseException:
            _stop_controller(command)
            raise


def supervise(arguments, *, state_directory, max_restarts, backoff_seconds,
              deadline_epoch=None, slurm_requeue=False, controller_module="tao_automl.cli",
              rollover_margin_seconds=0):
    """Run/resume the same public controller with persistent retry capacity."""
    if (not arguments or arguments[0] not in {"run", "resume"}
            or "--execute" not in arguments or "--workspace" not in arguments):
        raise ValueError("supervisor requires public run/resume --execute --workspace arguments")
    # Capacity is an explicit operator policy, not a fixed small-campaign
    # heuristic. Keep it finite and representable by the durable SQLite counter;
    # An optional absolute deadline bounds hosting time; ``None`` (the
    # default) hosts the campaign until it completes or exhausts its retries.
    if (
        type(max_restarts) is not int
        or not 0 <= max_restarts <= (2**63 - 1)
    ):
        raise ValueError("finite supervisor retry, backoff and deadline bounds required")
    if (
        not math.isfinite(backoff_seconds)
        or not 0 <= backoff_seconds <= 3600
    ):
        raise ValueError("finite supervisor retry, backoff and deadline bounds required")
    if (
        (deadline_epoch is not None and not math.isfinite(deadline_epoch))
    ):
        raise ValueError("finite supervisor retry, backoff and deadline bounds required")
    policy_deadline = deadline_epoch
    unlimited = deadline_epoch is None
    if unlimited:
        deadline_epoch = math.inf
    if re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", controller_module) is None:
        raise ValueError("operator controller module must be an importable dotted name")
    if (not math.isfinite(rollover_margin_seconds) or
            (rollover_margin_seconds != 0 and not 60 <= rollover_margin_seconds <= 3600)):
        raise ValueError("rollover margin must be zero (disabled) or 60..3600 seconds")
    allocation_end = None
    if rollover_margin_seconds:
        if not slurm_requeue:
            raise ValueError("wall-time rollover requires --slurm-requeue")
        if re.fullmatch(r"[1-9][0-9]*", os.environ.get("SLURM_JOB_ID", "")) is None:
            raise ValueError("wall-time rollover requires a numeric SLURM_JOB_ID")
        if re.fullmatch(r"[0-9]+", os.environ.get("SLURM_RESTART_COUNT", "0")) is None:
            raise ValueError("invalid SLURM_RESTART_COUNT")
        raw_end = os.environ.get("SLURM_JOB_END_TIME", "")
        if re.fullmatch(r"[1-9][0-9]*", raw_end) is None:
            raise ValueError("wall-time rollover requires SLURM_JOB_END_TIME from the scheduler")
        allocation_end = int(raw_end)
        if allocation_end <= time.time():
            raise ValueError("controller allocation has already expired")
    from tao_automl.discovery.secure_io import ensure_directory_nofollow
    root = Path(state_directory).absolute()
    ensure_directory_nofollow(root)
    lock = os.open(root / "supervisor.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    connection = None
    child = None
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "supervisor.sqlite3"
        if path.is_symlink():
            raise ValueError("supervisor state must not be a symlink")
        connection = sqlite3.connect(path)
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("CREATE TABLE IF NOT EXISTS state (id INTEGER PRIMARY KEY CHECK(id=1), "
                           "binding TEXT NOT NULL, restarts INTEGER NOT NULL, phase TEXT NOT NULL, "
                           "ready_at REAL NOT NULL, returncode INTEGER)")
        connection.execute("CREATE TABLE IF NOT EXISTS events (sequence INTEGER PRIMARY KEY, "
                           "at REAL NOT NULL, event TEXT NOT NULL, payload TEXT NOT NULL)")
        canonical_arguments = ["resume", *arguments[1:]]
        canonical_arguments = [value for value in canonical_arguments if value != "--recover-submissions"]
        policy = {
            "arguments": canonical_arguments, "max_restarts": max_restarts,
            "backoff_seconds": backoff_seconds, "deadline_epoch": policy_deadline,
            "slurm_requeue": slurm_requeue,
            "controller_module": controller_module,
        }
        # Preserve the binding of existing deployments with rollover disabled.
        if rollover_margin_seconds:
            policy["rollover_margin_seconds"] = rollover_margin_seconds
        binding = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()
        connection.execute("INSERT OR IGNORE INTO state VALUES (1, ?, 0, 'new', 0, NULL)", (binding,))
        connection.commit()

        def event(kind, payload):
            connection.execute("INSERT INTO events(at,event,payload) VALUES (?,?,?)",
                               (time.time(), kind, json.dumps(payload, sort_keys=True)))
            connection.commit()

        while True:
            saved = connection.execute("SELECT binding,restarts,phase,ready_at,returncode FROM state").fetchone()
            if saved[0] != binding:
                raise ValueError("supervisor arguments or recovery envelope changed")
            _, restarts, phase, ready_at, returncode = saved
            if phase == "complete":
                return int(returncode)
            if phase == "stopped":
                return int(returncode)
            if time.time() >= deadline_epoch:
                event("deadline_exhausted", {"restarts": restarts})
                connection.execute("UPDATE state SET phase='stopped',returncode=2")
                connection.commit()
                return 2
            if phase in {"running", "quiescing"}:
                # An unclean host death is not proof of no submission. Do not
                # automatically start another controller/child in this case.
                raise RuntimeError("supervisor interrupted while running; reconcile controller ownership before recovery")
            if rollover_margin_seconds and phase == "waiting":
                previous = connection.execute(
                    "SELECT payload FROM events WHERE event='controller_requeue_requested' "
                    "ORDER BY sequence DESC LIMIT 1").fetchone()
                if previous is not None:
                    incarnation = json.loads(previous[0])
                    if (incarnation["slurm_job_id"] != os.environ["SLURM_JOB_ID"] or
                            int(os.environ.get("SLURM_RESTART_COUNT", "0")) <=
                            incarnation["slurm_restart_count"]):
                        raise RuntimeError("waiting for the scheduler to start the next controller incarnation")
            while time.time() < ready_at:
                time.sleep(min(1.0, ready_at - time.time(), max(0.0, deadline_epoch - time.time())))
                if time.time() >= deadline_epoch:
                    break
            if time.time() >= deadline_epoch:
                continue
            child_arguments = list(arguments) if phase == "new" else [*canonical_arguments, "--recover-submissions"]
            connection.execute("UPDATE state SET phase='running'")
            connection.commit()
            # Lifecycle spans durable state updates and process-group cleanup below.
            with _controller_process(
                [sys.executable, "-m", controller_module, *child_arguments],
            ) as child:
                event("controller_started", {"pid": child.pid, "restart": restarts,
                                             "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                                             "slurm_restart_count": os.environ.get("SLURM_RESTART_COUNT", "0")})
                # Keep one absolute hosting envelope across all requeues. Worker
                # allocations retain their own independent original deadlines;
                # stopping this process is not evidence that a worker terminated.
                rollover_at = allocation_end - rollover_margin_seconds if allocation_end is not None else deadline_epoch
                rolled_over = False
                stop_at = min(deadline_epoch, rollover_at)
                try:
                    code = child.wait(timeout=None if math.isinf(stop_at)
                                      else max(0.001, stop_at - time.time()))
                except subprocess.TimeoutExpired:
                    connection.execute("UPDATE state SET phase='quiescing'")
                    event("controller_quiescing", {"pid": child.pid, "allocation_end": allocation_end})
                    _stop_controller(child)
                    if (not unlimited and deadline_epoch <= rollover_at) or time.time() >= deadline_epoch:
                        event("hosting_deadline_exhausted", {"pid": child.pid})
                        connection.execute("UPDATE state SET phase='stopped',returncode=2")
                        connection.commit()
                        return 2
                    event("allocation_rollover", {"pid": child.pid, "allocation_end": allocation_end,
                                                  "margin_seconds": rollover_margin_seconds,
                                                  "worker_jobs_cancelled": False})
                    rolled_over = True
                    # This is a hosting interruption, not a scientific failure or
                    # proof that any worker was never submitted. Public resume must
                    # reconcile the original durable requests and brain journal.
                    code = DEFERRED_SUBMISSION_EXIT_CODE
                event("controller_exited", {"pid": child.pid, "returncode": code})
                retryable_codes = {DEFERRED_SUBMISSION_EXIT_CODE, DEFERRED_EVALUATION_EXIT_CODE}
                if code not in retryable_codes or restarts >= max_restarts:
                    if code in retryable_codes:
                        event("retry_limit_exhausted", {"restarts": restarts})
                        code = 2
                    connection.execute("UPDATE state SET phase=?,returncode=?",
                                       ("complete" if code == 0 else "stopped", code))
                    connection.commit()
                    return code
                ready_at = time.time() + backoff_seconds
                connection.execute("UPDATE state SET phase='waiting',restarts=?,ready_at=?",
                                   (restarts + 1, ready_at))
                event("retry_reserved", {"restart": restarts + 1, "ready_at": ready_at})
                if slurm_requeue:
                    if (not rolled_over and allocation_end is not None
                            and ready_at + 60 < min(deadline_epoch, rollover_at)):
                        # A known retryable CLI exit need not discard a healthy
                        # hosting allocation. The child is terminal; public resume
                        # still reconciles original worker requests after backoff.
                        _stop_controller(child)
                        event("controller_retry_local", {
                            "restart": restarts + 1, "ready_at": ready_at,
                            "allocation_end": allocation_end,
                            "slurm_job_id": os.environ["SLURM_JOB_ID"]})
                        continue
                    job_id = os.environ.get("SLURM_JOB_ID", "")
                    if re.fullmatch(r"[1-9][0-9]*", job_id) is None:
                        raise ValueError("SLURM requeue requires a numeric controller SLURM_JOB_ID")
                    event("controller_requeue_requested", {
                        "slurm_job_id": job_id,
                        "slurm_restart_count": int(os.environ.get("SLURM_RESTART_COUNT", "0"))})
                    requeue_code = _request_requeue(job_id)
                    if requeue_code != 0:
                        # An absent acknowledgement does not prove that requeue
                        # failed. Keep the incarnation fence and durable waiting
                        # state; never start another local child or submit a new
                        # job on the assumption that the request was not received.
                        event("controller_requeue_acknowledgement_unknown", {
                            "slurm_job_id": job_id, "returncode": requeue_code,
                            "slurm_restart_count": int(os.environ.get("SLURM_RESTART_COUNT", "0"))})
                        print("retryable: controller requeue acknowledgement unavailable; "
                              "reconcile this same scheduler job and retained waiting state",
                              file=sys.stderr)
                        return DEFERRED_SUBMISSION_EXIT_CODE
                    # The scheduler restarts this same sbatch script; do not also
                    # start a local child after a successful requeue request.
                    return 0
    finally:
        try:
            # A keyboard interrupt or local hosting exception must not orphan
            # the new process group. Keep the durable ownership fence intact;
            # an unexpected interruption is not automatic retry authority.
            if child is not None and child.poll() is None:
                _stop_controller(child)
        finally:
            if connection is not None:
                connection.close()
            os.close(lock)


def main(argv=None):
    """Run the durable controller host from explicit operator CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-directory", required=True)
    parser.add_argument("--max-restarts", type=int, required=True,
                        help="Explicit finite retry capacity (0..2**63-1); persisted across restarts.")
    parser.add_argument("--backoff-seconds", type=float, default=30)
    parser.add_argument("--deadline-epoch", type=float, default=None,
                        help="Optional absolute hosting deadline; omit for unlimited hosting.")
    parser.add_argument("--slurm-requeue", action="store_true")
    parser.add_argument("--rollover-margin-seconds", type=float, default=0,
                        help="Opt-in SLURM allocation handoff margin (60..3600 seconds).")
    parser.add_argument("--controller-module", default="tao_automl.cli",
                        help="Trusted operator hosting module; never sourced from research proposals.")
    parser.add_argument("controller_arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    arguments = args.controller_arguments
    if arguments[:1] == ["--"]:
        arguments = arguments[1:]
    try:
        return supervise(arguments, state_directory=args.state_directory, max_restarts=args.max_restarts,
                         backoff_seconds=args.backoff_seconds, deadline_epoch=args.deadline_epoch,
                         slurm_requeue=args.slurm_requeue, controller_module=args.controller_module,
                         rollover_margin_seconds=args.rollover_margin_seconds)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"supervisor error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
