# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Receipt-fenced native controller requeue, safe to revisit after SSH loss.

This stdlib-only file can run directly on a scheduler login host with Python
3.8+. It is an operator transport, never a research-proposal execution surface.
It only requeues the supervisor's existing job; it cannot submit a new job.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import sqlite3
import stat
import subprocess
import time
import uuid


class RequeueRefused(RuntimeError):
    """The available evidence does not authorize a native mutation."""


def canonical(value):
    """Encode a request deterministically for hashing and transport."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    """Return the immutable SHA-256 identity of a request."""
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def validate_request(value):
    """Require a bounded request tied to one native job incarnation."""
    fields = {"version", "job_id", "restart_count", "state_directory",
              "supervisor_binding", "deadline_epoch"}
    if not isinstance(value, dict) or set(value) != fields or type(value["version"]) is not int or value["version"] != 1:
        raise RequeueRefused("invalid requeue request schema")
    if not isinstance(value["job_id"], str) or re.fullmatch(r"[1-9][0-9]*", value["job_id"]) is None:
        raise RequeueRefused("numeric native job identity required")
    if type(value["restart_count"]) is not int or value["restart_count"] < 0:
        raise RequeueRefused("nonnegative native incarnation required")
    if not isinstance(value["supervisor_binding"], str) or re.fullmatch(r"[a-f0-9]{64}", value["supervisor_binding"]) is None:
        raise RequeueRefused("immutable supervisor policy binding required")
    if not isinstance(value["state_directory"], str) or not Path(value["state_directory"]).is_absolute():
        raise RequeueRefused("absolute supervisor state directory required")
    # ``None`` mirrors the supervisor's unlimited hosting policy; a supplied
    # deadline must still be a finite absolute epoch.
    if value["deadline_epoch"] is not None and (
            type(value["deadline_epoch"]) not in (int, float) or not math.isfinite(value["deadline_epoch"])):
        raise RequeueRefused("finite or unlimited (null) hosting deadline required")
    return value


def owned(path, *, directory=False):
    """Require canonical, owner-controlled state without symlink traversal."""
    path = Path(path)
    observed = path.lstat()
    if (path.resolve(strict=True) != path or observed.st_uid != os.getuid()
            or observed.st_mode & 0o022
            or not (stat.S_ISDIR(observed.st_mode) if directory else stat.S_ISREG(observed.st_mode))):
        raise RequeueRefused("noncanonical or unprotected operator state")
    return path


def publish(path, value):
    """Atomically publish and sync a protected request receipt."""
    if path.exists() or path.is_symlink():
        owned(path)
    temporary = path.parent / ("." + path.name + "." + uuid.uuid4().hex)
    descriptor = os.open(str(temporary), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write((canonical(value) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))
    descriptor = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def supervisor_state(root, binding):
    """Read the supervisor state and its latest authorized requeue intent."""
    database = owned(root / "supervisor.sqlite3")
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=2) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute("SELECT binding,restarts,phase,ready_at FROM state WHERE id=1").fetchone()
        event = connection.execute(
            "SELECT sequence,payload FROM events WHERE event='controller_requeue_requested' "
            "ORDER BY sequence DESC LIMIT 1").fetchone()
    if row is None or row["binding"] != binding:
        raise RequeueRefused("supervisor policy binding differs")
    return dict(row), None if event is None else {
        "sequence": event["sequence"], "payload": json.loads(event["payload"])}


def native_state(job_id, *, timeout=5):
    """Read and validate the scheduler's job owner and incarnation."""
    result = subprocess.run(
        ["scontrol", "show", "job", "-o", job_id], capture_output=True,
        text=True, timeout=timeout, check=False, env={**os.environ, "TZ": "UTC"})
    if result.returncode:
        raise RequeueRefused("native controller state is unavailable")
    fields = dict(item.split("=", 1) for item in result.stdout.split() if "=" in item)
    if fields.get("JobId") != job_id or not fields.get("UserId", "").endswith("(" + str(os.getuid()) + ")"):
        raise RequeueRefused("native job ownership differs")
    if re.fullmatch(r"[0-9]+", fields.get("Restarts", "")) is None:
        raise RequeueRefused("native restart generation unavailable")
    return {"job_id": job_id, "restart_count": int(fields["Restarts"]),
            "state": fields.get("JobState")}


def request_native(value):
    """Issue at most one native requeue RPC per authenticated incarnation."""
    request = validate_request(value)
    root = owned(Path(request["state_directory"]), directory=True)
    state, event = supervisor_state(root, request["supervisor_binding"])
    receipts = root / "requeue-requests"
    try:
        receipts.mkdir(mode=0o700)
    except FileExistsError:
        pass
    owned(receipts, directory=True)
    key = fingerprint(request)
    # One lock/receipt per native incarnation, not per retry/deadline value.
    name = request["job_id"] + "-" + str(request["restart_count"])
    lock_path, receipt_path = receipts / (name + ".lock"), receipts / (name + ".json")
    descriptor = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        owned(lock_path)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "in_progress", "request_key": key}
        receipt = None
        if receipt_path.exists() or receipt_path.is_symlink():
            receipt = json.loads(owned(receipt_path).read_text(encoding="utf-8"))
            if (not isinstance(receipt, dict) or receipt.get("request_key") != key
                    or receipt.get("request") != request or receipt.get("status") not in {
                        "intent", "accepted", "rejected", "native_outcome_unknown", "native_client_not_started"}):
                raise RequeueRefused("native incarnation already has a different request")
            if receipt["status"] == "accepted":
                return {"status": "accepted", "basis": "durable_receipt",
                        "request_key": key, "native_mutations": 0}
        native = native_state(request["job_id"])
        if native["restart_count"] < request["restart_count"]:
            raise RequeueRefused("requested native incarnation is in the future")
        if native["restart_count"] > request["restart_count"]:
            resolved = receipt or {"version": 1, "request_key": key, "request": request,
                                   "created_at_epoch": time.time()}
            resolved.update(status="accepted", resolution="native_generation_advanced",
                            observed_native=native, finished_at_epoch=time.time())
            publish(receipt_path, resolved)
            return {"status": "accepted", "basis": "native_generation_advanced",
                    "request_key": key, "native": native, "native_mutations": 0}
        if receipt is not None:
            # Never repeat an issued native RPC, even after a client timeout.
            # A subsequent native generation can still resolve uncertainty.
            return {"status": "accepted" if receipt["status"] == "accepted" else "native_outcome_unknown",
                    "basis": "durable_receipt", "request_key": key,
                    "native": native, "native_mutations": 0, "receipt_status": receipt["status"]}
        state, event = supervisor_state(root, request["supervisor_binding"])
        expected = {"slurm_job_id": request["job_id"], "slurm_restart_count": request["restart_count"]}
        if (state["phase"] != "waiting" or event is None or event["payload"] != expected
                or native["state"] not in {"RUNNING", "FAILED", "TIMEOUT"}):
            raise RequeueRefused("no matching waiting supervisor authorizes requeue")
        if request["deadline_epoch"] is not None and time.time() >= request["deadline_epoch"]:
            raise RequeueRefused("hosting deadline exhausted")
        receipt = {"version": 1, "request_key": key, "request": request,
                   "supervisor_event_sequence": event["sequence"], "supervisor_restarts": state["restarts"],
                   "status": "intent", "created_at_epoch": time.time(), "native_before": native}
        publish(receipt_path, receipt)
        try:
            result = subprocess.run(["scontrol", "requeue", request["job_id"]],
                                    capture_output=True, timeout=8, check=False)
            receipt.update(status="accepted" if result.returncode == 0 else "rejected",
                           native_returncode=result.returncode)
        except subprocess.TimeoutExpired:
            receipt.update(status="native_outcome_unknown", native_returncode=None)
        except OSError:
            receipt.update(status="native_client_not_started", native_returncode=None)
        receipt["finished_at_epoch"] = time.time()
        publish(receipt_path, receipt)
        return {"status": "accepted" if receipt["status"] == "accepted" else "native_outcome_unknown",
                "basis": "native_receipt", "request_key": key,
                "native_mutations": 1 if receipt["status"] == "accepted" else None,
                "receipt_status": receipt["status"]}
    finally:
        os.close(descriptor)


def request_over_ssh(request, *, host, user, key_path, server_path,
                     server_sha256, python="/usr/bin/python3.8",
                     attempts=3, attempt_seconds=12, total_seconds=40):
    """Retry a receipt-fenced request, never a bare mutating scheduler command."""
    validate_request(request)
    if (type(attempts) is not int or not 1 <= attempts <= 3
            or not 1 <= attempt_seconds <= 15 or not 1 <= total_seconds <= 40):
        raise RequeueRefused("bounded transport policy required")
    for value in (host, user):
        if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9_.-]+", value) is None or value.startswith("-"):
            raise RequeueRefused("explicit trusted SSH destination required")
    if (not Path(server_path).is_absolute() or not Path(python).is_absolute()
            or not Path(key_path).is_absolute()
            or re.fullmatch(r"[a-f0-9]{64}", server_sha256) is None):
        raise RequeueRefused("absolute operator paths and source checksum required")
    remote = [python, "-I", "-S", "-B", server_path, "--expected-source-sha256", server_sha256,
              "--request-json", canonical(request)]
    command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
               "-o", "ConnectTimeout=3", "-o", "ServerAliveInterval=5",
               "-o", "ServerAliveCountMax=1", "-i", key_path, user + "@" + host,
               " ".join(shlex.quote(part) for part in remote)]
    deadline = time.monotonic() + total_seconds
    failures = []
    for attempt in range(1, attempts + 1):
        if attempt > 1:
            time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        with ExitStack() as processes:
            try:
                # Cleanup below kills the whole process group on transport failure.
                child = processes.enter_context(subprocess.Popen(
                    command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    start_new_session=True))
            except OSError:
                failures.append({"attempt": attempt, "kind": "transport_not_started"})
                continue
            try:
                stdout, _ = child.communicate(timeout=min(attempt_seconds, remaining))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
                failures.append({"attempt": attempt, "kind": "transport_timeout"})
                continue
            except BaseException:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
                raise
            if len(stdout) > 65536:
                raise RequeueRefused("oversized scheduler acknowledgement")
            if child.returncode == 2:
                try:
                    refusal = json.loads(stdout)
                except (ValueError, UnicodeDecodeError):
                    refusal = None
                if isinstance(refusal, dict) and refusal.get("status") == "refused":
                    return {"status": "refused", "request_key": fingerprint(request),
                            "error_type": refusal.get("error_type"), "transport_attempts": attempt,
                            "prior_transport_failures": failures}
            if child.returncode == 0:
                try:
                    result = json.loads(stdout)
                except (ValueError, UnicodeDecodeError):
                    failures.append({"attempt": attempt, "kind": "invalid_acknowledgement"})
                    continue
                if result.get("request_key") != fingerprint(request):
                    raise RequeueRefused("acknowledgement is bound to another request")
                if result.get("status") == "accepted":
                    return {**result, "transport_attempts": attempt, "prior_transport_failures": failures}
                if result.get("status") == "native_outcome_unknown":
                    return {**result, "transport_attempts": attempt, "prior_transport_failures": failures}
                if result.get("status") != "in_progress":
                    raise RequeueRefused("unsupported acknowledgement status")
            failures.append({"attempt": attempt, "kind": "acknowledgement_unavailable"})
    return {"status": "transport_unavailable", "request_key": fingerprint(request),
            "transport_attempts": len(failures), "prior_transport_failures": failures}


def main(argv=None):
    """Handle one source-pinned requeue request without exposing credentials."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-json", required=True)
    parser.add_argument("--expected-source-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != args.expected_source_sha256:
            raise RequeueRefused("operator requeue source checksum differs")
        result = request_native(json.loads(args.request_json))
        print(canonical(result), flush=True)
        return 0
    except (RequeueRefused, OSError, ValueError, sqlite3.Error, subprocess.TimeoutExpired) as exc:
        # Never expose process arguments, connection credentials or environment.
        print(canonical({"status": "refused", "error_type": type(exc).__name__}), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
