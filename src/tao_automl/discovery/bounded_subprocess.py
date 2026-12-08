# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded, shell-free subprocess capture with process-tree cleanup."""

from __future__ import annotations

import locale
import math
import os
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


DEFAULT_MAX_CAPTURE_BYTES = 1024 * 1024
ABSOLUTE_MAX_CAPTURE_BYTES = 16 * DEFAULT_MAX_CAPTURE_BYTES


def validate_capture_limit(max_output_bytes: int) -> int:
    """Validate and return one trusted subprocess byte ceiling."""
    if (
        isinstance(max_output_bytes, bool)
        or not isinstance(max_output_bytes, int)
        or max_output_bytes <= 0
        or max_output_bytes > ABSOLUTE_MAX_CAPTURE_BYTES
    ):
        raise ValueError(
            "output limit must be a positive integer no larger than the "
            "absolute capture ceiling"
        )
    return max_output_bytes


@dataclass(frozen=True, slots=True)
class BoundedSubprocessResult:
    """Terminal subprocess data whose streams never exceed their hard caps."""

    returncode: int
    stdout: str
    stderr: str


class SubprocessOutputLimitExceeded(subprocess.SubprocessError):
    """A subprocess stream exceeded its configured byte limit."""

    def __init__(
        self,
        cmd: Sequence[str],
        *,
        stream: str,
        limit_bytes: int,
        stdout: str,
        stderr: str,
    ) -> None:
        """Retain only bounded stream tails while describing the overflow."""
        self.cmd = tuple(cmd)
        self.stream = stream
        self.limit_bytes = limit_bytes
        self.stdout = stdout
        self.stderr = stderr
        self.output = stdout
        super().__init__(
            f"command {self.cmd!r} exceeded the {limit_bytes}-byte "
            f"{stream} capture limit"
        )


class BoundedByteTail:
    """Count a stream while retaining no more than its final bounded bytes."""

    def __init__(self, limit_bytes: int) -> None:
        self.limit_bytes = limit_bytes
        self.total_bytes = 0
        self.tail = bytearray()

    def append(self, chunk: bytes) -> bool:
        """Append one chunk and report whether total output crossed the cap."""
        self.total_bytes += len(chunk)
        if len(chunk) >= self.limit_bytes:
            self.tail[:] = chunk[-self.limit_bytes:]
        else:
            excess = len(self.tail) + len(chunk) - self.limit_bytes
            if excess > 0:
                del self.tail[:excess]
            self.tail.extend(chunk)
        return self.total_bytes > self.limit_bytes

    def decode(self, encoding: str) -> str:
        """Decode the retained tail without letting malformed output escape."""
        return bytes(self.tail).decode(encoding, errors="replace")


def text_output_overflow(
    stdout: str,
    stderr: str,
    max_output_bytes: int,
) -> tuple[str, int] | None:
    """Return the first UTF-8 stream size exceeding a trusted byte ceiling."""
    validate_capture_limit(max_output_bytes)
    for name, value in (("stdout", stdout), ("stderr", stderr)):
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string")
        size = len(value.encode("utf-8", errors="replace"))
        if size > max_output_bytes:
            return name, size
    return None


def _process_group_exists(process_group_id: int) -> bool:
    """Return whether a POSIX process group still has at least one member."""
    try:
        os.killpg(process_group_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def terminate_process_tree(process: subprocess.Popen[bytes]) -> None:
    """Terminate, then kill, the isolated process group started for a command."""
    if os.name == "posix":
        process_group_id = process.pid
        try:
            os.killpg(process_group_id, signal.SIGTERM)
        except ProcessLookupError:
            pass
        grace_deadline = time.monotonic() + 0.2
        while (
            time.monotonic() < grace_deadline
            and _process_group_exists(process_group_id)
        ):
            time.sleep(0.01)
        if _process_group_exists(process_group_id):
            try:
                os.killpg(process_group_id, signal.SIGKILL)
            except ProcessLookupError:
                pass
    else:  # pragma: no cover - TAO execution is POSIX; retain a safe fallback.
        process.terminate()
        try:
            process.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            process.kill()
    try:
        process.wait(timeout=0.5)
    except subprocess.TimeoutExpired:  # pragma: no cover - defensive OS fallback.
        process.kill()
        process.wait(timeout=0.5)


def _poll_wait(event: threading.Event, timeout_seconds: float) -> None:
    """Wait briefly for output-limit notification during process supervision."""
    event.wait(timeout_seconds)


def run_bounded_subprocess(
    argv: Sequence[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    timeout_seconds: float,
    max_output_bytes: int,
    input_bytes: bytes | None = None,
    encoding: str | None = None,
) -> BoundedSubprocessResult:
    """Run one argv vector while bounding both streams and its process tree."""
    tokens = tuple(str(token) for token in argv)
    if not tokens:
        raise ValueError("bounded subprocess requires non-empty argv")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(float(timeout_seconds))
        or timeout_seconds <= 0
    ):
        raise ValueError("bounded subprocess timeout must be finite and positive")
    validate_capture_limit(max_output_bytes)
    if input_bytes is not None and not isinstance(input_bytes, bytes):
        raise TypeError("bounded subprocess input must be bytes or None")

    input_file = None
    try:
        if input_bytes is not None:
            input_file = tempfile.TemporaryFile()
            input_file.write(input_bytes)
            input_file.seek(0)
        # Explicit lifecycle control is required because reader threads own
        # both pipes until the process group has been terminated and drained.
        process = subprocess.Popen(  # pylint: disable=consider-using-with
            tokens,
            cwd=cwd,
            env=dict(environment),
            shell=False,
            stdin=input_file,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=(os.name == "posix"),
            # Keep trainer receipts/checkpoints private without changing the
            # multithreaded controller's process-global umask.
            **({"umask": 0o077} if os.name == "posix" else {}),
        )
    except BaseException:
        if input_file is not None:
            input_file.close()
        raise
    assert process.stdout is not None
    assert process.stderr is not None
    streams = {
        "stdout": (process.stdout, BoundedByteTail(max_output_bytes)),
        "stderr": (process.stderr, BoundedByteTail(max_output_bytes)),
    }
    overflow = threading.Event()
    reader_failed = threading.Event()
    state_lock = threading.Lock()
    first_overflow: list[str] = []
    reader_errors: list[OSError] = []

    def read_stream(name: str) -> None:
        """Drain one pipe without ever retaining its unbounded prefix."""
        pipe, capture = streams[name]
        chunk_size = min(64 * 1024, max_output_bytes + 1)
        try:
            while True:
                chunk = os.read(pipe.fileno(), chunk_size)
                if not chunk:
                    break
                if capture.append(chunk):
                    with state_lock:
                        if not first_overflow:
                            first_overflow.append(name)
                    overflow.set()
        except OSError as exc:
            with state_lock:
                reader_errors.append(exc)
            reader_failed.set()

    readers = [
        threading.Thread(
            target=read_stream,
            args=(name,),
            name=f"tao-bounded-{name}",
            daemon=True,
        )
        for name in streams
    ]
    started_readers: list[threading.Thread] = []
    failure: str | None = None
    try:
        for reader in readers:
            reader.start()
            started_readers.append(reader)

        deadline = time.monotonic() + float(timeout_seconds)
        while True:
            if overflow.is_set():
                failure = "output"
                break
            if reader_failed.is_set():
                failure = "reader"
                break
            if process.poll() is not None and all(
                not reader.is_alive() for reader in readers
            ):
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                failure = "timeout"
                break
            _poll_wait(overflow, min(0.01, remaining))

        if failure is not None:
            terminate_process_tree(process)
    except BaseException:
        # KeyboardInterrupt and unexpected reader/control errors must not
        # orphan the subprocess group or any of its descendants.
        terminate_process_tree(process)
        raise
    finally:
        for reader in started_readers:
            reader.join(timeout=0.5)
        for pipe, _capture in streams.values():
            pipe.close()
        if input_file is not None:
            input_file.close()

    output_encoding = encoding or locale.getpreferredencoding(False)
    stdout = streams["stdout"][1].decode(output_encoding)
    stderr = streams["stderr"][1].decode(output_encoding)
    if failure == "timeout":
        raise subprocess.TimeoutExpired(
            tokens,
            float(timeout_seconds),
            output=stdout,
            stderr=stderr,
        )
    if failure == "output":
        raise SubprocessOutputLimitExceeded(
            tokens,
            stream=first_overflow[0],
            limit_bytes=max_output_bytes,
            stdout=stdout,
            stderr=stderr,
        )
    if failure == "reader":
        raise reader_errors[0]
    return BoundedSubprocessResult(
        returncode=process.wait(),
        stdout=stdout,
        stderr=stderr,
    )


__all__ = [
    "ABSOLUTE_MAX_CAPTURE_BYTES",
    "BoundedByteTail",
    "BoundedSubprocessResult",
    "DEFAULT_MAX_CAPTURE_BYTES",
    "SubprocessOutputLimitExceeded",
    "run_bounded_subprocess",
    "text_output_overflow",
    "terminate_process_tree",
    "validate_capture_limit",
]
