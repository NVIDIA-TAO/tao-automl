# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""JSON-file based persistence for AutoML state, replacing MongoDB.

Concurrency safety
------------------
All reads and writes are protected by file-level locks using
``fcntl.flock()``.  Each data file has a corresponding ``.lock`` file;
reads take a shared lock and writes take an exclusive lock.

A global workspace lock (``state_store.lock()``) is also available for
compound read-modify-write sequences (e.g. ``report_result`` reads
history, updates a rec, then writes back).

``fcntl.flock()`` is safe for threads and processes on the **same local
filesystem**.  It does NOT work on NFS — keep the workspace on local disk.
"""

import fcntl
import json
import logging
import os
import secrets
import stat
import threading
from pathlib import Path

from tao_automl.utils.value_utils import normalize_json_value

logger = logging.getLogger(__name__)

_MAX_STATE_BYTES = 64 * 1024 * 1024


def _open_directory_nofollow(path: str, *, create: bool) -> int:
    """Open every directory component without traversing a symbolic link."""
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise OSError("safe AutoML state requires O_NOFOLLOW")
    candidate = Path(os.path.abspath(os.path.expanduser(path)))
    traversal_flags = (
        getattr(os, "O_PATH", os.O_RDONLY)
        | getattr(os, "O_DIRECTORY", 0)
        | nofollow
        | getattr(os, "O_CLOEXEC", 0)
    )
    final_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | nofollow
        | getattr(os, "O_CLOEXEC", 0)
    )
    components = candidate.parts[1:]
    descriptor = os.open(
        os.sep,
        traversal_flags if components else final_flags,
    )
    try:
        for index, component in enumerate(components):
            flags = final_flags if index == len(components) - 1 else traversal_flags
            try:
                child = os.open(component, flags, dir_fd=descriptor)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(component, mode=0o700, dir_fd=descriptor)
                except FileExistsError:
                    pass
                child = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _open_parent_directory(
    root_path: str,
    root_identity: tuple[int, int],
    path: str,
    *,
    create: bool = True,
) -> int:
    """Open a state parent beneath the originally authenticated root.

    Reopening a full parent pathname is not enough: an intermediate workspace
    can be renamed and replaced with another owner-controlled directory.  Keep
    the authenticated ``.automl`` capability open while traversing below it.
    """
    root = os.path.abspath(root_path)
    parent = os.path.abspath(os.path.dirname(path))
    if os.path.commonpath((root, parent)) != root:
        raise OSError("AutoML state parent escapes its authenticated root")
    relative = os.path.relpath(parent, root)
    components = () if relative == "." else Path(relative).parts
    if any(component in {"", ".", ".."} for component in components):
        raise OSError("AutoML state parent contains an unsafe component")

    descriptor = _open_directory_nofollow(root, create=False)
    try:
        root_metadata = os.fstat(descriptor)
        if (
            (root_metadata.st_dev, root_metadata.st_ino) != root_identity
            or root_metadata.st_uid != os.geteuid()
            or stat.S_IMODE(root_metadata.st_mode) & 0o022
        ):
            raise OSError("AutoML state root identity changed")
        flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        for component in components:
            if create:
                try:
                    os.mkdir(component, mode=0o700, dir_fd=descriptor)
                except FileExistsError:
                    pass
            child = os.open(component, flags, dir_fd=descriptor)
            metadata = os.fstat(child)
            if (
                not stat.S_ISDIR(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
                or stat.S_IMODE(metadata.st_mode) & 0o022
            ):
                os.close(child)
                raise OSError("AutoML state directory is not owner controlled")
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _open_lock_file(
    root_path: str,
    root_identity: tuple[int, int],
    lock_path: str,
) -> tuple[int, int]:
    """Open one private regular lock file relative to its held parent."""
    parent_fd = _open_parent_directory(root_path, root_identity, lock_path)
    lock_fd = -1
    try:
        lock_fd = os.open(
            os.path.basename(lock_path),
            os.O_RDWR
            | os.O_CREAT
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            stat.S_IRUSR | stat.S_IWUSR,
            dir_fd=parent_fd,
        )
        metadata = os.fstat(lock_fd)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != os.geteuid()
            or metadata.st_nlink != 1
        ):
            raise OSError("AutoML state lock is not a private regular file")
        os.fchmod(lock_fd, stat.S_IRUSR | stat.S_IWUSR)
        return parent_fd, lock_fd
    except BaseException:
        if lock_fd >= 0:
            os.close(lock_fd)
        os.close(parent_fd)
        raise


def _validate_state_file(descriptor: int):
    """Reject aliases and non-owner-controlled AutoML state leaves."""
    metadata = os.fstat(descriptor)
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_uid != os.geteuid()
        or metadata.st_nlink != 1
        or stat.S_IMODE(metadata.st_mode) & 0o022
        or metadata.st_size > _MAX_STATE_BYTES
    ):
        raise OSError("AutoML state is not a private regular file")
    return metadata


class _FileLock:
    """Context manager for an exclusive file lock using fcntl.flock."""

    def __init__(
        self,
        root_path: str,
        root_identity: tuple[int, int],
        lock_path: str,
    ):
        self._root_path = root_path
        self._root_identity = root_identity
        self._lock_path = lock_path

    def __enter__(self):
        self._parent_fd, self._fd = _open_lock_file(
            self._root_path,
            self._root_identity,
            self._lock_path,
        )
        fcntl.flock(self._fd, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self._fd, fcntl.LOCK_UN)
        os.close(self._fd)
        os.close(self._parent_fd)
        return False


class StateStore:
    """File-based state store using JSON files under workspace/.automl/.

    All state is persisted as JSON files in a ``.automl`` subdirectory
    within the provided workspace path.  Each logical entity (specs,
    brain info, controller info, etc.) is stored as a separate file
    keyed by job or experiment ID.

    Thread- and process-safe via ``fcntl.flock`` per-file locks.
    """

    def __init__(self, workspace_path: str):
        self._root = os.path.abspath(
            os.path.expanduser(os.path.join(workspace_path, ".automl"))
        )
        root_descriptor = _open_directory_nofollow(self._root, create=True)
        try:
            metadata = os.fstat(root_descriptor)
            if (
                metadata.st_uid != os.geteuid()
                or stat.S_IMODE(metadata.st_mode) & 0o022
            ):
                raise OSError("AutoML state root is not owner controlled")
            self._root_identity = (metadata.st_dev, metadata.st_ino)
        finally:
            os.close(root_descriptor)
        self._global_lock_path = os.path.join(self._root, ".global.lock")
        # In-process mutex so threads don't interleave within the same
        # Python process (fcntl.flock is per-fd, not per-thread).
        self._thread_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Locking
    # ------------------------------------------------------------------

    def lock(self):
        """Acquire an exclusive lock for compound read-modify-write ops.

        Usage::

            with state_store.lock():
                data = state_store.get_controller_info(job_id)
                data.append(new_rec)
                state_store.save_controller_info(job_id, data)
        """
        return _FileLock(
            self._root,
            self._root_identity,
            self._global_lock_path,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _path(self, *parts: str) -> str:
        """Build a file path under the .automl directory."""
        # pylint: disable=too-many-boolean-expressions
        for part in parts:
            if (
                not isinstance(part, str)
                or not part
                or len(os.fsencode(part)) > 255
                or part in {".", ".."}
                or "/" in part
                or "\\" in part
                or "\x00" in part
            ):
                raise OSError("AutoML state identifier is not a safe path component")
        path = os.path.abspath(os.path.join(self._root, *parts))
        if os.path.commonpath((self._root, path)) != self._root or path == self._root:
            raise OSError("AutoML state path escapes its workspace")
        return path

    def _lock_path_for(self, *parts: str) -> str:
        """Build a lock file path corresponding to a data file."""
        return self._path(*parts) + ".lock"

    def _state_file_exists(self, *parts: str) -> bool:
        """Inspect a state leaf without creating its namespace or lock file."""
        path = self._path(*parts)
        parent_fd = -1
        try:
            parent_fd = _open_parent_directory(
                self._root,
                self._root_identity,
                path,
                create=False,
            )
        except FileNotFoundError:
            return False
        try:
            try:
                metadata = os.stat(
                    os.path.basename(path),
                    dir_fd=parent_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                return False
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_uid != os.geteuid()
                or metadata.st_nlink != 1
                or stat.S_IMODE(metadata.st_mode) & 0o022
                or metadata.st_size > _MAX_STATE_BYTES
            ):
                raise OSError("AutoML state is not a private regular file")
            return True
        finally:
            os.close(parent_fd)

    def _read_json(self, *parts: str):
        """Read and return parsed JSON from a file, or None if missing.

        Takes a shared (read) lock so concurrent reads don't block each
        other, but a concurrent write will wait.
        """
        path = self._path(*parts)
        lock_path = self._lock_path_for(*parts)
        with self._thread_lock:
            parent_fd = -1
            lock_fd = -1
            try:
                parent_fd, lock_fd = _open_lock_file(
                    self._root,
                    self._root_identity,
                    lock_path,
                )
                fcntl.flock(lock_fd, fcntl.LOCK_SH)
                try:
                    descriptor = os.open(
                        os.path.basename(path),
                        os.O_RDONLY
                        | getattr(os, "O_NOFOLLOW", 0)
                        | getattr(os, "O_CLOEXEC", 0),
                        dir_fd=parent_fd,
                    )
                except FileNotFoundError:
                    return None
                try:
                    before = _validate_state_file(descriptor)
                    blocks = []
                    size = 0
                    while True:
                        block = os.read(
                            descriptor,
                            min(65_536, _MAX_STATE_BYTES + 1 - size),
                        )
                        if not block:
                            break
                        blocks.append(block)
                        size += len(block)
                        if size > _MAX_STATE_BYTES:
                            raise OSError("AutoML state exceeds its size bound")
                    after = _validate_state_file(descriptor)
                    identity_fields = (
                        "st_dev", "st_ino", "st_mode", "st_uid", "st_nlink",
                        "st_size", "st_mtime_ns", "st_ctime_ns",
                    )
                    if tuple(getattr(before, field) for field in identity_fields) != tuple(
                        getattr(after, field) for field in identity_fields
                    ):
                        raise OSError("AutoML state changed while being read")
                    try:
                        return json.loads(b"".join(blocks))
                    except (UnicodeError, json.JSONDecodeError):
                        return None
                finally:
                    if descriptor >= 0:
                        os.close(descriptor)
            finally:
                if lock_fd >= 0:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    os.close(lock_fd)
                if parent_fd >= 0:
                    os.close(parent_fd)

    def _write_json(self, data, *parts: str) -> None:
        """Atomically write *data* as JSON to a file.

        Takes an exclusive (write) lock.  Uses a temp file +
        ``os.replace()`` for atomicity.
        """
        path = self._path(*parts)
        lock_path = self._lock_path_for(*parts)
        with self._thread_lock:
            parent_fd, lock_fd = _open_lock_file(
                self._root,
                self._root_identity,
                lock_path,
            )
            temporary_name = (
                f".{os.path.basename(path)}.{os.getpid()}."
                f"{threading.get_ident()}.{secrets.token_hex(8)}.tmp"
            )
            temporary_fd = -1
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            try:
                normalized = normalize_json_value(
                    data,
                    path="persisted_state",
                )
                temporary_fd = os.open(
                    temporary_name,
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_CLOEXEC", 0),
                    stat.S_IRUSR | stat.S_IWUSR,
                    dir_fd=parent_fd,
                )
                try:
                    with os.fdopen(
                        temporary_fd, "w", encoding="utf-8"
                    ) as stream:
                        temporary_fd = -1
                        json.dump(normalized, stream, indent=2, allow_nan=False)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(
                        temporary_name,
                        os.path.basename(path),
                        src_dir_fd=parent_fd,
                        dst_dir_fd=parent_fd,
                    )
                    os.fsync(parent_fd)
                except Exception:
                    try:
                        os.unlink(temporary_name, dir_fd=parent_fd)
                    except OSError:
                        pass
                    raise
            finally:
                if temporary_fd >= 0:
                    os.close(temporary_fd)
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)
                os.close(parent_fd)

    # ------------------------------------------------------------------
    # Job specs
    # ------------------------------------------------------------------

    def get_job_specs(self, job_id: str):
        """Return the saved specs dict for *job_id*, or None."""
        return self._read_json("specs", f"{job_id}.json")

    def save_job_specs(self, job_id: str, specs: dict) -> None:
        """Persist specs for *job_id*."""
        self._write_json(specs, "specs", f"{job_id}.json")

    # ------------------------------------------------------------------
    # Brain info
    # ------------------------------------------------------------------

    def get_brain_info(self, job_id: str):
        """Return brain state for *job_id*, or None."""
        return self._read_json("brain", f"{job_id}.json")

    def has_brain_info(self, job_id: str) -> bool:
        """Return whether brain state exists without mutating its namespace."""
        return self._state_file_exists("brain", f"{job_id}.json")

    def save_brain_info(self, job_id: str, state: dict) -> None:
        """Persist brain state for *job_id*."""
        self._write_json(state, "brain", f"{job_id}.json")

    # ------------------------------------------------------------------
    # Controller info (list of recommendation dicts)
    # ------------------------------------------------------------------

    def get_controller_info(self, job_id: str):
        """Return controller recommendation list for *job_id*, or None."""
        return self._read_json("controller", f"{job_id}.json")

    def has_controller_info(self, job_id: str) -> bool:
        """Return whether controller state exists without creating a read lock."""
        return self._state_file_exists("controller", f"{job_id}.json")

    def save_controller_info(self, job_id: str, recs) -> None:
        """Persist controller recommendations for *job_id*."""
        self._write_json(recs, "controller", f"{job_id}.json")

    # ------------------------------------------------------------------
    # Current recommendation pointer
    # ------------------------------------------------------------------

    def get_current_rec(self, job_id: str):
        """Return the current recommendation ID for *job_id*, or None."""
        data = self._read_json("current_rec", f"{job_id}.json")
        if data is not None:
            return data.get("rec_id")
        return None

    def save_current_rec(self, job_id: str, rec_id) -> None:
        """Persist current recommendation ID for *job_id*."""
        self._write_json({"rec_id": rec_id}, "current_rec", f"{job_id}.json")

    # ------------------------------------------------------------------
    # Custom parameter ranges (keyed by experiment ID)
    # ------------------------------------------------------------------

    def get_custom_param_ranges(self, experiment_id: str):
        """Return custom parameter ranges for *experiment_id*, or None."""
        return self._read_json("custom_ranges", f"{experiment_id}.json")

    def save_custom_param_ranges(self, experiment_id: str, ranges: dict) -> None:
        """Persist custom parameter ranges for *experiment_id*."""
        self._write_json(ranges, "custom_ranges", f"{experiment_id}.json")

    # ------------------------------------------------------------------
    # Best recommendation info
    # ------------------------------------------------------------------

    def get_best_rec_info(self, job_id: str):
        """Return best recommendation info for *job_id*, or None.

        Returns a dict with keys ``rec_number`` and ``rec_data``, or None.
        """
        return self._read_json("best_rec", f"{job_id}.json")

    def save_best_rec_info(self, job_id: str, rec_number, rec_data) -> None:
        """Persist best recommendation info for *job_id*."""
        self._write_json(
            {"rec_number": rec_number, "rec_data": rec_data},
            "best_rec",
            f"{job_id}.json",
        )
