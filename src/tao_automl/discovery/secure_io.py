# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small no-follow, crash-durable file publication helpers for Discovery."""

from __future__ import annotations

import os
import secrets
import stat
from pathlib import Path


def open_directory_nofollow(
    path: Path,
    *,
    create: bool = False,
    mode: int = stat.S_IRWXU,
) -> int:
    """Open an absolute directory path without following any symlink component.

    O_NOFOLLOW applied to a full pathname protects only its final component.
    Discovery paths can be writable by an untrusted trainer, so walk from the
    filesystem root and open every component relative to the already
    authenticated descriptor. The returned descriptor belongs to the caller.
    """
    if not isinstance(path, Path):
        path = Path(path)
    if mode < 0 or mode & ~0o777:
        raise OSError("directory mode is unsafe")
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        raise OSError("component-safe directory traversal requires O_NOFOLLOW")
    try:
        candidate = Path(os.path.abspath(os.fspath(path.expanduser())))
    except (OSError, TypeError, ValueError) as exc:
        raise OSError("directory path is invalid") from exc
    if not candidate.is_absolute() or candidate.anchor != os.sep:
        raise OSError(
            "directory path must resolve lexically beneath the filesystem root"
        )

    final_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | nofollow
        | getattr(os, "O_CLOEXEC", 0)
    )
    traversal_flags = (
        getattr(os, "O_PATH", os.O_RDONLY)
        | getattr(os, "O_DIRECTORY", 0)
        | nofollow
        | getattr(os, "O_CLOEXEC", 0)
    )
    components = candidate.parts[1:]
    descriptor = os.open(
        os.sep,
        final_flags if not components else traversal_flags,
    )
    try:
        for index, component in enumerate(components):
            child_flags = (
                final_flags if index == len(components) - 1 else traversal_flags
            )
            try:
                child = os.open(component, child_flags, dir_fd=descriptor)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(component, mode=mode, dir_fd=descriptor)
                except FileExistsError:
                    # A concurrent creator still has to pass the no-follow
                    # open and directory check below.
                    pass
                # O_PATH intentionally permits traversal through search-only
                # ancestors, but such a descriptor cannot be fsynced. Sync the
                # parent when a readable descriptor is available; creation is
                # still safe when POSIX grants search/write without read.
                try:
                    sync_descriptor = os.open(
                        ".", final_flags, dir_fd=descriptor
                    )
                except OSError:
                    sync_descriptor = -1
                if sync_descriptor >= 0:
                    try:
                        os.fsync(sync_descriptor)
                    finally:
                        os.close(sync_descriptor)
                child = os.open(component, child_flags, dir_fd=descriptor)
            metadata = os.fstat(child)
            if not stat.S_ISDIR(metadata.st_mode):
                os.close(child)
                raise OSError(
                    f"filesystem component is not a directory: {component}"
                )
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def ensure_directory_nofollow(
    path: Path,
    *,
    mode: int = stat.S_IRWXU,
) -> None:
    """Create a directory path component-wise and reject every symlink."""
    descriptor = open_directory_nofollow(path, create=True, mode=mode)
    os.close(descriptor)


def atomic_write_text(
    path: Path,
    content: str,
    *,
    mode: int = stat.S_IRUSR | stat.S_IWUSR,
    create_parents: bool = True,
) -> None:
    """Atomically replace one regular file without reusable staging names.

    Every parent component and the target are inspected without following
    symbolic links. Publication and cleanup remain relative to the opened
    parent descriptor, so neither an ancestor alias nor a planted legacy
    ``.tmp`` link can redirect the write.
    """
    if not isinstance(path, Path):
        path = Path(path)
    if not isinstance(content, str):
        raise TypeError("atomic text content must be a string")
    if path.name in {"", ".", ".."} or mode < 0 or mode & ~0o777:
        raise OSError("atomic text publication target or mode is unsafe")
    try:
        parent_descriptor = open_directory_nofollow(
            path.parent,
            create=create_parents,
            mode=stat.S_IRWXU,
        )
    except OSError as exc:
        raise OSError(f"atomic text publication parent is unsafe: {path.parent}") from exc

    temporary_name = (
        f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    )
    temporary_created = False
    try:
        parent_metadata = os.fstat(parent_descriptor)
        if (
            not stat.S_ISDIR(parent_metadata.st_mode)
            or parent_metadata.st_uid != os.geteuid()
            or stat.S_IMODE(parent_metadata.st_mode) & 0o022
        ):
            raise OSError(
                "atomic text publication parent is not owner controlled"
            )
        try:
            target_metadata = os.stat(
                path.name,
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            target_metadata = None
        if target_metadata is not None and not stat.S_ISREG(target_metadata.st_mode):
            raise OSError(f"atomic text publication target is unsafe: {path}")

        descriptor = os.open(
            temporary_name,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0),
            stat.S_IRUSR | stat.S_IWUSR,
            dir_fd=parent_descriptor,
        )
        temporary_created = True
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
                descriptor = -1
                stream.write(content)
                stream.flush()
                os.fchmod(stream.fileno(), mode)
                os.fsync(stream.fileno())
        finally:
            if descriptor >= 0:
                os.close(descriptor)
        os.replace(
            temporary_name,
            path.name,
            src_dir_fd=parent_descriptor,
            dst_dir_fd=parent_descriptor,
        )
        temporary_created = False
        os.fsync(parent_descriptor)
    finally:
        if temporary_created:
            try:
                os.unlink(temporary_name, dir_fd=parent_descriptor)
            except FileNotFoundError:
                pass
        os.close(parent_descriptor)


__all__ = [
    "atomic_write_text",
    "ensure_directory_nofollow",
    "open_directory_nofollow",
]
