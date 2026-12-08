# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Authenticate retained bootstrap files after a scheduler-owned interruption."""

from __future__ import annotations

import hashlib
import json
import os
import stat

from .remote_bootstrap import PROTOCOL


def _identity(value):
    return tuple(getattr(value, key) for key in (
        'st_dev', 'st_ino', 'st_mode', 'st_uid', 'st_nlink', 'st_size', 'st_mtime_ns', 'st_ctime_ns'))


def _file_hash(directory, name, maximum):
    descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
                         dir_fd=directory)
    try:
        before = os.fstat(descriptor)
        if (not stat.S_ISREG(before.st_mode) or before.st_uid != os.geteuid()
                or before.st_nlink != 1 or before.st_mode & 0o077 or not 0 < before.st_size <= maximum):
            raise ValueError('unsafe interrupted bootstrap file')
        digest, count = hashlib.sha256(), 0
        while count <= maximum:
            chunk = os.read(descriptor, min(65536, maximum + 1 - count))
            if not chunk:
                break
            count += len(chunk)
            digest.update(chunk)
        if (count != before.st_size or _identity(before) != _identity(os.fstat(descriptor))
                or _identity(before) != _identity(os.stat(name, dir_fd=directory, follow_symlinks=False))):
            raise ValueError('interrupted bootstrap file changed during read')
        return digest.hexdigest()
    finally:
        os.close(descriptor)


def _scheduler_interrupted(runner, row, accounting):
    """A scheduler ended the allocation: time/preemption, or an authenticated node death.

    A node that dies mid-training leaves the same protected bootstrap files as a
    walltime kill, but SLURM reports the command as ``Error``. Only a complete
    charged allocated-node-failure receipt (never a plain application error)
    qualifies; the original host-observed argv digest is still required below.
    """
    if accounting['scheduler_state'] in {'Timeout', 'Preempted'}:
        return True
    if accounting['scheduler_state'] == 'Canceled' and row['state'] == 'Canceled':
        from . import slurm_admin_cancellation
        return slurm_admin_cancellation.from_receipt(accounting, cancel_attempts=row['cancel_attempts'])
    if accounting['scheduler_state'] != 'Error' or row['state'] != 'Error':
        return False
    from . import slurm_node_failure
    return bool(slurm_node_failure.training_from_job(runner._node_failure_job(row)))


def validate_retained_bootstrap(runner, parent, name, row, contract, scheduler_job_id, receipts):
    """Keep exact protected leftovers; never execute, delete or infer success from them.

    A valid original host admission binds BOTH raw files through the SHA-256 of
    the kernel-observed NUL-separated container argv. The files grant no authority
    of their own. Ordinary completed/failed jobs and arbitrary extras still fail.
    """
    runner._verify_row(row)
    runner._trusted_command_accounting(row)
    accounting = json.loads(row['resource_receipt_json'])
    if (
        contract is None
        or contract.get('protocol') != PROTOCOL
        or len(receipts) != 1
        or runner.options.num_nodes != 1
    ):
        raise ValueError('retained bootstrap requires complete interrupted allocation evidence')
    if (
        not _scheduler_interrupted(runner, row, accounting)
        or accounting['sdk_receipt']['slurm_job_id'] != scheduler_job_id
        or accounting['sdk_receipt'].get('complete_step_inventory') is not True
        or name != '.allocation-' + row['request_id'][:24]
    ):
        raise ValueError('retained bootstrap requires complete interrupted allocation evidence')
    # These SDK sources are already pinned by the runner's capability binding.
    # They construct an argv only; no generated sources or command are executed.
    from tao_sdk.platforms.slurm.allocation_host import protected_paths
    from tao_sdk.platforms.slurm.same_userns_host import container_argv

    _, logical, _ = protected_paths(contract)
    descriptor = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=parent)
    try:
        before = os.fstat(descriptor)
        expected = {'sources.json', 'endpoint.json'}
        if (before.st_uid != os.geteuid() or before.st_mode & 0o077
                or set(os.listdir(descriptor)) != expected):
            raise ValueError('unexpected interrupted bootstrap directory contents')
        sources = _file_hash(descriptor, 'sources.json', 16 * 1024 * 1024)
        endpoint = _file_hash(descriptor, 'endpoint.json', 128 * 1024)
        argv = container_argv(contract, logical, sources, endpoint)
        digest = hashlib.sha256(b'\0'.join(value.encode() for value in argv) + b'\0').hexdigest()
        admission = receipts[0]['allocation_admission']
        if (digest != admission['host_origin']['peer']['argv_sha256']
                or set(os.listdir(descriptor)) != expected
                or _identity(before) != _identity(os.fstat(descriptor))
                or _identity(before) != _identity(os.stat(name, dir_fd=parent, follow_symlinks=False))):
            raise ValueError('retained bootstrap differs from original host-observed launch')
    finally:
        os.close(descriptor)
