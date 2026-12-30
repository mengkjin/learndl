"""Verify process identity and scope before inspecting or signalling managed processes."""
from __future__ import annotations

import os
from pathlib import Path
import signal

import psutil

__all__ = ['process_cgroup', 'in_run_scope', 'boot_id', 'previous_boot', 'members', 'signal_members']


def process_cgroup(pid: int) -> str | None:
    try:
        for line in Path(f'/proc/{pid}/cgroup').read_text().splitlines():
            hierarchy, controllers, path = line.split(':', 2)
            if hierarchy == '0' or controllers == 'name=systemd':
                return path
    except FileNotFoundError:
        pass
    return None


def in_run_scope(pid: int, run: dict) -> bool:
    if not run.get('cgroup'):
        return os.getsid(pid) == run['pid']
    group = process_cgroup(pid)
    return group is not None and (group == run['cgroup'] or group.startswith(run['cgroup'] + '/'))


def boot_id() -> str | None:
    try:
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except FileNotFoundError:
        return None


def previous_boot(run: dict) -> bool:
    return bool(run.get('boot_id') and run['boot_id'] != boot_id())


def _calendar_task_process(proc: psutil.Process, run: dict) -> bool:
    unit = run.get('calendar_service_unit')
    invocation = run.get('invocation_id')
    if not unit or not invocation:
        return True
    if proc.environ().get('INVOCATION_ID', invocation) != invocation:
        return False
    args = proc.cmdline()
    if args[2:] != ['calendar-stop', unit]:
        return True
    from .autofix_store import state_dir

    return args[1] != str(state_dir() / 'worker_bootstrap.py')


def members(run: dict) -> list[psutil.Process]:
    """Verify root identity and discover members of the dedicated session.

    Never use an unverified/reused root PID as a signal target. Descendants in
    the original session can remain after the root exits; PID creation times
    are checked again by psutil before each signal.
    """
    if previous_boot(run):
        return []
    try:
        root = psutil.Process(run['pid'])
        if abs(root.create_time() - run['process_created']) > .01:
            raise RuntimeError('Root PID has been reused; refusing termination')
    except psutil.NoSuchProcess:
        pass
    result = []
    for proc in psutil.process_iter(['pid', 'create_time', 'status', 'uids']):
        try:
            if not in_run_scope(proc.pid, run) or proc.pid == run.get('runner_pid') or proc.status() == psutil.STATUS_ZOMBIE:
                continue
            if proc.uids().real != run['uid'] or proc.create_time() < run['process_created'] - .01:
                raise RuntimeError('Session identity mismatch')
            if _calendar_task_process(proc, run):
                result.append(proc)
        except (psutil.NoSuchProcess, ProcessLookupError):
            continue
    return result


def signal_members(run: dict, processes: list[psutil.Process], sig: signal.Signals) -> None:
    # Per-process signalling keeps PID-reuse checks inside psutil. Unlike
    # killpg, a newly reused numeric group is never blindly signalled.
    for proc in reversed(processes):
        try:
            if not in_run_scope(proc.pid, run) or proc.pid == run.get('runner_pid') or not _calendar_task_process(proc, run):
                continue
            proc.send_signal(sig)
        except (psutil.NoSuchProcess, ProcessLookupError):
            continue
