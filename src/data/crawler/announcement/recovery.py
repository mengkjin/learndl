"""Launch serial announcement recovery and report its status without waiting."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from tempfile import mkdtemp
from typing import TypedDict

import portalocker

from src.proj import Logger, MACHINE, PATH
from src.proj.util.web.proxy.ppool import AsyncAdaptiveProxyPool

from .fetcher_task import FetcherTask

__all__ = ['DailyRecovery', 'Partition', 'daily_recovery', 'current_recovery', 'announcement_lock', 'serial_proxy_limit']


def announcement_lock():
    """One crawl at a time across manual, daily and independent workers."""
    PATH.runtime.mkdir(parents=True, exist_ok=True)
    return portalocker.Lock(str(PATH.runtime / 'announcement-download.lock'), mode='a', timeout=0)


class Partition(TypedDict):
    exchange: str
    date: int
    proxies: list[str]


def serial_proxy_limit() -> int:
    limit = MACHINE.preference('project', 'announcement_recovery_max_proxies', default=5)
    if type(limit) is not int or limit < 0:
        Logger.warning('Invalid announcement_recovery_max_proxies, using 5')
        return 5
    return limit


class DailyRecovery:
    """Track first-pass work so even a pool setup error leaves a precise retry scope."""

    def __init__(self) -> None:
        self.pending: dict[str, FetcherTask] = {}
        self.tried: dict[str, set[str]] = {}
        self.updated: dict[str, tuple[list[int], int]] = {}
        self.pool: AsyncAdaptiveProxyPool | None = None
        self.process: subprocess.Popen[bytes] | None = None
        self.directory: Path | None = None
        self.unit: str | None = None

    def _partition(self, task: FetcherTask, limit: int) -> Partition:
        proxies: list[str] = []
        if limit and self.pool is not None and task.url in self.pool.proxies:
            candidates = [p for p in self.pool.proxies[task.url] if p.valid]
            tried = self.tried.get(task.title, set())
            candidates.sort(key=lambda p: (p.url in tried, p.stats['error']))
            proxies = [p.url for p in candidates[:limit]]
        return Partition(exchange=task.exchange.value, date=task.start, proxies=proxies)

    def jobs(self) -> list[Partition]:
        """Use the same serial retry policy in the scheduled run and daily recovery."""
        limit = serial_proxy_limit()
        jobs = [self._partition(task, limit) for task in self.pending.values()]
        return sorted(jobs, key=lambda job: (-job['date'], job['exchange']))

    def start(self) -> bool:
        if not self.pending:
            return False
        try:
            jobs = self.jobs()
            PATH.runtime.mkdir(parents=True, exist_ok=True)
            folder = Path(mkdtemp(prefix='announcement-', dir=PATH.runtime))
            self.directory = folder
            (folder / 'jobs.json').write_text(json.dumps(jobs), encoding='utf-8')
            # curl also reads proxy variables independently of the Python session.
            env = {k: v for k, v in os.environ.items()
                   if k.lower() not in {'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy'}}
            # A service cgroup outlives the script's session and is killed on
            # unit shutdown. Hand off to a separate user unit in that case.
            managed = 'LEARNDL_MANAGED_RUN' in env
            if sys.platform == 'linux' and 'INVOCATION_ID' in env:
                self.unit = f'learndl-{folder.name}.service'
            for key in list(env):
                if key.startswith('LEARNDL_') and (key.endswith('_FD') or key.endswith('_FDS')
                                                  or key in ('LEARNDL_MANAGED_RUN', 'LEARNDL_LOCK_GROUP')):
                    del env[key]
            command = [sys.executable, '-m', 'src.ops.announcement_recovery']
            if self.unit:
                command.extend(['--dispatch', self.unit])
            if managed:
                command.append('--managed')
            self.process = subprocess.Popen(
                [*command, str(folder)], start_new_session=True,
                cwd=PATH.main, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return True
        except Exception as exc:
            Logger.warning(f'Announcement recovery could not start ({type(exc).__name__})')
            return False

    def finish(self) -> None:
        """Leave a running worker its directory, including for a late atomic result."""
        if self.directory is None:
            return
        result = self.directory / 'result.json'
        try:
            if self.process is not None:
                exit_code = self.process.poll()
                if result.is_file():
                    report = json.loads(result.read_text(encoding='utf-8'))
                    Logger.conclude(report['summary'], level='info' if report['ok'] else 'warning')
                elif exit_code is None or (self.unit and exit_code == 0):
                    identity = self.unit or f'PID {self.process.pid}'
                    Logger.conclude(
                        f'Announcement recovery still running ({identity}, '
                        f'{len(self.pending)} partitions submitted). Final result: {result}', level='info',
                    )
                    return
                else:
                    missing = [task.title for task in self.pending.values() if not task.should_be_skipped]
                    Logger.conclude(
                        f'Announcement recovery ended without a result (exit {exit_code}), '
                        f'still missing: {", ".join(missing) or "none"}', level='warning',
                    )
        except Exception as exc:
            Logger.conclude(f'Announcement recovery result unavailable ({type(exc).__name__})', level='warning')
            return
        try:
            (self.directory / 'jobs.json').unlink(missing_ok=True)
            result.unlink(missing_ok=True)
            self.directory.rmdir()
        except OSError as exc:
            Logger.warning(f'Announcement recovery cleanup failed ({type(exc).__name__})')


current_recovery: ContextVar[DailyRecovery | None] = ContextVar('announcement_recovery', default=None)


@contextmanager
def daily_recovery():
    recovery = DailyRecovery()
    token = current_recovery.set(recovery)
    try:
        yield
    finally:
        current_recovery.reset(token)
        recovery.finish()
