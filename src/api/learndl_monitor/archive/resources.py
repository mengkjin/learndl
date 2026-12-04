"""Sample CPU and memory for the archive's registered service process trees."""
from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import time

import psutil

__all__ = ['ServiceProcess', 'ServiceUsage', 'sample_service_usage']


@dataclass(frozen=True)
class ServiceProcess:
    service: str
    pid: int
    created: float


@dataclass(frozen=True)
class ServiceUsage:
    service: str
    pid: int
    created: float
    cpu_percent: float | None
    rss_bytes: int | None
    measured_processes: int
    process_count: int


def _tree(root: psutil.Process, service_pids: set[int]) -> list[psutil.Process]:
    processes = [root]
    for process in processes:
        with suppress(psutil.Error, OSError):
            # Separately reported services can be descendants of the archive process.
            processes.extend(child for child in process.children() if child.pid not in service_pids)
    return processes


def _cpu_seconds(process: psutil.Process) -> float:
    times = process.cpu_times()
    return times.user + times.system


def sample_service_usage(services: list[ServiceProcess], *, interval: float = 0.2) -> list[ServiceUsage]:
    """Measure services in one interval. CPU uses 100% for one logical core."""
    service_pids = {item.pid for item in services}
    samples: list[tuple[ServiceProcess, list[psutil.Process]]] = []
    before: dict[int, tuple[float, float]] = {}
    for target in services:
        try:
            root = psutil.Process(target.pid)
            if root.create_time() != target.created:
                continue
        except (psutil.Error, OSError):
            continue
        processes = _tree(root, service_pids)
        samples.append((target, processes))
        for process in processes:
            with suppress(psutil.Error, OSError):
                before[process.pid] = (_cpu_seconds(process), time.monotonic())

    if before:
        time.sleep(interval)
    usage = []
    for target, processes in samples:
        cpu = 0.
        rss = measured = 0
        for process in processes:
            baseline = before.get(process.pid)
            if baseline is None:
                continue
            first, started = baseline
            try:
                last = _cpu_seconds(process)
                elapsed = time.monotonic() - started
                resident = process.memory_info().rss
                if not process.is_running() or last < first or elapsed <= 0:
                    continue
            except (psutil.Error, OSError):
                continue
            cpu += 100 * (last - first) / elapsed
            rss += resident
            measured += 1
        usage.append(ServiceUsage(target.service, target.pid, target.created,
                                  round(cpu, 2) if measured else None, rss if measured else None,
                                  measured, len(processes)))
    return usage
