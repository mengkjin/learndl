"""Calculate factor values in an isolated continuous maintenance subprocess."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
import json
import os
from multiprocessing.connection import Connection
from time import perf_counter, time_ns
from typing import Literal

import pandas as pd

from src.ops.financial_replay_admission import REPLAY_GENERATION_ENV
from src.ops.tasks.launch import capture_launch
from src.res.factor.calculator.family_timings import TimingKey, TimingSample

__all__ = ['ReplayIdentity', 'replay_identity', 'Activity', 'DayTiming', 'Profile', 'Value', 'run_worker']

type Profile = Literal['financial', 'formula', 'formula_minute', 'minute', 'correlations', 'umr', 'holding']


@dataclass(frozen=True)
class ReplayIdentity:
    commit: str
    dirty: bool | None
    inputs: str
    earnings: str = ''


def replay_identity(profile: Profile) -> ReplayIdentity:
    """Bind each interpreter to its checkout and the loaded financial inputs."""
    from src.proj import PATH

    inputs = ''
    earnings = ''
    if profile in ('financial', 'formula', 'formula_minute'):
        from src.data.loader import INDI
        from src.data.loader.financial_earnings import earnings_review
        from src.data.loader.financial_versions import active_financial_versions

        earnings = earnings_review().digest
        supplements = INDI.supplements
        if supplements is None:
            raise RuntimeError('Financial supplements unavailable for replay')
        if profile == 'financial' and supplements.recovered is None:
            raise RuntimeError('Full financial replay requires recovered Feather statements')
        source_inputs = supplements.replay_inputs()
        versions = active_financial_versions()
        if versions is not None:
            from src.ops.financial_version_replay import (
                _ADJUSTED_BASE, _MOUNTED_ROOT, _cne5_sources, financial_snapshot_digest,
            )

            source_inputs['version_policy'] = versions.digest
            source_inputs['versioned_source'] = financial_snapshot_digest()
            source_inputs['full_cne5_v1'] = json.dumps(_cne5_sources(), sort_keys=True)
            if _ADJUSTED_BASE.is_dir() and os.environ.get(REPLAY_GENERATION_ENV) == _MOUNTED_ROOT:
                from pathlib import Path

                from src.ops.maintenance_jobs.financial_consensus import report_digest
                from src.ops.maintenance_jobs.financial_price_history import history_sources

                policy = (Path(_MOUNTED_ROOT) / 'comparison.json').read_bytes()
                comparison = json.loads(policy)
                sources = history_sources(_ADJUSTED_BASE / 'first240.zip', asof=comparison['review_asof'])
                source_inputs['price_history'] = json.dumps(sources, sort_keys=True)
                evidence = PATH.resource / 'default_data' / 'supplement' / 'adjfactor' / 'records.json'
                source_inputs['analyst_reports'] = report_digest(comparison['through'])
                source_inputs['adjustment_policy'] = sha256(policy).hexdigest()
                source_inputs['adjustment_evidence'] = sha256(evidence.read_bytes()).hexdigest()
        inputs = sha256(json.dumps(source_inputs, sort_keys=True).encode()).hexdigest()
    launch = capture_launch(PATH.main)
    return ReplayIdentity(launch['commit'], launch['dirty'], inputs, earnings)


@dataclass(frozen=True)
class Activity:
    """Worker location for diagnostics, independent of the acknowledgement protocol."""

    phase: Literal['preparing', 'calculating', 'failed']
    day: int | None
    name: str = ''
    error: str = ''


@dataclass(frozen=True)
class Value:
    day: int
    name: str
    frame: pd.DataFrame | None
    error: str = ''


@dataclass(frozen=True)
class DayTiming:
    day: int
    families: tuple[TimingSample, ...]
    shared_seconds: float
    elapsed_seconds: float
    cold: bool
    peak_bytes: int


class _StopWorker(Exception):
    """The parent requested a stop at a boundary or closed the connection."""


def run_worker(fd: int, profile: Profile, threads: int, *, legacy_financial_inputs: bool = False) -> None:
    """Read dated plans and acknowledge safe boundaries before advancing."""
    if not legacy_financial_inputs:
        _run_worker(fd, profile, threads)
        return

    from src.data.loader.financial_data import financial_replay_legacy_inputs

    with financial_replay_legacy_inputs():
        _run_worker(fd, profile, threads)


def _run_worker(fd: int, profile: Profile, threads: int) -> None:
    import torch

    from src.data.loader import DATAVENDOR, financial_observation_cache
    from src.data.loader.financial_data import financial_conflict_context
    from src.data.loader.pit_windows import replay_windows
    from src.ops.maintenance_jobs.financial_archive import replay_conflict_archive
    from src.proj import CALENDAR, Logger
    from src.res.factor.calculator.factor_calc import existing_factor_inputs
    from src.res.factor.calculator import FactorCalculator
    from src.res.factor.calculator.factor_families import factor_family
    from src.res.factor.defs.stock.level0.highfreq.hf_correlation import shared_correlation_window
    from src.res.factor.defs.stock.level0.fundamental.valuation_static import _replay_valuation_cache
    from src.shared.resource.memory import hwm_bytes, rss_bytes

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(threads)
    # Resolve lazy definitions before certifying this checkout to the coordinator.
    FactorCalculator.import_definitions()
    identity = replay_identity(profile)
    if profile == 'financial' and os.environ.get(REPLAY_GENERATION_ENV):
        from src.ops.financial_version_replay import _ADJUSTED_BASE, _MOUNTED_ROOT
        from src.ops.maintenance_jobs.financial_bse import verify_visible
        from src.proj import PATH

        if os.environ[REPLAY_GENERATION_ENV] == _MOUNTED_ROOT and _ADJUSTED_BASE.is_dir():
            verify_visible(_ADJUSTED_BASE, PATH.data)
    Logger.stdout(f'Factor replay worker launch | {identity}', vb_level=0)
    summaries = {}
    cold = True
    waiting = 0.0

    with Connection(fd) as channel:
        def await_command():
            nonlocal waiting
            started = perf_counter()
            try:
                command = channel.recv()
            except (EOFError, ConnectionError) as exc:
                raise _StopWorker from exc
            waiting += perf_counter() - started
            if command is None:
                raise _StopWorker
            return command

        def elapsed() -> float:
            return perf_counter() - waiting

        def boundary(event: object = None) -> None:
            try:
                channel.send(event)
            except (EOFError, ConnectionError) as exc:
                raise _StopWorker from exc
            if await_command() is not True:
                raise RuntimeError('Invalid factor replay work acknowledgement')

        next_snapshot = elapsed() + 1.

        def after_snapshot() -> None:
            """Offer the existing park/stop handshake between completed PIT reads."""
            nonlocal next_snapshot
            if elapsed() >= next_snapshot:
                boundary()
                next_snapshot = elapsed() + 1.

        day: int | None = None
        name = ''
        try:
            channel.send(identity)
            archive = replay_conflict_archive() if profile == 'financial' else nullcontext()
            hook = after_snapshot if profile == 'financial' else None
            indexed = profile == 'financial' and bool(os.environ.get(REPLAY_GENERATION_ENV))
            windows = replay_windows(after_snapshot) if indexed else nullcontext()
            valuation = _replay_valuation_cache() if indexed else nullcontext()
            with archive, existing_factor_inputs(), financial_observation_cache(after_snapshot=hook), windows, valuation:
                while True:
                    day, names = await_command()
                    if not isinstance(day, int):
                        raise RuntimeError('Invalid factor replay work date')
                    name = ''
                    channel.send(Activity('preparing', day))
                    started = elapsed()
                    factors = [FactorCalculator.get(name) for name in names]
                    if profile in ('minute', 'formula_minute', 'formula'):
                        keep = set(map(int, CALENDAR.trailing(day, 20, 'td')))
                        for collection in DATAVENDOR.MKLINE.pl_collections.values():
                            collection.retain_dates(keep)
                    DATAVENDOR.data_storage_control()
                    window = (shared_correlation_window(summaries, day, factors, boundary)
                              if profile == 'correlations' else nullcontext())
                    timings = []
                    with window:
                        shared_seconds = elapsed() - started
                        # Preserve callers' existing factor order within each date.
                        for family, members in groupby(factors, lambda factor: factor_family(factor.factor_name)):
                            group = list(members)
                            selected = tuple(factor.factor_name for factor in group)
                            family_start = elapsed()
                            success = True
                            with family.context(day, selected):
                                for factor in group:
                                    name = factor.factor_name
                                    channel.send(Activity('calculating', day, name))
                                    try:
                                        with financial_conflict_context(name, factor_day=day):
                                            frame = factor.validate_value(factor(day), day, strict=True)
                                    except (FileNotFoundError, ValueError) as exc:
                                        if profile != 'holding':
                                            raise
                                        success = False
                                        boundary(Value(day, factor.factor_name, None, str(exc)))
                                    else:
                                        boundary(Value(day, factor.factor_name, frame))
                                        del frame
                            if success:
                                key = TimingKey.for_family(group[0].level, 'process', family, selected)
                                timings.append(TimingSample(key, elapsed() - family_start, time_ns()))
                    channel.send(DayTiming(day, tuple(timings), shared_seconds, elapsed() - started, cold,
                                           hwm_bytes() or rss_bytes()))
                    cold = False
                    day, name = None, ''
        except (_StopWorker, BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            try:
                channel.send(Activity('failed', day, name, f'{type(exc).__name__}: {exc}'[:1000]))
            except ConnectionError:
                pass
            raise
