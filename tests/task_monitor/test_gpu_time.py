"""Regression coverage for GPU time accounting, publication and safe recovery."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from typing import Literal
import unittest
from unittest.mock import MagicMock, patch

from src.automation.scheduling import gpu_accounting as accounting
from src.shared.resource.gpu_ledger import DAY, HOUR, Ledger, Observation, day_start, integrate
from src.shared.resource.host import GPUUsage, ResourceSnapshot

__all__ = ['GPUTimeTest']

_CARD = 'GPU-abcd'
_OTHER = 'GPU-1abcd'
_RUN = 'a' * 32
_SECOND = 'b' * 32
_ANCHOR = day_start(1_800_000_000)


def _sample(at: int, level: float | None = 4, *, boot: str = 'first', monotonic: float | None = None,
            state: Literal['single', 'shared', 'idle', 'unknown'] = 'single',
            runs: tuple[str, ...] = (_RUN,), eligible: bool = False, reason: str = '') -> Observation:
    return Observation(at, float(at) if monotonic is None else monotonic, boot, _CARD, 0,
                       level, 100.0, state, runs, reason, eligible=eligible)


def _record(ledger: Ledger, *samples: Observation) -> None:
    for sample in samples:
        ledger.record([sample], at=sample.at, monotonic=sample.monotonic, boot=sample.boot)


class GPUTimeTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def test_cap_clipping_and_single_shared_totals(self):
        rows = [_sample(0, 20), _sample(30, 80, state='shared', runs=(_RUN, _SECOND)), _sample(120, 98)]
        full = integrate(rows, 0, 120)
        self.assertEqual(full['seconds'], {'single': 30, 'shared': 60, 'idle': 0, 'unknown': 0, 'missing': 30})
        self.assertEqual(full['run_seconds'], {_RUN: 90, _SECOND: 60})
        self.assertEqual(full['utilization_seconds'], 30 * 20 + 60 * 80)
        self.assertEqual(full['peak_mib'], 100)
        clipped = integrate(rows, 10, 100)
        self.assertEqual(clipped['seconds']['single'], 20)
        self.assertEqual(clipped['seconds']['missing'], 10)
        self.assertEqual(integrate(rows, 0, 150)['seconds']['missing'], 60)

    def test_low_run_requires_five_contiguous_minutes_and_positive_evidence(self):
        rows = [_sample(i, 1, eligible=i >= 60) for i in range(0, 331, 30)]
        first = integrate(rows, 0, 180)
        self.assertEqual((first['low_seconds'], first['investigate_seconds']), (180, 120))
        no_evidence = integrate([replace(row, eligible=False) for row in rows], 0, 330)
        self.assertEqual((no_evidence['low_seconds'], no_evidence['investigate_seconds']), (330, 0))
        with_gap = [replace(row, utilization=None, reason='metrics_unavailable') if row.at == 150 else row for row in rows]
        interrupted = integrate(with_gap, 0, 330)
        self.assertEqual(interrupted['low_seconds'], 0)
        self.assertEqual(interrupted['reasons'], {'metrics_unavailable': 30})

    def test_reboot_clock_and_partial_observation_are_missing(self):
        rows = [_sample(0), _sample(30, boot='second'), _sample(60, boot='second', monotonic=200),
                _sample(90, None, boot='second', monotonic=230, reason='driver_timeout'),
                _sample(120, boot='second', monotonic=260)]
        data = integrate(rows, 0, 120)
        self.assertEqual(data['seconds']['missing'], 90)
        self.assertEqual(data['reasons'], {'restart': 30, 'clock_change': 30, 'driver_timeout': 30})

    def test_sealed_hour_and_day_retention_and_recovery(self):
        ledger = Ledger(self.root / 'live' / 'ledger.sqlite')
        boundary = _ANCHOR + DAY
        _record(ledger, _sample(boundary - 30), _sample(boundary), _sample(boundary + 30),
                _sample(boundary + HOUR + 360))
        source = ledger.windows(_ANCHOR, boundary + HOUR)
        end_of_day = [window for window in source if window['end'] - window['start'] == DAY][0]
        self.assertEqual(end_of_day['start'], _ANCHOR)
        self.assertEqual(end_of_day['seconds']['single'], 30)
        self.assertEqual(sum(end_of_day['seconds'].values()), DAY)
        self.assertEqual(sum(window['seconds']['single'] for window in source
                             if window['end'] - window['start'] == HOUR), 120)
        restored = Ledger(self.root / 'restored' / 'ledger.sqlite')
        self.assertEqual(restored.restore(source), len(source))
        self.assertEqual(restored.restore(source), 0)
        reworked = [window.copy() for window in source]
        for window in reworked:
            window['revision'] += 1
        self.assertEqual(restored.restore(reworked), len(source))
        self.assertEqual(restored.restore(source), 0)
        ledger.mark_published(_ANCHOR, [])
        self.assertIn(_ANCHOR, ledger.pending_days())
        ledger.mark_published(_ANCHOR, ledger.windows(_ANCHOR, boundary))
        self.assertNotIn(_ANCHOR, ledger.pending_days())

        expired = Ledger(self.root / 'expired' / 'ledger.sqlite')
        _record(expired, _sample(_ANCHOR), _sample(_ANCHOR + 30), _sample(_ANCHOR + HOUR + 360),
                _sample(_ANCHOR + 91 * DAY))
        with sqlite3.connect(expired.path) as db:
            self.assertEqual(db.execute('SELECT count(*) FROM draws WHERE at<?', (_ANCHOR + DAY,)).fetchone(), (0,))
        self.assertTrue(expired.windows(_ANCHOR, _ANCHOR + HOUR))

    def test_hour_uses_next_verified_observation_even_after_long_outage(self):
        ledger = Ledger(self.root / 'outage.sqlite')
        boundary = _ANCHOR + HOUR
        _record(ledger, _sample(boundary - 30), _sample(boundary + 3 * HOUR))
        hours = ledger.windows(_ANCHOR, boundary + 2 * HOUR)
        self.assertEqual(len(hours), 2)
        self.assertEqual([window['seconds']['single'] for window in hours], [30, 30])
        self.assertEqual(hours[1]['seconds']['missing'], HOUR - 30)

    def test_duplicate_cards_and_observations_are_duration_safe(self):
        ledger = Ledger(self.root / 'ledger.sqlite')
        for offset in (0, 30, HOUR + 360):
            a = _sample(_ANCHOR + offset)
            b = replace(a, uuid=_OTHER, index=1)
            for _ in range(2):
                ledger.record([a, b], at=a.at, monotonic=a.monotonic, boot=a.boot)
        hours = ledger.windows(_ANCHOR, _ANCHOR + HOUR)
        self.assertEqual(len(hours), 2)
        self.assertEqual([row['seconds']['single'] for row in hours], [90, 90])

    def test_identity_matching_rejects_reused_pid_and_wrong_group(self):
        run: accounting._Run = {'id': _RUN, 'stage': 'fit',
               'scope': {'pid': 101, 'process_created': 50.0, 'uid': 1000, 'runner_pid': 99}}
        observed = MagicMock(create_time=MagicMock(return_value=60.0), status=MagicMock(return_value='running'))
        observed.uids.return_value.real = 1000
        root = MagicMock(create_time=MagicMock(return_value=50.0), pid=101)
        root.uids.return_value.real = 1000
        with (patch.object(accounting.psutil, 'Process', side_effect=lambda pid: root if pid == 101 else observed),
              patch.object(accounting.os, 'getpgid', return_value=101) as groups,
              patch.object(accounting, 'in_run_scope', return_value=True)):
            self.assertEqual(accounting._owner(102, [run], 100), run)
            observed.create_time.side_effect = [60.0, 101.0]
            self.assertIsNone(accounting._owner(102, [run], 100))
            observed.create_time.side_effect = None
            groups.side_effect = lambda pid: pid
            self.assertIsNone(accounting._owner(102, [run], 100))

    def test_shared_snapshot_sync_guest_and_lock_skip(self):
        folder = self.root / 'share'
        runtime = self.root / 'runtime'
        ledger_path = runtime / 'gpu_time/ledger.sqlite'
        devices = (GPUUsage('0', 'A', 500., 2048., 5., _CARD, 45., 57.),
                   GPUUsage('1', 'B', 350., 2048., 20., _OTHER))
        with (patch.object(accounting, 'boot_id', return_value='first'),
              patch.object(accounting, '_processes', return_value=({_CARD: {101}, _OTHER: set()}, True, 100)) as probe,
              patch.object(accounting, '_owner', return_value={'id': _RUN, 'scope': {}, 'stage': 'load'}),
              patch.object(accounting.time, 'monotonic', side_effect=[0., 30., 420.])):
            for offset in (HOUR - 60, HOUR - 30, HOUR + 360):
                snapshot = ResourceSnapshot(_ANCHOR + offset, None, None, None, devices, ())
                self.assertTrue(accounting.collect_gpu_time(snapshot, runtime, folder, 'srv'))
            self.assertEqual(probe.call_count, 3)
        now = _ANCHOR + HOUR + 500
        admin = accounting.gpu_history(folder, 'srv', 1, now=now, guest=False)
        guest = accounting.gpu_history(folder, 'srv', 1, now=now, guest=True)
        self.assertTrue(admin['trace'])
        self.assertEqual(admin['devices'], {_OTHER: 1, _CARD: 0})
        self.assertEqual(len(admin['rows']), 1)
        self.assertEqual(admin['rows'][0]['run_seconds'], {_RUN: 60})
        self.assertEqual(admin['rows'][0]['stage_seconds'], {'load': 60})
        other = accounting.gpu_history(folder, 'srv', 1, now=now, guest=False, device=_OTHER)
        self.assertEqual(other['rows'][0]['seconds']['idle'], 60)
        self.assertNotIn(_RUN, json.dumps(guest))
        package = accounting.export_gpu_history(runtime, 'srv', _ANCHOR, now)
        self.assertNotIn('watts', json.dumps(package))
        self.assertEqual(accounting.restore_gpu_history(self.root / 'new-runtime', 'srv', package), 2)
        self.assertEqual(accounting.restore_gpu_history(self.root / 'new-runtime', 'srv', package), 0)
        with self.assertRaises(ValueError):
            accounting.restore_gpu_history(self.root / 'new-runtime', 'other', package)
        with self.assertRaises(ValueError):
            accounting.export_gpu_history(runtime, 'other', _ANCHOR, now)
        with (sqlite3.connect(ledger_path) as db, patch.object(accounting, 'boot_id', return_value='first'),
              patch.object(accounting, '_processes', return_value=({}, True, 100))):
            db.execute('BEGIN EXCLUSIVE')
            self.assertFalse(accounting.collect_gpu_time(snapshot, runtime, folder, 'srv'))

    def test_out_of_order_syncthing_revisions_and_guest_noise(self):
        folder = self.root / 'sync'
        folder.mkdir()
        at = _ANCHOR + HOUR
        base = integrate([_sample(_ANCHOR), _sample(_ANCHOR + 30)], _ANCHOR, at)
        path = folder / f'{_ANCHOR}.json'

        def write(window):
            path.write_text(json.dumps({'schema': 1, 'host': 'srv', 'day': _ANCHOR, 'rows': [window]}))

        for revision, expected in ((2, 2), (1, 2), (3, 3)):
            write({**base, 'revision': revision})
            data = accounting.gpu_history(folder, 'srv', 1, now=at + 200, guest=True)
            self.assertEqual(data['end'] - data['start'], DAY)
            self.assertEqual(data['rows'][0]['revision'], expected)
        path.unlink()
        self.assertEqual(accounting.gpu_history(folder, 'srv', 1, now=at, guest=True)['rows'][0]['revision'], 3)

    def test_waiting_evidence_requires_same_device_and_live_queued_request(self):
        runtime = self.root / 'runtime'
        scheduler = runtime / 'scheduling'
        scheduler.mkdir(parents=True)
        with sqlite3.connect(scheduler / 'runs.sqlite') as db:
            db.execute('CREATE TABLE runs (id TEXT PRIMARY KEY, data TEXT)')
            run = {'phase': 'queued', 'version': 'current'}
            db.execute('INSERT INTO runs VALUES (?,?)', (_RUN, json.dumps(run)))
        snapshot = ResourceSnapshot(120, None, None, None,
                                    (GPUUsage('2', 'C', 0., 2048., 1., _CARD),), ())
        evidence = {'queued_id': _RUN, 'version': 'current', 'cuda_visible': '2', 'checked_at': 110}
        self.assertEqual(accounting._eligible(runtime, evidence, snapshot, 120), _CARD)
        self.assertIsNone(accounting._eligible(runtime, evidence, snapshot, 150))
        self.assertIsNone(accounting._eligible(runtime, {**evidence, 'cuda_visible': '0'}, snapshot, 120))
        with sqlite3.connect(scheduler / 'runs.sqlite') as db:
            db.execute('UPDATE runs SET data=?', (json.dumps({**run, 'blocked_by': 'maintenance'}),))
        self.assertIsNone(accounting._eligible(runtime, evidence, snapshot, 120))

    def test_disk_full_and_collection_disable_preserve_published_history(self):
        folder, runtime = self.root / 'share', self.root / 'runtime'
        snapshot = ResourceSnapshot(_ANCHOR, None, None, None, (), (), 'driver_timeout')
        with (patch.object(accounting, 'boot_id', return_value='first'),
              patch.object(accounting.Ledger, 'record', side_effect=sqlite3.OperationalError('disk full'))):
            self.assertFalse(accounting.collect_gpu_time(snapshot, runtime, folder, 'srv'))
        self.assertFalse(folder.exists())
        (runtime / 'gpu_time').mkdir(parents=True)
        (runtime / 'gpu_time' / 'disabled').touch()
        with patch.object(accounting, 'boot_id') as boot:
            self.assertFalse(accounting.collect_gpu_time(snapshot, runtime, folder, 'srv'))
            boot.assert_not_called()
