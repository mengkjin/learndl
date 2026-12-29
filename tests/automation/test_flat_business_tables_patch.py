"""Exercise the physical data migration without creating a production attempt."""
from __future__ import annotations

import csv
import io
import json
import os
import shutil
import sqlite3
import subprocess
import tarfile
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.parquet as parquet

from src.api.task_monitor import patch_progress
from src.ops import version_patch
from src.ops.paths import ROOT
from src.ops.version_patch import Context, load_patch_support
from src.proj.db.io.output_lock import output_lock

MIGRATION = load_patch_support('0.8.20', 'flat_tables')


class FlatBusinessTablesPatchTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name).resolve()
        self.data = self.base / 'data'
        self.data.mkdir()
        self.state = self.base / 'version_patch' / 'flat-tables-0.8.20'
        self.ctx = self._context('first')

    def _context(self, attempt: str) -> Context:
        folder = self.base / 'version_patch' / 'attempts' / attempt
        backup = folder / 'backup'
        backup.mkdir(parents=True)
        return Context(ROOT, '0.8.19', '0.8.20', folder / 'patch.log', backup)

    def _path(self, relative: str) -> Path:
        path = self.data / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _factor(self, key: str, *, valid: bool = True) -> Path:
        path = self._path(f'Export/stock_factor/{key}/2024/{key}.20240104.feather')
        frame = pd.DataFrame({key: [0.0, -0.0, np.inf, np.nan]})
        if valid:
            frame.index = pd.Index([600_816, 1, 302_132, 1], dtype='int32', name='secid')
        feather.write_feather(frame, path)
        return path

    def test_migrates_applies_raw_keys_and_preserves_exceptions(self):
        factor = self._factor('sample')
        bad = self._factor('cfev', valid=False)
        old_clean = self._path('Export/stock_factor/clean/2024/clean.20240104.feather')
        feather.write_feather(pd.DataFrame({'secid': [17], 'clean': [3.5]}), old_clean)
        report = self._path('DataBase/DB_analyst/report/2024/report.20240104.feather')
        frame = pd.DataFrame({'secid': [2, 1], 'report_title': ['A', 'B'], 'report_date': [20240104, 20240104]},
                             index=pd.Index([7, 9]))
        feather.write_feather(frame, report)
        covariance = self._path('DataBase/DB_models/tushare_cne5_cov/2024/tushare_cne5_cov.20240104.feather')
        feather.write_feather(pd.DataFrame({'index': ['b', 'a'], 'a': [1.0, 2.0], 'b': [2.0, 1.0]}), covariance)
        portfolio = self._path('Export/trading_portfolio/demo/demo.20240104.feather')
        feather.write_feather(pd.DataFrame({'Unnamed: 0': [0, 1], 'secid': [2, 1], 'weight': [0.5, 0.5]}), portfolio)
        suspicious = self._path('Export/trading_portfolio/demo/demo.20240105.feather')
        feather.write_feather(pd.DataFrame({'Unnamed: 0': [1, 0], 'secid': [2, 1], 'weight': [0.5, 0.5]}), suspicious)
        financial = self._path('DataBase/DB_financial/income/2024/income.20241231.feather')
        feather.write_feather(pd.DataFrame({'profit': [5.0]}, index=pd.Index([6], name='secid')), financial)
        ambiguous = self._path('DataBase/DB_models/weights/2024/weights.20240104.feather')
        indexed = pd.DataFrame({'weight': [1, 3]}, index=pd.Index([9, 8]))
        feather.write_feather(indexed, ambiguous)
        retired = self._path('DataBase/DB_trade_js/day/2024/day.20240104.feather')
        feather.write_feather(pd.DataFrame({'volume': [3]}, index=pd.Index([6], name='secid')), retired)
        guarded = self._path('Export/stock_factor/linked/2024/linked.20240104.feather')
        os.link(factor, guarded)
        initial = factor.read_bytes()
        untouched = tuple((path, path.stat().st_ino, path.read_bytes())
                          for path in (bad, old_clean, financial, suspicious, ambiguous, guarded))
        # Both paths in the hard-linked pair are protected. Use a standalone
        # copy to check migration separately.
        migrated = self._factor('standalone')
        migrated_original = migrated.read_bytes()
        stats = MIGRATION.scan(self.data, self.base / 'preview')
        self.assertEqual(stats, {'clean': 1, 'planned': 5, 'protected': 3, 'unresolved': 3})
        self.assertEqual(factor.read_bytes(), initial)
        self.assertFalse(self.state.exists())

        MIGRATION.apply(self.data, self.ctx)
        self.assertTrue(MIGRATION.verify(self.data, self.ctx))
        raw = feather.read_table(migrated)
        self.assertEqual(raw.column_names, ['secid', 'standalone'])
        self.assertEqual(raw['secid'].type, pa.int32())
        self.assertEqual(raw['secid'].to_pylist(), [600_816, 1, 302_132, 1])
        self.assertEqual(np.signbit(raw['standalone'].to_numpy()[:3]).tolist(), [False, True, False])
        self.assertEqual(raw['standalone'].null_count, 1)
        self.assertEqual(json.loads(raw.schema.metadata[b'pandas'])['index_columns'], [])
        self.assertEqual(feather.read_table(covariance)['factor_name'].to_pylist(), ['b', 'a'])
        self.assertEqual(feather.read_table(portfolio).column_names, ['secid', 'weight'])
        self.assertEqual(feather.read_table(report).column_names, ['secid', 'report_title', 'report_date'])
        self.assertEqual(feather.read_table(retired)['secid'].to_pylist(), [6])
        for path, inode, original in untouched:
            self.assertEqual(path.stat().st_ino, inode)
            self.assertEqual(path.read_bytes(), original)
        backup = self.ctx.backup_dir / 'originals' / migrated.relative_to(self.data)
        self.assertEqual(backup.read_bytes(), migrated_original)
        exceptions = (self.ctx.backup_dir / 'storage-exceptions.csv').read_text()
        for path in (bad, suspicious, ambiguous, guarded, financial):
            self.assertIn(str(path.relative_to(self.data)), exceptions)

        inode = migrated.stat().st_ino
        retry = self._context('second')
        MIGRATION.apply(self.data, retry)
        self.assertTrue(MIGRATION.verify(self.data, retry))
        self.assertEqual(migrated.stat().st_ino, inode)
        self.assertFalse((retry.backup_dir / 'originals').exists())

    def test_legacy_archive_members_migrate_with_original_labels_and_metadata(self):
        target = self._path('Export/factor_model_account/model/example.tar.gz')
        metadata = b'{"title":"archive"}'
        payload = io.BytesIO()
        frame = pd.DataFrame({'amount': [9.5]}, index=pd.Index([7], name='secid'))
        feather.write_feather(frame, payload)
        with tarfile.open(target, 'w:gz') as stream:
            for name, content in [('basic', payload.getvalue()), ('meta.json', metadata)]:
                item = tarfile.TarInfo(name)
                item.mode = 0o640
                item.mtime = 3421
                item.size = len(content)
                stream.addfile(item, io.BytesIO(content))
        original = target.read_bytes()
        frozen = self._path('Export/factor_model_account/.backup/example.tar.gz')
        frozen.write_bytes(original)

        MIGRATION.apply(self.data, self.ctx)
        self.assertTrue(MIGRATION.verify(self.data, self.ctx))
        self.assertEqual(frozen.read_bytes(), original)
        with (self.ctx.backup_dir / 'storage-exceptions.csv').open(newline='') as stream:
            exception = next(csv.DictReader(stream))
        self.assertEqual(exception['path'], frozen.relative_to(self.data).as_posix())
        self.assertEqual(exception['status'], 'protected')
        self.assertIn('hidden snapshot', exception['reason'])
        with tarfile.open(target, 'r:*') as stream:
            self.assertEqual(stream.getnames(), ['basic', 'meta.json'])
            self.assertEqual(stream.getmember('basic').mtime, 3421)
            self.assertEqual(stream.getmember('basic').mode, 0o640)
            member = stream.extractfile('basic')
            meta = stream.extractfile('meta.json')
            assert member is not None and meta is not None
            with member, meta:
                self.assertEqual(feather.read_table(io.BytesIO(member.read())).to_pylist(), [{'secid': 7, 'amount': 9.5}])
                self.assertEqual(meta.read(), metadata)
        MIGRATION.restore_one(self.data, self.state, target.relative_to(self.data))
        self.assertEqual(target.read_bytes(), original)

    def test_readonly_preflight_refreshes_cached_inventory(self):
        original = self._factor('removed')
        state = self.base / 'read-only'
        self.assertEqual(MIGRATION.scan(self.data, state), {'planned': 1})
        original.unlink()
        self._factor('replacement', valid=False)
        self.assertEqual(MIGRATION.scan(self.data, state), {'unresolved': 1})
        evidence = (state / 'storage-exceptions.csv').read_text()
        self.assertIn('replacement.20240104.feather', evidence)
        self.assertNotIn('removed.20240104.feather', evidence)

    def test_resume_after_replace_before_success_receipt(self):
        target = self._factor('interrupted')
        original = target.read_bytes()
        real_publish = MIGRATION._publish

        def interrupt(path, row):
            real_publish(path, row)
            raise InterruptedError('killed after atomic replace')

        with patch.object(MIGRATION, '_publish', side_effect=interrupt):
            with self.assertRaises(InterruptedError):
                MIGRATION.apply(self.data, self.ctx)
        self.assertNotEqual(target.read_bytes(), original)
        with sqlite3.connect(self.state / 'inventory.sqlite3') as db:
            self.assertEqual(db.execute('SELECT status FROM files').fetchone()[0], 'prepared')
        inode = target.stat().st_ino
        next_attempt = self._context('retry')
        MIGRATION.apply(self.data, next_attempt)
        self.assertTrue(MIGRATION.verify(self.data, next_attempt))
        self.assertEqual(target.stat().st_ino, inode)
        MIGRATION.restore_one(self.data, self.state, target.relative_to(self.data))
        self.assertEqual(target.read_bytes(), original)
        MIGRATION.apply(self.data, self._context('restored'))
        self.assertEqual(feather.read_table(target).column_names, ['secid', 'interrupted'])

    def test_concurrent_change_refuses_replacement_and_preserves_backup(self):
        target = self._factor('concurrent')
        original = target.read_bytes()
        real_publish = MIGRATION._publish
        concurrent = b'external change'

        def publish(path, row):
            path.write_bytes(concurrent)
            return real_publish(path, row)

        with patch.object(MIGRATION, '_publish', side_effect=publish):
            with self.assertRaisesRegex(RuntimeError, 'Concurrent modification'):
                MIGRATION.apply(self.data, self.ctx)
        self.assertEqual(target.read_bytes(), concurrent)
        self.assertEqual((self.ctx.backup_dir / 'originals' / target.relative_to(self.data)).read_bytes(), original)

    def test_restore_refuses_subsequent_normal_publication(self):
        target = self._factor('after')
        MIGRATION.apply(self.data, self.ctx)
        feather.write_feather(pd.DataFrame({'secid': [42], 'after': [1.5]}), target)
        published = target.read_bytes()
        with self.assertRaisesRegex(RuntimeError, 'changed after migration'):
            MIGRATION.restore_one(self.data, self.state, target.relative_to(self.data))
        self.assertEqual(target.read_bytes(), published)

    def test_low_space_is_checked_before_writes(self):
        target = self._factor('space')
        original = target.read_bytes()
        with patch.object(MIGRATION.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
            with self.assertRaisesRegex(OSError, 'Insufficient filesystem space'):
                MIGRATION.apply(self.data, self.ctx)
        self.assertEqual(target.read_bytes(), original)
        self.assertFalse((self.ctx.backup_dir / 'originals').exists())

    def test_parquet_ipc_multiindex_and_sellside_date_conflict(self):
        target = self._path('Export/stock_factor/parquet/2024/parquet.20240104.parquet')
        ipc_path = self._path('Export/stock_factor/ipc/2024/ipc.20240104.ipc')
        index = pd.MultiIndex.from_arrays([[20240104, 20240104], [600816, 1]], names=['date', 'secid'])
        legacy = pa.Table.from_pandas(pd.DataFrame({'metric': pd.array([4, None], dtype='Int32')}, index=index))
        parquet.write_table(legacy, target)
        feather.write_feather(legacy, ipc_path)
        conflict = self._path('DataBase/DB_sellside/example/2024/example.20240104.feather')
        feather.write_feather(pd.DataFrame({'secid': [1], 'metric': [0.1]},
                                          index=pd.Index([20240103], name='date')), conflict)
        conflicting_bytes = conflict.read_bytes()
        virtual = self._path('DataBase/DB_sellside/virtual/2024/virtual.20240104.feather')
        virtual_conflict = self._path('DataBase/DB_sellside/virtual/2024/virtual.20240105.feather')
        frame = pd.DataFrame({'secid': [1], 'metric': [0.2]}, index=pd.RangeIndex(20240104, 20240105, name='date'))
        feather.write_feather(frame, virtual)
        feather.write_feather(frame, virtual_conflict)
        virtual_conflicting_bytes = virtual_conflict.read_bytes()

        MIGRATION.apply(self.data, self.ctx)
        self.assertTrue(MIGRATION.verify(self.data, self.ctx))
        for table in (parquet.read_table(target), feather.read_table(ipc_path)):
            self.assertEqual(table.column_names, ['date', 'secid', 'metric'])
            self.assertEqual(table['metric'].type, pa.int32())
            self.assertEqual(table['metric'].to_pylist(), [4, None])
        self.assertEqual(conflict.read_bytes(), conflicting_bytes)
        self.assertEqual(feather.read_table(virtual)['date'].to_pylist(), [20240104])
        self.assertEqual(virtual_conflict.read_bytes(), virtual_conflicting_bytes)
        notes = (self.ctx.backup_dir / 'storage-exceptions.csv').read_text()
        self.assertIn('Explicit date disagrees with partition 20240104', notes)

    def test_runner_reports_real_patch_progress_before_publication(self):
        target = self._factor('monitor')
        original = target.read_bytes()
        repo = self.base / 'checkout'
        repo.mkdir()
        runtime = self.base / 'live-runtime'
        (runtime / 'scheduling').mkdir(parents=True)

        def git(*args: str) -> None:
            subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True)

        def release(number: str) -> None:
            (repo / 'src').mkdir(exist_ok=True)
            (repo / 'src' / '__version__.py').write_text(f'__version__ = {number!r}\n')
            git('add', '-A')
            git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-m', number)

        git('init', '-b', 'master')
        release('0.8.19')
        version_patch.initialize(runtime)
        notify = Mock()

        def run_patch(*, baseline: str | None = None):
            with version_patch.code_lease(runtime / 'scheduling') as lease:
                return version_patch.apply_pending(
                    repo, runtime, pass_fds=(lease,), notify=notify, baseline=baseline,
                )

        self.assertEqual(run_patch(baseline='0.8.19')['status'], 'initialized')
        relative = Path('scripts/.version_patch/0.8.20')
        shutil.copytree(ROOT / relative, repo / relative, ignore=shutil.ignore_patterns('__pycache__'))
        release('0.8.20')
        command = """
from pathlib import Path
import sys
from src.ops.version_patch import run_child
from src.proj.env import PATH
PATH.data = Path(sys.argv[1])
source, digest, timeout, payload = sys.argv[2:]
run_child(Path(source), digest, int(timeout), payload)
"""
        subprocess_open = subprocess.Popen

        def isolated_child(args, *positional, **kwargs):
            if args[2:5] == ['-m', 'src.ops.version_patch', '_patch']:
                args = [args[0], '-u', '-c', command, str(self.data), *args[5:]]
            return subprocess_open(args, *positional, **kwargs)

        with (
            patch.object(version_patch.subprocess, 'Popen', side_effect=isolated_child),
            patch.object(patch_progress, 'publisher', return_value=None),
            ThreadPoolExecutor() as executor,
        ):
            with output_lock(target):
                work = executor.submit(run_patch)
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline and not work.done():
                    live = patch_progress.snapshot(repo, runtime)
                    if live and 'preparing batch 1/1' in live.get('output_tail', ''):
                        break
                    time.sleep(.02)
                else:
                    self.fail('Task Center did not observe preparation while the writer held the output lock')
                assert live is not None
                self.assertEqual((live['status'], live.get('patch'), live.get('remaining')), ('running', '0.8.20/001', 1))
                self.assertIn('publication 0/1', live.get('output_tail', ''))
                self.assertIn(str(target.relative_to(self.data)), live.get('output_tail', ''))
                self.assertEqual(target.read_bytes(), original)
            self.assertEqual(work.result(timeout=10)['patches'], ['0.8.20/001'])
        ready = patch_progress.snapshot(repo, runtime, details=True)
        assert ready is not None
        self.assertEqual((ready['status'], ready.get('applied'), ready.get('last_applied_patch')),
                         ('ready', '0.8.20', '0.8.20/001'))
        self.assertEqual(feather.read_table(target).column_names, ['secid', 'monitor'])
        notify.assert_not_called()
