"""Regression tests for v0.7.22 database directory migration and legacy callers."""
from __future__ import annotations

import io
import runpy
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.automation.version_patch import Context
from src.data.update.hfm import JSDataUpdater
from src.proj.cal.basic import BasicCalendar
from src.proj.db import DB
from src.proj.db.basic.const import LEGACY_DB_SOURCES, RETIRED_DB_SOURCES
from src.proj.env.path import PATH

PATCH = PATH.scpt / '.version_patch/0.7.22/001_rename_database_sources.py'
DATE = 20261203


class DatabaseSourceMigrationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.db = self.root / PATH.db.relative_to(PATH.production)
        self.db.mkdir(parents=True)
        self.ctx = Context(self.root, '0.7.21', '0.7.22', self.root / 'attempt.log', self.root / 'backup')
        self.patch = runpy.run_path(str(PATCH))
        scope = patch.multiple(PATH, db=self.db, production=self.root)
        scope.start()
        self.addCleanup(scope.stop)

    def test_rename_preserves_tables_and_legacy_db_calls(self):
        day_path = DB.DBPath('trade', 'day')
        day_path.clear_date_cache()
        self.addCleanup(day_path.clear_date_cache)
        day = pd.DataFrame({'secid': [1], 'close': [10.]})
        labels = pd.DataFrame({'secid': [1], 'rtn_lag1_10': [0.02]})
        benchmark = pd.DataFrame({'secid': [1], 'weight': [1.]})
        calendar = pd.RangeIndex(20261201, 20261207)
        for old in LEGACY_DB_SOURCES:
            (self.db / f'DB_{old}').mkdir()
        DB.save(pd.DataFrame({'calendar': calendar, 'trade': [1, 1, 1, 1, 0, 0]}),
                'information_ts', 'calendar', vb_level='never')
        for source, key, frame in [('trade_ts', 'day', day), ('labels_ts', 'ret10_lag', labels),
                                   ('benchmark_ts', 'csi300', benchmark)]:
            DB.save(frame, source, key, DATE, vb_level='never')
        old_path = DB.path('trade', 'day', DATE)
        original_inode = old_path.stat().st_ino

        for source in RETIRED_DB_SOURCES:
            directory = self.db / f'DB_{source}'
            directory.mkdir()
            (directory / 'original.feather').write_bytes(source.encode())

        old_calendar = object.__new__(BasicCalendar)
        old_calendar.__init__()
        old_calendar.ensure_data()
        self.patch['apply'](self.ctx)
        self.assertTrue(self.patch['verify'](self.ctx))
        new_calendar = object.__new__(BasicCalendar)
        new_calendar.__init__()
        new_calendar.ensure_data()
        pd.testing.assert_frame_equal(new_calendar.full, old_calendar.full)

        for old, new in LEGACY_DB_SOURCES.items():
            self.assertNotIn(old, list(DB.DBPath.iter_srcs()))
            self.assertFalse((self.db / f'DB_{old}').exists())
            self.assertIs(DB.DBPath(old, 'test'), DB.DBPath(new, 'test'))
            self.assertEqual(DB.DBPath.Parent(old), self.db / f'DB_{new}')
        self.assertTrue(DB.DBPath.ByName('information_ts'))
        self.assertTrue(DB.DBPath.ByDate('trade_ts'))
        self.assertEqual(DB.path('trade_ts', 'day', DATE).stat().st_ino, original_inode)
        for source, key, frame in [('trade', 'day', day), ('labels', 'ret10_lag', labels),
                                   ('benchmark', 'csi300', benchmark)]:
            pd.testing.assert_frame_equal(DB.load(source, key, DATE, use_alt=True), frame)
        self.assertEqual(list(DB.dates('trade_ts', 'day', use_alt=True)), [DATE])
        DB.save(day, 'trade_ts', 'day', DATE + 1, vb_level='never')
        self.assertEqual(DB.max_date('trade', 'day'), DATE + 1)
        self.assertFalse(old_path.exists())
        for source in RETIRED_DB_SOURCES:
            self.assertFalse((self.db / f'DB_{source}').exists())
            archived = self.db / '.retired-0.7.22' / f'DB_{source}' / 'original.feather'
            self.assertEqual(archived.read_bytes(), source.encode())
            with self.assertRaisesRegex(ValueError, 'retired in v0.7.22'):
                DB.load(source, 'any', DATE, use_alt=True)

        self.patch['apply'](self.ctx)
        self.assertTrue(self.patch['verify'](self.ctx))

    def test_preflight_conflict_leaves_all_directories_in_place(self):
        for name in ('DB_trade_ts', 'DB_labels_ts', 'DB_labels'):
            (self.db / name).mkdir()
        with self.assertRaisesRegex(FileExistsError, 'Both .*DB_labels_ts.*DB_labels'):
            self.patch['apply'](self.ctx)
        self.assertTrue((self.db / 'DB_trade_ts').is_dir())
        self.assertFalse((self.db / 'DB_trade').exists())
        self.assertFalse(self.ctx.backup_dir.exists())

    def test_restart_after_partial_rename_on_sparse_host(self):
        for name in ('DB_trade_ts', 'DB_labels_ts'):
            (self.db / name).mkdir()
        original_rename = Path.rename

        def interrupt(path, target):
            if path.name == 'DB_labels_ts':
                raise OSError('interrupted')
            return original_rename(path, target)

        with patch.object(Path, 'rename', interrupt), self.assertRaisesRegex(OSError, 'interrupted'):
            self.patch['apply'](self.ctx)
        self.assertFalse(self.patch['verify'](self.ctx))
        self.assertTrue((self.db / 'DB_trade').exists())

        retry = Context(self.root, '0.7.21', '0.7.22', self.root / 'retry.log', self.root / 'retry')
        self.patch['apply'](retry)
        self.assertTrue(self.patch['verify'](retry))
        self.assertTrue((self.db / 'DB_labels').exists())
        self.assertFalse((self.db / 'DB_information').exists())

    def test_hfm_import_keeps_models_and_archives_mixed_transfer(self):
        archive = self.root / 'DB_updater.fixture.tar'
        members = ['DB_models/risk_exp/2026/sample.feather', *sorted(f'DB_{src}/sample' for src in RETIRED_DB_SOURCES)]
        with tarfile.open(archive, 'w') as bundle:
            for relative in members:
                payload = relative.encode()
                member = tarfile.TarInfo(f'{self.db.name}/{relative}')
                member.size = len(payload)
                bundle.addfile(member, io.BytesIO(payload))
        with patch.object(JSDataUpdater, 'UPDATER_BASE', self.db.parent), \
                patch.object(JSDataUpdater, 'UPDATER_SEARCH_DIRS', [self.root]), \
                patch('src.data.update.hfm.updater.MACHINE.platform_server', True):
            JSDataUpdater.unpack_exist_updaters()
            self.assertEqual(JSDataUpdater.get_updater_paths(), [])
        self.assertEqual((self.db / members[0]).read_bytes(), members[0].encode())
        self.assertTrue(archive.with_name(f'.retired-{archive.name}').is_file())
        for relative in members[1:]:
            self.assertFalse((self.db / relative).parent.exists())
