"""Check HFM imports that contain active and retired database sources."""
from __future__ import annotations

import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from pyarrow import feather

from src.data.update.hfm import JSDataUpdater
from src.proj.db.basic.const import RETIRED_DB_SOURCES
from src.proj.env.path import PATH

__all__ = ['DatabaseSourceMigrationTest']

DATE = 20261203


class DatabaseSourceMigrationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.db = self.root / PATH.db.relative_to(PATH.production)
        self.db.mkdir(parents=True)
        scope = patch.multiple(PATH, db=self.db, production=self.root)
        scope.start()
        self.addCleanup(scope.stop)

    def test_hfm_import_keeps_models_and_archives_mixed_transfer(self):
        archive = self.root / 'DB_updater.fixture.tar'
        members = ['DB_models/risk_exp/2026/sample.feather', *sorted(f'DB_{src}/sample' for src in RETIRED_DB_SOURCES)]
        rows = pd.DataFrame({'value': [1.25]}, index=pd.Index([300190], name='secid'))
        legacy = io.BytesIO()
        rows.to_feather(legacy)
        with tarfile.open(archive, 'w') as bundle:
            for index, relative in enumerate(members):
                payload = legacy.getvalue() if index == 0 else relative.encode()
                member = tarfile.TarInfo(f'{self.db.name}/{relative}')
                member.size = len(payload)
                bundle.addfile(member, io.BytesIO(payload))
        with patch.object(JSDataUpdater, 'UPDATER_BASE', self.db.parent), \
                patch.object(JSDataUpdater, 'UPDATER_SEARCH_DIRS', [self.root]), \
                patch('src.data.update.hfm.updater.MACHINE.platform_server', True):
            JSDataUpdater.unpack_exist_updaters()
            self.assertEqual(JSDataUpdater.get_updater_paths(), [])
        table = feather.read_table(self.db / members[0])
        pd.testing.assert_frame_equal(table.to_pandas(), rows.reset_index())
        self.assertTrue(archive.with_name(f'.retired-{archive.name}').is_file())
        for relative in members[1:]:
            self.assertFalse((self.db / relative).parent.exists())

    def test_hfm_malformed_import_retains_original_target_and_transfer(self):
        archive = self.root / 'DB_updater.bad.tar'
        target = self.db / 'DB_models/risk_exp/2026/sample.feather'
        target.parent.mkdir(parents=True)
        original = pd.DataFrame({'secid': [300190], 'value': [1.25]})
        original.to_feather(target)
        updated = io.BytesIO()
        original.assign(value=2.5).to_feather(updated)
        new_member = tarfile.TarInfo(f'{self.db.name}/DB_models/risk_exp/2026/sample.feather')
        new_member.size = updated.getbuffer().nbytes
        bad_member = tarfile.TarInfo(f'{self.db.name}/DB_models/risk_exp/2026/other.feather')
        bad_member.size = 3
        with tarfile.open(archive, 'w') as bundle:
            updated.seek(0)
            bundle.addfile(new_member, updated)
            bundle.addfile(bad_member, io.BytesIO(b'bad'))
        with patch.object(JSDataUpdater, 'UPDATER_BASE', self.db.parent), \
                patch.object(JSDataUpdater, 'UPDATER_SEARCH_DIRS', [self.root]), \
                patch('src.data.update.hfm.updater.MACHINE.platform_server', True):
            with self.assertRaises(ValueError):
                JSDataUpdater.unpack_exist_updaters()
        pd.testing.assert_frame_equal(pd.read_feather(target), original)
        self.assertTrue(archive.is_file())
