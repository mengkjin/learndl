"""Check HFM imports that contain active and retired database sources."""
from __future__ import annotations

import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


from src.data.update.hfm import JSDataUpdater
from src.proj.db.basic.const import RETIRED_DB_SOURCES
from src.proj.env.path import PATH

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
