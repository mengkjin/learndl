"""Verify recovery and isolation of the one-time GRU portfolio retirement."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from src.automation.version_patch import load_patch_support

repair = load_patch_support('0.7.28', 'retire_portfolios')


class RetirementTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.source = self.root / 'analysis/screen_fmp_test'
        self.source.mkdir(parents=True)
        (self.source / 'holdings').write_bytes(b'portfolio')
        self.archive = self.root / 'retired/screen_fmp_test'

    def test_recovers_after_receipt_and_checks_archived_bytes_on_retry(self):
        current = self.source.with_name('t50_fmp_test')
        current.mkdir()
        with patch.object(Path, 'rename', side_effect=OSError), self.assertRaises(OSError):
            repair.retire(self.source, self.archive)
        self.assertTrue(self.archive.with_suffix('.json').exists())
        self.assertEqual(repair.retire(self.source, self.archive), 1)
        self.assertFalse(self.source.exists())
        self.assertTrue(current.is_dir())
        self.assertEqual(repair.retire(self.source, self.archive), 1)
        (self.archive / 'holdings').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            repair.retire(self.source, self.archive)

    def test_rejects_links_and_unreceipted_backup(self):
        link = self.source / 'alias'
        link.symlink_to(self.source / 'holdings')
        with self.assertRaisesRegex(ValueError, 'Unexpected'):
            repair.retire(self.source, self.archive)
        link.unlink()
        self.archive.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'Unreceipted'):
            repair.retire(self.source, self.archive)
        self.assertTrue(self.source.exists())
