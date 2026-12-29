"""Verify relocation preserves filing evidence and isolates the live database."""
from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.ops.financial_filing_archive import _relocate

__all__ = []


class FinancialFilingArchiveTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.financial = self.root / 'DataBase' / 'DB_financial'
        self.destination = self.root / 'financial_disclosures' / 'legacy_filing_history'

    def backup(self, table: str, period: str, contents: bytes) -> tuple[Path, Path]:
        name = f'{sha256(contents).hexdigest()}.feather'
        relative = Path(table, period[:4], '.filing_history', f'{table}.{period}', name)
        source = self.financial / relative
        source.parent.mkdir(parents=True)
        source.write_bytes(contents)
        return source, self.destination / relative

    def test_dry_run_and_apply_leave_primary_and_snapshot_files_alone(self):
        source, target = self.backup('cashflow', '20250630', b'original filing')
        live = self.financial / 'cashflow' / '2025' / 'cashflow.20250630.feather'
        live.write_bytes(b'current filing')
        unknown = source.with_name('unrecognized.feather')
        unknown.write_bytes(b'extra evidence')
        snapshot = self.root / 'financial_version_snapshots' / 'v4' / source.relative_to(self.root)
        snapshot.parent.mkdir(parents=True)
        snapshot.write_bytes(b'original filing')
        source.chmod(0o640)
        os.utime(source, (1735689600, 1735689600))
        original = source.stat()

        self.assertEqual(_relocate(self.financial, self.destination), [(source, target)])
        self.assertFalse(self.destination.exists())
        self.assertEqual(_relocate(self.financial, self.destination, apply=True), [(source, target)])
        self.assertFalse(source.exists())
        self.assertEqual(target.read_bytes(), b'original filing')
        self.assertEqual(target.stat().st_mtime_ns, original.st_mtime_ns)
        self.assertEqual(S_IMODE(target.stat().st_mode), S_IMODE(original.st_mode))
        self.assertEqual(live.read_bytes(), b'current filing')
        self.assertEqual(unknown.read_bytes(), b'extra evidence')
        self.assertEqual(snapshot.read_bytes(), b'original filing')
        self.assertEqual(_relocate(self.financial, self.destination, apply=True), [])

    def test_matching_published_copy_allows_retry(self):
        source, target = self.backup('cashflow', '20250630', b'original filing')
        target.parent.mkdir(parents=True)
        target.write_bytes(source.read_bytes())
        with patch('src.ops.financial_filing_archive._publish') as publish:
            self.assertEqual(_relocate(self.financial, self.destination, apply=True), [(source, target)])
        publish.assert_not_called()
        self.assertFalse(source.exists())
        self.assertEqual(target.read_bytes(), b'original filing')

    def test_conflict_is_detected_before_relocating_any_backup(self):
        first, first_target = self.backup('balance', '20250331', b'first filing')
        source, target = self.backup('cashflow', '20250630', b'original filing')
        target.parent.mkdir(parents=True)
        target.write_bytes(b'conflicting filing')
        with self.assertRaisesRegex(ValueError, 'different bytes'):
            _relocate(self.financial, self.destination, apply=True)
        self.assertTrue(first.exists())
        self.assertFalse(first_target.exists())
        self.assertEqual(source.read_bytes(), b'original filing')
        self.assertEqual(target.read_bytes(), b'conflicting filing')

    def test_failed_publication_preserves_original(self):
        source, target = self.backup('cashflow', '20250630', b'original filing')
        with (patch('src.ops.financial_filing_archive.os.link', side_effect=OSError('publication failed')),
              self.assertRaisesRegex(OSError, 'publication failed')):
            _relocate(self.financial, self.destination, apply=True)
        self.assertEqual(source.read_bytes(), b'original filing')
        self.assertFalse(target.exists())

    def test_refuses_mismatching_digest_and_symbolic_links(self):
        source, _ = self.backup('cashflow', '20250630', b'original filing')
        source.write_bytes(b'changed filing')
        with self.assertRaisesRegex(ValueError, 'differs from its filename'):
            _relocate(self.financial, self.destination)
        source.unlink()
        outside = self.root / 'outside.feather'
        outside.write_bytes(b'original filing')
        source.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, 'Symbolic link refused'):
            _relocate(self.financial, self.destination, apply=True)
        self.assertEqual(outside.read_bytes(), b'original filing')
