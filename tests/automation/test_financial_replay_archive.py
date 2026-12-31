"""Exercise the v4 cutover inventory and legacy moves using isolated trees."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.ops import financial_replay_archive as archive
from src.ops.financial_replay_plan import _compare, acceptance_batch
from src.shared.file_ops import move_no_replace

__all__ = []


class RetirementTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.entries = [archive._File(Path(f'DataBase/sample/.maint_backup/{i}'), 3,
                                       sha256(b'old').hexdigest()) for i in ('a', 'b')]
        for entry in self.entries:
            path = self.root / entry.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'old')
            (path.parent.parent / path.name).write_bytes(b'live')

    def test_exact_inventory(self):
        files = archive._files()
        self.assertEqual(len({f.path for f in files}), 614)
        self.assertEqual(sum(f.size for f in files), 10763054212)
        groups = {'DB_models/tushare_cne5_cov': 248, 'DB_trade/zx_industry_index': 334,
                  'hidden_feature/gru_day': 32}
        for key, count in groups.items():
            self.assertEqual(sum(key + '/' in str(f.path) for f in files), count)
        for entry in files:
            self.assertNotIn('..', entry.path.parts)
            self.assertFalse(entry.path.is_absolute())
            self.assertTrue(entry.path.suffix == '.feather')
            if entry.path.parts[0] == 'DataBase':
                self.assertRegex(entry.path.parent.name, r'^\.maint_[a-f0-9]+_backup$')

    def test_resume_and_restore_no_overwrite(self):
        first, target = archive._locations(self.root, self.entries[0])
        target.parent.mkdir(parents=True)
        target.write_bytes(b'collision')
        with self.assertRaises(FileExistsError):
            move_no_replace(first, target)
        with self.assertRaises(ValueError):
            archive._relocate(self.root, self.entries, archive=True)
        self.assertEqual(target.read_bytes(), b'collision')
        target.rename(self.root / 'unrelated')
        move_no_replace(first, target)
        for retire, expected in [(True, 1), (True, 0), (False, 2), (False, 0)]:
            self.assertEqual(archive._relocate(self.root, self.entries, archive=retire), expected)
            self.assertEqual((first.parent.parent / 'a').read_bytes(), b'live')
        self.assertEqual(first.read_bytes(), b'old')

    def test_drift_link_and_missing_official_stop_before_first_move(self):
        first, last = [self.root / e.path for e in self.entries]
        last.write_bytes(b'bad')
        with self.assertRaises(ValueError):
            archive._relocate(self.root, self.entries, archive=True)
        last.write_bytes(b'old')
        official = last.parent.parent / last.name
        official.rename(self.root / 'absent')
        with self.assertRaises(ValueError):
            archive._relocate(self.root, self.entries, archive=True)
        (self.root / 'absent').rename(official)
        (self.root / 'archive').symlink_to(self.root)
        with self.assertRaises(ValueError):
            archive._relocate(self.root, self.entries, archive=True)
        self.assertTrue(first.exists())

    def test_backup_service_must_be_current(self):
        worker = self.root / 'worker.pyz'
        worker.write_bytes(b'old')
        with patch.object(archive.backup_service, 'backup_targets', return_value={worker: b'new'.hex()}):
            with self.assertRaises(ValueError):
                archive._check_backup()
            worker.write_bytes(b'new')
            archive._check_backup()

    def test_plan_distinguishes_drift_and_closeout_requires_explicit_decision(self):
        root, baseline, live, batch = [self.root / x for x in ('replay', 'baseline', 'live', 'batch')]
        for folder in (root / 'data-upper', baseline / 'data', live, batch):
            folder.mkdir(parents=True)
        (baseline / 'snapshot-id').write_text('snapshot')
        (root / 'value-review-scope').write_text('scope')
        (root / 'computed.json').write_text(json.dumps(dict(state='complete', commit='a', through=1, source='snapshot')))
        rows = []
        for name, old, current in [('new', None, None), ('replace', 'old', 'old'),
                                   ('conflict', 'old', 'updated'), ('same', 'old', 'v4')]:
            if old:
                (baseline / 'data' / name).write_text(old)
            if current:
                (live / name).write_text(current)
            (root / 'data-upper' / name).write_text('v4')
            rows.append(json.dumps(dict(path='data-upper/' + name, receipt={'.': sha256(b'v4').hexdigest()})))
        (root / 'data-upper/norm.pt').write_text('check')
        raw = '\n'.join(rows).encode()
        (batch / 'publications.jsonl').write_bytes(raw)
        summary = dict(status='verified', scope='scope', commit='a', through=1, snapshot='snapshot',
                       publications=4, publications_sha256=sha256(raw).hexdigest())
        (batch / 'summary.json').write_text(json.dumps(summary))
        plan = _compare(root, baseline, batch, {'data': live})
        self.assertEqual(plan['counts'], dict(same=1, replace=1, create=1, conflict=1, unlisted=1))
        self.assertEqual((live / 'conflict').read_text(), 'updated')
        self.assertFalse((live / 'new').exists())
        with self.assertRaises(FileExistsError):
            _compare(root, baseline, batch, {'data': live})
        with self.assertRaises(ValueError):
            acceptance_batch('../outside')
        for key in archive._CHECKS:
            (batch / f'{key}.md').write_text('Test evidence')
        archive._draft(batch)
        record = json.loads((batch / 'closeout.draft.json').read_text())
        decision = batch / 'closeout.json'
        decision.write_text(json.dumps(record))
        with self.assertRaises(ValueError):
            archive._check_closeout(batch, root)
        record['archive_approved'] = True
        decision.write_text(json.dumps(record))
        archive._check_closeout(batch, root)
        (batch / 'rollback.md').write_text('changed')
        with self.assertRaises(ValueError):
            archive._check_closeout(batch, root)
        (root / 'data-upper/new').write_text('drift')
        with self.assertRaises(ValueError):
            _compare(root, baseline, batch, {'data': live})
