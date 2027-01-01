"""Exercise the read-only v4 completion gate against a local isolated replay."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src.ops import financial_replay_acceptance as audit
from src.ops import financial_replay_review as review
from src.ops import financial_version_replay as replay
from src.proj import DB, PATH
from src.proj.db import Save
from src.shared.file_ops import file_sha256

__all__ = []


class AcceptanceTest(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(PATH, 'lc_machine', folder / 'machine'))
        self.enterContext(patch.object(PATH, 'rslt_custom', folder / 'results'))
        self.enterContext(patch.object(audit.Logger, 'stdout'))
        self.root = PATH.lc_machine / 'financial_version_replays' / 'v4'
        self.baseline = PATH.lc_machine / 'financial_version_snapshots' / 'v4'
        self.root.mkdir(parents=True)
        self.baseline.mkdir(parents=True)
        self.output = PATH.rslt_custom / 'financial_pit_review' / 'v4_acceptance' / 'batch'

    def run_check(self, batch='batch'):
        with patch('sys.argv', ['audit', '--export', batch]):
            return audit.main()

    def completed(self):
        root = self.root
        baseline = self.baseline
        (root.parent / 'reviewed-replay.lock').touch()
        replay._prepare_generation(root, baseline)
        (baseline / 'snapshot-id').write_text('v4')
        (baseline / 'formula.sqlite').write_bytes(b'plan')
        formula = sha256(b'plan').hexdigest()
        policy = dict(snapshot='v4', through=20261225, formula_sha256=formula, st_source='a' * 64,
                      formula_carry={'block_classes': 20}, differences={}, numeric_review='before_acceptance')
        (root / 'comparison.json').write_text(json.dumps(policy))
        (root / 'formula-carry.json').write_text(json.dumps(policy['formula_carry']))
        h = audit.git(PATH.main, 'rev-parse', 'HEAD').decode().strip()
        scope = dict(commit=h, policy=sha256((root / 'comparison.json').read_bytes()).hexdigest(), formula=formula,
                     source='v4', through=20261225, st_source='a' * 64, indicator_import='b', financial_source='c',
                     versions='d', inputs='e')
        scan = root / 'pit-scan'
        scan.mkdir()
        report = dict(partitions=454, checked=454, issues=[], errors=[], identity='pass', through=20261225)
        (scan / 'report.json').write_text(json.dumps(report))
        digest = sha256((scan / 'report.json').read_bytes()).hexdigest()
        (scan / 'reviewed-input').write_text(replay._scan_request(h, root, baseline) + digest)
        (scan / 'disclosures.json').write_bytes(b'[]')
        (root / 'disclosure-boundaries.json').write_bytes(b'[]')
        clearance = dict(scope=scope, report=digest, disclosures=sha256(b'[]').hexdigest())
        (scan / 'clearance.json').write_text(json.dumps(clearance))
        scope['pit_scan'] = 'pass'
        (root / 'computed.json').write_text(json.dumps(dict(state='complete', detail='ok', factor_sequence='ok', **scope)))
        self.factor_path = replay._upper_path(audit.DB.DBPath.PathExact('stock_factor', 'values', 20261225))
        self.file = root / self.factor_path
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(b'test')
        self.db = root / 'admission.sqlite'
        identity = review._digest(scope)
        key = 'values/20261225'
        batch = review._digest(['values', 20261225, [(1, 1.0, 2.0)]])
        with replay._open_admission(root, scope) as db, db:
            db.execute('INSERT INTO publications VALUES (?,?,NULL)',
                       (self.factor_path, json.dumps(replay._publication_contents(self.file))))
            db.execute('CREATE TABLE value_review AS SELECT ? AS scope, 1 AS batches, 1 AS rows', (identity,))
            db.execute('CREATE TABLE value_batches AS SELECT "values" AS factor, 20261225 AS day, 1 AS size, ? AS digest',
                       (batch,))
            db.execute('CREATE TABLE value_changes AS SELECT "values" AS factor, 20261225 AS day, 1 AS secid, '
                       '1.0 AS old_value, 2.0 AS new_value')
        (root / 'value-review-scope').write_text(identity)
        decisions = {key: dict(accept=True, evidence='proof', digest=batch)}
        (root / 'value-approvals.json').write_text(json.dumps(dict(scope=identity, decisions=decisions)))
        summary = dict(scope=identity, batches=1, rows=1, pending={})
        (root / 'value-review.json').write_text(json.dumps(summary))

        def store(revision: str, rows: list[tuple[str, str, object]]) -> Path:
            path = root / 'runtime' / PATH.lc_machine.name / revision / 'progress.sqlite'
            path.parent.mkdir(parents=True)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('CREATE TABLE checkpoints (stage,item,value)')
                db.executemany('INSERT INTO checkpoints VALUES (?,?,?)',
                               [(stage, item, json.dumps(value)) for stage, item, value in rows])
            return path

        rev = audit.REVIEWED_REPLAY
        rows: list[tuple[str, str, object]] = [(f'{rev}_{s}/complete', s, True) for s in audit._STAGES]
        groups = {s: [s] for s in audit._PHASES}
        pending = {'values': {'daily': [20261224], 'weekly': [20261218]}}
        plan = dict(through=20261225, groups=groups, values={s: [20261225] for s in groups}, pending_stats=pending)
        rows.append((f'{rev}_inventory/scope', 'manifest', plan))
        rows.append((f'{rev}_datablocks/scope', 'blocks', {f'fit/{k}': [1] for k in ('style', 'y', 'y_lag0')}))
        for stage in groups:
            rows.append((f'{rev}_{stage}/values', f'{stage}/20261225', stage == 'values'))
        rows.append((f'{rev}_values/writes', key, {'revised': 1}))

        dates = [20261211, 20261214, 20261215, 20261216, 20261217, 20261218,
                 20261221, 20261222, 20261223, 20261224, 20261225]
        calendar = audit.DB.DBPath.PathExact('information', 'calendar').relative_to(PATH.data)
        Save.df(pd.DataFrame({'calendar': dates, 'trade': 1}), baseline / 'data' / calendar)
        self.downstream = []

        def publish(src: str, name: str, day: int | None = None):
            path = replay._upper_path(audit.DB.DBPath.PathExact(src, name, day))
            self.downstream.append(path)
            target = root / path
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(b'published')
            with closing(sqlite3.connect(self.db)) as conn, conn:
                conn.execute('INSERT INTO publications VALUES (?,?,NULL)',
                             (path, json.dumps(replay._publication_contents(target))))

        day = dates[-1]
        rows.extend([
            (f'{rev}_exposure/scope', 'chronology', dict(exposures=[day], regressions=[day])),
            (f'{rev}_exposure/scope', 'regression', [day]),
            (f'{rev}_exposure/chronology', 'complete', True),
            (f'{rev}_risk/scope', 'risk', [day]),
            (f'{rev}_risk/risk', 'complete', True),
            (f'{rev}_risk/risk', str(day), True),
            (f'{rev}_labels/scope', 'labels', {'ret5': [5, False, [dates[-6]]]}),
            (f'{rev}_labels/labels', 'ret5/20261218', True),
            (f'{rev}_labels/label_writes', 'ret5/20261218', True),
            (f'{rev}_statistics/scope', 'maturity', dict(daily=dates[-2], weekly=dates[-6])),
        ])
        for stage in ('chronology', 'regression_done', 'regression_writes', 'exposure_writes', 'st_sample', 'st_estuniv'):
            rows.append((f'{rev}_exposure/{stage}', str(day), True))
        for field in ('exp', 'coef', 'res', 'cov', 'spec'):
            publish('models', f'tushare_cne5_{field}', day)
        publish('labels', 'ret5', dates[-6])
        for name in groups:
            periods = pending.get(name, {'daily': [], 'weekly': []})
            rows.append((f'{rev}_statistics/stats-plan', name, periods))
            for period, days in periods.items():
                if days:
                    publish(f'factor_stats_{period}', name)
                    rows.append((f'{rev}_statistics/stats', f'{name}/{period}/{days[0]}-{days[0]}', True))

        def bundle(prefix: str, name: str) -> tuple[str, str, object]:
            path = PATH.interim / name
            relative = replay._upper_path(path)
            target = root / relative
            target.mkdir(parents=True)
            (target / 'values').write_bytes(b'x')
            with closing(sqlite3.connect(self.db)) as conn, conn:
                conn.execute('INSERT INTO publications VALUES (?,?,NULL)',
                             (relative, json.dumps(replay._publication_contents(target))))
            return f'{prefix}/{prefix}_block', name, {'path': str(path)}

        rows.extend(bundle(f'{rev}_datablocks', f'fit/{k}') for k in ('style', 'y', 'y_lag0'))
        self.ledger = store(rev, rows)
        seq = 'factorseq_stock_daily_v1'
        spans = {k: dict(fit=20261211, predict=20261225, overlap=60) for k in ('factorseq', 'factorperf')}
        sequences = [bundle(seq, f'{frame}/{k}') for frame in ('fit', 'predict') for k in spans]
        self.sequence = store(seq, [(f'{seq}/verify', 'complete', spans), *sequences])

    def test_live_and_paused_generations_never_publish(self):
        (self.root / 'progress.json').write_text('{"stage":"values"}')
        self.assertEqual(self.run_check(), 2)
        (self.root / 'paused.json').touch()
        self.assertEqual(self.run_check(), 1)
        self.assertFalse(self.output.exists())

    def test_export_read_only_no_replace(self):
        self.completed()
        before = {p: p.stat().st_mtime_ns for p in self.root.rglob('*') if p.is_file()}
        self.assertEqual(self.run_check(), 0)
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in self.root.rglob('*') if p.is_file()})
        summary = json.loads((self.output / 'summary.json').read_bytes())
        manifest = (self.output / 'publications.jsonl').read_bytes()
        self.assertEqual(summary['publications_sha256'], sha256(manifest).hexdigest())
        self.assertFalse(summary['cutover_authorized'])
        self.assertIn(self.factor_path, {json.loads(line)['path'] for line in manifest.splitlines()})
        self.assertEqual(self.run_check(), 1)
        self.assertEqual(self.run_check('../escape'), 1)

    def test_batch_names_round_trip_through_export_and_plan(self):
        self.completed()
        name = 'v4.' + 'x' * 93
        self.assertEqual(self.run_check(name), 0)
        self.assertTrue((audit.acceptance_batch(name) / 'summary.json').is_file())
        for invalid in (name + 'x', '../outside', '.', '..', 'nested/path'):
            with self.subTest(name=invalid):
                self.assertEqual(self.run_check(invalid), 1)
                with self.assertRaises(ValueError):
                    audit.acceptance_batch(invalid)
        (self.output.parent / 'linked').symlink_to(self.root, target_is_directory=True)
        self.assertEqual(self.run_check('linked'), 1)
        with self.assertRaises(ValueError):
            audit.acceptance_batch('linked')

    def test_drift_or_missing_receipts_block_export(self):
        self.completed()
        for file in [self.root / 'value-approvals.json', self.root / 'pit-scan' / 'report.json',
                     self.root / 'formula-carry.json', self.baseline / 'formula.sqlite', self.file]:
            with self.subTest(file=file):
                original = file.read_bytes()
                file.write_text('{}')
                self.assertEqual(self.run_check(), 1)
                file.write_bytes(original)
        with closing(sqlite3.connect(self.ledger)) as db, db:
            db.execute("DELETE FROM checkpoints WHERE item='residuals/20261225'")
        self.assertEqual(self.run_check(), 1)
        self.assertFalse(self.output.exists())

    def test_open_intent_unsafe_path_and_changed_value_are_rejected(self):
        self.completed()
        with closing(sqlite3.connect(self.db)) as db:
            for change in ["UPDATE publications SET pending='{}'", "UPDATE publications SET path='data-upper/../factor' WHERE path LIKE '%/values.20261225.feather'",
                           'UPDATE value_changes SET new_value=3.0']:
                with db:
                    db.execute(change)
                self.assertEqual(self.run_check(), 1)
                with db:
                    db.execute('UPDATE publications SET pending=NULL')
                    db.execute("UPDATE publications SET path=? WHERE path='data-upper/../factor'", (self.factor_path,))
        self.assertFalse(self.output.exists())

    def test_missing_downstream_file_and_receipt_cannot_pass_together(self):
        self.completed()
        with closing(sqlite3.connect(self.db)) as db:
            for path in self.downstream:
                with self.subTest(path=path):
                    target = self.root / path
                    raw = target.read_bytes()
                    target.unlink()
                    with db:
                        db.execute('DELETE FROM publications WHERE path=?', (path,))
                    self.assertEqual(self.run_check(), 1)
                    self.assertFalse(self.output.exists())
                    target.write_bytes(raw)
                    with db:
                        db.execute('INSERT INTO publications VALUES (?,?,NULL)',
                                   (path, json.dumps(replay._publication_contents(target))))
        self.assertEqual(self.run_check(), 0)

    def test_missing_and_stale_fit_span_block_export(self):
        self.completed()
        with closing(sqlite3.connect(self.sequence)) as db:
            spans = json.loads(db.execute("SELECT value FROM checkpoints WHERE item='complete'").fetchone()[0])
            for fit in (None, 20261210, 20261211):
                if fit is None:
                    del spans['factorperf']['fit']
                else:
                    spans['factorperf']['fit'] = fit
                with db:
                    db.execute("UPDATE checkpoints SET value=? WHERE item='complete'", (json.dumps(spans),))
                self.assertEqual(self.run_check(), 0 if fit == 20261211 else 1)

    def test_roster_receipt_accepts_only_added_null_rows(self):
        name, day = 'anndt_phigh', 20250925
        path = DB.DBPath.PathExact('stock_factor', name, day)
        old_path = self.baseline / 'data' / path.relative_to(PATH.data)
        new_path = self.root / replay._upper_path(path)
        for target in (old_path, new_path):
            target.parent.mkdir(parents=True)
        pd.DataFrame({'secid': [1], name: [0.25]}).to_feather(old_path)
        pd.DataFrame({'secid': [1, 301656], name: [0.25, None]}).to_feather(new_path)
        scope = dict(commit='commit', policy='policy', source='snapshot')
        proof = dict(factor=name, day=day, status='verified', total_value_changes=0, numerical_digest=None,
                     snapshot='snapshot', commit='commit', policy='policy',
                     before_sha256=file_sha256(old_path), after_sha256=file_sha256(new_path),
                     before_rows=1, after_rows=2,
                     securities=[dict(secid=301656, value=None, first_day_quote=True)])
        journal = self.root / f'reviewed-universe-{name}-{day}.json'
        journal.write_text(json.dumps(proof))
        with closing(sqlite3.connect(':memory:')) as db:
            db.execute('CREATE TABLE frozen (scope TEXT NOT NULL)')
            db.execute('INSERT INTO frozen VALUES (?)', (json.dumps(scope),))
            db.execute('CREATE TABLE universe_additions (factor TEXT, day INTEGER, receipt TEXT)')
            db.execute('INSERT INTO universe_additions VALUES (?,?,?)', (name, day, json.dumps(proof)))
            self.assertEqual(audit._verified_roster_additions(self.root, self.baseline, db), {f'{name}/{day}'})
            pd.DataFrame({'secid': [1, 301656], name: [0.5, None]}).to_feather(new_path)
            proof['after_sha256'] = file_sha256(new_path)
            journal.write_text(json.dumps(proof))
            db.execute('UPDATE universe_additions SET receipt=?', (json.dumps(proof),))
            with self.assertRaisesRegex(replay.ReplayDifference, 'added null rows'):
                audit._verified_roster_additions(self.root, self.baseline, db)

    def test_missing_publication_even_with_valid_computed_and_other_receipts(self):
        self.completed()
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute('DELETE FROM publications WHERE path=?', (self.factor_path,))
        self.assertEqual(self.run_check(), 1)
        self.assertFalse(self.output.exists())
