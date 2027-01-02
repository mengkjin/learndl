"""Verify replay consumers using temporary risk partitions, panel receipts and mmap blocks."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd

from src.data.preprocess.ht_master import panels
from src.data.preprocess.processors import PrePros
from src.data.util.stock_info import INFO
from src.ops import financial_version_replay as replay
from src.ops.maintenance_jobs import financial_replay as job
from src.proj import Const, DB, PATH, Save

__all__ = []


class CNE5DownstreamTest(TestCase):
    def setUp(self):
        job.CALENDAR.td(20250328)  # Load the shared read-only calendar before redirecting DB writes.
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(PATH, 'data', root))
        self.enterContext(patch.object(PATH, 'db', root / 'db'))
        self.enterContext(patch.object(PATH, 'datablock', root / 'blocks'))
        self.db = self.enterContext(closing(sqlite3.connect(':memory:')))
        self.book = job.Repair(self.db, Mock(), 0, revision='risk_test', scoped=True)

    def test_verify_risk_matches_full_mmap_and_detects_removed_row(self):
        day = 20250328
        key = 'tushare_cne5_exp'
        self.addCleanup(DB.DBPath('models', key).clear_date_cache)
        ids = [18, 88, 920821]
        desc = pd.DataFrame(dict(secid=ids, list_dt=[19920616, 19960216, 20220706], delist_dt=[20200107, 99991231, 99991231]))
        raw = pd.DataFrame(0., index=range(3), columns=Const.Factor.RISK.indus)
        raw['secid'] = [18, 88, 837821]
        raw.loc[2, 'electronic'] = 1.
        DB.save(raw, 'models', key, day, vb_level='never')
        with patch.object(INFO, 'get_desc', return_value=desc):
            processor = PrePros.get_processor('indus', 'fit')
            block = processor.pre_process(day, day)
            self.assertEqual(block.secid.tolist(), ids)
            self.assertTrue(block.values[0].isnan().all())
            path = job.DataBlock.path_preprocess('indus', 'fit')
            Save.mmap(block.values, path, index=dict(secid=block.secid, date=block.date, feature=block.feature))
            job._verify_risk_block(self.book, 'fit', 'indus', [day])
            self.assertEqual(self.book.read('verified_risk', 'fit/indus'), [day])
            DB.save(raw.head(2), 'models', key, day, vb_level='never')
            retry = job.Repair(self.db, Mock(), 0, revision='second', scoped=True)
            with self.assertRaisesRegex(ValueError, 'values or masks'):
                job._verify_risk_block(retry, 'fit', 'indus', [day])

    def test_replay_existing_panels_only_with_interruption(self):
        def calculate(todo):
            for day, keys in todo.items():
                for key in keys:
                    yield day, key, pd.DataFrame({'secid': [1]})

        dates = {'htpv1': [20250102, 20250103, 20260105], 'hta158': [20250102]}
        with (patch.object(DB, 'dates', side_effect=lambda src, key: dates.get(key, [])),
              patch.object(panels, 'calculate_panels', side_effect=calculate),
              patch.object(job, '_publish', side_effect=[None, InterruptedError]) as publish):
            with self.assertRaises(InterruptedError):
                job._risk_panels(self.book, 20250103)
            publish.side_effect = None
            job._risk_panels(self.book, 20250103)
            job._risk_panels(self.book, 20250103)
        self.assertEqual(publish.call_count, 4)
        self.assertEqual(set(self.book.receipts('ht_panels')), {'htpv1/20250102', 'htpv1/20250103', 'hta158/20250102'})

    def test_adjusted_panels_fill_training_gaps_only_and_resume_one_owner(self):
        from src.ops import financial_replay_acceptance as audit
        from src.ops.maintenance_jobs import financial_price_dependents as dep
        from src.shared.numeric.ht_master import COLUMNS

        base = PATH.data.resolve() / 'snapshot'
        upper = PATH.data.resolve() / 'replay'
        dates = [20100104, 20100105, 20261223, 20261224, 20261225]
        through = dates[-1]
        stored = {'hta158': [20100104, 20261224], 'htpv5': [20261223, 20261225, 20261228]}
        for key, days in stored.items():
            for day in days:
                path = base / 'data' / DB.DBPath.PathExact('exposure', key, day).relative_to(PATH.data)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
        publications = set()
        calls = []

        def calculate(todo):
            for day, keys in todo.items():
                for key in keys:
                    yield day, key, pd.DataFrame({'secid': [1]})

        def publish(book, frame, src, key, day):
            calls.append((key, day))
            name = replay._upper_path(DB.DBPath.PathExact(src, key, day))
            path = upper / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch(exist_ok=False)
            publications.add(name)
            self.db.execute('INSERT INTO publications VALUES (?,?,NULL)',
                            (name, json.dumps(replay._publication_contents(path))))
            if len(calls) == 2:
                raise InterruptedError

        with self.assertRaisesRegex(RuntimeError, 'admitted'):
            job._risk_panels(self.book, through, adjusted=True)
        guard = Mock(spec=replay._IsolatedCheckpoint)
        guard.admission = self.db
        guard.root = upper
        self.db.execute('CREATE TABLE frozen (scope TEXT)')
        self.db.execute('CREATE TABLE publications (path TEXT PRIMARY KEY, receipt TEXT, pending TEXT)')
        self.db.execute('INSERT INTO frozen VALUES (?)',
                        (json.dumps(dict(through=through, returns={'adjfactor_mode': 'reviewed'})),))
        self.book.guard = guard
        with (patch.object(replay, '_ADJUSTED_BASE', base),
              patch.object(dep, 'active_financial_versions', return_value=object()),
              patch.object(job.CALENDAR, 'range', return_value=dates),
              patch.object(panels, 'calculate_panels', side_effect=calculate),
              patch.object(job, '_publish', side_effect=publish)):
            with self.assertRaisesRegex(ValueError, 'cutoff'):
                job._risk_panels(self.book, through - 1, adjusted=True)
            with self.assertRaises(InterruptedError):
                job._risk_panels(self.book, through, adjusted=True)
            self.assertEqual(len(self.book.receipts('ht_panels')), 1)
            partial = upper / replay._upper_path(DB.DBPath.PathExact('exposure', *calls[-1]))
            partial.write_bytes(b'drift')
            with self.assertRaisesRegex(ValueError, 'Changed Huatai publication'):
                job._risk_panels(self.book, through, adjusted=True)
            partial.write_bytes(b'')
            job._risk_panels(self.book, through, adjusted=True)
            job._risk_panels(self.book, through, adjusted=True)
            original_created = self.book.read('scope', 'ht_created')
            self.book.mark('scope', 'ht_created', {})
            with self.assertRaisesRegex(ValueError, 'Changed frozen Huatai'):
                job._risk_panels(self.book, through, adjusted=True)
        required = {(key, day) for key in COLUMNS for day in dates[:3]}
        expected = required | {('hta158', 20261224), ('htpv5', 20261225)}
        self.assertCountEqual(calls, expected)
        plan = self.book.read('scope', 'ht_panels')
        assert isinstance(plan, dict)
        self.assertEqual(plan['htpv1'], dates[:3])
        created = {key: sorted(set(dates[:3]) - set(stored.get(key, ()))) for key in COLUMNS}
        self.assertEqual(original_created, created)
        with (patch.object(PATH, 'interim', PATH.data), patch.object(audit, '_frozen_dates', return_value=dates)):
            audit._check_frozen_dependents(base, through, plan, {}, adjusted=True, created=created)
            with self.assertRaisesRegex(audit.ReplayDifference, 'creation scope'):
                audit._check_frozen_dependents(base, through, plan, {}, adjusted=True,
                                               created={**created, 'hta158': dates[:3]})
            for wrong in (dates[:2], dates, [*dates[:3], 20261224]):
                with self.assertRaisesRegex(audit.ReplayDifference, 'panel coverage'):
                    audit._check_frozen_dependents(base, through, {**plan, 'htpv1': wrong}, {},
                                                   adjusted=True, created=created)
        audit._check_panel_publications(upper, plan, publications)
        with self.assertRaisesRegex(audit.ReplayDifference, 'publication receipts'):
            audit._check_panel_publications(upper, plan, set())
        extra = replay._upper_path(DB.DBPath.PathExact('exposure', 'htpv1', 20261224))
        (upper / extra).touch()
        with self.assertRaisesRegex(audit.ReplayDifference, 'publication receipts'):
            audit._check_panel_publications(upper, plan, publications | {extra})

    def test_frozen_industry_and_description_are_bound(self):
        for key in ('industry', 'description', 'list_day_price'):
            DB.save(pd.DataFrame({'secid': [1]}), 'information', key, vb_level='never')
        with patch('src.data.util.industry.validate_industry_history') as validate:
            before = replay._cne5_sources()
            validate.assert_called_once()
            DB.save(pd.DataFrame({'secid': [2]}), 'information', 'industry', vb_level='never')
            after = replay._cne5_sources()
        self.assertEqual(before['description'], after['description'])
        self.assertNotEqual(before['industry'], after['industry'])

    def test_frozen_panel_and_optional_label_cannot_be_omitted(self):
        from src.ops import financial_replay_acceptance as audit
        from src.shared.numeric.ht_master import COLUMNS

        baseline = PATH.data.resolve() / 'snapshot'
        day = 20250328
        plan = {key: [] for key in COLUMNS}
        key = next(iter(plan))
        path = baseline / 'data' / DB.DBPath.PathExact('exposure', key, day).relative_to(PATH.data)
        path.parent.mkdir(parents=True)
        path.touch()
        with patch.object(PATH, 'interim', PATH.data):
            with self.assertRaisesRegex(replay.ReplayDifference, 'panel coverage'):
                audit._check_frozen_dependents(baseline, day, plan, {})
            plan[key] = [day]
            label = baseline / 'interim' / 'blocks' / 'fit' / 'Y_open.mmap'
            label.mkdir(parents=True)
            with self.assertRaisesRegex(replay.ReplayDifference, 'label block'):
                audit._check_frozen_dependents(baseline, day, plan, {})
            with patch.object(audit.Load, 'mmap', return_value={'index': {'date': [day]}}):
                audit._check_frozen_dependents(baseline, day, plan, {'fit/y_open': [day]})
                with self.assertRaisesRegex(replay.ReplayDifference, 'label dates'):
                    audit._check_frozen_dependents(baseline, day, plan, {'fit/y_open': [day - 1]})

    def test_full_acceptance_requires_all_sessions_and_mature_labels(self):
        from src.ops import financial_replay_acceptance as audit
        from src.shared.numeric.ht_master import COLUMNS

        days = list(map(int, job.CALENDAR.range(20050104, 20050225, 'td')))
        chronology = dict(full_cne5_v1=[20050101, days[-1]], exposures=days, regressions=days)
        labels = {}
        data = {}
        publications = set()

        def record(stage: str, item: str, value: object = True) -> None:
            data.setdefault(f'{job.REVIEWED_REPLAY}_{stage}', {})[item] = value

        def publish(src, key, day):
            publications.add(replay._upper_path(DB.DBPath.PathExact(src, key, day)))

        record('exposure/scope', 'chronology', chronology)
        record('exposure/scope', 'regression', days)
        record('risk/scope', 'risk', days)
        record('datablocks/scope', 'ht_panels', {k: [] for k in COLUMNS})
        record('exposure/chronology', 'complete')
        record('risk/risk', 'complete')
        for day in days:
            for stage in ('chronology', 'st_sample', 'st_estuniv', 'exposure_writes',
                          'regression_done', 'regression_writes'):
                record('exposure/' + stage, str(day))
            record('risk/risk', str(day))
            for name in ('exp', 'res', 'coef', 'spec', 'cov'):
                publish('models', 'tushare_cne5_' + name, day)
        for n, lag in job.ClassicLabelsUpdater.LABEL_TYPES:
            if n < 5:
                continue
            key = f'ret{n}' + ('_lag' if lag else '')
            dates = days[:-(n + int(lag))]
            labels[key] = [n, lag, dates]
            for day in dates:
                record('labels/labels', f'{key}/{day}')
                record('labels/label_writes', f'{key}/{day}')
                publish('labels', key, day)
        record('labels/scope', 'labels', labels)
        record('statistics/scope', 'maturity', {'daily': days[-2], 'weekly': days[-6]})

        def rows(path, sql, args, strict):
            import json

            return [(k, json.dumps(v)) for k, v in data.get(args[0], {}).items()]

        def check():
            audit._downstream(Path('unused'), publications, {'values': {}}, days, full_cne5=True)

        with patch.object(audit, 'read_rows', side_effect=rows):
            check()
            labels['ret5'][2].pop()
            with self.assertRaisesRegex(replay.ReplayDifference, 'mature residual'):
                check()
            data[f'{job.REVIEWED_REPLAY}_exposure/exposure_writes'].pop(str(days[-1]))
            with self.assertRaisesRegex(replay.ReplayDifference, 'full CNE5'):
                check()
