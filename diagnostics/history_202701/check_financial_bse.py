"""Verify manual-only BSE admission, interrupted installation and downstream provenance."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.data.loader import financial_versions
from src.ops import financial_replay_acceptance as audit, financial_version_replay as replay
from src.ops.maintenance_jobs import financial_bse as bse, financial_pit, financial_price_dependents
from src.ops.maintenance_jobs.financial_price_sources import _relative, compare_sources, source_chain
from src.ops.nightly_factor_repair import Repair
from src.proj import DB, PATH, Save

__all__ = []


class BaselineTest(TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.base = folder / 'snapshot'
        self.root = folder / 'manual'
        self.root.mkdir()
        data = self.root / 'data-upper'
        for key, value in [('data', data), ('db', data / 'DataBase'), ('lc_machine', folder / 'machine')]:
            self.enterContext(patch.object(PATH, key, value))
        self.db = self.enterContext(closing(sqlite3.connect(':memory:')))
        self.guard = Mock(spec=replay._IsolatedCheckpoint)
        self.guard.root = self.root
        self.guard.admission = self.db
        self.guard.record_publication.side_effect = lambda *a: replay._IsolatedCheckpoint.record_publication(self.guard, *a)
        self.db.execute('CREATE TABLE publications (path TEXT PRIMARY KEY, receipt TEXT, pending TEXT)')
        self.db.execute('CREATE TABLE frozen (scope TEXT)')
        self.raw = {
            'day': pd.DataFrame(dict(secid=[600610, 430198], close=[9., 11.], preclose=[9., 11.],
                                     adjfactor=[1., 1.], status=[1., 1.])),
            'day_val': pd.DataFrame(dict(secid=[600610, 430198], close=[9., 11.])),
            'day_limit': pd.DataFrame(dict(secid=[600610, 430198], up_limit=[10., 13.])),
        }

    def ledger(self, stage: str) -> Repair:
        return Repair(self.db, self.guard, 0, revision=stage, scoped=True)

    def stage(self, stage, install):
        progress = self.ledger(stage)
        if not progress.read('complete', stage):
            install(progress)
            progress.mark('complete', stage)
        return True

    def test_downloaded_roster_and_wrong_calendar(self):
        self.assertEqual(bse.affected_ids(20211115), {920198, 920433, 920765})
        self.assertEqual(len(bse.affected_ids(20211116)), 78)
        self.assertEqual(bse.affected_ids(20211117), set())
        raw = self.raw['day']
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            bse._mapped(pd.concat([raw, raw.iloc[:1].assign(secid=920198)]))
        for date, delta in [(20270101, {'20211115': [], '20211116': []}),
                            (20270102, {'20211115': [], '20211116': [920305]})]:
            with self.assertRaisesRegex(ValueError, 'Incompatible BSE'):
                bse.freeze(self.base, date, bse.ResidualPolicy.HOLDING, delta)

    def test_frozen_download_requires_complete_unchanged_projection(self):
        self.enterContext(patch.object(bse, '_TRADED', {920198}))
        delta = {'20211115': [], '20211116': []}
        controls = {}
        for day in (*bse.DAYS, 20211117):
            for key in (self.raw.keys() if day in bse.DAYS else ('day',)):
                frame = self.raw[key]
                Save.df(frame, self.base / 'data' / _relative('trade', key, day))
                controls[f'{key}/{day}'] = [[920198, bse._values(frame.iloc[1])]]
        self.enterContext(patch.object(bse, '_CONTROLS', bse._digest(controls)))
        scope = bse.freeze(self.base, 20270102, bse.ResidualPolicy.HOLDING, delta)
        self.assertEqual(scope, bse.freeze(self.base, 20270103, bse.ResidualPolicy.HOLDING, {}))
        self.assertEqual(len(scope['inputs']), 7)
        path = self.base / 'data' / _relative('trade', 'day', 20211115)
        Save.df(self.raw['day'].assign(status=0.), path)
        with self.assertRaisesRegex(ValueError, 'originals differ'):
            bse.freeze(self.base, 20270102, bse.ResidualPolicy.HOLDING, delta)
        Save.df(self.raw['day'].iloc[:1], path)
        with self.assertRaisesRegex(ValueError, 'Missing downloaded'):
            bse.freeze(self.base, 20270102, bse.ResidualPolicy.HOLDING, delta)

    def test_isolated_resume_and_candidate_filter(self):
        with self.assertRaisesRegex(RuntimeError, 'manual'):
            bse.prepare(self.ledger, self.stage, 'plan')
        (self.root / 'operator-start.json').write_text('{}')
        self.enterContext(patch.object(bse, '_TRADED', {920198}))
        self.enterContext(patch.object(replay, '_ADJUSTED_BASE', self.base))
        self.enterContext(patch.object(financial_versions, 'verified_replay_mounts', return_value=True))
        self.enterContext(patch.object(financial_price_dependents, 'active_financial_versions', return_value=object()))
        self.enterContext(patch.object(bse, 'DATAVENDOR'))
        scope = dict(plan='plan', adjfactor_mode='reviewed', bse=dict(controls=bse._CONTROLS, dates=list(bse.DAYS)),
                     targets={'trade/day': list(bse.DAYS)})
        self.db.execute('INSERT INTO frozen VALUES (?)', (json.dumps(dict(returns=scope)),))
        for key in bse.TABLES:
            for d in bse.DAYS:
                Save.df(self.raw[key], self.base / 'data' / _relative('trade', key, d))
        with self.assertRaisesRegex(ValueError, 'manual'):
            bse.prepare(self.ledger, self.stage, 'changed')
        publish = financial_pit._publish

        def interrupted(*args):
            publish(*args)
            raise InterruptedError()

        with patch.object(financial_pit, '_publish', interrupted), self.assertRaises(InterruptedError):
            bse.prepare(self.ledger, self.stage, 'plan')
        replay._verify_publications(self.root, self.db, resume=True)
        replay._check_adjusted_layer(self.root, self.db, scope, complete=False)
        bse.prepare(self.ledger, self.stage, 'plan')
        self.assertEqual(len(self.ledger('bse').receipts('installed')), 4)
        day = bse.DAYS[-1]
        updated = bse.read_quotes(day)
        updated.at[0, 'adjfactor'] = 8.
        publish(self.ledger('adjfactor'), updated, 'trade', 'day', day)
        with self.assertRaises(AssertionError):
            bse.prepare(self.ledger, self.stage, 'plan')
        self.ledger('values').mark('complete', 'values')
        bse.prepare(self.ledger, self.stage, 'plan')
        self.assertEqual(bse.read_quotes(day).at[0, 'adjfactor'], 8.)
        publish(self.ledger('adjfactor'), updated, 'information', 'list_day_price', None)
        replay._check_adjusted_layer(self.root, self.db, scope, complete=True)
        replay._check_adjusted_layer(self.root, self.db, dict(scope, targets={'trade/day': []}), complete=True)
        count, manifest = audit._candidates(self.root, self.db)
        self.assertEqual(count, 1)
        self.assertNotIn(b'/day_val/', manifest)
        self.assertNotIn(b'/day/', manifest)
        updated.at[1, 'adjfactor'] = np.nan
        Save.df(updated, DB.path('trade', 'day', day))
        with self.assertRaises(AssertionError):
            bse.prepare(self.ledger, self.stage, 'plan')

    def test_drift_and_partial_cutover_cannot_pass(self):
        day = bse.DAYS[0]
        live = self.root / 'live'
        risk = _relative('trade', 'day_moneyflow', day)
        for root in (live, self.base / 'data', PATH.data):
            for path in (risk, _relative('information', 'description'), _relative('information', 'list_day_price'),
                         *(_relative('trade', key, day) for key in ('day', 'day_val', 'day_limit', 'adjprice'))):
                file = root / path
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(path.name.encode())
        val = _relative('trade', 'day_val', day)
        (PATH.data / val).write_bytes(b'corrected')
        scope = dict(targets={'trade/day': [day], 'trade/adjprice': [day]},
                     bse=dict(dates=[day], risks={risk.as_posix(): sha256(risk.name.encode()).hexdigest()}))
        chain = source_chain(self.root, self.base, scope)
        digest = sha256(chain).hexdigest()
        self.assertEqual(compare_sources(chain, digest, live)[0], {'requires_effective_reader': 1})
        (live / val).write_bytes(b'corrected')
        self.assertEqual(compare_sources(chain, digest, live)[0], {'same_input': 1})
        (live / risk).write_bytes(b'late revision')
        self.assertEqual(compare_sources(chain, digest, live)[0], {'review_source_drift': 1})
