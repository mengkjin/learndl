"""Exercise quote-sensitive downstream repairs in a disposable manual overlay."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

from src.data.containers.data_block import DataBlock
from src.ops import financial_version_replay as replay
from src.ops.maintenance_jobs import financial_price_dependents as dep
from src.ops.nightly_factor_repair import Repair
from src.proj import PATH, Load
from src.res.derived.week_rank_loser import calc_week_rank_loser

__all__ = []


class PriceDependentsTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.original = self.root / 'original'
        self.original.mkdir()
        data = self.root / 'data-upper'
        interim = self.root / 'interim-upper'
        for key, path in dict(data=data, db=data / 'DataBase', export=data / 'Export',
                              interim=interim, histnorm=interim / 'HistNorm').items():
            self.enterContext(patch.object(PATH, key, path))
        self.enterContext(patch.object(replay, '_ADJUSTED_BASE', self.original))
        self.enterContext(patch.object(dep, 'active_financial_versions', return_value=object()))
        self.db = self.enterContext(closing(sqlite3.connect(':memory:')))
        self.db.execute('CREATE TABLE publications (path TEXT PRIMARY KEY, receipt TEXT, pending TEXT)')
        self.db.execute('CREATE TABLE frozen (scope TEXT)')
        self.db.execute('INSERT INTO frozen VALUES (?)', (json.dumps({'returns': {'adjfactor_mode': 'reviewed'}}),))
        self.guard = Mock(spec=replay._IsolatedCheckpoint)
        self.guard.root = self.root
        self.guard.admission = self.db
        self.guard.record_publication.side_effect = lambda *a: replay._IsolatedCheckpoint.record_publication(self.guard, *a)
        self.book = Repair(self.db, self.guard, 0, revision='price', scoped=True)

    def test_denies_unadmitted_and_unadjusted(self):
        self.db.execute("UPDATE frozen SET scope = ?", (json.dumps({'returns': {'adjfactor_mode': 'frozen_raw'}}),))
        with self.assertRaises(RuntimeError):
            dep.rebuild_norms(self.book, {})
        with self.assertRaises(RuntimeError):
            dep.rebuild_ranks(self.original, {dep._RANK: [20250418]}, self.book)

    def test_rank_cut_matches_full_history_with_ties_and_missing(self):
        dates = np.arange(644)
        values = torch.rand((21, 644, 1, 1), generator=torch.Generator().manual_seed(104)) * .03
        values[1] = values[2]
        values[3, :396] = torch.nan
        values[4] = torch.nan
        block = DataBlock(values, np.arange(21), dates, feature=['close'])
        with patch.object(dep.DATAVENDOR, 'get_returns_block', return_value=block):
            for day in (499, 500, 599, 643):
                pd.testing.assert_frame_equal(calc_week_rank_loser(day), calc_week_rank_loser(day, bounded_ranks=True),
                                              check_exact=True)

    def test_rank_publish_refresh_and_resume(self):
        d = 20250418
        inputs = dep._source(self.original, 'universe', 'top-1000', d)
        inputs.parent.mkdir(parents=True)
        source = pd.DataFrame(dict(date=d, secid=[2, 1], loser=[False, True], st=[True, False]))
        source.to_feather(inputs)
        dates = [20250416, 20250417, d]
        targets = dep.rank_targets(self.original, dates, {20250417})
        self.assertEqual(targets, {'universe/top-1000': [d], dep._RANK: [d]})
        frame = pd.DataFrame(dict(secid=[1, 2], top_ratio=[.2, 0.], bottom_ratio=[0., .04],
                                  valid_weeks=True, loser=[False, True]))
        with (patch.object(dep, 'DATAVENDOR'), patch.object(dep, 'calc_week_rank_loser', return_value=frame) as calc):
            dep.rebuild_ranks(self.original, targets, self.book)
            dep.rebuild_ranks(self.original, targets, self.book)
            calc.assert_called_once_with(d, bounded_ranks=True)
        self.assertEqual(self.book.receipts('rebuilt'), {f'{key}/{d}': True for key in targets})
        path = dep.DB.DBPath.PathExact('universe', 'top-1000', d)
        pd.testing.assert_frame_equal(Load.pandas(path, key_column=None), source.assign(loser=[True, False]))
        pd.testing.assert_frame_equal(Load.pandas(inputs, key_column=None), source)
        replay._verify_publications(self.root, self.db)
        for bad in (source.drop(columns='date'), source.assign(date=pd.Series([d, pd.NA], dtype='Int64')), source.assign(date=20250417)):
            with self.assertRaisesRegex(ValueError, 'Invalid universe'):
                dep._with_losers(bad, frame, d)
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            dep._with_losers(source.assign(secid=1), frame, d)

    def test_histnorm_staged_verified_and_resumed(self):
        dates = pd.bdate_range('20150101', '20150630').strftime('%Y%m%d').to_numpy(dtype=int)
        values = torch.rand((4, len(dates), 1, 2), generator=torch.Generator().manual_seed(7)) + 1.
        block = DataBlock(values, np.arange(4), dates, feature=['open', 'close'])
        targets = {'fit/day': dates.tolist(), 'predict/week': dates.tolist()}
        with patch.object(DataBlock, 'load_preprocess', return_value=block) as load:
            dep.rebuild_norms(self.book, targets)
            dep.rebuild_norms(self.book, targets)
            load.assert_called_once_with('day', 'fit')
        receipts = self.book.read('scope', 'price_norms')
        self.assertEqual(receipts, {'day': 'interim-upper/HistNorm/fit/X_day.pt'})
        assert receipts is not None
        pubs = {row[0] for row in self.db.execute('SELECT path FROM publications')}
        dep.verify_norms(targets, receipts, pubs)
        replay._verify_publications(self.root, self.db)
        with self.assertRaises(replay.ReplayDifference):
            dep.verify_norms(targets, receipts, set())
        with self.assertRaises(replay.ReplayDifference):
            dep.verify_norms(targets, {}, pubs)
