"""Verify recovered disclosure boundaries, conflicts and isolation from retired v2 inputs."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.data.loader import financial_data as fin
from src.data.loader.financial_recovery import RecoveredFilings
from src.ops.factor_replay_worker import replay_identity
from src.ops.maintenance_jobs import financial_archive
from src.proj import PATH
from src.proj.db import Load
from src.res.factor.defs.stock.level0.behavior.momentum_pead import PeadCalculator

__all__ = []

_ROOT = PATH.resource / 'default_data' / 'supplement' / 'financial' / 'recovered'


def _previous(day: int) -> int:
    return int((date.fromisoformat(str(day)) - timedelta(days=1)).strftime('%Y%m%d'))


class RecoveryTest(TestCase):
    def test_all_shipped_intervals(self):
        evidence = Load.df(_ROOT / 'evidence.feather', key_column=None, missing_ok=False)
        keys = ['table', 'secid', 'end_date', 'available', 'stop_exclusive']
        self.assertEqual(len(evidence.drop_duplicates(keys)), 95)
        self.assertEqual(len(evidence), 3156)
        self.assertEqual(set(evidence.layer), {'original', 'revision'})
        self.assertFalse(evidence.field.isin(['ebit', 'ebitda']).any())
        self.assertFalse(evidence.secid.isin([2788, 2609, 300626, 3005]).any())
        self.assertFalse((evidence.secid.eq(300029) & evidence.end_date.eq(20201231)).any())
        self.assertEqual(set(evidence.loc[evidence.secid.eq(2018), 'available']), {20190222})
        for table, access in fin._STATEMENTS.items():
            field = {'cashflow': 'n_cashflow_act', 'balance': 'total_assets', 'income': 'total_profit'}[table]
            core = evidence.loc[evidence.table.eq(table) & evidence.field.eq(field)]
            self.assertEqual(len(core), len(evidence.loc[evidence.table.eq(table)].drop_duplicates(keys)))
            for r in core.itertuples():
                period, day, stop = (int(str(x)) for x in (r.end_date, r.available, r.stop_exclusive))
                with self.subTest(key=r.secid, day=day), patch.object(access, 'gets', return_value=pd.DataFrame()):
                    rows = fin._prepare_filings(access, (period,), table, field)
                    rows = rows.loc[rows.secid.eq(r.secid)]
                    self.assertNotIn(day, fin._latest_filings(rows, _previous(day))[1].ann_date.tolist())
                    self.assertEqual(fin._latest_filings(rows, day)[1][field].item(), r.value)
                    if stop:
                        prior = fin._latest_filings(rows, _previous(stop))[1]
                        self.assertEqual(prior[field].item(), r.value)
                        self.assertNotIn(day, fin._latest_filings(rows, stop)[1].ann_date.tolist())

    def test_vendor_priority_withdrawal_ties_and_aliases(self):
        field = 'n_cashflow_act'
        period = 20220331

        def select(day, codes, amounts):
            data = pd.DataFrame({'secid': codes, 'end_date': period, 'f_ann_date': day,
                                 'ts_code': [f'{code}.SH' for code in codes],
                                 'comp_type': ['1', '2'][:len(codes)], 'update_flag': '1', field: amounts})
            with patch.object(fin.CF, 'gets', return_value=data.set_index('end_date')):
                rows = fin._prepare_filings(fin.CF, (period,), 'cashflow', field)
            return fin._select_pit_rows(rows, field, max(day, 20220430), 'cashflow')

        key = (600735, period)
        self.assertEqual(select(20220428, [600735], [1.]).at[key, field], 1.)
        self.assertEqual(select(20220430, [600735], [2.]).at[key, field], 2.)
        self.assertEqual(select(20220420, [832317], [3.]).at[(832317, period), field], 3.)
        with patch.object(fin, '_warn_pit_conflict'):
            for result in (select(20220509, [600735, 600735], [1., 2.]), select(20261020, [600735], [np.nan])):
                self.assertTrue(pd.isna(result.at[key, field]))
                self.assertIn(key, result.attrs['financial_pit_blocked'])

    def test_full_replay_matches_live_feather_inputs_and_isolates_v2(self):
        period = 20241231
        key = (637, period)

        def query():
            return fin.CF.acc('n_cashflow_act', 20250429, 3)

        PeadCalculator._for_date.cache_clear()
        self.addCleanup(PeadCalculator._for_date.cache_clear)
        with (TemporaryDirectory() as folder, patch.object(fin.CF, 'gets', return_value=pd.DataFrame()),
              patch.object(fin.CF, 'get', return_value=pd.DataFrame()),
              patch.object(financial_archive, 'journal_path', return_value=Path(folder) / 'conflicts.sqlite'),
              patch.object(PeadCalculator, 'calc_ann_cal'), patch.object(PeadCalculator, 'calc_pead_quotes'),
              fin.financial_observation_cache()):
            live = PeadCalculator.get(20250429)
            self.assertEqual(query().at[key, 'n_cashflow_act'], 9077909.18)
            self.assertIn(20260806, fin._free_cash_inputs(period)[2])
            expected = replay_identity('formula').inputs
            self.assertEqual(expected, replay_identity('financial').inputs)
            with fin.financial_replay_v2_inputs(), fin.financial_observation_cache():
                self.assertIsNot(live, PeadCalculator.get(20250429))
                self.assertTrue(query().empty)
                self.assertNotIn(20260806, fin._free_cash_inputs(period)[2])
                self.assertNotEqual(expected, replay_identity('formula').inputs)
                with self.assertRaisesRegex(RuntimeError, 'Feather'):
                    replay_identity('financial')
            with financial_archive.replay_conflict_archive():
                self.assertIs(live, PeadCalculator.get(20250429))
                self.assertEqual(query().at[key, 'n_cashflow_act'], 9077909.18)
                self.assertIn(20260806, fin._free_cash_inputs(period)[2])
                self.assertEqual(expected, replay_identity('financial').inputs)
            self.assertEqual(query().at[key, 'n_cashflow_act'], 9077909.18)
            self.assertIn(20250429, fin._disclosure_dates(fin.CF, (period,)))

    def test_unverified_data_fails_closed(self):
        read = Load.df

        def tamper(path: Path, **kwargs):
            data = read(path, **kwargs)
            if path.stem == 'income':
                data['total_profit'] = data.total_profit + 1
            return data

        with patch.object(Load, 'df', side_effect=tamper), self.assertRaisesRegex(ValueError, 'Unverified'):
            RecoveredFilings(_ROOT)
