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
from src.data.loader import financial_pit as pit
from src.data.loader.financial_recovery import RecoveredFilings
from src.data.loader.financial_supplements import FinancialSupplements
from src.data.loader.financial_timeline import statement_intervals
from src.data.loader.financial_versions import FinancialVersions
from src.ops.factor_replay_worker import replay_identity
from src.ops.financial_pit_scan import audit_period
from src.ops.maintenance_jobs import financial_archive
from src.proj import PATH
from src.proj.db import Load
from src.res.factor.defs.stock.level0.behavior.behavior_anndt import anndt_phigh
from src.res.factor.defs.stock.level0.behavior.momentum_pead import PeadCalculator

__all__ = []

_ROOT = PATH.resource / 'default_data' / 'supplement' / 'financial' / 'recovered'


def _previous(day: int) -> int:
    return int((date.fromisoformat(str(day)) - timedelta(days=1)).strftime('%Y%m%d'))


class RecoveryTest(TestCase):
    def _view(self) -> pit.FinancialPIT:
        versions = FinancialVersions(_ROOT.parent / 'versions.feather').for_issuers(20181231, frozenset())
        supplements = FinancialSupplements(Path(self.enterContext(TemporaryDirectory())), {})
        supplements.recovered = RecoveredFilings(_ROOT)
        return pit.FinancialPIT(versions, supplements)

    def test_only_eight_verified_comparisons_survive_express_filter(self):
        view = self._view()
        evidence = Load.df(_ROOT / 'evidence.feather', key_column=None, missing_ok=False)
        events = evidence.drop_duplicates(['table', 'secid', 'end_date', 'available'])
        # Simulate a same-day express release even for all 87 other recovered originals.
        accepted = set()
        for (table, period), group in events.groupby(['table', 'end_date']):
            express = group[['secid', 'published']].rename(columns={'published': 'ann_date'})
            with patch.object(pit, '_read', side_effect=lambda name, _: express if name == 'express' else pd.DataFrame()):
                rows = view.observations(str(table), int(str(period)), 20261225, include_superseded=True)
            hits = rows.loc[rows.date_quality.eq('recovered_comparison')]
            self.assertFalse(rows.date_quality.eq('recovered').any())
            accepted.update((table, r.secid, r.end_date) for r in hits.itertuples())
        self.assertEqual(accepted, {
            ('income', 600908, 20171231), ('income', 600908, 20181231), ('income', 601009, 20171231),
            ('income', 601128, 20171231), ('income', 603323, 20171231), ('income', 603323, 20181231),
            ('income', 601231, 20260630), ('balance', 601231, 20260630),
        })

    def test_comparison_boundaries_match_audit_and_general_reads(self):
        view = self._view()
        evidence = Load.df(_ROOT / 'evidence.feather', key_column=None, missing_ok=False)
        for table, code, period, published, start, stop in sorted(pit._COMPARISONS):
            amounts = evidence.loc[evidence.table.eq(table) & evidence.secid.eq(code)
                                   & evidence.end_date.eq(period) & evidence.available.eq(start)]
            self.assertFalse(amounts.empty)
            field = 'total_profit' if table == 'income' else 'total_assets'
            data = {
                'express': pd.DataFrame([dict(secid=code, ann_date=published)]),
                'disclosure': pd.DataFrame([dict(secid=code, actual_date=stop)]),
                table: pd.DataFrame([dict(secid=code, end_date=period, f_ann_date=stop, ann_date=published,
                                          report_type='1', comp_type='1' if code == 601231 else '2', update_flag=1,
                                          ebit=999., **{field: 222.})]),
            }
            key = (code, period)
            with (self.subTest(key=key, table=table),
                  patch.object(pit, '_read', side_effect=lambda name, _: data.get(name, pd.DataFrame())),
                  pit.financial_pit_cache()):
                for day in (_previous(published), published):
                    self.assertNotIn(key, view.statement(table, period, day)[0].index)
                for day in (start, _previous(stop)):
                    selected, conflicts = view.statement(table, period, day)
                    self.assertNotIn(code, conflicts.secid.values)
                    self.assertEqual(selected.at[key, 'available_date'], start)
                    self.assertTrue(pd.isna(selected.at[key, 'ebit']))
                    for r in amounts.itertuples():
                        self.assertEqual(selected.at[key, str(r.field)], r.value)
                    general, _ = view.statement(table, period, day, general_only=True)
                    self.assertEqual(key in general.index, code == 601231)
                official, _ = view.statement(table, period, stop)
                self.assertEqual(official.at[key, field], 222.)
                self.assertEqual(official.at[key, 'ebit'], 999.)
                spans = list(statement_intervals(view, table, period, stop, issuers={code}))
                self.assertEqual([w.events.at[code, 'start'] for w in spans], [start, stop])
                self.assertEqual(spans[0].rows.date_quality.item(), 'recovered_comparison')
                issues, counts = audit_period(view, table, period, stop, issuers={code})
                self.assertEqual(issues, [])
                self.assertEqual(counts['standard_unique'], 2)

    def test_announcement_price_and_formal_event_handoff(self):
        view = self._view()
        period, code = 20181231, 603323
        official = dict(secid=code, end_date=period, ann_date=20190117, f_ann_date=20190426,
                        report_type='1', comp_type='2', update_flag=1, total_profit=222.)
        data = {
            'express': pd.DataFrame([dict(secid=code, ann_date=20190117)]),
            'disclosure': pd.DataFrame([dict(secid=code, actual_date=20190426)]),
            'income': pd.DataFrame([official]),
        }
        key = (code, period)
        quotes = pd.DataFrame([dict(secid=code, date=20190118, close=6.50 * 1.331, high=6.54 * 1.331)])
        with (patch.object(fin, '_reviewed_pit', return_value=view),
              patch.object(pit, '_read', side_effect=lambda name, _: data.get(name, pd.DataFrame())),
              patch.object(fin.CALENDAR, 'qe_trailing', return_value=[period]),
              patch('src.data.DATAVENDOR.secid', return_value=pd.Index([code], name='secid')),
              patch('src.data.DATAVENDOR.TRADE.get_quotes', return_value=quotes.set_index(['secid', 'date']))):
            self.assertNotIn(key, fin.IS.get_ann_dt(20190117).index)
            self.assertEqual(fin.IS.get_ann_dt(20190118).at[key, 'published_date'], 20190117)
            values = anndt_phigh()(20190123).set_index('secid')
            self.assertEqual(values.at[code, 'anndt_phigh'], -0.006116207951070152)
            self.assertEqual(fin.IS.get_ann_dt(20190425).at[key, 'td_forward'], 20190118)
            self.assertEqual(fin.IS.get_ann_dt(20190426).at[key, 'td_forward'], 20190426)
            self.assertEqual(fin.IS.get_ann_dt(20190426, 0).at[key, 'td_forward'], 20190118)
            data['income'] = pd.DataFrame()
            self.assertNotIn(key, view.statement('income', period, 20190426)[0].index)
            self.assertEqual(fin.IS.get_ann_dt(20190426).at[key, 'td_forward'], 20190118)

    def test_weekend_successor_waits_for_its_first_quote(self):
        view = self._view()
        key = (600908, 20181231)
        data = {
            'express': pd.DataFrame([dict(secid=600908, ann_date=20190125)]),
            'disclosure': pd.DataFrame([dict(secid=600908, actual_date=20190330)]),
            'income': pd.DataFrame([dict(secid=600908, end_date=20181231, ann_date=20190125, f_ann_date=20190330,
                                         report_type='1', comp_type='2', update_flag=1, total_profit=222.)]),
        }
        with (patch.object(fin, '_reviewed_pit', return_value=view),
              patch.object(pit, '_read', side_effect=lambda name, _: data.get(name, pd.DataFrame())),
              patch.object(fin.CALENDAR, 'qe_trailing', return_value=[20181231])):
            self.assertEqual(view.statement('income', 20181231, 20190330)[0].at[key, 'total_profit'], 222.)
            self.assertEqual(fin.IS.get_ann_dt(20190330).at[key, 'td_forward'], 20190128)
            self.assertEqual(fin.IS.get_ann_dt(20190401).at[key, 'td_forward'], 20190401)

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
