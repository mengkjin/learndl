"""Isolated BSE risk, factor calendar and downstream admission checks."""
from __future__ import annotations

from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.data.loader import DATAVENDOR
from src.ops import financial_version_replay as replay
from src.ops.maintenance_jobs import financial_adjustments as adj, financial_bse_dependents as dep
from src.ops.maintenance_jobs import financial_price_dependents, financial_replay, financial_returns
from src.proj import CALENDAR, DB, PATH, Save
from src.res.derived import daily_risk
from src.res.risk import market_daily

__all__ = []


class BseDependentsTest(TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.days: list[int] = list(dep._DAYS)
        self.targets = {'exposure/daily_risk': self.days, 'market_daily/risk': self.days}
        self.prior = pd.DataFrame(dict(date=[20211112, 20211116, 20211115, 20211117], risk=[0., 1., 2., 3.]))
        self.fresh = pd.DataFrame(dict(date=self.days, risk=[42., 91.]))

    def _file(self, src: str, key: str, day: int | None = None) -> Path:
        path = dep._frozen(self.base, src, key, day)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def test_groups_and_no_unrelated_expansion(self):
        groups = financial_replay._full_groups()
        groups['values'].extend(financial_returns.MARKET_FACTORS)
        groups['values'] = sorted(set(groups['values']) - set(adj.PRICE_FACTORS))
        groups['components'].extend(adj.PRICE_FACTORS)
        dep.expand_groups(groups)
        names = list(chain.from_iterable(groups.values()))
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(dep._WINDOWS), 97)
        self.assertTrue({'ff_r2_1m', 'price_potential', 'umr_raw_12m', 'inday_amap_orig', 'turn_unexpected'}
                        <= set(groups['components']))
        self.assertTrue({'umr_raw_1m', 'umr_raw_3m', 'umr_raw_6m', 'umr_raw_12m'}.isdisjoint(groups['values']))
        self.assertTrue({'dtop', 'holding_num', 'flow_corr_elsm', 'inday_maxdd', 'analyst_recognition'}
                        .isdisjoint(dep._WINDOWS))
        self.assertTrue(set(dep.BSE_BLOCKS) <= set(adj.PRICE_BLOCKS))
        for name in dep._WINDOWS:
            self.assertEqual(dep.FactorCalculator.get(name).factor_name, name)
        with self.assertRaises(ValueError):
            dep.expand_groups(groups)

    def test_sessions_lag_ff3_previous_valuation_and_offcycle(self):
        dates = list(map(int, CALENDAR.range(20211115, 20230131, 'td', until_today=False)))
        with patch.object(CALENDAR, 'trade_dates', return_value=dates):
            for name, start, stop in (('lncap', 0, 2), ('ff_mom_1m', 0, 23), ('turn_unexpected', 0, 85),
                                      ('mom_1m', 0, 22), ('mom_12m_1m', 21, 274), ('mom_high_volcv', 0, 21)):
                stored, expected = dep.limit_dates(name, set(dates), set(dates[::5]))
                self.assertEqual(sorted(stored), dates[start:stop])
                self.assertEqual(expected, stored.intersection(dates[::5]))
            self.assertEqual(dep.limit_dates('umr_raw_12m', set(dates), set()), (set(dates), set()))

    def test_grids_reject_missing_duplicate_and_changed_members(self):
        calc = Mock(init_date=20110101)
        calc.stored_dates.return_value = self.days
        calc.update_calendar.slice.return_value = self.days
        with (patch.object(dep, '_WINDOWS', {'lncap': range(1)}),
              patch.object(dep.FactorCalculator, 'get', return_value=calc),
              patch.object(financial_returns, 'statistics_dates', return_value={}),
              patch.object(DATAVENDOR, 'secid', return_value=np.array([1, 2]))):
            calc.load_factor.return_value = pd.DataFrame(dict(secid=[2, 1]))
            dep.check_grids(self.days[-1], Mock())
            for codes in ([1, 1], [1, 3]):
                calc.load_factor.return_value = pd.DataFrame(dict(secid=codes))
                with self.assertRaisesRegex(ValueError, 'security grid'):
                    dep.check_grids(self.days[-1], Mock())
            calc.stored_dates.return_value = []
            with self.assertRaisesRegex(ValueError, 'missing partition'):
                dep.check_grids(self.days[-1], Mock())

    def test_missing_receipt_and_source_cannot_cancel_each_other(self):
        values = {'lncap': self.days}
        plan = dict(groups={'components': ['lncap']}, through=self.days[-1], values=values, return_stats={})
        with (patch.object(dep, '_WINDOWS', {'lncap': range(1)}),
              patch.object(dep.momentum_umr_raw, '__all__', []),
              patch.object(dep.FactorCalculator, 'get', return_value=Mock(
                  init_date=20110101, update_step=1, final_date=20991231))):
            for day in self.days:
                self._file('trade', 'day_val', day).touch()
                self._file('stock_factor', 'lncap', day).touch()
            dep.verify_plan(plan, self.base, self.days)
            values['lncap'] = self.days[:1]
            with self.assertRaisesRegex(ValueError, 'raw factor'):
                dep.verify_plan(plan, self.base, self.days)
            self._file('stock_factor', 'lncap', self.days[1]).unlink()
            with self.assertRaisesRegex(ValueError, 'raw factor'):
                dep.verify_plan(plan, self.base, self.days)

    def test_bound_minute_risk_sources_and_fallback(self):
        calendar = list(map(int, CALENDAR.range(20211001, 20211231, 'td', until_today=False)))
        Save.df(pd.DataFrame(dict(calendar=calendar, trade=1)), self._file('information', 'calendar'))
        Save.df(self.prior, self._file('market_daily', 'risk'))
        for day in self.days:
            for src, key in (('trade', 'day_moneyflow'), ('exposure', 'daily_risk')):
                self._file(src, key, day).write_bytes(b'frozen')
        with self.assertRaisesRegex(ValueError, 'minute input'):
            dep.risk_targets(self.base)
        for day in calendar:
            self._file('trade', '5min', day).write_bytes(b'5min')
        self.assertEqual(dep.risk_targets(self.base), self.targets)
        inputs = dep.risk_inputs(self.base)
        self.assertEqual(len(inputs), 45)
        self._file('trade', 'min', self.days[1]).write_bytes(b'min')
        self.assertNotEqual(dep.risk_inputs(self.base), inputs)
        self.assertEqual(len(dep.risk_inputs(self.base)), 46)
        self.assertEqual(set(adj.outputs({'targets': self.targets})),
                         {('exposure', 'daily_risk', d) for d in self.days} | {('market_daily', 'risk', None)})

    def test_frozen_minute_alias_and_mapped_overlap(self):
        day = self.days[1]
        path = self.base / 'interim' / PATH.datablock.relative_to(PATH.interim) / 'fit' / 'X_trade_30m.mmap'
        path.mkdir(parents=True)
        Save.df(pd.DataFrame(dict(secid=[837821], minute=[0])), self._file('trade', '30min', day))
        with (patch.object(dep.Load, 'mmap', return_value={'index': {'date': [day]}}),
              patch.object(dep, 'affected_ids', return_value={920821})):
            with self.assertRaisesRegex(ValueError, 'minute block repair'):
                dep._check_minutes(self.base)
            Save.df(pd.DataFrame(dict(secid=[123], minute=[0])), self._file('trade', '30min', day))
            self.assertEqual(dep._check_minutes(self.base), {self._file('trade', '30min', day)})

    def test_overlay_only_market_keys_and_resumption(self):
        book = Mock()
        with self.assertRaises(RuntimeError):
            dep.rebuild_risks(self.base, self.targets, book)
        stock = pd.DataFrame(dict(secid=[12, 13], true_range=[.08, .12]))
        with (patch.object(financial_price_dependents, '_isolated', return_value=Mock()),
              patch.object(replay, '_ADJUSTED_BASE', self.base),
              patch.object(dep, '_market_table', return_value=self.prior),
              patch.object(DB, 'load', return_value=stock),
              patch.object(daily_risk, 'calc_daily_risk', return_value=stock) as calc,
              patch.object(market_daily, 'calc_market_daily_risk',
                           side_effect=[self.fresh.iloc[:1], self.fresh.iloc[1:]]),
              patch.object(dep, '_publish') as publish):
            book.receipts.return_value = {'exposure/daily_risk/20211115': True}
            dep.rebuild_risks(self.base, self.targets, book)
            calc.assert_called_once_with(20211116)
            self.assertEqual(publish.call_count, 2)
            merged = publish.call_args.args[1]
            self.assertEqual(merged.risk.tolist(), [0., 91., 42., 3.])
            self.assertEqual(merged.date.tolist(), self.prior.date.tolist())
            self.assertEqual(self.prior.risk.tolist(), [0., 1., 2., 3.])
            book.receipts.return_value = {'exposure/daily_risk/20211115': True,
                                          'exposure/daily_risk/20211116': True, 'market_daily/risk': True}
            dep.rebuild_risks(self.base, self.targets, book)
            self.assertEqual(publish.call_count, 2)
            with self.assertRaisesRegex(ValueError, 'scope'):
                dep.rebuild_risks(self.base, {'market_daily/risk': self.days}, book)
        with self.assertRaisesRegex(ValueError, 'market risk'):
            dep._merge_market(self.prior, self.fresh.assign(risk=np.nan))

    def test_audit_market_weights_and_untouched_history(self):
        upper = self.base / 'upper'
        prior = self.prior.rename(columns={'risk': 'market_day_turnover'})
        Save.df(prior, self._file('market_daily', 'risk'))

        def save(frame, src, key, day=None):
            Save.df(frame, upper / self._file(src, key, day).relative_to(self.base / 'data'))

        for day in self.days:
            save(pd.DataFrame(dict(secid=[837821, 2], turn_fl=[2., 4.], preclose=[1., 1.])), 'trade', 'day', day)
            save(pd.DataFrame(dict(secid=[837821, 2], float_share=[1., 3.])), 'trade', 'day_val', day)
            save(pd.DataFrame(dict(secid=[2, 920821], turnover=[.04, .02])), 'exposure', 'daily_risk', day)
        current = prior.copy()
        current.loc[current.date.isin(self.days), 'market_day_turnover'] = .035
        save(current, 'market_daily', 'risk')
        dep.verify_risks(self.base, upper)
        current.at[1, 'market_day_turnover'] = .02
        save(current, 'market_daily', 'risk')
        with self.assertRaisesRegex(ValueError, 'market turnover'):
            dep.verify_risks(self.base, upper)
        current.at[0, 'market_day_turnover'] = .01
        save(current, 'market_daily', 'risk')
        with self.assertRaises(AssertionError):
            dep.verify_risks(self.base, upper)
