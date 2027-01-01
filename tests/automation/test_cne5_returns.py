"""Test reviewed CNE5 return dependencies against isolated database partitions."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd

from src.ops import financial_version_replay as replay
from src.ops.maintenance_jobs import financial_replay as job, financial_returns as returns
from src.proj import CALENDAR, DB, PATH
from src.res.factor.calculator.factor_storage import load_stats
from src.res.factor.calculator.factor_calc import WeightedPoolingCalculator
from src.shared.numeric.return_version import RETURN_VERSION

__all__ = []


class CNE5ReturnsTest(TestCase):
    def setUp(self):
        self.days = list(map(int, CALENDAR.range(20250102, 20250430, 'td')))[:42]
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(PATH, 'data', self.root))
        self.enterContext(patch.object(PATH, 'export', self.root / 'Export'))
        self.db = self.enterContext(closing(sqlite3.connect(':memory:')))
        self.book = job.Repair(self.db, Mock(), 0, revision='return_test', scoped=True)

    def test_market_dependencies_and_pooling_run_after_residuals(self):
        names = [*returns.MARKET_FACTORS, *returns.EVENT_FACTORS]
        self.assertEqual(len(set(names)), 14)
        self.assertTrue(set(names).isdisjoint(n for g in job._full_groups().values() for n in g))
        for name in names:
            self.assertEqual(job.FactorCalculator.get(name).factor_name, name)
        phases = []
        groups = dict(values=['beta_1m'], components=[], composite=[],
                      residuals=['umr_new_1m', 'mom_aog', *returns.EVENT_FACTORS])
        plan = dict(through=self.days[-1], groups=groups, gaps={}, return_stats={'risk_beta': {'daily': self.days[:1]}},
                    values={name: self.days for group in groups.values() for name in group})
        self.book.mark('scope', 'manifest', plan)
        self.book.mark('scope', 'regression', self.days)

        def stage(name, run):
            if name == 'datablocks':
                return True
            return run(self.book) is not False

        def compare(book, guard, names, *args, **kwargs):
            phases.extend(names)
            return True

        def weights(book, calc, days):
            phases.append('weights/' + calc.factor_name)

        with (patch.object(job.DataBlock, 'path_preprocess'), patch.object(job.DataBlock, 'preprocess_dates',
              return_value=self.days), patch.object(job.ClassicLabelsUpdater, 'LABEL_TYPES', ()),
              patch.object(job, '_full_inventory'), patch.object(job, '_compare', side_effect=compare),
              patch.object(job, '_risk_stages'), patch.object(job, '_labels', return_value=True),
              patch.object(job, 'DATAVENDOR'), patch.object(CALENDAR, 'updated', return_value=self.days[-1]),
              patch.object(returns, 'rebuild_weights', side_effect=weights),
              patch.object(returns, 'rebuild_statistics') as stats):
            result, _ = job._full_outputs(self.book.guard, stage, lambda name: self.book, reviewed=True)
        self.assertEqual(result, 'complete')
        self.assertEqual(phases, ['beta_1m', 'umr_new_1m', 'mom_aog',
                                  *('weights/' + n for n in returns.EVENT_FACTORS), *returns.EVENT_FACTORS])
        targets = stats.call_args.args[1]
        self.assertEqual(targets['risk_beta']['daily'], self.days[:1])
        self.assertEqual(targets['event_factor_momentum']['weekly'], self.days[:-5])

    def test_quote_digest_includes_seed_and_adjusted_endpoints(self):
        days = list(map(int, CALENDAR.range(20021105, 20050104, 'td')))
        self.assertEqual(len(days), 526)
        files = {}
        for key in ('day', 'day_val', 'adjprice'):
            files[key] = self.root / key
            files[key].write_bytes(key.encode())
        seed = self.root / 'seed'
        seed.write_bytes(b'seed')
        def source(src, key, day):
            return seed if day == days[0] else files[key]

        with patch.object(DB.DBPath, 'PathExact', side_effect=source):
            before = replay._quote_digest(days)
            seed.write_bytes(b'changed')
            self.assertNotEqual(replay._quote_digest(days), before)
            files['adjprice'].unlink()
            with self.assertRaisesRegex(replay.ReplayDifference, 'adjprice'):
                replay._quote_digest(days)
            with self.assertRaisesRegex(replay.ReplayDifference, 'seed'):
                replay._quote_digest(days[1:])

    def test_return_scope_never_silently_restates(self):
        with patch('src.data.util.prices.supplement.AdjfactorBook') as cls:
            cls.return_value.dates.return_value = [20250102]
            scope = replay._return_scope({'through': 20261231})
            cls.return_value.dates.assert_called_once_with(asof=20261231)
            self.assertEqual(scope['return_version'], RETURN_VERSION)
            self.assertEqual(scope['visible_days'], 1)
            self.assertEqual(scope['adjfactor_mode'], 'frozen_raw')
            with self.assertRaisesRegex(replay.ReplayDifference, 'restatement'):
                replay._return_scope({'through': 20261231, 'review_asof': 20270101})

    def test_old_statistics_supply_dates_only_and_resume_after_first_batch(self):
        name = 'risk_beta'
        calc = job.FactorCalculator.get(name)
        days = self.days
        old = pd.DataFrame({'date': days, 'ic': -99.})
        DB.save(old, 'factor_stats_daily', name, vb_level='never')
        before = DB.DBPath.PathExact('factor_stats_daily', name).read_bytes()
        with self.assertRaisesRegex(ValueError, 'return_version'):
            load_stats('daily', name)
        self.assertEqual(returns.statistics_inventory(), {name: {'daily': days}})
        self.assertEqual(returns.statistics_dates(name), {'daily': days})
        self.db.execute("INSERT INTO checkpoints VALUES ('run','factors',?)", ('{"risk_beta":[20250102]}',))
        with closing(sqlite3.connect(self.root / 'formula.sqlite')) as source:
            self.db.commit()
            self.db.backup(source)
        carry, _ = job._formula_pending(self.book.guard, False, source=self.root / 'formula.sqlite')
        self.assertEqual(carry, {name: {'daily': [days[0]]}})
        plan = {name: dict(daily=days, weekly=[])}
        calls = []

        def compute(batch):
            calls.append(list(batch))
            if len(calls) == 2:
                raise InterruptedError
            result = Mock()
            result.daily_stats.return_value = pd.DataFrame({'date': list(batch), 'ic': .125})
            return result

        with patch.object(type(calc), 'Factor', side_effect=compute):
            with self.assertRaises(InterruptedError):
                returns.rebuild_statistics(self.book, plan)
            self.assertEqual(load_stats('daily', name).date.tolist(), days[:40])
            returns.rebuild_statistics(self.book, plan)
            returns.rebuild_statistics(self.book, plan)
            with self.assertRaisesRegex(ValueError, 'Changed statistics'):
                returns.rebuild_statistics(self.book, {name: dict(daily=days[:-1], weekly=[])})
        self.assertEqual(calls, [days[:40], days[40:], days[40:]])
        frame = load_stats('daily', name)
        self.assertEqual(frame.date.tolist(), days)
        self.assertTrue(frame.ic.eq(.125).all())
        path = DB.DBPath.PathExact('factor_stats_daily', name)
        self.assertEqual((path.parent / '.return_test_backup' / path.name).read_bytes(), before)

    def test_weights_use_new_inputs_once_and_preserve_retired_end(self):
        name = 'event_factor_momentum_test'
        calc = job.FactorCalculator.get(name)
        assert isinstance(calc, WeightedPoolingCalculator)
        days = self.days[:3]
        frame = pd.DataFrame(dict(date=days))
        for field in calc.sub_factors:
            frame[field] = .25
        DB.save(frame, 'pooling_weight', name, vb_level='never')
        expected = frame.assign(risk_beta=.5, btop=0.)
        with patch.object(type(calc), 'calc_pooling_weight', return_value=expected) as compute:
            self.assertTrue(calc.loaded_weight.risk_beta.eq(.25).all())
            returns.rebuild_weights(self.book, calc, days)
            returns.rebuild_weights(self.book, calc, days)
            self.assertTrue(calc.loaded_weight.risk_beta.eq(.5).all())
            compute.assert_called_once_with(dates=days, overwrite=True)
            with self.assertRaisesRegex(ValueError, 'Changed pooling'):
                returns.rebuild_weights(self.book, calc, self.days)
