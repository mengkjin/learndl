"""Guards on frozen analyst inputs, factor schedules and replay grid drift."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd

from src.data.loader import DATAVENDOR
from src.ops.maintenance_jobs import financial_consensus as consensus
from src.proj import DB, PATH

__all__ = []


class ConsensusAdmissionTest(TestCase):
    def test_report_bytes_and_years(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            with patch.object(DB.DBPath, 'Parent', return_value=folder):
                with self.assertRaises(ValueError):
                    consensus.report_digest(20110104)
                files = []
                for day in [20100103, 20110104, 20110105]:
                    file = folder / str(day // 10000) / f'report.{day}.feather'
                    file.parent.mkdir(exist_ok=True)
                    file.write_bytes(b'old')
                    files.append(file)
                old = consensus.report_digest(20110104)
                files[-1].write_bytes(b'future')
                self.assertEqual(consensus.report_digest(20110104), old)
                files[0].write_bytes(b'new')
                self.assertNotEqual(consensus.report_digest(20110104), old)

    def test_union_and_missing_market(self):
        self.assertEqual(consensus.planned_dates(4, [1, 4], [2], [3, 5], {1, 2, 3, 4}), [1, 2, 3, 4])
        with self.assertRaisesRegex(ValueError, 'day_val'):
            consensus.planned_dates(4, [1], [2], [3], {1, 2})

    def test_incomplete_grid_is_never_numerical_review(self):
        day = 20241231
        with (patch.object(consensus, 'FORECASTS', ('etop_est',)),
              patch.object(consensus.forecast, 'etop_est') as cls,
              patch('src.ops.maintenance_jobs.financial_returns.statistics_dates', return_value={}),
              patch.object(DB, 'dates') as dates, patch.object(DATAVENDOR, 'secid', return_value=[1, 2])):
            dates.return_value.slice.return_value = [day]
            calc = cls.return_value
            calc.stored_dates.return_value = [day]
            calc.update_calendar.slice.return_value = [day]
            for ids in ([1], [1, 1], [1, 3], [1, 2]):
                calc.load_factor.return_value = pd.DataFrame({'secid': ids})
                if ids == [1, 2]:
                    consensus.check_grids(day, Mock())
                else:
                    with self.assertRaisesRegex(ValueError, 'consensus grids'):
                        consensus.check_grids(day, Mock())

    def test_independent_acceptance_rejects_missing_off_cycle_and_roster(self):
        days = [20110104, 20110105]
        names = list(consensus.FORECASTS)
        values = {name: days for name in names}
        plan = dict(through=days[-1], values=values,
                    return_stats={}, groups=dict(values=names))
        with TemporaryDirectory() as temp:
            base = Path(temp).resolve()
            for d in days:
                for source, key in [('trade', 'day_val'), *(('stock_factor', name) for name in names)]:
                    file = base / 'data' / DB.DBPath.PathExact(source, key, d).relative_to(PATH.data)
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.touch()
            consensus.verify_plan(plan, base, days)
            values['roe_est'] = days[:1]
            with self.assertRaisesRegex(ValueError, 'roe_est'):
                consensus.verify_plan(plan, base, days)
            names.remove('roe_est')
            with self.assertRaisesRegex(ValueError, 'raw factor'):
                consensus.verify_plan(plan, base, days)

    def test_frozen_quote_alias_does_not_follow_live_directory(self):
        from src.ops import financial_replay_acceptance as audit
        from src.shared.numeric.ht_master import COLUMNS

        with TemporaryDirectory() as temp:
            base = Path(temp).resolve()
            frozen = base / 'interim' / 'blocks' / 'fit' / 'X_trade_day.mmap'
            frozen.mkdir(parents=True)
            live = base / 'live'
            (live / 'blocks' / 'fit' / 'X_day.mmap').mkdir(parents=True)
            with (patch.object(PATH, 'interim', live), patch.object(PATH, 'datablock', live / 'blocks'),
                  patch.object(audit, '_frozen_dates', return_value=[20100104, 20250422]),
                  patch.object(audit.Load, 'mmap', return_value={'index': {'date': [20250422]}})):
                panels = {key: [20100104, 20250422] for key in COLUMNS}
                with self.assertRaisesRegex(audit.ReplayDifference, 'fit/day'):
                    audit._check_frozen_dependents(base, 20250422, panels, {}, adjusted=True, created=panels)
                audit._check_frozen_dependents(base, 20250422, panels, {'fit/day': [20250422]}, adjusted=True,
                                               created=panels)
