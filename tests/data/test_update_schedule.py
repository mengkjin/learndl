"""Verify staged dispatch without downloading or publishing production data."""
from __future__ import annotations

from itertools import product
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from src.api.cli.data import UpdateProjectData
from src.api.pkgs.data import DataAPI
from src.api.pkgs.data_schedule import update_plan
from src.data import CoreDataUpdater, CustomDataUpdater, SellsideDataUpdater
from src.data.crawler import AnnouncementAgent
from src.data.update.custom.basic import BasicCustomUpdater
from src.data.update.custom.cne5 import CNE5Updater
from src.data.update.custom.labels import ClassicLabelsUpdater
from src.data.update.custom.st import STUpdater
from src.data.update.schedule import UpdateStage, ordered_names
from src.proj import Base, CALENDAR
from src.res.factor.api import RiskModelUpdater
from src.res.factor.risk import TuShareCNE5_Calculator

__all__ = []


class UpdateScheduleTest(TestCase):
    def test_stage_boundaries_and_dependencies(self):
        plan = update_plan()
        names = [name for batch in plan for name in batch.names]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(set(names), set(BasicCustomUpdater.registry) | {'SellsideDataUpdater'})
        self.assertEqual(names[:3], ['STUpdater', 'SellsideDataUpdater', 'CNE5Updater'])
        self.assertLess(names.index('CNE5Updater'), names.index('ClassicLabelsUpdater'))
        self.assertLess(names.index('ListingPriceUpdater'), names.index('CustomIndexUpdater'))
        with patch.object(ClassicLabelsUpdater, 'UPDATE_STAGE', UpdateStage.AFTER_CORE), \
                patch.object(CoreDataUpdater, 'update') as core:
            with self.assertRaisesRegex(ValueError, 'later stage'):
                DataAPI.update()
            core.assert_not_called()

    def test_intermediate_stage_and_invalid_graph(self):
        before = SimpleNamespace(UPDATE_STAGE=UpdateStage.AFTER_CORE, UPDATE_ORDER=100)
        intermediate = SimpleNamespace(UPDATE_STAGE=UpdateStage.AFTER_SELLSIDE, DEPENDS_ON=('before',))
        late = SimpleNamespace(UPDATE_STAGE=UpdateStage.AFTER_RISK, UPDATE_ORDER=-100)
        nodes = {'late': late, 'risk': CNE5Updater, 'middle': intermediate,
                 'before': before, 'STUpdater': STUpdater, 'sellside': SellsideDataUpdater}
        self.assertEqual(ordered_names(nodes), ['STUpdater', 'before', 'sellside', 'middle', 'risk', 'late'])
        late.UPDATE_STAGE = 'bad'
        with self.assertRaisesRegex(ValueError, 'Invalid update stage'):
            ordered_names(nodes)

    def test_dispatch_invokes_each_real_registry_entry_once(self):
        events: list[str] = []

        def record(name: str):
            def run(**kwargs):
                events.append(name)
                return Base.UpdateFlag.SUCCESS
            return run

        self.enterContext(patch('src.ops.tasks.update_records._UpdateRecords', []))
        self.enterContext(patch('src.ops.tasks.update_records.Logger'))
        expected = ['core', *(name for batch in update_plan() for name in batch.names), 'announcement']
        for name, updater in BasicCustomUpdater.registry.items():
            self.enterContext(patch.object(updater, 'update', side_effect=record(name)))
        for name, handler in [('core', CoreDataUpdater), ('SellsideDataUpdater', SellsideDataUpdater),
                              ('announcement', AnnouncementAgent)]:
            self.enterContext(patch.object(handler, 'update', side_effect=record(name)))
        DataAPI.update()
        self.assertEqual(events, expected)

    def test_daily_switches_and_failure_boundaries(self):
        events: list[str] = []

        def record(name: str):
            def run(**kwargs):
                events.append(name)
                return Base.UpdateFlag.SUCCESS
            return run

        failed = ''
        def custom(*, only: tuple[str, ...]):
            events.extend(only)
            if failed in only:
                return Base.UpdateFlag.FAILED.to_list()
            return Base.UpdateFlag.SUCCESS.to_list()

        self.enterContext(patch('src.ops.tasks.update_records._UpdateRecords', []))
        self.enterContext(patch('src.ops.tasks.update_records.Logger'))
        self.enterContext(patch.object(CoreDataUpdater, 'update', side_effect=record('core')))
        self.enterContext(patch.object(SellsideDataUpdater, 'update', side_effect=record('sellside')))
        self.enterContext(patch.object(CustomDataUpdater, 'update', side_effect=custom))
        self.enterContext(patch.object(AnnouncementAgent, 'update', side_effect=record('announcement')))
        for sell, model, derived in product((True, False), repeat=3):
            events.clear()
            DataAPI.update(sellside=sell, risk=model, affiliated=derived)
            self.assertEqual(events[0], 'core')
            self.assertEqual(events[-1], 'announcement')
            self.assertEqual(events.count('STUpdater'), int(derived))
            self.assertEqual(events.count('ClassicLabelsUpdater'), int(derived))
            self.assertEqual(events.count('CNE5Updater'), int(model))
            self.assertEqual(events.count('sellside'), int(sell))
            if derived:
                self.assertEqual(events[1], 'STUpdater')
                if model:
                    self.assertLess(events.index('CNE5Updater'), events.index('ClassicLabelsUpdater'))
        events.clear()
        for failed in ('STUpdater', 'CNE5Updater', 'ClassicLabelsUpdater'):
            events.clear()
            with self.assertRaisesRegex(RuntimeError, failed):
                DataAPI.update()
            self.assertNotIn('announcement', events)
            if failed == 'STUpdater':
                self.assertNotIn('CNE5Updater', events)
            if failed == 'CNE5Updater':
                self.assertNotIn('ClassicLabelsUpdater', events)

    def test_registry_owns_risk_and_minute_dependencies(self):
        registry = BasicCustomUpdater.registry
        BasicCustomUpdater.import_updaters()
        self.assertIs(registry['CNE5Updater'], CNE5Updater)
        self.assertIn('STUpdater', CNE5Updater.DEPENDS_ON)
        self.assertIn('CNE5Updater', ClassicLabelsUpdater.DEPENDS_ON)
        self.assertIn('MinCharsDailyUpdater', registry['MinCharsRollUpdater'].DEPENDS_ON)
        self.assertIn('MinCharsRollUpdater', registry['MinCharsTaggedUpdater'].DEPENDS_ON)
        with (patch.object(registry['MinCharsTaggedUpdater'], 'UPDATE_ORDER', -200),
              patch.object(registry['MinCharsRollUpdater'], 'UPDATE_ORDER', -150)):
            names = [updater.__name__ for updater in BasicCustomUpdater.iter_updaters()]
            self.assertLess(names.index('MinCharsDailyUpdater'), names.index('MinCharsRollUpdater'))
            self.assertLess(names.index('MinCharsRollUpdater'), names.index('MinCharsTaggedUpdater'))
        with patch.object(CNE5Updater, 'SELECTION_KEY', 'core.bad'):
            with self.assertRaisesRegex(ValueError, 'reserved'):
                update_plan()

    def test_cne5_keys_dispatch_once_and_preserve_calculator_windows(self):
        keys = CustomDataUpdater.selection_tree().all_leaf_keys()
        self.assertEqual([key for key in keys if 'cne5' in key.lower()], ['risk.cne5'])
        with (patch.object(TuShareCNE5_Calculator, 'update', return_value=Base.UpdateFlag.SUCCESS) as daily,
              patch.object(TuShareCNE5_Calculator, 'recalculate', return_value=Base.UpdateFlag.SUCCESS) as recalc,
              patch.object(TuShareCNE5_Calculator, 'rollback', return_value=Base.UpdateFlag.SUCCESS) as rollback,
              patch.object(CALENDAR, 'check_rollback_date'), patch.object(STUpdater, 'update') as st):
            both = ['risk.cne5', 'custom.CNE5Updater']
            UpdateProjectData._dispatch_partial(both, force=False, start=None, end=None)
            daily.assert_called_once_with()
            with patch.object(CALENDAR, 'update_schedule', return_value=(20240104, 20240105)):
                UpdateProjectData._dispatch_partial(both, force=True, start=20240104, end=20240105)
                recalc.assert_called_once_with(20240104, 20240105)
                RiskModelUpdater.selective_update(['risk.cne5'], force=True, start=20240104, end=20240105)
                self.assertEqual(recalc.call_count, 2)
            self.assertEqual(RiskModelUpdater.update().summarize(), Base.UpdateFlag.SUCCESS)
            self.assertEqual(daily.call_count, 2)
            RiskModelUpdater.rollback(20240104)
            rollback.assert_called_once_with(20240104)
            st.assert_not_called()

    def test_failed_risk_aborts_selected_dependents(self):
        with (patch.object(CNE5Updater, 'update', return_value=Base.UpdateFlag.FAILED),
              patch.object(ClassicLabelsUpdater, 'update') as labels):
            result = CustomDataUpdater.selective_update(['custom.ClassicLabelsUpdater', 'risk.cne5'])
            self.assertEqual(result, Base.UpdateFlag.FAILED)
            result = CustomDataUpdater.update(only=['ClassicLabelsUpdater', 'CNE5Updater']).summarize()
            self.assertEqual(result, Base.UpdateFlag.FAILED)
            labels.assert_not_called()

    def test_selective_keeps_exact_selection_and_force_range(self):
        seen: list[str] = []

        def selected(keys, *, force, start, end):
            self.assertEqual((force, start, end), (True, 20240104, 20240105))
            seen.extend(keys)
            return Base.UpdateFlag.SUCCESS

        for handler in (CoreDataUpdater, SellsideDataUpdater, CustomDataUpdater, AnnouncementAgent):
            self.enterContext(patch.object(handler, 'selective_update', side_effect=selected))
        keys = ['core.tushare', 'custom.STUpdater', 'sellside.test', 'risk.cne5',
                'custom.CustomIndexUpdater.MicroCap_400', 'announcement.sse']
        UpdateProjectData._dispatch_partial(keys[::-1], force=True, start=20240104, end=20240105)
        self.assertEqual(seen, keys)
        seen.clear()
        UpdateProjectData._dispatch_partial(['risk.cne5'], force=True, start=20240104, end=20240105)
        self.assertEqual(seen, ['risk.cne5'])
        seen.clear()
        with self.assertRaises(ValueError):
            UpdateProjectData._dispatch_partial(['core.tushare', 'custom.bad'], force=False, start=None, end=None)
        self.assertEqual(seen, [])
