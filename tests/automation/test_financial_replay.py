"""Exercise the new maintenance ledgers without touching production outputs."""
from __future__ import annotations

from contextlib import closing, nullcontext
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.ops import nightly_factor_repair as formula
from src.ops.maintenance_jobs import financial_conflicts as conflicts, financial_delta as delta
from src.ops.maintenance_jobs import financial_filings as source, financial_replay as job
from src.ops.maintenance_work import _continuous, _remaining
from src.proj import Dates

from tests.automation.fixtures.financial_inputs import december_26_inputs

__all__ = []


class ReplayTest(unittest.TestCase):
    def test_feather_restart_ignores_v2_receipts_and_resumes_only_v3(self):
        root = self.path.parent / 'machine'
        old = root / 'financial_history_replay_v2'
        old.mkdir(parents=True)
        previous = old / 'progress.sqlite'
        previous.write_bytes(b'retired ledger must not be opened')
        task = next(j for j in _continuous() if j.identity == 'financial_history_replay')._replace(revision=job._FULL_REVISION)
        guard = SimpleNamespace(stage_reports=SimpleNamespace(job=task))
        seen = []

        def execute(db, guard, reserve, revision):
            self.assertEqual(revision, task.revision)
            self.assertEqual(Path(db.execute('PRAGMA database_list').fetchone()[2]).resolve(),
                             (root / task.revision / 'progress.sqlite').resolve())
            ledger = job.Repair(db, guard, reserve, revision=revision, scoped=True)
            seen.append(ledger.read('values', 'etop/20230911'))
            ledger.mark('values', 'etop/20230911')
            return 'complete', ''

        with (patch.object(job, 'PATH', SimpleNamespace(local=root.parent)),
              patch.object(job, 'MACHINE', SimpleNamespace(name=root.name)),
              patch.object(job, 'disk_reserve_gib', return_value=0),
              patch.object(job, 'replay_conflict_archive', return_value=nullcontext()),
              patch.object(job, '_execute', side_effect=execute)):
            job.run_full(guard, 0.)
            job.run_full(guard, 0.)
            guard.stage_reports.job = task._replace(revision=old.name)
            with self.assertRaisesRegex(RuntimeError, 'task revision'):
                job.run_full(guard, 0.)
        self.assertEqual(seen, [None, True])
        self.assertEqual(previous.read_bytes(), b'retired ledger must not be opened')

    def test_rebuild_preserves_checkpoint_identity(self):
        from src.ops.scheduling.data_maintenance import Checkpoint
        from src.data.preprocess import nightly_rebuild

        guard = Mock(spec=Checkpoint, side_effect=InterruptedError)
        ledger = SimpleNamespace(guard=guard, prefix='test')
        with (patch.object(nightly_rebuild.PrePros, 'get_processor', return_value=object()),
              self.assertRaises(InterruptedError)):
            job.rebuild_block(ledger, 'test', 'fit', 'quality', repair_dates={20250829})
        guard.assert_called_once()
        self.assertEqual(guard.call_args.kwargs, {'item': 'fit/quality/check_existing'})

    def setUp(self):
        self.db = self.enterContext(closing(sqlite3.connect(':memory:')))
        self.guard = Mock()
        self.path = Path(self.enterContext(TemporaryDirectory())) / 'data.feather'
        self.path.touch()

    def test_independent_job_identity_and_registered_factors(self):
        jobs = _continuous()
        new = {'financial_filings', 'financial_replay'}
        existing = {j.key: ('complete', '', 0) for j in jobs if j.identity not in new}
        ready = _remaining(jobs, existing)
        self.assertEqual([j.identity for j in jobs if ready.get(j.key) == 0], ['financial_filings'])
        filings = next(j for j in jobs if j.identity == 'financial_filings')
        existing[filings.key] = ('complete', '', 0)
        ready = _remaining(jobs, existing)
        self.assertEqual({j.identity for j in jobs if ready.get(j.key) == 0}, {'financial_replay'})
        inventory = [name for names in job._groups(False).values() for name in names]
        self.assertEqual(len(inventory), len(set(inventory)))
        self.assertEqual(len(job._groups(True)['values']), 6)
        self.assertFalse(set(job._groups(True)['values']) & set(inventory))
        self.assertTrue(set(job._INPUTS) <= set(inventory))
        self.assertTrue({name for dep in job._INPUTS.values() for name in dep} <= set(inventory))
        self.assertTrue({'liab_equ', 'exret_std12m', 'exret_std1m', 'mom_aaa'} <= set(inventory))
        for name in inventory:
            self.assertEqual(job.FactorCalculator.get(name).factor_name, name)
        self.assertNotIn('inday_regain_conf_persist', inventory)
        self.assertNotIn('dtop_stability', inventory)

    def test_due_holding_precedes_replay_without_resetting_the_retry_deadline(self):
        jobs = _continuous()
        holding, replay = 'fund_holding_repair', 'financial_replay'
        current = {j.identity: j for j in jobs}
        existing = {j.key: ('complete', '', 0) for j in jobs if j.identity not in (holding, replay)}
        self.assertEqual(current[holding].revision, 'holding_disclosures_v1')
        existing[current[holding].key] = ('waiting on data', '', 100)
        ready = _remaining(jobs, existing)
        self.assertEqual([j.identity for j in jobs if ready.get(j.key, float('inf')) <= 99], [replay])
        self.assertEqual([j.identity for j in jobs if ready.get(j.key, float('inf')) <= 100], [holding, replay])

    def test_finance_stages_finish_before_the_single_cne5_replay(self):
        task = next(j for j in _continuous() if j.identity == 'financial_replay')
        assert task.stages is not None
        self.assertEqual(task.stages['values']['revision'], 'v1')
        self.assertEqual(task.stages['fcfe_values']['revision'], 'v2')
        self.assertEqual(task.stages['reviewed_values']['revision'], 'v4')
        self.assertEqual(task.stages['pit_review']['revision'], 'v4')
        self.assertEqual(task.stages['income_review']['revision'], 'v4')
        self.assertEqual(task.stages['pit_review']['after'], [])
        self.assertEqual(task.stages['income_review']['after'], ['pit_review'])
        self.assertIn('income_review', task.stages['statistics']['after'])
        self.assertEqual(len(job._INCOME_REVIEW_START), 65)
        self.assertEqual(job._INCOME_REVIEW_START['dedt_acce'], 20221208)
        self.assertEqual(job._INCOME_REVIEW_START['ratio_quick'], 20240423)
        self.assertEqual(job._INCOME_REVIEW_START['gp_margin_qtr'], 20240427)
        for name in job._INCOME_REVIEW_START:
            self.assertEqual(job.FactorCalculator.get(name).factor_name, name)
        self.assertEqual(task.stages['exposure']['revision'], 'v3')
        self.assertEqual(task.stages['exposure']['after'], ['fcfe_values', 'income_review', 'reviewed_values'])
        self.assertEqual(task.stages['reviewed_values']['after'], ['composite'])
        self.assertEqual(task.stages['residuals']['after'], ['exposure'])
        self.assertEqual(task.stages['datablocks']['after'], ['labels', 'risk', 'statistics'])
        before = {'groups': {'values': ['liab_equ'], 'components': [], 'composite': [], 'residuals': []},
                  'values': {'liab_equ': []}}
        cash = {'groups': {'values': ['fcfetop_qtr']}, 'values': {'fcfetop_qtr': []}}
        order = []

        def run_stage(guard, name, contract, legacy, recorded, execute):
            order.append(name)
            return execute()

        def risk(guard, run, ledger_for, *, inherit_legacy, exposure_only, handoff):
            self.assertTrue(inherit_legacy)
            self.assertFalse(exposure_only)
            self.assertIsNone(handoff)
            run('exposure', lambda ledger: ledger.mark('scope', 'regression', []))
            run('risk', lambda ledger: True)
            return set()

        with (patch.object(job, '_freeze', side_effect=[before, cash]),
              patch.object(job, 'audit_conflicts'),
              patch.object(job, 'stage', side_effect=run_stage),
              patch.object(job, '_compare', return_value=True),
              patch.object(job, '_risk_stages', side_effect=risk) as replay,
              patch.object(job, '_labels', return_value=True),
              patch.object(job, '_stats'),
              patch.object(job.FactorCalculator, 'get', return_value=Mock(init_date=20110101, category1='value',
                                                                        stored_dates=Mock(return_value=[]))),
              patch.object(job.DATAVENDOR.RISK, 'clear_all')):
            self.assertEqual(job._execute(self.db, self.guard, 0, job._REVISION)[0], 'complete')
        replay.assert_called_once()
        self.assertEqual(order, ['pit_review', 'income_review', 'fcfe_values', 'values', 'components', 'composite', 'reviewed_values',
                                 'exposure', 'risk', 'labels', 'residuals', 'statistics', 'datablocks'])

    def test_full_replay_retains_input_order_and_retires_old_calculations(self):
        jobs = _continuous()
        by_id = {j.identity: j for j in jobs}
        order = ['financial_replay', 'financial_versions', 'financial_history_replay']
        states = {j.key: ('complete', '', 0) for j in jobs if j.identity not in order}
        with patch('src.ops.maintenance_work.release_id', return_value=''):
            for name in order:
                ready = _remaining(jobs, states)
                self.assertEqual([j.identity for j in jobs if ready.get(j.key) == 0], [name])
                states[by_id[name].key] = ('complete', '', 0)
            self.assertFalse(any(t == 0 for t in _remaining(jobs, states).values()))
        self.assertEqual(by_id['factorseq_stock_blocks'].after, ('joint_history_acceptance',))
        self.assertEqual(by_id['financial_replay'].revision, job._REVISION)
        self.assertTrue(by_id['financial_replay'].handler.endswith(':retired'))
        with patch.object(job, '_run', side_effect=AssertionError):
            self.assertEqual(job.retired(self.guard, 0.)[0], 'complete')
        self.assertEqual(by_id['financial_history_replay'].revision, job.REVIEWED_REPLAY)
        self.assertTrue(by_id['financial_history_replay'].handler.endswith(':run_managed'))
        self.assertTrue(by_id['factorseq_stock_blocks'].handler.endswith(':verify_stock'))
        self.assertNotIn(job._FULL_REVISION, (job._REVISION, job._HISTORY_REVISION))
        old_stages = by_id['financial_replay'].stages or {}
        new_stages = by_id['financial_history_replay'].stages or {}
        self.assertEqual(old_stages['income_review']['revision'], 'v4')
        self.assertEqual(old_stages['values']['revision'], 'v1')
        self.assertEqual(old_stages['handoff']['after'], ['exposure'])
        self.assertEqual(set(new_stages), {'publication'})
        self.assertLessEqual(set(job._REVIEWED_START), set().union(*job._groups(False).values()))

    def test_only_original_run_enters_strict_policy_and_resets_on_pause(self):
        from src.data.loader import financial_data

        def inspect(guard, revision):
            self.assertEqual(financial_data._LEGACY_HISTORY.get(), revision == job._REVISION)
            self.assertEqual(financial_data.uses_frozen_financial_replay(), revision == job._REVISION)
            raise InterruptedError

        with patch.object(job, '_run', side_effect=inspect) as replay:
            for handler in (job.run, job.run_history):
                with self.assertRaises(InterruptedError):
                    handler(self.guard, 0.)
                self.assertFalse(financial_data._LEGACY_HISTORY.get())
                self.assertFalse(financial_data.uses_frozen_financial_replay())
        self.assertEqual([call.args[1] for call in replay.call_args_list], [job._REVISION, job._HISTORY_REVISION])

    def test_full_inventory_disjoint_dependencies_and_only_interior_gaps(self):
        groups = job._full_groups()
        names = [n for group in groups.values() for n in group]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(names), 245)
        self.assertLessEqual(set(job._groups(True)['values']), set(groups['values']))
        self.assertTrue(set(job.momentum_umr_new.__all__).issubset(groups['residuals']))
        self.assertNotIn('dtop_rank3y', names)
        self.assertTrue(set(job._RESIDUALS).isdisjoint(groups['values']))
        for name in names:
            self.assertEqual(job.FactorCalculator.get(name).factor_name, name)
        book = job.Repair(self.db, self.guard, 0, revision='inventory', scoped=True)
        days = [20250901, 20250902, 20250903, 20250904, 20250905, 20250908]
        calc = Mock(init_date=days[0], final_date=99991231, update_calendar=Dates(days))
        calc.stored_dates.return_value = Dates([days[1], days[4]])
        carry = ({'dtop_stability': {'daily': days[:2]}}, {'fit/hf_momentum': days[:2]})
        with (patch.object(job, '_full_groups', return_value={'values': ['example']}),
              patch.object(job, '_formula_pending', return_value=carry) as producer,
              patch.object(job.FactorCalculator, 'get', return_value=calc),
              patch.object(job.CALENDAR, 'updated', return_value=days[-1]),
              patch.object(job.DB, 'dates', return_value=Dates(days[:3] + days[4:]))):
            job._full_inventory(book)
            job._full_inventory(book)
        calc.stored_dates.assert_called_once()
        producer.assert_called_with(self.guard, False, phase='inventory')
        manifest = book.read('scope', 'manifest')
        assert manifest is not None
        self.assertEqual((manifest['pending_stats'], manifest['pending_blocks']), carry)
        self.assertEqual(book.receipts('inventory')['example'],
                         {'dates': [days[1], days[2], days[4]], 'gaps': days[2:4], 'missing_trade': [days[3]]})

    def test_full_history_uses_only_its_own_receipts_and_rebuilds_all_downstream(self):
        days = [20250829, 20250901]
        groups = {'values': ['liab_equ'], 'components': ['cfev_augment'], 'composite': ['valuation_augment'],
                  'residuals': ['mom_aaa']}
        values = {names[0]: days for names in groups.values()}
        factors = {name: Mock(factor_name=name, category1='quality') for name in values}
        factors['dtop_stability'] = Mock(factor_name='dtop_stability', category1='quality')
        intraday = formula._INTRADAY[0]
        factors[intraday] = Mock(factor_name=intraday, category1='hf_momentum')
        old = job.Repair(self.db, self.guard, 0, revision=job._HISTORY_REVISION, scoped=True)
        old.mark('complete', 'values')
        old.mark('values', f'liab_equ/{days[0]}')
        compared, published = [], []

        def freeze(book):
            book.mark('scope', 'manifest', {
                'groups': groups, 'values': values, 'through': days[-1], 'gaps': {'liab_equ': [days[1]]},
                'pending_stats': {'dtop_stability': {'daily': days}, intraday: {'weekly': days[:1]},
                                  'liab_equ': {'daily': days}},
                'pending_blocks': {'fit/quality': days[:1], 'fit/hf_momentum': days[:1], 'predict/hf_momentum': days},
            })

        def compare(book, _guard, names, *args, **kwargs):
            compared.extend(names)
            self.assertEqual(kwargs['allow_create'], {f'liab_equ/{days[1]}'})
            self.assertFalse(book.receipts('values'))
            if names == ['cfev_augment'] and len(compared) == 2:
                raise InterruptedError
            return True

        def risk(guard, run, ledger_for, *, inherit_legacy, full_through):
            self.assertFalse(inherit_legacy)
            self.assertEqual(full_through, days[-1])
            run('exposure', lambda book: book.mark('scope', 'regression', days))
            run('risk', lambda book: True)

        def rebuild(book, revision, frame, key, *, repair_dates):
            self.assertEqual(repair_dates, set(days[:1] if (frame, key) == ('fit', 'hf_momentum') else days))
            published.append((frame, key))
            return True

        with (patch.object(conflicts, 'audit_baseline', create=True) as audit,
              patch.object(job, '_full_inventory', side_effect=freeze) as inventory,
              patch.object(job, '_compare', side_effect=compare),
              patch.object(job.FactorCalculator, 'get', side_effect=factors.__getitem__),
              patch.object(job, '_risk_stages', side_effect=risk),
              patch.object(job, '_labels', return_value=True) as labels,
              patch.object(job, '_stats', side_effect=[InterruptedError, None]) as stats,
              patch.object(job.CALENDAR, 'updated', return_value=20250908) as updated,
              patch.object(job, 'rebuild_block', side_effect=rebuild), patch.object(job, 'priority_plan', side_effect=AssertionError),
              patch.object(job, 'receipt_revisions', side_effect=AssertionError),
              patch.object(job.DataBlock, 'preprocess_lock', return_value=nullcontext()),
              patch.object(job.DataBlock, 'path_preprocess', return_value=self.path),
              patch.object(job.DataBlock, 'preprocess_dates', return_value=days + [20261009])):
            with self.assertRaises(InterruptedError):
                job._execute(self.db, self.guard, 0, job._FULL_REVISION)
            # Five trading days have elapsed since the last factor date. The
            # first statistics attempt sets both maturity bounds permanently.
            with self.assertRaises(InterruptedError):
                job._execute(self.db, self.guard, 0, job._FULL_REVISION)
            updated.side_effect = AssertionError
            for _ in range(2):
                self.assertEqual(job._execute(self.db, self.guard, 0, job._FULL_REVISION)[0], 'complete')
        self.assertEqual(compared, ['liab_equ', 'cfev_augment', 'cfev_augment', 'valuation_augment', 'mom_aaa'])
        self.assertTrue(old.read('complete', 'values'))
        audit.assert_called_once()
        inventory.assert_called_once()
        labels.assert_called_once()
        updated.assert_called_once()
        self.assertEqual(stats.call_count, 2)
        self.assertEqual(stats.call_args_list[0].kwargs, stats.call_args_list[1].kwargs)
        self.assertCountEqual([factor.factor_name for factor in stats.call_args.args[1]], factors.keys())
        expected = {name: {'daily': days, 'weekly': days} for name in values}
        expected.update({'dtop_stability': {'daily': days, 'weekly': []}, intraday: {'daily': [], 'weekly': days[:1]}})
        self.assertEqual(stats.call_args.kwargs['pending'], expected)
        self.assertCountEqual(published, [(frame, key) for frame in ('fit', 'predict')
                                          for key in ('quality', 'style', 'indus', 'y', 'y_lag0', 'y_open', 'y_vwap', 'hf_momentum')])

    def test_full_cne5_recomputes_all_stored_days_even_if_exposure_is_unchanged(self):
        days = [20250901, 20250902, 20250903]
        model = Mock(START_DATE=days[0])
        frame = pd.DataFrame(dict(secid=[1], leverage=0., earnings_yield=0., growth=0., residual_volatility=0.))
        for field in ('leverage', 'earnings_yield', 'growth', 'residual_volatility'):
            getattr(model, 'calc_' + field).return_value = pd.Series([0.], index=[1])
        model.calc_model.return_value = frame, frame
        model.get_exposure.side_effect = [InterruptedError, *[frame.set_index('secid') for _ in days]]

        def ledger(name):
            return job.Repair(self.db, self.guard, 0, revision=name, scoped=True)

        def run(name, action):
            action(ledger(name))

        with (patch.object(job, '_prior_risk', side_effect=AssertionError),
              patch.object(job, '_model_dates', side_effect=lambda keys, *_: days[::2] if 'exp' not in keys else days),
              patch.object(job, 'TuShareCNE5_Calculator', return_value=model),
              patch.object(job, '_publish'), patch.object(job.DB, 'load', return_value=frame)):
            with self.assertRaises(InterruptedError):
                job._risk_stages(self.guard, run, ledger, inherit_legacy=False, full_through=days[-1])
            result = job._risk_stages(self.guard, run, ledger, inherit_legacy=False, full_through=days[-1])
        self.assertEqual(result, set(days))
        self.assertEqual([c.args[0] for c in model.calc_model.call_args_list], days)
        self.assertEqual([c.args[0] for c in model.calc_common_risk.call_args_list], days)
        self.assertEqual([c.args[0] for c in model.calc_specific_risk.call_args_list], days)
        self.assertEqual(ledger('exposure').read('scope', 'regression'), days)
        self.assertEqual(ledger('exposure').receipts('scope')['chronology']['regression_gaps'], [days[1]])
        self.assertEqual(ledger('risk').read('scope', 'risk_gaps'), [days[1]])

    def test_full_cne5_blocks_missing_exposure_before_regressing(self):
        def ledger(name):
            return job.Repair(self.db, self.guard, 0, revision=name, scoped=True)

        model = Mock(START_DATE=20250901)
        with (patch.object(job, 'TuShareCNE5_Calculator', return_value=model),
              patch.object(job, '_model_dates', return_value=[20250901, 20250903]),
              self.assertRaisesRegex(RuntimeError, 'Missing 1 CNE5 exposures.*20250902')):
            job._risk_stages(self.guard, lambda name, run: run(ledger(name)), ledger,
                             inherit_legacy=False, full_through=20250903)
        model.calc_model.assert_not_called()
        self.assertIsNone(ledger('exposure').read('scope', 'chronology'))

    def test_new_history_revisits_every_stored_date_once_without_formula_or_priority_carryover(self):
        name, day = 'ebitev_ttm', 20220602
        item = f'{name}/{day}'
        factor = Mock(factor_name=name, category1='value', init_date=20180930)
        factor.stored_dates.return_value = [day]
        contract = job._HISTORY_REVISION
        groups = {'values': [name], 'components': [], 'composite': [], 'residuals': []}
        legacy = job.Repair(self.db, self.guard, 0, revision=job._REVISION, scoped=True)
        legacy.mark('values', item)
        legacy.mark('complete', 'values')

        def publish(book, calc, date, targets, *, allow_create, **options):
            self.assertFalse(allow_create)
            self.assertIsNone(targets)
            book.mark('values', item, False)

        with (patch.object(job, 'audit_conflicts'),
              patch.object(job, '_groups', side_effect=lambda cash: {'values': []} if cash else groups),
              patch.object(job, '_formula_pending', side_effect=AssertionError),
              patch.object(job, '_INCOME_REVIEW_START', {name: 20180930}),
              patch.object(job.FactorCalculator, 'get', return_value=factor),
              patch.object(job, '_repair', side_effect=publish) as repair,
              patch.object(delta, '_legacy_receipts', side_effect=AssertionError),
              patch.object(job, '_risk_stages', return_value=set()) as risk,
              patch.object(job, '_labels', return_value=True), patch.object(job, '_stats')):
            for _ in range(2):
                self.assertEqual(job._execute(self.db, self.guard, 0, contract)[0], 'complete')
        repair.assert_called_once()
        self.assertFalse(risk.call_args.kwargs['inherit_legacy'])
        reviewed = job.Repair(self.db, self.guard, 0, revision=contract + '_income_review', scoped=True)
        plan = reviewed.read('scope', 'priority')
        assert plan is not None
        self.assertEqual(plan['contract'], job._HISTORY_CONTRACT)
        self.assertEqual(plan['reused'], [])
        self.assertEqual(reviewed.receipts('values'), {item: False})
        self.assertEqual(legacy.receipts('values'), {item: True})

    def test_old_replay_seals_handoff_at_exposure_without_reopening_publications(self):
        task = next(j for j in _continuous() if j.identity == 'financial_replay')
        self.guard.stage_reports = Mock(spec=job.StageReports, job=task, scope=None, epochs={})
        self.guard.stage_reports.namespace.return_value = 'pre-handoff'
        name, day = 'ratio_cash', 20250901
        scope = {'groups': {'values': [name]}, 'values': {name: [day]},
                 'pending_stats': {name: {'daily': [day]}}, 'pending_blocks': {'fit/quality': [day]}}
        cash = {'groups': {'values': []}, 'values': {}}

        def risk(guard, run, ledger_for, *, inherit_legacy, exposure_only, handoff):
            self.assertTrue(exposure_only)
            ledger = ledger_for('exposure')
            ledger.mark('scope', 'regression', [day])
            ledger.mark('scope', 'style', [day])
            return {day}

        with (patch.object(job, 'namespace', side_effect=lambda guard, phase, fallback: phase),
              patch.object(job, 'receipt_revisions', return_value=[]),
              patch.object(job, 'stage', side_effect=lambda guard, phase, contract, rev, recorded, execute: execute()),
              patch.object(job, '_freeze', side_effect=[scope, cash]), patch.object(job, 'audit_conflicts'),
              patch.object(job, '_compare', return_value=True), patch.object(job, '_risk_stages', side_effect=risk),
              patch.object(job, '_INCOME_REVIEW_START', {}), patch.object(job, '_REVIEWED_START', {}),
              patch.object(job.FactorCalculator, 'get'),
              patch.object(job, '_labels') as labels, patch.object(job, '_stats') as stats,
              patch.object(job, 'rebuild_block') as blocks):
            self.assertEqual(job._execute(self.db, self.guard, 0, job._REVISION)[0], 'complete')
        labels.assert_not_called()
        stats.assert_not_called()
        blocks.assert_not_called()
        handoff = job.ReplayHandoff(self.db, (0, 99991231))
        self.assertEqual(handoff.exposure_scope(), ({day}, {day}))
        self.assertEqual(handoff.plan['pending_stats'], scope['pending_stats'])
        self.assertEqual(handoff.plan['pending_blocks'], scope['pending_blocks'])

    def test_history_combines_old_debt_with_new_changes_and_reuses_live_publications(self):
        name = 'ratio_cash'
        days = [20250901, 20250902, 20250903]
        source = self.enterContext(closing(sqlite3.connect(':memory:')))
        old = job.Repair(source, self.guard, 0, revision='old', scoped=True)
        old.mark('scope', 'handoff', {'bounds': [0, 99991231], 'revisions': dict.fromkeys(
            ('exposure', 'labels', 'statistics', 'datablocks'), 'old'),
            'pending_stats': {}, 'pending_blocks': {}})
        with self.assertRaisesRegex(ValueError, 'not sealed'):
            job.ReplayHandoff(source, (0, 99991231))
        old.mark('complete', 'handoff')
        for day in days:
            old.mark('writes', f'{name}/{day}')
        old.mark('stats-plan', name, {'daily': days})
        old.mark('stats', f'{name}/daily/{days[0]}-{days[1]}')
        old.mark('scope', 'blocks', {'fit/quality': days[:2]})
        self.path.unlink()
        self.path.mkdir()
        (self.path / 'stats.feather').touch()
        old.mark('old_block', 'fit/quality/publish_ready', {'inode': self.path.stat().st_ino})
        old.mark('old_block', 'fit/quality')
        handoff = job.ReplayHandoff(source, (0, 99991231))
        scope = {'groups': {'values': [name]}, 'values': {name: days}}
        factor = Mock(factor_name=name, category1='quality', db_key=name)
        factor.stats_stored_dates.return_value = {'daily': Dates(days)}

        def compare(ledger, _guard, names, *args, **kwargs):
            if name in names:
                ledger.mark('writes', f'{name}/{days[1]}')
            return True

        live = self.path
        with (patch.object(job, '_freeze', side_effect=[scope, {'groups': {'values': []}, 'values': {}}]),
              patch.object(job, 'audit_conflicts'), patch.object(job, '_compare', side_effect=compare),
              patch.object(job, '_risk_stages', return_value=set()), patch.object(job, '_labels', return_value=True),
              patch.object(job, '_INCOME_REVIEW_START', {}), patch.object(job.FactorCalculator, 'get', return_value=factor),
              patch.object(job.DataBlock, 'preprocess_lock', return_value=nullcontext()),
              patch.object(job.DataBlock, 'path_preprocess', side_effect=lambda key, frame:
                           live if (key, frame) == ('quality', 'fit') else live / 'absent'),
              patch.object(job.DataBlock, 'preprocess_dates', return_value=days),
              patch.object(job, 'rebuild_block', return_value=True) as blocks,
              patch.object(formula.DB, 'path', return_value=live / 'stats.feather')):
            self.assertEqual(job._execute(self.db, self.guard, 0, job._HISTORY_REVISION, handoff=handoff)[0], 'complete')
            self.assertEqual(handoff.published_block('fit', 'quality'), set(days[:2]))
        factor.update_periodic_stats.assert_called_once()
        self.assertEqual(factor.update_periodic_stats.call_args.args, ('daily', days[1:]))
        blocks.assert_called_once()
        self.assertEqual(blocks.call_args.args[2:], ('fit', 'quality'))
        self.assertEqual(blocks.call_args.kwargs['repair_dates'], set(days[1:]))
        self.assertEqual(old.receipts('writes'), dict.fromkeys((f'{name}/{day}' for day in days), True))

    def test_disclosure_snapshot_covers_daily_and_late_keys(self):
        path = conflicts.PATH.conf / 'automation' / 'financial_pit_20261219.csv'
        items = conflicts._inventory(path, 0, 99991231)
        self.assertEqual(len(items), 444)
        self.assertEqual(sum(row['first_seen_ny'] < '2026-12-19 09' for row in items.values()), 438)
        self.assertEqual(sum(row['review'] == 'check_spread' for row in items.values()), 5)
        self.assertEqual(sum(row['review'] == 'legacy' for row in items.values()), 340)
        self.assertEqual(sum(row['review'] == 'supplement' for row in items.values()), 50)
        self.assertEqual(sum(row['review'] == 'provisional' for row in items.values()), 4)
        self.assertEqual(sum(row['review'] == 'ambiguous' for row in items.values()), 4)
        self.assertEqual(items['income/ebit/301178/20210630/20211028']['preferred_candidate'], '5801194.77')
        self.assertEqual(items['indicator/roic/920249/20220331/20220624']['preferred_candidate'], '4.7828')
        self.assertEqual(len(conflicts._inventory(path, 20220609, 20220609)), 2)
        merged = conflicts._review_inventory(0, 99991231)
        self.assertEqual(len(merged), 471)
        self.assertEqual(sum(row['review'] == 'dated_supplement' for row in merged.values()), 33)
        self.assertEqual(merged['indicator/assets_to_eqt/920469/20231231/20240427']['candidates'], '2.203|2.2682')
        self.assertTrue(all(key.endswith('/20221208') for key in conflicts._review_inventory(20221208, 20221208)))

    def test_disclosure_evidence_resumes_without_promoting_a_preference(self):
        ledger = job.Repair(self.db, self.guard, 0, revision='pit', scoped=True)
        targets = {str(i): dict(table='income', field='ebit', secid=str(i), end_date='20200331',
                                ann_date='20200501', preferred_candidate='3', candidates='3|null') for i in (1, 2)}
        with (patch.object(conflicts, '_review_inventory', return_value=targets) as inventory,
              patch.object(conflicts, 'review_disclosure', side_effect=[
                  {'status': 'blocked'}, InterruptedError, {'status': 'missing'}]) as replay):
            with self.assertRaises(InterruptedError):
                conflicts.audit_conflicts(ledger)
            conflicts.audit_conflicts(ledger)
            conflicts.audit_conflicts(ledger)
        inventory.assert_called_once()
        self.assertEqual([c.args[2] for c in replay.call_args_list], [1, 2, 2])
        self.assertEqual(ledger.receipts('disclosures'),
                         {'1': {'status': 'blocked', 'candidate_check': 'no_rows'},
                          '2': {'status': 'missing', 'candidate_check': 'no_rows'}})

    def test_review_distinguishes_changed_candidates_and_crossed_pairs(self):
        entry = dict(field='ebit', secid='1', end_date='20200331', ann_date='20200501',
                     preferred_candidate='3', candidates='3|null')
        partner = {'income/ebitda/1/20200331/20200501': {'preferred_candidate': '7'}}
        rows: list[dict[str, int | str | None]] = [
            {'ebit': ebit, 'ebitda': ebitda, 'update_flag': flag, 'report_type': '1'}
            for ebit, ebitda, flag in [(None, 7, 1), (3, 8, 1), (3, 7, 0)]
        ]
        self.assertEqual(conflicts._candidate_check(entry, partner, {'rows': rows}),
                         {'candidate_check': 'same', 'preferred_pair': 'absent'})
        rows[2]['update_flag'] = 1
        self.assertEqual(conflicts._candidate_check(entry, partner, {'rows': rows}),
                         {'candidate_check': 'same', 'preferred_pair': 'present'})
        self.assertEqual(conflicts._candidate_check(entry, partner, {'rows': rows[1:]}),
                         {'candidate_check': 'changed', 'preferred_pair': 'present'})
        self.assertEqual(conflicts._candidate_check({'candidates': ''}, {}, {}), {'candidate_check': 'unlogged'})

    def test_review_does_not_seal_valuation_over_blocked_earnings(self):
        ledger = job.Repair(self.db, self.guard, 0, revision='review', scoped=True)
        values = {'etop_augment': [20250429], 'valuation_augment': [20250429]}
        factors = {name: Mock(factor_name=name) for name in (*values, *job._INPUTS['etop_augment'],
                                                            *job._INPUTS['valuation_augment'])}
        for factor in factors.values():
            factor.load_factor.return_value = pd.DataFrame({'secid': [1]})
        pending = set()
        with (patch.object(job, '_repair', side_effect=job.ReplayUniverseError('unresolved')) as repair,
              patch.object(job, '_universe_inputs', return_value=[])):
            self.assertFalse(job._compare(ledger, self.guard, list(values), values, factors, pending=pending))
            self.assertEqual(pending, {'etop_augment/20250429', 'valuation_augment/20250429'})
            repair.assert_called_once()
            repair.side_effect = None
            self.assertTrue(job._compare(ledger, self.guard, list(values), values, factors))
            self.assertEqual([c.args[1].factor_name for c in repair.call_args_list[1:]], list(values))

    def test_history_reuses_verified_progress_across_300600_filings(self):
        anchor = job.Repair(self.db, self.guard, 0, revision='values', scoped=True)
        prior = job.Repair(self.db, self.guard, 0, revision='history_v2', scoped=True)
        latest = job.Repair(self.db, self.guard, 0, revision='history_v3', scoped=True)
        assert delta.INDI.supplements is not None
        inputs = delta.INDI.supplements.replay_inputs()
        before = {key: value for key, value in inputs.items() if '/300600/' not in key}
        self.assertEqual(len(inputs) - len(before), 28)
        old = {'inputs': before, 'contract': 'pit_cumulative_basis_v2', 'changes': {}, 'recheck': [], 'reused': []}
        prior.mark('scope', 'priority', old)
        anchor.mark('priority', 'latest', {'revision': prior.revision})
        values = {**{name: [20201231] for name in delta.EARNINGS_FACTORS},
                  'gp_margin_ttm': [20241024, 20241025], 'dedt_equ_ttm': [20241025],
                  'dedt_rank_delta': [20241025], 'liab_equ': [20241024, 20241025, 20241028]}
        for name, days in values.items():
            for day in days:
                if day != 20241028:
                    prior.mark('values', f'{name}/{day}', False)
        with patch.object(delta, '_incomplete_dates', return_value={'liab_equ/20241024'}):
            plan = delta.priority_plan(latest, anchor, self.guard, values, contract=job._HISTORY_CONTRACT)
        self.assertEqual(set(plan['reused']), {'gp_margin_ttm/20241024', 'liab_equ/20241025'})
        self.assertEqual(plan['targets'], {'gp_margin_ttm/20241025': [300600], 'dedt_equ_ttm/20241025': [300600]})
        self.assertIn('dedt_rank_delta', plan['changes']['indicator/profit_dedt/300600/20240930/20241025'])
        self.assertEqual(prior.read('scope', 'priority'), old)
        self.assertEqual(anchor.read('priority', 'latest'), {'revision': latest.revision})
        latest.mark('values', 'ebitev_ttm/20201231', False)
        following = job.Repair(self.db, self.guard, 0, revision='following', scoped=True)
        with patch.object(delta, '_incomplete_dates', return_value=set()):
            resumed = delta.priority_plan(following, anchor, self.guard, values, contract=job._HISTORY_CONTRACT)
        self.assertIn('ebitev_ttm/20201231', resumed['reused'])

    def test_profit_recheck_resumes_only_previously_completed_affected_dates(self):
        ledger = job.Repair(self.db, self.guard, 0, revision='active', scoped=True)
        name = 'ebitev_ttm'
        values = {name: [20130101, 20200102, 20200103, 20200106], 'liab_equ': [20200102]}
        for key in ('ebitev_ttm/20130101', 'ebitev_ttm/20200102', 'ebitev_ttm/20200103', 'liab_equ/20200102'):
            ledger.mark('values', key, False)
        ledger.mark('universe_verified', 'ebitev_ttm/20200102')
        targets = job._earnings_rechecks(ledger, values)
        self.assertEqual(targets, {'ebitev_ttm/20200102', 'ebitev_ttm/20200103'})
        ledger.mark('values', 'ebitev_ttm/20200106')
        with patch.object(job, '_repair', side_effect=[None, InterruptedError]) as repair:
            with self.assertRaises(InterruptedError):
                job._compare(ledger, self.guard, [name], values, {name: Mock()},
                             recheck=targets, verified_stage=job._EARNINGS_SCOPE)
            self.assertEqual([call.args[2] for call in repair.call_args_list], [20200102, 20200103])
        self.assertEqual(job._earnings_rechecks(ledger, values), {'ebitev_ttm/20200103'})
        self.assertEqual(len(ledger.receipts('values')), 5)
        ledger.mark('scope', job._EARNINGS_SCOPE, {'digest': 'different', 'items': []})
        with self.assertRaisesRegex(RuntimeError, 'inputs changed'):
            job._earnings_rechecks(ledger, values)

    def test_followup_resumes_without_rewriting_profit_scope(self):
        ledger = job.Repair(self.db, self.guard, 0, revision='active', scoped=True)
        name = 'ebit_tangible_ttm'
        values = {name: [20240426, 20240429, 20240506], 'roic_qtr': [20240426, 20240429]}
        for item in (f'{name}/20240426', f'{name}/20240429', 'roic_qtr/20240426', 'roic_qtr/20240429'):
            ledger.mark('values', item, False)
        overlap = f'{name}/20240429'
        plan = {'digest': job.earnings_baseline().digest, 'items': [overlap]}
        ledger.mark('scope', job._EARNINGS_SCOPE, plan)
        assert job.INDI.supplements is not None
        snapshot = december_26_inputs(job.INDI.supplements.replay_inputs())
        with patch.object(job.INDI.supplements, 'replay_inputs', return_value=snapshot):
            digest, starts = job._followup_inputs()
        self.assertEqual(len(starts), 40)
        self.assertEqual(set(job.followup_windows(starts, {**values, 'ebitdaev_ttm': [20220805]})),
                         {name, 'roic_qtr'})
        followup = job._followup_rechecks(ledger, values, digest, starts)
        self.assertEqual(followup, {overlap, 'roic_qtr/20240429'})
        ledger.mark('values', f'{name}/20240506')
        with patch.object(job, '_repair') as repair:
            job._compare(ledger, self.guard, [name], values, {name: Mock()},
                         recheck=job._earnings_rechecks(ledger, values), verified_stage=job._EARNINGS_SCOPE,
                         followup=followup)
            repair.assert_called_once()
        self.assertEqual(ledger.read('scope', job._EARNINGS_SCOPE), plan)
        self.assertFalse(job._earnings_rechecks(ledger, values))
        self.assertEqual(job._followup_rechecks(ledger, values, digest, starts), {'roic_qtr/20240429'})
        with self.assertRaisesRegex(RuntimeError, 'inputs changed'):
            job._followup_rechecks(ledger, values, 'different', starts)

    def test_profit_disclosures_resume_without_replacing_the_baseline(self):
        ledger = job.Repair(self.db, self.guard, 0, revision='active', scoped=True)
        key = 'income/ebit/1205/20171231/20210114'
        ledger.mark('disclosures', key, {'status': 'blocked'})
        receipt = {'pit': {'20210513': {'values': {'ebit': 12.}}}}
        with (patch.object(job, 'earnings_baseline', return_value=SimpleNamespace(effective={key: 20210513})),
              patch.object(job, 'review_disclosure', return_value=receipt) as review):
            job._review_earnings(ledger)
            job._review_earnings(ledger)
        review.assert_called_once_with('income', 'ebit', 1205, 20171231, 20210114)
        self.assertEqual(ledger.read('earnings_disclosures_20261226', key), receipt)
        self.assertEqual(ledger.read('disclosures', key), {'status': 'blocked'})

    def test_full_replay_inherits_no_prior_stage_namespaces(self):
        task = next(j for j in _continuous() if j.identity == 'financial_history_replay')
        reports = object.__new__(job.StageReports)
        reports.parents = {'financial_versions': 'unchanged'}
        reports.scope = None
        reports.epochs = {task.identity: {'values': 5, 'income_review': 8}}
        reports.job = task._replace(revision=job._HISTORY_REVISION)
        prior = {name: reports.namespace(name, job._HISTORY_REVISION) for name in task.stages or {}}
        reports.job = task
        reports.epochs[task.identity] = {'job': 9}
        self.assertFalse({reports.namespace(name, task.revision) for name in prior}.intersection(prior.values()))

    def test_pit_focus_records_only_changed_intervals_and_resumes(self):
        focus = job.Repair(self.db, self.guard, 0, revision='focus', scoped=True)
        anchor = job.Repair(self.db, self.guard, 0, revision='values', scoped=True)
        previous = job.Repair(self.db, self.guard, 0, revision='previous', scoped=True)
        previous.mark('scope', 'priority', {'contract': 'pit_cumulative_basis_v2'})
        anchor.mark('priority', 'latest', {'revision': previous.revision})
        key = 'indicator/roic/920030/20240331/20240427'
        row = dict(table='indicator', field='roic', secid='920030', end_date='20240331', ann_date='20240427',
                   candidates='', preferred_candidate='', review='pending')
        before = dict.fromkeys(['20240426', '20240427', '20240929', '20240930'], {'blocked': True})
        after = {**before, '20240427': {'value': 0.4986}, '20240929': {'value': 0.4986}}
        current = {'status': 'blocked', 'rows': [], 'pit': after}
        old = {'status': 'blocked', 'rows': [], 'pit': before}
        with (patch.object(conflicts, '_focus_inventory', return_value={key: row}) as inventory,
              patch.object(conflicts, 'verify_focus'),
              patch.object(conflicts, 'prior_financial_selection', return_value=nullcontext()) as prior,
              patch.object(conflicts, 'review_disclosure', side_effect=[current, InterruptedError, current, old]) as audit):
            with self.assertRaises(InterruptedError):
                conflicts.audit_focus(focus, anchor)
            self.assertFalse(focus.receipts('disclosures'))
            conflicts.audit_focus(focus, anchor)
            conflicts.audit_focus(focus, anchor)
        self.assertEqual(audit.call_count, 4)
        prior.assert_called_with(server=True)
        inventory.assert_called_once()
        self.assertEqual(focus.read('scope', 'selection'), {
            'contract': 'pit_cumulative_basis_v2', 'changes': {key: [[20240427, 20240930]]}})
        self.assertEqual(focus.receipts('disclosures')[key]['status'], 'blocked')

    def test_missing_focus_source_does_not_certify_an_unchanged_policy(self):
        ledger = job.Repair(self.db, self.guard, 0, revision='focus', scoped=True)
        target = dict(table='income', field='ebit', secid='1227', end_date='20161231', ann_date='20190328')
        ledger.mark('scope', 'disclosures', {'income/ebit': target})
        with (patch.object(conflicts, 'verify_focus'),
              patch.object(conflicts, 'review_disclosure', return_value={'status': 'source_missing', 'rows': []}),
              self.assertRaisesRegex(RuntimeError, 'Missing financial PIT')):
            conflicts.audit_conflicts(ledger, focus=True)
        self.assertFalse(ledger.receipts('disclosures'))

    def test_focus_resume_rejects_new_ties_and_changed_opening_evidence(self):
        ledger = job.Repair(self.db, self.guard, 0, revision='focus', scoped=True)
        target = dict(table='indicator', field='roic', secid='920030', end_date='20240331', ann_date='20240427')
        rows = {'indicator/roic': target}
        ledger.mark('scope', 'disclosures', rows)
        stamp = [1]
        frame = pd.DataFrame({'secid': [920030, 1], 'equity': [2., 3.]})
        with (patch.object(conflicts, '_focus_inventory', return_value=rows) as discover,
              patch.object(conflicts, '_fingerprint', side_effect=lambda path: stamp),
              patch.object(conflicts.INDI, 'get', return_value=frame),
              patch.object(conflicts.IS, 'get', return_value=frame),
              patch.object(conflicts.BS, 'get', side_effect=lambda day, *_args, **_kw: frame if day == 20231231
                           else pd.DataFrame())):
            conflicts.verify_focus(ledger)
            self.assertIn('balance/20231231', ledger.receipts('inputs'))
            discover.return_value = {**rows, 'extra': target}
            with self.assertRaisesRegex(RuntimeError, 'tie inventory changed'):
                conflicts.verify_focus(ledger)
            discover.return_value = rows
            frame.loc[1, 'equity'] = 99
            stamp = [2]
            conflicts.verify_focus(ledger)
            frame.loc[0, 'equity'] = 1
            stamp = [3]
            with self.assertRaisesRegex(RuntimeError, 'evidence changed'):
                conflicts.verify_focus(ledger)

    def test_focus_inventory_keeps_frozen_logs_and_checks_unlogged_aliases(self):
        ledger = job.Repair(self.db, self.guard, 0, revision='focus', scoped=True)
        frame = pd.DataFrame({'secid': [874519, 920156], 'ann_date': [20250625] * 2, 'update_flag': [1] * 2,
                              'roic': [1., 2.], 'invest_capital': [4., 4.]})
        with (patch.object(conflicts.DB, 'dates', return_value=[20221231]),
              patch.object(conflicts.INDI, 'get', return_value=frame),
              patch.object(conflicts.IS, 'get', return_value=frame.rename(columns={'ann_date': 'f_ann_date'}))):
            targets = conflicts._focus_inventory(ledger)
            self.assertEqual(len([r for r in targets.values() if r['review'] == 'pending']), 705)
            self.assertEqual(targets['indicator/roic/920156/20221231/20250625']['review'], 'scan')
            self.assertNotIn('indicator/invest_capital/920156/20221231/20250625', targets)

    def test_focus_selection_preserves_prior_verified_dates_outside_real_changes(self):
        anchor = job.Repair(self.db, self.guard, 0, revision='values', scoped=True)
        prior = job.Repair(self.db, self.guard, 0, revision='v4', scoped=True)
        current = job.Repair(self.db, self.guard, 0, revision='v5', scoped=True)
        assert delta.INDI.supplements is not None
        old = {'inputs': delta.INDI.supplements.replay_inputs(), 'contract': 'pit_cumulative_basis_v3',
               'changes': {}, 'recheck': [], 'reused': []}
        prior.mark('scope', 'priority', old)
        anchor.mark('priority', 'latest', {'revision': prior.revision})
        values = {'roic_qtr': [20240426, 20240429, 20240930], 'ebitev_ttm': [20240429]}
        for name, dates in values.items():
            for day in dates:
                prior.mark('values', f'{name}/{day}', False)
        key = 'indicator/roic/920030/20240331/20240427'
        selection = {'contract': old['contract'], 'changes': {key: [[20240427, 20240930]]}}
        with patch.object(delta, '_incomplete_dates', return_value=set()):
            plan = delta.priority_plan(current, anchor, self.guard, values,
                                       contract=job._HISTORY_CONTRACT, selection=selection)
        self.assertEqual(plan['focus'], ['roic_qtr/20240429'])
        self.assertEqual(plan['targets'], {'roic_qtr/20240429': [920030]})
        self.assertEqual(set(plan['reused']), {'roic_qtr/20240426', 'roic_qtr/20240930', 'ebitev_ttm/20240429'})
        self.assertEqual(prior.read('scope', 'priority'), old)
        delta.record_corrections(current, plan, values)
        self.assertFalse(current.receipts('corrections'))
        current.mark('values', 'roic_qtr/20240429', False)
        delta.record_corrections(current, plan, values)
        self.assertEqual(current.receipts('corrections')[f'{key}/selection/20240427']['dates'],
                         {'roic_qtr': [20240429]})

    def test_earnings_lag_panel_and_unseen_verified_v2_dates(self):
        anchor = job.Repair(self.db, self.guard, 0, revision='values', scoped=True)
        prior = job.Repair(self.db, self.guard, 0, revision='v2', scoped=True)
        current = job.Repair(self.db, self.guard, 0, revision='v5', scoped=True)
        assert delta.INDI.supplements is not None
        old = {'inputs': delta.INDI.supplements.replay_inputs(), 'contract': 'pit_cumulative_basis_v2',
               'changes': {}, 'recheck': [], 'reused': []}
        prior.mark('scope', 'priority', old)
        anchor.mark('priority', 'latest', {'revision': prior.revision})
        values = {'ebitev_ttm': [20180302, 20180502, 20180903], 'ebitev_ttm_rank1y': [20180903, 20200901],
                  'roic_qtr': [20180502]}
        for name, dates in values.items():
            for day in dates:
                (anchor if day < 20180930 else prior).mark('values', f'{name}/{day}', False)
        selection = {'contract': old['contract'], 'changes': {
            'income/ebit/300853/20161231/20180402': [[20180402, 20180901]]}}
        with patch.object(delta, '_incomplete_dates', return_value=set()):
            plan = delta.priority_plan(current, anchor, self.guard, values, contract=job._HISTORY_CONTRACT,
                                       selection=selection)
        self.assertEqual(plan['targets'], {'ebitev_ttm/20180502': [300853], 'ebitev_ttm_rank1y/20180903': [300853]})
        self.assertEqual(set(plan['reused']), {'ebitev_ttm/20180302', 'ebitev_ttm/20180903',
                                              'ebitev_ttm_rank1y/20200901'})
        factors = {name: Mock(factor_name=name) for name in values}
        with patch.object(job, '_repair') as repair:
            job._compare(current, self.guard, list(values), values, factors, focus=plan['focus'])
        self.assertEqual([args.args[2] for args in repair.call_args_list[:2]], [20180502, 20180903])

    def test_v4_reuses_partial_v3_except_new_windows_and_unresolved_universe(self):
        anchor = job.Repair(self.db, self.guard, 0, revision='base', scoped=True)
        prior = job.Repair(self.db, self.guard, 0, revision='old', scoped=True)
        latest = job.Repair(self.db, self.guard, 0, revision='new', scoped=True)
        assert delta.INDI.supplements is not None
        # This verifies the December 23 v4 bridge using the inputs available at that revision.
        later_fields = ('extra_item', 'gross_margin', 'ocfps', 'profit_dedt')
        later = (*[f'indicator/{field}/300600/' for field in later_fields],
                 'indicator/invest_capital/920489/20211231/20260131',
                 'indicator/invest_capital/920249/20211231/20220428')
        inputs = {key: value for key, value in december_26_inputs(delta.INDI.supplements.replay_inputs()).items()
                  if not key.startswith(later) and not key.endswith('/recovered')}
        self.assertIsNotNone(delta._v2_inputs(inputs))
        extra = ('indicator/eps/920152/', 'indicator/gross_margin/874519/', 'indicator/profit_dedt/920152/',
                 'indicator/profit_dedt/920249/', 'indicator/profit_dedt/920489/')
        before = {key: value for key, value in inputs.items() if not key.startswith(extra)}
        self.assertEqual(len(inputs) - len(before), 14)
        values = {'liab_equ': [20241231, 20250102], 'gp_margin_ttm': [20250428, 20250429]}
        old = {'inputs': before, 'contract': delta._CONTRACT, 'changes': {}, 'recheck': [],
               'reused': ['gp_margin_ttm/20250428']}
        prior.mark('scope', 'priority', old)
        anchor.mark('priority', 'latest', {'revision': prior.revision})
        prior.mark('values', 'liab_equ/20250102', False)
        prior.mark('values', 'gp_margin_ttm/20250429', False)
        prior.mark('universe_errors', 'liab_equ/20241231', {'attempts': 2})
        with (patch.object(delta.INDI.supplements, 'replay_inputs', return_value=inputs),
              patch.object(delta, '_incomplete_dates', return_value=set())):
            plan = delta.priority_plan(latest, anchor, self.guard, values)
        self.assertEqual(set(plan['reused']), {'liab_equ/20250102', 'gp_margin_ttm/20250428'})
        self.assertEqual(plan['targets'], {'gp_margin_ttm/20250429': [874519, 920156]})
        self.assertEqual(prior.read('scope', 'priority'), old)
        self.assertEqual(job._REVIEWED_START['etop_augment'], 20250429)

    def test_v2_baseline_with_and_without_stage_epochs(self):
        reports = object.__new__(delta.StageReports)
        reports.scope = None
        reports.parents = {}
        job_spec = next(task for task in _continuous() if task.identity == 'financial_replay')
        reports.job = job_spec
        self.guard.stage_reports = reports
        stages = dict(job_spec.stages or {})
        pair = ('pit_review', 'income_review')
        for name in pair:
            stages[name] = {'revision': 'v2', 'after': stages[name]['after']}
        for generation in (0, 14):
            with self.subTest(generation=generation):
                reports.job = job_spec._replace(stages=stages)
                reports.epochs = {job_spec.identity: dict.fromkeys(pair, generation)} if generation else {}
                old = job.Repair(self.db, self.guard, 0, revision=reports.namespace('income_review', ''), scoped=True)
                item = f'lpnp/{20240101 + generation}'
                old.mark('values', item, False)
                old.mark('complete', 'income_review')
                reports.job = job_spec
                reports.epochs = {job_spec.identity: dict.fromkeys(pair, generation + 1)}
                new = job.Repair(self.db, self.guard, 0, revision=reports.namespace('income_review', ''), scoped=True)
                self.assertEqual(delta._legacy_receipts(new, self.guard), {item})
                reports.parents = {'financial_filings': ['other']}
                self.assertEqual(delta._legacy_receipts(new, self.guard), set())
                reports.parents = {}

    def test_legacy_missing_ipo_requires_recalculation_even_with_a_v3_receipt(self):
        anchor = job.Repair(self.db, self.guard, 0, revision='base', scoped=True)
        ledger = job.Repair(self.db, self.guard, 0, revision='v3', scoped=True)
        name = 'ratio_cash'
        days = [20251205, 20251208, 20251209]
        values = {name: days}
        items = [f'{name}/{day}' for day in days]
        ledger.mark('values', items[0], False)
        factor = Mock(factor_name=name)
        factor.load_factor.side_effect = lambda day: pd.DataFrame({'secid': [1, 2] if day == days[2] else [1]})
        with (patch.object(delta, '_legacy_receipts', return_value=set(items)),
              patch.object(delta, '_v2_inputs', return_value={}),
              patch.object(delta, 'INDI') as data,
              patch.object(delta.FactorCalculator, 'get', return_value=factor),
              patch.object(delta.DATAVENDOR, 'secid', return_value=[1, 2])):
            data.supplements.replay_inputs.return_value = {}
            plan = delta.priority_plan(ledger, anchor, self.guard, values)
            self.assertEqual(plan['reused'], items[2:])
            self.assertEqual(delta.pending_rechecks(ledger, plan), {items[0]})
            self.assertIs(ledger.read('values', items[0]), False)
            with patch.object(job, '_repair') as repair:
                self.assertTrue(job._compare(ledger, self.guard, [name], values, {name: factor},
                                             covered=plan['reused'], recheck=delta.pending_rechecks(ledger, plan)))
                self.assertEqual([call.args[2] for call in repair.call_args_list], days[:2])
            self.assertFalse(delta.pending_rechecks(ledger, plan))
            self.assertEqual(delta.priority_plan(ledger, anchor, self.guard, values), plan)
            self.assertEqual(factor.load_factor.call_count, 3)

    def test_snapshot_and_pointer_roll_back_together_on_interruption(self):
        anchor = job.Repair(self.db, self.guard, 0, revision='base', scoped=True)
        ledger = job.Repair(self.db, self.guard, 0, revision='new', scoped=True)
        anchor.mark('priority', 'latest', {'revision': 'prior'})
        self.db.execute("CREATE TRIGGER stop BEFORE INSERT ON checkpoints WHEN NEW.item='latest' "
                        "BEGIN SELECT RAISE(ABORT, 'injected interruption'); END")
        with self.assertRaisesRegex(sqlite3.IntegrityError, 'interruption'):
            delta.priority_plan(ledger, anchor, self.guard, {})
        self.assertIsNone(ledger.read('scope', 'priority'))
        self.assertEqual(anchor.read('priority', 'latest'), {'revision': 'prior'})

    def test_opt_in_evidence_stage_preserves_existing_namespaces(self):
        reports = object.__new__(delta.StageReports)
        reports.scope = None
        reports.parents = {}
        reports.epochs = {}
        reports.job = next(task for task in _continuous() if task.identity == 'financial_replay')
        stages = dict(reports.job.stages or {})
        before = {n: reports.namespace(n, '') for n in stages}
        stages['priority_evidence'] = {'revision': 'v1', 'after': ['income_review']}
        reports.job = reports.job._replace(stages=stages)
        reports.epochs = {reports.job.identity: {'priority_evidence': 1}}
        self.assertEqual(before, {n: reports.namespace(n, '') for n in before})

    def test_completed_legacy_stage_cannot_skip_an_outstanding_universe_check(self):
        ledger = job.Repair(self.db, self.guard, 0, revision=job._REVISION + '_income_review', scoped=True)
        ledger.mark('complete', 'income_review')
        ledger.mark('scope', 'reviewed', {'lpnp': [20251205], 'ratio_cash': [20251205]})
        ledger.mark('values', 'ratio_cash/20251205', False)
        key = 'indicator/cash_ratio/1/20250930/20251030'
        plan = {'recheck': ['lpnp/20251205'], 'reused': [], 'inputs': {key: '0.4'},
                'changes': {key: {'ratio_cash': [20251030, 20260101]}}}
        ledger.mark('values', 'lpnp/20251205', False)
        with (patch.object(job, 'audit_conflicts'), patch.object(job, '_risk_stages') as risk,
              patch.object(job, 'priority_plan', return_value=plan),
              patch.object(job, '_freeze') as freeze):
            status, detail = job._execute(self.db, self.guard, 0, job._REVISION)
            self.assertEqual(status, 'waiting on data')
            self.assertIn('lpnp/20251205', detail)
            self.assertEqual(ledger.read('corrections', key), {'value': '0.4', 'dates': {'ratio_cash': [20251205]}})
            freeze.assert_not_called()
            risk.assert_not_called()

    def test_completed_priority_recovers_correction_evidence_from_actual_receipts(self):
        ledger = job.Repair(self.db, self.guard, 0, revision=job._REVISION + '_income_review', scoped=True)
        ledger.mark('complete', 'income_review')
        ledger.mark('scope', 'reviewed', {'ratio_cash': [20251205]})
        ledger.mark('values', 'ratio_cash/20251205', False)
        key = 'indicator/cash_ratio/1/20250930/20251030'
        plan = {'recheck': [], 'reused': [], 'inputs': {key: '0.4'}, 'changes': {key: {'ratio_cash': [20251030, 20260101]}}}
        with (patch.object(job, 'audit_conflicts'), patch.object(job, 'priority_plan', return_value=plan),
              patch.object(job, '_freeze', side_effect=InterruptedError), self.assertRaises(InterruptedError)):
            job._execute(self.db, self.guard, 0, job._REVISION)
        self.assertEqual(ledger.read('corrections', key), {'value': '0.4', 'dates': {'ratio_cash': [20251205]}})

    def test_new_revision_rechecks_inherited_dates_after_listing_change(self):
        anchor = job.Repair(self.db, self.guard, 0, revision='base', scoped=True)
        old = job.Repair(self.db, self.guard, 0, revision='old', scoped=True)
        new = job.Repair(self.db, self.guard, 0, revision='new', scoped=True)
        anchor.mark('priority', 'latest', {'revision': old.revision})
        old.mark('scope', 'priority', dict(inputs={}, contract=delta._CONTRACT, changes={}, reused=['lpnp/20251205'], recheck=[]))
        old.mark('values', 'lpnp/20251208', False)
        factor = Mock()
        factor.load_factor.return_value = pd.DataFrame({'secid': [1]})
        with (patch.object(delta, 'INDI') as data, patch.object(delta.FactorCalculator, 'get', return_value=factor),
              patch.object(delta.DATAVENDOR, 'secid', return_value=[1, 2])):
            data.supplements.replay_inputs.return_value = {}
            plan = delta.priority_plan(new, anchor, self.guard, {'lpnp': [20251205, 20251208]})
            self.assertEqual(plan['reused'], [])
            self.assertEqual(plan['targets'], {})
            self.assertEqual(factor.load_factor.call_count, 2)

    def test_rank_lookback_uses_trading_sessions_after_late_december_restatement(self):
        key = 'income/ebit/1/20221231/20230428'
        next_key = 'income/ebit/1/20221231/20231229'
        filings = Mock()
        filings.issuer_transition.return_value = None
        dates = [20250102, 20250205, 20270205]
        values = {name: dates for name in ('ebitev_ttm_rank1y', 'ebitev_ttm_rank3y')}
        with patch.object(delta.CALENDAR, 'td_start_end', side_effect=lambda day, years, freq: (
                {1: {20250102: 20231219, 20250205: 20240118}, 3: {
                    20250102: 20211123, 20250205: 20211222, 20270205: 20240103}}[years][day], day)):
            windows = delta._windows({key: '1', next_key: '2'}, {key: '3', next_key: '2'}, filings, values)
        assert windows is not None
        stops = {w.name: w.stop for w in windows}
        self.assertEqual(stops['ebitev_ttm_rank1y'], 20250205)
        self.assertEqual(stops['ebitev_ttm_rank3y'], 20270205)

    def test_priority_inputs_resume_delta_and_do_not_reuse_an_unfinished_write(self):
        anchor = job.Repair(self.db, self.guard, 0, revision='base', scoped=True)
        first = job.Repair(self.db, self.guard, 0, revision='first', scoped=True)
        second = job.Repair(self.db, self.guard, 0, revision='second', scoped=True)
        key = 'indicator/quick_ratio/920030/20231231/20240423'
        later = 'indicator/quick_ratio/920030/20231231/20240829'
        values = {'ratio_quick': [20240422, 20240423, 20240829, 20240903], 'lpnp': [20240829]}
        with (patch.object(delta, 'INDI') as data,
              patch.object(delta, '_incomplete_dates', return_value=set())):
            filings = data.supplements
            filings.issuer_transition.return_value = None
            filings.replay_inputs.return_value = {key: '0.4', later: '0.65'}
            delta.priority_plan(first, anchor, self.guard, values)
            for day in values['ratio_quick']:
                first.mark('values', f'ratio_quick/{day}', False)
            first.mark('writes', 'lpnp/20240829')
            filings.replay_inputs.return_value = {key: '0.38', later: '0.65'}
            plan = delta.priority_plan(second, anchor, self.guard, values)
            self.assertEqual(plan['targets'], {'ratio_quick/20240423': [920030]})
            self.assertEqual(set(plan['reused']), {'ratio_quick/20240422', 'ratio_quick/20240829', 'ratio_quick/20240903'})
            self.assertEqual(plan, delta.priority_plan(second, anchor, self.guard, values))
            delta.record_corrections(second, plan, values)
            self.assertIsNone(second.read('corrections', key))
            second.mark('values', 'ratio_quick/20240423', False)
            delta.record_corrections(second, plan, {'ratio_quick': [20240422]})
            self.assertIsNone(second.read('corrections', key))
            delta.record_corrections(second, plan, values)
            receipt = second.read('corrections', key)
            assert receipt is not None
            self.assertEqual(receipt['dates'], {'ratio_quick': [20240423]})
            filings.replay_inputs.return_value = {}
            with self.assertRaisesRegex(RuntimeError, 'frozen'):
                delta.priority_plan(second, anchor, self.guard, values)
            third = job.Repair(self.db, self.guard, 0, revision='third', scoped=True)
            removed = delta.priority_plan(third, anchor, self.guard, values)
            self.assertEqual(removed['reused'], ['ratio_quick/20240422'])
            self.assertEqual(set(removed['targets']), {'ratio_quick/20240423', 'ratio_quick/20240829', 'ratio_quick/20240903'})

    def test_cross_section_vendor_exclusions_aliases_and_unknown_dependency(self):
        first = job.Repair(self.db, self.guard, 0, revision='first', scoped=True)
        second = job.Repair(self.db, self.guard, 0, revision='second', scoped=True)
        anchor = job.Repair(self.db, self.guard, 0, revision='base', scoped=True)
        values = {'dedt_rank_delta': [20221208], 'dedt_yoy': [20221208], 'lpnp': [20221208]}
        key = 'indicator/profit_dedt/920519/20220930/20221208/exclude'
        with (patch.object(delta, 'INDI') as data,
              patch.object(delta, '_incomplete_dates', return_value=set())):
            filings = data.supplements
            filings.issuer_transition.return_value = (836419, 920519, 20230915)
            filings.replay_inputs.return_value = {}
            delta.priority_plan(first, anchor, self.guard, values)
            for name in values:
                first.mark('values', f'{name}/20221208', False)
            filings.replay_inputs.return_value = {key: 'excluded'}
            plan = delta.priority_plan(second, anchor, self.guard, values)
            self.assertEqual(plan['targets'], {'dedt_yoy/20221208': [836419, 920519]})
            self.assertEqual(plan['reused'], ['lpnp/20221208'])
            self.assertIn('dedt_rank_delta', plan['changes'][key])
            self.assertIsNone(delta._windows({}, {'aliases': 'new'}, filings, values))
            self.assertIsNone(delta._windows({}, {'income/new/1/20221231/20230301': '1'}, filings, values))

    def test_park_only_repeated_universe_errors_and_wake_on_changed_input(self):
        ledger = job.Repair(self.db, self.guard, 0, revision='test', scoped=True)
        days = [20251205, 20251208]
        name = 'liab_equ'
        factor = Mock(factor_name=name)
        factor.target_path.return_value = self.path
        attempts = []

        def repair(ledger, factor, day, *args, **kwargs):
            attempts.append(day)
            if day == days[0] and self.path.stat().st_size == 0:
                raise job.ReplayUniverseError('unexplained exit')
            ledger.mark('values', f'{name}/{day}', False)

        def verify():
            return job._compare(ledger, self.guard, [name], {name: days}, {name: factor})

        with (patch.object(job, '_repair', side_effect=repair),
              patch.object(job.DB, 'path', return_value=self.path)):
            for _ in range(3):
                self.assertFalse(verify())
            self.assertEqual(attempts, [*days, days[0]])
            failure = ledger.read('universe_errors', 'liab_equ/20251205')
            assert failure is not None
            self.assertEqual(failure['attempts'], 2)
            self.assertIsNone(ledger.read('values', 'liab_equ/20251205'))
            self.path.write_bytes(b'repaired')
            self.assertTrue(verify())
            self.assertTrue(verify())
            self.assertEqual(attempts, [*days, days[0], days[0]])
        with (patch.object(job, '_repair', side_effect=ValueError('unexpected')), self.assertRaisesRegex(ValueError, 'unexpected')):
            job._compare(ledger, self.guard, [name], {name: [20251209]}, {name: factor})

    def test_residual_date_workers_only_in_full_replay(self):
        ledger = job.Repair(self.db, self.guard, 0, revision='test', scoped=True)
        guard = job.Checkpoint()
        name = 'mom_aog'
        days = [20251205, 20251208]
        active = next(j for j in _continuous() if j.identity == 'financial_history_replay')._replace(revision=job._FULL_REVISION)
        guard.position.update(task=active.identity, stage='residuals')
        reports = Mock(job=active)
        guard.stage_reports = reports
        with (patch.object(job, 'worker_limit', return_value=2) as limit,
              patch.object(job, 'parallel_values', side_effect=InterruptedError) as pool):
            with self.assertRaises(InterruptedError):
                job._compare(ledger, guard, [name], {name: days}, {name: Mock()})
            limit.assert_called_once_with(guard, 'financial', 2)
            self.assertEqual(pool.call_args.args[2], {day: [name] for day in days})
            reports.job = active._replace(revision=job._HISTORY_REVISION)
            with patch.object(job.DATAVENDOR, 'data_storage_control', side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    job._compare(ledger, guard, [name], {name: days}, {name: Mock()})
            pool.assert_called_once()

    def test_serial_receipts_are_reused_by_parallel_and_serial_resume(self):
        ledger = job.Repair(self.db, self.guard, 0, revision='test', scoped=True)
        name = 'liab_equ'
        days = [20251205, 20251208, 20251209]
        factor = Mock(factor_name=name)
        ledger.mark('values', f'{name}/{days[0]}', False)
        frame = pd.DataFrame({'secid': [1], name: [0.5]})
        guard = job.Checkpoint()
        guard.position['stage'] = 'values'

        def publish(book, calc, day, targets, **options):
            self.assertIs(calc, factor)
            book.mark('values', f'{name}/{day}', False)

        def interrupted(active, profile, plan, workers, consume, *, ready):
            self.assertEqual(list(plan), days[1:])
            self.assertTrue(ready(days[1], name))
            self.assertTrue(consume(job.Value(days[1], name, frame)))
            raise RuntimeError('interrupted after commit')

        with (patch.object(job, 'worker_limit', return_value=2), patch.object(job, 'parallel_values', side_effect=interrupted),
              patch.object(job, '_repair', side_effect=publish) as repair):
            with self.assertRaisesRegex(RuntimeError, 'interrupted after commit'):
                job._compare(ledger, guard, [name], {name: days}, {name: factor})
            self.assertIs(repair.call_args.kwargs['calculated'], frame)
            self.assertTrue(job._compare(ledger, self.guard, [name], {name: days}, {name: factor}))
            self.assertEqual([call.args[2] for call in repair.call_args_list], days[1:])
        self.assertEqual(ledger.receipts('values'), {f'{name}/{day}': False for day in days})

    def test_pending_priority_continues_broad_but_blocks_downstream(self):
        name = 'liab_equ'
        days = [20251205, 20251208]
        plan = {'groups': {'values': [name]}, 'values': {name: days}}
        cash = {'groups': {'values': []}, 'values': {}}
        factor = Mock(factor_name=name, init_date=20110101)
        factor.target_path.return_value = self.path
        factor.stored_dates.return_value = days[:1]

        def repair(ledger, factor, day, *args, **kwargs):
            if day == days[0]:
                raise job.ReplayUniverseError('missing row')
            ledger.mark('values', f'{name}/{day}', False)

        with (patch.object(job, 'audit_conflicts'), patch.object(job, '_freeze', side_effect=[plan, cash]),
              patch.object(job, '_INCOME_REVIEW_START', {name: 20240427}),
              patch.object(job.FactorCalculator, 'get', return_value=factor),
              patch.object(job, '_repair', side_effect=repair) as calls,
              patch.object(job.DB, 'path', return_value=self.path), patch.object(job, '_risk_stages') as risk):
            for _ in range(3):
                status, detail = job._execute(self.db, self.guard, 0, job._REVISION)
                self.assertEqual(status, 'waiting on data')
                self.assertIn('liab_equ/20251205', detail)
            self.assertEqual([call.args[2] for call in calls.call_args_list], [*days, days[0]])
            risk.assert_not_called()
            self.assertFalse(self.db.execute("SELECT 1 FROM checkpoints WHERE stage LIKE '%/complete' "
                                             "AND item IN ('income_review','values')").fetchall())

    def test_priority_dates_do_not_repeat_or_erase_current_plan(self):
        name = 'ebitev_ttm'
        plan = {'groups': {'values': [name]}, 'values': {name: [20220601, 20220602, 20220603]}}
        ledger = job.Repair(self.db, self.guard, 0, revision=job._REVISION, scoped=True)
        ledger.mark('scope', 'manifest', plan)
        ledger.mark('values', f'{name}/20220601')
        cash = {'groups': {'values': []}, 'values': {}}
        factor = Mock(factor_name=name, category1='value', init_date=20180930)
        factor.stored_dates.return_value = [20220602]

        def record(target, factor, day, *args, **kwargs):
            target.mark('values', f'{name}/{day}')
            if day == 20220602:
                target.mark('writes', f'{name}/{day}', {'filled': 1})

        with (patch.object(job, 'audit_conflicts'), patch.object(job, '_freeze', return_value=cash),
              patch.object(job, '_INCOME_REVIEW_START', {name: 20180930}),
              patch.object(job, '_REVIEWED_START', {}),
              patch.object(job.FactorCalculator, 'get', return_value=factor),
              patch.object(job, '_repair', side_effect=record) as repair,
              patch.object(job, '_risk_stages', return_value=set()),
              patch.object(job, '_labels', return_value=True), patch.object(job, '_stats') as stats,
              patch.object(job.DataBlock, 'preprocess_lock', side_effect=lambda *_: nullcontext()),
              patch.object(job.DataBlock, 'path_preprocess', return_value=self.path.parent / 'absent')):
            for _ in range(2):
                self.assertEqual(job._execute(self.db, self.guard, 0, job._REVISION)[0], 'complete')
        self.assertEqual([c.args[2] for c in repair.call_args_list], [20220602, 20220603])
        self.assertEqual(ledger.read('scope', 'manifest'), plan)
        self.assertEqual(stats.call_args.args[2], {name: [20220602]})

    def test_new_contract_rechecks_published_values_and_keeps_unfinished_descendants(self):
        old = job.Repair(self.db, self.guard, 0, revision='older', scoped=True)
        name, day = 'fcfetop_qtr', 20250430
        old.mark('values', f'{name}/{day}')
        old.mark('writes', f'{name}/{day}')
        old.mark('writes', f'{name}/20250429')
        old.mark('label_writes', f'ret5_lag/{day}')
        old.mark('label_writes', 'ret5/20250429')
        factor = Mock(factor_name=name, category1='value', init_date=20190506)
        factor.stored_dates.return_value = []
        cash = {'groups': {'values': [name]}, 'values': {name: [day]}}
        plan = {'groups': {'values': []}, 'values': {}}
        with (patch.object(job, '_freeze', side_effect=[plan, cash]), patch.object(job, 'audit_conflicts'),
              patch.object(job, 'bounds', return_value=(day, day)),
              patch.object(job.FactorCalculator, 'get', return_value=factor),
              patch.object(job, '_repair') as repair, patch.object(job, '_stats') as stats,
              patch.object(job, '_model_dates', return_value=[]),
              patch.object(job.DataBlock, 'preprocess_lock', side_effect=lambda *_: nullcontext()),
              patch.object(job.DataBlock, 'path_preprocess', return_value=self.path),
              patch.object(job.DataBlock, 'preprocess_dates', return_value=np.array([20250429, day])),
              patch.object(job, 'rebuild_block', return_value=True) as rebuild):
            for _ in range(2):
                self.assertEqual(job._execute(self.db, self.guard, 0, job._REVISION)[0], 'complete')
        repair.assert_called_once()
        self.assertEqual(stats.call_args.args[2], {name: [day]})
        self.assertEqual({call.args[2:4] for call in rebuild.call_args_list},
                         {(frame, key) for frame in ('fit', 'predict') for key in ('value', 'y')})
        self.assertTrue(all(call.kwargs['repair_dates'] == {day} for call in rebuild.call_args_list))

    def test_fresh_formula_handoff_includes_intraday_blocks_without_a_legacy_plan(self):
        reports = Mock(spec=formula.StageReports, scope=None)
        reports.job = next(j for j in _continuous() if j.identity == 'factor_formula_repair')
        reports.namespace.side_effect = lambda key, legacy: f'maint_{key}'
        reports.receipt_revisions.return_value = []
        reports.confirmed = set()
        self.guard.stage_reports = reports
        name = formula._INTRADAY[0]
        factor = Mock(factor_name=name, category1='hf_momentum')
        factor.stored_dates.return_value = [20250422]
        factor.stats_stored_dates.return_value = {}
        root = SimpleNamespace(local=self.path.parent)
        with (patch.object(formula, 'PATH', root), patch.object(job, 'PATH', root),
              patch.object(formula, '_factor_groups', return_value=((name,), (), ())),
              patch.object(formula.FactorCalculator, 'get', return_value=factor),
              patch.object(formula.DataBlock, 'preprocess_lock', return_value=nullcontext()),
              patch.object(formula.DataBlock, 'path_preprocess', return_value=self.path)):
            self.assertEqual(formula.factor_formula_repair(self.guard, 0, 0)[0], 'complete')
            _, blocks = job._formula_pending(self.guard, False)
        self.assertEqual(blocks, {'fit/hf_momentum': [20250422], 'predict/hf_momentum': [20250422]})

    def test_period_receipts_survive_interruption_and_skip_completed_stages(self):
        plan = {'recent': [('cashflow', 20250630), ('balance', 20250630)],
                'history': [('indicator', 20221231)], 'coverage': [('income', 20220630)]}
        table = Mock()
        table.path_exact.return_value = self.path
        data = pd.DataFrame(dict(secid=[1]))
        with (patch.object(source, '_targets', return_value=plan) as inventory,
              patch.object(source.DB, 'DBPath', return_value=table),
              patch.object(source, 'TS', Mock()), patch.object(source, 'fetch_period', return_value=data),
              patch.object(source, 'publish_period', side_effect=[True, False, True, True, True]) as publish):
            self.assertEqual(source._execute(self.db, self.guard, 0)[0], 'waiting on data')
            self.assertEqual(source._execute(self.db, self.guard, 0)[0], 'complete')
            self.assertEqual(source._execute(self.db, self.guard, 0)[0], 'complete')
            self.assertEqual([c.args[0] for c in publish.call_args_list],
                             ['cashflow', 'balance', 'balance', 'indicator', 'income'])
            self.assertEqual(inventory.call_count, 3)

    def test_contiguous_periods_even_with_absent_intermediate_files(self):
        with patch.object(source.CALENDAR, 'today', return_value=20261213):
            plans = source._targets()
        self.assertEqual(len(plans['recent']), 44)
        self.assertEqual(len(plans['coverage']), 136)
        self.assertEqual(set(plans['coverage']), set(plans['recent'] + plans['history']))
        self.assertIn(('cashflow', 20190331), plans['history'])
        self.assertIn(('balance', 20130331), plans['history'])
        self.assertEqual(len(plans['mainbz']), 24)
        self.assertEqual(len(plans['dividend']), 48)
        self.assertIn(('dividend', 20260930), plans['dividend'])
        self.assertNotIn(('indicator', 20261231), plans['coverage'])
        tasks = {j.identity: j for j in _continuous()}
        self.assertNotIn('financial_mainbz', tasks['financial_replay'].after)
        self.assertNotIn('financial_dividend', tasks['financial_replay'].after)

    def test_adopt_frozen_legacy_coverage_and_strip_archived_rows(self):
        table = Mock()
        table.path_exact.return_value = self.path
        for phase, key in [('recent', 'balance'), ('history', 'income')]:
            ledger = source.Repair(self.db, self.guard, 0, revision=phase, scoped=True)
            ledger.mark('plan', phase, {'items': [(key, 20240630)]})
            ledger.mark('periods', f'{key}/20240630', {'rows': 1})
            ledger.mark('complete', phase)
        plan = {'coverage': [('balance', 20240630), ('cashflow', 20240630), ('income', 20240630)]}
        archived = pd.DataFrame(dict(secid=[1, 2], _retained_disclosure=[False, True]))
        with (patch.object(source, 'namespace', side_effect=lambda g, name, rev: name),
              patch.object(source, '_targets', return_value=plan),
              patch.object(source.DB, 'DBPath', return_value=table), patch.object(source, 'TS', Mock()),
              patch.object(source.Load, 'df', side_effect=[archived, pd.DataFrame({'secid': [1]})]),
              patch.object(source, 'fetch_period', return_value=pd.DataFrame({'secid': [1]})) as fetch,
              patch.object(source, 'publish_period', return_value=True) as publish):
            for _ in range(2):
                self.assertEqual(source._execute(self.db, self.guard, 0)[0], 'complete')
            self.assertEqual([c.args[0] for c in fetch.call_args_list], ['cashflow'])
            self.assertEqual([c.args[0] for c in publish.call_args_list], ['balance', 'cashflow'])
            self.assertEqual(publish.call_args_list[0].args[2].to_dict('list'), {'secid': [1]})

    def test_formula_handoff_preserves_finished_stat_batches_and_splits_fcfe(self):
        root = self.path.parent
        path = root / 'machine' / 'stock_factor_formulas_v1' / 'progress-v2.sqlite'
        path.parent.mkdir(parents=True)
        days = [20250901, 20250902, 20261008]
        name = 'fcfetop_qtr'
        with closing(sqlite3.connect(path)) as db:
            ledger = job.Repair(db, self.guard, 0)
            ledger.mark('run', 'factors', {name: days})
            ledger.mark('run', 'blocks', {'targets': [['fit', 'value'], ['predict', 'value']]})
            ledger.mark('stage_complete', 'fit/value')
            ledger.mark('stats-plan', name, {'daily': days})
            ledger.mark('stats', name + '/daily/20250901-20250901')
        factor = Mock(category1='value', init_date=20190506)
        factor.stats_stored_dates.return_value = {'daily': days, 'weekly': days}
        with (patch.object(job, 'PATH', Mock(local=root)), patch.object(job, 'MACHINE', SimpleNamespace(name='machine')),
              patch.object(job.FactorCalculator, 'get', return_value=factor)):
            current, blocks = job._formula_pending(self.guard, False)
            self.assertEqual((current, blocks), ({}, {}))
            cash, blocks = job._formula_pending(self.guard, True)
            self.assertEqual(cash[name], {'daily': days[1:], 'weekly': days})
            self.assertEqual(blocks, {'predict/value': days})

    def test_merge_changed_and_pending_statistics_once_per_frequency(self):
        factor = Mock(factor_name='sample', db_key='sample')
        dates = [20250901, 20250902, 20250903]
        factor.stats_stored_dates.return_value = {'daily': Dates(dates), 'weekly': Dates(dates[1:])}
        pending = {'sample': {'daily': dates[:2], 'weekly': dates[2:]}}
        ledger = job.Repair(self.db, self.guard, 0)
        with patch.object(job.DB, 'path', return_value=self.path):
            for _ in range(2):
                job._stats(ledger, [factor], {'sample': [dates[1]]}, pending=pending)
        self.assertEqual([c.args[:2] for c in factor.update_periodic_stats.call_args_list],
                         [('daily', dates[:2]), ('weekly', dates[1:])])

    def test_formula_extension_uses_its_own_frozen_factor_and_block_plans(self):
        path = self.path.parent / 'machine' / 'stock_factor_formulas_v1' / 'progress-v2.sqlite'
        path.parent.mkdir(parents=True)
        name = formula._INTRADAY[0]
        with closing(sqlite3.connect(path)) as db:
            old = job.Repair(db, self.guard, 0)
            old.mark('run', 'complete')
            old.mark('run', 'factors', {name: [20250829]})
            old.mark('run', 'factors/20250901-20250902', {name: [20250901]})
            old.mark('run', 'blocks/20250901-20250902', {'targets': [['fit', 'hf_momentum']]})
        factor = Mock(category1='hf_momentum')
        factor.stats_stored_dates.return_value = {'daily': [20250829, 20250901]}
        with (patch.object(job, 'PATH', SimpleNamespace(local=self.path.parent)),
              patch.object(job, 'MACHINE', SimpleNamespace(name='machine')),
              patch.object(job, 'bounds', return_value=(20250901, 20250902)),
              patch.object(job.FactorCalculator, 'get', return_value=factor)):
            self.assertEqual(job._formula_pending(self.guard, False),
                             ({name: {'daily': [20250901]}}, {'fit/hf_momentum': [20250901]}))

    def test_old_auxiliary_item_receipt_moves_without_redownload(self):
        prior = job.Repair(self.db, self.guard, 0, revision='maint_legacy', scoped=True)
        prior.mark('plan', 'auxiliary', {'items': [('mainbz', 20251231)]})
        prior.mark('periods', 'mainbz/20251231', {'rows': 3})
        table = Mock()
        table.path_exact.return_value = self.path
        plan = {'mainbz': [('mainbz', 20251231), ('mainbz', 20241231)]}
        rows = pd.DataFrame({'secid': [1, 2, 3]})
        with (patch.object(source, '_targets', return_value=plan),
              patch.object(source.DB, 'DBPath', return_value=table), patch.object(source, 'TS', Mock()),
              patch.object(source.Load, 'df', return_value=rows),
              patch.object(source, 'fetch_period', return_value=rows) as fetch,
              patch.object(source, 'publish_period', return_value=True)):
            self.assertEqual(source._execute(self.db, self.guard, 0, ('mainbz',))[0], 'complete')
            self.assertEqual([c.args[:2] for c in fetch.call_args_list], [('mainbz', 20241231)])

    def test_recursive_residual_style_uses_published_prior_regression_and_resumes(self):
        days = [20250829, 20250901, 20250902, 20250903]
        model = Mock(START_DATE=20050101)
        frame = pd.DataFrame(dict(secid=[1], leverage=0., earnings_yield=0., growth=0., residual_volatility=0.))
        model.calc_leverage.side_effect = lambda day: pd.Series([float(day == days[0])], index=[1])
        model.calc_growth.return_value = model.calc_earnings_yield.return_value = pd.Series([0.], index=[1])
        model.calc_model.return_value = frame, frame
        model.calc_residual_volatility.side_effect = [InterruptedError(), pd.Series([1.], index=[1])]
        targets = {('exp',): days[:3], ('coef', 'res'): days, ('cov', 'spec'): []}
        with (patch.object(job, '_model_dates', side_effect=lambda keys, first: targets[keys]),
              patch.object(job, 'TuShareCNE5_Calculator', return_value=model),
              patch.object(job, '_publish'), patch.object(job.DB, 'load', return_value=frame)):
            def ledger(name):
                return job.Repair(self.db, self.guard, 0, revision=name, scoped=True)
            def run(name, action):
                action(ledger(name))
            with self.assertRaises(InterruptedError):
                job._risk_stages(self.guard, run, ledger)
            self.assertTrue(ledger('exposure').read('chronology', str(days[1])))
            self.assertEqual(job._risk_stages(self.guard, run, ledger), {days[0], days[2]})
            self.assertEqual([c.args[0] for c in model.calc_model.call_args_list], days[1::2])
            self.assertEqual(ledger('exposure').read('scope', 'regression'), days[1::2])

    def test_retired_exposure_without_regression_repairs_next_session_and_style(self):
        path = self.path.parent / 'machine' / 'financial_pit_920985_v1' / 'progress.sqlite'
        path.parent.mkdir(parents=True)
        with closing(sqlite3.connect(path)) as old:
            job.Repair(old, self.guard, 0, revision='previous', scoped=True).mark('exposure', '20250829')
        model = Mock(START_DATE=20050101)
        frame = pd.DataFrame(dict(secid=[1], leverage=0., earnings_yield=0., growth=0.))
        model.calc_leverage.return_value = model.calc_growth.return_value = pd.Series([0.], index=[1])
        model.calc_earnings_yield.return_value = pd.Series([0.], index=[1])
        model.calc_model.return_value = frame, frame
        stored = {'exp': [20250829], 'coef': [20250901], 'res': [20250901], 'cov': [20250902], 'spec': []}

        def ledger(name):
            return job.Repair(self.db, self.guard, 0, revision=name, scoped=True)

        def run(name, execute):
            execute(ledger(name))

        with (patch.object(job, 'PATH', SimpleNamespace(local=self.path.parent)),
              patch.object(job, 'MACHINE', SimpleNamespace(name='machine')),
              patch.object(job, 'TuShareCNE5_Calculator', return_value=model),
              patch.object(job.DB, 'dates', side_effect=lambda src, key: stored[key.split('_')[-1]]),
              patch.object(job.DB, 'load', return_value=frame), patch.object(job, '_publish') as publish):
            self.assertEqual(job._risk_stages(self.guard, run, ledger), {20250829})
            model.calc_model.assert_called_once_with(20250901)
            model.calc_common_risk.assert_called_once_with(20250902)
            self.assertNotIn('tushare_cne5_exp', [c.args[3] for c in publish.call_args_list])
            self.assertEqual(ledger('exposure').read('scope', 'regression'), [20250901])

    def test_interrupted_legacy_replace_and_intent_are_not_completed_regressions(self):
        path = self.path.parent / 'machine' / 'financial_pit_920985_v1' / 'progress.sqlite'
        path.parent.mkdir(parents=True)
        with closing(sqlite3.connect(path)) as db:
            old = job.Repair(db, self.guard, 0)
            old.mark('scope', 'manifest', {'exposures': [20250829, 20250901, 20250902]})
            old.mark('exposure', '20250829')
            old.mark('regression', '20250901')
        ledger = job.Repair(self.db, self.guard, 0, revision='prior', scoped=True)
        ledger.mark('regression_writes', '20250901')
        with (patch.object(job, 'PATH', SimpleNamespace(local=self.path.parent)),
              patch.object(job, 'MACHINE', SimpleNamespace(name='machine'))):
            self.assertEqual(job._prior_risk(ledger), ([20250829, 20250901], []))
            ledger.mark('regression_done', '20250901')
            self.assertEqual(job._prior_risk(ledger), ([20250829, 20250901], [20250901]))

    def test_newer_exposure_invalidates_a_previous_next_day_regression(self):
        old = job.Repair(self.db, self.guard, 0, revision='old', scoped=True)
        old.mark('regression_done', '20250901')
        newer = job.Repair(self.db, self.guard, 0, revision='newer', scoped=True)
        newer.mark('exposure_writes', '20250829')
        self.assertEqual(job._prior_risk(newer, inherit_legacy=False), ([20250829], []))
        newer.mark('regression_done', '20250901')
        self.assertEqual(job._prior_risk(newer, inherit_legacy=False), ([20250829], [20250901]))

    def test_risk_receipt_must_postdate_all_regressions_in_its_window(self):
        def ledger(name):
            return job.Repair(self.db, self.guard, 0, revision=name, scoped=True)

        old = ledger('old')
        old.mark('regression_done', '20250901')
        old.mark('risk', '20250902')
        # A second pass replaced the regression and stopped before refreshing both risk dates.
        newer = ledger('newer')
        newer.mark('regression_done', '20250901')
        newer.mark('risk', '20250903')
        model = Mock(START_DATE=20050101)
        targets = {('exp',): [], ('coef', 'res'): [20250901], ('cov', 'spec'): [20250902, 20250903]}
        with (patch.object(job, 'TuShareCNE5_Calculator', return_value=model),
              patch.object(job, '_model_dates', side_effect=lambda keys, first: targets[keys]),
              patch.object(job, '_publish')):
            for _ in range(2):
                job._risk_stages(self.guard, lambda name, action: action(ledger(name)), ledger, inherit_legacy=False)
        model.calc_common_risk.assert_called_once_with(20250902)
        model.calc_specific_risk.assert_called_once_with(20250902)

    def test_risk_handoff_runs_only_uncovered_windows_across_the_two_ledgers(self):
        source = self.enterContext(closing(sqlite3.connect(':memory:')))
        old = job.Repair(source, self.guard, 0, revision='old', scoped=True)
        old.mark('scope', 'handoff', {'bounds': [0, 99991231], 'revisions': dict.fromkeys(
            ('exposure', 'labels', 'statistics', 'datablocks'), 'old'),
            'pending_stats': {}, 'pending_blocks': {}})
        old.mark('complete', 'handoff')
        old.mark('scope', 'regression', [20250901])
        old.mark('regression_done', '20250901')
        for day in (20250902, 20250904):
            old.mark('risk', str(day))
        handoff = job.ReplayHandoff(source, (0, 99991231))

        def ledger(name):
            return job.Repair(self.db, self.guard, 0, revision=name, scoped=True)

        ledger('previous_history').mark('risk', '20250903')
        ledger('exposure').mark('regression_done', '20250904')
        model = Mock(START_DATE=20050101)
        targets = {('exp',): [], ('coef', 'res'): [], ('cov', 'spec'): [20250902, 20250903, 20250904]}
        with (patch.object(job, 'TuShareCNE5_Calculator', return_value=model),
              patch.object(job, '_model_dates', side_effect=lambda keys, first: targets[keys]),
              patch.object(job, '_publish')):
            for _ in range(2):
                job._risk_stages(self.guard, lambda name, execute: execute(ledger(name)), ledger,
                                 inherit_legacy=False, handoff=handoff)
        self.assertEqual([c.args[0] for c in model.calc_common_risk.call_args_list], [20250903, 20250904])
        model.calc_model.assert_not_called()

    def test_label_handoff_uses_trading_windows_and_only_updates_missing_dates(self):
        source = self.enterContext(closing(sqlite3.connect(':memory:')))
        old = job.Repair(source, self.guard, 0, revision='old', scoped=True)
        old.mark('scope', 'handoff', {'bounds': [0, 99991231], 'revisions': dict.fromkeys(
            ('exposure', 'labels', 'statistics', 'datablocks'), 'old'),
            'pending_stats': {}, 'pending_blocks': {}})
        old.mark('complete', 'handoff')
        old.mark('scope', 'regression', [20250901])
        old.mark('labels', 'ret5/20250829')
        handoff = job.ReplayHandoff(source, (0, 99991231))
        ledger = job.Repair(self.db, self.guard, 0, revision='labels', scoped=True)
        with (patch.object(job.ClassicLabelsUpdater, 'LABEL_TYPES', [(5, False)]),
              patch.object(job.DB, 'dates', return_value=Dates([20250829, 20250901, 20250902])),
              patch.object(job.DB, 'load', return_value=pd.DataFrame({'secid': [1], 'res_lag0_5': [0.]})) as load,
              patch.object(job.DATAVENDOR.RISK, 'get_exret', return_value=pd.DataFrame({1: [0.1] * 6})),
              patch.object(job, '_publish') as publish):
            for _ in range(2):
                self.assertTrue(job._labels(ledger, self.guard, [], handoff=handoff))
        load.assert_called_once_with('labels', 'ret5', 20250901)
        publish.assert_called_once()

    def test_reviewed_residual_scope_respects_the_label_updater_start(self):
        first = 20050104
        regressions = list(map(int, job.CALENDAR.range(first, 20050118, 'td')))
        dates = Dates(regressions[:-6])
        ledger = job.Repair(self.db, self.guard, 0, revision='reviewed-labels', scoped=True)
        with (patch.object(job.ClassicLabelsUpdater, 'LABEL_TYPES', [(5, True)]),
              patch.object(job.DB, 'dates', return_value=dates),
              patch.object(job.DB, 'load', return_value=pd.DataFrame({'secid': [1], 'res_lag1_5': [0.]})),
              patch.object(job.DATAVENDOR.RISK, 'get_exret', return_value=pd.DataFrame({1: [0.1] * 6})),
              patch.object(job, '_publish')):
            self.assertTrue(job._labels(ledger, self.guard, regressions, reviewed=True))
        plan = ledger.read('scope', 'labels')
        assert plan is not None
        self.assertEqual(plan['ret5_lag'][2], list(map(int, dates)))

    def test_contracted_range_reuses_exposure_outputs_without_writing_outside_it(self):
        previous = job.Repair(self.db, self.guard, 0, revision='wide', scoped=True)
        previous.mark('scope', 'style', [20250829, 20250901, 20250903])
        previous.mark('scope', 'regression', [20250829, 20250902])
        previous.mark('complete', 'exposure')
        model = Mock(START_DATE=20050101)

        def ledger(name):
            return job.Repair(self.db, self.guard, 0, revision=name, scoped=True, prior_revisions=['wide'])

        def run(name, execute):
            if name != 'exposure':
                execute(ledger(name))

        with (patch.object(job, 'bounds', return_value=(20250901, 20250902)),
              patch.object(job, 'TuShareCNE5_Calculator', return_value=model),
              patch.object(job.DB, 'dates', return_value=[20250829, 20250901, 20250902, 20250903]),
              patch.object(job, '_publish') as publish):
            self.assertEqual(job._risk_stages(self.guard, run, ledger), {20250901})
            self.assertEqual({c.args[4] for c in publish.call_args_list}, {20250901, 20250902})
            self.assertEqual(ledger('exposure').read('scope', 'regression'), [20250829, 20250902])
            model.calc_leverage.assert_not_called()

    def test_extension_bounds_factors_regressions_risk_and_labels(self):
        first, last = 20250901, 20250902
        outside = [20250829, 20250903]
        factor = Mock(init_date=20110101)
        factor.stored_dates.return_value = [first, last]
        model = Mock(START_DATE=20050101)
        values = pd.Series([0.], index=[1])
        frame = pd.DataFrame(dict(secid=[1], leverage=0., earnings_yield=0., growth=0., residual_volatility=0.))
        model.calc_leverage.return_value = model.calc_growth.return_value = values
        model.calc_earnings_yield.return_value = model.calc_residual_volatility.return_value = values
        model.calc_model.return_value = frame, frame

        def ledger(name):
            return job.Repair(self.db, self.guard, 0, revision=name, scoped=True)

        def run(name, execute):
            execute(ledger(name))

        ledger('prior').mark('exposure_writes', '20250829')
        with (patch.object(job, 'bounds', return_value=(first, last)),
              patch.object(job, '_groups', return_value={'values': ['sample']}),
              patch.object(job, '_formula_pending', return_value=({}, {})),
              patch.object(job.FactorCalculator, 'get', return_value=factor),
              patch.object(job, 'TuShareCNE5_Calculator', return_value=model),
              patch.object(job.DB, 'dates', return_value=[*outside, first, last]),
              patch.object(job.DB, 'load', return_value=frame), patch.object(job, '_publish') as publish,
              patch.object(job, '_label_dates', return_value=outside)):
            job._freeze(self.guard, False)
            factor.stored_dates.assert_called_once_with(start=first, end=last)
            self.assertEqual(job._risk_stages(self.guard, run, ledger), set())
            model.calc_model.assert_called_once_with(first)
            self.assertEqual([c.args[0] for c in model.calc_leverage.call_args_list], [first, last])
            self.assertEqual([c.args[0] for c in model.calc_common_risk.call_args_list], [first, last])
            self.assertTrue(job._labels(ledger('labels'), self.guard, [first]))
            self.assertEqual({c.args[4] for c in publish.call_args_list}, {first, last})

    def test_restart_only_writes_changed_dates_and_keeps_downstream_intent(self):
        name = 'ratio_cash'
        dates = [20250829, 20250901]
        scope = {'groups': {'values': [name]}, 'values': {name: dates}}
        factor = Mock(factor_name=name, db_src='stock_factor', db_key=name, category1='quality', init_date=20110101)
        factor.stored_dates.return_value = []
        factor.target_path.return_value = self.path
        factor.return_value = pd.DataFrame({'secid': [1, 2], name: [2., 3.]})
        old = {day: pd.DataFrame({'secid': [1, 2], name: [2., 3.]}) for day in dates}
        old[dates[0]].loc[1, name] = np.nan
        factor.load_factor.side_effect = lambda day: old[day].copy()
        factor.validate_value.side_effect = lambda frame, *a, **kw: frame

        def replace(frame, src, key, day, guard):
            self.assertFalse(guard)
            old[day] = frame
            raise InterruptedError()

        with (patch.object(job, '_freeze', side_effect=[scope, {'groups': {'values': []}, 'values': {}}]) as freeze,
              patch.object(job, 'audit_conflicts'),
              patch.object(job.FactorCalculator, 'get', return_value=factor),
              patch.object(job.Repair, 'publish', side_effect=replace) as publish,
              patch.object(job, '_model_dates', return_value=[]),
              patch.object(job, '_stats') as stats,
              patch.object(job.DataBlock, 'preprocess_lock', side_effect=lambda *_: nullcontext()),
              patch.object(job.DataBlock, 'path_preprocess', return_value=self.path),
              patch.object(job.DataBlock, 'preprocess_dates', return_value=np.array(dates)),
              patch.object(job, 'rebuild_block', return_value=True) as rebuild):
            with self.assertRaises(InterruptedError):
                job._execute(self.db, self.guard, 0, job._REVISION)
            for _ in range(2):
                self.assertEqual(job._execute(self.db, self.guard, 0, job._REVISION)[0], 'complete')
            publish.assert_called_once()
            self.assertEqual(freeze.call_count, 2)
            stats.assert_called_once()
            self.assertEqual(stats.call_args.args[2], {name: dates[:1]})
            self.assertEqual([c.kwargs['repair_dates'] for c in rebuild.call_args_list], [{dates[0]}] * 2)
            self.assertEqual(factor.call_count, 3)

    def test_changed_exposure_only_propagates_to_next_regression_and_its_window(self):
        day = 20250829
        targets = {('exp',): [day], ('coef', 'res'): [day, 20250901], ('cov', 'spec'): [20250901, 20281101]}
        frame = pd.DataFrame(dict(secid=[1], leverage=0., earnings_yield=0., growth=0.))
        model = Mock(START_DATE=20050101)
        model.calc_leverage.return_value = pd.Series([1.], index=[1])
        model.calc_earnings_yield.return_value = model.calc_growth.return_value = pd.Series([0.], index=[1])
        model.calc_model.return_value = frame, frame
        def stored(keys, first):
            if keys in (('exp',), ('coef', 'res')):
                self.assertEqual(first, 20050101)
            return targets[keys]

        with (patch.object(job, '_freeze', return_value={'groups': {'values': [], 'residuals': []}, 'values': {}}),
              patch.object(job, 'audit_conflicts'),
              patch.object(job.FactorCalculator, 'get', return_value=Mock(init_date=20110101, category1='value',
                                                                        stored_dates=Mock(return_value=[]))),
              patch.object(job, '_model_dates', side_effect=stored),
              patch.object(job, 'TuShareCNE5_Calculator', return_value=model),
              patch.object(job, '_publish'), patch.object(job.DB, 'load', return_value=frame),
              patch.object(job.DB, 'dates', return_value=[]),
              patch.object(job.CALENDAR, 'trailing', side_effect=lambda d, *_: [d]),
              patch.object(job.DataBlock, 'path_preprocess', return_value=self.path.with_suffix('.mmap'))):
            self.assertEqual(job._execute(self.db, self.guard, 0, job._REVISION)[0], 'complete')
            model.calc_model.assert_called_once_with(20250901)
            model.calc_common_risk.assert_called_once_with(20250901)
            model.calc_specific_risk.assert_called_once_with(20250901)

    def test_residual_label_window_and_unchanged_close_returns(self):
        ledger = job.Repair(self.db, self.guard, 0)
        frame = pd.DataFrame(dict(secid=[1], rtn_lag1_5=[.05], res_lag1_5=[.02]))
        dates = [20250821, 20250822, 20250825, 20250826, 20250827, 20250828, 20250829, 20250901]
        with patch.object(job.DB, 'dates', return_value=dates):
            self.assertEqual(job._label_dates([20250901], 5, True, 'ret5_lag'), dates[1:-1])
        ledger.mark('scope', 'labels', {'ret5_lag': [5, True, [20250822]]})
        with (patch.object(job.DB, 'load', return_value=frame),
              patch.object(job.DATAVENDOR.RISK, 'get_exret', return_value=pd.DataFrame({1: [.01] * 6})) as load,
              patch.object(job, '_publish') as publish):
            for _ in range(2):
                self.assertTrue(job._labels(ledger, self.guard, [20250901]))
            load.assert_called_once_with(20250825, 20250901)
            publish.assert_called_once()
            np.testing.assert_allclose(frame['res_lag1_5'], [.06])
            self.assertEqual(frame.at[0, 'rtn_lag1_5'], .05)
            self.assertTrue(ledger.read('label_writes', 'ret5_lag/20250822'))

    def test_announcement_residuals_require_complete_window_at_cutoff(self):
        from src.res.factor.defs.stock.level0.behavior.behavior_anndt import _after_announcement

        reports = pd.DataFrame(dict(secid=[1], end_date=20250630, td_backward=20250825))
        quotes = pd.DataFrame(dict(secid=1, date=[20250826, 20250827, 20250828], resid=[1., 2., 3.]))
        with (patch.object(job.DATAVENDOR.IS, 'get_ann_dt', return_value=reports.set_index(['secid', 'end_date'])),
              patch.object(job.DATAVENDOR.RISK, 'get_exret', return_value=quotes.set_index(['date', 'secid'])) as get):
            self.assertTrue(_after_announcement(20250825, 1).empty)
            self.assertTrue(_after_announcement(20250827, 3).empty)
            get.assert_not_called()
            self.assertEqual(_after_announcement(20250828, 3).loc[1], 6.)
            get.assert_called_once_with(20250826, 20250828, pivot=False)

    def test_residual_cache_and_disk_have_identical_security_index(self):
        model = job.TuShareCNE5_Calculator()
        stored = pd.DataFrame({'secid': [600816, 920107], 'resid': [.1, .2]})
        hot = stored.set_index('secid')
        model.resid.add(hot, 20050105)
        with patch.object(job.DB, 'load', return_value=stored):
            cold = model.get_resid(20050104, True)
            pd.testing.assert_frame_equal(cold, hot)
            self.assertEqual(model.calc_specific_risk(20050104).secid.tolist(), stored.secid.tolist())
            mixed = pd.concat([cold, model.get_resid(20050105, True)]).reset_index()
            self.assertEqual(mixed.secid.tolist(), [600816, 920107] * 2)
