"""Regression tests for dependency publication, ordering and candidate reuse."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from src.ops.scheduling import model_dependency_changes as changes
from src.ops.scheduling import model_dependency_snapshot as snapshots
from src.ops.scheduling import model_update_candidates as candidates
from src.ops.scheduling import model_update_health as health
from src.ops.scheduling.run_store import RunStore
from src.res.model.workflow.model_update import ModelUpdate
from src.res.model.workflow.model_update_graph import UpdateGraph, resolve_dependencies
from src.shared.file_ops import atomic_json
from src.shared.model_update_activity import AutomaticUpdateWaiting

__all__ = []


def records(*, cycle: bool = False) -> dict:
    return {'entries': {
        'a': {'name': 'a', 'build': 'one', 'references': [['name', 'b', 'model_pred@b']],
              'root': True, 'unreadable': False},
        'b': {'name': 'b', 'build': 'two', 'references': [['build', 'one', 'hidden@a']] if cycle else [],
              'root': True, 'unreadable': False},
    }, 'aliases': {}}


class SnapshotTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / health.FILENAME
        self.enterContext(patch.object(changes, 'runtime_dir', return_value=self.root))
        self.enterContext(patch.object(health, 'runtime_dir', return_value=self.root))
        self.enterContext(patch.object(snapshots, '_policy', return_value='policy'))
        self.enterContext(patch.object(snapshots, '_inventory', return_value=['inventory']))

    def test_reuse_then_incremental_refresh_and_old_health_reconciliation(self):
        with patch.object(snapshots, 'collect_dependencies', return_value=records()) as collect:
            first = snapshots.load_graph(self.path)
            self.assertEqual(snapshots.load_graph(self.path).revision, first.revision)
            self.assertEqual(collect.call_count, 1)
            atomic_json(changes.change_path(), {'mutation': {'paths': ['nn/b']}})
            collect.return_value = records(cycle=True)
            updated = snapshots.load_graph(self.path)
            self.assertNotEqual(updated.revision, first.revision)
            self.assertEqual(set(updated.cycle()), {'a', 'b'})
            self.assertEqual(collect.call_args.kwargs['changed'], {'nn/b'})
            self.assertEqual(changes.read_changes(changes.change_path()), {})
            atomic_json(self.path, {'cycle': [], 'checked_at': 1})
            self.assertTrue(health.read_health().get('cycle'))
            self.assertTrue(snapshots.load_graph(self.path).cycle())
            self.assertIsNone(collect.call_args.args[0])

    def test_late_scan_cannot_clear_a_new_cycle(self):
        observed, release = Event(), Event()
        with patch.object(snapshots, 'collect_dependencies', return_value=records()):
            snapshots.load_graph(self.path)

        def collect(*args, **kwargs):
            if not observed.is_set():
                observed.set()
                if not release.wait(5):
                    raise TimeoutError('New dependency publication did not finish')
                return records()
            return records(cycle=True)

        with patch.object(snapshots, 'collect_dependencies', side_effect=collect), ThreadPoolExecutor(2) as pool:
            stale = pool.submit(snapshots.load_graph, self.path, full=True)
            try:
                self.assertTrue(observed.wait(5))
                atomic_json(changes.change_path(), {'new': {'paths': ['nn/b']}})
                self.assertTrue(pool.submit(snapshots.load_graph, self.path).result(5).cycle())
            finally:
                release.set()
            self.assertTrue(stale.result(5).cycle())
            self.assertTrue(health.read_health()['cycle'])

    def test_weekly_error_does_not_clear_old_graph_or_confirmed_cycle(self):
        with patch.object(snapshots, 'collect_dependencies', return_value=records(cycle=True)):
            initial = snapshots.load_graph(self.path)
        with patch.object(snapshots, 'collect_dependencies', side_effect=OSError('transient')):
            self.assertIsNone(health.refresh_dependencies(weekly=True))
            current = snapshots.load_graph(self.path)
            self.assertEqual(current.revision, initial.revision)
            self.assertTrue(current.cycle())
            self.assertEqual(health.read_health()['weekly_error'], 'transient')
            atomic_json(changes.change_path(), {'new': {'paths': ['nn/b']}})
            with self.assertRaises(AutomaticUpdateWaiting):
                health.inspect_health()

    def test_active_mutation_defers_and_interrupted_mutation_is_recovered(self):
        import os
        import psutil

        with patch.object(snapshots, 'collect_dependencies', return_value=records()) as collect:
            snapshots.load_graph(self.path)
            atomic_json(changes.change_path(), {
                'started': {'paths': ['nn/b'], 'pid': os.getpid(), 'started': psutil.Process().create_time()},
            })
            with self.assertRaises(AutomaticUpdateWaiting):
                health.inspect_health()
            collect.assert_called_once()
            atomic_json(changes.change_path(), {
                'interrupted': {'paths': ['nn/b'], 'pid': os.getpid(), 'started': 0},
            })
            health.inspect_health()
            self.assertEqual(collect.call_args.kwargs['changed'], {'nn/b'})
            self.assertEqual(changes.read_changes(changes.change_path()), {})

    def test_save_wait_rechecks_order_before_starting_downstream(self):
        original = UpdateGraph({'b': {'a': []}, 'a': {}, 'c': {'a': []}},
                               builds={'a': '1', 'b': '2', 'c': '3'}, revision='old')
        revised = UpdateGraph({'b': {'c': []}, 'a': {}, 'c': {'a': []}}, builds=original.builds, revision='new')
        waiting = {'b', 'c'}

        def finish(_graph, name):
            self.assertEqual(name, 'b')
            waiting.clear()

        with patch.object(health, 'inspect_health', side_effect=[original, revised, revised]):
            selected = list(health.ordered_models(['b', 'c'], original, lambda _, name: name in waiting,
                                                  finish_upstreams=finish))
        self.assertEqual([name for _, name, _ in selected], ['c', 'b'])

    def test_automatic_resume_continues_factors_if_graph_is_unavailable(self):
        from types import SimpleNamespace
        from src.res.model.training.trainer import ModelTrainer

        factor = SimpleNamespace(base=self.root / 'factor', full_name='factor')
        with (patch.object(health, 'inspect_health', side_effect=AutomaticUpdateWaiting('invalid graph')),
              patch.object(ModelTrainer, 'resumable_models') as models,
              patch.object(ModelTrainer, 'resumable_factors', return_value=[factor]),
              patch.object(ModelTrainer, 'GO') as run, patch('src.proj.Proj.exit_files.ban')):
            ModelTrainer.resume_testing(automatic=True, test_plot=False)
        models.assert_not_called()
        run.assert_called_once()
        self.assertIs(run.call_args.kwargs['base_path'], factor)

    def test_daily_seven_factors_and_three_models_do_not_rebuild_a_cached_graph(self):
        from types import SimpleNamespace
        from src.res.model.training import trainer
        from src.ops.scheduling import training_context

        names = ['daily_a', 'daily_b', 'daily_c']
        factors = [SimpleNamespace(full_name=f'factor_{i}', base=self.root / f'factor_{i}') for i in range(7)]
        models = {name: SimpleNamespace(full_name=name, base=self.root / name) for name in names}
        for model in models.values():
            model.base.mkdir()
        observation = {'entries': {name: {'name': name, 'build': '', 'references': [],
                                           'root': True, 'unreadable': False} for name in names}, 'aliases': {}}
        with patch.object(snapshots, 'collect_dependencies', return_value=observation) as collect:
            snapshots.load_graph(self.path)
            collect.reset_mock()
            with (patch.object(training_context, 'ModelPath', side_effect=models.__getitem__),
                  patch.object(trainer.ModelTrainer, 'resumable_models', return_value=list(models.values())),
                  patch.object(trainer.ModelTrainer, 'resumable_factors', return_value=factors),
                  patch.object(trainer.ModelTrainer, 'GO') as run, patch('src.proj.Proj.exit_files.ban')):
                trainer.ModelTrainer.resume_testing(automatic=True, test_plot=False)
            collect.assert_not_called()
            self.assertEqual([call.kwargs['base_path'].full_name for call in run.call_args_list],
                             [item.full_name for item in factors] + names)

    def test_missing_reference_is_resolved_and_ambiguous_build_is_not(self):
        data = records()
        data['entries']['a']['references'] = [['build', 'two', 'hidden@b']]
        self.assertEqual(resolve_dependencies(data).edges['a'], {'b': ['hidden@b']})
        data['entries']['other'] = data['entries']['b'] | {'name': 'other'}
        self.assertEqual(resolve_dependencies(data).edges['a'], {})

    def test_only_unstarted_models_are_reordered(self):
        initial = UpdateGraph({'a': {}, 'b': {}, 'c': {}}, builds={'a': '1', 'b': '2', 'c': '3'}, revision='old')
        edited = UpdateGraph({'a': {}, 'b': {'c': ['model_pred@c']}, 'c': {}},
                             builds=initial.builds, revision='new')
        with patch.object(health, 'inspect_health', side_effect=[initial, edited, edited]):
            work = list(health.ordered_models(['a', 'b', 'c'], initial))
        self.assertEqual([name for _, name, _ in work], ['a', 'c', 'b'])

    def test_pending_save_allows_independent_model_first(self):
        graph = UpdateGraph({'up': {}, 'down': {'up': ['model_pred@up']}, 'free': {'other': []}, 'other': {}},
                            builds={'up': '1', 'down': '2', 'free': '3', 'other': '4'}, revision='revision')
        with patch.object(health, 'inspect_health', return_value=graph):
            work = list(health.ordered_models(['down', 'free'], graph, lambda _, name: name == 'down'))
        self.assertEqual([name for _, name, _ in work], ['free', 'down'])


def plan(name: str, gap: int = 0, *, waiting: bool = False) -> ModelUpdate:
    return {'model': name, 'build': name, 'production': False, 'target': 20261211,
            'limiting_dates': {}, 'ready_through': 20261211, 'missing_nodes': [],
            'missing_tests': list(range(gap)), 'pending_metrics': [],
            'gap_sessions': gap, 'reason': 'due' if gap else 'current', 'recheck_data': waiting}


class CandidateReuseTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.clock = self.enterContext(patch.object(candidates, 'time', return_value=10000))
        self.enterContext(patch.object(candidates, 'model_update_session', return_value=20261211))
        self.enterContext(patch.object(candidates.CALENDAR, 'updated', return_value=20261211))

    def checks(self, generation: str = 'first'):
        store = RunStore(self.root / 'runs.sqlite')
        return candidates.CandidateChecks(store, generation, store.owned('idle_worklist'))

    def test_hot_empty_inventory_and_hourly_data_recheck(self):
        scan = Mock(return_value=[plan('a', waiting=True), plan('b')])
        self.checks().checks(scan)
        scan.assert_called_once_with(None, automatic=True)
        self.clock.return_value += 3599
        self.assertEqual(self.checks().checks(scan)[1], [])
        self.clock.return_value += 7200
        scan.return_value = [plan('a', 6)]
        self.assertEqual(self.checks().checks(scan)[1][0]['gap_sessions'], 6)
        scan.assert_called_with(['a'], automatic=True)
        self.assertEqual(self.checks().checks(scan)[1], [])
        self.assertEqual(scan.call_count, 2)
        self.checks('structural change').checks(scan)
        scan.assert_called_with(None, automatic=True)

    def test_terminal_event_rechecks_partial_advancement_once(self):
        scan = Mock(return_value=[plan('a', 12), plan('b')])
        self.checks().checks(scan)
        store = RunStore(self.root / 'runs.sqlite')
        store.put({'id': 'run', 'owner': 'idle_worklist', 'task': 'a', 'phase': 'complete',
                   'task_kind': 'non_production_model_update', 'finished_at': 10010})
        scan.return_value = [plan('a', 8)]
        self.assertEqual(self.checks().checks(scan)[1], [plan('a', 8)])
        scan.assert_called_with(['a'], automatic=True)
        self.assertEqual(self.checks().checks(scan)[1], [])
        self.assertEqual(scan.call_count, 2)
