"""Regression tests for non-production update mail and historical labels."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from src.api.task_monitor.model_update_history import mail_classification
from src.ops.scheduling import model_update_notifications as notice
from src.ops.scheduling.run_notifications import deliver_timeout_events
from src.ops.scheduling.run_store import RunStore
from src.shared.model_update_activity import MODEL_UPDATE


class ModelUpdateNotificationsTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.store = RunStore(Path(folder) / 'runs.sqlite')

    def run_record(self, number, *, model=None, work=None, phase='complete', finished=100.0):
        build = model or f'build-{number}'
        return {'id': f'run-{number}', 'owner': 'idle_worklist', 'task_kind': MODEL_UPDATE,
                'task': build, 'phase': phase, 'finished_at': finished, 'pid': 1, 'started_at': 50,
                'model_plan': {'build': build, 'model': build}, 'model_update_work_id': work or f'work-{number}'}

    def done(self, run):
        notice.finish(self.store, run, {'script_outcome': 'success'}, 'finished')

    def send(self):
        sender = Mock(return_value=True)
        self.assertTrue(deliver_timeout_events(sender, self.store))
        return sender.call_args_list

    def test_full_batches_have_only_model_rows_and_tail_is_drained(self):
        with patch.object(notice.time, 'time', return_value=100):
            for index in range(23):
                run = self.run_record(index)
                self.assertFalse(self.store.event(run, 'started', 'started'))
                self.done(run)
                self.done(run)
            first = self.send()
            self.assertEqual([len(call.args[1].splitlines()) for call in first], [10, 10])
            self.assertTrue(all('fit 0　test 0' in call.args[1] for call in first))
            notice.scan_finished(self.store)
            tail = self.send()
            self.assertEqual([len(call.args[1].splitlines()) for call in tail], [3])
            self.assertFalse(self.send())

    def test_active_prevents_drain_and_age_is_persisted_across_restart(self):
        self.done(self.run_record(1))
        self.store.put(self.run_record(2, phase='running'))
        with patch.object(notice.time, 'time', return_value=86499):
            notice.scan_finished(self.store)
            self.assertFalse(self.send())
        self.store = RunStore(self.store.path)
        with patch.object(notice.time, 'time', return_value=86500):
            failed = Mock(return_value=False)
            self.assertFalse(deliver_timeout_events(failed, self.store))
            recovered, = self.send()
            self.assertEqual(recovered.kwargs['delivery_id'], failed.call_args.kwargs['delivery_id'])
            self.assertEqual(recovered.args, failed.call_args.args)

    def test_receipts_survive_maintenance_continuation_and_deduplicate(self):
        original = self.run_record(1, phase='deferred')
        resumed = self.run_record(2, model='build-1', work=original['model_update_work_id'])
        resumed.update(task_kind='maintenance_resume', training_priority='non_production')
        with patch('src.proj.Save.async_wait_all') as writes:
            with notice.collect(self.store, original):
                notice.completed_node('fit', 20261201, 0)
            notice.finish(self.store, original, {'script_outcome': 'maintenance_paused'}, 'paused')
            with notice.collect(self.store, resumed):
                notice.completed_node('fit', 20261201, 0)
                writes.side_effect = OSError('write failed')
                with self.assertRaises(OSError):
                    notice.completed_node('test', 20261202, 0)
                writes.side_effect = None
                notice.completed_node('test', 20261203, 0)
        self.done(resumed)
        mail, = self.send()
        self.assertEqual(mail.args[1], 'build-1　fit 1　test 1')

    def test_same_model_fault_only_once_until_recovery(self):
        for index, model, error in [(1, 'A', 'bad batch'), (2, 'A', 'bad batch'),
                                    (3, 'B', 'bad batch'), (4, 'A', 'bad checkpoint')]:
            run = self.run_record(index, model=model, phase='error')
            notice.finish(self.store, run, {'script_outcome': 'error', 'error': error}, 'failed')
        self.assertEqual(len(self.send()), 3)
        self.done(self.run_record(5, model='A'))
        notice.finish(self.store, self.run_record(6, model='A', phase='error'),
                      {'script_outcome': 'error', 'error': 'bad batch'}, 'failed')
        errors = [call for call in self.send() if call.kwargs['archive_metadata']['status'] == 'error']
        self.assertEqual(len(errors), 1)

    def test_checkpoint_fault_reopens_only_after_repair(self):
        plan = {'model': 'nn@astgnn@test', 'build': 'old',
                'input_issues': [{'code': 'incomplete_checkpoint', 'detail': 'missing weights'}]}
        for _ in range(2):
            notice.record_input_issues(self.store, plan)
        message, = self.send()
        self.assertIn('Stage: resume checkpoint', message.args[1])
        notice.record_input_issues(self.store, plan | {'input_issues': [{'code': 'missing_source'}]})
        self.assertEqual(len(self.send()), 1)
        notice.resolve_inputs(self.store, ['old'])
        notice.record_input_issues(self.store, plan)
        self.assertEqual(len(self.send()), 0)
        notice.resolve_inputs(self.store, ['old'], verified_checkpoints=('old',))
        notice.record_input_issues(self.store, plan)
        self.assertEqual(len(self.send()), 1)

    def test_history_requires_host_and_run_identity(self):
        run = 'a' * 32
        tasks = {('server', 'managed:scheduler:' + run): 'error'}
        metadata = {'host': 'server', 'task': 'script_mail', 'notification_id': f'watchdog-event:{run}:finished'}
        self.assertEqual(mail_classification('server', metadata, tasks),
                         {'mail_type': MODEL_UPDATE, 'status': 'error'})
        self.assertFalse(mail_classification('desktop', metadata, tasks))
        self.assertFalse(mail_classification('server', metadata, {}))

    def test_short_test_eligibility_cancels_queued_work_and_old_continuation(self):
        import json

        from src.ops.scheduling import idle_worklist, training_maintenance
        from src.proj import PATH
        from src.res.model.workflow import model_update

        root = self.store.path.parent.resolve()
        model = 'st@nn@gru@sample'
        queue = self.run_record(1, model=model, phase='queued')
        self.store.put(queue)
        ticket_id = 'a' * 32
        folder = root / 'maintenance-resumes'
        folder.mkdir()
        (folder / f'{ticket_id}.json').write_text(json.dumps(
            {'id': ticket_id, 'ready': True, 'entry': 'model_update',
             'training_priority': 'non_production', 'managed_parent': None,
             'model_path': str(root / 'st/nn@gru@sample')}))
        with (patch.object(PATH, 'model', root), patch.object(PATH, 'model_st', root / 'st'),
              patch.object(training_maintenance, 'runtime_dir', return_value=root)):
            with (patch.object(model_update.Const, 'Model', Mock(non_production_updates={'include_short_test': True})),
                  patch.object(model_update, 'read_properties', side_effect=OSError('temporary read error'))):
                idle_worklist._defer_retired_requests(self.store)
                self.assertEqual(self.store.get(queue['id'])['phase'], 'deferred')
                self.assertTrue(self.store.get(queue['id'])['finished_at'])
                self.assertEqual(list(training_maintenance.candidates(self.store)), [])
                self.assertFalse(self.store.get(ticket_id))
            self.store.put(queue)
            self.assertFalse(model_update.automatic_model_eligible(model_update.ModelPath(model)))
            idle_worklist._defer_retired_requests(self.store)
            self.assertEqual(self.store.get(queue['id'])['phase'], 'cancelled')
            self.assertEqual(list(training_maintenance.candidates(self.store)), [])
            self.assertEqual(self.store.get(ticket_id)['phase'], 'cancelled')
            with patch.object(model_update.Const, 'Model', Mock(non_production_updates={'include_short_test': True})):
                from src.shared.model_provenance import write_properties
                from src.shared.model_provenance import metadata_path
                path = metadata_path(model_update.ModelPath(model).base, 'property.jsonl')
                self.assertFalse(model_update.automatic_model_eligible(model_update.ModelPath(model)))
                write_properties(path, {'initial_training': {'kind': 'initial_training', 'status': 'success',
                                                            'operation': 'train', 'resumed': False}})
                self.assertTrue(model_update.automatic_model_eligible(model_update.ModelPath(model)))
                self.assertEqual(list(training_maintenance.candidates(self.store)), [])

    def test_scan_does_not_clear_unverified_execution_failure(self):
        run = self.run_record(2, phase='deferred')
        issue = {'code': 'checkpoint_coverage', 'input_index': 1, 'reference': 'upstream'}
        notice.finish(self.store, run, {'input_issues': [issue]}, 'blocked')
        notice.resolve_inputs(self.store, [run['task']])
        second = dict(run, id='another-run')
        notice.finish(self.store, second, {'input_issues': [issue]}, 'blocked')
        self.assertEqual(len(self.send()), 1)

    def test_cycle_order_and_daily_warnings_use_one_delivery_id(self):
        from datetime import datetime, timezone
        from src.api.pkgs.notification import NotificationAPI
        from src.res.model.workflow.model_update_graph import UpdateGraph

        graph = UpdateGraph({'a': {'b': ['hidden@b']}, 'b': {'c': ['model_pred@c']},
                             'c': {'a': ['hidden@a']}, 'unrelated': {}})
        cycle = graph.cycle()
        self.assertEqual(set(cycle), {'a', 'b', 'c'})
        self.assertTrue(all(upstream in graph.edges[downstream]
                            for upstream, downstream in zip(cycle, cycle[1:])))
        del graph.edges['c']['a']
        self.assertFalse(graph.cycle())
        self.assertEqual(graph.waiting_for('a', {'b', 'c'}), {'b', 'c'})
        self.assertEqual(graph.order(['a', 'b', 'c', 'unrelated']), ['c', 'unrelated', 'b', 'a'])
        health = dict(cycle=[], drift=[dict(model='a', build='a-build', changes=[dict(node='0:20261210:best')])])
        with (patch('src.ops.scheduling.model_update_notifications.datetime') as clock,
              patch('src.proj.util.web.emailer.Email.enqueue_once', return_value=True) as send):
            clock.now.side_effect = [datetime(2026, 12, 11, tzinfo=timezone.utc)] * 2 + [
                datetime(2026, 12, 12, tzinfo=timezone.utc)]
            for _ in range(3):
                NotificationAPI.model_update_warnings(health, host='server', timezone='UTC')
            ids = [call.kwargs['delivery_id'] for call in send.call_args_list]
        self.assertEqual(ids[:2], ['model-update-health:server:2026-12-11'] * 2)
        self.assertEqual(ids[-1], 'model-update-health:server:2026-12-12')
