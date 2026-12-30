"""Task Center HTTP and browser regressions with isolated task and log fixtures."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
import unittest
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

from src.api.task_monitor.actions import KillResult, KillTarget
from src.ops.tasks import business_schedule
from src.api.task_monitor.core import TaskMonitorRepository, TaskPage, WatchdogHealth
from src.ops.tasks.snapshots import TaskSnapshot
from src.api.task_monitor.launch import create_server
from src.ops.tasks.remote_transport import Publisher
from src.ops.tasks.log_handoff import task_key
from src.api.task_monitor.web_api import TaskCenter
from tests.task_monitor.test_core import _create_database

if os.environ.get('LEARNDL_TEST_BROWSER'):
    from playwright.sync_api import expect, sync_playwright


class DashboardTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.log = self.root / 'run.log'
        self.log.write_text('<span style="color: red">Running output</span>\n')
        self.report = self.root / 'report.html'
        self.report.write_text('<h1>Report fixture</h1><script>window.reportRan = true</script>')
        self.running = self.snapshot('run', 'running', self.log)
        self.finished = self.snapshot('old', 'complete', self.report)
        repo = Mock()
        repo.runtime_dir = self.root / 'runtime'
        repo.scheduled_attempts.return_value = ()
        repo.get_task.side_effect = {'run': self.running, 'old': self.finished}.get
        repo.list_tasks.side_effect = lambda **params: TaskPage(
            (self.running,) if params['statuses'] == {'running'} else (self.finished,) if params['statuses'] else (),
            int(bool(params['statuses'])), None, params['statuses'] == {'running'})
        repo.status_counts.return_value = {'complete': 1, 'error': 0, 'killed': 0}
        repo.watchdog_health.return_value = WatchdogHealth(None, False, {'disabled': True})
        self.repository = repo
        self.center = TaskCenter(repo, self.root / 'shared', local_host='test local')
        self.publisher = Publisher(self.root / 'shared', self.root / 'private', 'test server')
        self.remote_log = self.root / 'remote.log'
        self.remote_log.write_bytes(b'earlier remote log\n' + b'partial line\n' * 5500 +
                               b'<span style="color: red">Remote output</span>\n')
        self.remote_task = dict(task_id='run', script='remote.py', status='running', start_time=time.time(),
                                log=str(self.remote_log))
        self.publisher.tick([self.remote_task])
        self.host = self.publisher.shared.name
        server = create_server(0, center=self.center)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.base = f'http://127.0.0.1:{server.server_port}'
        with urlopen(self.base) as response:
            token = re.search('name="task-token" content="([^"]+)"', response.read().decode())
            assert token is not None
            self.token = token[1]

    @staticmethod
    def snapshot(task_id, status, path):
        now = time.time()
        return TaskSnapshot(task_id=task_id, script=task_id + '.py', cmd='python ' + task_id + '.py',
                            status=status, create_time=now, start_time=now, end_time=now if status == 'complete' else None,
                            source='test', pid=123, exit_code=None, exit_message=None, exit_error=None, exit_files=(path,))

    def request(self, path, *, query=None, body=None, token=True, origin=None):
        headers = {'Authorization': 'Bearer ' + self.token} if token else {}
        if origin is not None or body is not None:
            headers['Origin'] = origin or self.base
        url = self.base + path + ('?' + urlencode(query) if query else '')
        data = json.dumps(body).encode() if body is not None else None
        with urlopen(Request(url, data=data, headers=headers)) as response:
            return response.read()

    def get_json(self, path, **kwargs):
        return json.loads(self.request(path, **kwargs))

    def test_all_deep_links_and_health(self):
        self.assertEqual(self.get_json('/health', token=False)['service'], 'tasks')
        for path in ['/', '/remote', '/finished']:
            page = self.request(path, token=False)
            self.assertIn(b'<script type="module" src="/dashboard.js">', page)
            self.assertIn(b'sandbox=""', page)
        with self.assertRaises(HTTPError) as missing:
            self.request('/api/running', token=False)
        self.assertEqual(missing.exception.code, 403)

    def test_business_schedule_uses_selected_host_and_preserves_older_maintenance_payload(self):
        from src.shared.file_ops import atomic_json

        atomic_json(self.publisher.shared / business_schedule.FILENAME, {
            'sampled_at': time.time(), 'services': {'production_model_update': {'enabled': True, 'status': 'idle'}},
        })
        atomic_json(self.publisher.shared / 'data-maintenance.json', {'nightly_maintenance': {'status': 'waiting'}})
        packet = self.get_json('/api/running', query={'view': 'combined', 'computer': self.host})
        self.assertEqual([row['name'] for row in packet['business_schedule']], ['test server'])
        self.assertIn('production_model_update', packet['business_schedule'][0]['services'])
        self.assertEqual(packet['data_maintenance'][0]['channels']['nightly_maintenance']['status'], 'waiting')
        local = self.get_json('/api/running', query={'view': 'combined', 'computer': 'local'})
        self.assertEqual(local['business_schedule'], [])

    @unittest.skipUnless(os.environ.get('LEARNDL_TEST_BROWSER'), 'set LEARNDL_TEST_BROWSER to run Chrome verification')
    def test_browser_business_schedule_can_fold_and_show_training_details(self):
        from src.ops.tasks.patch_progress import FILENAME
        from src.shared.file_ops import atomic_json

        now = time.time()
        atomic_json(self.publisher.shared / business_schedule.FILENAME, {
            'sampled_at': now, 'services': {
                name: {'enabled': True, 'status': 'idle', 'next_at': now + 3600, 'last_completed_at': now - 120}
                for name in ('daily_update', 'weekly_update', 'production_model_update', 'nightly_maintenance')
            } | {
                'continuous_maintenance': {'enabled': True, 'status': 'waiting', 'interval_seconds': 60},
                'idle_worklist': {'enabled': True, 'status': 'waiting', 'last_completed_at': now - 180,
                                  'last_training': {'schedule': 'gru_daily', 'model': 'nn@gru_daily'},
                                  'training': [{'schedule': 'astgnn_15m', 'phase': 'queued'}],
                                  'planned': ['gru_weekly']},
            },
        })
        atomic_json(self.publisher.shared / FILENAME, dict(
            host='test server', status='running', sampled_at=now, output_tail='Copied 3/8',
        ))
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ['LEARNDL_TEST_BROWSER'])
            page = browser.new_page(viewport={'width': 390, 'height': 844})
            page.goto(self.base + '/?lang=en')
            panel = page.locator('#data-maintenance')
            expect(panel.get_by_text('Production model update · Idle')).to_be_visible()
            expect(panel.get_by_text('Next scheduled trigger', exact=False)).to_have_count(4)
            expect(panel.get_by_text('Next start · Starts when eligible')).to_have_count(2)
            panel.get_by_text('Model training · Waiting').click()
            expect(panel.get_by_text('Last completed model · nn@gru_daily')).to_be_visible()
            expect(panel.get_by_text('astgnn_15m · Waiting')).to_be_visible()
            expect(panel.get_by_text('gru_weekly')).to_be_visible()
            panel.get_by_text('Watchdog business schedule', exact=True).click()
            expect(panel.get_by_text('gru_weekly')).to_be_hidden()
            panel.get_by_text('Watchdog business schedule', exact=True).click()
            expect(panel.get_by_text('gru_weekly')).to_be_visible()
            patch_output = page.locator('#patch-output')
            expect(patch_output.get_by_text('Copied 3/8')).to_be_visible()
            self.assertEqual(page.locator(
                'main > :is(#data-maintenance, #patch-output, #task-filters)'
            ).evaluate_all('panels => panels.map(panel => panel.id)'),
                ['data-maintenance', 'patch-output', 'task-filters'])
            page.get_by_role('link', name='Finished', exact=True).click()
            expect(page.locator('#counts')).to_contain_text('Complete 1')
            expect(panel).to_be_hidden()
            expect(patch_output).to_be_hidden()
            page.get_by_role('link', name='Running', exact=True).click()
            expect(panel).to_be_visible()
            expect(patch_output).to_be_visible()
            browser.close()

    @unittest.skipUnless(os.environ.get('LEARNDL_TEST_BROWSER'), 'set LEARNDL_TEST_BROWSER to run Chrome verification')
    def test_browser_isolated_scan_and_partial_worker_metrics(self):
        from src.shared.file_ops import atomic_json

        path = self.publisher.shared / 'data-maintenance.json'
        scan = dict(status='running', task='financial_history_replay', stage='pit_scan',
                    item='indicator/20250630/920469', checkpoint_count=194,
                    factor_replay={'isolated_checkpoints': 2424})
        work = dict(step='Financial PIT', done=433, total=454, unit='partitions', last_completed='')
        metrics = dict(workers=4, limit=4, coverage=1., throughput=0., peak_bytes=2**30)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ['LEARNDL_TEST_BROWSER'])
            page = browser.new_page()
            panel = page.locator('#data-maintenance')
            for record in (scan, dict(scan, work_progress=work),
                           dict(scan, factor_replay={'workers': 4, 'limit': 4})):
                atomic_json(path, {'continuous_maintenance': record})
                page.goto(self.base + '/?lang=en')
                expect(panel).to_contain_text('indicator/20250630/920469')
                expect(page.locator('#error')).to_be_hidden()
                expect(panel).not_to_contain_text('Compute workers')
                expect(panel).not_to_contain_text('NaN')
                if 'work_progress' in record:
                    expect(panel).to_contain_text('Financial PIT · 433/454 partitions')
                    expect(panel.get_by_role('progressbar')).to_have_attribute('value', '433')
            atomic_json(path, {'continuous_maintenance': dict(scan, stage='values', factor_replay=metrics)})
            page.goto(self.base + '/?lang=en')
            expect(panel).to_contain_text('Compute workers 4/4')
            expect(panel).to_contain_text('0.0 factor dates/s')
            expect(page.locator('#error')).to_be_hidden()
            browser.close()

    @unittest.skipUnless(os.environ.get('LEARNDL_TEST_BROWSER'), 'set LEARNDL_TEST_BROWSER to run Chrome verification')
    def test_browser_displays_idle_and_parked_data_maintenance(self):
        from src.shared.file_ops import atomic_json

        atomic_json(self.repository.runtime_dir / 'scheduling/data-maintenance/nightly_maintenance.json',
                    {'status': 'idle', 'completed': 1, 'total': 1})
        atomic_json(self.publisher.shared / 'data-maintenance.json',
                    {'continuous_maintenance': {'status': 'waiting', 'task': 'fund_holding_repair',
                                                'stage': 'values', 'reason': 'weekly_update',
                                                'checkpoint_count': 42,
                                                'factor_replay': {
                                                    'workers': 2, 'limit': 4, 'coverage': .75, 'throughput': 1.5,
                                                    'peak_bytes': 2 ** 30, 'remaining_seconds': 120,
                                                    'ranges': [{'first': 20261202, 'last': 20261204, 'date': 20261203,
                                                                'remaining_seconds': 60}]},
                                                'factor_replay_activity': {
                                                    'workers': [{'pid': 123, 'phase': 'calculating',
                                                                 'factor': 'holding', 'date': 20261203}],
                                                    'events': [{'pid': 123, 'level': 'warning',
                                                                'message': '<script>worker warning</script>'}]},
                                                'work_progress': {'step': 'factor_values', 'done': 12, 'total': 20,
                                                                  'unit': 'factor_dates', 'last_completed': 'holding/20261202'},
                                                'notices': [{'id': 'stage-a', 'status': 'stage complete',
                                                             'delivery': 'sent', 'detail': 'Values verified',
                                                             'log': '<script>sealed output</script>'}]}})
        packet = self.get_json('/api/running', query={'view': 'combined'})
        self.assertEqual(len(packet['data_maintenance']), 2)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ['LEARNDL_TEST_BROWSER'])
            page = browser.new_page()
            page.goto(self.base + '/?lang=en')
            status = page.locator('#data-maintenance')
            expect(status).to_contain_text('Nightly maintenance · Idle')
            expect(status).to_contain_text('Continuous maintenance · Waiting')
            expect(status).to_contain_text('fund_holding_repair · values · weekly_update')
            meter = status.get_by_role('progressbar', name='Checkpoint progress · Factor values · 12/20 factor dates')
            expect(meter).to_have_attribute('value', '12')
            expect(meter).to_have_attribute('max', '20')
            expect(status).to_contain_text('Last verified item · holding/20261202')
            expect(status).to_contain_text('Checkpoints this run · 42')
            expect(status).to_contain_text('Compute workers 2/4')
            expect(status).to_contain_text('Timing coverage 75%')
            expect(status).to_contain_text('PID 123 · Calculating · holding/20261203')
            status.get_by_text('Recent worker warnings and errors · 1', exact=True).click()
            expect(status).to_contain_text('<script>worker warning</script>')
            expect(status.locator('script')).to_have_count(0)
            status.get_by_text('Recent notices and logs', exact=True).click()
            status.get_by_text('stage complete · sent', exact=True).click()
            expect(status.get_by_text('<script>sealed output</script>')).to_be_visible()
            browser.close()

    def test_local_running_output_and_finished_filters(self):
        self.assertEqual(self.get_json('/api/running')['tasks'][0]['task_id'], 'run')
        query = {'task': 'run', 'style': 'colored'}
        self.assertIn('<span style="color: red">', self.get_json('/api/output', query=query)['content'])
        query['style'] = 'text'
        self.assertEqual(self.get_json('/api/output', query=query)['content'], 'Running output')
        self.assertEqual(self.get_json('/api/finished')['tasks'][0]['task_id'], 'old')
        self.assertEqual(self.get_json('/api/finished', query={'statuses': ''})['tasks'], [])
        with self.assertRaises(HTTPError) as invalid:
            self.get_json('/api/finished', query={'ended_from': 20, 'ended_before': 10})
        self.assertEqual(invalid.exception.code, 400)

    def test_combined_lists_deduplicate_before_status_filter_and_page_equal_keys(self):
        now = time.time()
        start = now - 8 * 86400
        db = self.root / 'tasks.sqlite'
        _create_database(db, [
            (name, name + '.py', '', start, 'complete', 'script', None, start, now, 0, None, None)
            for name in ('run', 'long', 'older')
        ])
        self.center.repository = TaskMonitorRepository(db, self.root / 'runtime')
        own = Publisher(self.root / 'shared', self.root / 'publisher-local', 'test local')
        own.tick([dict(self.remote_task, start_time=start)])
        self.publisher.tick([dict(self.remote_task, script='run.py', start_time=start)])

        query = {'view': 'combined'}
        running = self.get_json('/api/running', query=query)
        self.assertEqual([(row['host_id'], row['task_id']) for row in running['tasks']], [(self.host, 'run')])
        self.assertEqual([row['name'] for row in running['servers']], ['test server'])
        local = self.get_json('/api/finished', query=dict(query, computer='local', script='LONG.PY'))
        self.assertEqual([(row['computer'], row['task_id']) for row in local['tasks']], [('test local', 'long')])

        self.publisher.tick([dict(self.remote_task, script='run.py', start_time=start,
                                  status='complete', end_time=now)])
        with patch('src.api.task_monitor.web_api.PAGE_SIZE', 1):
            seen = []
            for _ in range(4):
                page = self.get_json('/api/finished', query=query)
                self.assertEqual(page['total'], 4)
                self.assertEqual(page['counts']['complete'], 4)
                row, = page['tasks']
                seen.append((row['task_id'], row['host_id']))
                if page['next_cursor'] is None:
                    break
                query.update(zip(('cursor_time', 'cursor_id', 'cursor_host'), page['next_cursor']))
        self.assertEqual(seen, [('run', 'local'), ('run', self.host), ('older', 'local'), ('long', 'local')])
        self.assertIsNone(page['next_cursor'])

    def test_training_titles_resolve_before_filtering_and_survive_expiry(self):
        from src.api.task_monitor.training_titles import TrainingTitles

        now = time.time()
        attempts = []
        for index in range(6):
            start = now - 60 + index * 3
            script = ('2_schedule_model.py', '7_schedule_model.py', 'schedule_model.py')[index % 3]
            task_id = f'4_train/{script}@{int(start)}'
            log = self.root / f'attempt-{index}.md'
            log.write_text(f' --&gt; Model Name : astgnn_15m\n --&gt; Resuming : {index in {1, 2, 4}}\n')
            attempts.append(dict(task_id=task_id, script=script, log=str(log),
                                 start_time=start, end_time=start + 1,
                                 status='paused' if index < 4 else 'complete'))
        # A fresh run also paused, so the later resume has two possible predecessors.
        self.publisher.tick(attempts)
        query = dict(view='combined', computer=self.host, script='astgnn_15m')
        page = self.get_json('/api/finished', query=query)
        titles = {row['task_id']: row['display_name'] for row in page['tasks']}
        self.assertEqual([titles[row['task_id']] for row in attempts],
                         ['astgnn_15m - 1', 'astgnn_15m - 2', 'astgnn_15m',
                          'astgnn_15m', 'astgnn_15m', 'astgnn_15m'])
        page = self.get_json('/api/finished', query=dict(query, started_from=attempts[1]['start_time'],
                                                         started_before=attempts[2]['start_time']))
        self.assertIn('astgnn_15m - 2', [row['display_name'] for row in page['tasks']])
        self.publisher.tick([], now=now + 8 * 86400)
        self.center.training = TrainingTitles(self.center.training.path)
        self.assertEqual(self.center.training.titles('test server')[attempts[1]['task_id']], 'astgnn_15m - 2')

    def test_local_training_titles_accept_number_changes_and_reject_similar_names(self):
        db = self.root / 'attempts.sqlite'
        end = time.time()
        names = ['4_train/2_schedule_model.py', r'4_train\17_schedule_model.py', 'schedule_model.py',
                 '.7_schedule_model.py', '7_schedule_model_extra.py']
        _create_database(db, [(str(i), name, '', end - 1, 'complete', 'script', None, end - 1, end, 0, None, None)
                              for i, name in enumerate(names)])
        log = self.root / 'attempt.md'
        log.write_text('Model Name : example_model\nResuming : False\n')
        with sqlite3.connect(db) as connection:
            connection.executemany('INSERT INTO task_exit_files(task_id, file_path) VALUES (?, ?)',
                                   [(str(i), str(log)) for i in range(len(names))])
        self.center.repository = TaskMonitorRepository(db, self.root / 'runtime')
        query = dict(view='combined', computer='local', script='example_model')
        page = self.get_json('/api/finished', query=query)
        self.assertEqual({row['task_id']: row['display_name'] for row in page['tasks']},
                         {str(i): 'example_model' for i in range(3)})

    def test_production_batch_titles_use_local_logs_and_synced_script_parts(self):
        end = time.time()
        script = '1_autorun/6_production_model_update.py'
        db = self.root / 'production.sqlite'
        _create_database(db, [
            ('local-update', script, '', end - 2, 'complete', 'script', None, end - 2, end, 0, None, None),
            ('no-model', script, '', end - 1, 'skipped', 'script', None, end - 1, end, 0, None, None),
        ])
        log = self.root / 'production.md'
        log.write_text('log entry\n' * 4000 + 'Updated models: nn@gru@local_model\n', encoding='utf-8')
        with sqlite3.connect(db) as connection:
            connection.execute('INSERT INTO task_exit_files(task_id, file_path) VALUES (?, ?)', ('local-update', str(log)))
        self.center.repository = TaskMonitorRepository(db, self.root / 'runtime')
        self.remote_log.write_text('Acquired training lock after 0.0s. Due models: nn@gru@remote_a, nn@gru@remote_b\n'
                                   'Model Name : remote_a\nModel Name : remote_b\n', encoding='utf-8')
        child = dict(self.remote_task, script=script, start_time=end - 2, status='complete', end_time=end)
        parent_id = 'managed:scheduler:production'
        parent = dict(child, task_id=parent_id, script='production_model_update',
                      linked_ids=[child['task_id']], log=None)
        self.publisher.tick([child, parent])
        query = dict(view='combined', keywords=json.dumps(['production_model_update']))
        page = self.get_json('/api/finished', query=query)
        self.assertEqual(page['categories'], [3, 0])
        self.assertEqual({row['task_id']: row['display_name'] for row in page['tasks']}, {
            'local-update': 'nn@gru@local_model', parent_id: 'nn@gru@remote_a, nn@gru@remote_b', 'no-model': None,
        })
        page = self.get_json('/api/finished', query=dict(query, script='remote_b'))
        self.assertEqual([row['task_id'] for row in page['tasks']], [parent_id])

    def test_category_latest_merges_filtered_local_and_remote_completion_times(self):
        now = time.time()
        db = self.root / 'latest.sqlite'
        _create_database(db, [
            (str(i), script, '', now - 90, 'complete', 'script', None, now - 90, now - age, 0, None, None)
            for i, (script, age) in enumerate([('alpha.py', 60), ('weekly.py', 30), ('alpha.py', 40), ('misc.py', 70)])
        ])
        self.center.repository = TaskMonitorRepository(db, self.root / 'runtime')
        self.publisher.tick([dict(self.remote_task, script='alpha.py', start_time=now - 100,
                                  status='complete', end_time=now - 10)])
        query = dict(view='combined', keywords=json.dumps(['weekly', 'alpha']), category_order='[1,0,2]',
                     category_recent='1')
        with patch('src.api.task_monitor.web_api.PAGE_SIZE', 1):
            page = self.get_json('/api/finished', query=query)
            self.assertEqual(page['category_order'], [1, 0, 2])
            self.assertEqual(page['active_category'], 1)
            self.assertEqual(page['tasks'][0]['host_id'], self.host)
            docked = self.get_json('/api/finished', query=dict(query, category=0))
            self.assertEqual(docked['category_order'], [1, 0, 2])
            self.assertEqual(docked['active_category'], 0)
            local = self.get_json('/api/finished', query=dict(query, computer='local'))
            self.assertEqual(local['category_order'], [0, 1, 2])
            self.assertEqual(local['active_category'], 0)
            custom = self.get_json('/api/finished', query=dict(query, category_recent='0', category_order='[2,1,0]'))
            self.assertEqual(custom['active_category'], 2)

    def test_category_counts_and_pagination_cover_all_filtered_tasks(self):
        end = time.time()
        db = self.root / 'categories.sqlite'
        _create_database(db, [
            (str(index), script, '', end - 1, 'complete', 'script', None, end - 1, end, 0, None, None)
            for index, script in enumerate(['daily_update.py'] * 51 + ['weekly_daily_update.py', 'misc.py'])
        ])
        self.center.repository = TaskMonitorRepository(db, self.root / 'runtime')
        query = dict(view='combined', keywords=json.dumps(['weekly', 'DAILY_UPDATE']))
        page = self.get_json('/api/finished', query=query)
        self.assertEqual(page['categories'], [1, 51, 1])
        self.assertEqual(page['active_category'], 0)
        self.assertEqual(page['tasks'][0]['script'], 'weekly_daily_update.py')
        page = self.get_json('/api/finished', query=dict(query, category=1))
        self.assertEqual(len(page['tasks']), 50)
        cursor = dict(zip(('cursor_time', 'cursor_id', 'cursor_host'), page['next_cursor']))
        second = self.get_json('/api/finished', query=dict(query, category=1, **cursor))
        self.assertEqual(len(second['tasks']), 1)
        self.assertNotIn(second['tasks'][0]['task_id'], {row['task_id'] for row in page['tasks']})
        self.assertEqual(second['categories'], [1, 51, 1])
        collapsed = self.get_json('/api/finished', query=dict(query, category=-1))
        self.assertEqual(collapsed['tasks'], [])
        self.assertEqual(collapsed['total'], 53)

    @unittest.skipUnless(os.environ.get('LEARNDL_TEST_BROWSER'), 'set LEARNDL_TEST_BROWSER to run Chrome verification')
    def test_browser_category_sort_modes_and_custom_order_persist(self):
        now = time.time()
        db = self.root / 'browser-order.sqlite'
        _create_database(db, [
            (str(index), script, '', now - 60, 'complete', 'script', None, now - 60, now - age, 0, None, None)
            for index, (script, age) in enumerate([('weekly_update.py', 15), ('daily_update.py', 25), ('misc.py', 5)])
        ])
        self.center.repository = TaskMonitorRepository(db, self.root / 'runtime')
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ['LEARNDL_TEST_BROWSER'])
            page = browser.new_page()
            page.add_init_script("""localStorage.setItem('learndl-tasks-category-keywords',
                '["weekly_update","daily_update"]')""")
            page.goto(self.base + '/finished?lang=en')
            page.locator('#settings > summary').click()
            sort = page.locator('#category-sort')
            expect(sort).to_be_hidden()
            page.locator('#list-view').select_option('category')
            headers = page.locator('.category-toggle span:first-child')
            expect(headers).to_have_text([re.compile(name) for name in ('daily_update', 'weekly_update', 'Other')])
            sort.select_option('latest')
            expect(headers).to_have_text([re.compile(name) for name in ('Other', 'weekly_update', 'daily_update')])
            sort.select_option('custom')
            page.locator('#custom-category-order').get_by_role('button', name='Move up Other').click()
            expect(headers).to_have_text([re.compile(name) for name in ('daily_update', 'Other', 'weekly_update')])
            page.reload()
            expect(headers).to_have_text([re.compile(name) for name in ('daily_update', 'Other', 'weekly_update')])
            page.locator('#settings > summary').click()
            expect(sort).to_have_value('custom')
            sort.select_option('default')
            expect(headers).to_have_text([re.compile(name) for name in ('daily_update', 'weekly_update', 'Other')])
            page.locator('#list-view').select_option('flat')
            expect(sort).to_be_hidden()
            browser.close()

    @unittest.skipUnless(os.environ.get('LEARNDL_TEST_BROWSER'), 'set LEARNDL_TEST_BROWSER to run Chrome verification')
    def test_browser_categories_keep_pages_and_share_settings(self):
        end = time.time()
        db = self.root / 'category-browser.sqlite'
        _create_database(db, [
            (str(index), script, '', end - 2, 'complete', 'script', None, end - 2, end, 0, None, None)
            for index, script in enumerate(['1_daily_update.py'] * 51 + ['weekly_update.py'])
        ])
        self.center.repository = TaskMonitorRepository(db, self.root / 'runtime')
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ['LEARNDL_TEST_BROWSER'])
            page = browser.new_page()
            page.goto(self.base + '/finished?lang=en')
            page.locator('#settings > summary').click()
            page.locator('#list-view').select_option('category')
            daily = page.locator('.category-toggle').filter(has_text='daily_update')
            weekly = page.locator('.category-toggle').filter(has_text='weekly_update')
            headers = page.locator('.category-toggle')
            expect(headers).to_have_count(2)
            expect(headers.filter(has_text='production_model_update')).to_have_count(0)
            expect(daily).to_have_attribute('aria-expanded', 'true')
            expect(page.locator('.card')).to_have_count(50)
            scroll = page.locator('.task-category:has(> [aria-expanded=true]) #cards')
            expect(scroll).to_have_css('overflow-y', 'auto')
            expect(page.locator('#category-list')).to_have_css('overflow-y', 'visible')
            header_offsets = """els => els.map(el => el.getBoundingClientRect().top -
                el.closest('#category-list').getBoundingClientRect().top)"""
            before = headers.evaluate_all(header_offsets)
            self.assertGreater(scroll.evaluate('(el) => { el.scrollTop = el.scrollHeight; return el.scrollTop; }'), 0)
            self.assertEqual(headers.evaluate_all(header_offsets), before)
            resize = page.locator('#task-list > #category-list + #task-list-height')
            resize.press('Home')
            resize.press('ArrowUp')
            minimum = scroll.evaluate('''el => {
                el.scrollTop = 0;
                return Math.ceil(el.children[2].getBoundingClientRect().bottom
                    - el.children[0].getBoundingClientRect().top);
            }''')
            expect(scroll).to_have_css('height', f'{minimum}px')
            expect(resize).to_have_attribute('aria-valuemin', str(minimum))
            resize.scroll_into_view_if_needed()
            handle = resize.bounding_box()
            last_header = headers.last.bounding_box()
            assert handle and last_header
            self.assertGreaterEqual(handle['y'], last_header['y'] + last_header['height'])
            x, y = handle['x'] + handle['width'] / 2, handle['y'] + handle['height'] / 2
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x, y + 24)
            page.mouse.up()
            expect(scroll).to_have_css('height', f'{minimum + 24}px')
            page.locator('#next-page').click()
            expect(page.locator('.card')).to_have_count(1)
            weekly.click()
            expect(daily).to_have_attribute('aria-expanded', 'false')
            expect(weekly).to_have_attribute('aria-expanded', 'true')
            daily.click()
            expect(page.locator('#page-info')).to_contain_text('2 · 51')
            daily.click()
            expect(page.locator('.card')).to_have_count(0)
            page.locator('#refresh-page').click()
            expect(page.locator('.category-toggle[aria-expanded=true]')).to_have_count(0)
            expect(headers).to_have_count(2)
            expect(page.locator('#finished-pagination')).to_be_hidden()
            page.locator('#task-filters > summary').click()
            search = page.locator('#script-filter')
            search.fill('daily')
            expect(headers).to_have_count(1)
            expect(weekly).to_have_count(0)
            search.fill('')
            expect(headers).to_have_count(2)
            expect(weekly).to_be_visible()

            page.locator('#settings > summary').click()
            page.locator('#category-settings summary').click()
            page.locator('#new-keyword').fill('1_daily')
            page.get_by_role('button', name='Add', exact=True).click()
            page.get_by_role('button', name='Remove daily_update', exact=True).click()
            expect(page.locator('.category-toggle').get_by_text('1_daily', exact=False)).to_be_visible()
            page.get_by_role('button', name='Remove 1_daily', exact=True).click()
            expect(headers.filter(has_text='Other')).to_contain_text('51')
            page.locator('nav a[href="/"]').click()
            page.locator('#settings > summary').click()
            expect(page.locator('#list-view')).to_have_value('category')
            page.locator('#category-settings summary').click()
            expect(page.get_by_role('button', name='Remove daily_update', exact=True)).to_have_count(0)
            browser.close()

    @unittest.skipUnless(os.environ.get('LEARNDL_TEST_BROWSER'), 'set LEARNDL_TEST_BROWSER to run Chrome verification')
    def test_browser_uses_english_category_keywords_and_adds_rl_to_saved_settings(self):
        now = time.time()
        db = self.root / 'rl-category.sqlite'
        _create_database(db, [
            (str(index), script, '', now - 2, 'complete', 'script', None, now - 2, now, 0, None, None)
            for index, script in enumerate([
                '.3_train_rl_experiment.py', '.4_resume_rl_experiment.py', 'non_production_model_update.py',
            ])
        ])
        self.center.repository = TaskMonitorRepository(db, self.root / 'runtime')
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ['LEARNDL_TEST_BROWSER'])
            page = browser.new_page()
            page.add_init_script("""
                if (!localStorage.getItem('learndl-tasks-category-keywords')) {
                    localStorage.setItem('learndl-tasks-category-keywords', '["non_production_model_update"]');
                }
                localStorage.setItem('learndl-tasks-list-view', 'category');
            """)
            for language in ('zh', 'en'):
                page.goto(self.base + '/finished?lang=' + language)
                headers = page.locator('.category-toggle')
                expect(headers).to_have_count(2)
                expect(headers.filter(has_text='non_production_model_update')).to_be_visible()
                expect(headers.filter(has_text='rl_experiment')).to_contain_text('2')
            browser.close()

    def test_report_preview_and_download_are_task_scoped(self):
        query = {'task': 'old', 'source': 0}
        self.assertIn('Report fixture', self.get_json('/api/report', query=query)['html'])
        self.assertEqual(self.request('/api/download', query=query), self.report.read_bytes())
        for invalid in ({'task': 'run', 'source': 0}, {'task': 'old', 'source': -1}):
            with self.assertRaises(HTTPError) as missing:
                self.request('/api/download', query=invalid)
            self.assertEqual(missing.exception.code, 404)

    def test_warning_feed_requires_task_token_and_serves_guest_sessions(self):
        payload = {'warnings': []}
        with patch('src.api.task_monitor.launch.warning_response', return_value=(payload, 200)) as warnings:
            with self.assertRaises(HTTPError) as forbidden:
                self.request('/api/warnings', token=False)
            self.assertEqual(forbidden.exception.code, 403)
            warnings.assert_not_called()
            headers = {'Authorization': 'Bearer ' + self.token, 'X-LearnDL-Role': 'guest'}
            with urlopen(Request(self.base + '/api/warnings', headers=headers)) as response:
                self.assertEqual(json.load(response), payload)
            warnings.assert_called_once()

    def test_remote_latest_history_styles_and_reload(self):
        self.assertEqual(self.get_json('/api/remote')[0]['id'], self.host)
        query = {'host': self.host, 'task': 'run', 'style': 'colored'}
        detail = self.get_json('/api/remote/task', query=query)
        self.assertTrue(detail['complete'])
        latest = self.get_json('/api/remote/output', query=query)
        self.assertIn('<span style="color: red">Remote output', latest['content'])
        query['before'] = latest['start']
        query['style'] = 'text'
        self.assertTrue(self.get_json('/api/remote/output', query=query)['content'].startswith('earlier remote log'))
        self.assertGreater(self.center.remote_cache.total, 0)
        self.get_json('/api/remote/reload', body={'host': self.host, 'task': 'run'})
        self.assertEqual(self.center.remote_cache.total, 0)

    def test_patch_snapshot_can_arrive_before_the_task_index(self):
        from src.ops.tasks.patch_progress import FILENAME
        from src.shared.file_ops import atomic_json

        path = self.publisher.shared.parent / 'upgrading' / FILENAME
        progress = dict(host='Upgrading server', status='running', sampled_at=time.time(), output_tail='Copied 3/8')
        atomic_json(path, progress)
        hosts = {row['id']: row for row in self.get_json('/api/remote')}
        self.assertEqual(hosts['upgrading']['version_patch'], progress)
        self.assertEqual(hosts['upgrading']['tasks'], [])
        self.assertIsNone(hosts['upgrading']['sampled_at'])
        self.assertIsNone(hosts[self.host]['version_patch'])
        self.assertIsNone(self.get_json('/api/running')['version_patch'])
        for source, names in [('upgrading', ['Upgrading server']), ('remote', ['Upgrading server']), ('local', [])]:
            listing = self.get_json('/api/running', query={'view': 'combined', 'computer': source})
            self.assertEqual([p['name'] for p in listing['running_patches']], names)
            if names:
                self.assertEqual(listing['running_patches'][0]['output_tail'], 'Copied 3/8')

    def test_stale_task_list_warns_when_patch_progress_stops_or_recovery_window_expires(self):
        from src.ops.tasks.patch_progress import FILENAME
        from src.shared.file_ops import atomic_json

        now = time.time()
        heartbeat = self.publisher.shared / 'heartbeat.json'
        progress = self.publisher.shared / FILENAME
        atomic_json(heartbeat, {'sampled_at': now - 3600})
        cases = [
            ({'status': 'running', 'sampled_at': now}, 'patchingSample'),
            ({'status': 'running', 'sampled_at': now - 181}, 'delayedSample'),
            ({'status': 'running', 'sampled_at': 'unknown'}, 'delayedSample'),
            ({'status': 'ready', 'sampled_at': now, 'last_patch_at': now - 10}, 'resumingSample'),
            ({'status': 'ready', 'sampled_at': now, 'last_patch_at': now - 181}, 'delayedSample'),
            ({'status': 'failed', 'sampled_at': now}, 'delayedSample'),
        ]
        for sample, expected in cases:
            with self.subTest(sample=sample):
                atomic_json(progress, sample)
                packet = self.get_json('/api/running', query={'view': 'combined', 'computer': self.host})
                self.assertEqual(packet['servers'][0]['sample_status'], expected)
                if expected == 'delayedSample':
                    warning, = packet['warnings']
                    self.assertEqual(warning['title'][1], 'Task list update delayed')
                    self.assertEqual(warning['fields'][0]['timestamp'], now - 3600)
                else:
                    self.assertEqual(packet['warnings'], [])
        atomic_json(heartbeat, {'sampled_at': time.time()})
        packet = self.get_json('/api/running', query={'view': 'combined', 'computer': self.host})
        self.assertEqual(packet['servers'][0]['sample_status'], '')
        self.assertEqual(packet['warnings'], [])

    def test_short_patch_transitions_with_recent_task_sample(self):
        from src.api.task_monitor.web_api import snapshot_status

        host = {'sampled_at': 980, 'version_patch': {'status': 'running', 'sampled_at': 998, 'started': 990}}
        self.assertEqual(snapshot_status(host, 1000), 'patchingSample')
        resumed = dict(host, sampled_at=999)
        self.assertEqual(snapshot_status(resumed, 1065), 'waitingSample')
        host['version_patch'] = {'status': 'ready', 'last_patch_at': 999}
        self.assertEqual(snapshot_status(host, 1000), 'resumingSample')
        host['sampled_at'] = 999
        self.assertEqual(snapshot_status(host, 1000), '')

    def test_remote_v1_host_with_same_task_id_loads_its_own_output(self):
        legacy = self.root / 'shared' / 'runtime' / 'legacy'
        from src.ops.tasks.log_handoff import task_key
        task_dir = legacy / 'tasks' / task_key('run')
        task_dir.mkdir(parents=True)
        (task_dir / '0-00000000.bin').write_bytes(b'legacy output')
        (legacy / 'index.json').write_text(json.dumps({
            'version': 1, 'host': 'legacy server', 'sampled_at': time.time(),
            'tasks': [dict(task_id='run', script='remote.py', status='running',
                           generation=0, offset=13, key=task_dir.name)],
        }))
        query = {'host': self.host, 'task': 'run', 'style': 'text'}
        self.assertIn('Remote output', self.get_json('/api/remote/output', query=query)['content'])
        query['host'] = 'legacy'
        self.assertEqual(self.get_json('/api/remote/output', query=query)['content'], 'legacy output')

    def test_remote_exited_process_can_still_be_inspected_before_final_status(self):
        self.publisher.tick([dict(self.remote_task, pid_alive=False),
                             dict(task_id='queued', script='queued.py', status='starting', phase='queued')])
        tasks = self.get_json('/api/remote')[0]['tasks']
        self.assertEqual({task['task_id']: task['status'] for task in tasks}, {'run': 'stale', 'queued': 'starting'})
        query = {'host': self.host, 'task': 'run', 'style': 'text'}
        self.assertEqual(self.get_json('/api/remote/task', query=query)['status'], 'stale')
        self.assertIn('Remote output', self.get_json('/api/remote/output', query=query)['content'])

        self.publisher.tick([dict(self.remote_task, status='killed', end_time=time.time())])
        self.assertEqual(self.get_json('/api/remote/task', query=query)['status'], 'killed')

    def test_termination_is_confirmed_once_on_same_origin(self):
        target = KillTarget('run', 123, 100, 'run.py', 100)
        with patch('src.api.task_monitor.web_api.prepare_kill', return_value=target), \
             patch('src.api.task_monitor.web_api.kill_task', return_value=KillResult('success', 'Terminated')) as stop:
            prepared = self.get_json('/api/kill/prepare', body={'task': 'run'})
            with self.assertRaises(HTTPError) as forbidden:
                self.request('/api/kill/confirm', body={'token': prepared['token']}, origin='http://example.com')
            self.assertEqual(forbidden.exception.code, 403)
            stop.assert_not_called()
            self.assertEqual(self.get_json('/api/kill/confirm', body={'token': prepared['token']})['status'], 'success')
            with self.assertRaises(HTTPError):
                self.request('/api/kill/confirm', body={'token': prepared['token']})
            stop.assert_called_once_with(target)

    def test_guest_can_confirm_a_termination(self):
        headers = {'Authorization': 'Bearer ' + self.token, 'Origin': self.base,
                   'X-LearnDL-Role': 'admin', 'X-Forwarded-Host': 'phone.example'}
        with urlopen(Request(self.base, headers=headers)) as page:
            self.assertIn(b'data-monitor-role="guest"', page.read())
        def action(path, data):
            with urlopen(Request(self.base + path, headers=headers, data=json.dumps(data).encode())) as result:
                return json.load(result)
        target = KillTarget('run', 123, 100, 'run.py', 100)
        with patch('src.api.task_monitor.web_api.prepare_kill', return_value=target), \
             patch('src.api.task_monitor.web_api.kill_task', return_value=KillResult('success', 'Terminated')) as stop:
            prepared = action('/api/kill/prepare', {'task': 'run'})
            self.assertEqual(action('/api/kill/confirm', {'token': prepared['token']})['status'], 'success')
            stop.assert_called_once_with(target)

    @unittest.skipUnless(os.environ.get('LEARNDL_TEST_BROWSER'), 'set LEARNDL_TEST_BROWSER to run Chrome verification')
    def test_browser_displays_patch_failure_reason_until_retry_succeeds(self):
        from src.api.learndl_monitor.warnings import _collect

        progress = {'status': 'running', 'attempt': 1}
        with (patch('src.ops.tasks.patch_progress.snapshot', return_value=progress),
              patch('src.api.learndl_monitor.warnings.common_warnings',
                    side_effect=lambda **_: _collect(self.root, self.root)),
              sync_playwright() as playwright):
            browser = playwright.chromium.launch(executable_path=os.environ['LEARNDL_TEST_BROWSER'])
            page = browser.new_page()
            page.goto(self.base + '/?lang=en')
            summary = page.locator('.monitor-warning-summary')
            refresh = page.locator('#refresh-page')
            expect(summary).to_contain_text('Applying patch')
            panel = page.locator('#patch-output')
            expect(panel).to_contain_text('Waiting for patch output')
            progress['output_tail'] = 'Copied 7/12 <b>files</b>'
            refresh.click()
            expect(panel.locator('pre')).to_have_text('Copied 7/12 <b>files</b>')
            progress.update(status='failed', error='Fixture verification failed')
            refresh.click()
            expect(summary).to_contain_text('Patch failed')
            expect(panel).to_be_hidden()
            summary.click()
            expect(page.locator('.monitor-warning-details')).to_contain_text('Fixture verification failed')
            expect(page.locator('.monitor-warning')).to_have_attribute('data-level', 'error')
            progress.update(status='running', attempt=2, error='')
            refresh.click()
            expect(summary).to_contain_text('Applying patch')
            expect(page.locator('.monitor-warning-details')).not_to_contain_text('Fixture verification failed')
            progress.update(status='ready')
            refresh.click()
            expect(summary).to_be_hidden()
            expect(page.locator('.monitor-welcome')).to_be_visible()
            browser.close()

    @unittest.skipUnless(os.environ.get('LEARNDL_TEST_BROWSER'), 'set LEARNDL_TEST_BROWSER to run Chrome verification')
    def test_browser_warning_bar_continues_across_tabs(self):
        warnings = [dict(id=name, title=[name, name], level='warning', fields=[]) for name in ('First', 'Second')]
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ['LEARNDL_TEST_BROWSER'])
            page = browser.new_page()
            requests = []

            def feed(route):
                requests.append(route.request.url)
                route.fulfill(json={'warnings': warnings})

            page.route('**/api/warnings', feed)
            page.goto(self.base + '/?lang=en')
            summary = page.locator('.monitor-warning-summary')
            expect(summary).to_have_text('First')
            page.get_by_role('button', name='Pause rotation').click()
            page.get_by_role('button', name='Next warning').click()
            summary.click()
            page.locator('nav a[href="/finished"]').click()
            expect(summary).to_have_text('Second')
            expect(summary).to_have_attribute('aria-expanded', 'true')
            expect(page.get_by_role('button', name='Resume rotation')).to_be_visible()

            page.get_by_role('button', name='Close warnings').click()
            page.locator('nav a[href="/"]').click()
            page.go_back()
            page.locator('nav a[href="/"]').click()
            expect(page.locator('.card')).to_have_count(2)
            expect(page.locator('#monitor-warning-root')).to_be_hidden()
            self.assertEqual(len(requests), 1)

            warnings.append(dict(id='new', title=['New', 'New'], level='warning', fields=[]))
            expect(summary).to_have_text('New', timeout=20000)
            self.assertEqual(len(requests), 2)
            page.get_by_role('button', name='Close warnings').click()
            page.reload()
            expect(summary).to_be_visible()
            self.assertEqual(len(requests), 3)
            browser.close()

    @unittest.skipUnless(os.environ.get('LEARNDL_TEST_BROWSER'), 'set LEARNDL_TEST_BROWSER to run Chrome verification')
    def test_browser_expands_one_skipped_run_and_switches_between_logs(self):
        now = time.time()
        wrapper = dict(task_id='managed:scheduler:calendar', script='daily_update_force', status='complete',
                       phase='complete', start_time=now - 10, end_time=now, log=str(self.log), linked_ids=['daily'])
        child = dict(task_id='daily', script='0_daily_update.py', status='skipped',
                     start_time=now - 9, end_time=now - 1, log=str(self.remote_log))
        self.publisher.tick([wrapper, child])
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ['LEARNDL_TEST_BROWSER'])
            page = browser.new_page()
            page.goto(self.base + '/finished?computer=remote&lang=en')
            expect(page.locator('.card')).to_have_count(1)
            expect(page.locator('.card')).to_contain_text('Skipped')
            page.locator('.card').click()
            expect(page.locator('.output')).to_contain_text('Remote output')
            page.locator('#run-parts summary').click()
            page.get_by_role('button', name='Scheduler · daily_update_force · Complete').click()
            expect(page.locator('.output')).to_contain_text('Running output')
            page.locator('#refresh-page').click()
            expect(page.locator('#part-buttons [aria-pressed=true]')).to_contain_text('Scheduler')
            page.get_by_role('button', name='Script · 0_daily_update.py · Skipped').click()
            expect(page.locator('.output')).to_contain_text('Remote output')
            browser.close()

    @unittest.skipUnless(os.environ.get('LEARNDL_TEST_BROWSER'), 'set LEARNDL_TEST_BROWSER to run Chrome verification')
    def test_browser_terminal_preferences_and_finished_report(self):
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=os.environ['LEARNDL_TEST_BROWSER'])
            page = browser.new_page(viewport={'width': 1280, 'height': 900}, timezone_id='America/New_York')
            errors = []
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto(self.base + '/?lang=en')
            expect(page.locator('h1')).to_have_text('Task Center')
            expect(page.locator('nav[aria-label="Task Center"] a')).to_have_text(['Running', 'Finished'])
            expect(page.locator('.card')).to_have_count(2)
            expect(page.locator('.card[data-host-id="local"]')).to_contain_text('test local (Local)')
            expect(page.locator('.card[data-host-id="' + self.host + '"]')).to_contain_text('test server')
            expect(page.locator('.output')).to_contain_text('Remote output')
            expect(page.locator('#stop-task')).to_be_hidden()
            filters_toggle = page.locator('#task-filters > summary')
            expect(page.locator('#computer')).to_be_hidden()
            filters_toggle.click()
            expect(page.locator('#computer')).to_be_visible()
            filters_toggle.click()
            expect(page.locator('#computer')).to_be_hidden()
            page.locator('.card[data-host-id="local"]').click()
            follow = page.locator('.task-list-header > #sidebar-toggle + #follow-task')
            expect(follow).to_be_enabled()
            expect(page.locator('.output span')).to_have_text('Running output')
            width = page.get_by_role('separator', name='Resize task list width')
            height = page.get_by_role('separator', name='Resize task list height')
            def sidebar_width():
                bounds = page.locator('#sidebar').bounding_box()
                assert bounds is not None, 'The sidebar must be visible to measure its width'
                return bounds['width']

            before = sidebar_width()
            width.press('ArrowRight')
            self.assertAlmostEqual(sidebar_width() - before, 16, delta=1)
            height.press('Home')
            height.press('ArrowDown')
            expect(page.locator('#cards')).to_have_css('height', '88px')
            page.locator('#sidebar-toggle').click()
            self.assertLess(sidebar_width(), 50)
            expect(width).to_be_hidden()
            expect(height).to_be_hidden()
            expect(follow).to_be_hidden()
            page.locator('#sidebar-toggle').click()
            expect(follow).to_be_visible()
            expect(page.locator('#cards')).to_have_css('height', '88px')
            page.locator('#settings > summary').click()
            restart = page.get_by_role('button', name='Restart service')
            expect(restart).to_have_attribute('data-service', 'tasks')
            page.once('dialog', lambda dialog: dialog.dismiss())
            restart.click()
            self.assertEqual(page.url, self.base + '/')
            expect(restart).to_be_enabled()
            slider = page.get_by_role('slider', name='Terminal font size')
            slider.fill('18')
            expect(page.locator('.live-output')).to_have_css('font-size', '18px')
            page.locator('#style').select_option('text')
            expect(page.locator('.output span')).to_have_count(0)
            phone = browser.new_page(viewport={'width': 375, 'height': 812}, is_mobile=True, has_touch=True)
            phone.goto(self.base)
            expect(phone.locator('#cards')).to_be_hidden()
            expect(phone.locator('.live-output')).to_be_visible()
            phone.locator('#sidebar-toggle').click()
            expect(phone.locator('.card').first).to_be_visible()
            phone.locator('#settings > summary').click()
            settings_panel = phone.locator('#settings .monitor-panel').bounding_box()
            assert settings_panel is not None
            self.assertGreaterEqual(settings_panel['x'], 0)
            self.assertLessEqual(settings_panel['x'] + settings_panel['width'], 375)
            expect(phone.locator('#terminal-size')).to_have_value('12')
            phone.locator('#terminal-size').fill('10')
            expect(phone.locator('.live-output')).to_have_css('font-size', '10px')
            phone.reload()
            phone.locator('#settings > summary').click()
            expect(phone.locator('#terminal-size')).to_have_value('10')
            expect(slider).to_have_value('18')
            phone.close()
            self.publisher.tick([self.remote_task, dict(task_id='queued', script='queued.py',
                                                       status='starting', phase='queued', start_time=1)])
            page.goto(self.base + '/remote?lang=en')
            expect(page).to_have_url(self.base + '/?computer=remote')
            expect(page.locator('#computer')).to_have_value('remote')
            expect(page.locator('#style')).to_have_value('text')
            expect(page.locator('#queue-title')).to_have_text('Running (1) · Queued (1)')
            from src.shared.file_ops import atomic_json

            page.route('**/api/warnings', lambda route: route.fulfill(json={'warnings': []}))
            heartbeat = self.publisher.shared / 'heartbeat.json'
            manifest = self.publisher.shared / 'tasks' / task_key('run') / 'manifest.json'
            details = json.loads(manifest.read_text())
            atomic_json(manifest, dict(details, output_at=time.time() - 7200))
            page.locator('#refresh-page').click()
            expect(page.locator('#remote-sample')).to_contain_text('Last output')
            expect(page.locator('#sample')).to_be_hidden()
            expect(page.locator('.monitor-warning-summary')).to_be_hidden()
            atomic_json(heartbeat, {'sampled_at': time.time() - 90})
            page.locator('#refresh-page').click()
            expect(page.locator('#sample')).to_contain_text('Waiting for a new snapshot')
            expect(page.locator('.monitor-warning-summary')).to_be_hidden()
            atomic_json(heartbeat, {'sampled_at': time.time() - 181})
            page.locator('#refresh-page').click()
            expect(page.locator('.monitor-warning-summary')).to_contain_text('Task list update delayed')
            from src.ops.tasks.patch_progress import FILENAME

            atomic_json(self.publisher.shared / FILENAME, {'status': 'running', 'sampled_at': time.time()})
            page.locator('#refresh-page').click()
            expect(page.locator('#sample')).to_contain_text('Applying a patch')
            expect(page.locator('#sample')).to_contain_text('Last task list sample')
            expect(page.locator('.monitor-warning-summary')).to_be_hidden()
            expect(page.locator('.card[data-task-id="run"]')).to_contain_text('Running')
            atomic_json(self.publisher.shared / FILENAME, {'status': 'ready', 'sampled_at': time.time()})
            atomic_json(heartbeat, {'sampled_at': time.time()})
            page.locator('#refresh-page').click()
            expect(page.locator('.monitor-welcome')).to_have_text('Welcome to Learndl Monitor')
            expect(page.locator('.monitor-welcome')).to_be_visible()
            expect(page.locator('.monitor-warning-summary')).to_be_hidden()
            bar = page.locator('.monitor-warning').bounding_box()
            header = page.locator('.page-header').bounding_box()
            nav = page.locator('nav').first.bounding_box()
            assert bar and header and nav
            self.assertGreaterEqual(bar['height'], 48)
            self.assertGreaterEqual(bar['y'] - (header['y'] + header['height']), 16)
            self.assertGreaterEqual(nav['y'] - (bar['y'] + bar['height']), 16)
            page.get_by_role('button', name='Dismiss welcome message').click()
            expect(page.locator('#monitor-warning-root')).to_be_hidden()

            warning = {'id': 'upgrade:local', 'level': 'warning', 'source': ['本机', 'Local'],
                       'title': ['等待升级', 'Upgrade pending'], 'fields': []}
            page.route('**/api/warnings', lambda route: route.fulfill(json={'warnings': [warning]}))
            page.locator('#refresh-page').click()
            expect(page.locator('.monitor-warning-summary')).to_contain_text('Upgrade pending')
            expect(page.locator('#patch-status')).to_have_count(0)
            expect(page.locator('.card[data-task-id="queued"]')).to_contain_text('Queued')
            expect(page.locator('.output')).to_contain_text('Remote output')
            viewport = page.locator('.live-output')
            expect(viewport).to_have_css('font-size', '18px')
            page.locator('#settings > summary').click()
            slider.fill('20')
            self.assertTrue(viewport.evaluate('(node) => node.scrollHeight - node.clientHeight - node.scrollTop <= 2'))
            viewport.evaluate('(node) => { node.scrollTop = 100; }')
            expect(page.get_by_role('button', name='Jump to bottom')).to_be_visible()
            first_visible = """node => Array.from(node.firstElementChild.children)
              .findIndex(line => line.offsetTop + line.offsetHeight > node.scrollTop)"""
            anchor = viewport.evaluate(first_visible)
            slider.fill('18')
            self.assertEqual(viewport.evaluate(first_visible), anchor)
            page.locator('#settings > summary').click()
            with self.remote_log.open('ab') as stream:
                stream.write(b'New remote output\n')
            self.publisher.tick([self.remote_task])
            page.get_by_role('button', name='Jump to bottom').click()
            expect(page.locator('.output')).to_contain_text('New remote output')
            page.locator('#earlier').click()
            expect(page.locator('.output')).to_contain_text('earlier remote log')
            page.locator('#settings > summary').click()
            page.locator('#style').select_option('colored')
            expect(page.locator('.output span')).to_have_text('Remote output')
            self.publisher.tick([dict(self.remote_task, pid_alive=False)])
            page.locator('#refresh-page').click()
            expect(page.locator('.card[data-task-id="run"]')).to_contain_text('Process exited')
            expect(page.locator('.output')).to_contain_text('Remote output')
            page.locator('#language').select_option('zh')
            expect(page.locator('h1')).to_have_text('任务中心')
            screenshot = os.environ.get('LEARNDL_TEST_SCREENSHOT')
            if screenshot:
                page.screenshot(path=screenshot)

            finished_at = self.finished.end_time
            assert finished_at is not None
            older = replace(self.snapshot('older', 'complete', self.report), end_time=finished_at - 1)
            repository = self.repository
            repository.get_task.side_effect = {'old': self.finished, 'older': older}.get

            def finished_page(*, statuses, cursor, filters, **_):
                if 'complete' not in statuses:
                    return TaskPage((), 0, None, False)
                if filters.script:
                    rows = tuple(row for row in (self.finished, older) if filters.matches(row))
                    return TaskPage(rows, len(rows), None, False)
                if cursor:
                    return TaskPage((older,), 2, None, False)
                return TaskPage((self.finished,), 2, (finished_at, 'old'), False)

            repository.list_tasks.side_effect = finished_page
            page.locator('nav a[href="/finished"]').click()
            expect(page.locator('#window')).to_have_value('last_week')
            expect(page.locator('#window')).to_be_hidden()
            card = page.locator('#sidebar').get_by_role('button', name='old.py')
            card.click()
            expect(card).to_have_attribute('aria-pressed', 'true')
            expect(page.locator('.live-output')).to_have_css('font-size', '18px')
            filters = page.locator('#task-filters').bounding_box()
            sidebar = page.locator('#sidebar').bounding_box()
            detail = page.locator('.task-panel').bounding_box()
            assert filters is not None and sidebar is not None and detail is not None
            self.assertLessEqual(filters['y'] + filters['height'], sidebar['y'])
            self.assertLessEqual(sidebar['x'] + sidebar['width'], detail['x'])
            page.locator('#report summary').click()
            expect(page.frame_locator('#preview').locator('h1')).to_have_text('Report fixture')
            page.locator('#next-page').click()
            expect(page.locator('#sidebar').get_by_role('button', name='older.py')).to_be_visible()
            expect(page.locator('#task')).to_be_hidden()
            page.locator('#prev-page').click()
            expect(card).to_be_visible()
            filters_toggle.click()
            expect(page.locator('#window')).to_be_visible()
            page.locator('#window').select_option('history')
            script = page.locator('#script-filter')
            script.fill('OLDER.PY')
            expect(page.locator('#sidebar').get_by_role('button', name='older.py')).to_be_visible()
            expect(card).to_have_count(0)
            script.fill('')
            expect(card).to_be_visible()
            start_range = page.locator('[data-date-range=started]')
            end_range = page.locator('[data-date-range=ended]')
            start_range.locator('[data-bound=from]').fill('2026-03-08')
            start_range.locator('[data-bound=before]').fill('2026-03-08')
            with page.expect_response(lambda response: '/api/finished?' in response.url and 'ended_before=' in response.url):
                end_range.locator('[data-bound=before]').fill('2026-03-09')
            zone = ZoneInfo('America/New_York')
            applied = repository.list_tasks.call_args.kwargs['filters']
            self.assertEqual(applied.started, (datetime(2026, 3, 8, tzinfo=zone).timestamp(),
                                               datetime(2026, 3, 9, tzinfo=zone).timestamp()))
            self.assertEqual(applied.ended, (None, datetime(2026, 3, 10, tzinfo=zone).timestamp()))
            start_range.locator('[data-bound=from]').fill('')
            start_range.locator('[data-bound=before]').fill('')
            end_range.locator('[data-bound=before]').fill('')
            expect(card).to_be_visible()
            page.locator('[name=status][value=complete]').uncheck()
            expect(card).to_have_count(0)
            expect(page.locator('#empty')).to_be_visible()
            self.assertEqual(errors, [])
            browser.close()
