"""Regression tests for monitor lifecycle guards."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from types import SimpleNamespace
import threading
import unittest
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.request import ProxyHandler, build_opener

from src.api.learndl_monitor import archive_control, auto_restart, services
from src.api.web import service_code
from src.api.web.service_activity import service_activity

__all__ = []


class ImmediateThread:
    def __init__(self, target, args=(), **kwargs):
        self.target, self.args = target, args

    def start(self):
        self.target(*self.args)


class MonitorTests(unittest.TestCase):
    def test_console_reads_cycle_and_archive_without_importing_training(self):
        # A suite that has already imported the trainer cannot detect accidental imports.
        code = """
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from src.api.learndl_monitor import experiments, library_server, model_update_warnings
from src.api.pkgs.dashboard import archived_tensorboard_index
from src.ops.scheduling import model_dependency_state as state
from src.shared.artifact_config import Config

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    config = Config(enabled=False, source_host='test')
    with patch.object(state, 'runtime_dir', return_value=root), patch.object(Config, 'load', return_value=config):
        assert model_update_warnings.model_warnings() == []
        (root / state.FILENAME).write_text(json.dumps({'cycle': []}))
        edge = dict(upstream='a', downstream='a', source_build='1', downstream_build='1', expressions=['a'])
        snapshot = dict(schema=state.SCHEMA, records={'entries': {}, 'aliases': {}}, cycle=[edge],
                        graph=dict(edges={}, builds={}, unreadable=[], revision='r1'))
        (root / state.SNAPSHOT_FILE).write_text(json.dumps(snapshot))
        warning, = model_update_warnings.model_warnings()
        assert warning.id == 'model-cycle:test'
        (root / state.FILENAME).write_text(json.dumps({'graph_revision': 'r2', 'cycle': []}))
        assert model_update_warnings.model_warnings() == []
    archive = root / 'nn@gru@day@2.20240101120000'
    run = archive / 'results/tensorboard/run'
    run.mkdir(parents=True)
    (run / 'event1').touch()
    (run / 'event2').touch()
    assert archived_tensorboard_index(root)['nn@gru']['day@2'] == [archive]
# Archive names now live under model.identity. Loading these should only
# initialize the package's lightweight factory declarations and name parser.
allowed = {'src.res.model', 'src.res.model.bindings', 'src.res.model.composition',
           'src.res.model.identity', 'src.res.model.identity.names'}
assert not {m for m in sys.modules if m.startswith('src.res.model.') and m not in allowed}
for module in ('torch', 'pandas', 'src.res.algo.nn', 'src.ops.scheduling.model_dependency_snapshot'):
    assert module not in sys.modules, module
"""
        result = subprocess.run([sys.executable, '-B', '-c', code], cwd=services.ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_restart_needed_only_for_newer_or_deleted_code(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'worker.py'
            source.write_text('first')
            changed = source.stat().st_ctime
            self.assertEqual(service_code.changed_code([source], changed + 1), [])
            self.assertEqual(service_code.changed_code([source, source], changed - 1), [str(source)])
            source.unlink()
            self.assertEqual(service_code.changed_code([source], changed + 1), [str(source)])

    def test_content_check_ignores_source_touched_or_reverted_to_original(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'src' / 'worker.py'
            source.parent.mkdir()
            source.write_text('original')
            module = SimpleNamespace(__file__=str(source))
            with (patch.object(service_code, 'ROOT', root), patch.object(service_code, '_project_sources', None),
                  patch.dict(service_code.sys.modules, {'sample_worker': module})):
                started = source.stat().st_ctime + 1
                service_code.capture_project_code()
                self.assertEqual(service_code.project_code(0), ['src/worker.py'])
                source.write_text('changed')
                self.assertEqual(service_code.project_code(started), ['src/worker.py'])
                source.write_text('original')
                self.assertEqual(service_code.project_code(started), [])
                source.unlink()
                self.assertEqual(service_code.project_code(started), ['src/worker.py'])

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.state = patch.object(services, 'STATE', Path(self.temporary.name))
        self.state.start()
        self.addCleanup(self.state.stop)
        self.manager = services.Manager()

    def test_opening_console_does_not_start_services(self):
        with patch.object(self.manager, 'discover', return_value=[]), patch.object(self.manager, 'start') as start:
            self.assertTrue(all(self.manager.snapshot(key)['state'] == 'stopped' for key in services.SERVICES))
            start.assert_not_called()

    def test_console_status_scans_processes_once_for_all_services(self):
        keys = ('tasks', 'storage', 'compare')
        with patch.object(services.psutil, 'process_iter', return_value=[]) as processes:
            rows = self.manager.snapshots(keys)
        processes.assert_called_once()
        self.assertEqual([row['id'] for row in rows], list(keys))
        self.assertTrue(all(row['state'] == 'stopped' for row in rows))

    def test_service_health_check_bypasses_cached_proxy(self):
        class HealthHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response_only(200 if self.path == '/health' else 404)
                self.end_headers()

        with ThreadingHTTPServer(('127.0.0.1', 0), HealthHandler) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                port = server.server_port
                address = f'http://127.0.0.1:{port}'
                process = MagicMock(pid=123, info={'create_time': 100})
                process.net_connections.return_value = []
                process.cmdline.return_value = ['python', '-m', services.SERVICES['tasks']['entry'],
                                                  '--port', str(port)]
                opener = build_opener(ProxyHandler({'http': address}))
                with patch('urllib.request._opener', opener), patch('urllib.request.proxy_bypass', return_value=False):
                    row = self.manager.snapshot('tasks', processes=[process])
            finally:
                server.shutdown()
                worker.join()

        self.assertEqual((row['state'], row['url']), ('running', address))

    def test_duplicate_start_is_rejected(self):
        with patch.object(self.manager, 'discover', return_value=[MagicMock()]), \
                patch.object(services.threading, 'Thread', ImmediateThread), patch.object(self.manager, 'start') as start:
            self.manager.submit('tasks', 'start', None)
            start.assert_not_called()
            self.assertIn('already exists', self.manager.errors['tasks'])

    def test_reused_pid_cannot_be_stopped(self):
        process = MagicMock(pid=123)
        process.create_time.return_value = 200
        with patch.object(self.manager, 'discover', return_value=[process]), \
                patch.object(services.threading, 'Thread', ImmediateThread):
            self.manager.submit('tasks', 'stop', 123, 100)
            process.terminate.assert_not_called()
            self.assertIn('identity changed', self.manager.errors['tasks'])

    def test_exit_stops_archive_workers_even_when_archive_is_already_closed(self):
        from src.ops.dashboard_processes import DashboardProcesses

        app = MagicMock(pid=10)
        dashboard = MagicMock(pid=100)
        group = services.SERVICE_GROUPS['experiments']
        self.assertCountEqual(group.services, ('model_preview', 'model_management', 'compare', 'storage', 'tasks', 'mail_archive'))
        members = {key: MagicMock(pid=pid) for pid, key in enumerate(group.services, 20)}
        for process in (app, *members.values()):
            process.create_time.return_value = float(process.pid)
            process.children.return_value = []
        processes = {process.pid: process for process in (app, *members.values())}
        for parents in ([app], []):
            with self.subTest(archive_running=bool(parents)):
                discovered = {'experiments': parents, **{key: [process] for key, process in members.items()}}
                with patch.object(self.manager, 'discover', side_effect=discovered.__getitem__), \
                        patch.object(DashboardProcesses, 'managed_processes', return_value=[dashboard]), \
                        patch.object(services.psutil, 'Process', side_effect=processes.__getitem__), \
                        patch.object(services, 'stop_processes') as stop:
                    pid, created = (app.pid, app.create_time()) if parents else (None, None)
                    self.manager.submit('experiments', 'exit', pid, created).join()
                stop.assert_called_once_with([*members.values(), dashboard, *parents])
                self.assertEqual(self.manager.errors['experiments'], '')

    def test_exit_refuses_stale_archive_identity_before_collecting_workers(self):
        archive = MagicMock(pid=123)
        archive.create_time.return_value = 200
        with patch.object(self.manager, 'discover', return_value=[archive]) as discover, \
                patch.object(services, 'stop_processes') as stop:
            self.manager.submit('experiments', 'exit', None, None).join()
        discover.assert_called_once_with('experiments')
        stop.assert_not_called()
        self.assertIn('identity changed', self.manager.errors['experiments'])

    def test_parallel_operations_are_rejected(self):
        self.manager.locks['tasks'].acquire()
        with self.assertRaisesRegex(ValueError, 'already running'):
            self.manager.submit('tasks', 'start', None)
        self.manager.locks['tasks'].release()

    def test_stop_counts_a_detached_zombie_as_exited(self):
        process = MagicMock()
        process.status.return_value = services.psutil.STATUS_ZOMBIE
        with patch.object(services.psutil, 'wait_procs', return_value=([], [process])) as wait:
            services.stop_processes([process])
        wait.assert_called_once_with([process], timeout=5)
        process.terminate.assert_called_once()
        process.kill.assert_not_called()

    def test_invalid_service_and_action(self):
        for key, action in [('unknown', 'start'), ('tasks', 'scan'), ([], 'stop')]:
            with self.assertRaises(ValueError):
                self.manager.submit(key, action, None)

    def test_batch_restart_waits_for_each_running_service_and_skips_stale_targets(self):
        rows = {key: {'state': 'running', 'pid': pid, 'created': 100, 'error': ''}
                for key, pid in (('tasks', 10), ('experiments', 20), ('storage', 30), ('compare', 40))}
        rows['storage']['state'] = 'stopped'
        rows['compare']['created'] = 200
        events = []

        def submit(key, action, pid, created):
            events.append(('submit', key))
            self.assertEqual((action, pid, created), ('restart', rows[key]['pid'], 100))

            def join():
                events.append(('join', key))
                rows[key]['pid'] += 1
                rows[key]['created'] += 1

            return MagicMock(join=join)

        targets = [{'id': key, 'pid': row['pid'], 'created': 100} for key, row in rows.items()]
        with patch.object(self.manager, 'snapshot', side_effect=rows.__getitem__), \
                patch.object(self.manager, 'submit', side_effect=submit), \
                patch.object(services.threading, 'Thread', ImmediateThread):
            result = self.manager.restart_running(targets)

        assert result is not None
        self.assertFalse(result['active'])
        self.assertEqual(events, [('submit', 'tasks'), ('join', 'tasks'),
                                  ('submit', 'experiments'), ('join', 'experiments')])
        self.assertEqual({key: value['state'] for key, value in result['services'].items()},
                         {'tasks': 'restarted', 'experiments': 'restarted',
                          'storage': 'skipped', 'compare': 'skipped'})

    def test_affected_batch_rechecks_code_and_retries_only_failed_worker(self):
        rows = {key: {'state': 'running', 'pid': pid, 'created': 10, 'error': ''}
                for key, pid in [('tasks', 11), ('storage', 12), ('experiments', 13)]}
        targets = [{'id': key, 'pid': row['pid'], 'created': 10} for key, row in rows.items()]
        actions = []

        def submit(key, action, pid, created=None):
            actions.append((key, action, pid, created))
            result = {'state': 'stopped', 'pid': None, 'created': None, 'error': 'fixture failure'}
            if key != 'tasks' or action == 'start':
                result = {'state': 'running', 'pid': 100 + len(actions), 'created': 20, 'error': ''}
            return MagicMock(join=lambda: rows.__setitem__(key, result))

        with (patch.object(self.manager, 'snapshot', side_effect=rows.__getitem__),
              patch.object(self.manager, 'submit', side_effect=submit),
              patch('src.api.learndl_monitor.archive_control.service_code_changes',
                    side_effect=lambda key, **_: ['changed.py'] if key != 'storage' else []),
              patch.object(services.threading, 'Thread', ImmediateThread)):
            result = self.manager.restart_running(targets, affected=True)
            self.assertIsNotNone(result)
            assert result is not None
            self.assertEqual({key: item['state'] for key, item in result['services'].items()},
                             {'tasks': 'failed', 'storage': 'skipped', 'experiments': 'restarted'})
            with self.assertRaisesRegex(ValueError, 'Retry only failed targets'):
                self.manager.restart_running(targets, retry=True)
            retry = self.manager.restart_running(targets[:1], retry=True)
            assert retry is not None
            self.assertEqual(retry['services']['tasks']['state'], 'restarted')
        self.assertEqual(actions, [('tasks', 'restart', 11, 10), ('experiments', 'restart', 13, 10),
                                   ('tasks', 'start', None, None)])

    def test_manual_desktop_upgrade_dispatches_during_automatic_checkout_recovery(self):
        from src.api.learndl_monitor import upgrades

        stop = MagicMock()
        stop.wait.side_effect = [False, True]
        stop.is_set.return_value = False
        state = Path(self.temporary.name)
        with (patch.object(upgrades, 'STATE', state), patch.object(upgrades, 'runtime_dir', return_value=state),
              patch.object(upgrades.requests, 'read', return_value={'phase': 'queued', 'mode': 'desktop'}),
              patch.object(upgrades, 'read_progress', return_value={'phase': 'checkout'}),
              patch.object(upgrades, 'subprocess') as child, patch.object(threading, 'Thread', ImmediateThread)):
            upgrades.start_desktop_worker(stop, threading.Lock())
        child.run.assert_called_once()
        self.assertEqual(child.run.call_args.args[0][-1], '--manual')

    def test_automatic_restart_waits_for_clean_checkout_and_upgrade_lock(self):
        lock = threading.Lock()
        worker = auto_restart._AutoRestart(self.manager, threading.Event(), lock)
        with (patch.object(auto_restart, 'checkout_status', side_effect=[
                (None, 'dirty'), ('before', ''), (None, 'dirty'), *[('after', '')] * 4]),
              patch.object(auto_restart, 'monotonic', side_effect=[0, 5, 25, 30, 59, 60, 65]),
              patch.object(worker, 'restart') as restart):
            for reason in ('dirty', 'settling', 'dirty', 'settling', 'settling'):
                worker.tick()
                self.assertEqual(worker.status['reason'], reason)
            restart.assert_not_called()
            with lock:
                worker.tick()
                self.assertEqual(worker.status['reason'], 'upgrade')
                restart.assert_not_called()
            worker.tick()
            restart.assert_called_once_with('after')

    def test_clean_head_includes_staged_unstaged_and_untracked_edits(self):
        root = Path(self.temporary.name)
        self.assertEqual(auto_restart.checkout_status(root), (None, 'git_unavailable'))

        def git(*args: str):
            subprocess.run(['git', '-C', str(root), *args], check=True, capture_output=True)

        git('init')
        git('config', 'user.name', 'Test')
        git('config', 'user.email', 'test@example.com')
        track = root / 'tracked'
        track.write_text('first')
        git('add', 'tracked')
        git('-c', 'commit.gpgsign=false', 'commit', '-m', 'first')
        with patch.object(auto_restart, 'ROOT', root):
            head = auto_restart._clean_head()
            self.assertTrue(head)
            track.write_text('second')
            self.assertIsNone(auto_restart._clean_head())
            git('add', 'tracked')
            self.assertIsNone(auto_restart._clean_head())
            git('restore', '--staged', '--worktree', 'tracked')
            extra = root / 'untracked'
            extra.touch()
            self.assertIsNone(auto_restart._clean_head())
            self.assertEqual(auto_restart.checkout_status(root), (None, 'dirty'))
            extra.unlink()
            self.assertEqual(auto_restart._clean_head(), head)

    def test_automatic_batch_skips_busy_worker_and_rechecks_checkout(self):
        rows = {key: {'state': 'running', 'pid': pid, 'created': 10, 'error': ''}
                for key, pid in [('tasks', 11), ('mail_archive', 12), ('experiments', 13)]}
        targets = [dict(id=key, pid=row['pid'], created=row['created']) for key, row in rows.items()]
        checkout_is_clean = True

        def submit(key, action, pid, created, *, preflight):
            nonlocal checkout_is_clean
            self.assertTrue(preflight())
            rows[key] = {**rows[key], 'pid': pid + 1, 'created': created + 1}
            checkout_is_clean = False
            return MagicMock()

        with (patch.object(self.manager, 'snapshot', side_effect=rows.__getitem__),
              patch.object(self.manager, 'submit', side_effect=submit) as operation,
              patch('src.api.learndl_monitor.archive_control.service_code_changes', return_value=['changed.py']),
              service_activity(Path(self.temporary.name), 'mail_archive', shared=True)):
            skipped = {}
            result = self.manager.restart_running(targets[::-1], affected=True, automatic_check=lambda: checkout_is_clean,
                                                  on_skip=lambda row, reason: skipped.update({row['id']: reason}))
        self.assertEqual(skipped, {'mail_archive': 'busy', 'experiments': 'deferred'})
        assert result is not None
        self.assertEqual({key: value['state'] for key, value in result['services'].items()},
                         {'tasks': 'restarted', 'mail_archive': 'skipped', 'experiments': 'skipped'})
        self.assertEqual(operation.call_args.args[:4], ('tasks', 'restart', 11, 10))

    def test_busy_automatic_restart_preserves_the_previous_manual_failure(self):
        state = Path(self.temporary.name)
        target = {'id': 'mail_archive', 'pid': 11, 'created': 10}
        row = {'state': 'running', 'pid': 11, 'created': 10, 'error': ''}
        worker = auto_restart._AutoRestart(self.manager, threading.Event(), threading.Lock())
        with (patch.object(self.manager, 'snapshot', return_value=row),
              patch.object(self.manager, 'snapshots', return_value=[{**row, 'id': 'mail_archive'}]),
              patch.object(self.manager, 'submit', side_effect=ValueError('fixture failure')) as submit,
              patch.object(services, 'STATE', state),
              patch.object(services.threading, 'Thread', ImmediateThread),
              patch('src.ops.scheduling.config.runtime_dir', return_value=state),
              patch.object(auto_restart, 'STATE', state), patch.object(auto_restart, 'ROOT', state),
              patch.object(auto_restart, '_clean_head', return_value='head'),
              patch.object(auto_restart, 'probe_service_code', return_value=(['changed.py'], True)),
              service_activity(state, 'mail_archive', shared=True)):
            previous = self.manager.restart_running([target])
            worker.restart('head')

        assert previous is not None
        self.assertEqual(previous['services']['mail_archive']['state'], 'failed')
        self.assertEqual(self.manager.restart_status(), previous)
        self.assertEqual(worker.status['workers']['mail_archive']['reason'], 'busy')
        self.assertFalse(worker.failed)
        submit.assert_called_once()

    def test_later_automatic_batch_keeps_failed_service_available_for_manual_retry(self):
        rows = {key: {'state': 'running', 'pid': pid, 'created': 10, 'error': ''}
                for key, pid in [('tasks', 11), ('mail_archive', 12)]}
        targets = [dict(id=key, pid=row['pid'], created=row['created']) for key, row in rows.items()]

        def submit(key, action, pid, created=None, **kwargs):
            if key == 'tasks' and action == 'restart':
                rows[key] = {'state': 'stopped', 'pid': None, 'created': None, 'error': 'fixture failure'}
            else:
                rows[key] = {'state': 'running', 'pid': 100, 'created': 20, 'error': ''}
            return MagicMock()

        with (patch.object(self.manager, 'snapshot', side_effect=rows.__getitem__),
              patch.object(self.manager, 'submit', side_effect=submit),
              patch('src.api.learndl_monitor.archive_control.service_code_changes', return_value=['changed.py']),
              patch.object(services.threading, 'Thread', ImmediateThread)):
            for target in targets:
                self.manager.restart_running([target], affected=True, automatic_check=lambda: True)
            result = self.manager.restart_status()
            assert result is not None
            self.assertEqual(result['services']['tasks']['state'], 'failed')
            self.assertEqual(result['services']['mail_archive']['state'], 'restarted')
            result = self.manager.restart_running(targets[:1], retry=True)
            assert result is not None
            self.assertEqual(result['services']['tasks']['state'], 'restarted')

    def test_automatic_restart_waits_for_upgrade_gate(self):
        import portalocker

        state = Path(self.temporary.name)
        manager = MagicMock(spec=services.Manager)
        manager.restart_status.return_value = None
        manager.snapshots.return_value = [{'id': 'tasks', 'state': 'running', 'pid': 11, 'created': 10}]
        worker = auto_restart._AutoRestart(manager, threading.Event(), threading.Lock())
        with (patch('src.ops.scheduling.config.runtime_dir', return_value=state),
              patch.object(auto_restart, 'probe_service_code', return_value=(['changed.py'], True)),
              portalocker.Lock(state / 'git-worker.lock', timeout=0)):
            worker.restart('head')
        manager.restart_running.assert_not_called()
        self.assertEqual(worker.status['reason'], 'locked')

    def test_unverified_and_unreachable_workers_remain_manual_or_pending(self):
        manager = MagicMock(spec=services.Manager)
        manager.restart_status.return_value = None
        manager.snapshots.return_value = [dict(id=key, state='running', pid=pid, created=10)
                                          for key, pid in [('tasks', 11), ('experiments', 12)]]
        worker = auto_restart._AutoRestart(manager, threading.Event(), threading.Lock())
        with patch.object(auto_restart, 'probe_service_code', side_effect=[(['changed.py'], False), OSError()]):
            worker.restart('head')
        manager.restart_running.assert_not_called()
        self.assertEqual(worker.status['workers']['tasks']['reason'], 'unverified')
        self.assertEqual(worker.status['workers']['experiments']['reason'], 'unreachable')

    def test_missing_legacy_registration_requires_manual_restart(self):
        manager = MagicMock(spec=services.Manager)
        manager.restart_status.return_value = None
        manager.snapshots.return_value = [
            dict(id=key, state='running', pid=pid, created=10)
            for key, pid in [('tasks', 11), ('mail_archive', 12), ('experiments', 13)]
        ]
        worker = auto_restart._AutoRestart(manager, threading.Event(), threading.Lock())
        probe = partial(archive_control.probe_service_code, state=Path(self.temporary.name))
        with patch.object(auto_restart, 'probe_service_code', side_effect=probe):
            worker.restart('head')
        manager.restart_running.assert_not_called()
        self.assertEqual({key: row['reason'] for key, row in worker.status['workers'].items()},
                         {'tasks': 'unverified', 'mail_archive': 'unverified', 'experiments': 'unreachable'})

    def test_automatic_failure_does_not_retry_same_service_on_same_revision(self):
        state = Path(self.temporary.name)
        manager = MagicMock(spec=services.Manager)
        manager.restart_status.return_value = None
        manager.snapshots.return_value = [{'id': 'tasks', 'state': 'running', 'pid': 11, 'created': 10}]
        manager.restart_running.return_value = {
            'services': {'tasks': {'id': 'tasks', 'pid': 11, 'created': 10, 'state': 'failed'}},
        }
        worker = auto_restart._AutoRestart(manager, threading.Event(), threading.Lock())
        with (patch('src.ops.scheduling.config.runtime_dir', return_value=state),
              patch.object(auto_restart, 'STATE', state), patch.object(auto_restart, 'ROOT', state),
              patch.object(auto_restart, '_clean_head', return_value='head'),
              patch.object(auto_restart, 'probe_service_code', return_value=(['changed.py'], True))):
            worker.restart('head')
            worker.restart('head')
        manager.restart_running.assert_called_once()
        self.assertEqual(worker.status['workers']['tasks']['reason'], 'failed')


if __name__ == '__main__':
    unittest.main()
