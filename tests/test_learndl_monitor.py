"""Regression tests for monitor lifecycle guards."""
from __future__ import annotations

import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.request import ProxyHandler, build_opener

from src.api.learndl_monitor import service_code, services

__all__ = []


class ImmediateThread:
    def __init__(self, target, args=(), **kwargs):
        self.target, self.args = target, args

    def start(self):
        self.target(*self.args)


class MonitorTests(unittest.TestCase):
    def test_restart_needed_only_for_newer_or_deleted_code(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'worker.py'
            source.write_text('first')
            changed = source.stat().st_ctime
            self.assertEqual(service_code.changed_code([source], changed + 1), [])
            self.assertEqual(service_code.changed_code([source, source], changed - 1), [str(source)])
            source.unlink()
            self.assertEqual(service_code.changed_code([source], changed + 1), [str(source)])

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

        self.assertFalse(result['active'])
        self.assertEqual(events, [('submit', 'tasks'), ('join', 'tasks'),
                                  ('submit', 'experiments'), ('join', 'experiments')])
        self.assertEqual({key: value['state'] for key, value in result['services'].items()},
                         {'tasks': 'restarted', 'experiments': 'restarted',
                          'storage': 'skipped', 'compare': 'skipped'})

if __name__ == '__main__':
    unittest.main()
