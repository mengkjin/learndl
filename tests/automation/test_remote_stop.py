"""Online stop previews and independent confirmation on a disposable process group."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import time
import unittest
from unittest.mock import Mock, patch

import psutil

from src.automation.artifact_exchange.core import Config
from src.automation.remote_operations import stop as remote_stop
from src.automation.remote_operations.protocol import Pairing, ProtocolError, Request, new_request
from src.automation.remote_operations.service import accept
from src.automation.scheduling import operator_stop, runtime
from src.shared.file_ops import atomic_json

__all__ = ['RemoteStopTest']

_RUN = 'a' * 32


class RemoteStopTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.config = Config(enabled=True, role='publisher', source_host='srv', shared_root=self.root / 'sync',
                             state=self.root / 'state')
        path = self.config.state / 'remote_operations_peer.json'
        atomic_json(path, {'client': 'mac', 'server': 'srv', 'actor': 'codex', 'generation': '1' * 32,
                           'role': 'codex', 'key': os.urandom(32).hex()})
        path.chmod(0o600)
        self.peer = Pairing.load(self.config)
        self.store = runtime.RunStore(self.root / 'runs.sqlite')
        for item in (patch.object(operator_stop, 'runtime_dir', return_value=self.root),
                     patch.object(runtime, 'boot_id', return_value='boot'),
                     patch.object(remote_stop, 'boot_id', return_value='boot'),
                     patch.object(remote_stop, 'installed_compatible', return_value=True),
                     patch('src.automation.scheduling.research_pause.installed_compatible', return_value=True)):
            item.start()
            self.addCleanup(item.stop)
        self.process = subprocess.Popen(['sleep', '45'], start_new_session=True)
        self.addCleanup(self._reap)
        self.process_created = psutil.Process(self.process.pid).create_time()
        self.target_run = dict(id=_RUN, phase='running', owner='idle_worklist', task='fixture',
                        boot_id='boot', uid=os.getuid(), pid=self.process.pid,
                        process_created=self.process_created,
                        schedule_reference='fixture', revisions={'worklist': 'test'})
        self.store.put(self.target_run)
        self.store.link('fixture@1', _RUN)

    def _reap(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=4)

    def _send(self, request: Request, *, now: float | None = None) -> dict:
        envelope = self.peer.sign('request', request)
        result = accept(self.config, envelope, now=now)
        payload = result['payload']
        assert isinstance(payload, dict)
        return payload

    def _confirm(self, preview: str) -> dict:
        tty = Mock()
        tty.isatty.return_value = True
        tty.fileno.return_value = 0
        with (patch.object(remote_stop.sys, 'stdin', tty), patch.object(remote_stop.sys, 'stdout', tty),
              patch.object(remote_stop.os, 'tcgetpgrp', return_value=os.getpgrp()),
              patch('builtins.input', return_value='STOP ' + _RUN[-8:]),
              patch.object(remote_stop, '_reauthenticate') as auth,
              patch('src.tasks.task.TaskDatabase', return_value=Mock(get_task=Mock(return_value=None)))):
            result = remote_stop.confirm_interactive(self.config, preview)
            auth.assert_called_once()
            return result

    def test_online_preview_does_not_signal_then_confirm_stops_only_selected_group(self):
        request = new_request(self.peer, 'stop.preview', parameters={'run_id': _RUN})
        with self.assertRaises(ProtocolError):
            accept(self.config, self.peer.sign('request', request), route='ticket')
        self.assertEqual(self._send(request)['result']['confirmation'], 'server-terminal')
        self.assertIsNone(self.process.poll())
        self.assertEqual(self._confirm(request['id'])['code'], 'stop_requested')
        self.assertLess(self.process.wait(timeout=5), 0)
        run = self.store.get(_RUN)
        self.assertTrue(run['suppress_auto_recovery'])
        self.assertEqual(run['operator_confirmation'], request['id'])
        self.store.put({**self.target_run, 'phase': 'killed', 'exited_at': time(), 'finished_at': time()})
        query = new_request(self.peer, 'stop.status', parameters={'preview_id': request['id']})
        self.assertEqual(self._send(query)['result']['phase'], 'settled')
        with self.assertRaises(ValueError):
            self._confirm(request['id'])

    def test_pid_replacement_nonresearch_and_expired_preview_rejected(self):
        request = new_request(self.peer, 'stop.preview', parameters={'run_id': _RUN})
        self.assertEqual(self._send(request)['state'], 'succeeded')
        self.store.put({**self.target_run, 'process_created': self.process_created - 10})
        with self.assertRaises(ValueError):
            self._confirm(request['id'])
        self.store.put({**self.target_run, 'owner': 'daily_update'})
        another = new_request(self.peer, 'stop.preview', parameters={'run_id': _RUN})
        self.assertEqual(self._send(another)['state'], 'rejected')
        self.store.put(self.target_run)
        with patch.object(remote_stop, 'time', return_value=request['expires_at'] + 1):
            with self.assertRaisesRegex(ValueError, 'expired'):
                self._confirm(request['id'])
        self.assertIsNone(self.process.poll())

    def test_passwordless_verifier_cannot_approve(self):
        with (patch.object(remote_stop.shutil, 'which', return_value='sudo'),
              patch.object(remote_stop.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0))):
            with self.assertRaisesRegex(ProtocolError, 'passwordless'):
                remote_stop._reauthenticate()
