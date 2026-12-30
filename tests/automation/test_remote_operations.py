"""Remote operation consent boundaries, durable receipts and transport retries."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory
from time import time
import unittest
from unittest.mock import patch

from src.shared.artifact_config import Config
from src.ops.remote_operations.protocol import Pairing, canonical, ProtocolError, read_message
from src.ops.remote_operations.paths import receipt_database
from src.ops.remote_operations.service import OperationsClient, accept, mailbox_tick
from src.ops.scheduling.host_status import FILENAME, host_directory
from src.shared.file_ops import atomic_json


class RemoteOperationsTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        self.share = root / 'share'
        (self.share / '.stfolder').mkdir(parents=True)
        self.mac = Config(enabled=True, role='receiver', source_host='mac', shared_root=self.share, state=root / 'mac')
        self.linux = Config(enabled=True, role='publisher', source_host='linux', shared_root=self.share, state=root / 'linux')
        self.pair = {'client': 'mac', 'server': 'linux', 'actor': 'codex', 'generation': '1' * 32,
                     'role': 'codex', 'key': os.urandom(32).hex(), 'ssh_alias': 'linux-managed'}
        for config in (self.mac, self.linux):
            self.write_pairing(config)
        now = time()
        atomic_json(host_directory(self.share, 'linux') / FILENAME,
                    {'schema': 1, 'source_host': 'linux', 'sampled_at': now, 'generation': now - 200,
                     'git': {'checkout': 'a' * 40}})

    def write_pairing(self, config: Config) -> None:
        path = config.state / 'remote_operations_peer.json'
        atomic_json(path, self.pair)
        path.chmod(0o600)

    def test_disconnect_after_ssh_registration_then_same_ticket(self):
        client = OperationsClient(self.mac)
        request_record: list[dict[str, object]] = []
        def interrupted(*args, **kwargs):
            request_record.append(accept(self.linux, json.loads(kwargs['input'])))
            raise TimeoutExpired(args[0], 8)

        with patch('src.ops.remote_operations.service.run', side_effect=interrupted):
            begun = client.submit('host.inspect')
        self.assertEqual(begun['status'], 'uncertain')
        self.assertEqual(begun['channel'], 'ssh')
        self.assertEqual(len(request_record), 1)
        queued = client.deliver(begun['request_id'], prefer_ssh=False)
        self.assertEqual(queued['status'], 'pending')
        self.assertEqual(mailbox_tick(self.linux), 1)
        receipt = OperationsClient(self.mac).status(begun['request_id'])
        assert receipt is not None
        self.assertEqual(receipt, request_record[0]['payload'])
        self.assertEqual(receipt['state'], 'succeeded')

    def test_durable_identity_deduplicates_after_lost_response_and_rejects_edits(self):
        from subprocess import CompletedProcess

        identity = '2' * 32
        client = OperationsClient(self.mac)
        calls = []
        def ssh(argv, *, input, **_):
            message = json.loads(input)
            calls.append(message['kind'])
            answer = accept(self.linux, message)
            if message['kind'] == 'request':
                raise TimeoutExpired(argv, 8)
            return CompletedProcess(argv, 0, canonical(answer))

        with patch('src.ops.remote_operations.service.run', side_effect=ssh):
            lost = client.submit('host.inspect', request_id=identity)
            self.assertEqual(lost['status'], 'uncertain')
            recovered = OperationsClient(self.mac).submit('host.inspect', request_id=identity, prefer_ssh=False)
            self.assertEqual(recovered['status'], 'received')
            self.assertEqual(recovered['request_id'], identity)
            with self.assertRaisesRegex(ProtocolError, 'different content'):
                client.submit('research.status', request_id=identity)
        self.assertEqual(calls, ['request', 'lookup'])

    def test_concurrent_initial_submissions_deliver_the_envelope_once(self):
        identity = '3' * 32
        client = OperationsClient(self.mac)
        with patch.object(client, 'deliver', side_effect=lambda request_id, **_: client.query(request_id)) as deliver:
            def submit(index):
                return client.submit('host.inspect', request_id=identity, prefer_ssh=bool(index % 2))

            with ThreadPoolExecutor(max_workers=4) as pool:
                replies = list(pool.map(submit, range(4)))
        self.assertEqual([item['request_id'] for item in replies], [identity] * 4)
        deliver.assert_called_once()

    def test_only_predispatch_validation_is_a_definitive_input_rejection(self):
        from src.ops.remote_operations.service import InvalidSubmission

        client = OperationsClient(self.mac)
        identity = '5' * 32
        with patch.object(client, 'deliver', side_effect=ProtocolError('invalid receipt')) as deliver:
            with self.assertRaises(InvalidSubmission):
                client.submit('analysis.ic', request_id=identity, parameters={'left': {}})
            self.assertFalse(client._local('outbox', identity).exists())
            deliver.assert_not_called()
            with self.assertRaises(ProtocolError) as error:
                client.submit('host.inspect', request_id=identity)
            self.assertNotIsInstance(error.exception, InvalidSubmission)
            self.assertTrue(client._local('outbox', identity).exists())

    def test_missing_outbox_reports_uncertainty_without_dispatch(self):
        from src.api.pkgs.remote import RemoteAPI

        identity = '4' * 32
        with (patch.object(Config, 'load', return_value=self.mac),
              patch('src.ops.remote_operations.service._ssh') as ssh):
            result = RemoteAPI.result(identity, expected_host='linux', lookup_remote=True)
        self.assertEqual((result['request_id'], result['status'], result['reason']),
                         (identity, 'uncertain', 'original_request_not_found'))
        self.assertEqual(result['retry_channels'], ())
        ssh.assert_not_called()

    def test_local_analysis_outcome_is_recoverable_under_the_same_identity(self):
        identity = '5' * 32
        parameters: dict[str, object] = {
            'left': {'model': 'left', 'build': 'build20261212.120000.001', 'fingerprint': 'a' * 32},
            'right': {'model': 'right', 'build': 'build20261212.120000.002', 'fingerprint': 'b' * 32},
        }
        client = OperationsClient(self.mac)
        report = {'score': .3}
        with (patch.object(client, 'local_analysis', return_value=report) as local,
              patch.object(OperationsClient, 'deliver') as deliver):
            first = client.submit('analysis.ic', parameters=parameters, request_id=identity, try_local=True)
            again = OperationsClient(self.mac).query(identity, lookup_remote=True)
            self.assertEqual(again, first)
            self.assertEqual(again.get('local_report'), report)
        local.assert_called_once()
        deliver.assert_not_called()

    def test_training_status_cannot_settle_during_checkout(self):
        from src.ops.remote_operations.protocol import new_request
        from src.ops.version_patch import CodeBusy, code_lease

        peer = Pairing.load(self.mac)
        request = new_request(peer, 'training.status', parameters={'request_id': 'a' * 32})
        root = self.share.parent
        with (patch('src.ops.scheduling.config.runtime_dir', return_value=root),
              code_lease(root), patch('src.ops.remote_operations.service._dispatch') as dispatch):
            with self.assertRaises(CodeBusy):
                accept(self.linux, peer.sign('request', request), guard_checkout=True)
            dispatch.assert_not_called()

    def test_expired_pending_training_returns_original_identity_and_no_retry(self):
        from src.api.pkgs.remote import RemoteAPI

        client = OperationsClient(self.mac)
        pending = client.submit('training.submit', parameters={'plan': 'current/gru/day', 'fingerprint': 'a' * 64},
                                prefer_ssh=False)
        with (patch.object(Config, 'load', return_value=self.mac),
              patch('src.ops.remote_operations.service.time', return_value=time() + 90000),
              patch('src.ops.remote_operations.service.run') as ssh):
            result = RemoteAPI.result(pending['request_id'], expected_host='linux')
        self.assertEqual(result['request_id'], pending['request_id'])
        self.assertEqual(result['status'], 'expired')
        self.assertEqual(result['retry_channels'], ())
        ssh.assert_not_called()

    def test_expired_ssh_lookup_recovers_lost_receipt_without_dispatch(self):
        from subprocess import CompletedProcess

        client = OperationsClient(self.mac)
        with patch('src.ops.remote_operations.service.run', side_effect=TimeoutExpired('ssh', 8)) as send:
            pending = client.submit('host.inspect')
        envelope = json.loads(send.call_args.kwargs['input'])
        original = accept(self.linux, envelope)
        identity = pending['request_id']

        def lookup(*args, **kwargs):
            message = json.loads(kwargs['input'])
            self.assertEqual(message['kind'], 'lookup')
            return CompletedProcess(args[0], 0, canonical(accept(self.linux, message)))

        with (patch('src.ops.remote_operations.service.time', return_value=time() + 90000),
              patch('src.ops.remote_operations.service._dispatch') as dispatch,
              patch('src.ops.remote_operations.service.run', side_effect=lookup) as ssh):
            recovered = client.deliver(identity)
            self.assertEqual(recovered['receipt'], original['payload'])
            self.assertEqual(recovered['status'], 'received')
            self.assertEqual(OperationsClient(self.mac).status(identity), recovered['receipt'])
            self.assertEqual(ssh.call_count, 1)
            dispatch.assert_not_called()

    def test_missing_ssh_receipt_requires_authenticated_lookup_and_never_creates_ledger(self):
        from subprocess import CompletedProcess

        client = OperationsClient(self.mac)
        with patch('src.ops.remote_operations.service.run', side_effect=TimeoutExpired('ssh', 8)) as send:
            pending = client.submit('host.inspect')
        message = json.loads(send.call_args.kwargs['input'])
        with self.assertRaises(ProtocolError):
            accept(self.linux, message | {'kind': 'lookup'})
        lookup = client.peer.sign('lookup', message['payload'])
        with self.assertRaises(ProtocolError):
            accept(self.linux, lookup, route='ticket')
        signed = accept(self.linux, lookup)
        self.assertEqual(signed['kind'], 'missing')
        self.assertFalse(receipt_database(self.linux).exists())
        with (patch('src.ops.remote_operations.service.time', return_value=time() + 90000),
              patch('src.ops.remote_operations.service.run', side_effect=[
                  TimeoutExpired('ssh', 8), CompletedProcess([], 0, canonical(signed | {'tag': '0' * 64})),
                  CompletedProcess([], 0, canonical(signed))])):
            for status in ('uncertain', 'uncertain', 'expired'):
                self.assertEqual(client.query(pending['request_id'])['status'], status)

    def test_retry_uses_original_ssh_without_syncthing(self):
        client = OperationsClient(self.mac)
        attempts = []
        def ssh(*args, **kwargs):
            attempts.append(kwargs['input'])
            if len(attempts) == 1:
                raise TimeoutExpired(args[0], 8)
            from subprocess import CompletedProcess
            return CompletedProcess(args[0], 0, canonical(accept(self.linux, json.loads(attempts[-1]))))

        with patch('src.ops.remote_operations.service.run', side_effect=ssh):
            first = client.submit('host.inspect')
            (self.share / '.stfolder').rename(self.share / '.offline')
            second = OperationsClient(self.mac).deliver(first['request_id'], prefer_ssh=None)
        self.assertEqual(first['status'], 'uncertain')
        self.assertEqual(second['status'], 'received')
        self.assertEqual(attempts[0], attempts[1])
        self.assertEqual(second['channel'], 'ssh')

    def test_unavailable_syncthing_keeps_original_envelope_for_retry(self):
        client = OperationsClient(self.mac)
        (self.share / '.stfolder').rename(self.share / '.offline')
        pending = client.submit('host.inspect', prefer_ssh=False)
        self.assertEqual(pending['status'], 'uncertain')
        self.assertEqual(pending.get('reason'), 'syncthing_unavailable')
        (self.share / '.offline').rename(self.share / '.stfolder')
        resent = client.deliver(pending['request_id'], prefer_ssh=None)
        self.assertEqual(resent['request_id'], pending['request_id'])
        self.assertEqual(resent['channel'], 'ticket')
        self.assertEqual(resent['status'], 'pending')

    def test_dual_registration_deduplicates_concurrent_transports(self):
        client = OperationsClient(self.mac)
        sent = client.submit('host.inspect', prefer_ssh=False)
        request_path, = self.share.glob('remote_operations/*/requests/*.json')
        envelope = read_message(request_path)
        with ThreadPoolExecutor(2) as pool:
            one = pool.submit(accept, self.linux, envelope)
            two = pool.submit(accept, self.linux, envelope)
            self.assertEqual(one.result(), two.result())
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(receipt_database(self.linux))) as connection:
            self.assertEqual(connection.execute('SELECT COUNT(*) FROM remote_receipt').fetchone(), (1,))
        self.assertIsNone(client.status(sent['request_id']))
        peer = Pairing.load(self.mac)
        altered = dict(envelope['payload']) if isinstance(envelope['payload'], dict) else {}
        altered['created_at'] -= 1
        altered['expires_at'] -= 1
        with self.assertRaisesRegex(ProtocolError, 'already has different content'):
            accept(self.linux, peer.sign('request', altered))

    def test_forged_receipt_cannot_replace_a_valid_receipt(self):
        from src.ops.remote_operations.protocol import canonical
        from src.shared.file_ops import atomic_bytes

        client = OperationsClient(self.mac)
        sent = client.submit('host.inspect', prefer_ssh=False)
        self.assertEqual(mailbox_tick(self.linux), 1)
        original = client.status(sent['request_id'])
        receipt_path, = self.share.glob('remote_operations/*/receipts/*.json')
        signed = read_message(receipt_path)
        atomic_bytes(receipt_path, canonical(dict(signed, tag='0' * 64)))
        self.assertEqual(OperationsClient(self.mac).status(sent['request_id']), original)

    def test_denied_ssh_has_no_automatic_ticket_fallback(self):
        from subprocess import CompletedProcess
        client = OperationsClient(self.mac)
        with patch('src.ops.remote_operations.service.run',
                   return_value=CompletedProcess(['ssh'], 2, b'', b'')):
            result = client.submit('host.inspect')
        self.assertEqual(result['status'], 'denied')
        self.assertEqual(client.deliver(result['request_id'], prefer_ssh=False)['status'], 'denied')
        self.assertFalse(list(self.share.glob('remote_operations/*/requests/*')))
        self.assertFalse(receipt_database(self.linux).exists())

    def test_distinct_administrator_and_codex_pairings_share_one_server(self):
        other = Config(enabled=True, role='receiver', source_host='admin-mac',
                       shared_root=self.share, state=self.mac.state.parent / 'admin-mac')
        admin = dict(self.pair, client='admin-mac', actor='admin', role='administrator',
                     generation='3' * 32, key=os.urandom(32).hex())
        for path in (other.state / 'remote_operations_peer.json',
                     self.linux.state / 'remote_operations_peers' / 'admin.json'):
            atomic_json(path, admin)
            path.chmod(0o600)
        client, administrator = OperationsClient(self.mac), OperationsClient(other)
        one = client.submit('host.inspect', prefer_ssh=False)
        two = administrator.submit('host.inspect', prefer_ssh=False)
        self.assertEqual(mailbox_tick(self.linux), 2)
        self.assertIsNotNone(client.status(one['request_id']))
        self.assertIsNotNone(administrator.status(two['request_id']))
        with self.assertRaises(FileNotFoundError):
            administrator.status(one['request_id'])

    def test_launcher_cli_uses_one_receipt_from_accept_and_sync(self):
        import subprocess
        import sys

        def invoke(config: Config, *args: str, body: bytes | None = None):
            path = config.state / 'exchange_config.json'
            atomic_json(path, {'enabled': True, 'role': config.role,
                               'source_host': config.source_host, 'state': str(config.state),
                               'shared_root': str(config.shared_root), 'results': str(config.state / 'results')})
            return subprocess.run([sys.executable, '-m', 'src.ops.launcher', 'remote-operations', *args],
                                  input=body, capture_output=True, check=True, timeout=30,
                                  env={**os.environ, 'LEARNDL_ARTIFACT_CONFIG': str(path)})

        delivery = json.loads(invoke(self.mac, 'submit', 'host.inspect', '--ticket').stdout)
        self.assertEqual(delivery['status'], 'pending')
        request_file, = self.share.glob('remote_operations/*/requests/*.json')
        accepted = json.loads(invoke(self.linux, 'accept', body=request_file.read_bytes()).stdout)
        invoke(self.linux, 'tick')
        receipt = json.loads(invoke(self.mac, 'status', delivery['request_id']).stdout)
        self.assertEqual(accepted['payload'], receipt)
        self.assertEqual(receipt['state'], 'succeeded')

    def test_unified_catalog_preserves_model_approval_and_interactive_upgrade(self):
        from src.api.pkgs import RemoteAPI
        from src.ops.remote_operations import __main__ as entry
        from src.ops.remote_operations.managed import project_upgrade_command

        catalog = {item['operation']: item for item in RemoteAPI.catalog()}
        self.assertEqual(catalog['model.rename']['authorization'], 'confirm-model-ticket')
        self.assertEqual(catalog['project.upgrade']['channel'], 'interactive-ssh')
        self.assertEqual(RemoteAPI.model_ticket_overview(self.mac)['tickets'], [])
        with self.assertRaises(ProtocolError):
            OperationsClient(self.mac).submit('project.upgrade')
        command = project_upgrade_command('configured-server', Path('/checkout with spaces'),
                                          Path('runs/install_schedules.sh'))
        self.assertEqual(command[-1], "cd '/checkout with spaces' && bash runs/install_schedules.sh upgrade")
        with (patch.object(entry.sys.stdin, 'isatty', return_value=False),
              patch.object(entry, 'run') as launch):
            self.assertEqual(entry.main(['project-upgrade']), 2)
            launch.assert_not_called()
        with (patch.object(entry.sys.stdin, 'isatty', return_value=True),
              patch.object(entry.sys.stdout, 'isatty', return_value=True),
              patch.object(entry, 'interactive_upgrade_command', return_value=command),
              patch.object(entry, 'run') as launch):
            launch.return_value.returncode = 7
            self.assertEqual(entry.main(['project-upgrade']), 7)
            launch.assert_called_once_with(command, check=False)

    def test_invalid_expired_and_retired_envelopes_cannot_initialize_state(self):
        client = OperationsClient(self.mac)
        client.submit('host.inspect', prefer_ssh=False)
        path, = self.share.glob('remote_operations/*/requests/*.json')
        envelope = read_message(path)
        for wrong in (dict(envelope, tag='0' * 64), dict(envelope, kind='receipt')):
            with self.assertRaises(ProtocolError):
                accept(self.linux, wrong)
        with self.assertRaisesRegex(ProtocolError, 'expired'):
            accept(self.linux, envelope, now=time() + 301)
        self.pair['generation'] = '2' * 32
        self.write_pairing(self.linux)
        with self.assertRaises(ProtocolError):
            accept(self.linux, envelope)
        self.assertFalse(receipt_database(self.linux).exists())


    def test_rotated_pairing_blocks_undelivered_request_after_receipt_restore(self):
        from shutil import copyfile

        original = OperationsClient(self.mac)
        recorded = original.submit('host.inspect', prefer_ssh=False)
        self.assertEqual(mailbox_tick(self.linux), 1)
        self.assertIsNotNone(original.status(recorded['request_id']))
        delayed = original.submit('host.inspect', prefer_ssh=False)
        waiting, = self.share.glob('remote_operations/*/requests/' + delayed['request_id'] + '.json')
        old_envelope = read_message(waiting)

        replacement = Config(enabled=True, role='publisher', source_host='linux', shared_root=self.share,
                             state=self.linux.state.parent / 'restored-linux')
        database = receipt_database(replacement)
        database.parent.mkdir(parents=True)
        copyfile(receipt_database(self.linux), database)
        self.pair['generation'] = 'a' * 32
        self.pair['key'] = os.urandom(32).hex()
        self.write_pairing(replacement)
        with self.assertRaises(ProtocolError):
            accept(replacement, old_envelope)
        import sqlite3
        from contextlib import closing

        with closing(sqlite3.connect(database)) as ledger:
            self.assertEqual(ledger.execute('SELECT request_id FROM remote_receipt').fetchall(),
                             [(recorded['request_id'],)])
