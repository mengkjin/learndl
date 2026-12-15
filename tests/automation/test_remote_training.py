"""Signed training registration and final worklist eligibility regression tests."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.automation.artifact_exchange.core import Config
from src.automation.remote_operations.protocol import Pairing, new_request
from src.automation.remote_operations.service import accept, receipt_database
from src.automation.remote_operations.training import _plan, validate_marker
from src.proj import PATH
from src.res.model.workflow.worklist_state import WorklistState
from src.shared.file_ops import atomic_json

__all__ = ['RemoteTrainingTest']

_PLAN = 'current/gru/gru_day_new'
_REFERENCE = 'gru/gru_day_new'


def _payload(response: dict[str, object]) -> dict:
    payload = response['payload']
    assert isinstance(payload, dict)
    return payload


class RemoteTrainingTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        machine = root / 'machine'
        self.config = Config(enabled=True, role='publisher', source_host='srv', shared_root=root / 'sync',
                             state=root / 'state')
        self.private = self.config.state / 'remote_operations_peer.json'
        self.binding = {'client': 'mac', 'server': 'srv', 'actor': 'codex', 'generation': '1' * 32,
                        'role': 'codex', 'key': os.urandom(32).hex()}
        self._pair()
        self.plans = {_PLAN: {'roles': ['codex'], 'data_revision': 'test-1', 'prerequisites': {}}}
        self.worklist: dict = {'fit': [], '_blocked': set(), '_sources': {}, '_fallback': None}
        for item in (patch.object(PATH, 'lc_machine', machine),
                     patch.object(Config, 'load', return_value=self.config),
                     patch('src.automation.scheduling.research_pause.installed_compatible', return_value=True),
                     patch('src.automation.remote_operations.training._policy', return_value=self.plans),
                     patch('src.res.model.workflow.worklists.load', return_value=(self.worklist, [], []))):
            item.start()
            self.addCleanup(item.stop)

    def _pair(self):
        atomic_json(self.private, self.binding)
        self.private.chmod(0o600)
        self.peer = Pairing.load(self.config)

    def submit(self):
        _, fingerprint, _, _ = _plan(_PLAN, 'codex', self.worklist, self.plans)
        request = new_request(self.peer, 'training.submit', parameters={'plan': _PLAN, 'fingerprint': fingerprint})
        signed = self.peer.sign('request', request)
        return request, signed, accept(self.config, signed)

    def test_settled_operator_stop_releases_request(self):
        from src.automation.scheduling import config, idle_worklist, operator_stop, runtime

        request, _, reply = self.submit()
        self.assertEqual(_payload(reply)["state"], "succeeded")
        state = WorklistState(_REFERENCE)
        rev = state.revisions(_REFERENCE, worklist=self.worklist)
        state.save(status="running", revisions=rev)
        root = self.config.state / "scheduling"
        store = runtime.RunStore(root / "runs.sqlite")
        run_id = "e" * 32
        store.put(
            dict(
                id=run_id,
                owner="idle_worklist",
                phase="running",
                task=state.schedule_name,
                pid=23,
                process_created=15,
                started_at=16,
                version=idle_worklist.version(rev),
                revisions=rev,
            )
        )
        label = "managed:scheduler:" + run_id
        with (
            patch.object(operator_stop, "runtime_dir", return_value=root),
            patch.object(runtime, "runtime_dir", return_value=root),
            patch.object(config, "runtime_dir", return_value=root),
            patch.object(operator_stop, "members", return_value=[object()]),
            patch.object(operator_stop, "signal_members"),
        ):
            binding = operator_stop.prepare(label, 23, 15)
            operator_stop.stop(label, binding, confirmation="f" * 32)
            store.put(
                dict(store.get(run_id), phase="killed", finished_at=20, exited_at=20)
            )
            self.assertTrue(store.get(run_id)["suppress_auto_recovery"])
            newer, _, result = self.submit()
            self.assertNotEqual(newer["id"], request["id"])
            self.assertEqual(
                _payload(result)["result"]["code"], "training_registered"
            )

    def test_ssh_accept_respects_exclusive_checkout(self):
        import fcntl
        import io
        from types import SimpleNamespace
        from src.automation.remote_operations import __main__ as cli
        from src.automation.remote_operations.protocol import canonical
        from src.automation.scheduling import config

        _, fp, _, _ = _plan(_PLAN, "codex", self.worklist, self.plans)
        request = new_request(
            self.peer, "training.submit", parameters={"plan": _PLAN, "fingerprint": fp}
        )
        message = canonical(self.peer.sign("request", request))
        root = self.config.state / "scheduling"
        root.mkdir()
        output = io.BytesIO()
        with (
            patch.object(config, "runtime_dir", return_value=root),
            patch.object(PATH, "runtime", self.config.state),
            patch.object(cli.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(message))),
            patch.object(cli.sys, "stdout", SimpleNamespace(buffer=output)),
            (root / "git_update.lock").open("a") as writer,
        ):
            fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
            cli.main(["accept"])
        self.assertFalse(
            WorklistState(_REFERENCE).request_path.exists(),
            output.getvalue()
            and json.loads(output.getvalue())["payload"]["result"]["code"],
        )

    def test_same_request_after_receipt_loss_and_newer_request(self):
        first, signed, response = self.submit()
        self.assertEqual(_payload(response)['result']['code'], 'training_registered')
        state = WorklistState(_REFERENCE)
        self.assertEqual(state.pending_remote_request()['id'], first['id'])
        self.assertEqual(accept(self.config, signed), response)
        attempted, _, duplicate = self.submit()
        self.assertNotEqual(attempted['id'], first['id'])
        self.assertEqual(_payload(duplicate)['state'], 'rejected')
        state.save(status='success', revisions=state.revisions(_REFERENCE, worklist=self.worklist))
        second, _, newer = self.submit()
        self.assertEqual(_payload(newer)['state'], 'succeeded')
        # Simulate receipt storage loss after the business marker committed.
        receipt_database(self.config).unlink()
        self.assertEqual(_payload(accept(self.config, signed))['state'], 'rejected')
        self.assertEqual(state.pending_remote_request()['id'], second['id'])

    def test_config_and_pairing_are_rechecked_after_acceptance(self):
        request, signed, _ = self.submit()
        state = WorklistState(_REFERENCE)
        marker = state.pending_remote_request()
        validate_marker(marker, self.worklist)
        self.plans[_PLAN]['data_revision'] = 'test-2'
        with self.assertRaisesRegex(ValueError, 'configuration changed'):
            validate_marker(marker, self.worklist)
        self.plans[_PLAN]['data_revision'] = 'test-1'
        self.binding['generation'] = '2' * 32
        self._pair()
        with self.assertRaises(ValueError):
            accept(self.config, signed)
        self.assertEqual(json.loads(state.request_path.read_text())['id'], request['id'])
        with self.assertRaisesRegex(ValueError, 'pairing'):
            validate_marker(marker, self.worklist)

    def test_uninstalled_worker_preserves_read_only_compatibility(self):
        with patch('src.automation.scheduling.research_pause.installed_compatible', return_value=False):
            _, _, receipt = self.submit()
        self.assertEqual(_payload(receipt)['result']['code'], 'scheduler_contract_not_installed')
        self.assertFalse(WorklistState(_REFERENCE).request_path.exists())

    def test_frozen_old_training_outcome_remains_queryable_after_new_marker(self):
        first, _, _ = self.submit()
        state = WorklistState(_REFERENCE)
        run_id = 'c' * 32
        state.save(status='success', revisions=state.revisions(_REFERENCE, worklist=self.worklist),
                   training_run_ids=[run_id])
        second, _, _ = self.submit()
        state.save(status='running', revisions=state.revisions(_REFERENCE, worklist=self.worklist))
        self.assertNotEqual(first['id'], second['id'])
        query = new_request(self.peer, 'training.status', parameters={'request_id': first['id']})
        value = _payload(accept(self.config, self.peer.sign('request', query)))['result']
        self.assertEqual(value['phase'], 'success')
        self.assertEqual(value['training_runs'], [run_id])
        from src.automation.backup_state_export import _training_history

        frozen = self.config.state / 'history.json'
        snapshot = _training_history(PATH.lc_machine, frozen)
        assert snapshot is not None
        self.assertEqual(snapshot.key, 'training/remote-request-history.json')
        history = json.loads(frozen.read_text())
        self.assertIn(first['id'], history['remote_intents'])
        self.assertEqual(history['remote_outcomes'][first['id']]['status'], 'success')


    def test_explicit_dependency_and_denied_extra_parameters(self):
        self.plans[_PLAN]['prerequisites'] = {'after_maintenance': 'backfill_alpha158'}
        _, _, response = self.submit()
        self.assertEqual(_payload(response)['state'], 'succeeded')
        self.assertEqual(WorklistState.options(self.worklist, 'gru_day_new')['after_maintenance'], 'backfill_alpha158')
        with self.assertRaises(ValueError):
            new_request(self.peer, 'training.submit',
                        parameters={'plan': _PLAN, 'fingerprint': 'a' * 64, 'force': True})
