"""Saved IC, diagnostic redaction and durable two-ended report publication tests."""
from __future__ import annotations

from collections.abc import Sequence
import json
import os
import shutil
from pathlib import Path
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src.shared.artifact_config import Config
from src.ops.artifact_exchange.receiver import receive
from src.ops.remote_operations import report_content, reports
from src.ops.remote_operations.protocol import Pairing, ProtocolError, Request, new_request
from src.ops.remote_operations.paths import receipt_database
from src.ops.remote_operations.service import accept
from src.ops.scheduling import config as scheduling_config
from src.ops.scheduling.run_store import RunStore
from src.proj import PATH
from src.shared.file_ops import atomic_json
from src.shared.model_provenance import metadata_path

__all__ = ['RemoteReportsTest']

_LEFT = {'model': 'nn@gru@sample_A', 'build': 'build20261201.120000.0', 'fingerprint': 'a' * 32}
_RIGHT = {'model': 'nn@gru@sample_B', 'build': 'build20261202.120000.0', 'fingerprint': 'b' * 32}
_RUN = 'c' * 32


class RemoteReportsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.server = Config(enabled=True, role='publisher', source_host='srv', state=self.root / 'server',
                             shared_root=self.root / 'share', results=self.root / 'reports')
        self.receiver = Config(enabled=True, role='receiver', source_host='mac', state=self.root / 'receiver',
                               shared_root=self.server.shared_root, results=self.root / 'archive')
        pair = self.server.state / 'remote_operations_peer.json'
        atomic_json(pair, {'client': 'mac', 'server': 'srv', 'actor': 'codex', 'role': 'codex',
                           'generation': '1' * 32, 'key': os.urandom(32).hex()})
        pair.chmod(0o600)
        self.peer = Pairing.load(self.server)
        self.server.shared_root.mkdir()
        for item in (patch.object(PATH, 'rslt_custom', self.server.results / 'custom'),
                     patch.object(PATH, 'model', self.root / 'models'),
                     patch.object(PATH, 'model_nn', self.root / 'models' / 'nn'),
                     patch.object(scheduling_config, 'runtime_dir', return_value=self.root / 'scheduling'),
                     patch.object(Config, 'load', return_value=self.server),
                     patch.object(reports, '_enabled', return_value=True)):
            item.start()
            self.addCleanup(item.stop)

    def _send(self, name: str, parameters: dict[str, object]) -> tuple[Request, dict]:
        request = new_request(self.peer, name, parameters=parameters)
        envelope = self.peer.sign('request', request)
        payload = accept(self.server, envelope)['payload']
        assert isinstance(payload, dict)
        return request, payload

    def _report(self, reference: dict, dates: list[int], values: Sequence[float | None]) -> Path:
        base = PATH.model / 'nn' / reference['model'].removeprefix('nn@')
        results = base / 'results'
        results.mkdir(parents=True)
        source = results / 'detailed_alpha_data.xlsx'
        data = pd.DataFrame({'factor_name': 'best', 'benchmark': 'market', 'date': dates, 'ic': values})
        with pd.ExcelWriter(source) as book:
            data.to_excel(book, sheet_name='factor@ic_curve', index=False)
        prop = metadata_path(base, 'property.jsonl')
        prop.parent.mkdir()
        prop.write_text(json.dumps({'kind': 'build', 'name': reference['build'], 'fingerprint': reference['fingerprint']})
                        + '\n' + json.dumps({'kind': 'last_test', 'status': 'success'}) + '\n')
        return base

    def test_ic_uses_existing_metric_semantics_and_rejects_changed_source(self):
        self._report(_LEFT, [20261201, 20261202, 20261203], [.1, .2, .3])
        base = self._report(_RIGHT, [20261202, 20261203, 20261204], [.4, .6, None])
        parameters = {'left': _LEFT, 'right': _RIGHT}
        value = report_content.ic_summary(parameters)
        self.assertEqual(value['common_dates'], 2)
        assert isinstance(value['builds'], list)
        self.assertAlmostEqual(value['builds'][0]['ic_mean'], .25)
        self.assertAlmostEqual(value['builds'][1]['ic_mean'], .50)
        with self.assertRaisesRegex(ValueError, 'no_common_dates'):
            report_content.ic_summary({**parameters, 'start': 20270101})
        prop = metadata_path(base, 'property.jsonl')
        prop.write_text(prop.read_text().replace(_RIGHT['fingerprint'], 'd' * 32))
        with self.assertRaisesRegex(ValueError, 'source_build_replaced'):
            report_content.ic_summary(parameters)

    def test_local_archive_requires_exact_build_and_fingerprint(self):
        for reference, values in ((_LEFT, [.1, .2]), (_RIGHT, [.2, .3])):
            model = self._report(reference, [20261201, 20261202], values)
            target = self.receiver.results / 'external/models/srv' / reference['model'] / reference['build']
            target.mkdir(parents=True)
            shutil.copytree(model / 'results', target / 'results')
            atomic_json(target / 'build.json', {'host': 'srv', 'model': reference['model'], 'status': 'success',
                                              'build': {'name': reference['build'], 'fingerprint': reference['fingerprint']}})
        local = report_content.local_ic_summary(self.receiver, 'srv', {'left': _LEFT, 'right': _RIGHT})
        assert local is not None
        self.assertEqual(local['common_dates'], 2)
        self.assertIsNone(report_content.local_ic_summary(self.receiver, 'other', {'left': _LEFT, 'right': _RIGHT}))

    def test_diagnostic_omits_credentials_and_untrusted_paths(self):
        directory = self.root / 'scheduling'
        store = RunStore(directory / 'runs.sqlite')
        log = directory / 'worker.log'
        log.write_text('CUDA out of memory. API token=secret-fixture\nuser path=/tmp/private\n')
        store.put({'id': _RUN, 'phase': 'error', 'returncode': 1, 'log_path': str(log)})
        record = report_content.diagnostic(self.server, _RUN)
        self.assertIn('cuda_out_of_memory', json.dumps(record))
        self.assertNotIn('secret-fixture', json.dumps(record))
        self.assertNotIn('/tmp/private', json.dumps(record))
        store.put({'id': _RUN, 'phase': 'error', 'log_path': str(self.root / 'unauthorized')})
        self.assertEqual(report_content.diagnostic(self.server, _RUN)['logs'], [{'unavailable': True}])
        with self.assertRaises(ValueError):
            report_content.diagnostic(self.server, 'd' * 32)

    def test_transfer_failure_reuses_frozen_result_and_real_receiver_receipt(self):
        request, ack = self._send('diagnostic.collect', {'run_id': _RUN})
        identity = request['id']
        self.assertEqual(ack['result']['code'], 'report_registered')
        produced = {'code': 'run_diagnostic', 'run_id': _RUN, 'logs': []}

        def simulate_child(argv, **kwargs):
            return subprocess.CompletedProcess(argv, reports._compute(self.server, identity))

        with (patch.object(reports.subprocess, 'run', side_effect=simulate_child) as worker,
              patch.object(report_content, 'diagnostic', return_value=produced) as diagnose):
            self.assertEqual(reports.worker(self.server), 0)
            _, status = self._send('report.status', {'request_id': identity})
            self.assertEqual(status['result']['phase'], 'prepared')
            self.assertIsNone(reports.received_report(self.receiver, 'srv', status['result']))
            (self.server.shared_root / '.stfolder').mkdir()
            with sqlite3.connect(receipt_database(self.server)) as db:
                db.execute('UPDATE remote_report SET updated=0')
            self.assertEqual(reports.worker(self.server), 0)
            worker.assert_called_once()
            diagnose.assert_called_once()
        _, status = self._send('report.status', {'request_id': identity})
        self.assertEqual(status['result']['phase'], 'published')
        self.assertIsNone(reports.received_report(self.receiver, 'srv', status['result']))
        receive(self.receiver)
        self.assertEqual(reports.received_report(self.receiver, 'srv', status['result']), produced)
        self.assertIsNone(reports.received_report(self.receiver, 'another', status['result']))

    def test_training_package_acknowledgement_requires_matching_local_index(self):
        artifact = 'd' * 32
        venue = self.receiver.results / 'external/models/srv' / _LEFT['model'] / _LEFT['build']
        receipt = self.receiver.state / 'received' / (artifact + '.json')
        status = {'published_artifacts': [{'artifact_id': artifact, 'build': _LEFT['build']}]}
        self.assertFalse(reports.training_deliveries(self.receiver, 'srv', status)[0]['mac_received'])
        atomic_json(receipt, {'id': artifact, 'target': str(venue)})
        atomic_json(venue / 'build.json', {'host': 'srv', 'build': {'name': _LEFT['build']}})
        self.assertTrue(reports.training_deliveries(self.receiver, 'srv', status)[0]['mac_received'])
        self.assertFalse(reports.training_deliveries(self.receiver, 'other', status)[0]['mac_received'])

    def test_report_helper_is_an_ordinary_bounded_auxiliary_service(self):
        import sys
        from src.ops.scheduling.installer import build_plan, validate_unit

        settings = scheduling_config.load_config(PATH.conf / 'automation', 'mengkjin-server')
        settings['watchdog']['jobs']['remote_reports']['interval_seconds'] = 300
        plan = build_plan(settings, PATH.main, Path(sys.executable), inspect=False)
        self.assertIn('OnUnitInactiveSec=300s', plan['units']['learndl-aux-remote-reports.timer'])
        unit = 'learndl-aux-remote-reports.service'
        service = plan['units'][unit]
        validate_unit(unit, service)
        self.assertIn('NoNewPrivileges=true', service)
        self.assertIn('MemoryMax=1G', service)
        self.assertEqual(plan['config']['process_contracts']['queue'], 3)

    def test_signed_parameters_do_not_allow_files_or_prediction_controls(self):
        with self.assertRaises(ProtocolError):
            new_request(self.peer, 'diagnostic.collect', parameters={'run_id': _RUN, 'path': '/private'})
        with self.assertRaises(ProtocolError):
            new_request(self.peer, 'analysis.ic', parameters={'left': _LEFT, 'right': _RIGHT, 'analyze_pred': True})
