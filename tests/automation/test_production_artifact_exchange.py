"""Production deliveries use the shared outbox and the receiver's native layout."""
import io
import json
import os
import tempfile
import unittest
import zipfile
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from src.ops.artifact_exchange import core, production, production_sync, receiver
from src.ops.artifact_exchange.receiver import receive
from src.shared.artifact_config import Config
from src.shared.file_ops import file_sha256


class ProductionArtifactExchangeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.sender_root = self.root / 'server'
        self.receiver_root = self.root / 'mac'
        self.shared = self.root / 'shared'
        (self.shared / '.stfolder').mkdir(parents=True)
        self.sender = self.config(self.sender_root, 'publisher', 'server')
        self.receiver = self.config(self.receiver_root, 'receiver', 'mac')

    def config(self, root, role, host):
        return Config(enabled=True, role=role, shared_root=self.shared,
                      state=root / 'state', results=root / 'results', source_host=host)

    def file(self, name, data, stamp):
        path = self.sender_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.utime(path, ns=(stamp, stamp))
        return path

    @contextmanager
    def reconciliation_env(self):
        missing = self.sender_root / 'missing'
        # Keep the shared PATH class intact for modules first imported during reconciliation.
        with (patch.object(production, 'publisher', return_value=(self.sender, self.sender_root)),
              patch('src.res.model.lifecycle.state.LifecycleState.registrations', return_value=[]),
              patch.multiple('src.proj.PATH', pred=self.sender_root / 'data', trade_port=missing,
                             fmp_port=missing, fmp_acc=missing, rslt_trade=missing)):
            yield

    def test_standalone_and_managed_accounts_reach_the_receiver_after_save(self):
        from unittest.mock import Mock
        from src.proj.util.script.task_context import CURRENT_TASK
        from src.res.portfolio import AccountConfig, PortfolioAccount
        from src.res.services import batch_outputs

        account = PortfolioAccount([0.1, 0.2], config=AccountConfig(name='example'))
        first = Path('results/trade/tracking/example/account.tar')
        second = Path('data/Export/factor_model_account/example/account.tar')
        active = (self.sender, self.sender_root)
        with patch.object(production, 'publisher', return_value=active):
            account.save(self.sender_root / first, async_save=False)
            [single] = receive(self.receiver)
            self.assertEqual(single['installed'], 1)
            owner = Mock()
            token = CURRENT_TASK.set(owner)
            try:
                with self.assertRaisesRegex(RuntimeError, 'interrupted'), batch_outputs():
                    account.save(self.sender_root / second, async_save=True)
                    self.assertEqual(receive(self.receiver), [])
                    raise RuntimeError('interrupted')
                owner.logger.note.assert_called_once()
            finally:
                CURRENT_TASK.reset(token)
            [managed] = receive(self.receiver)
            self.assertEqual(managed['installed'], 1)
            self.assertIsNone(production._SAVES.get())
        for name in (first, second):
            self.assertEqual((self.receiver_root / name).read_bytes(), (self.sender_root / name).read_bytes())

    def test_reconciliation_skips_inventory_when_disabled_or_retry_locked(self):
        with patch.object(production_sync, '_inventory') as inventory:
            with patch.object(production, 'publisher', return_value=None):
                self.assertEqual(production_sync.sync_current(), [])
            with patch.object(production, 'publisher', return_value=(self.sender, self.sender_root)), \
                    core.locked(self.sender, 'publish'):
                [outcome] = production_sync.sync_current()
                self.assertEqual(outcome['status'], 'failed')
            inventory.assert_not_called()

    def test_mixed_outputs_restore_to_native_paths_once(self):
        stamp = 1_700_000_000_123_456_789
        names = [
            'models/nn/gru@daily/configs/model.yaml',
            'models/nn/gru@daily/archive/0/20261123/best/state_dict.pt',
            'data/Export/model_prediction/gru_V1/2026/gru_V1.20261124.feather',
            'data/Export/trading_portfolio/use_daily/use_daily.20261124.feather',
            'data/Export/factor_model_port/gru_V1/gru_V1.20261124.feather',
            'data/Export/factor_model_account/gru_V1/top.csi500.tar',
            'results/trade/backtest/use_daily.backtest/portfolio/use_daily.backtest.20261124.feather',
            'results/trade/tracking/use_daily/use_daily_analytic_data.xlsx',
            'results/trade/trading_ports/trading_ports.20261124.csv',
        ]
        workbook = io.BytesIO()
        with zipfile.ZipFile(workbook, 'w') as archive:
            archive.writestr('xl/workbook.xml', '<workbook/>')
        paths = [self.file(name, workbook.getvalue() if name.endswith('.xlsx') else name.encode(), stamp + i)
                 for i, name in enumerate(names)]
        [record] = production.publish(paths, self.sender, self.sender_root)
        self.assertEqual(record['status'], 'published')
        self.assertEqual(record['route'], 'production/server')
        self.assertEqual(production.publish(paths, self.sender, self.sender_root), [])

        [received] = receive(self.receiver)
        self.assertEqual(received['installed'], len(names))
        self.assertNotIn('files', received)
        receipt = json.loads((self.receiver.state / 'received' / (record['id'] + '.json')).read_text())
        details = {item['path']: item for item in receipt['files']}
        self.assertCountEqual(details, names)
        self.assertEqual(list(self.sender.inbox.rglob('*.transfer.zip')), [])
        for i, name in enumerate(names):
            with self.subTest(name=name):
                target = self.receiver_root / name
                self.assertEqual(target.read_bytes(), paths[i].read_bytes())
                self.assertEqual(target.stat().st_mtime_ns, stamp + i)
                self.assertEqual(details[name], {'path': name, 'mtime_ns': stamp + i, 'action': 'installed',
                                                 'size': target.stat().st_size, 'sha256': file_sha256(target)})

    def test_late_package_and_local_newer_file_cannot_roll_back(self):
        name = 'data/Export/trading_portfolio/use_daily/use_daily.20261124.feather'
        stamp = 1_700_000_000_000_000_000
        old = self.file(name, b'old', stamp)
        [first] = production.publish([old], self.sender, self.sender_root)
        new = self.file(name, b'new', stamp + 1)
        [second] = production.publish([new], self.sender, self.sender_root)
        folder = self.sender.inbox / first['route']
        receiver._receive(folder / second['filename'], self.receiver)
        outcome = receiver._receive(folder / first['filename'], self.receiver)
        self.assertEqual(outcome['retained'], 1)
        receipt = json.loads((self.receiver.state / 'received' / (first['id'] + '.json')).read_text())
        self.assertEqual(receipt['files'][0]['action'], 'newer_local')
        target = self.receiver_root / name
        self.assertEqual(target.read_bytes(), b'new')

        target.write_bytes(b'local')
        os.utime(target, ns=(stamp + 10, stamp + 10))
        latest = self.file(name, b'remote', stamp + 2)
        production.publish([latest], self.sender, self.sender_root)
        [result] = receive(self.receiver)
        self.assertEqual(result['retained'], 1)
        self.assertEqual(target.read_bytes(), b'local')

    def test_busy_publication_can_be_traced_to_reconciled_receipt(self):
        name = 'data/Export/model_prediction/gru_V1/2026/gru_V1.20261124.feather'
        path = self.file(name, b'prediction', 1_700_000_000_000_000_000)
        active = (self.sender, self.sender_root)
        with patch('src.ops.artifact_exchange.delivery_log.delivery_log') as log:
            for lock in ('production-publish', 'publish'):
                with self.subTest(lock=lock), core.locked(self.sender, lock):
                    production._publish_safe([(path, True)], active)
                    warning = log.call_args.args[0]
                    self.assertIn(f'busy: {lock}.lock', warning)
                    self.assertIn(name, warning)
                    self.assertNotIn(str(self.root), warning)
                    self.assertFalse((self.sender.state / 'production_published.json').exists())
            attempts = [json.loads(p.read_text()) for p in (self.sender.state / 'production_attempts').glob('*.json')]
            self.assertEqual(len(attempts), 2)
            for attempt in attempts:
                self.assertIsNone(attempt['package_id'])
                self.assertEqual(attempt['files'], [{'path': name, 'mtime_ns': path.stat().st_mtime_ns,
                                                     'size': path.stat().st_size}])
            with self.reconciliation_env():
                production_sync.sync_current_safe()
            [received] = receive(self.receiver)
            self.assertIn(received['id'], log.call_args.args[0])
            receipt = json.loads((self.receiver.state / 'received' / (received['id'] + '.json')).read_text())
            self.assertEqual(receipt['files'][0]['path'], name)
            for key in ('path', 'mtime_ns', 'size'):
                self.assertEqual(receipt['files'][0][key], attempts[0]['files'][0][key])
            links = [json.loads(p.read_text()) for p in (self.sender.state / 'production_recovered').glob('*/*.json')]
            self.assertEqual(len(links), 2)
            for link in links:
                self.assertEqual(link['package_id'], received['id'])
                self.assertEqual(link['files'][0]['sha256'], receipt['files'][0]['sha256'])

    def test_reconciliation_does_not_match_a_newer_version_of_the_same_path(self):
        name = 'data/Export/model_prediction/gru_V1/2026/gru_V1.20261124.feather'
        path = self.file(name, b'old', 1_700_000_000_000_000_000)
        with (patch('src.ops.artifact_exchange.delivery_log.delivery_log'),
              core.locked(self.sender, 'production-publish')):
            production._publish_safe([(path, True)], (self.sender, self.sender_root))
        self.file(name, b'new', 1_700_000_000_000_000_001)
        production.publish([path], self.sender, self.sender_root)
        production._link_recovered_attempts(self.sender)
        self.assertFalse((self.sender.state / 'production_recovered').exists())

    def test_recovery_links_survive_completed_publication_in_another_process(self):
        name = 'data/Export/model_prediction/gru_V1/2026/gru_V1.20261124.feather'
        path = self.file(name, b'prediction', 1_700_000_000_000_000_000)
        with patch('src.ops.artifact_exchange.delivery_log.delivery_log'):
            (self.shared / '.stfolder').rmdir()
            production._publish_safe([(path, True)], (self.sender, self.sender_root))
            (self.shared / '.stfolder').mkdir()
            [published] = production.publish([path], self.sender, self.sender_root)
            self.assertEqual(production.publish([path], self.sender, self.sender_root), [])
            production._link_recovered_attempts(self.sender)
            production._link_recovered_attempts(self.sender)
        [link] = (self.sender.state / 'production_recovered').glob('*/*.json')
        receipt = json.loads(link.read_text())
        self.assertEqual(receipt['package_id'], published['id'])
        self.assertEqual(receipt['files'][0]['sha256'], file_sha256(path))

    def test_reconciliation_retries_each_prepared_version_once_and_keeps_success_on_lock_contention(self):
        name = 'data/Export/model_prediction/gru_V1/2026/gru_V1.20261124.feather'
        path = self.file(name, b'prediction', 1_700_000_000_000_000_000)
        with self.reconciliation_env(), patch('src.ops.artifact_exchange.delivery_log.delivery_log'):
            marker = self.shared / '.stfolder'
            marker.rmdir()
            production._publish_safe([(path, True)], (self.sender, self.sender_root))
            with patch.object(core, '_send', wraps=core._send) as send:
                [failed] = production_sync.sync_current()
                send.assert_called_once()
            self.assertEqual(failed['status'], 'failed')
            marker.mkdir()
            with core.locked(self.sender, 'production-publish'):
                published, busy = production_sync.sync_current()
            self.assertEqual(published['id'], failed['id'])
            self.assertEqual(published['status'], 'published')
            self.assertIn('production-publish.lock', busy['error'])
            other = 'data/Export/model_prediction/gru_V1/2026/gru_V1.20261125.feather'
            other_path = self.file(other, b'next day', 1_700_000_000_000_000_001)
            [next_day] = production.publish([path, other_path], self.sender, self.sender_root)
            manifest = next_day['manifest']
            assert isinstance(manifest, dict)
            self.assertEqual([item['path'] for item in manifest['files']], [f'production/{other}'])
        links = [json.loads(p.read_text()) for p in (self.sender.state / 'production_recovered').glob('*/*.json')]
        self.assertEqual([link['package_id'] for link in links], [published['id']] * 2)

    def test_reconciliation_does_not_regroup_when_prepared_retry_is_locked(self):
        with self.reconciliation_env(), core.locked(self.sender, 'publish'):
            with patch.object(production, 'publish') as publish:
                [outcome] = production_sync.sync_current()
        publish.assert_not_called()
        self.assertIn('publish.lock', outcome['error'])

    def test_already_current_file_is_not_a_new_install(self):
        name = 'data/Export/model_prediction/gru_V1/2026/gru_V1.20261124.feather'
        stamp = 1_700_000_000_000_000_000
        path = self.file(name, b'prediction', stamp)
        target = self.receiver_root / name
        target.parent.mkdir(parents=True)
        target.write_bytes(path.read_bytes())
        os.utime(target, ns=(stamp, stamp))
        production.publish([path], self.sender, self.sender_root)
        [received] = receive(self.receiver)
        receipt = json.loads((self.receiver.state / 'received' / (received['id'] + '.json')).read_text())
        self.assertEqual(receipt['files'][0]['action'], 'identical')
        self.assertEqual(receipt['installed'], 0)

    def test_unpublished_snapshot_retries_after_missing_share_marker(self):
        name = 'data/Export/model_prediction/gru_V1/2026/gru_V1.20261124.feather'
        path = self.file(name, b'complete', 1_700_000_000_000_000_000)
        (self.shared / '.stfolder').rmdir()
        with patch('src.ops.artifact_exchange.delivery_log.delivery_log') as log:
            production._publish_safe([(path, True)], (self.sender, self.sender_root))
        [path_attempt] = (self.sender.state / 'production_attempts').glob('*.json')
        attempt = json.loads(path_attempt.read_text())
        self.assertEqual(attempt['status'], 'failed')
        self.assertIn(attempt['package_id'], log.call_args.args[0])
        self.assertEqual(attempt['files'][0]['sha256'], file_sha256(path))
        self.assertFalse((self.sender.state / 'production_published.json').exists())
        (self.shared / '.stfolder').mkdir()
        [retried] = core.retry(self.sender, category='production')
        self.assertEqual(retried['status'], 'published')
        self.assertEqual(retried['id'], attempt['package_id'])
        receive(self.receiver)
        self.assertEqual((self.receiver_root / name).read_bytes(), b'complete')

    def test_receiver_rejects_unsafe_but_well_formed_production_member(self):
        name = 'data/Export/model_prediction/gru_V1/2026/gru_V1.20261124.feather'
        path = self.file(name, b'payload', 1_700_000_000_000_000_000)
        [record] = production.publish([path], self.sender, self.sender_root)
        archive = self.sender.inbox / record['route'] / record['filename']
        with zipfile.ZipFile(archive) as source:
            manifest = json.loads(source.read('manifest.json'))
            content = source.read('payload/production/' + name)
        forbidden = 'production/configs/strategy/trading_port.yaml'
        manifest['artifacts'][0]['paths'] = [forbidden]
        manifest['files'][0]['path'] = forbidden
        with zipfile.ZipFile(archive, 'w') as output:
            output.writestr('manifest.json', json.dumps(manifest))
            output.writestr('payload/' + forbidden, content)
        [result] = receive(self.receiver)
        self.assertEqual(result['status'], 'failed')
        self.assertTrue(archive.is_file())
        self.assertFalse((self.receiver_root / 'configs').exists())

    def test_only_completed_saves_and_final_model_files_are_selected(self):
        name = 'data/Export/factor_model_account/gru/top.tar'
        pending = Future()
        failed = Future()
        failed.set_result(False)
        with patch.object(production, '_publisher_safe', return_value=(self.sender, self.sender_root)):
            @production.batched
            def operation():
                path = self.sender_root / name
                production.saved(path, pending)
                production.saved(path.with_name('failed.tar'), failed)
                self.assertFalse(list(self.sender.inbox.rglob('*.transfer.zip')))
                self.file(name, b'closed', 1_700_000_000_000_000_000)
                pending.set_result(True)
            operation()
        receive(self.receiver)
        self.assertEqual((self.receiver_root / name).read_bytes(), b'closed')

        base = self.sender_root / 'models/nn/gru@daily'
        files = ['archive/0/20261123/best/state_dict.pt', 'archive/0/20261123/best/boost_head.pt',
                 'configs/model.yaml', 'configs/algo.gru.yaml']
        for path in [*files, 'archive/0/20261123/best/attempt1/state_dict.pt', 'checkpoint/state_dict.pt']:
            self.file((base / path).relative_to(self.sender_root).as_posix(), b'file', 1_700_000_000_000_000_000)
        self.assertCountEqual([path.relative_to(base).as_posix() for path in production.model_files(base)], files)
        with patch.object(production, 'sandboxed', return_value=True):
            self.assertEqual(production.publish(production.model_files(base), self.sender, self.sender_root), [])

    def test_unclosed_report_is_left_for_the_next_reconciliation(self):
        name = 'results/trade/tracking/use_daily/use_daily_analytic_plot.pdf'
        stamp = 1_700_000_000_000_000_000
        path = self.file(name, b'%PDF-1.7\nincomplete', stamp)
        self.assertEqual(production.publish([path], self.sender, self.sender_root), [])
        path = self.file(name, b'%PDF-1.7\nbody\n%%EOF\n', stamp + 1)
        self.assertEqual(production.publish([path], self.sender, self.sender_root)[0]['status'], 'published')
