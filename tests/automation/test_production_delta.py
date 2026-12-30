"""Exercise the complete private snapshot, shared package and account receiver path."""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

from src.ops.artifact_exchange import core, production
from src.ops.artifact_exchange.receiver import receive
from src.shared.artifact_config import Config
from src.shared.file_ops import file_sha256
from src.ops.artifact_exchange.binary_delta import encode_delta, restore_delta

__all__ = []


class AccountDeltaTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        shared = root / 'share'
        (shared / '.stfolder').mkdir(parents=True)
        self.sender = Config(enabled=True, role='publisher', source_host='srv', shared_root=shared,
                             state=root / 'sender/state', results=root / 'sender/results')
        self.receiver = Config(enabled=True, role='receiver', source_host='mac', shared_root=shared,
                               state=root / 'receiver/state', results=root / 'receiver/results')
        self.name = 'data/Export/factor_model_account/gru/top.tar'
        self.source = self.sender.production / self.name
        self.target = self.receiver.production / self.name
        self.source.parent.mkdir(parents=True)
        self.data = random.Random(555).randbytes(512 * 1024)
        self.stamp = 1_700_000_000_000_000_000

    def publish(self, data: bytes, resumed=True):
        self.source.write_bytes(data)
        self.stamp += 100_000
        os.utime(self.source, ns=(self.stamp, self.stamp))
        [record] = production.publish([self.source], self.sender, self.sender.production,
                                      resumed=frozenset([self.name] if resumed else ()))
        self.assertEqual(record['status'], 'published')
        return record

    def receive(self):
        [result] = receive(self.receiver)
        self.assertEqual(result['status'], 'received', result)
        self.assertEqual(self.target.read_bytes(), self.source.read_bytes())
        self.assertEqual(self.stamp, self.target.stat().st_mtime_ns)
        return result

    def test_first_transfer_ack_required_then_increment_then_full_rebuild(self):
        self.assertNotIn('delta_key', self.publish(self.data)['manifest'])
        unconfirmed = self.publish(self.data + b'next')
        self.assertNotIn('delta_key', unconfirmed['manifest'])
        self.assertEqual([x['status'] for x in receive(self.receiver)], ['received', 'received'])
        record = self.publish(b'new header' + self.data[:-161] + b'end')
        archive = self.sender.inbox / record['route'] / record['filename']
        self.assertLess(archive.stat().st_size, len(self.data) // 3)
        with zipfile.ZipFile(archive) as z:
            self.assertIn('delta/production/' + self.name, z.namelist())
            self.assertNotIn('payload/production/' + self.name, z.namelist())
        self.receive()
        ack = self.receiver.state / 'received' / (record['id'] + '.json')
        [item] = json.loads(ack.read_text())['files']
        self.assertEqual(item['sha256'], file_sha256(self.source))
        self.assertEqual(item['size'], self.source.stat().st_size)
        self.assertEqual(production.publish([self.source], self.sender, self.sender.production), [])
        rebuilt = self.publish(b'new header' + self.data, resumed=False)
        self.assertNotIn('delta_key', rebuilt['manifest'])
        self.receive()

    def test_base_mismatch_requests_exact_frozen_file(self):
        self.publish(self.data)
        self.receive()
        record = self.publish(self.data + b'next')
        self.target.write_bytes(b'changed')
        os.utime(self.target, ns=(self.stamp - 1, self.stamp - 1))
        [failed] = receive(self.receiver)
        self.assertIn('requested full', failed['error'])
        self.assertEqual(self.target.read_bytes(), b'changed')
        self.assertFalse((self.receiver.state / 'received' / (record['id'] + '.json')).exists())
        self.source.write_bytes(b'later account')
        core.retry(self.sender, category='production')
        [done] = receive(self.receiver)
        self.assertEqual(done['status'], 'received', done)
        self.assertEqual(self.target.read_bytes(), self.data + b'next')
        core.retry(self.sender, category='production')
        self.assertFalse((self.sender.state / 'outbox' / record['outbox_key'] / record['id']).exists())

    def test_corrupt_patch_does_not_replace_account_or_commit_receipt(self):
        self.publish(self.data)
        self.receive()
        record = self.publish(self.data + b'next')
        archive = self.sender.inbox / record['route'] / record['filename']
        with zipfile.ZipFile(archive) as z:
            data = {name: z.read(name) for name in z.namelist()}
        manifest = json.loads(data['manifest.json'])
        manifest['files'][0]['sha256'] = '0' * 64
        data['manifest.json'] = json.dumps(manifest).encode()
        with zipfile.ZipFile(archive, 'w') as z:
            for name, content in data.items():
                z.writestr(name, content)
        [failure] = receive(self.receiver)
        self.assertIn('checksum mismatch', failure['error'])
        self.assertTrue(archive.is_file())
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertFalse((self.receiver.state / 'received' / (record['id'] + '.json')).exists())

    def test_newer_local_survives_missing_base(self):
        self.publish(self.data)
        self.receive()
        self.publish(self.data + b'next')
        self.target.write_bytes(b'newer')
        os.utime(self.target, ns=(self.stamp + 1, self.stamp + 1))
        [result] = receive(self.receiver)
        self.assertEqual(result['retained'], 1)
        self.assertEqual(self.target.read_bytes(), b'newer')

    def test_binary_codec_refuses_truncation_extra_data_and_oversize(self):
        new, delta, out = [self.source.with_suffix(s) for s in ('.new', '.delta', '.out')]
        self.source.write_bytes(self.data)
        new.write_bytes(self.data + b'end')
        self.assertTrue(encode_delta(self.source, new, delta))
        patch_bytes = delta.read_bytes()
        for invalid in [patch_bytes[:-1], patch_bytes + b'extra', b'bad']:
            delta.write_bytes(invalid)
            with self.assertRaises(ValueError):
                restore_delta(self.source, delta, out, new.stat().st_size)
            out.unlink(missing_ok=True)
        with self.assertRaises(ValueError):
            restore_delta(self.source, delta, out, 2 ** 34)

    def test_real_model_account_deploy_replaces_tail_then_rebuilds_in_full(self):
        import numpy as np
        import pandas as pd
        from src.res.model.evaluation import fmp_builder
        from src.res.portfolio import PortfolioAccount

        path = Mock()
        path.account_dir = self.source.parent
        path.fmp_dates = [20250103, 20250106]
        path.load_fmp.return_value = pd.DataFrame({'date': [20250103]})
        history = PortfolioAccount(np.random.default_rng(123).normal(0, .01, 12000))
        first = history.input.model_date >= 0
        dates = pd.bdate_range(end='2025-01-03', periods=int(first.sum()))
        history.input.loc[first, 'model_date'] = dates.strftime('%Y%m%d').astype(int)
        latest = history.input.model_date.max()
        changed = history.input.iloc[-1:].copy()
        changed['pf'] = .055
        port = Mock()
        port.account = PortfolioAccount(changed)
        active = self.sender, self.sender.production
        with (
            patch.object(production, 'publisher', return_value=active),
            patch.object(fmp_builder, 'parse_full_name', return_value={'benchmark': 'bm', 'lag': 0}),
            patch.object(fmp_builder, 'get_port_index', return_value={}),
            patch.object(fmp_builder, 'Benchmark'),
            patch.object(fmp_builder.Portfolio, 'from_dataframe', return_value=port),
            patch.object(fmp_builder.CALENDAR, 'updated', return_value=20250106),
        ):
            history.save(self.source, async_save=False)
            receive(self.receiver)
            builder = fmp_builder.ModelPortfolioBuilder(path)
            builder.account_manager.accounts['top'] = history
            with (
                patch.object(builder, 'account_last_model_dates', return_value={'top': latest}),
                patch.object(builder, 'account_last_end_dates', return_value={'top': 20250103}),
                patch.object(builder, 'iter_fmp_names', return_value=iter(['top'])),
                patch.object(builder, 'load_accounts'),
            ):
                builder.accounting(resume=True)
                [archive] = self.sender.inbox.rglob('*.transfer.zip')
                with zipfile.ZipFile(archive) as z:
                    self.assertIn('delta/production/' + self.name, z.namelist())
                [receipt] = receive(self.receiver)
                self.assertEqual(receipt['status'], 'received')
                self.assertEqual(file_sha256(self.target), file_sha256(self.source))
                merged = PortfolioAccount.load(self.target)
                self.assertEqual(len(merged.input), len(history.input))
                self.assertEqual(merged.input.iloc[-1].pf, .055)
                port.account = history
                builder.accounting(resume=False)
                [archive] = self.sender.inbox.rglob('*.transfer.zip')
                with zipfile.ZipFile(archive) as z:
                    self.assertIn('payload/production/' + self.name, z.namelist())
                [receipt] = receive(self.receiver)
                self.assertEqual(receipt['status'], 'received')
                self.assertEqual(file_sha256(self.target), file_sha256(self.source))

    def test_same_batch_rebuild_and_append_remain_full(self):
        self.publish(self.data)
        self.receive()
        with patch.object(production, 'publisher', return_value=(self.sender, self.sender.production)):
            with production.batch_outputs():
                self.source.write_bytes(self.data + b'rebuilt')
                production.saved(self.source)
                self.source.write_bytes(self.data + b'rebuilt then resumed')
                production.saved(self.source, resumed=True)
        [archive] = self.sender.inbox.rglob('*.transfer.zip')
        with zipfile.ZipFile(archive) as z:
            self.assertIn('payload/production/' + self.name, z.namelist())
        [result] = receive(self.receiver)
        self.assertEqual(result['status'], 'received')
        self.assertEqual(file_sha256(self.target), file_sha256(self.source))

    def test_stable_report_path_uses_delta_without_account_flag(self):
        self.name = 'results/trade/tracking/example/example_analytic_plot.pdf'
        self.source = self.sender.production / self.name
        self.target = self.receiver.production / self.name
        self.source.parent.mkdir(parents=True)
        self.publish(self.data + b'%%EOF', resumed=False)
        self.receive()
        next_report = self.publish(b'change' + self.data + b'%%EOF', resumed=False)
        self.assertIn('delta_key', next_report['manifest'])
        self.receive()

    def test_two_missing_bases_request_only_the_two_missing_files(self):
        paths = [self.source, self.source.with_name('b.tar'), self.source.with_name('c.tar')]
        names = [p.relative_to(self.sender.production).as_posix() for p in paths]
        targets = [self.receiver.production / n for n in names]
        for i, path in enumerate(paths):
            path.write_bytes(self.data + bytes([i]))
            os.utime(path, ns=(self.stamp, self.stamp))
        production.publish(paths, self.sender, self.sender.production)
        receive(self.receiver)
        for i, path in enumerate(paths):
            path.write_bytes(self.data + b'changed' + bytes([i]))
        [out] = production.publish(paths, self.sender, self.sender.production, resumed=frozenset(names))
        for target in targets[:2]:
            target.unlink()
        [failed] = receive(self.receiver)
        self.assertEqual(failed['status'], 'failed')
        self.assertEqual(targets[2].read_bytes(), self.data + bytes([2]))
        core.retry(self.sender, category='production')
        folder = self.sender.shared_root / 'runtime/member_delta/srv' / out['id']
        restored = [p.name for p in folder.iterdir() if len(p.name) == 64]
        self.assertCountEqual(restored, [file_sha256(p) for p in paths[:2]])
        [done] = receive(self.receiver)
        self.assertEqual(done['status'], 'received')
        self.assertEqual([file_sha256(p) for p in paths], [file_sha256(p) for p in targets])
