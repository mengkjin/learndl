"""Check off-line PIT evidence, logical notification retries and bounded transport."""
from __future__ import annotations

from contextlib import nullcontext
import csv
import gzip
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.ops.artifact_exchange import mail_spool
from src.ops.artifact_exchange.receiver import receive
from src.shared.artifact_config import Config
from src.proj.util.web import mail_notifications
from src.ops.financial_pit_report import deliver_scan, render_scan
from src.proj.util.web import emailer
from src.proj.util.web.emailer import Email

__all__ = ['FinancialPitReportTest']


class FinancialPitReportTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.outbox = self.root / 'outbox'
        self.enterContext(patch.object(emailer, 'PATH', SimpleNamespace(email_outbox=self.outbox)))
        self.host = SimpleNamespace(emailable=True)
        self.enterContext(patch.object(emailer, 'MACHINE', self.host))
        self.enterContext(patch.object(Email, 'sender', 'test@example.invalid'))
        self.enterContext(patch.object(Email, 'logger', Mock()))
        self.smtp = self.enterContext(patch.object(Email, '_deliver'))
        self.source = self.root / 'report.json'
        self.source.write_text(json.dumps({
            'identity': 'b' * 64, 'through': 20261225, 'checked': 7, 'partitions': 8,
            'errors': [{'table': 'indicator', 'period': 20201231, 'error': '<unknown> failed'}],
            'counts': {'conflicts': 1},
            'issues': [{'table': 'income', 'secid': 976, 'period': 20171231, 'from': 20210421,
                        'through': 20261225, 'kind': 'conflict', 'modes': ['standard', 'general'],
                        'fields': ['=evil', '</script><script>evil()'], 'candidates': ['c' * 64, 'd' * 64],
                        'blocking': True, 'rows': [{'ebit': 0}, {'ebit': None}]}]}))

    def _record(self):
        metadata, = self.outbox.glob('.notifications/*/notification.json')
        return json.loads(metadata.read_text())

    def test_offline_archive_complete_and_incomplete(self):
        page, ledger, evidence = render_scan(self.root)
        self.assertFalse(self.outbox.exists())
        self.assertIn('检查未完成', page.read_text())
        self.assertIn('&lt;unknown&gt;', page.read_text())
        self.assertNotIn('</script><script>evil', page.read_text())
        with ledger.open(encoding='utf-8-sig') as stream:
            entry, = csv.DictReader(stream)
        self.assertEqual(entry['secid'], '000976')
        self.assertTrue(entry['fields'].startswith("'=evil"))
        self.assertEqual(gzip.decompress(evidence.read_bytes()), self.source.read_bytes())
        report = json.loads(self.source.read_text())
        report.update(errors=[], issues=[], checked=7)
        self.source.write_text(json.dumps(report))
        render_scan(self.root)
        self.assertIn('检查未完成', page.read_text())
        report['checked'] = 8
        report['coverage'] = {'balance': [19970331, 19970630, 19971231], 'cashflow': [19981231]}
        self.source.write_text(json.dumps(report))
        render_scan(self.root)
        self.assertIn('预检 · 通过', page.read_text())
        self.assertIn('期间缺季 19970930', page.read_text())
        self.assertIn('cashflow · 1 期 · 19981231–19981231 · 期间缺季 无', page.read_text())

    def test_handoff_survives_interrupted_enqueue_and_archive_sync(self):
        with patch.object(Email, '_enqueue', side_effect=OSError('interrupted')), self.assertRaises(OSError):
            deliver_scan(self.root)
        self.assertFalse(Email._pending_outbox())
        with patch.object(Email, 'message', side_effect=AssertionError('rebuilt instead of retry')):
            deliver_scan(self.root)
            deliver_scan(self.root)
        self.smtp.assert_not_called()
        self.assertEqual(len(Email._pending_outbox()), 1)
        self.assertEqual(self._record()['task'], 'continuous_maintenance')
        self.assertEqual(Email.retry_pending()['sent'], 1)
        deliver_scan(self.root)
        self.assertFalse(Email._pending_outbox())
        self.smtp.assert_called_once()
        share = self.root / 'share'
        (share / '.stfolder').mkdir(parents=True)
        publisher = Config(True, 'publisher', share, self.root / 'pub', self.root / 'server', source_host='server')
        receiver = Config(True, 'receiver', share, self.root / 'rec', self.root / 'local', source_host='local')
        result = mail_spool.deliver_pending(self.outbox, config=publisher)
        self.assertEqual(result['published'], 1, result)
        receive(receiver)
        local, = (self.root / 'local').rglob('*-financial-pit-report.json.gz')
        self.assertEqual(gzip.decompress(local.read_bytes()), self.source.read_bytes())

    def test_archive_only_keeps_its_original_decision(self):
        self.host.emailable = False
        with patch.object(emailer, '_get_email_setting', side_effect=AssertionError('credentials read')):
            deliver_scan(self.root)
        self.host.emailable = True
        deliver_scan(self.root)
        self.assertEqual(self._record()['smtp_status'], 'disabled')
        self.assertFalse(Email._pending_outbox())
        self.smtp.assert_not_called()

    def test_missing_attachment_busy_queue_and_archive_failure_are_retryable(self):
        with patch.object(Email, '_outbox_lock', return_value=nullcontext(False)), self.assertRaises(OSError):
            deliver_scan(self.root)
        with patch.object(Email, 'message', return_value=Email.message('test', 'body')), self.assertRaises(OSError):
            deliver_scan(self.root)
        with patch.object(Email, 'retain_notification', return_value=None), self.assertRaises(OSError):
            deliver_scan(self.root)
        self.assertFalse(Email._pending_outbox())
        deliver_scan(self.root)
        self.assertEqual(len(Email._pending_outbox()), 1)
        revised = json.loads(self.source.read_text())
        revised.update(errors=[], checked=8)
        self.source.write_text(json.dumps(revised))
        deliver_scan(self.root)
        self.assertEqual(len(Email._pending_outbox()), 2)
        self.smtp.assert_not_called()

    @unittest.skipUnless(shutil.which('7zz') or shutil.which('7z'), 'requires 7-Zip')
    def test_oversize_splits_only_transport_copy(self):
        report = json.loads(self.source.read_text())
        report['issues'][0]['rows'][0]['evidence'] = random.Random(42).randbytes(36_000).hex()
        self.source.write_text(json.dumps(report))
        deliver_scan(self.root)
        limit = 24_000
        with patch.object(Email, 'max_message_bytes', limit):
            stats = Email.retry_pending()
        self.assertGreater(stats['sent'], 1, stats)
        self.assertEqual(stats['remaining'], 0)
        payload, = self.outbox.glob('.archive/*/payload/manifest.json')
        manifest = json.loads(payload.read_text())
        self.assertTrue(all(item['mime_bytes'] <= limit for item in manifest['messages']))
        self.assertTrue(manifest['attachments'][-1]['volumes'])
        saved = mail_notifications.retained_message(self.outbox, self._record()['notification_id'])
        assert saved is not None
        part, = [p for p in saved.walk() if p.get_filename() == 'financial-pit-report.json.gz']
        payload_bytes = part.get_payload(decode=True)
        assert isinstance(payload_bytes, bytes)
        self.assertEqual(gzip.decompress(payload_bytes), self.source.read_bytes())
