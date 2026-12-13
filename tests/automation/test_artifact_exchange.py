"""Delivery failures must never remove the only received copy."""
from __future__ import annotations
import os
import sqlite3
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch
from src.automation.artifact_exchange import ArtifactSpec, Config, publish_artifacts, receive
from src.automation.artifact_exchange.core import checked_entries, retry, locked
from src.automation.artifact_exchange.management import migration, service
from src.automation.artifact_exchange.research import analysis_specs
from src.api.learndl_monitor.experiment_archives import unpack_experiment

__all__ = [
    'ExchangeTest',
]


class ExchangeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        shared = self.root/'shared'
        shared.mkdir()
        (shared/'.stfolder').mkdir()
        self.pub = Config(True, 'publisher', shared, self.root/'publisher', self.root/'server_results')
        self.rec = Config(True, 'receiver', shared, self.root/'receiver', self.root/'results')
        self.source = self.root/'source'
        self.source.mkdir()
        (self.source/'comparison.pdf').write_bytes(b'%PDF sample')
        (self.source/'comparison.xlsx').write_bytes(b'xlsx sample')

    def publish(self, spec=None, run='run'):
        rows = publish_artifacts('research', run, [spec or ArtifactSpec(self.source)], config=self.pub)
        self.assertEqual(rows[0]['status'], 'published', rows)
        return next(self.pub.inbox.rglob('*.transfer.zip'))

    def test_report_round_trip_idempotency_and_original_retained(self):
        archive = self.publish()
        data = archive.read_bytes()
        result = receive(self.rec)[0]
        self.assertEqual(result['status'], 'received')
        target = Path(result['target'])
        self.assertEqual((target/'results/comparison.pdf').read_bytes(), b'%PDF sample')
        self.assertTrue((self.source/'comparison.pdf').exists())
        self.assertFalse(archive.exists())
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(data)
        self.assertEqual(receive(self.rec)[0]['target'], str(target))
        self.assertFalse(archive.exists())
        self.assertEqual(publish_artifacts('research', 'run', [ArtifactSpec(self.source)], config=self.pub)[0]['status'], 'published')
        self.assertFalse(archive.exists())

    def test_model_log_merge_survives_receipt_failure_and_replay(self):
        from src.automation.artifact_exchange import core
        from src.automation.artifact_exchange.model_builds import archived_builds

        fragment = self.source / 'train.md'
        fragment.write_text('## 2026-11-01 · run-one\n\n- epoch 0\n')
        spec = ArtifactSpec(fragment, category='model_training', experiment='nn@test', destination='run-log')
        archive = self.publish(spec, 'run-one')
        payload = archive.read_bytes()
        real_atomic = core.atomic_json

        def crash(path, value):
            if path.parent.name == 'received':
                raise OSError('simulated failure before receipt')
            return real_atomic(path, value)

        with patch.object(core, 'atomic_json', side_effect=crash):
            self.assertEqual(receive(self.rec)[0]['status'], 'failed')
        (target, _), = archived_builds(self.rec)
        log = target / 'logs/train.md'
        self.assertEqual(log.read_text(), fragment.read_text())
        self.assertEqual(Path(receive(self.rec)[0]['target']), target)
        self.assertFalse((target.parent / 'run_logs').exists())
        self.assertFalse((target / 'run-log').exists())
        self.assertEqual(log.read_text(), fragment.read_text())
        removed = log.with_suffix('.deleted')
        log.rename(removed)
        archive.parent.mkdir(parents=True)
        archive.write_bytes(payload)
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        self.assertFalse(log.exists())
        fragment.write_text('## 2026-11-02 · run-two\n\n- epoch 0\n')
        self.publish(spec, 'run-two')
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        self.assertEqual(log.read_text(), fragment.read_text())

    def test_model_snapshot_uses_only_current_html_and_complete_log(self):
        from types import SimpleNamespace
        from src.automation.artifact_exchange.research import model_run
        from src.proj import PATH

        class BasePath:
            full_name = 'nn@test'

            def __call__(self, *parts):
                return model.joinpath(*parts)

            def rslt(self, *parts):
                return self('results', *parts)

            def snapshot(self, name):
                return self('snapshot', name)

        class Catcher:
            def __init__(self, title):
                self.output: Path | None = None

            def set_export_files(self, path):
                self.output = path

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                assert self.output is not None
                self.output.parent.mkdir(parents=True)
                self.output.write_text('current HTML')

        model = self.root / 'model'
        base = BasePath()
        base.rslt().mkdir(parents=True)
        (base.rslt() / 'testing_output.html').write_text('stale HTML')
        trainer = SimpleNamespace(config=SimpleNamespace(base_path=base), base_path=base,
                                  model_html_title='Test', callback=SimpleNamespace(callbacks=[]))
        first, second = '1' * 32, '2' * 32
        with patch.object(PATH, 'lc_machine', self.root / 'machine'), \
                patch('src.automation.artifact_exchange.core.Config.load', return_value=self.pub), \
                patch('src.proj.util.catcher.HtmlCatcher', Catcher), patch('src.proj.Save.async_wait_all'):
            trainer.training_run = SimpleNamespace(run_id=first)
            with model_run(trainer):
                log = base('logs', 'test.md')
                log.parent.mkdir(exist_ok=True)
                log.write_text(f'## test · {first}\n20261116–20261117\n')
            trainer.model_html_title = None
            trainer.training_run = SimpleNamespace(run_id=second)
            with model_run(trainer), log.open('a') as stream:
                stream.write(f'## test · {second}\nno new dates\n')
        received = receive(self.rec)
        self.assertEqual([row['status'] for row in received], ['received', 'received'])
        self.assertEqual(received[0]['target'], received[1]['target'])
        target = Path(received[0]['target'])
        files = list(target.rglob('*.html'))
        self.assertEqual([path.name for path in files], [first + '.html'])
        self.assertEqual(files[0].read_text(), 'current HTML')
        self.assertEqual(files[0].relative_to(target).as_posix(), f'logs/html/{first}.html')
        self.assertEqual((target / 'logs/test.md').read_text(), log.read_text())

    def test_legacy_model_html_migration_preserves_conflicts_and_artifacts(self):
        from src.automation.artifact_exchange.research import model_result_specs

        old = self.source / 'run_logs/html'
        new = self.source / 'logs/html'
        old.mkdir(parents=True)
        new.mkdir(parents=True)
        (old / 'run.html').write_text('old')
        (new / 'run.html').write_text('new')
        (old / 'same.html').write_text('same')
        (new / 'same.html').write_text('same')
        specs = model_result_specs(self.source, 'nn@test')
        self.assertFalse(old.parent.exists())
        self.assertEqual(sorted(p.read_text() for p in new.glob('*.html')), ['new', 'old', 'same'])
        self.assertEqual(specs, model_result_specs(self.source, 'nn@test'))
        logs = next(spec for spec in specs if spec.destination == 'logs')
        self.publish(logs)
        received = receive(self.rec)
        target = Path(received[0]['target'])
        self.assertEqual(sorted(p.read_text() for p in target.rglob('*.html')), ['new', 'old', 'same'])

    def test_daily_delivery_excludes_previous_manual_report_plot(self):
        from src.automation.artifact_exchange import research
        results = self.source / 'results'
        results.mkdir()
        plot = results / 'detailed_alpha_plot.pdf'
        plot.write_bytes(b'previous run')
        (results / '.plot.tmp').write_bytes(b'partial render')
        (results / 'detailed_alpha_data.xlsx').write_bytes(b'superseded data')
        (results / 'detailed_alpha_data.tar').write_bytes(b'current data')
        base = Mock(return_value=self.source)
        base.rslt.side_effect = results.joinpath
        base.full_name = 'nn@test'
        trainer = SimpleNamespace(config=SimpleNamespace(base_path=base),
                                  callback=SimpleNamespace(callbacks=[]), test_plot_written=False,
                                  training_run=SimpleNamespace(run_id='daily'))
        with patch.object(research, 'sandboxed', return_value=False), \
             patch.object(research.Config, 'load', return_value=self.pub), \
             patch('src.res.model.runtime.model_identity.build_identity', return_value={'name':'test'}), \
             patch.object(research, 'publish_safe') as publish:
            for wrote_plot in (False, True):
                trainer.test_plot_written = wrote_plot
                with research.model_run(trainer):
                    pass
                specs = publish.call_args.args[2]
                members = next(spec.members for spec in specs if spec.source == results)
                self.assertIn('detailed_alpha_data.tar', members)
                self.assertNotIn('detailed_alpha_data.xlsx', members)
                self.assertNotIn('.plot.tmp', members)
                self.assertEqual(plot.name in members, wrote_plot)
        self.assertEqual(plot.read_bytes(), b'previous run')

    def test_deferred_pdf_joins_same_model_package_only_after_install(self):
        from src.proj.db.io.async_saver import AsyncSaver
        from src.automation.artifact_exchange import research
        from src.res.model.runtime.trainer.deferred_saves import DeferredModelSaves

        results = self.source / 'results'
        results.mkdir()
        output = results / 'detailed_alpha_plot.pdf'
        output.write_bytes(b'old PDF')
        (results / 'detailed_alpha_data.tar').write_bytes(b'numeric results')
        base = Mock(return_value=self.source)
        base.rslt.side_effect = results.joinpath
        base.full_name = 'nn@test'

        with (patch.object(research, 'sandboxed', return_value=False),
              patch.object(research.Config, 'load', return_value=self.pub),
              patch('src.res.model.runtime.model_identity.build_identity', return_value={'name': 'test'}),
              patch.object(research, 'publish_safe') as publish):
            saves = DeferredModelSaves()
            trainer = SimpleNamespace(config=SimpleNamespace(base_path=base),
                                      callback=SimpleNamespace(callbacks=[]), test_plot_written=False,
                                      training_run=SimpleNamespace(run_id='daily'), deferred_saves=saves)
            with saves.scope(), research.model_run(trainer):
                trainer.test_pdf_future = AsyncSaver.submit(saves.stage_file(output).write_bytes, b'new PDF')
            self.assertEqual(output.read_bytes(), b'old PDF')
            publish.assert_not_called()
            saves.finish(model_succeeded=True)
            self.assertEqual(output.read_bytes(), b'new PDF')
            publish.assert_called_once()
            self.assertEqual(publish.call_args.args[1], 'daily')
            specs = publish.call_args.args[2]
            members = next(spec.members for spec in specs if spec.source == results)
            self.assertEqual(set(members), {'detailed_alpha_data.tar', 'detailed_alpha_plot.pdf'})

    def test_report_formats_share_sequence_order_including_delayed_packets(self):
        import pandas as pd
        from src.automation.artifact_exchange.model_builds import archived_builds
        from src.shared.model_report import DETAIL_REPORT, ReportReader, write_report

        native = self.source / DETAIL_REPORT
        workbook = native.with_suffix('.xlsx')
        build = {'name': 'build20261209.000000.0', 'fingerprint': '0' * 32}
        packets = []
        for n, source in enumerate((native, native, workbook, native)):
            frame = pd.DataFrame({'ic': [n / 10]})
            if source == native:
                write_report(source, {'scores': frame})
            else:
                frame.to_excel(source, sheet_name='scores', index=False)
            spec = ArtifactSpec(source, category='model_training', experiment='nn@test')
            self.assertEqual(publish_artifacts('model-training', f'report-{n}', [spec], config=self.pub,
                                               build=build)[0]['status'], 'published')
            archive, = self.pub.inbox.rglob('*.transfer.zip')
            held = self.root / f'held-{n}.zip'
            archive.rename(held)
            packets.append((held, archive))

        for packet, winner, expected in ((0, native, 0), (2, workbook, 2), (1, workbook, 2), (3, native, 3)):
            held, archive = packets[packet]
            archive.parent.mkdir(parents=True, exist_ok=True)
            held.rename(archive)
            self.assertEqual(receive(self.rec)[0]['status'], 'received')
            (base, index), = archived_builds(self.rec)
            relative = f'results/{winner.name}'
            other = native if winner == workbook else workbook
            self.assertFalse((base / 'results' / other.name).exists())
            self.assertNotIn(f'results/{other.name}', index['files'])
            self.assertEqual(index['files'][relative]['run'], f'report-{expected}')
            with ReportReader(base / relative) as report:
                self.assertEqual(report.table('scores').ic.tolist(), [expected / 10])

    def test_release_migrates_active_model_html_and_backs_up_originals(self):
        from runpy import run_path
        from types import SimpleNamespace
        from src.proj import PATH

        migration = run_path(str(PATH.main / 'scripts/.version_patch/0.7.10/001_model_html_logs.py'))
        root = self.source / 'models'
        base = root / 'nn/gru@test'
        old = base / 'run_logs/html'
        old.mkdir(parents=True)
        (old / 'run.html').write_text('legacy')
        new = base / 'logs/html'
        new.mkdir(parents=True)
        (new / 'run.html').write_text('current')
        archive = root / 'archive/gru@test/run_logs/html'
        archive.mkdir(parents=True)
        (archive / 'run.html').write_text('archived')
        ctx = SimpleNamespace(backup_dir=self.source / 'backup')
        with patch.object(PATH, 'model', root):
            self.assertFalse(migration['verify'](ctx))
            migration['apply'](ctx)
            self.assertTrue(migration['verify'](ctx))
            migration['apply'](ctx)
        self.assertEqual(sorted(path.read_text() for path in new.glob('*.html')), ['current', 'legacy'])
        self.assertEqual((ctx.backup_dir / 'models/nn/gru@test/run_logs/html/run.html').read_text(), 'legacy')
        self.assertEqual((archive / 'run.html').read_text(), 'archived')

    def test_model_html_mail_requires_no_parent_report(self):
        from types import SimpleNamespace
        from src.automation.artifact_exchange.research import CURRENT_TASK, model_run
        from src.proj import Proj

        class Catcher:
            PrimaryInstance: SimpleNamespace | None = None

            def __init__(self, title):
                self.output = None

            def set_export_files(self, path):
                self.output = path

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                assert self.output is not None
                self.output.parent.mkdir(parents=True, exist_ok=True)
                self.output.write_text('model HTML')

        trainer = SimpleNamespace(
            base_path=lambda *parts: self.source.joinpath(*parts),
            training_run=SimpleNamespace(run_id='model-run'), model_html_title='Test')
        owner = SimpleNamespace(_model_run_ids=[], _artifact_results=[])
        token = CURRENT_TASK.set(owner)
        try:
            for parent, expected in ((None, 1), (SimpleNamespace(export_file_list=[]), 1),
                                     (SimpleNamespace(export_file_list=['task.html']), 0)):
                Catcher.PrimaryInstance = parent
                with patch('src.proj.util.catcher.HtmlCatcher', Catcher), \
                        patch('src.proj.Save.async_wait_all'), \
                        patch('src.automation.artifact_exchange.research.sandboxed', return_value=True), \
                        patch.object(Proj.exit_files, 'append') as append:
                    with model_run(trainer):
                        pass
                    self.assertEqual(append.call_count, expected)
                self.assertTrue((self.source / 'logs/html/model-run.html').is_file())
                self.assertFalse((self.source / 'run_logs').exists())
        finally:
            CURRENT_TASK.reset(token)

    def test_daily_trading_attachment_retries_and_keeps_newest_version(self):
        from dataclasses import replace
        from email.message import EmailMessage
        from src.automation.artifact_exchange.mail_archive import publish_archive

        target = self.root / 'downstream'
        config = replace(self.rec, trading_ports_mail_dir=target,
                         trading_ports_mail_host=self.pub.source_host,
                         trading_ports_mail_since='20261210')
        name = 'trading_ports.20261210.csv'

        def send(day, data, status='Success', task='daily_update'):
            message = EmailMessage()
            message.set_content('Daily update')
            for filename in (name, 'trading_ports.20261209.csv', 'other.csv'):
                message.add_attachment(data, maintype='text', subtype='csv', filename=filename)
            return publish_archive(self.pub, message, {
                'notification_id': f'daily-{day}', 'created_at': f'2026-12-{day:02d}T00:00:00+00:00',
                'task': task, 'status': status,
            })

        send(12, b'latest')
        received, failed = receive(config)
        self.assertEqual(failed['status'], 'failed')
        target.mkdir()
        csv = target / name
        csv.write_bytes(b'previous manual copy')
        self.assertEqual(receive(config)[0]['status'], 'trading_ports_delivered')
        self.assertEqual(csv.read_bytes(), b'latest')
        self.assertTrue(Path(received['target']).is_dir())

        send(11, b'late old version')
        send(13, b'failed version', status='Error')
        send(14, b'other task', task='tracking_update')
        self.assertEqual([row['status'] for row in receive(config)], ['received'] * 3)
        self.assertEqual(list(target.iterdir()), [csv])
        self.assertEqual(csv.read_bytes(), b'latest')
        self.assertEqual(receive(config), [])

    def test_self_contained_mail_archive_and_trash(self):
        from datetime import datetime
        from email.message import EmailMessage
        from types import SimpleNamespace
        from src.api.learndl_monitor.artifact_library import Library
        from src.automation.artifact_exchange.mail_spool import deliver_pending, retain
        from src.automation.artifact_exchange.research import CURRENT_TASK

        message = EmailMessage()
        message['Subject'] = 'Daily run'
        message['From'] = 'automation@example.test'
        message['To'] = 'research@example.test'
        message.set_content('This is the body')
        message.add_attachment(b'actual', maintype='application', subtype='octet-stream', filename='report.txt')
        original = self.source / 'original'
        original.write_bytes(b'before handoff')
        owner = SimpleNamespace(task_name='daily_update', kwargs={}, execution_status='Success', source='test',
                                init_time=datetime.now(), _mail_original=[('report.txt', original)])
        token = CURRENT_TASK.set(owner)
        try:
            outbox = self.root / 'email_outbox'
            retain(outbox, message, main_task=True, notification_id='one')
            retain(outbox, message, main_task=True, notification_id='one')
        finally:
            CURRENT_TASK.reset(token)
        self.assertEqual(deliver_pending(outbox, config=self.pub)['published'], 1)
        self.assertEqual(len(receive(self.rec)), 1)
        library = Library('mail_archive', self.rec, self.root / 'library')
        row, = library.rows().values()
        self.assertEqual(row['metadata']['subject'], 'Daily run')
        self.assertEqual([item['smtp'] for item in row['metadata']['attachments']], [True, False])
        self.assertEqual([path.read_bytes() for _, path in row['files'][2:]], [b'actual', b'before handoff'])
        self.assertEqual(library.mail_issues(), [])
        attachment = row['files'][2][1]
        body = attachment.read_bytes()
        attachment.unlink()
        issue, = library.mail_issues()
        self.assertEqual((issue['problem'], issue['id']), ('missing', row['id']))
        self.assertEqual(issue['files'], [attachment.relative_to(row['path']).as_posix()])
        attachment.write_bytes(body)
        manifest = row['path'] / 'source.json'
        original_manifest = manifest.read_text()
        manifest.write_text('{')
        issue, = library.mail_issues()
        self.assertEqual((issue['problem'], issue['files']), ('manifest', ['source.json']))
        manifest.write_text(original_manifest)
        listed, = library.listing()
        self.assertEqual(listed['mail_type'], 'daily')
        self.assertTrue(listed['outbound'])
        self.assertFalse(listed['hidden'])
        self.assertFalse(listed['flagged'])
        key = row['id']
        library.set_mail_annotation(key, 'hidden', True)
        library.set_mail_annotation(key, 'flagged', True)
        library.set_mail_annotation(key, 'hidden', True)
        with self.assertRaises(ValueError):
            library.set_mail_annotation(key, 'hidden', 'false')
        with self.assertRaises(ValueError):
            library.set_mail_annotation(key, 'archived', True)
        with self.assertRaises(KeyError):
            library.set_mail_annotation('nonexistent', 'hidden', True)
        self.assertEqual(library.mail_headers(row)['From'], 'automation@example.test')
        self.assertEqual(library.mail_headers(row)['To'], 'research@example.test')
        with patch('src.api.learndl_monitor.artifact_library.open_local') as opener:
            library.open_mail_attachment(row, 2)
            opener.assert_called_once_with(row['files'][2][1])
            with self.assertRaisesRegex(ValueError, 'Select a mail attachment'):
                library.open_mail_attachment(row, 1)
            opener.assert_called_once()
        self.assertTrue(library.manage('archive', [row['id']])[0]['ok'])
        self.assertTrue(library.listing()[0]['archived'])
        self.assertTrue(library.listing()[0]['hidden'])
        self.assertTrue(library.manage('delete', [row['id']])[0]['ok'])
        trashed, = library.listing()
        self.assertTrue(trashed['trashed'])
        self.assertTrue(trashed['outbound'])
        self.assertTrue(trashed['flagged'])
        self.assertTrue(library.manage('restore', [trashed['id']])[0]['ok'])
        library = Library('mail_archive', self.rec, self.root / 'library')
        restored, = library.listing()
        self.assertEqual(restored['label'], 'Daily run')
        self.assertTrue(restored['hidden'])
        self.assertTrue(restored['flagged'])
        library.set_mail_annotation(key, 'hidden', False)
        self.assertFalse(library.listing()[0]['hidden'])
        self.assertTrue(library.listing()[0]['flagged'])

        internal = EmailMessage()
        internal['Subject'] = 'Internal run'
        internal['From'] = 'Automation <automation@example.test>'
        internal['To'] = 'AUTOMATION@example.test'
        internal.set_content('Project notification')
        retain(outbox, internal, notification_id='internal')
        self.assertEqual(deliver_pending(outbox, config=self.pub)['published'], 1)
        self.assertEqual(len(receive(self.rec)), 1)
        self.assertEqual({row['label']: row['outbound'] for row in library.listing()},
                         {'Daily run': True, 'Internal run': False})
        self.assertTrue(library.manage('delete', [key])[0]['ok'])
        trash_key = next(row['id'] for row in library.listing() if row.get('trashed'))
        self.assertTrue(library.manage('purge', [trash_key])[0]['ok'])
        self.assertNotIn(key, library._mail_annotations())

    def test_disabled_mail_override_keeps_archive_private(self):
        from types import SimpleNamespace
        from src.automation.artifact_exchange.mail_archive import enabled

        owner = SimpleNamespace(task_name='daily_update', kwargs={'mail_sync': 'false'})
        self.assertTrue(enabled(None))
        self.assertFalse(enabled(owner))
        self.assertTrue(enabled(owner, True))

    def test_static_mail_html_retains_format_and_drops_active_content(self):
        from src.api.learndl_monitor.mail_html import static_mail_html

        document = static_mail_html(
            '<head><style>.content-cell { white-space: pre-wrap; }</style>'
            '<script>evil()</script><meta http-equiv="refresh" content="0;url=https://example.test"></head>'
            '<body class="report"><h1 style="color:green">Report</h1>'
            '<table cellpadding="0" cellspacing="0"><colgroup span="2" width="96"></colgroup>'
            '<tr><td class="content-cell" width="96" nowrap>Output</td></tr></table>'
            '<a href="https://example.test">Link label</a>'
            '<img src="https://example.test/pixel" onerror="evil()">'
            '<img src="data:image/png;base64,aGVsbG8=">'
            '<form action="https://example.test"><input name="secret"></form>'
        )
        self.assertIn('<style>.content-cell { white-space: pre-wrap; }</style>', document)
        self.assertIn('<table cellpadding="0" cellspacing="0">', document)
        self.assertIn('<colgroup span="2" width="96">', document)
        self.assertIn('<td class="content-cell" width="96" nowrap="">Output</td>', document)
        self.assertNotIn('overflow-wrap:anywhere', document)
        self.assertIn('<body class="report">', document)
        self.assertIn('<h1 style="color:green">Report</h1>', document)
        self.assertIn('Link label', document)
        self.assertIn('data:image/png;base64,aGVsbG8=', document)
        for forbidden in ('example.test', 'evil()', '<script', 'onerror', '<form', '<input', 'http-equiv="refresh"'):
            self.assertNotIn(forbidden, document)

    def test_receive_removes_empty_routes_and_old_leftovers(self):
        archive = self.publish()
        routes = ['model_training/old_model', 'reports/custom', 'tensorboard', 'optuna']
        for route in routes:
            (self.rec.inbox/route).mkdir(parents=True, exist_ok=True)
        result = receive(self.rec)
        self.assertEqual(result[0]['status'], 'received')
        self.assertFalse(archive.parent.exists())
        self.assertEqual(list(self.rec.inbox.iterdir()), [])
        self.assertTrue((self.rec.shared_root/'.stfolder').is_dir())
        self.assertEqual(receive(self.rec), [])
        # A later experiment can recreate a previously pruned route.
        self.publish(run='next-run')
        self.assertEqual(receive(self.rec)[0]['status'], 'received')

    def test_publication_recovers_from_empty_route_deletion(self):
        original = os.replace
        removed = []
        def race(source, target):
            target = Path(target)
            if target.name.endswith('.transfer.zip') and not removed:
                target.parent.rmdir()
                removed.append(target.parent)
            return original(source, target)
        with patch('src.automation.artifact_exchange.core.os.replace', side_effect=race):
            archive = self.publish()
        self.assertEqual(len(removed), 1)
        self.assertTrue(archive.exists())
        self.assertEqual(receive(self.rec)[0]['status'], 'received')

    def test_cleanup_preserves_files_links_nested_content_and_arrivals(self):
        from src.automation.artifact_exchange.core import _prune_empty_routes
        route = self.rec.inbox/'custom/experiment'
        route.mkdir(parents=True)
        (route/'.syncthing-incoming.tmp').write_bytes(b'pending transfer')
        nested = self.rec.inbox/'custom/manual/nested'
        nested.mkdir(parents=True)
        outside = self.rec.shared_root/'other-share-content'
        outside.mkdir()
        (self.rec.inbox/'custom/link').symlink_to(outside, target_is_directory=True)
        (self.rec.inbox/'.stfolder').mkdir()
        incoming = self.rec.inbox/'model_training/incoming'
        incoming.mkdir(parents=True)
        original = Path.rmdir
        def arrival(path):
            if path == incoming:
                (incoming/'new.transfer.zip').write_bytes(b'arrived during cleanup')
            return original(path)
        with patch.object(Path, 'rmdir', arrival):
            self.assertEqual(_prune_empty_routes(self.rec), [])
        self.assertTrue((route/'.syncthing-incoming.tmp').exists())
        self.assertTrue(nested.is_dir())
        self.assertTrue((self.rec.inbox/'custom/link').is_symlink())
        self.assertTrue(outside.is_dir())
        self.assertTrue((incoming/'new.transfer.zip').exists())
        self.assertTrue((self.rec.inbox/'.stfolder').exists())

    def test_experiment_round_trip_and_dashboard_import(self):
        events = self.root/'events'
        events.mkdir()
        (events/'events.out.tfevents.1').write_bytes(b'events')
        db = self.root/'study.sqlite3'
        with sqlite3.connect(db) as con:
            con.execute('create table results (x integer)')
            con.execute('insert into results values (42)')
        for kind, path in [('tensorboard', events), ('optuna', db)]:
            self.publish(ArtifactSpec(path, kind=kind), run=kind)
            result = receive(self.rec)[0]
            archive = next(Path(result['target']).rglob('*.zip'))
            with patch('src.automation.artifact_exchange.core.Config.load', return_value=self.rec):
                source = unpack_experiment(kind, archive, self.root/'imports')
            self.assertTrue(source.exists())

    def test_failed_publication_keeps_snapshot_for_retry(self):
        (self.pub.shared_root/'.stfolder').rmdir()
        rows = publish_artifacts('test', 'run', [ArtifactSpec(self.source)], config=self.pub)
        self.assertEqual(rows[0]['status'], 'failed')
        (self.source/'comparison.pdf').write_bytes(b'changed after snapshot')
        (self.pub.shared_root/'.stfolder').mkdir()
        self.assertEqual(retry(self.pub)[0]['status'], 'published')
        target = Path(receive(self.rec)[0]['target'])
        self.assertEqual((target/'results/comparison.pdf').read_bytes(), b'%PDF sample')

    def test_crash_after_target_commit_before_receipt(self):
        archive = self.publish()
        from src.automation.artifact_exchange import core
        original = core.atomic_json
        def crash(path, value):
            if Path(path).parent.name == 'received':
                raise OSError('simulated disk full')
            return original(path, value)
        with patch.object(core, 'atomic_json', side_effect=crash):
            self.assertEqual(receive(self.rec)[0]['status'], 'failed')
        self.assertTrue(archive.exists())
        self.assertEqual(receive(self.rec)[0]['status'], 'received')

    def test_target_conflict_keeps_package(self):
        archive = self.publish()
        data = archive.read_bytes()
        target = Path(receive(self.rec)[0]['target'])
        (target/'results/comparison.pdf').write_bytes(b'user edit')
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(data)
        self.assertEqual(receive(self.rec)[0]['status'], 'failed')
        self.assertTrue(archive.exists())

    def test_unsafe_zip_names_and_limits(self):
        for names in [['../evil'], ['/absolute'], ['a', 'A'], ['a', 'a/b'], ['a\\b']]:
            archive = self.root/'invalid.zip'
            archive.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive, 'w') as z:
                for n in names:
                    z.writestr(n, b'123')
            with zipfile.ZipFile(archive) as z, self.assertRaises(ValueError):
                checked_entries(z, self.rec)
        archive = self.publish()
        self.rec.max_bytes = 1
        self.assertEqual(receive(self.rec)[0]['status'], 'failed')
        self.assertTrue(archive.exists())

    def test_tamper_duplicate_id_and_partial_file(self):
        archive = self.publish()
        with zipfile.ZipFile(archive) as z:
            members = {i.filename: z.read(i) for i in z.infolist()}
        members['payload/results/comparison.pdf'] = b'bad'
        archive.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive, 'w') as z:
            for n, data in members.items():
                z.writestr(n, data)
        self.assertEqual(receive(self.rec)[0]['status'], 'failed')
        archive.rename(archive.with_suffix('.partial'))
        self.assertEqual(receive(self.rec), [])

    def test_symlinks_disabled_and_sandbox(self):
        (self.source/'link').symlink_to(self.source/'comparison.pdf')
        self.assertEqual(publish_artifacts('test', 'run', [ArtifactSpec(self.source)], config=self.pub)[0]['status'], 'failed')
        with patch.dict(os.environ, {'LEARNDL_AUTOFIX_ID': 'test'}):
            self.assertEqual(publish_artifacts('test', 'run', [], config=self.pub)[0]['reason'], 'autofix')
            self.assertEqual(receive(self.rec), [])
        self.pub.enabled = False
        self.assertEqual(publish_artifacts('test', 'run', [], config=self.pub)[0]['status'], 'skipped')

    def test_lock_and_migration_rollback(self):
        with locked(self.rec, 'receive'), self.assertRaises(BlockingIOError):
            receive(self.rec)
        old = self.rec.results/'model_compare'
        old.mkdir(parents=True)
        report = old/'report.pdf'
        report.write_bytes(b'old')
        os.utime(report, (1, 1))
        rows = migration('plan', self.rec)
        self.assertEqual(next(r for r in rows if r['source'] == str(old))['status'], 'ready')
        migration('apply', self.rec)
        self.assertTrue(old.is_symlink())
        self.assertEqual(report.read_bytes(), b'old')
        migration('rollback', self.rec)
        self.assertFalse(old.is_symlink())
        self.assertEqual(report.read_bytes(), b'old')

    def test_bundle_handoff_excludes_weights_and_preserves_logs(self):
        from src.res.rl_experimental.bundle import handoff_result as handoff_bundle
        from src.res.rl_experimental.bundle import create_bundle, bundle_attachments
        (self.source/'final_model.zip').write_bytes(b'weights')
        (self.source/'stdout.log').write_text('research log')
        metadata = create_bundle(self.source, self.root/'bundles')
        legacy = bundle_attachments(metadata)
        with patch('src.automation.artifact_exchange.core.Config.load', return_value=self.pub):
            records = handoff_bundle(metadata, self.source, 'rl')
        self.assertTrue(all(r['status'] == 'published' for r in records))
        attachments = bundle_attachments(metadata)
        self.assertIn(self.source/'stdout.log', attachments)
        self.assertFalse(any(p in legacy for p in attachments))
        with patch.dict(os.environ, {'LEARNDL_AUTOFIX_ID': 'test'}):
            self.assertEqual(bundle_attachments(metadata), legacy)
        received = receive(self.rec)
        self.assertTrue(received)
        for r in received:
            self.assertFalse(list(Path(r['target']).rglob('final_model.zip')))

    def test_disabled_handoff_does_not_eagerly_validate_rl_parts(self):
        from src.res.rl_experimental.bundle import handoff_result
        self.pub.enabled = False
        with patch('src.automation.artifact_exchange.core.Config.load', return_value=self.pub), \
                patch('src.res.rl_experimental.bundle._parts', side_effect=ValueError('broken attachment')) as parts:
            records = handoff_result(self.root / 'missing.parts.json', self.source, 'rl')
        self.assertTrue(all(record['status'] == 'skipped' for record in records))
        parts.assert_not_called()

    def test_same_package_id_different_archive_is_rejected(self):
        import json
        archive = self.publish()
        with zipfile.ZipFile(archive) as z:
            items = {i.filename: z.read(i) for i in z.infolist()}
        receive(self.rec)
        manifest = json.loads(items['manifest.json'])
        manifest['status'] = 'changed'
        items['manifest.json'] = json.dumps(manifest).encode()
        archive.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive, 'w') as z:
            for name, content in items.items():
                z.writestr(name, content)
        self.assertEqual(receive(self.rec)[0]['status'], 'failed')
        self.assertTrue(archive.exists())

    def test_batch_all_roles_hosts_models_and_panel(self):
        from dataclasses import replace
        from src.api.learndl_monitor.experiments import synced_sources
        events = self.root/'events'
        events.mkdir()
        (events/'events.out.tfevents.1').write_bytes(b'events')
        db = self.root/'study.sqlite3'
        with sqlite3.connect(db) as con:
            con.execute('create table results(x integer)')
            con.execute('insert into results values (42)')
        (self.source/'full.feather').write_bytes(b'arbitrary completed result')
        (self.source/'report.zip').write_bytes(b'not an experiment')
        specs = [ArtifactSpec(self.source, category='model_training', experiment='nn@modelAAA'),
                 ArtifactSpec(events, kind='tensorboard', category='model_training', experiment='nn@modelAAA'),
                 ArtifactSpec(db, kind='optuna', category='model_training', experiment='nn@modelAAA')]
        self.pub.source_host = 'server'
        records = publish_artifacts('train', 'run1', specs, config=self.pub)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['status'], 'published', records)
        self.assertEqual(records[0]['manifest']['schema_version'], 2)
        self.pub.source_host = 'laptop'
        publish_artifacts('train', 'run1', specs + [replace(specs[0], experiment='boost@modelAAA')], config=self.pub)
        received = receive(self.rec)
        self.assertEqual(len(received), 3)
        self.assertTrue(all(r['status'] == 'received' for r in received), received)
        first = Path(next(r['target'] for r in received if '/models/server/' in r['target']))
        self.assertEqual(first.parent, self.rec.results/'external/models/server/nn@modelAAA')
        self.assertTrue((first/'results/full.feather').exists())
        self.assertTrue((first/'results/report.zip').exists())
        sources = synced_sources(self.rec.results)
        dated_sources = synced_sources(self.rec.results, timestamps=True)
        from datetime import datetime, timezone
        for kind, items in dated_sources.items():
            self.assertEqual([item['path'] for item in items], [item['path'] for item in sources[kind]])
            for item in items:
                self.assertIn(datetime.fromtimestamp(item['_timestamp'], timezone.utc).strftime(
                    '%Y-%m-%d %H:%M:%S UTC'), item['label'])
        self.assertEqual(len(sources['tensorboard']), 2)
        self.assertEqual(len(sources['optuna']), 2)
        for kind, items in sources.items():
            for item in items:
                with patch('src.automation.artifact_exchange.core.Config.load', return_value=self.rec):
                    imported = unpack_experiment(kind, Path(item['path']), self.root/'imports')
                self.assertTrue(imported.exists())
        # A staging tree with the same manifest is not a completed batch.
        import shutil
        shutil.copytree(first, first.parent/'.receive-incomplete')
        self.assertEqual(synced_sources(self.rec.results), sources)

    def test_legacy_v1_packet_and_migration_alias(self):
        import json
        import hashlib
        from src.automation.artifact_exchange.core import archive_target
        pid = 'a' * 32
        data = b'legacy report'
        manifest = dict(schema_version=1, id=pid, task='old', run_id='run',
                        batch='run__'+pid, kind='reports', category='model_training',
                        files=[dict(path='report.txt', size=len(data), sha256=hashlib.sha256(data).hexdigest())])
        archive = self.pub.inbox/'reports/model_training/legacy.transfer.zip'
        archive.parent.mkdir(parents=True)
        archive.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('manifest.json', json.dumps(manifest))
            z.writestr('payload/report.txt', data)
        received = receive(self.rec)[0]
        self.assertEqual(received['status'], 'received', received)
        self.assertEqual(Path(received['target']), archive_target(manifest, self.rec))
        self.assertEqual(Path(received['target']).parent, self.rec.results/'external/models/unknown/old')
        legacy = self.rec.results/'reports/model_compare/legacy/model_compare'
        legacy.mkdir(parents=True)
        (legacy/'old.pdf').write_bytes(b'old')
        (self.rec.results/'model_compare').symlink_to(legacy)
        self.publish(ArtifactSpec(self.source, category='model_compare', experiment='compare'))
        received = receive(self.rec)[0]
        self.assertEqual(received['status'], 'received', received)
        self.assertTrue((legacy/'old.pdf').exists())

    def test_destination_conflicts_custom_category_and_stable_host(self):
        from src.automation.artifact_exchange.core import atomic_json
        config_path = self.root/'pub.json'
        atomic_json(config_path, {'enabled': True, 'role': 'publisher', 'shared_root': str(self.pub.shared_root),
                                 'state': str(self.pub.state), 'results': str(self.pub.results)})
        first = Config.load(config_path)
        first.source_host = 'saved-publisher'
        records = publish_artifacts('custom', 'run', [ArtifactSpec(self.source, category='new_research')], config=first)
        self.assertEqual(records[0]['status'], 'published')
        with patch('socket.gethostname', return_value='changed-wifi-name'):
            self.assertEqual(Config.load(config_path).source_host, first.source_host)
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        rows = publish_artifacts('task', 'collision', [ArtifactSpec(self.source),
            ArtifactSpec(self.source/'comparison.pdf')], config=self.pub)
        self.assertEqual(rows[0]['status'], 'failed')
        with self.assertRaises(ValueError):
            ArtifactSpec(self.source, destination='../outside')

    def test_model_scope_batches_full_results_after_writer_close(self):
        from types import SimpleNamespace
        from src.automation.artifact_exchange.research import model_run, register, CURRENT_TASK
        reports = self.source
        events = self.root/'events'
        events.mkdir()
        (events/'events.out.tfevents.1').write_bytes(b'event')
        calls = []
        def close():
            calls.append('closed')
            (reports/'complete.binary').write_bytes(b'all files')
        trainer = SimpleNamespace(callback=SimpleNamespace(callbacks=[SimpleNamespace(reset_writer=close)]),
            config=SimpleNamespace(base_path=SimpleNamespace(full_name='nn@modelAAA',
                rslt=lambda *parts: events if parts == ('tensorboard',) else reports)))
        owner = SimpleNamespace(_artifact_results=[], _artifacts=[])
        token = CURRENT_TASK.set(owner)
        try:
            with patch('src.automation.artifact_exchange.core.Config.load', return_value=self.pub), \
                    patch('src.proj.Save.async_wait_all') as wait:
                with model_run(trainer):
                    self.assertFalse(list(self.pub.inbox.rglob('*.transfer.zip')))
                wait.assert_called_once()
            self.assertEqual(calls, ['closed'])
            self.assertEqual(len(owner._artifact_results), 1)
            self.assertEqual(owner._artifact_results[0]['status'], 'prepared')
            self.assertEqual(receive(self.rec), [])
            (reports/'complete.binary').write_bytes(b'next model overwrote this file')
            from src.automation.artifact_exchange.research import finalize_task_artifacts
            finalize_task_artifacts(owner)
            received = receive(self.rec)[0]
            self.assertEqual((Path(received['target'])/'results/complete.binary').read_bytes(), b'all files')
            with patch('src.automation.artifact_exchange.core.Config.load', return_value=self.pub), \
                    patch('src.proj.Save.async_wait_all', side_effect=OSError('pending saves')):
                with self.assertRaisesRegex(RuntimeError, 'research failed'):
                    with model_run(trainer):
                        register(ArtifactSpec(reports), 'test', 'run')
                        raise RuntimeError('research failed')
            # Preparation failures are now counted, without replacing the original
            # research exception or erasing the earlier successful publication.
            self.assertEqual(len(owner._artifact_results), 2)
            self.assertEqual(owner._artifact_results[0]['status'], 'published')
            self.assertEqual(owner._artifact_results[1]['status'], 'failed')
            self.assertIn('pending saves', owner._artifact_results[1]['error'])
        finally:
            CURRENT_TASK.reset(token)

    def test_snapshot_detects_late_changes_and_migration_skips_batches(self):
        from src.automation.artifact_exchange import core
        original = core._copy
        def changing(source, target):
            original(source, target)
            if source.name == 'comparison.xlsx':
                (self.source/'comparison.pdf').write_bytes(b'late modification')
        with patch.object(core, '_copy', side_effect=changing):
            rows = publish_artifacts('test', 'changing', [ArtifactSpec(self.source)], config=self.pub)
        self.assertEqual(rows[0]['status'], 'failed')
        self.assertFalse(list(self.pub.inbox.rglob('*.transfer.zip')))
        self.publish(ArtifactSpec(self.source, category='model_compare'))
        self.assertEqual(receive(self.rec)[0]['status'], 'received')
        rows = migration('plan', self.rec)
        row = next(r for r in rows if r['source'] == str(self.rec.results/'model_compare'))
        self.assertEqual(row['status'], 'absent')

    def test_task_context_resets_even_when_cleanup_fails(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from src.proj.util.script.autorun import AutoRunTask
        from src.automation.artifact_exchange.research import CURRENT_TASK
        outer = object()
        outer_token = CURRENT_TASK.set(outer)
        inner = SimpleNamespace(_finish_task=Mock(side_effect=OSError('cleanup failed')))
        inner._artifact_token = CURRENT_TASK.set(inner)
        try:
            with self.assertRaisesRegex(OSError, 'cleanup failed'):
                AutoRunTask.__exit__(cast(AutoRunTask, inner), None, None, None)
            self.assertIs(CURRENT_TASK.get(), outer)
        finally:
            CURRENT_TASK.reset(outer_token)

    def test_mail_handoff_checks_current_bytes_and_keeps_logs(self):
        from src.automation.artifact_exchange.research import delivered_report_paths
        (self.source/'run.log').write_text('log')
        (self.source/'execution.html').write_text('execution report')
        records = publish_artifacts('research', 'mail', [ArtifactSpec(self.source)], config=self.pub)
        handed = delivered_report_paths(records)
        self.assertEqual(handed, {str(self.source/'comparison.pdf'), str(self.source/'comparison.xlsx')})
        (self.source/'comparison.pdf').write_text('new untransferred report')
        self.assertEqual(delivered_report_paths(records), {str(self.source/'comparison.xlsx')})
        self.assertEqual(delivered_report_paths([dict(records[0], status='failed')]), set())

    def test_queued_delivery_deduplicates_and_retries_frozen_snapshot(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from src.automation.artifact_exchange.research import CURRENT_TASK, publish_safe, finalize_task_artifacts
        owner = SimpleNamespace(_artifacts=[], _artifact_results=[], logger=Mock())
        token = CURRENT_TASK.set(owner)
        try:
            with patch('src.automation.artifact_exchange.core.Config.load', return_value=self.pub):
                first = publish_safe('test', 'frozen', [ArtifactSpec(self.source)])
                again = publish_safe('test', 'frozen', [ArtifactSpec(self.source)])
            self.assertIs(first[0], again[0])
            self.assertEqual(len(owner._artifact_results), 1)
            (self.source/'comparison.pdf').write_bytes(b'new result')
            (self.pub.shared_root/'.stfolder').rmdir()
            finalize_task_artifacts(owner)
            self.assertEqual(first[0]['status'], 'failed')
            self.assertTrue(owner.logger.warning.called)
            (self.pub.shared_root/'.stfolder').mkdir()
            self.assertEqual(retry(self.pub)[0]['status'], 'published')
            target = Path(receive(self.rec)[0]['target'])
            self.assertEqual((target/'results/comparison.pdf').read_bytes(), b'%PDF sample')
        finally:
            CURRENT_TASK.reset(token)

    def test_task_delivery_disabled_and_autofix_are_quiet_without_snapshots(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from src.automation.artifact_exchange.research import CURRENT_TASK, publish_safe, finalize_task_artifacts
        for autofix in (False, True):
            owner = SimpleNamespace(_artifacts=[], _artifact_results=[], logger=Mock())
            token = CURRENT_TASK.set(owner)
            self.pub.enabled = False
            try:
                with patch.dict(os.environ, {'LEARNDL_AUTOFIX_ID': 'test' if autofix else ''}), \
                        patch('src.automation.artifact_exchange.core.Config.load', return_value=self.pub) as load, \
                        patch('src.automation.artifact_exchange.core._snapshot') as snapshot:
                    rows = publish_safe('test', 'disabled', [ArtifactSpec(self.source)])
                    finalize_task_artifacts(owner)
                    self.assertEqual(rows[0]['status'], 'skipped')
                    snapshot.assert_not_called()
                    owner.logger.note.assert_not_called()
                    owner.logger.warning.assert_not_called()
                    if autofix:
                        load.assert_not_called()
            finally:
                CURRENT_TASK.reset(token)

    def test_routine_skips_are_quiet_but_blocked_work_is_visible(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from src.automation.artifact_exchange.research import log_results, notice, finalize_task_artifacts
        owner = SimpleNamespace(_artifacts=[], _artifact_results=[], logger=Mock())
        finalize_task_artifacts(owner)
        owner.logger.note.assert_not_called()
        owner.logger.warning.assert_not_called()
        self.assertEqual(owner._artifact_delivery_summary['unregistered'], 1)
        routine = [{'status': 'skipped', 'reason': reason} for reason in
                   ('publisher inactive: enabled=False, role=receiver', 'publisher disabled', 'autofix')]
        log_results(routine, owner)
        self.assertEqual(notice(routine), '')
        owner.logger.note.assert_not_called()
        owner.logger.warning.assert_not_called()
        actionable = [{'status': 'skipped', 'reason': 'asynchronous saves incomplete'},
                      {'status': 'skipped', 'id': 'prepared-package', 'reason': 'publisher disabled'},
                      {'status': 'failed', 'error': 'disk full'}]
        log_results(actionable, owner)
        owner.logger.warning.assert_not_called()
        self.assertIn('failed', notice(actionable))
        log_results([{'status': 'published', 'id': 'success'}], owner)
        owner.logger.note.assert_not_called()

    def test_many_task_artifacts_emit_one_summary_without_package_ids(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from src.automation.artifact_exchange.research import log_results, notice, finalize_task_artifacts
        records = [{'status': 'published', 'id': f'package-{i}'} for i in range(30)]
        records += [{'status': 'failed', 'id': 'failed-package', 'error': 'disk full'}]
        owner = SimpleNamespace(_artifacts=[], _artifact_results=records, logger=Mock())
        log_results(records, owner)
        finalize_task_artifacts(owner)
        owner.logger.note.assert_not_called()
        owner.logger.warning.assert_called_once()
        summary = owner.logger.warning.call_args.args[0]
        self.assertIn('total=31', summary)
        self.assertIn('"published": 30', summary)
        self.assertIn('"failed": 1', summary)
        self.assertIn('disk full', summary)
        self.assertNotIn('package-', summary)
        self.assertNotIn('failed-package', notice(records))

    def test_task_logs_delivery_before_capture_close_and_mail(self):
        from datetime import datetime
        from types import SimpleNamespace
        from unittest.mock import Mock
        from src.proj.util.script.autorun import AutoRunTask
        from src.proj.env.variable.files import UniqueFileList
        from src.automation.artifact_exchange.research import CURRENT_TASK, defer_mail
        import src.proj.util.script.autorun as autorun
        for fail in (False, True):
            with self.subTest(fail=fail):
                events = []
                captured = []
                capture_open = [True]
                def log(message, **kwargs):
                    self.assertTrue(capture_open[0], 'Delivery status must be captured')
                    captured.append(message)
                    events.append('log')
                def close(*args):
                    events.append('close')
                    capture_open[0] = False
                owner = SimpleNamespace(_artifact_results=[], _artifacts=[ArtifactSpec(self.source)],
                    task_name='order-test', init_time=datetime.now(), execution_status='Success',
                    should_forfeit=False, func_return=None, result=None, error_messages=[], execution_success=True,
                    source='test', task_recorder=Mock(), status='Success',
                    catchers=SimpleNamespace(exit=close),
                    logger=SimpleNamespace(note=log, warning=log, error=log,
                        get_conclusions=lambda level: [], draw_conclusions=lambda: 'summary'))
                def mail():
                    events.append('mail')
                    self.assertFalse(capture_open[0])
                    self.assertTrue(any(('failed' if fail else 'published') in m for m in captured))
                    self.assertEqual(owner.execution_status, 'Success')
                owner.send_email = mail
                files = UniqueFileList('test_order_exit_'+str(fail))
                files.append(self.source/'comparison.pdf')
                fake_proj = SimpleNamespace(exit_files=files, email_attachments=UniqueFileList('test_order_mail_'+str(fail)))
                if fail:
                    (self.pub.shared_root/'.stfolder').rmdir()
                token = CURRENT_TASK.set(owner)
                try:
                    defer_mail(lambda: events.append('deferred_mail') or {'status': 'sent'})
                    with patch.object(autorun, 'Proj', fake_proj), patch.object(autorun.Save, 'async_wait_all'), \
                            patch('src.automation.artifact_exchange.core.Config.load', return_value=self.pub):
                        AutoRunTask._finish_task(cast(AutoRunTask, owner), None, None, None)
                    self.assertLess(events.index('log'), events.index('close'))
                    self.assertLess(events.index('close'), events.index('deferred_mail'))
                    self.assertLess(events.index('deferred_mail'), events.index('mail'))
                    self.assertEqual(bool(owner.exit_files), fail)
                finally:
                    CURRENT_TASK.reset(token)
                    (self.pub.shared_root/'.stfolder').mkdir(exist_ok=True)

    def test_training_mail_waits_for_task_publication(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from src.automation.artifact_exchange.research import CURRENT_TASK, finalize_task_artifacts, run_deferred_mail
        from src.res.model.experiment.factor_sequence.training_mail import send_training_result
        owner = SimpleNamespace(_artifact_results=[], _artifacts=[], logger=Mock())
        token = CURRENT_TASK.set(owner)
        try:
            result = dict(name='attempt', model='test-model', seed=1, status='passed')
            log = self.source/'attempt.log'
            log.write_text('training output')
            with patch('src.automation.artifact_exchange.core.Config.load', return_value=self.pub), \
                    patch('src.proj.MACHINE', SimpleNamespace(emailable=True)), \
                    patch('src.proj.util.web.task_mail.TaskResultMail') as sender:
                sender.return_value.return_value = True
                state = send_training_result(self.source, result)
                self.assertEqual(state['status'], 'queued')
                sender.assert_not_called()
                self.assertFalse(list(self.pub.inbox.rglob('*.transfer.zip')))
                finalize_task_artifacts(owner)
                sender.assert_not_called()
                self.assertEqual(owner._artifact_results[0]['status'], 'published')
                run_deferred_mail(owner)
                self.assertEqual(state['status'], 'sent')
                attachments = sender.return_value.call_args.kwargs['attachments']
                self.assertEqual(attachments, [log])
                self.assertIn('published', sender.return_value.call_args.args[1])
        finally:
            CURRENT_TASK.reset(token)

    def test_task_bundle_replaces_queued_parts_only_after_success(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from src.proj.env.variable.files import UniqueFileList
        from src.res.rl_experimental.bundle import create_bundle, bundle_attachments
        from src.automation.artifact_exchange.research import CURRENT_TASK, finalize_task_artifacts
        from src.res.rl_experimental.bundle import handoff_result as handoff_bundle
        metadata = create_bundle(self.source, self.root/'bundles')
        originals = bundle_attachments(metadata)
        files = UniqueFileList('test_bundle_queued')
        for p in originals:
            files.append(p)
        owner = SimpleNamespace(_artifact_results=[], _artifacts=[], logger=Mock())
        token = CURRENT_TASK.set(owner)
        try:
            with patch('src.automation.artifact_exchange.core.Config.load', return_value=self.pub), \
                    patch('src.proj.Proj', SimpleNamespace(email_attachments=files, exit_files=UniqueFileList('test_bundle_exit'))):
                records = handoff_bundle(metadata, self.source, 'rl')
                self.assertEqual(records[0]['status'], 'prepared')
                self.assertEqual(bundle_attachments(metadata), originals)
                finalize_task_artifacts(owner)
                self.assertEqual(records[0]['status'], 'published')
                attachments = [Path(p) for p in files.pop_all()]
                self.assertFalse(any(p in originals for p in attachments))
                self.assertIn(metadata.with_suffix('.artifacts.json'), attachments)
        finally:
            CURRENT_TASK.reset(token)

    def test_analysis_selection_and_service_plan(self):
        (self.source/'weights.pt').write_bytes(b'weights')
        (self.source/'final_model.zip').write_bytes(b'weights')
        specs = analysis_specs(self.source, 'rl')
        self.assertEqual(set(specs[0].members), {'comparison.pdf', 'comparison.xlsx'})
        definition = service('plan', self.root/'config with spaces.json', self.rec)['definition']
        self.assertEqual(definition['StartInterval'], 300)
        self.assertIn(str(self.root/'config with spaces.json'), definition['ProgramArguments'])


if __name__ == '__main__':
    unittest.main()
