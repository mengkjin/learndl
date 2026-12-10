"""Exercise the resume script options and completion of background model PDFs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from src.api.pkgs.model import ModelAPI
from src.res.model.model_module.application.trainer import ModelTrainer
from src.res.model.util.trainer.deferred_test_pdf import DeferredTestPDF


class ResumePDFOptionsTest(TestCase):
    def test_api_defaults_to_plotting_and_waiting(self):
        with patch.object(ModelTrainer, 'resume_testing') as dispatch:
            ModelAPI.resume_testing()
        dispatch.assert_called_once_with(force_resume=False, test_plot=True, wait_async_save=True)

    def test_script_accepts_interactive_metadata_and_both_option_spellings(self):
        from runpy import run_path
        from src.api.util.backend.recorder import BackendTaskRecorder

        script = Path(__file__).resolve().parents[1] / 'scripts/1_autorun/4_resume_testing.py'
        for args in (['--test_plot', 'False', '--wait_async_save', 'False'],
                     ['--no-test-plot', '--no-wait-async-save']):
            captured = {}
            def decorate(func):
                def record(**options):
                    captured.update(BackendTaskRecorder.parse_kwargs(options))
                return record
            with (patch('sys.argv', [str(script), '--source', 'app', '--task_id', 'request-1', *args]),
                  patch('src.proj.util.script.ScriptTool', return_value=decorate)):
                run_path(str(script), run_name='__main__')
            self.assertIs(captured['test_plot'], False)
            self.assertIs(captured['wait_async_save'], False)
            self.assertEqual(captured['task_id'], 'request-1')

    def test_finished_report_write_failure_reaches_the_trainer(self):
        from concurrent.futures import Future
        from src.res.model.util.trainer.base_trainer import BaseTrainer

        write = Future()
        write.set_exception(OSError('disk full'))
        trainer = Mock(spec=BaseTrainer)
        trainer.test_report_futures = [write]
        with self.assertRaisesRegex(OSError, 'disk full'):
            BaseTrainer.wait_test_reports(trainer)
        self.assertEqual(trainer.test_report_futures, [])

    def test_next_model_runs_before_pdf_completion_and_batch_waits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            models = [SimpleNamespace(base=root / name) for name in ('first', 'second')]
            for model in models:
                model.base.mkdir()
            output = models[0].base / 'detailed_alpha_plot.pdf'
            output.write_bytes(b'previous')
            started = Event()
            next_model = Event()
            snapshots = []

            def render(_figures, path):
                started.set()
                if not next_model.wait(5):
                    raise TimeoutError('Second model did not start while PDF was pending')
                path.write_bytes(b'rendered')
                return True

            def evaluate(**kwargs):
                pdf = kwargs['deferred_test_pdf']
                if kwargs['base_path'] is models[0]:
                    pdf.submit({}, output)
                    pdf.publish = lambda installed: snapshots.append((installed, output.read_bytes()))
                else:
                    self.assertTrue(started.wait(5))
                    self.assertEqual(output.read_bytes(), b'previous')
                    next_model.set()

            with (patch.object(ModelTrainer, 'resumable_models', return_value=models),
                  patch.object(ModelTrainer, 'GO', side_effect=evaluate),
                  patch('src.res.model.util.data.training_analysis_snapshot.refresh_snapshot',
                        return_value={'generation': 'test', 'recomputed_years': [], 'reused_years': []}),
                  patch('src.res.model.util.trainer.deferred_test_pdf.figs_to_pdf', side_effect=render),
                  patch('src.proj.Proj.exit_files.ban')):
                ModelTrainer.resume_testing(factors=False, wait_async_save=False)
            self.assertEqual(output.read_bytes(), b'rendered')
            self.assertEqual(snapshots, [(True, b'rendered')])
            self.assertEqual(list(output.parent.glob('.*.tmp')), [])

    def test_no_plot_preserves_and_does_not_attach_existing_pdf(self):
        from src.res.model.callback.test.detail import DetailedAlphaAnalysis

        with TemporaryDirectory() as tmp:
            output = Path(tmp) / 'detailed_alpha_plot.pdf'
            output.write_bytes(b'existing PDF')
            callback = Mock(spec=DetailedAlphaAnalysis)
            callback.config = SimpleNamespace(model_name='test')
            callback.plot_enabled = False
            callback.path_result_plot = output
            callback.path_result_data = output.with_name('detailed_alpha_data.tar')
            callback.table_vb_levels = {}
            callback.figure_vb_levels = {}
            callback.test_figures = {'stale': object()}
            callback.test_results = {}
            with (patch('src.res.model.callback.test.detail.save_report') as data_save,
                  patch('src.proj.db.io.async_saver.AsyncSaver.figs') as pdf_save,
                  patch('src.proj.Proj.exit_files.append') as attach):
                DetailedAlphaAnalysis.display_export(callback)
            data_save.assert_called_once()
            pdf_save.assert_not_called()
            self.assertEqual(output.read_bytes(), b'existing PDF')
            self.assertNotIn(output, [call.args[0] for call in attach.call_args_list])

    def test_failed_render_preserves_existing_pdf_and_excludes_it_from_publication(self):
        with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=1) as pool:
            output = Path(tmp) / 'detailed_alpha_plot.pdf'
            output.write_bytes(b'existing')
            finalization = Mock()
            pdf = DeferredTestPDF(pool)
            pdf.publish = finalization
            with patch('src.res.model.util.trainer.deferred_test_pdf.figs_to_pdf', side_effect=OSError('render failed')):
                pdf.submit({}, output)
                with self.assertRaisesRegex(OSError, 'render failed'):
                    pdf.finish(model_succeeded=True)
            self.assertEqual(output.read_bytes(), b'existing')
            finalization.assert_called_once_with(False)
