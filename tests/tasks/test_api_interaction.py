"""Exercise shared interactive defaults and standalone API use without loading CLI code."""
from __future__ import annotations

from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


class ApiInteractionTests(unittest.TestCase):
    def test_explicit_launch_and_storage_do_not_load_terminal_code(self):
        script = """
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from src.api.pkgs.dashboard import DashboardAPI, OptunaDBAPI, TSBoardAPI
from src.api.pkgs.storage import create_storage_report

with patch.object(OptunaDBAPI, 'call_optuna_dashboard') as study, patch.object(TSBoardAPI, 'call_tensorboard') as logs:
    DashboardAPI.optuna_dashboard(Path('study.db'), open_browser=False)
    DashboardAPI.tensorboard(Path('logs'), open_browser=False)
    study.assert_called_once_with(Path('study.db'), open_browser=False)
    logs.assert_called_once_with(Path('logs'), open_browser=False)

with TemporaryDirectory() as root, patch('src.proj.util.web.emailer.Email.send') as send:
    messages = []
    report = create_storage_report(root, output='snapshot.html', progress=messages.append)
    assert report['report'] == Path(root).resolve() / 'snapshot.html'
    assert report['report'].is_file()
    assert report['email_sent'] is None
    assert messages[-1].endswith(str(report['report']))
    send.assert_not_called()
assert 'src.api.cli' not in sys.modules
assert 'src.api.interaction' not in sys.modules
"""
        subprocess.run([sys.executable, '-B', '-c', script], cwd=Path(__file__).resolve().parents[2],
                       check=True, timeout=60)

    def test_optuna_rejects_missing_and_invalid_files_before_opening_browser(self):
        from src.api.pkgs import dashboard

        with (
            TemporaryDirectory() as root,
            patch.object(dashboard, 'get_free_port') as port,
            patch.object(dashboard.subprocess, 'run') as launch,
        ):
            path = Path(root) / 'missing.db'
            with self.assertRaises(FileNotFoundError):
                dashboard.DashboardAPI.optuna_dashboard(str(path))
            self.assertFalse(path.exists())
            path.write_bytes(b'not a study')
            for invalid in (path, Path(root)):
                with self.assertRaises(ValueError):
                    dashboard.DashboardAPI.optuna_dashboard(invalid)
            port.assert_not_called()
            launch.assert_not_called()

    def test_optuna_uses_existing_sqlite_uri_and_propagates_failure(self):
        from src.api.pkgs import dashboard

        with TemporaryDirectory() as root:
            path = Path(root).resolve() / 'study #1.sqlite3'
            db = sqlite3.connect(path)
            try:
                db.execute('CREATE TABLE example (id INTEGER)')
            finally:
                db.close()
            with (
                patch.object(dashboard, 'get_free_port', return_value=8081),
                patch.object(dashboard.subprocess, 'run',
                             side_effect=subprocess.CalledProcessError(1, 'optuna-dashboard')) as launch,
                patch.object(dashboard.Logger, 'error'),
                patch.object(dashboard.Logger, 'print_exc'),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                dashboard.DashboardAPI.optuna_dashboard(path, open_browser=False)
            launch.assert_called_once_with(
                ['optuna-dashboard', f'sqlite:///{path.as_uri()}?mode=rw&uri=true', '--port', '8081'],
                check=True,
            )

    def test_no_arguments_preserves_dashboard_selection(self):
        from src.api.interaction.ask import AskFlag, AskFor, LoopFlag
        from src.api.pkgs import dashboard

        db = Path('study.db')
        logs = Path('logs')
        selections = [
            AskFlag('valid').set_result(['Select Saved Optuna Dashboard database']),
            AskFlag('valid').set_result([db]),
            AskFlag('valid').set_result(['Trained Models Tensorboard logs']),
            AskFlag('valid').set_result(['chosen']),
        ]
        with (
            patch.object(AskFor, 'LoopTillExit', side_effect=[[LoopFlag()], [LoopFlag()]]),
            patch.object(AskFor, 'Options', side_effect=selections),
            patch('src.api.interaction.dashboard.os.chdir'),
            patch.object(dashboard, 'saved_optuna_databases', return_value=[Path('other.db'), db]),
            patch.object(dashboard, '_trained_tensorboard_index', return_value={'other': Path('unused'), 'chosen': logs}),
            patch.object(dashboard.OptunaDBAPI, 'call_optuna_dashboard') as study,
            patch.object(dashboard.TSBoardAPI, 'call_tensorboard') as board,
        ):
            dashboard.DashboardAPI.optuna_dashboard()
            dashboard.DashboardAPI.tensorboard()
        study.assert_called_once_with(db, open_browser=True)
        board.assert_called_once_with(logs, open_browser=True)

    def test_archived_dashboard_uses_selected_module_and_model(self):
        from src.api.interaction.ask import AskFlag, AskFor, LoopFlag
        from src.api.pkgs import dashboard

        folder = Path('nn@gru@gru_day.20240601120000')
        candidates = {'nn@gru': {'gru_day': [folder]}}
        choices = ['Archived Models Tensorboard logs', 'nn@gru', 'gru_day', folder.name]
        with (
            patch.object(AskFor, 'LoopTillExit', return_value=[LoopFlag()]),
            patch.object(AskFor, 'Options', side_effect=[AskFlag('valid').set_result([v]) for v in choices]) as prompts,
            patch('src.api.interaction.dashboard.os.chdir'),
            patch.object(dashboard, 'archived_tensorboard_index', return_value=candidates),
            patch.object(dashboard, 'model_tensorboard', return_value=folder / 'results/tensorboard') as resolve,
            patch.object(dashboard.TSBoardAPI, 'call_tensorboard') as board,
        ):
            dashboard.DashboardAPI.tensorboard(open_browser=False)
        self.assertIn('nn@gru', prompts.call_args_list[-2].kwargs['title'])
        self.assertIn('nn@gru / gru_day', prompts.call_args_list[-1].kwargs['title'])
        resolve.assert_called_once_with(folder)
        board.assert_called_once_with(folder / 'results/tensorboard', open_browser=False)

    def test_unavailable_terminal_does_not_confirm_or_launch(self):
        from src.api.pkgs import DataAPI, ModelAPI
        from src.api.pkgs.dashboard import DashboardAPI, OptunaDBAPI, TSBoardAPI
        from src.api.pkgs.preprocess import PreProcessorTask

        with (
            patch('sys.stdin', None),
            patch.object(PreProcessorTask, 'reconstruct') as rebuild,
            patch('src.api.pkgs.data.wrap_update') as update,
            patch.object(OptunaDBAPI, 'call_optuna_dashboard') as study,
            patch.object(TSBoardAPI, 'call_tensorboard') as board,
        ):
            DataAPI.reconstruct_train_data(confirm=1)
            ModelAPI.reconstruct_train_data()
            DashboardAPI.optuna_dashboard()
            DashboardAPI.tensorboard()
            study.assert_not_called()
            board.assert_not_called()
            rebuild.assert_not_called()
            update.assert_not_called()

            DataAPI.reconstruct_train_data(confirm=0)
            ModelAPI.reconstruct_train_data(confirm=False)
            rebuild.assert_called_once_with(frame='fit', confirm=False)
            update.assert_called_once_with(PreProcessorTask.update, 'reconstruct historical data', frame='fit', confirm=False)
