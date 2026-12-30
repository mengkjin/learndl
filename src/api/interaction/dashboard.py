"""Terminal dashboard menus with launch operations and data sources provided by the caller."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Protocol

from src.proj import PATH, Logger
from .ask import AskFor

__all__ = ['OptunaMenu', 'TensorBoardMenu']


class _Latest(Protocol):
    def __call__(self, *, open_browser: bool) -> None: ...


class _Serve(Protocol):
    def __call__(self, path: Path, /, *, open_browser: bool) -> None: ...


@dataclass(frozen=True)
class OptunaMenu:
    databases: Callable[[], list[Path]]
    latest: _Latest
    serve: _Serve

    def run_saved_optuna_dashboard(self, *, open_browser: bool = False, **kwargs):
        """
        Interactively pick a saved Optuna Dashboard database and launch it.
        """
        candidates = self.databases()
        if not candidates:
            Logger.alert1('No available Optuna Dashboard databases found')
            return
        flag = AskFor.Options(
            candidates,
            confirm=False,
            multiple=False,
            title='Choose from available Optuna Dashboard databases:',
            help_description='SQLite studies under model results and the standalone study directory; sorted by modification time elsewhere.',
        )
        if flag.result is None:
            return
        self.serve(flag.result, open_browser=open_browser)

    def choose_to_delete_optuna_record(self, **kwargs):
        """
        Interactively pick Optuna Dashboard database(s) to delete.
        """
        for loop in AskFor.LoopTillExit(message='Do you want to delete more Optuna Dashboard databases?'):
            candidates = self.databases()
            if not candidates:
                Logger.alert1('No available Optuna Dashboard databases found')
                return
            flag = AskFor.Options(
                candidates,
                multiple=True,
                confirm=True,
                title='Choose from available Optuna Dashboard databases to delete:',
                help_description='Permanently removes the selected SQLite study files.',
            )
            if loop.set_flag(flag):
                for db_path in flag.results:
                    Path(db_path).unlink()
                Logger.success(f'Deleted {len(flag.results)} Optuna Dashboard databases')

    def launch_option_menu(self, *, open_browser: bool = False):
        """
        launch Optuna Dashboard CLI menu for local runs, saved databases.
        """
        os.chdir(PATH.main)
        Logger.success('What do you want to do with Optuna Dashboard?')
        options = {
            'Latest Run Optuna Dashboard database': self.latest,
            'Select Saved Optuna Dashboard database': self.run_saved_optuna_dashboard,
            'Clear Optuna Dashboard database': self.choose_to_delete_optuna_record,
        }
        option_help = {
            'Latest Run Optuna Dashboard database': 'Open the most recently modified study SQLite file.',
            'Select Saved Optuna Dashboard database': 'Pick any saved study database interactively.',
            'Clear Optuna Dashboard database': 'Delete one or more study SQLite files.',
        }
        flag = AskFor.Options(
            list(options),
            multiple=False,
            confirm=False,
            allow_back=False,
            title='What do you want to do with Optuna Dashboard?',
            help_description='Local Optuna Dashboard launcher; requires optuna-dashboard in the environment.',
            option_help=option_help,
        )
        if flag.result:
            options[flag.result](open_browser=open_browser)
        return flag

    def launch(self, *, open_browser: bool = False):
        """
        launch Optuna Dashboard menu iteratively.
        """
        for loop in AskFor.LoopTillExit(False):
            loop.set_flag(self.launch_option_menu(open_browser=open_browser))


@dataclass(frozen=True)
class TensorBoardMenu:
    trained: Callable[[], dict[str, Path]]
    archived: Callable[[], dict[str, dict[str, list[Path]]]]
    model_path: Callable[[Path], Path]
    latest: _Latest
    serve: _Serve

    def run_trained_models_tensorboard(self, *, open_browser: bool = False):
        """
        Interactively pick a trained model with preserved tensorboard snapshots and launch TB.
        """
        candidates = self.trained()
        if len(candidates) == 0:
            Logger.alert1('No available models with tensorboard logs found')
            return
        flag = AskFor.Options(
            list(candidates),
            multiple=False,
            confirm=False,
            title='Which model to launch TensorBoard?',
            help_description='Models with results/tensorboard subfolders containing event files.',
        )
        if flag.result is None:
            return
        self.serve(candidates[flag.result], open_browser=open_browser)

    def run_archived_models_tensorboard(self, *, open_browser: bool = False, **kwargs):
        """
        Pick an archived model by module, model name, then archive folder, and launch TensorBoard.
        """
        grouped = self.archived()
        if not grouped:
            Logger.alert1('No archived models with tensorboard logs found')
            return
        modules = sorted(grouped)
        while True:
            flag = AskFor.Options(
                modules,
                multiple=False,
                confirm=False,
                allow_back=True,
                title='Choose module of archived models:',
                help_description='Archived models under PATH.model_archive that contain TensorBoard results.',
            )
            if not flag.valid or flag.result is None:
                return
            module = flag.result
            model_names = sorted(grouped[module])
            while True:
                flag = AskFor.Options(
                    model_names,
                    multiple=False,
                    confirm=False,
                    allow_back=True,
                    title=f'Choose model name under {module}:',
                    help_description='Model names archived under the selected module.',
                )
                if not flag.valid or flag.result is None:
                    break
                model_name = flag.result
                archives = grouped[module][model_name]
                flag = AskFor.Options(
                    [path.name for path in archives],
                    multiple=False,
                    confirm=False,
                    allow_back=True,
                    title=f'Choose archive of {module} / {model_name}:',
                    help_description='Full archive folder name, newest timestamp first.',
                )
                if not flag.valid or flag.result is None:
                    continue
                chosen = next(path for path in archives if path.name == flag.result)
                self.serve(self.model_path(chosen), open_browser=open_browser)
                return

    def run_packed_tensorboard(self, *, open_browser: bool = False, **kwargs):
        """
        Interactively pick a packed ``.tar`` of TensorBoard logs, unpack to temp, and launch.
        """
        packed_tars = list(PATH.tsboard.glob('*.tar'))
        if len(packed_tars) == 0:
            Logger.alert1('No packed Tensorboard logs found in tar folder')
            return
        flag = AskFor.Options(
            [packed_tar.name for packed_tar in packed_tars],
            multiple=False,
            confirm=False,
            title='Choose from available packed Tensorboard tar files:',
            help_description='Archived TensorBoard exports under PATH.tsboard; unpacked to temp before launch.',
        )
        if flag.result is None:
            return

        log_dir = PATH.tsboard.joinpath('temp_run')
        shutil.rmtree(log_dir, ignore_errors=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        shutil.unpack_archive(PATH.tsboard.joinpath(flag.result), log_dir)
        self.serve(log_dir, open_browser=open_browser)

    def choose_to_delete_tensorboard_record(self, **kwargs):
        """
        Interactively pick TensorBoard log(s) to delete.
        """
        for loop in AskFor.LoopTillExit(message='Do you want to delete more TensorBoard logs?'):
            candidates = list(PATH.tsboard.glob('*.tar'))
            if not candidates:
                Logger.alert1('No available TensorBoard logs found')
                return
            flag = AskFor.Options(
                [log_dir.relative_to(PATH.tsboard) for log_dir in candidates],
                multiple=True,
                confirm=True,
                title='Choose from available TensorBoard logs to delete:',
                help_description='Delete packed .tar TensorBoard archives from PATH.tsboard.',
            )
            if loop.set_flag(flag):
                for log_dir in flag.results:
                    PATH.tsboard.joinpath(log_dir).resolve().unlink()
                Logger.success(f'Deleted {len(flag.results)} TensorBoard logs')

    def launch_option_menu(self, *, open_browser: bool = False):
        """
        launch TensorBoard CLI menu for local runs, trained models, archived models, or packed archives.
        """
        os.chdir(PATH.main)
        Logger.success('Will launch TensorBoard for the following options:')

        options = {
            'Latest Tensorboard logs in run folder': self.latest,
            'Trained Models Tensorboard logs': self.run_trained_models_tensorboard,
            'Archived Models Tensorboard logs': self.run_archived_models_tensorboard,
            'Delete TensorBoard logs': self.choose_to_delete_tensorboard_record,
        }
        option_help = {
            'Latest Tensorboard logs in run folder': 'Serve PATH.tensorboard/run (current training session).',
            'Trained Models Tensorboard logs': 'Pick a model checkpoint tree with saved TB snapshots.',
            'Archived Models Tensorboard logs': 'Pick an archived model by module, model name, then archive folder.',
            'Delete TensorBoard logs': 'Remove packed .tar archives from PATH.tsboard.',
        }
        flag = AskFor.Options(
            list(options),
            multiple=False,
            confirm=False,
            allow_back=False,
            title='What do you want to do with TensorBoard?',
            help_description='Launch TensorBoard via uv; blocks until Ctrl+C in the serving pane.',
            option_help=option_help,
        )
        if flag.result:
            options[flag.result](open_browser=open_browser)
        return flag

    def launch(self, *, open_browser: bool = False):
        """
        launch TensorBoard menu iteratively.
        """
        for loop in AskFor.LoopTillExit(False):
            loop.set_flag(self.launch_option_menu(open_browser=open_browser))
