"""
API for launching dashboard of this project.
"""

from __future__ import annotations

import socket
import subprocess
import time
import webbrowser
from pathlib import Path

from src.proj import Base, Logger, PATH

__all__ = [
    'DashboardAPI', 'OptunaDBAPI', 'TSBoardAPI', 'archived_tensorboard_index',
    'model_tensorboard', 'saved_optuna_databases',
    'get_free_port', 'open_url', 'tensorboard_snapshot_ready',
]

def get_free_port(start_port=8080):
    """Finds an available TCP port starting from start_port."""
    port = start_port
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port  # Port is free!
            except OSError:
                port += 1  # Occupied, try next port

def open_url(host : str , port: int):
    # Wait 1.5 seconds for the server to spin up completely
    time.sleep(1.5)
    webbrowser.open(f"http://{host}:{port}/")

class DashboardAPI:
    """API for launching dashboard of this project."""
    @classmethod
    def optuna_dashboard(cls, db_path: Base.strPath | None = None, *, open_browser: bool = True):
        """
        Launch a specified study database or show the interactive Optuna menu.

        [API Interaction]:
          expose: true
          email: false
          roles: [developer, admin]
          risk: read_only
          lock_num: -1
          lock_timeout: 1
          disable_platforms: []
          execution_time: immediate
          memory_usage: medium
        """
        if db_path is None:
            OptunaDBAPI.launch(open_browser=open_browser)
        else:
            OptunaDBAPI.call_optuna_dashboard(db_path, open_browser=open_browser)

    @classmethod
    def tensorboard(cls, log_dir: Base.strPath | None = None, *, open_browser: bool = True):
        """
        Launch a specified log directory or show the interactive TensorBoard menu.

        [API Interaction]:
          expose: true
          email: false
          roles: [developer, admin]
          risk: read_only
          lock_num: -1
          lock_timeout: 1
          disable_platforms: []
          execution_time: immediate
          memory_usage: medium
        """
        if log_dir is None:
            TSBoardAPI.launch(open_browser=open_browser)
        else:
            TSBoardAPI.call_tensorboard(log_dir, open_browser=open_browser)

def saved_optuna_databases(paths=PATH):
    canonical = {p for pattern in ('*/*/results/optuna/*.sqlite3', '*/results/optuna/*.sqlite3')
                 for p in paths.model.glob(pattern)}
    names = {p.name for p in canonical}
    return sorted(canonical | {p for p in paths.optuna.rglob('*.sqlite3') if p.name not in names})


class OptunaDBAPI:
    """API for launching Optuna Dashboard."""
    @classmethod
    def call_optuna_dashboard(cls , db_path : Base.strPath , * , open_browser : bool = False):
        """
        Launch Optuna Dashboard via ``optuna-dashboard`` (blocks until user interrupt).

        Args:
            db_path: Path to the SQLite database file.
        """
        database = Path(db_path).resolve(strict=True)
        if not database.is_file():
            raise ValueError(f'Expected an SQLite database file: {database}')
        with database.open('rb') as stream:
            if stream.read(16) != b'SQLite format 3\x00':
                raise ValueError(f'Invalid SQLite header: {database}')
        # SQLite must not create a replacement if the study disappears after validation.
        storage = f'sqlite:///{database.as_uri()}?mode=rw&uri=true'
        try:
            port = get_free_port(8080)
            Logger.stdout(f"Optuna Dashboard will be launched on http://127.0.0.1:{port}/")
            if open_browser:
                import threading
                threading.Thread(target=open_url, args=("127.0.0.1",port)).start()
            subprocess.run(['optuna-dashboard', storage, '--port', str(port)], check=True)
        except KeyboardInterrupt:
            Logger.alert1("Optuna Dashboard stopped.")
        except Exception as e:
            Logger.error(f"Failed to launch Optuna Dashboard: {e}")
            Logger.print_exc(e)
            raise e

    @classmethod
    def run_latest_optuna_dashboard(cls , * , open_browser : bool = False , **kwargs):
        """
        Start Optuna Dashboard pointing at ``PATH.optuna/run`` if logs exist.
        """
        candidates = saved_optuna_databases()
        if not candidates:
            Logger.alert1("No local Optuna Dashboard database found in optuna folder")
            return
        candidates.sort(key = lambda x: x.stat().st_mtime , reverse = True)
        cls.call_optuna_dashboard(candidates[0] , open_browser = open_browser)

    @classmethod
    def launch(cls, *, open_browser: bool = False):
        """Select a study interactively only when no database was supplied."""
        from src.api.interaction.dashboard import OptunaMenu

        OptunaMenu(saved_optuna_databases, cls.run_latest_optuna_dashboard,
                   cls.call_optuna_dashboard).launch(open_browser=open_browser)


def tensorboard_snapshot_ready(tb_dir : Path) -> bool:
    """True when a tensorboard snapshot has a run folder with more than one file."""
    if not tb_dir.is_dir():
        return False
    for sub in tb_dir.iterdir():
        if sub.is_dir() and len(list(sub.glob('*'))) > 1:
            return True
    return False

def _archived_model_keys(name : str) -> tuple[str , str] | None:
    """Split ``{full_name}.{14-digit stamp}`` into ``(module, model_name)``.

    ``module`` is ``{module_type}@{module_name}``, with an ``st@`` prefix for short tests.
    ``model_name`` appends ``@{index}`` only when the index is at least 2.
    """
    from src.res.model.identity.names import split_full_name

    stem , sep , stamp = name.rpartition('.')
    if sep != '.' or len(stamp) != 14 or not stamp.isdigit():
        return None
    try:
        st , module_type , module_name , model_clean_name , index = split_full_name(stem)
    except ValueError:
        return None
    if not module_type or not module_name or not model_clean_name:
        return None
    module = f'{module_type}@{module_name}'
    if st:
        module = f'{st}@{module}'
    model_name = f'{model_clean_name}@{index}' if index and int(index) >= 2 else model_clean_name
    return module , model_name

def model_tensorboard(base: Path) -> Path:
    canonical = base / 'results/tensorboard'
    return canonical if canonical.is_dir() else base / 'snapshot/tensorboard'


def archived_tensorboard_index(root : Path) -> dict[str , dict[str , list[Path]]]:
    """Group archived model dirs that still contain tensorboard logs.

    Returns ``module -> model_name -> archive paths``, newest stamp first within each model.
    Directories whose names are not ``{full_name}.{YYYYMMDDHHMMSS}`` are skipped.
    """
    grouped : dict[str , dict[str , list[Path]]] = {}
    if not root.is_dir():
        return grouped
    entries : list[tuple[str , str , str , Path]] = []
    for path in root.iterdir():
        if not path.is_dir():
            continue
        keys = _archived_model_keys(path.name)
        if keys is None or not tensorboard_snapshot_ready(model_tensorboard(path)):
            continue
        module , model_name = keys
        entries.append((module , model_name , path.name.rpartition('.')[2] , path))
    entries.sort(key = lambda item: item[2] , reverse = True)
    for module , model_name , _stamp , path in entries:
        grouped.setdefault(module , {}).setdefault(model_name , []).append(path)
    return grouped

class TSBoardAPI:
    """API for launching TensorBoard."""
    @classmethod
    def call_tensorboard(cls , log_dir : Base.strPath , * , open_browser : bool = False):
        """
        Launch TensorBoard via ``uv run --frozen tensorboard --logdir`` (blocks until user interrupt).

        Args:
            log_dir: Directory containing event files.
        """
        if isinstance(log_dir , Path):
            log_dir = log_dir.as_posix()
        try:
            port = get_free_port(6006)
            Logger.stdout(f"TensorBoard will be launched on http://localhost:{port}/")
            if open_browser:
                import threading
                threading.Thread(target=open_url, args=("localhost",port)).start()
            subprocess.run(['uv' , 'run' , '--frozen' , 'tensorboard' , '--logdir' , log_dir , '--port' , str(port)])
        except KeyboardInterrupt:
            Logger.alert1("TensorBoard stopped.")
        except Exception as e:
            Logger.error(f"Failed to launch TensorBoard: {e}")
            Logger.print_exc(e)
            raise e

    @classmethod
    def run_local_tensorboard(cls , * , open_browser : bool = False , **kwargs):
        """
        Start TensorBoard pointing at ``PATH.tensorboard/run`` if logs exist.
        """
        log_dir = PATH.tsboard.joinpath('run')
        if not log_dir.exists():
            Logger.alert1("No local Tensorboard logs found in run folder")
            return
        cls.call_tensorboard(log_dir , open_browser = open_browser)

    @classmethod
    def launch(cls, *, open_browser: bool = False):
        """Supply the terminal menu with lazy data sources and launch operations."""
        from src.api.interaction.dashboard import TensorBoardMenu

        TensorBoardMenu(
            _trained_tensorboard_index, lambda: archived_tensorboard_index(PATH.model_archive),
            model_tensorboard, cls.run_local_tensorboard, cls.call_tensorboard,
        ).launch(open_browser=open_browser)


def _trained_tensorboard_index() -> dict[str, Path]:
    from src.api.pkgs.model import ModelAPI
    from src.res.model.core.model_path import ModelPath

    result: dict[str, Path] = {}
    for model in ModelAPI.available_models(include_short_test=True):
        candidate = ModelPath(model)
        path = model_tensorboard(candidate.base)
        if tensorboard_snapshot_ready(path):
            result[candidate.full_name] = path
    return result
