"""Installation and watchdog status for the isolated Baidu backup worker."""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from src.automation.paths import ROOT

__all__ = ['UNIT', 'backup_targets', 'backup_status', 'state_dir']

UNIT = 'learndl-baidu-backup'


def state_dir() -> Path:
    from src.proj import PATH

    return PATH.runtime / 'baidu_backup'


def backup_targets() -> dict[Path, str]:
    from src.proj import PATH
    from .autofix_store import state_dir as control_state

    directory = state_dir()
    buffer = BytesIO()
    with ZipFile(buffer, 'w', compression=ZIP_DEFLATED) as archive:
        sources = ROOT / 'src' / 'automation' / 'baidu_backup'
        for path in sorted(sources.glob('*.py')):
            archive.writestr(ZipInfo(f'baidu_backup/{path.name}'), path.read_bytes(), compress_type=ZIP_DEFLATED)
        for package in ('src', 'src/automation', 'src/automation/scheduling'):
            archive.writestr(ZipInfo(f'{package}/__init__.py'), b'')
        archive.writestr(ZipInfo('src/automation/scheduling/pause_state.py'),
                         Path(__file__).with_name('pause_state.py').read_bytes(), compress_type=ZIP_DEFLATED)
        archive.writestr(ZipInfo('__main__.py'), b'from baidu_backup.cli import main\nraise SystemExit(main())\n')
    config = {'state': str(directory), 'checkout': str(ROOT), 'data': str(PATH.data), 'models': str(PATH.model),
              'runtime': str(PATH.runtime), 'reserve_bytes': 5 * 1024**3,
              'bridge': str(directory / 'baidu-sdk'), 'pause_control': str(control_state())}
    return {directory / 'worker.pyz': buffer.getvalue().hex(),
            directory / 'worker.json': json.dumps(config, sort_keys=True).encode().hex()}


def backup_status() -> dict:
    directory = state_dir()
    if not (directory / 'enabled').is_file():
        return {'phase': 'awaiting_activation'}
    path = directory / 'status.json'
    if not path.exists():
        return {'phase': 'awaiting_first_tick'}
    return json.loads(path.read_text())
