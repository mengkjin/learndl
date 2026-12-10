"""Retire disabled portfolio histories before retrying the frozen 0.7.28/002 retest."""
from __future__ import annotations

import json
from pathlib import Path

from src.automation.artifact_exchange.core import digest
from src.automation.scheduling.config import runtime_dir
from src.automation.scheduling.git_update import training_blocker
from src.automation.scheduling.maintenance_gate import permit
from src.automation.version_patch import ROOT, code_lease, status
from src.proj import Logger, MACHINE, PATH
from src.res.model.util import ModelConfig, ModelPath
from src.res.model.util.lifecycle import ModelLifecycle
from src.shared.file_ops import atomic_json, fsync_dir, real_tree

MODELS = ('nn/gru@gruRTN_day', 'nn/gru@gru_avg', 'nn/gru@gru_day')
FAMILIES = ('reinforce', 'screen')


def inventory(folder: Path) -> dict[str, str]:
    if not folder.is_dir():
        raise ValueError(f'Expected portfolio directory: {folder}')
    files = {}
    for path in folder.rglob('*'):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f'Unexpected portfolio entry: {path}')
        if path.is_file():
            files[path.relative_to(folder).as_posix()] = digest(path)
    return files


def retire(source: Path, archive: Path) -> int:
    real_tree(source)
    real_tree(archive)
    receipt = real_tree(archive.with_suffix('.json'))
    if not receipt.exists():
        if archive.exists():
            raise ValueError(f'Unreceipted backup: {archive}')
        if not source.exists():
            return 0
        atomic_json(receipt, inventory(source))
    expected = json.loads(receipt.read_text())
    if source.exists():
        if archive.exists() or inventory(source) != expected:
            raise ValueError(f'Conflicting portfolio or backup: {source}')
        source.rename(archive)
        fsync_dir(source.parent)
        fsync_dir(archive.parent)
    if inventory(archive) != expected:
        raise ValueError(f'Portfolio backup checksum mismatch: {archive}')
    return len(expected)


def main() -> None:
    if not MACHINE.platform_server or ROOT.resolve() != PATH.production.resolve():
        raise RuntimeError('Requires the production server checkout')
    directory = runtime_dir()
    with permit(exclusive=True, blocking=False, task_class='git'), code_lease(directory):
        failed = status(ROOT, directory.parent)['failed']
        if not failed or failed['patch'] != '0.7.28/002' or failed['status'] not in ('failed', 'interrupted'):
            raise RuntimeError('Requires a stopped, failed 0.7.28/002 attempt')
        if blocker := training_blocker():
            raise RuntimeError(blocker)
        work = real_tree(PATH.model / '.version-patch-0.7.28-002')
        frozen = json.loads((work / 'scope.json').read_text())
        if sorted(frozen['models']) != sorted(MODELS):
            raise ValueError('Frozen scope differs from the authorized three daily models')
        for relative in MODELS:
            base = real_tree(PATH.model / relative)
            with ModelLifecycle(base).lock():
                if (work / relative / 'plan.json').exists():
                    raise ValueError(f'{relative} already has a validated installation plan')
                config = ModelConfig(ModelPath(base), stage=2, resume=1, selection=0, short_test=False)
                tasks = config.callback_kwargs.get('DetailedAlphaAnalysis', {}).get('tasks', ['factor', 't50'])
                for family in FAMILIES:
                    if family in tasks:
                        raise ValueError(f'{relative} still requests {family}')
                    name = f'{family}_fmp_test'
                    count = retire(base / 'snapshot/detailed_alpha' / name,
                                   work / 'retired-portfolios' / relative / name)
                    Logger.note(f'{relative} {name}: {count} archived files verified')


if __name__ == '__main__':
    main()
