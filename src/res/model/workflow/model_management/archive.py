"""Archive and restore training directories under lifecycle and downstream checks."""
from __future__ import annotations

from datetime import datetime
import shutil
from typing import TYPE_CHECKING

from src.proj import PATH, Logger

if TYPE_CHECKING:
    from src.res.model.core.model_path import ModelPath

__all__ = ['move_to_archive', 'resume_from_archive']


def move_to_archive(model: ModelPath) -> None:
    """move model to archive"""
    from src.res.model.lifecycle.state import LifecycleState
    from src.res.model.workflow.model_management.policy import check_downstream, check_references, check_restore
    from src.shared.model_provenance import metadata_path, read_properties

    source = model.base
    assert source.is_dir(), f'{source} does not exist'
    with LifecycleState(source).lock(existing_only=True):
        fp = read_properties(metadata_path(source, 'property.jsonl')).get('build', {}).get('fingerprint', '')
        check_references(model.full_name, fp)
        if fp:
            check_restore(source, fp)
        check_downstream(model.full_name, fp)
        model.log_operation('move_to_archive')
        target = PATH.model_archive.joinpath(f'{model.full_name}.{datetime.now().strftime("%Y%m%d%H%M%S")}')
        assert not target.exists(), f'{target} already exists'
        from src.ops.scheduling.model_dependency_changes import dependency_change

        with dependency_change(source):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(source, target)
    Logger.success(f'{PATH.relative(source)} has been moved to archive {PATH.relative(target)}')


def resume_from_archive(cls: type[ModelPath], start_with: str):
    """
    revert model from archive
    full_name can be the full name of the model, or the full name of the model with the datetime suffix
    """
    candidates = [path for path in PATH.model_archive.glob('*')
                  if path.is_dir() and path.name != 'build_packages' and path.name.startswith(start_with)
                  and not (path / '.build-preview-only').exists()]
    if not candidates:
        Logger.alert1(f'No candidates found for {start_with}')
        return None
    if len(candidates) == 1:
        source = candidates[0]
    else:
        Logger.alert1(f'Multiple ({len(candidates)}) candidates found for {start_with}, please choose one by yourself:')
        for i , candidate in enumerate(candidates):
            Logger.note(f'{i+1:02d}. {PATH.relative(candidate)}')
        source = candidates[int(input(f'Which one to choose? (1-{len(candidates)}): ').strip()) - 1]
    model_path = cls(source.name.split('.')[0])
    model_path = model_path.with_new_index(model_path.find_new_index(folder_not_exist = True))
    target = model_path.base
    from src.ops.scheduling.model_dependency_changes import dependency_change

    from src.res.model.lifecycle.state import LifecycleState
    from src.res.model.workflow.model_management.policy import prepare_directory_restore

    with LifecycleState(source).lock(existing_only=True), dependency_change(target):
        prepare_directory_restore(source, model_path.full_name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(source, target)
    Logger.success(f'{PATH.relative(source)} has been reverted from archive {PATH.relative(target)}')
    model_path.log_operation('resume_from_archive')
    return model_path
