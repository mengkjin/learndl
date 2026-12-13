"""Back up declared rollback outputs and verify durable receipts before release."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Literal, TypedDict

from src.automation.scheduling.rollback_control import RollbackRequest, RollbackWindow, rollback_admission
from src.automation.scheduling.training_maintenance import quarantine_rollback_checkpoints
from src.shared.file_ops import atomic_json, fsync_dir, real_tree

__all__ = ['RollbackStage', 'execute_rollback']


@dataclass(frozen=True)
class RollbackStage:
    """One idempotent writer with a complete list of file outputs and a domain check."""

    name: str
    outputs: tuple[Path, ...]
    write: Callable[[], None]
    verify: Callable[[], None]
    inputs: tuple[Path, ...] = ()
    input_fingerprint: str = ""
    requires: tuple[Path, ...] = ()


class _Step(TypedDict):
    state: Literal['writing', 'verified']
    prior: list[str | None]
    output: list[str]


def _digest(path: Path) -> str:
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _copy(source: Path, target: Path) -> None:
    """Copy bytes and timestamps before atomically replacing the target."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f'.{target.name}-', dir=target.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        shutil.copy2(source, temporary)
        with temporary.open('rb') as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        fsync_dir(target.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _identity(root: Path, stages: Sequence[RollbackStage]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    owners: set[Path] = set()
    for stage in stages:
        if missing := set(stage.requires).difference(owners):
            raise ValueError(f'Rollback stage {stage.name} requires earlier verified outputs: {sorted(missing)}')
        if not stage.name or stage.name in result:
            raise ValueError(f'Invalid or repeated rollback stage: {stage.name!r}')
        paths = []
        for target in stage.outputs:
            path = real_tree(target)
            if '..' in path.parts or path != target or not path.is_relative_to(root) or path == root:
                raise ValueError(f'Rollback output is outside the data root: {target}')
            if path.exists() and not path.is_file():
                raise ValueError(f'Rollback output is not a regular file: {path}')
            if path in owners:
                raise ValueError(f'Rollback output has more than one owner: {path}')
            owners.add(path)
            paths.append(path.relative_to(root).as_posix())
        result[stage.name] = paths
    for stage in stages:
        for source in stage.inputs:
            if ('..' in source.parts or real_tree(source) != source or source in owners
                    or source == root or not source.is_relative_to(root)):
                raise ValueError(f'Invalid frozen rollback input: {source}')
    if not result or not owners:
        raise ValueError('Rollback must declare its output files before writing')
    return result


def _journal_path(directory: Path, request: RollbackRequest, stage_index: int) -> Path:
    return directory / 'rollback-journal' / request.id / str(stage_index)


def _load_step(folder: Path, outputs: tuple[Path, ...]) -> _Step | None:
    path = folder / 'receipt.json'
    if not path.exists():
        return None
    record: _Step = json.loads(path.read_text())
    if (record['state'] not in ('writing', 'verified') or len(record['prior']) != len(outputs)
            or len(record['output']) != (len(outputs) if record['state'] == 'verified' else 0)):
        raise RuntimeError(f'Invalid rollback receipt: {path}')
    return record


def _check_outputs(stage: RollbackStage, record: _Step) -> None:
    for path, expected in zip(stage.outputs, record['output'], strict=True):
        if not path.is_file() or _digest(path) != expected:
            raise RuntimeError(f'Verified rollback output was changed: {path}')


def _restore(folder: Path, stage: RollbackStage, record: _Step) -> None:
    for index, expected in enumerate(record['prior']):
        if expected is not None and _digest(folder / f'{index}.before') != expected:
            raise RuntimeError(f'Rollback backup verification failed: {stage.outputs[index]}')
    for index, (path, expected) in enumerate(zip(stage.outputs, record['prior'], strict=True)):
        if expected is None:
            if path.exists():
                path.unlink()
                fsync_dir(path.parent)
        else:
            _copy(folder / f'{index}.before', path)


def _prepare(folder: Path, stage: RollbackStage) -> _Step:
    prior = []
    for index, target in enumerate(stage.outputs):
        if target.is_file():
            backup = folder / f'{index}.before'
            _copy(target, backup)
            digest = _digest(backup)
            if digest != _digest(target):
                raise RuntimeError(f'Rollback output changed while taking its backup: {target}')
            prior.append(digest)
        else:
            prior.append(None)
    record: _Step = {'state': 'writing', 'prior': prior, 'output': []}
    atomic_json(folder / 'receipt.json', record)
    return record


def execute_rollback(
    *, directory: Path, root: Path, window: RollbackWindow, stages: Sequence[RollbackStage],
    verify: Callable[[], None],
) -> None:
    """Resume the same scoped writes and reopen the queue after independent verification."""
    if '..' in root.parts or real_tree(root) != root or not root.is_dir():
        raise ValueError('Rollback data root must be an absolute real directory')
    if '..' in directory.parts or directory.is_relative_to(root):
        raise ValueError('Rollback journal must be outside the data root')
    identity = _identity(root, stages)
    with rollback_admission(window, directory=directory) as request:
        manifest = directory / 'rollback-journal' / request.id / 'plan.json'
        inputs = {str(path.relative_to(root)): _digest(path) if path.is_file() else None
                  for stage in stages for path in stage.inputs}
        plan = {'root': str(root), 'stages': [[name, paths] for name, paths in identity.items()],
                'inputs': inputs, 'source_fingerprints': [stage.input_fingerprint for stage in stages],
                'dependencies': [[str(path.relative_to(root)) for path in stage.requires] for stage in stages]}
        if not manifest.exists():
            atomic_json(manifest, plan)
            # Publish each new ancestor before any output can be replaced.
            fsync_dir(manifest.parent.parent)
            fsync_dir(directory)
        elif json.loads(manifest.read_text()) != plan:
            raise RuntimeError('Rollback stage order or output inventory changed since preflight')

        records = [_load_step(_journal_path(directory, request, index), stage.outputs)
                   for index, stage in enumerate(stages)]
        seen_incomplete = False
        backup_bytes = 0
        for stage, record in zip(stages, records, strict=True):
            if record is not None and record['state'] == 'verified':
                if seen_incomplete:
                    raise RuntimeError('Rollback receipts are out of sequence')
                _check_outputs(stage, record)
            else:
                if seen_incomplete and record is not None:
                    raise RuntimeError('Rollback receipts are out of sequence')
                seen_incomplete = True
                if record is None:
                    backup_bytes += sum(path.stat().st_size for path in stage.outputs if path.is_file())
        if backup_bytes > shutil.disk_usage(directory).free:
            raise OSError('Insufficient space for the declared rollback backups')

        for index, (stage, record) in enumerate(zip(stages, records, strict=True)):
            folder = _journal_path(directory, request, index)
            if record is not None and record['state'] == 'verified':
                stage.verify()
                continue
            if record is None:
                record = _prepare(folder, stage)
                records[index] = record
                fsync_dir(folder.parent)
            else:
                _restore(folder, stage, record)
            stage.write()
            stage.verify()
            for path in stage.outputs:
                with path.open('rb') as stream:
                    os.fsync(stream.fileno())
                parent = path.parent
                while parent != root:
                    fsync_dir(parent)
                    parent = parent.parent
                fsync_dir(root)
            record['output'] = [_digest(path) for path in stage.outputs]
            record['state'] = 'verified'
            atomic_json(folder / 'receipt.json', record)
        verify()
        for stage, record in zip(stages, records, strict=True):
            if record is None or record['state'] != 'verified':
                raise RuntimeError(f'Missing verified rollback receipt for {stage.name}')
            _check_outputs(stage, record)
        for relative, expected in inputs.items():
            path = root / relative
            if (_digest(path) if path.is_file() else None) != expected:
                raise RuntimeError(f'Frozen rollback input changed during execution: {relative}')
        quarantine_rollback_checkpoints(request)
