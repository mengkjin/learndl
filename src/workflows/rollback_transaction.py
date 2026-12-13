"""Back up declared rollback outputs and verify durable receipts before release."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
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

__all__ = ['RollbackStage', 'execute_rollback', 'recover_unwritten_preflight', 'verify_stage_inventory']


@dataclass(frozen=True)
class RollbackStage:
    """One idempotent writer with a complete list of file outputs and a domain check."""

    name: str
    outputs: tuple[Path, ...]
    write: Callable[[], None] = field(compare=False)
    verify: Callable[[], None] = field(compare=False)
    inputs: tuple[Path, ...] = ()
    input_fingerprint: str = ""
    requires: tuple[Path, ...] = ()
    removals: tuple[Path, ...] = ()


class _Step(TypedDict):
    state: Literal['writing', 'verified']
    prior: list[str | None]
    output: list[str | None]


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


def _location(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def verify_stage_inventory(
    root: Path, stages: Sequence[RollbackStage], *, external_outputs: tuple[Path, ...] = (),
) -> dict[str, list[str]]:
    """Validate declared files and the order of their writers."""
    result: dict[str, list[str]] = {}
    owners: set[Path] = set()
    for stage in stages:
        if missing := set(stage.requires).difference(owners):
            raise ValueError(f'Rollback stage {stage.name} requires earlier verified outputs: {sorted(missing)}')
        if not stage.name or stage.name in result:
            raise ValueError(f'Invalid or repeated rollback stage: {stage.name!r}')
        if not set(stage.removals).issubset(stage.outputs):
            raise ValueError(f'Rollback stage {stage.name} removes an undeclared file')
        paths = []
        for target in stage.outputs:
            path = real_tree(target)
            if ('..' in path.parts or path != target or path == root
                    or not (path.is_relative_to(root) or path in external_outputs)):
                raise ValueError(f'Rollback output is outside the data root: {target}')
            if path.exists() and not path.is_file():
                raise ValueError(f'Rollback output is not a regular file: {path}')
            if path in owners:
                raise ValueError(f'Rollback output has more than one owner: {path}')
            owners.add(path)
            paths.append(_location(root, path))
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
        actual = _digest(path) if path.is_file() else None
        if actual != expected or (expected is None and path.exists()):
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


def recover_unwritten_preflight(directory: Path, pending: RollbackRequest, error: str) -> None:
    """Clear an obsolete request left by an unsuccessful drain, before any writes."""
    manifest = _journal_path(directory, pending, 0).parent / 'plan.json'
    if manifest.exists():
        return

    def reject(current: RollbackRequest) -> None:
        if current.id == pending.id and not manifest.exists():
            raise ValueError(error)

    with rollback_admission(pending.window, directory=directory, preflight=reject):
        raise ValueError(error)


def execute_rollback(
    *, directory: Path, root: Path, window: RollbackWindow, stages: Sequence[RollbackStage],
    verify: Callable[[], None], external_outputs: tuple[Path, ...] = (),
    verify_plan: Callable[[], None] | None = None,
) -> None:
    """Resume the same scoped writes and reopen the queue after independent verification."""
    if '..' in root.parts or real_tree(root) != root or not root.is_dir():
        raise ValueError('Rollback data root must be an absolute real directory')
    if '..' in directory.parts or directory.is_relative_to(root):
        raise ValueError('Rollback journal must be outside the data root')
    if any(path.is_relative_to(directory) for path in external_outputs):
        raise ValueError('The rollback journal cannot contain an external output')
    verify_stage_inventory(root, stages, external_outputs=external_outputs)
    def verify_before_first_write(request: RollbackRequest) -> None:
        if verify_plan is not None and not (_journal_path(directory, request, 0).parent / 'plan.json').exists():
            verify_plan()

    with rollback_admission(window, directory=directory, preflight=verify_before_first_write) as request:
        identity = verify_stage_inventory(root, stages, external_outputs=external_outputs)
        manifest = _journal_path(directory, request, 0).parent / 'plan.json'
        inputs = {str(path.relative_to(root)): _digest(path) if path.is_file() else None
                  for stage in stages for path in stage.inputs}
        plan = {'root': str(root), 'stages': [[name, paths] for name, paths in identity.items()],
                'inputs': inputs, 'source_fingerprints': [stage.input_fingerprint for stage in stages],
                'dependencies': [[_location(root, path) for path in stage.requires] for stage in stages]}
        if any(stage.removals for stage in stages):
            plan['removals'] = [[_location(root, path) for path in stage.removals] for stage in stages]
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
                if path in stage.removals:
                    if path.exists():
                        raise RuntimeError(f'Rollback did not remove {path}')
                    continue
                with path.open('rb') as stream:
                    os.fsync(stream.fileno())
                parent = path.parent
                fsync_dir(parent)
                while parent != root and parent.is_relative_to(root):
                    parent = parent.parent
                    fsync_dir(parent)
            record['output'] = [None if path in stage.removals else _digest(path) for path in stage.outputs]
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
