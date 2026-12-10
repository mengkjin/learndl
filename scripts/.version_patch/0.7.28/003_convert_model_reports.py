# description: Replace model evaluation XLSX reports with Feather table bundles.
# content: Convert local and synchronized model results in parallel and update archived build indexes.
# email: False
# mode: os

"""Migrate the two model evaluation workbooks and retain checksummed originals for recovery."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import shutil
from uuid import uuid4

from src.automation.artifact_exchange.core import Config, digest, locked, real_tree
from src.automation.artifact_exchange.model_builds import INDEX, PENDING, archived_builds
from src.automation.version_patch import Context
from src.proj import Logger, PATH
from src.res.model.util.core.model_path import source_models
from src.res.model.util.lifecycle import ModelLifecycle
from src.shared.file_ops import atomic_json, fsync_dir
from src.shared.model_report import REPORT_NAMES, ReportReader, convert_workbook

__all__ = ['apply', 'verify']

TASK = 'model_report_feather'
RECEIPT = 'converted-model-reports.json'
WORKBOOKS = tuple(sorted(Path(name).with_suffix('.xlsx').name for name in REPORT_NAMES))


def _inventory(config):
    local = {real_tree(path) for _, path, _ in source_models(PATH.model)}
    archives = {real_tree(path) for path, _ in archived_builds(config, pending=True)}
    external = config.results / 'external/models'
    loose = {real_tree(path.parent.parent) for pattern in ('*/*/build*/results/*.xlsx',
                                                          'archive/*/*/build*/results/*.xlsx')
             for path in external.glob(pattern) if path.name in WORKBOOKS}
    jobs = []
    for base in sorted(local | archives | loose):
        external = base in archives
        index = json.loads((base / INDEX).read_text()) if external else None
        for workbook in WORKBOOKS:
            relative = f'results/{workbook}'
            source = base / relative
            if not source.is_file() or source.is_symlink():
                continue
            if index is not None and (base / PENDING).exists():
                raise ValueError(f'Finish pending model delivery before converting {source}')
            files = index['files'] if index is not None else {}
            previous = files.get(relative)
            original = digest(source)
            if previous and previous['sha256'] != original:
                raise ValueError(f'Workbook differs from the archived build index: {source}')
            target = source.with_suffix('.tar')
            jobs.append(dict(base=str(base), relative=relative, sha256=original, external=external,
                             stamp=[source.stat().st_size, source.stat().st_mtime_ns],
                             canonical=digest(target) if target.is_file() else None))
    return jobs


def _backup(source, backup, sha):
    if not backup.is_file():
        if digest(source) != sha:
            raise ValueError(f'Workbook changed before backup: {source}')
        temp = backup.with_name(f'.{backup.name}.{uuid4().hex}')
        try:
            with source.open('rb') as old, temp.open('wb') as new:
                shutil.copyfileobj(old, new)
                new.flush()
                os.fsync(new.fileno())
            if digest(temp) != sha:
                raise ValueError(f'Workbook changed during backup: {source}')
            temp.replace(backup)
            fsync_dir(backup.parent)
        finally:
            temp.unlink(missing_ok=True)
    if digest(backup) != sha:
        raise ValueError(f'Workbook backup checksum mismatch: {backup}')


def _install(job, directory):
    base = Path(job['base'])
    relative = job['relative']
    source = base / relative
    target = source.with_suffix('.tar')
    staged = directory / 'new.tar'
    stamp = directory / 'installed.json'
    expected = job['canonical']
    if expected is None:
        expected = digest(staged)
    if source.is_file() and digest(source) != job['sha256']:
        raise ValueError(f'Workbook changed during conversion: {source}')
    if target.is_file():
        if digest(target) != expected:
            raise ValueError(f'Model report changed during conversion: {target}')
    else:
        # Stage beside the destination so the final replacement works across filesystems.
        pending = target.with_name(f'.{target.name}.{TASK}')
        _backup(staged, pending, expected)
        pending.replace(target)
        fsync_dir(target.parent)
    with ReportReader(target) as report:
        if not report.sheet_names:
            raise ValueError(f'Empty converted model report: {target}')
        if job['canonical'] is not None:
            # A pre-existing TAR may have been produced by another run. Check its
            # Feather payloads before retiring the only live workbook.
            for sheet in report.sheet_names:
                report.table(sheet)
    if job['external']:
        index_path = base / INDEX
        index = json.loads(index_path.read_text())
        files = index['files']
        new_relative = target.relative_to(base).as_posix()
        old = files.pop(relative, None)
        if old and old['sha256'] != job['sha256']:
            raise ValueError(f'Workbook index changed during conversion: {source}')
        record = files.get(new_relative)
        if record and record['sha256'] != expected:
            raise ValueError(f'Feather report index changed during conversion: {target}')
        if not record:
            files[new_relative] = (old or dict(kind='reports', stamp='', sequence=0, package=TASK, run='')) | {
                'path': new_relative, 'sha256': expected, 'size': target.stat().st_size,
            }
        atomic_json(index_path, index)
    elif job['canonical'] is None:
        _move_resume_stamp(base, source, target, job['stamp'])
    source.unlink(missing_ok=True)
    fsync_dir(source.parent)
    atomic_json(stamp, {'sha256': expected})


def _move_resume_stamp(base, source, target, old_stamp):
    receipt = base / 'snapshot/test_resume.json'
    if not receipt.is_file():
        return
    try:
        state = json.loads(receipt.read_text())
        if state.get('version') != 2:
            return
        if source.name == 'basic_test.xlsx':
            files, before, after = state['basic_outputs'], source.name, target.name
        else:
            files = state['outputs']
            before, after = source.relative_to(base).as_posix(), target.relative_to(base).as_posix()
        if files.get(before) == old_stamp:
            stat = target.stat()
            files[after] = [stat.st_size, stat.st_mtime_ns]
            del files[before]
            atomic_json(receipt, state)
    except (ValueError, KeyError, TypeError):
        pass  # The trainer already handles old or incomplete evaluation receipts.


def _work_root(ctx):
    # Attempts each get a new backup directory. Keep the plan and verified backups across retries.
    return ctx.backup_dir.parents[2] / TASK


def apply(ctx: Context):
    config = Config.load()
    root = _work_root(ctx)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    plan = root / 'plan.json'
    with locked(config, 'receive'):
        if not plan.exists():
            atomic_json(plan, _inventory(config))
        jobs = json.loads(plan.read_text())
        pending = []
        for number, job in enumerate(jobs):
            directory = root / str(number)
            directory.mkdir(exist_ok=True)
            source = Path(job['base']) / job['relative']
            backup = directory / source.name
            _backup(source, backup, job['sha256'])
            if job['canonical'] is None and not (directory / 'new.tar').is_file():
                pending.append((backup, directory / 'new.tar'))
        workers = min(len(pending), 4, os.cpu_count() or 1)
        if workers:
            Logger.info(f'Converting {len(pending)} model reports with {workers} workers')
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                futures = [pool.submit(convert_workbook, source, target) for source, target in pending]
                for future in futures:
                    future.result()
        for number, job in enumerate(jobs):
            directory = root / str(number)
            if job['external']:
                _install(job, directory)
            else:
                with ModelLifecycle(Path(job['base'])).lock():
                    _install(job, directory)
        atomic_json(ctx.backup_dir / RECEIPT, {'converted': len(jobs)})


def verify(ctx: Context) -> bool:
    root = _work_root(ctx)
    receipt = ctx.backup_dir / RECEIPT
    if not receipt.is_file() or not (root / 'plan.json').is_file():
        return False
    jobs = json.loads((root / 'plan.json').read_text())
    if json.loads(receipt.read_text()) != {'converted': len(jobs)}:
        return False
    for number, job in enumerate(jobs):
        directory = root / str(number)
        source = Path(job['base']) / job['relative']
        target = source.with_suffix('.tar')
        backup = directory / source.name
        stamp = directory / 'installed.json'
        if (source.exists() or not target.is_file() or not backup.is_file() or not stamp.is_file()
                or digest(backup) != job['sha256']):
            return False
        expected = json.loads(stamp.read_text())['sha256']
        if digest(target) != expected:
            return False
        if job['external']:
            index = json.loads((Path(job['base']) / INDEX).read_text())['files']
            if job['relative'] in index or index.get(str(Path(job['relative']).with_suffix('.tar')), {}).get('sha256') != expected:
                return False
    return True
