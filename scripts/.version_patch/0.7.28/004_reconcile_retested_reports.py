# description: Publish verified daily retest results where an older native report coexisted.
# content: Reconcile the 002 retest and 003 workbook receipts and retain the original TAR.
# email: False
# mode: os

"""Resolve report collisions using the completed retest and conversion plans."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from src.automation.artifact_exchange.core import digest
from src.automation.version_patch import Context
from src.proj import MACHINE, PATH
from src.res.model.util.lifecycle import ModelLifecycle
from src.shared.file_ops import atomic_json, fsync_dir
from src.shared.model_report import convert_workbook

__all__ = ['apply', 'verify']


def _reconcile(target: Path, workbook: Path, original_digest: str, work: Path) -> str:
    work.mkdir(parents=True, exist_ok=True)
    original = work / 'original.tar'
    with TemporaryDirectory(dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        convert_workbook(workbook, staged)
        expected = digest(staged)
        current = digest(target)
        if current == expected:
            return expected
        if current != original_digest:
            raise ValueError(f'Report changed after patch 003; inspect before retrying: {target}')
        if not original.exists():
            os.link(target, original)
            fsync_dir(work)
        if digest(original) != original_digest:
            raise ValueError(f'Original report backup differs: {original}')
        staged.replace(target)
        fsync_dir(target.parent)
    return expected


def apply(ctx: Context) -> None:
    repaired = {}
    if MACHINE.platform_server:
        reports = ctx.backup_dir.parents[2] / 'model_report_feather'
        retests = PATH.model / '.version-patch-0.7.28-002'
        for number, job in enumerate(json.loads((reports / 'plan.json').read_text())):
            if job['external'] or job['canonical'] is None:
                continue
            base = Path(job['base'])
            if not base.is_relative_to(PATH.model):
                continue
            work = retests / base.relative_to(PATH.model)
            plan = work / 'plan.json'
            relative = Path(job['relative'])
            if not plan.is_file() or json.loads(plan.read_text()).get(str(relative)) != job['sha256']:
                continue  # Only patch 002 can establish that this workbook is authoritative.
            backup = reports / str(number) / relative.name
            if digest(backup) != job['sha256']:
                raise ValueError(f'Retest workbook backup checksum mismatch: {backup}')
            target = (base / relative).with_suffix('.tar')
            with ModelLifecycle(base).lock():
                repaired[str(target)] = _reconcile(target, backup, job['canonical'], work / 'reports' / target.stem)
    atomic_json(ctx.backup_dir / 'retested-reports.json', repaired)


def verify(ctx: Context) -> bool:
    receipt = ctx.backup_dir / 'retested-reports.json'
    if not receipt.is_file():
        return False
    return all(Path(path).is_file() and digest(Path(path)) == expected
               for path, expected in json.loads(receipt.read_text()).items())
