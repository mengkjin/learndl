# description: Rebuild daily resume-testing model histories from saved weights.
# content: Recalculate predictions, basic and detailed factor tests, portfolios and reports on the source server.
# email: False
# mode: os

"""One-time full evaluation of the registered daily models after the resume fixes."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import yaml

from src.automation.artifact_exchange.core import digest
from src.automation.version_patch import Context, load_patch_support
from src.proj import CALENDAR, Logger, MACHINE, PATH
from src.res.factor.fmp.builder import FMP_RESUME_VERSION
from src.res.model.model_module.application import ModelTrainer
from src.res.model.util.lifecycle import ModelLifecycle
from src.shared.file_ops import atomic_json, fsync_dir

__all__ = ['apply', 'verify']

OUTPUTS = ('snapshot/pred_recorder', 'snapshot/basic_test', 'snapshot/detailed_alpha',
           'results/basic_test.xlsx', 'results/detailed_alpha_data.xlsx', 'results/detailed_alpha_plot.pdf')
RECEIPT = 'daily-model-retests.json'


def _inventory(base):
    files = {}
    for item in OUTPUTS:
        path = base / item
        for f in (path.rglob('*') if path.is_dir() else [path]):
            if f.is_file():
                files[str(f.relative_to(base))] = digest(f)
    return files


def _coverage(base):
    covered = set()
    for f in (base / 'snapshot/pred_recorder/preds').glob('*.feather'):
        cols = ['model_num', 'submodel', 'date']
        frame = pd.read_feather(f, columns=cols)
        covered.update(frame[cols].drop_duplicates().itertuples(index=False, name=None))
    return covered


def _build(ctx, base, stage, cutoff):
    for name in ('configs', 'metadata', 'archive'):
        shutil.copytree(base / name, stage / name)
    if not any((stage / 'archive').rglob('*.pt')):
        raise ValueError(f'{base}: missing weight archive')
    config = yaml.safe_load((stage / 'configs/model.yaml').read_text())
    end = min(config.get('model.end_date') or cutoff, cutoff)
    root_key = f'model_{base.parent.name}'
    previous = getattr(PATH, root_key)
    try:
        setattr(PATH, root_key, stage.parent)
        replay = load_patch_support('0.7.14', 'sellside_tests', root=ctx.root)
        replay.run_staged_test(stage, stage=2, resume=0, selection=0, short_test=False,
                               test_plot=True, use_data='both', end=end)
    finally:
        setattr(PATH, root_key, previous)
    new = _coverage(stage)
    if not new or _coverage(base) - new:
        raise ValueError(f'{base}: empty or truncated member/submodel prediction history')
    for item in OUTPUTS:
        if ((base / item).exists() or item == 'results/basic_test.xlsx') and not (stage / item).exists():
            raise ValueError(f'{base}: missing rebuilt output {item}')
    analysis = Path('snapshot/detailed_alpha')
    for previous_file in (base / analysis).rglob('*'):
        if previous_file.is_file() and previous_file.parent.name in ('portfolio', 'account'):
            task = previous_file.relative_to(base / analysis).parts[0]
            rebuilt = stage / analysis / task / FMP_RESUME_VERSION / previous_file.parent.name / previous_file.name
            if not rebuilt.is_file() or not rebuilt.stat().st_size:
                raise ValueError(f'{base}: missing portfolio/account {rebuilt}')
    book = stage / 'results/detailed_alpha_data.xlsx'
    if book.exists():
        with pd.ExcelFile(book) as report:
            if (stage / analysis / 'factor_perf_test').is_dir() and 'factor@style_corr' not in report.sheet_names:
                raise ValueError(f'{base}: missing style report')
            if 'factor@style_corr' in report.sheet_names:
                styles = pd.read_excel(report, sheet_name='factor@style_corr', index_col=[0, 1]).reset_index()
                if set(styles.factor_name) != {sub for _, sub, _ in new}:
                    raise ValueError(f'{base}: missing style history for a submodel')
                for submodel, rows in styles.groupby('factor_name'):
                    expected = sorted({day for _, sub, day in new if sub == submodel})[::5]
                    if set(expected) - set(rows.date):
                        raise ValueError(f'{base}: incomplete style history for {submodel}')


def _install(base, work, expected):
    for item in (*OUTPUTS, 'snapshot/test_resume.json'):
        old, new, target = work / 'original' / item, work / 'new' / item, base / item
        if target.exists() and not old.exists() and (new.exists() or item == 'snapshot/test_resume.json'):
            old.parent.mkdir(parents=True, exist_ok=True)
            target.rename(old)
            fsync_dir(old.parent)
            fsync_dir(target.parent)
        if new.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            new.rename(target)
            fsync_dir(target.parent)
            fsync_dir(new.parent)
    if _inventory(base) != expected:
        raise ValueError(f'{base}: installed test output checksum mismatch')


def apply(ctx: Context):
    receipt = ctx.backup_dir / RECEIPT
    if not MACHINE.platform_server:
        atomic_json(receipt, {'receiver': True})
        return
    if ctx.root.resolve() != PATH.production.resolve():
        raise ValueError('Historical evaluation requires the production checkout')
    work = PATH.model / '.version-patch-0.7.28-002'
    work.mkdir(exist_ok=True)
    scope = work / 'scope.json'
    if not scope.exists():
        targets = sorted({str(p.base.relative_to(PATH.model)) for p in ModelTrainer.resumable_models()})
        if not targets:
            raise ValueError('No registered daily models found on the source server')
        atomic_json(scope, {'models': targets, 'cutoff': int(CALENDAR.updated())})
    frozen = json.loads(scope.read_text())
    for relative in frozen['models']:
        base, job = PATH.model / relative, work / relative
        job.mkdir(parents=True, exist_ok=True)
        plan = job / 'plan.json'
        with ModelLifecycle(base).lock():
            if not plan.exists():
                Logger.note(f'Full historical model test {relative} through {frozen["cutoff"]}')
                with TemporaryDirectory(dir=job) as tmp:
                    stage = Path(tmp) / relative
                    _build(ctx, base, stage, frozen['cutoff'])
                    expected = _inventory(stage)
                    if (job / 'new').exists():
                        shutil.rmtree(job / 'new')
                    (job / 'new').mkdir()
                    for item in OUTPUTS:
                        source = stage / item
                        if source.exists():
                            target = job / 'new' / item
                            target.parent.mkdir(parents=True, exist_ok=True)
                            source.rename(target)
                    atomic_json(plan, expected)
            _install(base, job, json.loads(plan.read_text()))
    atomic_json(receipt, frozen)


def verify(ctx: Context):
    receipt = ctx.backup_dir / RECEIPT
    if not receipt.is_file():
        return False
    state = json.loads(receipt.read_text())
    if not MACHINE.platform_server:
        return state == {'receiver': True}
    work = PATH.model / '.version-patch-0.7.28-002'
    return bool(state.get('models')) and state == json.loads((work / 'scope.json').read_text()) and all(
        _inventory(PATH.model / key) == json.loads((work / key / 'plan.json').read_text())
        for key in state['models'])
