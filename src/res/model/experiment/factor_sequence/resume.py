"""Conservative recovery: freeze data/plan, reuse complete folds, restart incomplete folds.

Never claims epoch/checkpoint continuation. Original attempts remain immutable.
"""
from __future__ import annotations

__all__ = [
    'inspect_resume',
    'copy_completed_fold',
    'verify_current_labels',
]
from pathlib import Path
import json
import re
import shutil
import numpy as np
import pandas as pd
from src.automation.scheduling.config import entrypoint_pattern
from src.proj import PATH
from src.data.preprocess.factor_sequence.bundle import file_digest, load, write_json


def inspect_resume(root, results_root, run_id):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run_id):
        raise ValueError('Invalid resume run ID')
    root, results_root = Path(root), Path(results_root)
    source = results_root/run_id
    report = json.loads((source/'suite.json').read_text())
    plan = json.loads((source/'walk_forward.json').read_text())
    dataset = PATH.relocated_result(report['dataset'], root, 'factor_sequence')
    manifest = load(dataset)
    if manifest['version'] != report['data_version']:
        raise ValueError('Frozen dataset version changed')
    # Orchestration/mail can change; scientific input/model implementation cannot.
    excluded = {'pipeline.py', 'server_suite.py', 'training_mail.py', 'resume.py'}
    verify_script = entrypoint_pattern('factor_sequence_verify')
    checked = 0
    for relative, digest in report['code'].items():
        if Path(relative).name in excluded or verify_script.fullmatch(relative):
            continue
        path = (root/relative).resolve()
        if not path.is_relative_to(root.resolve()) or file_digest(path) != digest:
            raise ValueError(f'Scientific source changed: {relative}')
        checked += 1
    if not checked or not plan['folds']:
        raise ValueError('Missing frozen source/plan evidence')
    return source, report, plan, dataset


# Source digest pairs for the directory migration from a62a4e06. A legacy
# receipt is reusable only with these exact migrated bytes. Later data-source
# edits must invalidate it just as they would invalidate a current receipt.
_LEGACY_DATA_DIGESTS = {
    '__init__.py': (
        '9fd3b690545681470c8a806c656bd3e8898bcae47945aa35871af920b5ced6e5',
        '9fd3b690545681470c8a806c656bd3e8898bcae47945aa35871af920b5ced6e5',
    ),
    'application.py': (
        'c12eed0ef3eb8edcd19d53e9df229213b688c46ecf39b7c5a5ffb1baf170bd34',
        'ab0c4461db738cbd4ae6bdb1a40dc8914186c4f7d6fb9e5ef79ea20ec94a1c64',
    ),
    'batch_input_loader.py': (
        '35bee82354a0baf94d4f3514176f982f1981f3b7fa92c05b2aec791cb3a2bf28',
        'c59531f2a15c181952e2a6811b9150f893be3c6dfe06176528828c5819d11ee9',
    ),
    'data_callback.py': (
        '124b0c5cc112ef73d2fc4f4d10e54c2cdd8f479971ea3325a3698485f537f078',
        'a17e02ef0b6b280ad1a48c301aff4c64c00a545b4905d0304b00fdb94893ff6d',
    ),
    'data_module.py': (
        '014f9d8bae4d57cc0ba1d4c151c886b7a83caeaf7c5dac054bbc4242fba53dd6',
        '68267b6649683a9b30dbab9e5b2a2ac7f07cc7bf3704c6d64613e39c81faafc5',
    ),
    'dynamic_buffer.py': (
        '1280d35b0ad6058bc8db7920c401613227c49b7a72b9204a4b34762be4399897',
        '1280d35b0ad6058bc8db7920c401613227c49b7a72b9204a4b34762be4399897',
    ),
    'factor_sequence_plan.py': (
        '7b33de2d3ddbdd10f06abb65adf0dd4714eccf3cdda8084fe8705dd465e75388',
        '7b33de2d3ddbdd10f06abb65adf0dd4714eccf3cdda8084fe8705dd465e75388',
    ),
    'jepa.py': (
        'd69bc895b72b7e197ba49fbcf01f07fe00e7bbc9469254b86dc1a336ddf40bdc',
        'a0c8a1a73dcc46d9efe8dab2982cfd9183c89bb0aa6c7264558e56353be1f507',
    ),
    'module_data.py': (
        '2b43625847dc12664169d409c5ce8c49ba586ec891f253d443640366bffe4b01',
        '36ca4cc99de13714e288c73e3b08b40db32bfad7b1df2bed21d14db7e8603a00',
    ),
    'operations.py': (
        '684cc138d592c74164d6a315edd691a4da7b2bd670319abcd2b9fdbf0ab5fa70',
        'd81817201847fb0d5ac1d11ecaa557d17b3e625d311990449bf3f9ca3cbd74cd',
    ),
    'prenorm.py': (
        '578582cb94eef0c77323e89b44bd37ecb67e83952e66982f83c3cf194a379d62',
        '9111db434875aca8c2f87da559a3949fd849d15649cb3a57c2f83f8bf0bbae2d',
    ),
}


def _training_data_source_matches(root: Path, relative: str, digest: str) -> bool:
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        return False
    old_prefix = Path("src/res/model/util/data")
    if Path(relative).parent == old_prefix:
        match = _LEGACY_DATA_DIGESTS.get(path.name)
        if match is None or digest != match[0]:
            return False
        digest = match[1]
        path = root / "src/res/model/runtime/data" / path.name
    path = path.resolve()
    return path.is_relative_to(root) and path.is_file() and file_digest(path) == digest

def copy_completed_fold(root, source, destination, split, data_version, research, ablations):
    """Return False for an unfinished fold; reject a supposedly completed but corrupt fold."""
    from src.res.model.experiment.factor_sequence.pipeline import read_predictions
    from src.res.algo.nn.model.factor_sequence import MODELS
    source, destination = Path(source), Path(destination)
    marker = source/'smoke.json'
    if not marker.exists() or json.loads(marker.read_text()).get('status') != 'passed':
        return False
    training = source/'training'
    if json.loads((training/'split.json').read_text()) != split:
        raise ValueError('Completed fold split differs from frozen plan')
    runs = json.loads((training/'runs.json').read_text())
    variants = [(key,{}) for key in MODELS]
    if ablations:
        variants += [('factorseq_m1',{'use_performance':False}),('factorseq_m1',{'use_market':False}),('factorseq_m2',{'modulation':False})]
    expected = {(model, seed, json.dumps(extra,sort_keys=True)) for model,extra in variants
                for seed in ((17,29,43) if research else (17,))}
    actual = {(r['model'],r['seed'],json.dumps(r.get('variant',{}),sort_keys=True)) for r in runs}
    if len(runs) != len(expected) or actual != expected:
        raise ValueError('Completed fold has an incomplete model set')
    for run in runs:
        if run['status'] != 'passed' or run['data_version'] != data_version:
            raise ValueError('Invalid completed training result')
        for relative, digest in run['provenance']['training_data_code'].items():
            if not _training_data_source_matches(Path(root).resolve(), relative, digest):
                raise ValueError(f'Training data source changed: {relative}')
        pred = pd.read_csv(training/f"{run['name']}.csv")
        if sorted(pred.date.unique()) != split['test'] or pred.duplicated(['date','secid']).any():
            raise ValueError('Completed predictions have wrong dates/duplicates')
        columns = ['date','secid','pred','label']
        saved = read_predictions(run['model_path'])
        left = pred[columns].sort_values(columns[:2]).reset_index(drop=True)
        right = saved[columns].sort_values(columns[:2]).reset_index(drop=True)
        if not np.isfinite(left[['pred','label']]).all().all():
            raise ValueError('Nonfinite completed prediction')
        pd.testing.assert_frame_equal(left,right,check_dtype=False,rtol=1e-6,atol=1e-8)
    destination.mkdir(parents=True, exist_ok=False)
    # Copy result files only; never checkpoints or SMTP delivery ledgers.
    target = destination/'training'
    target.mkdir()
    for path in training.iterdir():
        if path.is_file() and path.suffix in ('.json','.csv','.npz','.log'):
            shutil.copy2(path,target/path.name)
    write_json(destination/'smoke.json',{'status':'passed','reused_from':str(source)})
    write_json(destination/'reuse.json',{'source':str(source),'files':{
        p.name:file_digest(p) for p in target.iterdir() if p.is_file()}})
    return True


def verify_current_labels(source, dataset):
    """Do not mix old predictions with silently revised training labels on resume."""
    snapshots=sorted(source.parent.glob(source.name+'_f*/training/labels.npz'))
    if not snapshots:
        return  # No prior training inputs exist to reuse.
    from src.data.util import DataBlock
    with np.load(snapshots[0],allow_pickle=False) as old:
        y=DataBlock.load_preprocess('y',frame='fit')
        y=y.align_feature(['std_lag1_10']).align_secid(old['secids']).align_date(old['dates'])
        current=y.values.cpu().numpy()
        if current.shape != old['values'].shape or not np.array_equal(current,old['values'],equal_nan=True):
            raise ValueError('Historical labels changed since original run; refusing mixed-version resume')
