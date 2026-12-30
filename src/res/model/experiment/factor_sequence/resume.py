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
from src.res.model.bindings import factories
from src.proj import PATH
from src.data.preprocess.factor_sequence.bundle import file_digest, load, write_json
from src.data.preprocess.factor_sequence.provenance import TRAINING_PLAN_SOURCES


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
    verify_script = factories.experiments().verification_pattern()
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


# Exact source pairs reviewed for the model package split. Never compare a
# scientific receipt with an import shim. Only reviewed source moves qualify.
_RUNTIME_DATA_DIGESTS = {
    '__init__.py': (
        '9fd3b690545681470c8a806c656bd3e8898bcae47945aa35871af920b5ced6e5',
        '6d0f9725f3828bb8e8e3ae27e91c638287aa1b3b22b416c61225910000fb36b2',
    ),
    'application.py': (
        'b4e80ae1bf7c3d78a2081bfdc68715e72be18a8e0456ccfaf347d9eaaf4a01d6',
        'b4e80ae1bf7c3d78a2081bfdc68715e72be18a8e0456ccfaf347d9eaaf4a01d6',
    ),
    'batch_input_loader.py': (
        'c59531f2a15c181952e2a6811b9150f893be3c6dfe06176528828c5819d11ee9',
        'd072db803786f68492b3c0025778684e5e647805b7ed758764baa9ea30f078b9',
    ),
    'data_callback.py': (
        'a17e02ef0b6b280ad1a48c301aff4c64c00a545b4905d0304b00fdb94893ff6d',
        '33ad5c29d77edeac5a04fb0d4763e7ed68fad7b738a6f670d122dd65f6d02109',
    ),
    'data_module.py': (
        'c3b72c5f2b64e8711e762c5b0be95ec9a1cebbdfb418d3597976db90c509cf2c',
        '9a42e9c27753e99da1a8b8a82a976abe0374635c84e9c86b3b54c1301a3e4190',
    ),
    'dynamic_buffer.py': (
        '1280d35b0ad6058bc8db7920c401613227c49b7a72b9204a4b34762be4399897',
        '8d446a77601d033e7d21cac03cd51965f6393caf6b20e17ec60901cb424a39f0',
    ),
    'factor_sequence_plan.py': (
        '7b33de2d3ddbdd10f06abb65adf0dd4714eccf3cdda8084fe8705dd465e75388',
        '7b33de2d3ddbdd10f06abb65adf0dd4714eccf3cdda8084fe8705dd465e75388',
    ),
    'jepa.py': (
        'cc70055fd41b67e4d8c59d680260ba75f0b08ae5fb629cd51af758065019cad8',
        '4d63f6f50b936c1c923a089494f715738dec34bf1b56bfedf786b99bae1e07e7',
    ),
    'module_data.py': (
        '898a875ca3cb44a0f144866d4247c20b0e7a65f2d0d66d1887e16a0108a97c76',
        '82755a71082fc4ceea471e800b00b50422b620e9cb84a2e01d56825c8acda635',
    ),
    'operations.py': (
        '39bb89c056482020ce6f11b23168478ed20496eee4947be1c60512798b7988cb',
        '19e20044a8167aac39c19504b412114f43260dffa74dd6e7c5c7d8f8d3a2d758',
    ),
    'prenorm.py': (
        '9111db434875aca8c2f87da559a3949fd849d15649cb3a57c2f83f8bf0bbae2d',
        '701a8072b678ccef1f21fb8105456b3837b49cbb0ec06db9475ed013f64a0353',
    ),
}


# Before and after the dependency split. Existing receipts can only follow a
# reviewed pair, even though the file itself now lives at the same path.
_SPLIT_DATA_DIGESTS = {
    'application.py': (
        'b4e80ae1bf7c3d78a2081bfdc68715e72be18a8e0456ccfaf347d9eaaf4a01d6',
        '0d708b9504dcb8f3be9efae0beb7d6975bbb1088ae523489247aef19070d28cb',
    ),
    'batch_input_loader.py': (
        'd072db803786f68492b3c0025778684e5e647805b7ed758764baa9ea30f078b9',
        'c635488e84695242afd31589b56bed49b44b4aae837fa148aa1de261ac165fbf',
    ),
    'data_module.py': (
        '9a42e9c27753e99da1a8b8a82a976abe0374635c84e9c86b3b54c1301a3e4190',
        '5dc08308bb2a9bbac3c98ad5f7582b35c2d993b7f8ca6984f0a7d857faabd02c',
    ),
    'module_data.py': (
        '82755a71082fc4ceea471e800b00b50422b620e9cb84a2e01d56825c8acda635',
        '6001d59637ed3b8b59d2a922075473818805910657b670417c9755a00424b2fb',
    ),
}


# Older receipts only fingerprinted model/data. Pin the extracted implementation
# too, so a subsequent change outside that directory invalidates the old receipt.
_PLAN_DATA_DIGESTS = {
    'data_module.py': (
        '5dc08308bb2a9bbac3c98ad5f7582b35c2d993b7f8ca6984f0a7d857faabd02c',
        '413fde4e2a4a985e15ec73401a2d0e1c705c9ad8782257ae91b34ccd5324c17b',
    ),
    'module_data.py': (
        '6001d59637ed3b8b59d2a922075473818805910657b670417c9755a00424b2fb',
        '6e24acc8480ac24c2870e1f51e41960645b69aae86e7f6cf504a275c885c5376',
    ),
}
_PLAN_DEPENDENCIES = {
    'src/res/model/lifecycle/data_plan.py': 'ac75dfb9535a5a7415390b53243f33b5cfbb3f2ed4b081eb8030bd23adf0f429',
    'src/res/model/lifecycle/hidden_plan.py': '8ca5da637f7f56e88cca8c093d8754a0e1be9ddae6ee6cd9ca0dce26f5d0e227',
    'src/res/model/lifecycle/factor_sequence_plan.py': '7b33de2d3ddbdd10f06abb65adf0dd4714eccf3cdda8084fe8705dd465e75388',
    'src/data/preprocess/factor_sequence/label_snapshot.py': 'e3b0896fbe4a4999c85e82834e40fcd32fbf97efa7cf6d1adab5f5bf71ab8e2f',
    'src/res/model/lifecycle/final_source.py': '93ff5d4402f776176a2c9061148f96003fc774a3fd0f73b6b242a821a45bf1ad',
    'src/res/model/config/final_source.py': 'ef621fb53f02b79e1afae22ce59940016f06c0c545ff6cfa6e48e049d66e4037',
    'src/res/model/data/final_input.py': '9e1e2d14fbe8bc680b0582ea1d64363e2f4c208022381242baa3534d2eecb4e9',
}
_MOVED_SOURCES = {
    'factor_sequence_plan.py': 'src/res/model/lifecycle/factor_sequence_plan.py',
    'label_snapshot.py': 'src/data/preprocess/factor_sequence/label_snapshot.py',
}


def _source_matches(root: Path, relative: str, digest: str) -> bool:
    path = (root / relative).resolve()
    return path.is_relative_to(root.resolve()) and path.is_file() and file_digest(path) == digest


def _training_data_source_matches(root: Path, relative: str, digest: str) -> bool:
    if relative in TRAINING_PLAN_SOURCES:
        return _source_matches(root, relative, digest)
    path = Path(relative)
    if path.parent == Path('src/res/model/util/data'):
        legacy = _LEGACY_DATA_DIGESTS.get(path.name)
        if legacy is None or digest != legacy[0]:
            return False
        digest = legacy[1]
        path = Path('src/res/model/runtime/data') / path.name
    if path.parent == Path('src/res/model/runtime/data'):
        moved = _RUNTIME_DATA_DIGESTS.get(path.name)
        if moved is None or digest != moved[0]:
            return False
        digest = moved[1]
        path = Path('src/res/model/data') / path.name
    if path.parent != Path('src/res/model/data') or path.suffix != '.py':
        return False
    reviewed = _SPLIT_DATA_DIGESTS.get(path.name)
    if reviewed and digest == reviewed[0]:
        digest = reviewed[1]
    plan = _PLAN_DATA_DIGESTS.get(path.name)
    if plan and digest == plan[0]:
        if not all(_source_matches(root, source, expected) for source, expected in _PLAN_DEPENDENCIES.items()):
            return False
        digest = plan[1]
    return _source_matches(root, _MOVED_SOURCES.get(path.name, str(path)), digest)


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
