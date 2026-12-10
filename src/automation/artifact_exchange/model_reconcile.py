"""Reconcile deliverable server model files against a receiver inventory."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import re

from src.proj import Logger, PATH
from src.shared.file_ops import real_tree
from src.shared.model_provenance import metadata_path, read_properties, validate_build
from .core import Config, atomic_json, digest, locked, publish_artifacts, safe_path, sandboxed
from .model_builds import archived_builds

__all__ = ['inventory', 'publish', 'verify', 'run', 'main']

TASK = 'model_archive_reconcile'
REVISION = 'model_archive_reconcile_v1'


def inventory(config: Config, host: str) -> dict:
    """Record actual bytes, including canonical aliases for preserved captures."""
    builds = {}
    with locked(config, 'receive'):
        for base, index in archived_builds(config):
            fingerprint = index['build'].get('fingerprint')
            if index['host'] != host or not fingerprint:
                continue
            files = defaultdict(list)
            for relative in index['files']:
                path = real_tree(base / safe_path(relative))
                if not path.is_file():
                    continue
                checksum = digest(path)
                files[relative].append(checksum)
                if path.suffix == '.html' and relative.startswith('logs/html/'):
                    alias = re.sub(r'\.legacy-[0-9a-f]{64}(?=\.html$)', '', relative)
                    if alias != relative:
                        files[alias].append(checksum)
            builds[fingerprint] = dict(files)
    return {'host': host, 'builds': builds}


def publish(config: Config, observed: dict, state: Path, *, checkpoint=None) -> dict:
    """Persist per-build package receipts. Reuse the immutable outbox on retry."""
    from src.res.model.util.core.model_path import source_models
    from src.res.model.util.lifecycle import ModelLifecycle

    from .research import model_result_specs
    from dataclasses import replace

    if not config.enabled or config.role != 'publisher' or sandboxed():
        raise ValueError('Model reconciliation requires an enabled publisher')
    if observed['host'] != config.source_host:
        raise ValueError('Receiver inventory identifies another publishing host')
    state.mkdir(parents=True, exist_ok=True)
    frozen = state / 'scope.json'
    if not frozen.exists():
        models = {}
        for model, base, archive_stamp in source_models(PATH.model):
            if not (build := read_properties(metadata_path(base, 'property.jsonl')).get('build')):
                continue
            fingerprint = validate_build(build)['fingerprint']
            if fingerprint not in models or not archive_stamp:
                models[fingerprint] = {'model': model.full_name, 'base': base.relative_to(PATH.model).as_posix(),
                                       'build': build}
        atomic_json(frozen, {'inventory': observed, 'models': models})
    scope = json.loads(frozen.read_text())
    if observed != scope['inventory']:
        raise ValueError('Reconciliation inventory changed after scope was frozen')
    seed = hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()
    outcomes = []
    for fingerprint, job in scope['models'].items():
        if checkpoint is not None:
            checkpoint(stage='publish', item=fingerprint, completed=len(outcomes), total=len(scope['models']))
        receipt = state / 'receipts' / (fingerprint + '.json')
        if receipt.exists():
            outcomes.append(json.loads(receipt.read_text()))
            continue
        base = real_tree(PATH.model / safe_path(job['base']))
        with ModelLifecycle(base).lock():
            props = read_properties(metadata_path(base, 'property.jsonl'))
            if props.get('build') != job['build']:
                raise ValueError(f'Model changed since reconciliation was frozen: {base}')
            specs = [replace(spec, experiment=job['model']) for spec in model_result_specs(base, job['model'])]
            records = publish_artifacts(TASK, seed, specs, config=config, build=job['build'],
                                        receiver_inventory=observed['builds'].get(fingerprint, {}))
        if any(r['status'] not in ('published', 'skipped') for r in records):
            raise RuntimeError(f'Model reconciliation failed for {job["model"]}: {records}')
        if any(r['status'] == 'skipped' and r.get('reason') != 'model files unchanged' for r in records):
            raise RuntimeError(f'Model reconciliation skipped for {job["model"]}: {records}')
        outcome = {'fingerprint': fingerprint, 'model': job['model'], 'records': records}
        atomic_json(receipt, outcome)
        outcomes.append(outcome)
        if checkpoint is not None:
            from src.automation.maintenance_stages import progress
            progress(checkpoint, len(outcomes), f'{len(outcomes)}/{len(scope["models"])} builds reconciled')
    return {'host': config.source_host, 'outcomes': outcomes}


def verify(config: Config, report: dict) -> list[str]:
    """Verify receipts and current bytes for the files on each delivery manifest."""
    builds = {index['build'].get('fingerprint'): (base, index)
              for base, index in archived_builds(config) if index['host'] == report['host']}
    errors = []
    for outcome in report['outcomes']:
        for record in outcome['records']:
            if record['status'] != 'published':
                continue
            manifest = record['manifest']
            receipt = config.state / 'received' / (manifest['id'] + '.json')
            if not receipt.is_file() or json.loads(receipt.read_text()).get('sha256') != record['sha256']:
                errors.append(f"{outcome['model']}: missing or mismatched receipt {manifest['id']}")
                continue
            build = builds.get(outcome['fingerprint'])
            if build is None:
                errors.append(f"{outcome['model']}: missing build {outcome['fingerprint']}")
                continue
            base, index = build
            for item in manifest['files']:
                relative = item['path']
                path = real_tree(base / safe_path(relative))
                entry = index['files'].get(relative, {})
                actual = digest(path) if path.is_file() else ''
                if actual != item['sha256'] and not (actual and actual == entry.get('sha256')
                        and entry.get('sequence', 0) > manifest['build_sequence']):
                    errors.append(f"{outcome['model']}: {relative} differs")
    return errors


def run(guard, _slot: float) -> tuple[str, str]:
    """Resume the one-time historical maintenance task after staging its inventory."""
    from src.automation.maintenance_stages import stage

    state = PATH.lc_machine / REVISION
    staged = state / 'receiver.json'
    report = state / 'published.json'
    config = Config.load()
    if not config.enabled or config.role != 'publisher' or not staged.is_file():
        return 'waiting on data', 'No publisher inventory staged for model reconciliation'

    def apply():
        atomic_json(report, publish(config, json.loads(staged.read_text()), state, checkpoint=guard))

    stage(guard, 'publish', 'publish', REVISION, report.is_file, apply)
    return 'complete', 'Model reconciliation packages published; verify receiver receipts'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    collect = commands.add_parser('inventory')
    collect.add_argument('host')
    collect.add_argument('path', type=Path)
    stage_inventory = commands.add_parser('stage')
    stage_inventory.add_argument('path', type=Path)
    check = commands.add_parser('verify')
    check.add_argument('path', type=Path)
    args = parser.parse_args()
    config = Config.load()
    if args.action == 'inventory':
        atomic_json(args.path, inventory(config, args.host))
    elif args.action == 'stage':
        observed = json.loads(args.path.read_text())
        if not config.enabled or config.role != 'publisher' or observed['host'] != config.source_host:
            parser.error('Inventory must name the enabled model publisher')
        target = PATH.lc_machine / REVISION / 'receiver.json'
        if target.exists() and observed != json.loads(target.read_text()):
            parser.error('Another receiver inventory is already staged')
        atomic_json(target, observed)
    else:
        failures = verify(config, json.loads(args.path.read_text()))
        for failure in failures:
            Logger.error(failure)
        if failures:
            return 1
        Logger.success('All model reconciliation packages verified')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
