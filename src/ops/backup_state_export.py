"""Export an encrypted evidence snapshot using the known runtime ledger paths."""
from __future__ import annotations

import argparse
import json
from os import fstat
import sqlite3
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, time

from src.shared.artifact_config import Config
from src.shared.artifact_sandbox import sandboxed
from src.ops.baidu_backup.state_bundle import BasePoint, StateSource, capture_state, inspect_state
from src.ops.baidu_backup.state_crypto import seal_state, sealing_keys
from src.ops.console import logger
from src.ops.remote_operations.paths import receipt_database
from src.ops.scheduling.backup_service import state_dir
from src.ops.scheduling.rollback_control import request as rollback_request
from src.ops.patch_ledger import ledger_path
from src.shared.file_ops import atomic_bytes, real_tree

__all__ = ['ledger_sources', 'main']

# A local delivery receipt includes the archive manifest (up to 16 MiB)
# plus original filenames, hashes and publication metadata. Only its compact
# reconciliation fields count towards the separate 4 MiB export limit.
_MAX_RECEIPT_BYTES = 64 * 1024**2


def ledger_sources(runtime: Path, config: Config, *, task_db: Path | None = None,
                   control: Path | None = None, machine: Path | None = None) -> tuple[StateSource, ...]:
    """Resolve source paths through their owners and exclude unscoped content."""
    sources = [
        StateSource('version/ledger.sqlite', ledger_path(runtime), 'sqlite', required=False),
        StateSource('scheduler/runs.sqlite', runtime / 'scheduling' / 'runs.sqlite', 'sqlite', required=False),
        StateSource('scheduler/research_pause.json', runtime / 'scheduling' / 'research_pause.json',
                    'document', required=False),
        StateSource('maintenance/work.sqlite', runtime / 'scheduling' / 'data-maintenance' / 'work.sqlite',
                    'sqlite', required=False),
        StateSource('remote/receipts.sqlite', receipt_database(config), 'sqlite', required=False),
    ]
    checkout = config.production_root
    if checkout is not None:
        sources.append(StateSource('installation/process_contracts.json',
                                   checkout / 'configs' / 'automation' / 'process_contracts.json',
                                   'document', required=False))
    sources.append(StateSource('installation/installed.json', runtime / 'scheduling' / 'installed.json',
                               'document', required=False))
    if control is not None:
        sources.extend((
            StateSource('autofix/ledger.sqlite', control / 'ledger.sqlite', 'sqlite', required=False),
            StateSource('autofix/identity.json', control / 'identity.json', 'document', required=False),
        ))
    if task_db is not None:
        sources.append(StateSource('tasks/records.db', task_db, 'sqlite', required=False,
                       scrub_columns=(('task_records', 'cmd'), ('task_records', 'exit_message'),
                                      ('task_records', 'exit_error'))))
    for kind in ('completion', 'outputs'):
        directory = runtime / 'task_journal' / kind
        for path in sorted(directory.glob('*.json')):
            if re.fullmatch('[0-9a-f]{64}', path.stem):
                sources.append(StateSource(f'tasks/{kind}/{path.name}', path, 'document'))
    for directory, prefix in (
        (runtime / 'scheduling' / 'maintenance-resumes', 'training/resumes'),
        (config.state / 'model_tickets' / 'completed', 'models/completed'),
        (config.state / 'model_tickets' / 'inbox', 'models/inbox'),
        (config.state / 'model_tickets' / 'builds', 'models/builds'),
    ):
        for path in sorted(directory.glob('*.json')):
            if re.fullmatch('[A-Za-z0-9_.-]{1,96}', path.stem):
                sources.append(StateSource(f'{prefix}/{path.name}', path, 'document'))
    if machine is not None:
        for path in sorted((machine / 'schedule_worklist' / 'requests').glob('*.json')):
            if re.fullmatch('[A-Za-z0-9_.-]{1,96}', path.stem):
                sources.append(StateSource(f'training/worklist/{path.name}', path, 'document'))

    if control is not None and (active := rollback_request(control)) is not None:
        sources.append(StateSource('rollback/data-rollback.json', control / 'data-rollback.json', 'document'))
        journal = control / 'rollback-journal' / active.id
        sources.append(StateSource('rollback/plan.json', journal / 'plan.json', 'document', required=False))
        for stage in sorted(journal.iterdir()) if journal.is_dir() else ():
            if not stage.name.isdecimal() or stage.is_symlink() or not stage.is_dir():
                continue
            for path in sorted(stage.iterdir()):
                if path.name == 'receipt.json' or re.fullmatch(r'[0-9]+\.before', path.name):
                    sources.append(StateSource(f'rollback/{stage.name}/{path.name}', path, 'document'))
    return tuple(sources)


def _training_history(machine: Path, target: Path) -> StateSource | None:
    """Freeze remote replay evidence as one bounded member instead of growing the source count."""
    root = real_tree(machine / 'schedule_worklist')
    inventory = {'remote_intents': (root / 'remote_intents', 32),
                 'remote_outcomes': (root / 'remote_outcomes', 32), 'worklist': (root, 64)}
    records: dict[str, dict] = {name: {} for name in inventory}
    seen = {}
    budget = 8 * 1024 * 1024
    for name, (directory, width) in inventory.items():
        for path in sorted(real_tree(directory).glob('*.json')):
            if not re.fullmatch(rf'[0-9a-f]{{{width}}}', path.stem):
                continue
            path = real_tree(path)
            before = path.stat()
            with path.open('rb') as stream:
                raw = stream.read(min(budget, 65536) + 1)
            if len(raw) > min(budget, 65536):
                raise ValueError('Training recovery history exceeds its budget')
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError('Invalid remote training history record')
            budget -= len(raw)
            if name == 'worklist':
                revisions = value.get('revisions', {})
                selected = {key: value[key] for key in ('schedule_name', 'status', 'training_run_ids', 'updated_at',
                                                      'maintenance_resume_id') if key in value}
                selected['request_id'] = revisions.get('training_request', {}).get('id')
                selected['revisions'] = {key: revisions[key].get('sha256') for key in ('worklist', 'schedule')
                                         if key in revisions}
                value = selected
            records[name][path.stem] = value
            seen[path] = (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
    current = {path for directory, width in inventory.values() for path in directory.glob('*.json')
               if re.fullmatch(rf'[0-9a-f]{{{width}}}', path.stem)}
    if current != set(seen):
        raise ValueError('Remote training recovery inventory changed during capture')
    for path, evidence in seen.items():
        info = path.stat()
        if (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns) != evidence:
            raise ValueError('Remote training recovery history changed during capture')
    if not seen:
        return None
    atomic_bytes(target, json.dumps({'schema': 1, **records}, separators=(',', ':')).encode())
    return StateSource('training/remote-request-history.json', target, 'document')


def _publication_history(config: Config, target: Path) -> StateSource:
    """Keep a bounded receipt index for reconciliation without copying archive paths or payloads."""
    root = real_tree(config.state / 'outbox')
    deadline = monotonic() + 5
    records = []
    budget = 4 * 1024 * 1024
    for path in root.glob('*/delivery.json'):
        if not re.fullmatch('[0-9a-f]{64}', path.parent.name):
            continue
        if monotonic() > deadline:
            raise ValueError('Artifact receipt scan exceeded its time budget')
        with real_tree(path).open('rb') as stream:
            size = fstat(stream.fileno()).st_size
            if size > _MAX_RECEIPT_BYTES:
                raise ValueError('Artifact receipt exceeds its read budget')
            raw = stream.read(size + 1)
        if len(raw) != size:
            raise ValueError('Artifact receipt changed during capture')
        receipt = json.loads(raw)
        del raw
        if receipt.get('status') != 'published':
            continue
        manifest = receipt['manifest']
        result = {'outbox_key': path.parent.name, 'artifact_id': receipt['id'],
                  'sha256': receipt['sha256'], 'run_id': manifest['run_id'],
                  'build': manifest.get('model_build', {}).get('fingerprint')}
        encoded = json.dumps(result, separators=(',', ':')).encode()
        budget -= len(encoded) + 1
        if budget < 0:
            raise ValueError('Artifact publication history exceeds its export budget')
        records.append(encoded)
    if records:
        atomic_bytes(target, b'{"schema":1,"deliveries":[' + b','.join(sorted(records)) + b']}')
    return StateSource('artifacts/deliveries.json', target, 'document', required=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-sequence', required=True, type=int)
    parser.add_argument('--base-id', required=True)
    parser.add_argument('--base-sha256', required=True)
    parser.add_argument('--recovery-public', required=True, type=Path)
    parser.add_argument('--signing-private', required=True, type=Path)
    parser.add_argument('--emit-id', action='store_true', help=argparse.SUPPRESS)
    options = parser.parse_args(argv)
    if sandboxed():
        parser.error('Runtime state capture is disabled in Autofix')
    from src.ops.scheduling.autofix_store import state_dir as control_dir
    from src.proj import PATH

    try:
        config = Config.load()
        if config.role != 'publisher':
            raise ValueError('Runtime state capture requires the publisher role')
        revision = subprocess.run(['git', '-C', str(PATH.main), 'rev-parse', 'HEAD'],
                                  check=True, capture_output=True, text=True, timeout=4).stdout.strip()
        point = BasePoint(options.base_sequence, options.base_id, options.base_sha256)
        recipient, signer = sealing_keys(options.recovery_public, options.signing_private)
        staging = real_tree(state_dir() / 'sealed-runtime-state')
        staging.mkdir(mode=0o700, parents=True, exist_ok=True)
        runtime = PATH.runtime
        control = control_dir(PATH.main)
        task_db = PATH.app_db / 'interactive_tasks.db'
        machine = PATH.lc_machine
        sources = ledger_sources(runtime, config, task_db=task_db, control=control, machine=machine)
        with TemporaryDirectory(prefix='state-extras-', dir=staging) as temporary:
            from src.ops.scheduling.gpu_accounting import export_gpu_history
            from src.shared.resource.gpu_ledger import DAY

            # Retain a bounded sealed subset in each state package. The private ledger
            # and its Syncthing summaries remain the long-term archive.
            now = int(time())
            package = export_gpu_history(runtime, config.source_host, now - 90 * DAY, now)
            sealed_sources = sources + (_publication_history(config, Path(temporary) / 'deliveries.json'),)
            if history := _training_history(machine, Path(temporary) / 'training-history.json'):
                sealed_sources += (history,)
            if package['rows']:
                exported = Path(temporary) / 'summaries.json'
                content = json.dumps(package, separators=(',', ':')).encode()
                if len(content) > 4 * 1024 * 1024:
                    package['rows'] = [row for row in package['rows']
                                       if row['end'] - row['start'] == DAY or row['start'] >= now - 7 * DAY]
                    content = json.dumps(package, separators=(',', ':')).encode()
                if len(content) > 4 * 1024 * 1024:
                    raise ValueError('Sealed GPU summary budget exceeded')
                atomic_bytes(exported, content)
                sealed_sources += (StateSource('gpu/summaries.json', exported, 'document'),)
            archive = capture_state(sealed_sources, host=config.source_host, git_revision=revision,
                                    base=point, staging=staging)
        if sources != ledger_sources(runtime, config, task_db=task_db, control=control, machine=machine):
            raise ValueError('The registered runtime-state inventory changed during capture')
        manifest = inspect_state(archive)
        sealed = seal_state(archive, recipient, signer, binding=point.binding())
        name = sha256(sealed).hexdigest() + '.state'
        output = staging / name
        atomic_bytes(output, sealed)
        if options.emit_id:
            sys.stdout.write(name.removesuffix('.state') + '\n')
        else:
            logger.info('Sealed runtime evidence at %s (%s available, %s missing)',
                        output, len(manifest['files']), len(manifest['coverage']))
        return 0
    except (OSError, RuntimeError, ValueError, sqlite3.Error, subprocess.SubprocessError) as exc:
        logger.error('Runtime state capture failed: %s', type(exc).__name__)
        return 1


if __name__ == '__main__':
    sys.exit(main())
