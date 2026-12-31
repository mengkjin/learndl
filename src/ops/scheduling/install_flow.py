"""Preview/confirm once; install now or register an immutable one-shot background request."""
from __future__ import annotations

__all__ = [
    'broker_command',
    'baseline',
    'preview',
    'check_business_tasks',
    'admission',
    'rollback_plan',
    'transact',
    'verify',
    'finish_verified',
    'register',
    'run_interactive',
    'worker',
    'main',
]

import argparse
import copy
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager, ExitStack
from pathlib import Path

import portalocker
import psutil

from src.shared.file_ops import atomic_json

from . import installer as install
from . import install_request as requests
from .autofix_store import initialize, state_dir
from .config import ENTRYPOINTS, entrypoint_pattern, load_config, runtime_dir
from .maintenance_gate import MaintenanceBusy, permit
from .process_scope import boot_id
from src.ops.paths import config_directory

from src.ops.console import logger


def broker_command(argv: list[str]) -> str:
    request: dict = {'argv': argv}
    if argv[:2] == ['sudo', 'install']:
        request['content'] = Path(argv[-2]).read_bytes().decode('utf-8')
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(os.environ['LEARNDL_INSTALL_BROKER'])
        client.settimeout(130)
        client.sendall((json.dumps(request) + '\n').encode())
        response = json.loads(client.makefile('rb').readline(2_000_000))
    if 'error' in response:
        raise RuntimeError(response['error'])
    return response['output']


def baseline(root: Path, config_dir: Path, plan: dict) -> dict:
    """Only installation inputs; runtime task history may continue to change."""
    files = set(config_dir.rglob('*.yaml')) | set(Path(__file__).parent.glob('*.py'))
    files.update(Path(__file__).parent.parent.glob('*.py'))
    files.update(root / path for path in ('src/api/cli/app.py', 'src/api/cli/launcher.py',
                                         'src/proj/util/script/code_update_lock.py', 'src/proj/util/script/script_lock.py',
                                         'runs/install_schedules.sh'))
    files.update(runtime_dir() / name for name in ('manifest.json', 'installed.json'))
    files.add(install.desktop_path())
    files.update(state_dir() / name for name in ('worker_bootstrap.py', 'policy.py', 'worker-settings.json'))
    manifest_path = runtime_dir() / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'units': {}}
    names = set(plan['units']) | set(manifest['units']) | {'learndl-watchdog.service', 'learndl-watchdog.timer'}
    files.update(install.UNIT_DIR / name for name in names)
    head = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=10)
    return {'head': head.stdout.strip() if head.returncode == 0 else None, 'files': {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
                      for path in sorted(files)}}


def preview(plan: dict, *, concise: bool = False) -> None:
    from .install_state import render_preview, render_upgrade_summary
    logger.info(render_upgrade_summary(plan) if concise else render_preview(plan))
    try:
        check_business_tasks(plan)
    except MaintenanceBusy as exc:
        logger.info(f'Currently busy: {exc}')


def check_business_tasks(plan: dict, *, exclude_pid: int | None = None) -> None:
    from .autofix import recorded_task_blocker
    from .maintenance_activity import training_blocker
    impact = plan.get('impact', {})
    if impact.get('mode') in {'config', 'compatible'}:
        return
    groups = impact.get('groups')
    if groups is not None and plan.get('config'):
        from .publication import queued_config
        from .autofix_store import Store
        controls = Store(state_dir())
        for key, task in controls.scheduled():
            old = queued_config(controls, key, {}).get('tasks', {}).get(task)
            new = plan['config']['tasks'].get(task)
            if old and new and new.get('enabled') and any(old.get(field) != new.get(field) for field in
                    ('lock_group', 'channel', 'entrypoint', 'args', 'window', 'overlap')):
                raise MaintenanceBusy(f'Queued request {key} must finish before changing its execution policy')
    reason = None
    if groups is None:
        reason = training_blocker()
        if not reason:
            reason = recorded_task_blocker() if exclude_pid is None else recorded_task_blocker(exclude_pid=exclude_pid)
    if reason:
        raise MaintenanceBusy(reason)
    from src.proj import PATH
    entrypoints = [entrypoint_pattern(name, PATH.main) for name in ENTRYPOINTS]
    wrappers = {str(PATH.runs / name) for name in ('daily_update.sh', 'weekly_update.sh', 'rcquant_sec_backfill.sh')}
    from .run_store import RunStore
    owned = {run.get('pid'): run for run in RunStore().active()} if groups is not None else {}
    for process in psutil.process_iter(['pid', 'cmdline']):
        registered = owned.get(process.pid)
        if registered and abs(registered.get('process_created', -1) - process.create_time()) < .01:
            continue
        argv = process.info.get('cmdline') or []
        if process.pid != os.getpid() and (wrappers.intersection(argv) or any(
                pattern.fullmatch(arg) for arg in argv for pattern in entrypoints)):
            waiter = state_dir() / f'waiting-{process.pid}.json'
            try:
                parked = json.loads(waiter.read_text())
                if parked['pid'] == process.pid and abs(parked['created'] - process.create_time()) < .01:
                    continue
            except (OSError, ValueError, KeyError, psutil.Error):
                pass
            raise MaintenanceBusy(f'Legacy script PID {process.pid} is running')


@contextmanager
def admission(request_id: str | None = None, plan: dict | None = None, directory: Path | None = None, control_dir: Path | None = None):
    directory = directory or runtime_dir()
    directory.mkdir(parents=True, exist_ok=True)
    control = control_dir or state_dir()
    impact = (plan or {}).get('impact', {})
    groups = impact.get('groups')
    global_exclusive = impact.get('mode', 'exclusive') == 'exclusive' and groups is None
    try:
        with ExitStack() as stack:
            stack.enter_context(portalocker.Lock(str(directory / 'install.lock'), timeout=0))
            if global_exclusive:
                stack.enter_context(portalocker.Lock(str(control / 'worker.lock'), mode='r+', timeout=0))
            stack.enter_context(permit(directory=control, exclusive=global_exclusive, blocking=False,
                installation_id=request_id, task_class='installation',
                exclusive_groups=groups if impact.get('mode') == 'exclusive' and groups is not None else None))
            # Git may never replace installation inputs halfway through publication.
            stack.enter_context(portalocker.Lock(str(directory / 'git_update.lock'), mode='a', timeout=0,
                                               flags=portalocker.LOCK_SH | portalocker.LOCK_NB))
            stack.enter_context(portalocker.Lock(str(control / 'admission.lock'), mode='r+', timeout=0))
            yield
    except portalocker.LockException as exc:
        raise MaintenanceBusy('Installation or maintenance lock occupied') from exc


def rollback_plan(backup: dict) -> dict:
    plan = {'config': backup['config'], 'units': backup.get('unit_files', backup['manifest']['units']),
            'conflicts': {}, 'global_conflicts': [], 'report': {},
            'rollback_manifest': {k: v for k, v in backup['manifest'].items() if k != 'cron'},
            'desktop_autostart': backup.get('desktop_autostart'),
            'timer_states': backup.get('timer_states', backup['manifest'].get('timer_states', {}))}
    if 'copies' in backup:
        plan['rollback_copies'] = backup['copies']
    if 'backup_copies' in backup:
        plan['rollback_backup_copies'] = backup['backup_copies']
    if backup.get('calendar_reconciliation_only'):
        plan['calendar_reconciliation_only'] = True
    return plan


def transact(approval: dict) -> None:
    """Called only under admission. Ordinary errors never become a queued retry."""
    directory = runtime_dir()
    transaction_path = directory / 'transaction.json'
    before = transaction_path.read_bytes() if transaction_path.exists() else None
    try:
        plan = copy.deepcopy(approval['plan'])
        install._apply_plan(plan, directory)
        if plan['conflicts']:
            raise RuntimeError(f'Installation conflicts: {plan["conflicts"]}')
        (directory / 'automatic-retiming-failure.json').unlink(missing_ok=True)
        if 'host' in approval and 'config_dir' in approval:
            atomic_json(directory / 'installation-context.json',
                        {key: approval[key] for key in ('host', 'config_dir')})
    except Exception:
        after = transaction_path.read_bytes() if transaction_path.exists() else None
        if after != before:
            backup = json.loads((directory / 'rollback.json').read_text())
            try:
                rollback = rollback_plan(backup)
                rollback['impact'] = approval['plan'].get('impact', {})
                install._apply_plan(rollback, directory)
            except Exception as rollback_error:
                raise RuntimeError(f'Installation rollback failed: {rollback_error}') from rollback_error
        raise


def finish_verified(row, approval):
    from .install_impact import generation
    from .config import installed_config
    effective = installed_config()
    if effective and effective.get('scheduler_version', 1) >= 3:
        from .autofix_store import Store
        from .channels import set_install_git_check
        # Publish before installation releases admission so a queued trainer cannot slip in.
        enabled = effective['watchdog']['jobs'].get('git_auto_update', {}).get('enabled')
        set_install_git_check(Store(state_dir()), row['id'] if enabled else None)
    row['verification'] = {'approved_head': approval.get('baseline', {}).get('head'),
                           'generation': generation(effective) if effective else None,
                           'result': 'verified'}
    if approval.get('plan', {}).get('calendar_reconciliation_only'):
        row['verification']['calendar_verified_at'] = time.time()
    requests.finish(row, 'success', 'Approved installation completed and verified')


def verify(approval: dict) -> None:
    if approval['boot_id'] != boot_id() or time.time() >= approval['expires_at']:
        raise ValueError('Installation authorization expired or server restarted')
    if baseline(Path(approval['root']), Path(approval['config_dir']), approval['plan']) != approval['baseline']:
        raise ValueError('Installation inputs changed after preview; preview and authorize again')
    transaction = runtime_dir() / 'transaction.json'
    if transaction.exists() and json.loads(transaction.read_text()).get('phase') != 'complete':
        raise ValueError('An unfinished installation transaction requires explicit rollback first')
    if approval['plan'].get('calendar_reconciliation_only'):
        from .pause_state import contract_cutover
        target, held = contract_cutover(state_dir())
        if target != approval['baseline']['head'] or held != {'business', 'system'}:
            raise ValueError('The pinned contract migration hold is missing or changed. Check the migration receipt.')


def register(approval: dict) -> str:
    identifier = approval['id']
    bundle = Path('/run/learndl-install') / identifier
    row = {key: approval[key] for key in ('id', 'unit', 'boot_id', 'created_at', 'expires_at')}
    row.update(phase='registering', bundle=str(bundle), groups=approval.get('plan', {}).get('impact', {}).get('groups'),
               admission_plan=approval.get('plan', {}), force=bool(approval.get('force')))
    with requests.lock():
        if requests.current().get('phase') in requests.ACTIVE:
            raise RuntimeError('Another installation request is already pending')
        requests.save(row)
    try:
        with tempfile.TemporaryDirectory(prefix='learndl-authorized-install-') as temp:
            payload = Path(temp) / 'approval.json'
            payload.write_text(json.dumps(approval))
            # Pass the previewed helper as immutable argv bytes; never ask root
            # to import/execute a mutable project file, even during registration.
            source = approval['helper_source']
            frozen = f'from __future__ import annotations\n__source__ = {source!r}\n' + source.replace('from __future__ import annotations\n', '')
            try:
                subprocess.run(['sudo', '-n', '/usr/bin/python3', '-I', '-c', frozen,
                                'register', str(payload)], check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as exc:
                # CalledProcessError includes the entire frozen broker in argv.
                # Report its actual stderr instead of flooding the terminal.
                detail = (exc.stderr or exc.stdout or 'No diagnostic output').strip()
                raise RuntimeError(f'Background registration failed (exit {exc.returncode}):\n{detail[-4000:]}') from None
        # The root supervisor acknowledges creation of the unprivileged worker.
        for _ in range(100):
            if (bundle / 'ready').exists():
                with requests.lock():
                    latest = requests.current()
                    if latest.get('phase') == 'registering':
                        latest['phase'] = 'waiting'
                        requests.save(latest)
                logger.info(f'Background installation registered: {identifier}\nService: {approval["unit"]}\n'
                      'You may close this CLI window or disconnect SSH.')
                return identifier
            if (bundle / 'result.json').exists():
                raise RuntimeError('Background installer exited during registration')
            time.sleep(.1)
        raise RuntimeError('Background installer did not acknowledge registration')
    except BaseException:
        with requests.lock():
            latest = requests.current()
            if latest.get('id') == identifier and latest.get('phase') == 'registering':
                requests.finish(latest, 'failed', 'Background registration failed; no installation authorized to start')
        raise


def run_interactive(*, deferred: bool, host: str, config_dir: Path | None = None, force: bool = False,
                    approved_head: str | None = None, calendar_reconciliation_only: bool = False,
                    expected_digest: str | None = None) -> int:
    from src.proj import PATH
    if sys.platform != 'linux' or os.getuid() == 0:
        raise RuntimeError('Run installation as the ordinary service user on Linux')
    if approved_head is not None and (not deferred or force):
        raise ValueError('Upgrade authorization is valid only for deferred installation')
    if expected_digest is not None and (not approved_head or calendar_reconciliation_only):
        raise ValueError('Watchdog authorization requires a pinned server checkout outside contract migration.')
    if calendar_reconciliation_only and not approved_head:
        raise ValueError('Calendar reconciliation requires a pinned contract migration')
    from .pause_state import contract_cutover
    target, held = contract_cutover(state_dir())
    if calendar_reconciliation_only:
        if target != approved_head or held != {'business', 'system'}:
            raise ValueError('Run the pinned migration script to enter the contract migration hold.')
    elif held:
        raise ValueError('A contract migration is in progress. Continue with the pinned migration script.')
    existing = requests.reconcile()
    if existing.get('phase') in requests.ACTIVE:
        if expected_digest is not None:
            logger.info(f'Existing Watchdog installation: {existing["phase"]}. No new authorization requested.')
            return int(existing['phase'] == 'repair_required')
        logger.info(json.dumps(existing, indent=2))
        return 1
    root = PATH.main
    config_dir = config_directory(config_dir, root=root)
    plan = install.build_plan(load_config(config_dir, host), root, Path(sys.executable))
    if calendar_reconciliation_only:
        plan['calendar_reconciliation_only'] = True
    current = not calendar_reconciliation_only and not (plan['differences'] or plan['conflicts'] or plan['global_conflicts'])
    if current or expected_digest is not None:
        transaction = runtime_dir() / 'transaction.json'
        if transaction.exists() and json.loads(transaction.read_text()).get('phase') != 'complete':
            raise ValueError('An unfinished installation transaction requires explicit rollback first')
    if current:
        install.verify_ledgers(plan['config'], runtime_dir())
        logger.info('Already up to date. No installation required.')
        return 0
    snapshot = baseline(root, config_dir, plan)
    if approved_head is not None and snapshot['head'] != approved_head:
        if expected_digest is not None:
            raise ValueError('Git HEAD changed. Refresh the server check and review again.')
        raise ValueError('Git HEAD changed since upgrade authorization. Inspect the checkout and run defer.')
    if expected_digest is not None:
        from .install_check import change_digest
        from .install_state import render_changes
        if change_digest(render_changes(plan['differences'])) != expected_digest:
            raise ValueError('Watchdog installation differences changed. Refresh the server check and review again.')
        logger.info(f'Watchdog authorization on {host} at {approved_head}')
    helper_path = Path(__file__).with_name('install_privileged.py').resolve()
    helper_source = helper_path.read_bytes().decode('utf-8')
    if hashlib.sha256(helper_source.encode()).hexdigest() != snapshot['files'].get(str(helper_path)):
        raise ValueError('Privilege helper changed during planning; preview again')
    from .force_install import targets
    force_targets = targets(plan) if force else []
    preview(plan, concise=approved_head is not None)
    if force:
        logger.info('Approved scopes to stop (TERM, then KILL after 30 seconds):')
        logger.info(json.dumps(force_targets, indent=2))
    if plan['conflicts'] or plan['global_conflicts']:
        raise ValueError('Resolve preview conflicts before installation')
    for name, content in plan['units'].items():
        install.validate_unit(name, content)
    notice = ('If busy, authorize background installation for up to 24 hours. '
              'Supported training can yield after saving its current model. '
              'SSH disconnect is safe; reboot cancels waiting. ' if deferred else 'If busy, exit without installing. ')
    if force:
        notice = 'Authorize stopping the listed managed scopes (TERM then KILL), without automatic retry. '
    if approved_head is None:
        if input(notice + 'Apply these changes? [y/N] ').strip().lower() not in {'y', 'yes'}:
            logger.info('Installation cancelled.')
            return 0
        subprocess.run(['sudo', '-v'], check=True)
    else:
        logger.info('Watchdog changes require installation. Authorizing background installation with sudo...')
        if sys.stdin.isatty():
            subprocess.run(['sudo', '-k'], check=True)
            sudo = ['sudo', '-v']
        elif expected_digest is not None:
            raise RuntimeError('Watchdog authorization requires an interactive SSH terminal.')
        else:
            sudo = ['sudo', '-n', '-v']
        if subprocess.run(sudo).returncode:
            if expected_digest is not None:
                raise RuntimeError('Could not authorize Watchdog installation. Retry from Project Console.')
            if calendar_reconciliation_only:
                raise RuntimeError('Could not authorize Watchdog installation. Check pending and retry the '
                                   'same pinned migration command from the server or via ssh -t.')
            raise RuntimeError('Could not authorize Watchdog installation. '
                               'Run Project Upgrade again on the server or via ssh -t to finish.')
    control = state_dir()
    control.parent.mkdir(parents=True, exist_ok=True)
    with portalocker.Lock(str(control.parent / 'initialize.lock'), timeout=10):
        first_control = not control.exists()
        if first_control and (runtime_dir() / 'installed.json').exists():
            from .config import installed_config
            if (installed_config() or {}).get('autofix_initialized'):
                raise RuntimeError('Autofix ledger disappeared; restore it instead of reinitializing')
        initialize(control, root)
        if first_control:
            # initialize creates just this one installed copy on a clean host.
            policy = control / 'policy.py'
            key = str(policy.resolve())
            if key in snapshot['files'] and snapshot['files'][key] is None:
                snapshot['files'][key] = hashlib.sha256(policy.read_bytes()).hexdigest()
    identifier = uuid.uuid4().hex
    names = set(plan['units']) | {Path(path).name for path in snapshot['files'] if Path(path).parent == install.UNIT_DIR}
    allowed = {}
    for name in names:
        path = install.UNIT_DIR / name
        old = path.read_bytes() if path.exists() else None
        actual = hashlib.sha256(old).hexdigest() if old is not None else None
        if actual != snapshot['files'].get(str(path.resolve())):
            raise ValueError('Unit contents changed since preview; authorize again')
        allowed[name] = list(dict.fromkeys(value for value in
                            (plan['units'].get(name), old.decode('utf-8') if old is not None else None)
                            if value is not None))
    approval = dict(id=identifier, unit=f'learndl-install-{identifier}.service', uid=os.getuid(),
                    root=str(root), python=sys.executable, host=host, config_dir=str(config_dir), plan=plan,
                    baseline=snapshot, allowed_units=allowed, boot_id=boot_id(),
                    helper_source=helper_source, force=force, force_targets=force_targets,
                    created_at=time.time(), expires_at=time.time() + 86400)
    if approved_head is not None or (force and plan.get('impact', {}).get('mode', 'exclusive') == 'exclusive'):
        if expected_digest is not None:
            verify(approval)
        if approved_head is not None:
            logger.info('Registering Watchdog installation in the background...')
        register(approval)
        return 0
    # Only failure to acquire admission / running business tasks permits queuing.
    try:
        with admission(plan=plan):
            verify(approval)
            check_business_tasks(plan)
            row = dict(id=identifier, boot_id=approval['boot_id'], created_at=approval['created_at'],
                       expires_at=approval['expires_at'], phase='installing', groups=plan.get('impact', {}).get('groups'),
                       executor_pid=os.getpid(), executor_created=psutil.Process().create_time())
            with requests.lock():
                requests.save(row)
            try:
                transact(approval)
            except Exception as exc:
                transaction = runtime_dir() / 'transaction.json'
                incomplete = transaction.exists() and json.loads(transaction.read_text()).get('phase') != 'complete'
                with requests.lock():
                    requests.finish(row, 'repair_required' if incomplete else 'failed', str(exc))
                raise
            else:
                with requests.lock():
                    finish_verified(row, approval)
        logger.info('Installation completed.')
        return 0
    except MaintenanceBusy as exc:
        if not deferred:
            logger.info(f'Cannot install now: {exc}')
            return 1
        logger.info(f'Cannot install now: {exc}; registering authorized background installation.')
    register(approval)
    return 0


def worker(bundle: Path) -> int:
    approval = json.loads((bundle / 'approval.json').read_text())
    identifier = approval['id']
    force_deadline = None
    while True:
        row = requests.reconcile()
        if row.get('id') != identifier or row.get('phase') not in {'registering', 'waiting', 'draining'}:
            break
        if row['phase'] == 'registering':
            time.sleep(.1)
            continue
        try:
            verify(approval)  # Changed inputs cancel even while a long task holds the gate.
            if approval.get('force') and row['phase'] == 'waiting':
                from .force_install import drain
                force_deadline = force_deadline or time.monotonic() + 120
                drain(approval)
            with admission(identifier, approval['plan']):
                verify(approval)
                check_business_tasks(approval['plan'])
                with requests.lock():
                    row = requests.current()
                    if row.get('id') != identifier or row['phase'] not in {'waiting', 'draining'}:
                        break
                    row['phase'] = 'installing'
                    requests.save(row)
                try:
                    transact(approval)
                except Exception as exc:
                    transaction = runtime_dir() / 'transaction.json'
                    incomplete = transaction.exists() and json.loads(transaction.read_text()).get('phase') != 'complete'
                    with requests.lock():
                        requests.finish(row, 'repair_required' if incomplete else 'failed', str(exc))
                else:
                    with requests.lock():
                        finish_verified(row, approval)
                break
        except MaintenanceBusy as exc:
            with requests.lock():
                current = requests.current()
                if current.get('id') == identifier:
                    current['last_failure'] = str(exc)
                    requests.save(current)
            if approval.get('force') and (requests.current().get('phase') != 'draining' or
                    force_deadline is None or time.monotonic() >= force_deadline):
                with requests.lock():
                    requests.finish(requests.current(), 'failed', str(exc))
                break
            time.sleep(1 if approval.get('force') else 10)
        except Exception as exc:
            with requests.lock():
                row = requests.current()
                if row.get('id') == identifier and row['phase'] in {'waiting', 'draining'}:
                    requests.finish(row, 'cancelled', str(exc))
            break
    from src.proj.util.web.emailer import Email
    requests.deliver(Email.send)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['apply', 'defer', 'force', 'pending', 'cancel', 'worker'])
    parser.add_argument('bundle', nargs='?', type=Path)
    parser.add_argument('--host', default=socket.gethostname().split('.')[0])
    parser.add_argument('--config-dir', type=Path)
    args = parser.parse_args()
    if args.action in {'pending', 'cancel'}:
        logger.info(json.dumps(requests.cancel() if args.action == 'cancel' else requests.reconcile(), indent=2))
        return 0
    if args.action == 'worker':
        if args.bundle is None or not os.environ.get('LEARNDL_INSTALL_BROKER'):
            parser.error('Worker requires a registered privilege broker')
        return worker(args.bundle)
    return run_interactive(deferred=args.action == 'defer', force=args.action == 'force', host=args.host, config_dir=args.config_dir)


if __name__ == '__main__':
    raise SystemExit(main())
