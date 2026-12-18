"""Exercise the v0.7.34 migration in isolated Git checkouts and synthetic ledgers."""
from __future__ import annotations

from contextlib import closing
from importlib import import_module
import json
import os
from pathlib import Path
import runpy
import shutil
import socket
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

__all__ = []


ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = 'runs/migrate_training_queue_v3.py'
_TEST = Path(__file__).resolve()


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(['git', '-c', 'core.hooksPath=/dev/null', '-C', str(root), *args],
                                   text=True).strip()


def _child(name: str, root: Path, *args: str) -> None:
    subprocess.run([sys.executable, '-B', '-c',
                    'import runpy, sys; runpy.run_path(sys.argv[1])[sys.argv[2]](*sys.argv[3:])',
                    str(_TEST), name, *args], cwd=root, check=True, timeout=90)


@unittest.skipUnless(os.environ.get('LEARNDL_CUTOVER_REHEARSAL') == '1', 'Opt-in isolated Git rehearsal')
class CutoverRehearsalTest(unittest.TestCase):
    def test_v0734_and_deployed_revision(self):
        with TemporaryDirectory() as tmp:
            origin = Path(tmp) / 'candidate'
            _git(ROOT, 'clone', '--quiet', '--shared', '--no-checkout', str(ROOT), str(origin))
            _git(origin, 'checkout', '--quiet', '-b', 'candidate', _git(ROOT, 'rev-parse', 'HEAD'))
            tracked = _git(ROOT, 'diff', '--name-only', '-z', 'HEAD')
            untracked = _git(ROOT, 'ls-files', '-z', '--others', '--exclude-standard')
            for filename in filter(None, (tracked + untracked).split('\0')):
                source, dest = ROOT / filename, origin / filename
                if source.is_file():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, dest)
                elif not source.exists():
                    dest.unlink(missing_ok=True)
            _git(origin, 'add', '--all')
            if _git(origin, 'diff', '--cached', '--name-only'):
                _git(origin, '-c', 'user.name=Cutover rehearsal',
                     '-c', 'user.email=test@invalid', 'commit', '-qm', 'Synthetic release candidate')
            target = _git(origin, 'rev-parse', 'HEAD')
            script = Path(tmp) / 'migration.py'
            script.write_text(_git(origin, 'show', f'{target}:{_SCRIPT}') + '\n')
            for i, old in enumerate(('v0.7.34', '7a6b026492278f44d0f2a587b067d2b6d39e7d18')):
                with self.subTest(old=old):
                    server = Path(tmp) / f'server-{i}'
                    _git(origin, 'clone', '--quiet', '--shared', '--no-checkout', str(origin), str(server))
                    _git(server, 'checkout', '--quiet', '-b', 'deployed', old)
                    _git(server, 'branch', '--set-upstream-to=origin/candidate', 'deployed')
                    control = Path(tmp) / f'host-{i}' / 'control'
                    control.parent.mkdir()
                    _child('_old_checkout', server, str(script), target, str(control.resolve()))


def _old_checkout(script: str, target: str, control_path: str) -> None:
    root = Path.cwd()
    control = Path(control_path)
    name = socket.gethostname().split('.')[0]
    secret = root / '.secret'
    secret.mkdir()
    (secret / 'machines.json').write_text(json.dumps({name: dict(
        name=name, cuda_server=False, main_path=str(root), python_path=str(root / '.venv/bin/python'),
    )}))
    migration = runpy.run_path(script, run_name='migration_rehearsal')
    main = migration['main']
    module = main.__globals__
    assert module['_OPERATIONS'] == 'src.automation'
    from src.proj import PATH

    autofix, autofix_store, channels, config, priority, runtime = (
        import_module(f'src.automation.scheduling.{item}')
        for item in ('autofix', 'autofix_store', 'channels', 'config', 'priority', 'runtime')
    )
    version_patch = import_module('src.automation.version_patch')
    directory = config.runtime_dir()
    directory.mkdir(parents=True)
    autofix_store.initialize(control, root)
    controls = autofix_store.Store(control)
    priority.initialize(controls)
    channels.initialize(controls)
    (control / 'automatic-task-pauses.json').write_text(json.dumps({
        'business': dict(started_at=time(), expires_at=time() + 1800),
    }))
    installed = dict(scheduler_version=3, timezone='Asia/Shanghai',
                     tasks={}, schedules={}, watchdog={'jobs': {}})
    (directory / 'installed.json').write_text(json.dumps(installed))
    version_patch.initialize(directory.parent)
    with closing(version_patch.connect(directory.parent)) as db, db:
        db.execute("UPDATE state SET baseline='0.7.34', applied='0.7.34'")
    store = runtime.RunStore()
    store.put(dict(id='legacy', phase='error'))
    tickets = directory / 'maintenance-resumes'
    tickets.mkdir()
    (tickets / 'legacy.json').write_text('{"id":"legacy","ready":true}')
    recovery = import_module('src.automation.scheduling.recovery')
    for parent, child in (('original', 'first'), ('first', 'interrupted'), ('second', 'failed')):
        store.put(dict(id=parent, phase='deferred', returncode=75, started_at=1, finished_at=2,
                       owner='idle_worklist', task_kind='maintenance_resume'))
        recovery.record(store, parent, script_outcome='maintenance_paused', training_run_id=child)
        (tickets / f'{child}.json').write_text(json.dumps(dict(
            id=child, ready=True, managed_parent=parent, entry='schedule',
        )))
    for run_id, code in (('interrupted', -15), ('failed', 1)):
        store.put(dict(id=run_id, phase='error', returncode=code, started_at=3, finished_at=4,
                       owner='idle_worklist', task_kind='maintenance_resume', training_priority='idle'))
    recovery.record(store, 'interrupted', training_status='running',
                    recovery=dict(exit_reason='interrupted', retry=False))
    recovery.record(store, 'failed', training_status='failed', script_outcome='error')
    progress = PATH.lc_machine / 'financial_replay_v1' / 'progress.sqlite'
    progress.parent.mkdir()
    with closing(sqlite3.connect(progress)) as db, db:
        db.execute('CREATE TABLE checkpoints(stage TEXT, item TEXT, value TEXT)')
        db.execute("INSERT INTO checkpoints VALUES ('values', 'already-compared', 'true')")
        db.execute("INSERT INTO checkpoints VALUES ('exposure/scope', 'chronology', '[20201203]')")
    units = {'learndl-watchdog.timer': 'test timer'}
    active = dict(ActiveState='active', UnitFileState='enabled')
    def run(args, **kwargs):
        if args[0] == 'git':
            return subprocess.run(args, stdout=subprocess.PIPE, **kwargs)
        assert args[1:4] == ['-m', 'src.ops.scheduling.installer', 'defer']
        assert '--contract-migration' in args
        return SimpleNamespace(returncode=1)

    with (patch.dict(module, sys=SimpleNamespace(platform='linux', executable=sys.executable),
                     os=SimpleNamespace(getuid=lambda: 1000, fstat=os.fstat, fsync=os.fsync),
                     subprocess=SimpleNamespace(run=run, check_output=subprocess.check_output),
                     state_dir=lambda: control, _unit_files=lambda _: units, _unit_state=lambda _: active),
          patch.object(autofix, 'recorded_task_blocker', return_value=None),
          patch('src.automation.scheduling.maintenance_gate.state_dir', return_value=control),
          patch('src.automation.scheduling.install_request.state_dir', return_value=control)):
        with unittest.TestCase().assertRaisesRegex(RuntimeError, 'ticket legacy'):
            main(target, prepare=True)
        store.put(dict(id='legacy', phase='complete'))
        assert main(target, prepare=True) == 0
        active.update(ActiveState='inactive', UnitFileState='disabled')
        assert main(target) == 1
        assert _git(root, 'rev-parse', 'HEAD') == target
    _child('_new_checkout', root, script, target, control_path, str(progress))


def _new_checkout(script: str, target: str, control_path: str, progress_path: str) -> None:
    from src.ops.scheduling import config, install_request, task_pause
    from src.ops.scheduling.install_impact import generation

    directory = config.runtime_dir()
    control = Path(control_path)
    progress = Path(progress_path)
    new = runpy.run_path(script, run_name='migration_rehearsal')['main']
    assert new.__globals__['_OPERATIONS'] == 'src.ops'
    snapshot = directory / 'contract-migrations' / target
    for name in ('first', 'interrupted', 'failed'):
        ticket = Path('maintenance-resumes') / f'{name}.json'
        assert (snapshot / ticket).read_bytes() == (directory / ticket).read_bytes()
    with closing(sqlite3.connect(snapshot / 'scheduling-runs.sqlite')) as db:
        assert db.execute("SELECT count(*) FROM runs WHERE json_extract(data, '$.phase')='error'").fetchone() == (2,)
    saved = snapshot / 'machine/financial_replay_v1/progress.sqlite'
    with closing(sqlite3.connect(saved)) as db:
        assert db.execute('SELECT item FROM checkpoints ORDER BY item').fetchall() == [
            ('already-compared',), ('chronology',),
        ]
    units = {'learndl-watchdog.timer': 'test timer'}
    installer = Mock(return_value=SimpleNamespace(returncode=0))
    (control / 'automatic-task-pauses.json').write_text('{}')
    root = Path.cwd()
    newer = _git(root, '-c', 'user.name=Rehearsal', '-c', 'user.email=test@invalid', 'commit-tree',
                 'HEAD^{tree}', '-p', 'HEAD', '-m', 'Later upstream revision')
    _git(root, 'update-ref', 'refs/remotes/origin/candidate', newer)
    with (patch.dict(new.__globals__, state_dir=lambda: control,
                     sys=SimpleNamespace(platform='linux', executable=sys.executable),
                     subprocess=SimpleNamespace(run=installer, check_output=subprocess.check_output),
                     _unit_files=lambda _: units,
                     _unit_state=lambda _: dict(ActiveState='inactive', UnitFileState='disabled')),
          patch.object(os, 'getuid', return_value=1000),
          patch('src.ops.scheduling.maintenance_gate.state_dir', return_value=control),
          patch.object(install_request, 'state_dir', return_value=control),
          patch('src.ops.scheduling.autofix.recorded_task_blocker', return_value=None)):
        assert new(target) == 0
        installer.assert_called_once()
        assert task_pause.paused(control, scope='system')
        assert task_pause.paused(control, scope='business')
        with unittest.TestCase().assertRaisesRegex(RuntimeError, 'must be verified'):
            task_pause.control('resume-tasks', control, scope='business')
        config_path = directory / 'installed.json'
        old_config = json.loads(config_path.read_text())
        installed = dict(old_config, process_contracts=new.__globals__['_AFTER'])
        config_path.write_text(json.dumps(installed))
        install_request.save(dict(id='rehearsed', phase='success', verification=dict(
            result='verified', approved_head=target, calendar_verified_at=time(), generation=generation(installed),
        )))
        assert new(target) == 0
        installer.assert_called_once()
        config_path.write_text(json.dumps(old_config))
        with unittest.TestCase().assertRaisesRegex(RuntimeError, 'No verified contract migration installation'):
            new(target, verify=True)
        with unittest.TestCase().assertRaisesRegex(RuntimeError, 'must be verified'):
            task_pause.control('resume-tasks', control, scope='business')
        config_path.write_text(json.dumps(installed))
        with closing(sqlite3.connect(progress)) as db, db:
            db.execute("INSERT INTO checkpoints VALUES ('values', 'next-item', 'true')")
        assert new(target, verify=True) == 0
        with closing(sqlite3.connect(progress)) as db, db:
            db.execute("UPDATE checkpoints SET value='[20210104]' WHERE item='chronology'")
        assert new(target, verify=True) == 1
        shutil.copyfile(saved, progress)
        assert new(target, verify=True) == 0
        task_pause.control('resume-tasks', control, scope='system')
        assert not task_pause.paused(control, scope='system')
        assert task_pause.paused(control, scope='business')
        task_pause.control('resume-tasks', control, scope='business')
        assert not task_pause.paused(control, scope='business')
