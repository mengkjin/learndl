"""Project version snapshots, including compatibility with older publishers."""
from __future__ import annotations

import json
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.api.learndl_monitor.archive import version_status, watchdog_pause, watchdog_status
from src.api.task_monitor import patch_progress
from src.api.task_monitor.remote_transport import task_key
from src.ops.artifact_exchange.core import Config
from src.ops.artifact_exchange.share import RUNTIME_STATE
from src.ops.version_patch import Patch

__all__ = []


class ProjectStatusTest(unittest.TestCase):
    def test_invalid_manifest_does_not_break_project_import(self):
        import runpy
        from src.proj.env import proj
        with patch('src.shared.experimental_version.local_revision', side_effect=ValueError('invalid')):
            loaded = runpy.run_path(str(proj.__file__), run_name='src.proj.env._probe')['Proj']
        self.assertIsNone(loaded.experimental_revision)
        self.assertEqual(loaded.full_version, loaded.version + '.invalid')

    def test_publisher_adds_git_and_full_patch_list_to_version_snapshot(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            config = Config(shared_root=root / 'share', state=root / 'state', results=root / 'output', source_host='server')
            first = Patch('0.7.24/001', '0.7.24', 1, 'scripts/.version_patch/0.7.24/001_backfill.py', 'digest', 120)
            second = Patch('0.7.24/002', '0.7.24', 2, 'scripts/.version_patch/0.7.24/002_verify.py', 'digest', 120)
            state = {'target': '0.7.24', 'baseline': '0.7.23', 'applied': '0.7.23', 'pending': [first, second],
                     'records': [{'patch': '0.7.23/001', 'status': 'success', 'started': 10., 'finished': 20.}],
                     'ready': False, 'failed': None}
            commit = 'f' * 40
            with (patch.object(patch_progress.version_patch, 'ledger_path', return_value=root / 'ledger.sqlite'),
                  patch.object(patch_progress.version_patch, 'status', return_value=state),
                  patch.object(patch_progress.subprocess, 'check_output',
                               side_effect=[f'{commit}\0{100}\0Release', 'master', f'{commit}\0HEAD@{{101 -0500}}']),
                  patch.object(patch_progress, 'RUNTIME_STATE') as route):
                route.root.return_value = root / 'share'
                patch_progress.publish(root, root, config)
            path, result = route.publish_json.call_args.args
            self.assertEqual(path.parent.name, task_key('server'))
            self.assertEqual(result['patch'], first.id)
            self.assertEqual(result['remaining'], 2)
            self.assertEqual([item['id'] for item in result['pending_patches']], [first.id, second.id])
            self.assertEqual(result['last_patch_at'], 20.)
            self.assertEqual(result['git']['revision'], commit)
            self.assertEqual(result['git']['commit_at'], 100)
            self.assertEqual(result['git']['checkout_at'], 101)

    def test_upstream_fields_are_published_separately_and_filtered_for_guests(self):
        from src.ops.scheduling import remote_upgrade
        from src.shared.file_ops import atomic_json

        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            scheduling = root / 'scheduling'
            scheduling.mkdir()
            document = {
                'status': 'stale', 'version': '0.7.30', 'full_version': '0.7.30.1', 'revision': 'e' * 40, 'applied': '0.7.28',
                'sampled_at': 100., 'checked_at': 120., 'private': '/local/private',
                'pending_patches': [{'id': '0.7.30/001', 'script': '001_upgrade.py', 'private': '/local'}],
            }
            atomic_json(scheduling / 'remote-upgrade.json', document)
            self.assertIsNotNone(remote_upgrade.read(scheduling))
            with (patch.object(patch_progress, 'snapshot', return_value={'status': 'ready', 'target': '0.7.29'}),
                  patch.object(patch_progress, '_git_snapshot', return_value=None)):
                result = version_status._visible_fields(dict(patch_progress.project_snapshot(root, root)), guest=True)
            self.assertEqual(result['target'], '0.7.29')
            upstream = result['upstream']
            assert isinstance(upstream, dict)
            self.assertEqual(upstream['version'], '0.7.30')
            self.assertEqual(upstream['full_version'], '0.7.30.1')
            self.assertEqual(result['full_version'], '0.7.29')
            self.assertEqual(upstream['sampled_at'], 100.)
            self.assertEqual(upstream['checked_at'], 120.)
            self.assertEqual(upstream['pending_patches'], [{'id': '0.7.30/001', 'script': '001_upgrade.py'}])
            self.assertNotIn('private', upstream)

    def test_old_remote_snapshot_keeps_patch_status_and_reports_staleness(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            config = Config(shared_root=root / 'share', state=root / 'state', results=root / 'output', source_host='local')
            share = RUNTIME_STATE.root(config.shared_root)
            for host, data in (
                ('local', {'target': 'old'}),
                ('server', {'target': '0.7.23', 'applied': '0.7.22', 'status': 'pending', 'remaining': 3,
                            'patch': '0.7.23/001', 'error': 'private', 'sampled_at': 10}),
            ):
                RUNTIME_STATE.publish_json(share / task_key(host) / patch_progress.FILENAME, dict(host=host, **data))
            with (patch.object(version_status.Config, 'load', return_value=config),
                  patch.object(version_status, 'project_snapshot', return_value={'target': '0.7.24'}),
                  patch.object(version_status.time, 'time', return_value=120)):
                local, server = version_status.project_status(root, root, guest=True)
            self.assertEqual(local['version']['target'], '0.7.24')
            self.assertTrue(server['stale'])
            self.assertEqual(server['version']['remaining'], 3)
            self.assertNotIn('git', server['version'])
            self.assertNotIn('error', server['version'])


    def test_platform_server_reads_its_own_version_without_remote_snapshots(self):
        root = Path('/example')
        config = Config(shared_root=root / 'share', state=root / 'state', results=root / 'output',
                        source_host='mengkjin-server')
        with (patch.object(version_status.Config, 'load', return_value=config),
              patch.object(version_status, 'project_snapshot', return_value={'target': '0.7.26'}),
              patch.object(version_status, 'RUNTIME_STATE') as synced):
            rows = version_status.project_status(root, root, local_server=True)
        self.assertEqual([row['host'] for row in rows], ['mengkjin-server'])
        self.assertTrue(rows[0]['local'])
        synced.root.assert_not_called()


class WatchdogStatusTest(unittest.TestCase):
    def test_non_server_previews_configuration_without_probing_installed_state(self):
        with (patch.object(watchdog_status, '_read') as read,
              patch.object(watchdog_status.install_check, 'snapshot') as plan,
              patch.object(watchdog_status, '_systemd_states') as probe):
            data = watchdog_status.watchdog_status(Path('/example'), local_server=False)
        self.assertFalse(data['server'])
        self.assertEqual(data.get('configuration_host'), 'mengkjin-server')
        self.assertTrue(data.get('registry_readable'))
        services = {row['unit']: row for row in data.get('services', [])}
        for unit in ('learndl-schedule-production_model_update', 'learndl-lane-production_model_update'):
            service = services[unit + '.service']
            self.assertEqual(service['timer'], unit + '.timer')
            self.assertIsNone(service['state'])
            self.assertIsNone(service['last_exit'])
        self.assertTrue(any(job['name'] == 'task_lifecycle' for job in data.get('jobs', [])))
        self.assertNotIn('installation', data)
        self.assertNotIn('heartbeat_at', data)
        read.assert_not_called()
        plan.assert_not_called()
        probe.assert_not_called()

    def test_server_projects_registry_execution_and_pending_installation(self):
        with TemporaryDirectory() as temp:
            runtime = Path(temp).resolve()
            directory = runtime / 'scheduling'
            directory.mkdir()
            state = runtime / 'task_watchdog'
            state.mkdir()
            (state / 'state.json').write_text(json.dumps({'last_run_at':100, 'last_job_errors':['details'],
                'jobs':{'task_timeouts':{'last_finished_at':98,'last_error':'internal detail'}}}))
            (directory / 'installed.json').write_text(json.dumps({'watchdog':{
                'tick_seconds':60, 'units':['syncthing.service'], 'jobs':{
                    'task_timeouts':{'enabled':True,'interval_seconds':60},
                    'email_outbox':{'enabled':True,'interval_seconds':60},
                },
            }}))
            units = {'learndl-watchdog.service':'content','learndl-watchdog.timer':'content',
                     'learndl-aux-email-outbox.service':'content'}
            (directory / 'manifest.json').write_text(json.dumps({'units':units}))
            changes = {
                'learndl-aux-continuous-maintenance.service':{'actual':None,'expected':'new','action':'install'},
                'learndl-aux-continuous-maintenance.timer':{'actual':None,'expected':'new','action':'install'},
                'learndl-watchdog.timer state':{'actual':{'ActiveState':'inactive'},'expected':{'ActiveState':'active'},'action':'install'},
                'learndl-aux-email-outbox.service':{'actual':'old','expected':'new','action':'install'},
                '/private/control/worker.json':{'actual':'hidden','expected':'hidden','action':'repair_copy'},
            }
            systemd = (
                'Id=learndl-watchdog.service\nLoadState=loaded\nActiveState=inactive\n'
                'Result=success\nExecMainExitTimestamp=Sat 2026-12-05 15:22:00 CST\n\n'
                'Id=learndl-watchdog.timer\nActiveState=active\nUnitFileState=enabled\n\n'
                'Id=syncthing.service\nActiveState=active\n'
            )
            with (patch.object(watchdog_status.install_check, 'snapshot', return_value=({}, {'differences':changes})),
                  patch.object(watchdog_status.install_request, 'current', return_value={'phase':'waiting'}),
                  patch.object(watchdog_status.subprocess, 'run', return_value=CompletedProcess([], 0, systemd)) as probe,
                  patch.object(watchdog_status.time, 'time', return_value=400)):
                result = watchdog_status.watchdog_status(directory, local_server=True)
        self.assertTrue(result.get('registered'))
        self.assertEqual(result.get('heartbeat_at'), 100)
        self.assertTrue(result.get('heartbeat_stale'))
        self.assertTrue(result.get('heartbeat_errors'))
        self.assertNotIn('internal detail', json.dumps(result))
        services = {row['unit']:row for row in result.get('services', [])}
        self.assertEqual(services['learndl-watchdog.service']['timer_state'], 'active')
        self.assertTrue(services['learndl-watchdog.service']['last_exit'])
        self.assertIsNone(services['learndl-aux-email-outbox.service']['state'])
        self.assertTrue(services['syncthing.service']['monitored'])
        jobs = result.get('jobs', [])
        self.assertEqual([row['name'] for row in jobs], ['task_timeouts'])
        self.assertTrue(jobs[0]['failed'])
        self.assertEqual(result.get('installation'), {'phase':'waiting','checked':True,'changes':[
            {'name':'','action':'repair_copy'},
            {'name':'learndl-aux-continuous-maintenance.service','action':'add'},
            {'name':'learndl-aux-email-outbox.service','action':'update'},
            {'name':'learndl-watchdog.service','action':'timer_state'},
        ]})
        probe.assert_called_once()

    def test_unverified_installation_does_not_imply_up_to_date(self):
        with (patch.object(watchdog_status, '_read', return_value={}),
              patch.object(watchdog_status.install_check, 'snapshot', side_effect=OSError),
              patch.object(watchdog_status.install_request, 'current', return_value={})):
            result = watchdog_status.watchdog_status(Path('/example'), local_server=True)
        self.assertIs(result.get('registered'), False)
        self.assertEqual(result.get('installation'), {'phase':None,'checked':False,'changes':[]})


    def test_pause_status_reads_legacy_and_expired_state_without_mutating_it(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp).resolve()
            (directory / 'admission.lock').touch()
            legacy = directory / 'automatic-tasks.paused'
            recorded = {'started_at': 1000, 'expires_at': 1600}
            legacy.write_text(json.dumps(recorded))
            with (patch.object(watchdog_pause, 'state_dir', return_value=directory),
                  patch.object(watchdog_pause, 'time', return_value=1100) as clock):
                guest = watchdog_pause.pause_status(local_server=True, guest=True)
                self.assertEqual(guest.get('business'), recorded)
                self.assertEqual(guest.get('system'), recorded)
                self.assertFalse(guest.get('can_control'))
                clock.return_value = 2000
                expired = watchdog_pause.pause_status(local_server=True, guest=False)
                self.assertIsNone(expired.get('business'))
                self.assertIsNone(expired.get('system'))
                self.assertTrue(expired.get('can_control'))
            self.assertEqual(json.loads(legacy.read_text()), recorded)
            self.assertFalse((directory / 'automatic-task-pauses.json').exists())


if __name__ == '__main__':
    unittest.main()
