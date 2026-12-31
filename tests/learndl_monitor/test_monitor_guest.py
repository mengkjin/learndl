"""Guest checks at the actual service entry points, before mutations."""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, call, patch

from src.api.learndl_monitor import __main__ as console, experiments, library_server, mobile_access

__all__ = []


class GuestAccessTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.state = Path(temporary.name)

    def handler(self, module, port, launch, *, start_upgrade_worker=None):
        with patch.object(module, 'ThreadingHTTPServer') as server, \
                patch.object(module.secrets, 'token_urlsafe', return_value='test-token'), \
                patch.object(console.upgrades, 'start_desktop_worker', side_effect=start_upgrade_worker):
            launch()
        implementation = server.call_args.args[1]

        def request(path, data=None, *, guest=True, extra_headers=None):
            origin = f'127.0.0.1:{port}'
            body = json.dumps(data).encode() if data is not None else b''
            handler = object.__new__(implementation)
            handler.path = path
            handler.headers = {'Host': origin, 'Origin': 'http://' + origin,
                               'Authorization': 'Bearer test-token', 'Content-Length': str(len(body))}
            if guest:
                handler.headers.update({'X-LearnDL-Role': 'admin', 'X-Forwarded-Proto': 'https'})
            if extra_headers:
                handler.headers.update(extra_headers)
            handler.rfile, handler.wfile = BytesIO(body), BytesIO()
            handler.send_response, handler.send_header, handler.end_headers = MagicMock(), MagicMock(), MagicMock()
            if data is None:
                handler.do_GET()
            else:
                handler.do_POST()
            return handler.send_response.call_args.args[0], handler.wfile.getvalue()

        return request

    def test_console_restart_waits_for_an_active_local_upgrade(self):
        def upgrading(stop, execution_lock):
            execution_lock.acquire()
            self.addCleanup(execution_lock.release)

        with patch.object(console, 'STATE', self.state), patch.object(console, 'Manager') as manager, \
                patch('sys.argv', ['monitor', '--serve']):
            manager.return_value.restart_status.return_value = None
            request = self.handler(console, 8500, console.main, start_upgrade_worker=upgrading)
        status, response = request('/api/restart', {}, guest=False)
        self.assertEqual(status, 409)
        self.assertIn('local upgrade is in progress', json.loads(response)['error'])

    def test_console_guest_can_control_viewers(self):
        with patch.object(console, 'STATE', self.state), patch.object(console, 'Manager') as manager, \
                patch('sys.argv', ['monitor', '--serve']):
            request = self.handler(console, 8500, console.main)
        for action in ('start', 'stop', 'restart'):
            self.assertEqual(request('/api/action', {'service': 'tasks', 'action': action})[0], 202)
        self.assertEqual(manager.return_value.submit.call_args_list,
                         [call('tasks', action, None, None) for action in ('start', 'stop', 'restart')])
        self.assertEqual(request('/api/preferences', {'show_all': True})[0], 403)
        self.assertEqual(request('/api/action', {'service': 'model_management', 'action': 'start'})[0], 403)
        with patch.object(console.upgrades, 'preview', return_value={'action': 'upgrade'}) as preview, \
                patch.object(console.upgrades, 'submit', return_value={'id': 'request'}) as submit, \
                patch.object(console.upgrades, 'installation_preview', return_value={}) as installation:
            for forwarded in ({'X-LearnDL-Role': 'guest'}, {'X-Forwarded-Proto': 'https'}):
                for path in ('/api/upgrade', '/api/upgrade/installation'):
                    self.assertEqual(request(path, guest=False, extra_headers=forwarded)[0], 403)
                self.assertEqual(request('/api/upgrade', {'id': 'request'},
                                         guest=False, extra_headers=forwarded)[0], 403)
            preview.assert_not_called()
            submit.assert_not_called()
            installation.assert_not_called()
            self.assertEqual(request('/api/upgrade', guest=False)[0], 200)
            self.assertEqual(request('/api/upgrade', {'id': 'request'}, guest=False)[0], 202)
            submit.assert_called_once_with('request')
        manager.return_value.restart_running.return_value = {'active': True}
        targets = [{'id': 'tasks', 'pid': 1, 'created': 1.0}]
        self.assertEqual(request('/api/restart-services', {'targets': targets})[0], 403)
        self.assertEqual(request('/api/archive-preferences', {'desktop_auto_upgrade': True})[0], 403)
        mixed_targets = targets + [{'id': 'model_management', 'pid': 2, 'created': 2.0}]
        self.assertEqual(request('/api/restart-services', {'targets': mixed_targets})[0], 403)
        manager.return_value.restart_running.assert_not_called()
        self.assertEqual(request('/api/restart-services', {'targets': targets}, guest=False)[0], 202)
        manager.return_value.restart_running.assert_called_once_with(targets, affected=False, retry=False)
        self.assertEqual(request('/api/action', {'service': 'model_management', 'action': 'start'}, guest=False)[0], 202)
        manager.return_value.snapshots.side_effect = lambda keys: [{'id': key} for key in keys]
        manager.return_value.restart_status.return_value = None
        guest_services = json.loads(request('/api/services')[1])['services']
        admin_services = json.loads(request('/api/services', guest=False)[1])['services']
        self.assertNotIn('model_management', {row['id'] for row in guest_services})
        self.assertIn('model_management', {row['id'] for row in admin_services})
        self.assertNotIn('research', {row['id'] for row in admin_services})

    def test_full_archive_exit_requires_local_access(self):
        with patch.object(console, 'STATE', self.state), patch.object(console, 'Manager') as manager, \
                patch('sys.argv', ['monitor', '--serve']):
            manager.return_value.snapshots.return_value = [{'id': 'tasks'}, {'id': 'experiments'}]
            manager.return_value.restart_status.return_value = None
            request = self.handler(console, 8500, console.main)

        self.assertEqual(request('/api/action', {'service': 'experiments', 'action': 'exit'})[0], 403)
        manager.return_value.submit.assert_not_called()
        self.assertEqual(request('/api/action', {'service': 'tasks', 'action': 'exit'})[0], 202)
        self.assertEqual(request('/api/action', {'service': 'experiments', 'action': 'exit'}, guest=False)[0], 202)
        self.assertEqual(manager.return_value.submit.call_args_list, [
            call('tasks', 'exit', None, None),
            call('experiments', 'exit', None, None),
        ])
        guest_rows = json.loads(request('/api/services')[1])['services']
        self.assertEqual({row['id']: row['exit_allowed'] for row in guest_rows}, {'tasks': True, 'experiments': False})
        admin_rows = json.loads(request('/api/services', guest=False)[1])['services']
        self.assertTrue(all(row['exit_allowed'] for row in admin_rows))

    def test_guest_can_preview_models_and_mail_but_cannot_manage_them(self):
        with patch.object(library_server, 'Library') as library:
            model = self.handler(library_server, 8507, lambda: library_server.main('model_preview', state=self.state))
            management = self.handler(library_server, 8508, lambda: library_server.main('model_management', state=self.state))
            mail = self.handler(library_server, 8506, lambda: library_server.main('mail_archive', state=self.state))
        catalog = library.return_value
        catalog.model_listing.return_value = [{'name': 'test model'}]
        catalog.listing.return_value = [{'label': 'test mail'}]
        catalog.mail_headers.return_value = {'From': 'fixture@example.com'}
        catalog.open_mail_attachment.return_value = 'test.pdf'
        catalog.manage.return_value = []
        catalog.set_mail_annotation.return_value = {'flagged': True}
        self.assertIn(b'test model', model('/api/models')[1])
        self.assertIn(b'test mail', mail('/api/list')[1])
        self.assertIn(b'fixture@example.com', mail('/api/mail-headers?id=test')[1])
        self.assertEqual(mail('/api/action', {'action': 'open_attachment', 'id': 'test', 'index': 0})[0], 403)
        self.assertEqual(mail('/api/action', {'action': 'folder', 'id': 'test', 'open_locally': True})[0], 403)
        catalog.open_mail_attachment.assert_not_called()
        self.assertEqual(mail('/manage?run=fixture')[0], 302)
        self.assertEqual(model('/preview?model=fixture&build=one')[0], 302)
        self.assertEqual(model('/preview?embedded=1')[0], 302)
        self.assertEqual(model('/manage')[0], 403)
        self.assertEqual(model('/api/model-management')[0], 403)
        self.assertEqual(model('/manage?embedded=1', guest=False)[0], 302)
        with patch.object(library_server, 'open_local') as open_local, \
                patch.object(library_server, 'open_folder') as open_folder:
            for action in ('open_file', 'folder', 'model_folder'):
                self.assertEqual(model('/api/action', {'action': action, 'id': 'test', 'open_locally': True})[0], 403)
            open_local.assert_not_called()
            open_folder.assert_not_called()
            fixture = self.state / 'model' / 'log.md'
            catalog.file.return_value = (fixture, fixture.name, 'text/markdown')
            catalog.model_folder.return_value = fixture.parent
            open_local.return_value = str(fixture)
            open_folder.return_value = str(fixture.parent)
            self.assertEqual(model('/api/action', {'action': 'open_file', 'id': 'test'}, guest=False)[0], 200)
            self.assertEqual(model('/api/action', {'action': 'model_folder', 'id': 'test',
                                                   'open_locally': True}, guest=False)[0], 200)
            open_local.assert_called_once_with(fixture)
            open_folder.assert_called_once_with(fixture.parent)
        with patch('src.ops.model_management.manage', return_value=[]) as manage:
            operation = {'action': 'apply_models', 'operation': 'rename', 'items': [{'id': 'test'}]}
            for action in ('plan_models', 'apply_models', 'history_models', 'undo_models'):
                self.assertEqual(model('/api/action', dict(operation, action=action))[0], 403)
                self.assertEqual(management('/api/action', dict(operation, action=action))[0], 403)
            manage.assert_not_called()
            self.assertEqual(management('/api/action', operation, guest=False)[0], 409)
            manage.assert_not_called()
            for action in ('plan_models', 'apply_models'):
                local_copy = dict(operation, action=action, operation='archive')
                self.assertEqual(management('/api/action', local_copy, guest=False)[0], 409)
                manage.assert_not_called()
        self.assertEqual(mail('/')[0], 302)
        self.assertEqual(mail('/manage')[0], 302)
        self.assertEqual(mail('/manage', guest=False)[0], 302)
        for field in ('hidden', 'flagged'):
            change = {'action': 'set_mail_annotation', 'id': 'test', 'field': field, 'value': True}
            catalog.set_mail_annotation.return_value = {'id': 'test', field: True}
            self.assertEqual(mail('/api/action', change)[0], 200)
            self.assertEqual(model('/api/action', change)[0], 403)
        self.assertEqual(catalog.set_mail_annotation.call_args_list,
                         [call('test', 'hidden', True), call('test', 'flagged', True)])
        actions = ('archive', 'unarchive', 'delete', 'restore', 'purge')
        for action in actions:
            self.assertEqual(mail('/api/action', {'action': action, 'ids': ['test']})[0], 403)
        catalog.manage.assert_not_called()
        for action in actions:
            self.assertEqual(mail('/api/action', {'action': action, 'ids': ['test']}, guest=False)[0], 200)
        self.assertEqual(catalog.manage.call_args_list, [call(action, ['test']) for action in actions])

    def test_guest_can_only_start_a_listed_experiment(self):
        manager = MagicMock()
        manager.state = self.state
        manager.sources.return_value = {'optuna': [{'items': [{'path': '/listed.db'}]}]}
        manager.act.return_value = {'pid': 123}
        with patch.object(experiments, 'Instances', return_value=manager):
            request = self.handler(experiments, 8505, experiments.main)
        start = {'action': 'start', 'kind': 'optuna', 'source': '/listed.db'}
        self.assertEqual(request('/api/action', start)[0], 200)
        self.assertEqual(request('/api/action', dict(start, source='/unlisted.db'))[0], 403)
        stop = {'action': 'stop', 'kind': 'optuna', 'pid': 123, 'created': 1}
        self.assertEqual(request('/api/action', stop)[0], 200)
        self.assertEqual(manager.act.call_args_list, [call(start, guest=True), call(stop, guest=True)])

    def test_project_archive_routes_model_services_by_role(self):
        instances = MagicMock(state=self.state / 'experiments')
        instances.state.mkdir()
        with (patch.object(experiments, 'Instances', return_value=instances),
              patch.object(experiments, 'Manager') as manager, patch.object(experiments, 'STATE', self.state)):
            request = self.handler(experiments, 8505, experiments.main)
        manager.return_value.snapshot.return_value = {'state': 'running'}
        operation = {'action': 'model_service', 'view': 'manage',
                     'operation': 'restart', 'pid': 17, 'created': 2.0}
        self.assertEqual(request('/api/action', operation)[0], 403)
        self.assertEqual(request('/api/model/manage/model-management')[0], 403)
        self.assertEqual(request('/api/model/manage/action', {'action': 'history_models'})[0], 403)
        self.assertEqual(request('/api/model/preview/health')[0], 404)
        manager.return_value.submit.assert_not_called()
        self.assertEqual(request('/api/action', operation, guest=False)[0], 200)
        manager.return_value.submit.assert_called_once_with('model_management', 'restart', 17, 2.0)
        self.assertIn(b'id="model-preview-template"', request('/preview')[1])
        self.assertIn(b'id="storage-template"', request('/storage')[1])
        self.assertEqual(request('/api/storage/status', extra_headers={'Authorization': ''})[0], 403)
        self.assertEqual(request('/api/storage/email', {}, extra_headers={'Authorization': ''})[0], 403)
        self.assertEqual(request('/api/storage/status')[0], 503)
        self.assertEqual(request('/api/model/storage/action', {})[0], 403)
        self.assertIn(b'id="archive-task-template"', request('/tasks?mode=finished')[1])
        self.assertIn(b'id="archive-mail-template"', request('/mail')[1])
        self.assertIn(b'id="archive-settings-template"', request('/settings')[1])
        for action in ('restart', 'restart-services', 'preferences', 'action'):
            self.assertEqual(request('/api/control/' + action, {'action': 'test'})[0], 403)
        with patch.object(experiments, 'registered_request', side_effect=OSError) as proxy:
            self.assertEqual(request('/api/tasks/remote/output?host=fixture')[0], 503)
            args, options = proxy.call_args
            self.assertEqual(args[:2], ('tasks', '/api/remote/output?host=fixture'))
            self.assertTrue(options['guest'])
            self.assertEqual(request('/api/tasks/remote/unknown')[0], 404)

    def test_watchdog_terminal_requires_direct_same_origin_admin(self):
        from src.api.learndl_monitor.archive import remote_install

        instances = MagicMock(state=self.state / 'experiments')
        instances.state.mkdir()
        with (patch.object(experiments, 'Instances', return_value=instances),
              patch.object(experiments, 'STATE', self.state)):
            request = self.handler(experiments, 8505, experiments.main)
        api = '/api/watchdog-authorize'
        pins = {'revision': 'a' * 40, 'digest': 'b' * 64}
        with patch.object(remote_install, 'open_terminal') as launch:
            self.assertEqual(request(api, pins)[0], 403)
            for headers in ({'Authorization': ''}, {'Origin': ''}, {'Origin': 'https://other.test'},
                            {'Host': 'other.test'}, {'Forwarded': 'for=other'}, {'X-Forwarded-Host': 'mobile'}):
                self.assertEqual(request(api, pins, guest=False, extra_headers=headers)[0], 403)
            launch.assert_not_called()
            self.assertEqual(request(api, pins, guest=False)[0], 200)
            launch.assert_called_once_with(pins)
            launch.side_effect = RuntimeError('sensitive internal details')
            status, payload = request(api, pins, guest=False)
            self.assertEqual(status, 409)
            self.assertNotIn(b'sensitive', payload)

    def test_watchdog_pause_requires_local_server_admin_for_changes(self):
        from src.api.learndl_monitor.archive import watchdog_pause
        from src.ops.scheduling.autofix_store import initialize
        from src.proj import MACHINE

        control = self.state.resolve() / 'control'
        root = self.state.resolve() / 'checkout'
        root.mkdir()
        initialize(control, root)
        instances = MagicMock(state=self.state / 'experiments')
        instances.state.mkdir()
        with (patch.object(experiments, 'Instances', return_value=instances),
              patch.object(experiments, 'STATE', self.state)):
            request = self.handler(experiments, 8505, experiments.main)
        api = '/api/watchdog-pause'
        both = {'action': 'pause', 'scope': 'all', 'minutes': 10}
        with (patch.object(watchdog_pause, 'state_dir', return_value=control),
              patch.object(MACHINE, 'platform_server', False)):
            self.assertEqual(json.loads(request(api)[1]), {'server':False})
            self.assertEqual(request(api, both, guest=False)[0], 403)
        marker = control / 'automatic-task-pauses.json'
        with (patch.object(watchdog_pause, 'state_dir', return_value=control),
              patch.object(MACHINE, 'platform_server', True)):
            self.assertFalse(json.loads(request(api)[1])['can_control'])
            self.assertEqual(request(api, both)[0], 403)
            for headers in ({'Origin':'https://other.test'}, {'Authorization':'Bearer invalid'}):
                self.assertEqual(request(api, both, guest=False, extra_headers=headers)[0], 403)
            for invalid in (dict(both, minutes=True), dict(both, minutes=241), dict(both, scope='other')):
                self.assertEqual(request(api, invalid, guest=False)[0], 409)
            self.assertFalse(marker.exists())
            self.assertEqual(request(api, dict(both, scope='business', minutes=60), guest=False)[0], 200)
            before = json.loads(marker.read_text())
            status, response = request(api, both, guest=False)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(response)['business'], before['business'])
            self.assertEqual(request(api, {'action':'resume','scope':'system'}, guest=False)[0], 200)
            self.assertEqual(json.loads(marker.read_text()), before)

    def test_remote_inspection_uses_admin_route_only(self):
        from src.api.pkgs import RemoteAPI

        instances = MagicMock(state=self.state / 'experiments')
        instances.state.mkdir()
        instances.discover.return_value = []
        with (patch.object(experiments, 'Instances', return_value=instances),
              patch.object(experiments, 'Manager'), patch.object(experiments, 'STATE', self.state)):
            request = self.handler(experiments, 8505, experiments.main)
        with (patch.object(RemoteAPI, 'submit', return_value={'status': 'pending'}) as submit,
              patch.object(RemoteAPI, 'status', return_value=None) as status):
            self.assertEqual(request('/api/remote-inspect', {'host': 'server'})[0], 403)
            submit.assert_not_called()
            self.assertEqual(request('/api/remote-inspect', {'host': 'server', 'operation': 'other'}, guest=False)[0], 409)
            submit.assert_not_called()
            self.assertEqual(request('/api/remote-inspect', {'host': 'server'}, guest=False)[0], 200)
            submit.assert_called_once_with('host.inspect', expected_host='server')
            identity = '1' * 32
            self.assertEqual(request('/api/remote-inspect', {'host': 'server', 'request_id': identity}, guest=False)[0], 200)
            status.assert_called_once_with(identity, expected_host='server')

    def test_archive_resource_totals_use_visible_services(self):
        from src.api.learndl_monitor.archive.resources import ServiceUsage
        from src.shared.resource.host import ResourceSnapshot

        instances = MagicMock(state=self.state / 'experiments')
        instances.state.mkdir()
        instances.discover.return_value = []
        with (patch.object(experiments, 'Instances', return_value=instances),
              patch.object(experiments, 'Manager') as manager, patch.object(experiments, 'STATE', self.state)):
            request = self.handler(experiments, 8505, experiments.main)
        service_names = ('experiments', 'tasks', 'model_management')
        rows = [ServiceUsage(service, pid, 1., 0., 10, 1, 1)
                for pid, service in enumerate(service_names, start=1)]
        manager.return_value.snapshots.return_value = []
        with (patch.object(experiments, 'sample_resources',
                           return_value=ResourceSnapshot(1., (40, 100, 40), 8., None, (), ())),
              patch.object(experiments, 'sample_service_usage', return_value=rows)):
            self.assertEqual(request('/api/resources', extra_headers={'Authorization': ''})[0], 403)
            admin = json.loads(request('/api/resources', guest=False)[1])
            guest = json.loads(request('/api/resources')[1])
        self.assertEqual(admin['host']['memory'], [40, 100, 40])
        self.assertEqual([row['service'] for row in admin['services']], list(service_names))
        self.assertEqual([row['service'] for row in guest['services']], ['experiments', 'tasks'])

    def test_controller_returns_last_restart_decision_for_visible_workers_only(self):
        rows = {key: dict(pid=pid, created=1, reason='busy') for key, pid in [('tasks', 11), ('model_management', 12)]}
        with (patch.object(console, 'STATE', self.state), patch('sys.argv', ['monitor', '--serve']),
              patch.object(console, 'start_auto_restart') as start):
            start.return_value.status = {'reason': 'checking', 'workers': rows}
            request = self.handler(console, 8500, console.main)
        self.assertEqual(request('/api/auto-restart', extra_headers={'Authorization': ''})[0], 403)
        self.assertEqual(json.loads(request('/api/auto-restart', guest=False)[1])['workers'], rows)
        self.assertEqual(list(json.loads(request('/api/auto-restart')[1])['workers']), ['tasks'])

    def test_restart_reasons_match_process_identity_and_keep_dashboards_manual(self):
        changes = [
            dict(id='tasks', name=('任务中心', 'Tasks'), pid=11, created=1),
            dict(id='experiments', name=('项目控制台', 'Console'), pid=12, created=2),
            dict(kind='optuna', name=('Optuna', 'Optuna'), pid=13, created=3),
        ]
        response = {'reason': 'settling', 'workers': {
            'tasks': dict(pid=11, created=1, reason='busy'),
            'experiments': dict(pid=12, created=1, reason='failed'),
        }}
        with patch.object(experiments, 'registered_request', return_value=BytesIO(json.dumps(response).encode())):
            fields = experiments._restart_fields(changes, self.state, False)
        self.assertEqual([field.label[1] for field in fields], [
            'Automatic restart · Tasks', 'Automatic restart · Console', 'Automatic restart · Optuna'])
        self.assertEqual([field.value for field in fields],
                         [experiments._RESTART_REASONS[key] for key in ('busy', 'settling', 'manual')])
        response['workers']['experiments']['created'] = 2
        with patch.object(experiments, 'registered_request', return_value=BytesIO(json.dumps(response).encode())):
            _, failure, _ = experiments._restart_fields(changes, self.state, False)
        self.assertEqual(failure.payload()['failure_targets'], [{'id': 'experiments', 'pid': 12, 'created': 2}])
        with patch.object(experiments, 'registered_request', side_effect=OSError):
            fallback, = experiments._restart_fields(changes[:2], self.state, False)
        self.assertEqual(fallback.value, experiments._RESTART_REASONS['unavailable'])

    def test_archive_groups_changed_workers_and_shell_in_one_warning(self):
        instances = MagicMock(state=self.state / 'experiments')
        instances.state.mkdir()
        instances.discover.return_value = []
        with (patch.object(experiments, 'Instances', return_value=instances),
              patch.object(experiments, 'Manager') as manager, patch.object(experiments, 'STATE', self.state)):
            request = self.handler(experiments, 8505, experiments.main)
        manager.return_value.snapshots.return_value = [
            {'id': key, 'state': 'running', 'zh': key, 'en': key, 'created': 1.0, 'pid': pid}
            for key, pid in [('tasks', 11), ('mail_archive', 12)]
        ]
        with (patch.object(experiments, 'warning_response', return_value=({'warnings': []}, 200)),
              patch('src.api.learndl_monitor.archive.remote_install.installation_warning', return_value=None),
              patch.object(experiments, 'registered_request',
                           side_effect=lambda *a, **kw: BytesIO(b'{"reason":"dirty","workers":{}}')),
              patch.object(experiments, 'project_code', return_value=['archive.py']),
              patch.object(experiments, 'service_code_changes', side_effect=lambda key, **_: [key + '.py'])):
            admin = json.loads(request('/api/warnings', guest=False)[1])['warnings']
            guest = json.loads(request('/api/warnings')[1])['warnings']
        self.assertEqual([notice['id'] for notice in admin], ['reload-services'])
        self.assertEqual(len(admin[0]['fields']), 4)
        field = admin[0]['fields'][-1]
        self.assertEqual(field['label'], ['自动重启', 'Automatic restart'])
        self.assertIn('未跟踪', field['value'][0])
        self.assertIn('30 seconds', field['value'][1])
        self.assertEqual(len(admin[0]['solutions']), 1)
        targets = admin[0]['solutions'][0]['target']['targets']
        self.assertEqual({item['id'] for item in targets}, {'experiments', 'tasks', 'mail_archive'})
        self.assertEqual(guest[0]['solutions'], [])

    def test_mobile_gateway_keeps_tensorboard_endpoint_checks_for_experiment_urls(self):
        host = 'mac.example.ts.net'
        config = mobile_access.apache_config(host, ['100.0.0.1'], {6006: (6006, 'tensorboard')}, {6006})
        read, query = re.findall(r'%\{REQUEST_URI\} =~ m#\^(.*?)\$#', config)
        for prefix in ('/p6006/', '/p6006/experiment/defaultExperimentId/'):
            for path in ('data/runs', 'data/plugin/timeseries/tags'):
                self.assertIsNotNone(re.fullmatch(read, prefix + path))
            for path in ('data/plugin/timeseries/timeSeries', 'data/plugin/hparams/experiment'):
                self.assertIsNotNone(re.fullmatch(query, prefix + path))
            self.assertIsNone(re.fullmatch(query, prefix + 'data/runs'))
            self.assertIsNone(re.fullmatch(query, prefix + 'data/plugin/projector/write'))
        self.assertIn('frame-ancestors https://mac.example.ts.net:8505', config)
