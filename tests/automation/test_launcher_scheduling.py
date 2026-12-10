"""The management entry must never implicitly install schedules."""
from __future__ import annotations

__all__ = [
    'SchedulingMenuTest',
]
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, call, patch

from src.api.calls.app import ManageTaskSchedules, WatchdogManager
from src.api.calls.launcher import DirectCallHub, _TOP_LEVEL_LABELS
from src.api.calls.source_code import GitClearPull
from src.api.util.direct_call import ProcessReload
from src.proj.util.cli.ask import AskFlag


class SchedulingMenuTest(unittest.TestCase):
    def test_menu_order_and_installation_actions(self):
        for label, action in [('Preview Changes', 'plan'), ('Manual Install / Update', 'apply'),
                              ('Deferred Install / Update', 'defer'), ('Pending Installation Status', 'pending'),
                              ('Cancel Pending Installation', 'cancel'),
                              ('View Installation Status', 'status'), ('Roll Back Last Installation', 'rollback')]:
            with self.subTest(action=action), \
                 patch('src.proj.util.cli.AskFor.Options',
                       side_effect=[AskFlag('valid').set_result([label]), AskFlag('exit')]) as prompt, \
                 patch('src.api.calls.app.ManageTaskSchedules') as schedules:
                WatchdogManager().run()
                self.assertEqual(prompt.call_args.args[0][:3],
                                 ['Deferred Install / Update', 'Pause Business Tasks', 'Pause System Updates'])
                schedules.assert_called_once_with(action=action)
                schedules.return_value.run.assert_called_once_with()

    def test_pause_submenu_runs_only_explicit_valid_choices(self):
        choices = ['Pause Business Tasks'] + ['Pause for 10 minutes', 'Pause for 60 minutes'] + ['Pause for longer'] * 8
        choices.append('Manual Resume')
        selections = [AskFlag('valid').set_result([choice]) for choice in choices] + [AskFlag('exit')] * 2
        values = [AskFlag('valid').set_result([value])
                  for value in ('240', '241', '0', '-1', '2.5', '', 'text')] + [AskFlag('exit')]
        with (TemporaryDirectory() as directory,
              patch('src.automation.scheduling.autofix_store.state_dir', return_value=Path(directory)),
              patch('src.proj.util.cli.AskFor.Options', side_effect=selections) as menu,
              patch('src.proj.util.cli.AskFor.String', side_effect=values),
              patch('src.proj.log.Logger.error') as error,
              patch('src.api.calls.app.ManageTaskSchedules') as schedules):
            WatchdogManager().run()
        self.assertEqual(menu.call_args_list[1].args[0],
                         ['Pause for 10 minutes', 'Pause for 60 minutes', 'Pause for longer', 'Manual Resume'])
        self.assertEqual([invocation for invocation in schedules.call_args_list
                          if invocation.kwargs['action'] != 'task-pause-status'],
                         [call(action='pause-tasks', minutes=10, scope='business'),
                          call(action='pause-tasks', minutes=60, scope='business'),
                          call(action='pause-tasks', minutes=240, scope='business'),
                          call(action='resume-tasks', scope='business')])
        self.assertEqual(error.call_count, 6)

    def test_system_pause_menu_controls_only_system_scope(self):
        choices = ['Pause System Updates', 'Pause for 10 minutes', 'Manual Resume']
        selections = [AskFlag('valid').set_result([choice]) for choice in choices] + [AskFlag('exit')] * 2
        with (TemporaryDirectory() as directory,
              patch('src.automation.scheduling.autofix_store.state_dir', return_value=Path(directory)),
              patch('src.proj.util.cli.AskFor.Options', side_effect=selections),
              patch('src.api.calls.app.ManageTaskSchedules') as schedules):
            WatchdogManager().run()
        self.assertEqual([invocation for invocation in schedules.call_args_list
                          if invocation.kwargs['action'] != 'task-pause-status'],
                         [call(action='pause-tasks', minutes=10, scope='system'),
                          call(action='resume-tasks', scope='system')])

    def test_pausing_without_local_watchdog_returns_to_manager(self):
        selections = [AskFlag('valid').set_result(['Pause Business Tasks']), AskFlag('exit')]
        with (TemporaryDirectory() as directory,
              patch('src.automation.scheduling.autofix_store.state_dir', return_value=Path(directory) / 'missing'),
              patch('src.proj.util.cli.AskFor.Options', side_effect=selections) as menu,
              patch('src.proj.log.Logger.note') as notice,
              patch('src.api.calls.app.ManageTaskSchedules') as schedules):
            WatchdogManager().run()
        self.assertEqual([invocation.kwargs['title'] for invocation in menu.call_args_list],
                         ['Watchdog Manager', 'Watchdog Manager'])
        schedules.assert_not_called()
        self.assertIn('host where Watchdog is installed', notice.call_args.args[0])

    def test_git_pull_restarts_only_after_success(self):
        hub = DirectCallHub()
        with patch.object(DirectCallHub, '_pick_direct_call', return_value=GitClearPull):
            with patch.object(GitClearPull, 'run') as pull:
                with self.assertRaises(ProcessReload):
                    hub._dispatch_top_level('Non-Research Operations')
                pull.assert_called_once_with()
            with (patch.object(GitClearPull, 'run', side_effect=AssertionError('pull failed')),
                  patch('src.proj.log.Logger.error') as error):
                hub._dispatch_top_level('Non-Research Operations')
                error.assert_called_once_with('Git Pull failed: pull failed')

    def test_operations_are_grouped_in_non_research_menu(self):
        labels = [label for label, _, _ in DirectCallHub._source_code_entries()]
        self.assertEqual(labels, [
            'Git Pull', 'Watchdog Manager', 'Training Scheduler Mode', 'Test Code', 'Project AutoFix',
            'Check Code Issues', 'Preview Project File',
        ])
        self.assertEqual(_TOP_LEVEL_LABELS, (
            'Project Upgrade', 'Learndl Monitor', 'Run Pipeline Script',
            'Train Schedule Model', 'Non-Research Operations', 'Research Operations',
        ))
        with (patch.object(DirectCallHub, '_pick_direct_call', return_value=WatchdogManager),
              patch('src.proj.util.cli.AskFor.Options') as prompt,
              patch('src.proj.util.shell.Shell.open') as window):
            DirectCallHub()._dispatch_top_level('Non-Research Operations')
            prompt.assert_not_called()
            window.assert_called_once()
            self.assertEqual(window.call_args.kwargs['new_on'], 'pane')
            self.assertIsNone(window.call_args.kwargs['as_from_workspace'])
            self.assertEqual(window.call_args.kwargs['title'], 'WatchdogManager')
            self.assertIn('WatchdogManager', window.call_args.args[0][-1])

    def test_project_upgrade_closes_on_success_and_propagates_failure(self):
        with patch.object(ManageTaskSchedules, 'spawn_in_pane') as launch:
            DirectCallHub()._dispatch_top_level('Project Upgrade')
        launch.assert_called_once_with(action='upgrade', done_action='pause_on_error')
        with patch('src.api.calls.app.subprocess.run', return_value=MagicMock(returncode=0)) as execute:
            ManageTaskSchedules(action='upgrade').run()
        self.assertEqual(execute.call_args.args[0][-1], 'upgrade')
        with patch('src.api.calls.app.subprocess.run', return_value=MagicMock(returncode=7)):
            with self.assertRaises(SystemExit) as error:
                ManageTaskSchedules(action='upgrade').run()
        self.assertEqual(error.exception.code, 7)

    def test_remote_upgrade_keeps_ssh_errors_visible(self):
        with (patch('src.api.calls.launcher.MACHINE.machine_main_path', return_value=Path('/server/learndl')),
              patch('src.proj.util.shell.Shell.open') as window):
            DirectCallHub()._dispatch_top_level('Project Upgrade (Remote)')
        self.assertEqual(window.call_args.args[0][:3], ['ssh', '-t', 'mengkjin-server'])
        self.assertEqual(window.call_args.kwargs['done_action'], 'pause_on_error')

    def test_hub_reloads_before_dispatching_selection_after_head_changes(self):
        loop = MagicMock()
        with (
            patch('src.proj.util.cli.AskFor.LoopTillExit', return_value=iter([loop, loop])),
            patch('src.proj.util.cli.AskFor.Options', side_effect=[
                AskFlag('valid').set_result(['Project Upgrade']),
                AskFlag('valid').set_result(['Run Pipeline Script']),
            ]),
            patch('src.automation.cli_recovery.menu_idle', return_value=True),
            patch('src.proj.util.cli.session.git_head', side_effect=['old', 'old', 'new']),
            patch.object(DirectCallHub, '_dispatch_top_level') as dispatch,
        ):
            with self.assertRaisesRegex(ProcessReload, 'git HEAD changed'):
                DirectCallHub().run()
        dispatch.assert_called_once_with('Project Upgrade')

    def test_pause_duration_reaches_installer(self):
        with patch('src.api.calls.app.subprocess.run', return_value=MagicMock(returncode=0)) as execute:
            ManageTaskSchedules(action='pause-tasks', minutes=60, scope='system').run()
        self.assertEqual(execute.call_args.args[0][-5:], ['pause-tasks', '--minutes', '60', '--scope', 'system'])

    def test_installer_pause_duration_defaults_and_overrides(self):
        from src.automation.scheduling import installer, task_pause

        for options, minutes, scope in [([], 10, 'all'), (['--minutes', '240', '--scope', 'business'], 240, 'business')]:
            with (self.subTest(options=options),
                  patch('sys.argv', ['installer', 'pause-tasks', *options]),
                  patch.object(task_pause, 'control', return_value='PAUSED') as control,
                  patch('src.proj.log.Logger.stdout')):
                self.assertEqual(installer.main(), 0)
                control.assert_called_once_with('pause-tasks', minutes=minutes, scope=scope)

    def test_direct_call_defaults_to_read_only_preview(self):
        with patch('src.api.calls.app.subprocess.run', return_value=MagicMock(returncode=0)) as execute:
            ManageTaskSchedules().run()
        self.assertEqual(execute.call_args.args[0][-2:], ['plan', '--diff'])


if __name__ == '__main__':
    unittest.main()
