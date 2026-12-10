"""
Direct calls related to application operations of this project.
"""
from __future__ import annotations
import os
import psutil
import subprocess
import sys

from src.proj import MACHINE
from src.api.util.direct_call import DirectCall

__all__ = ['LaunchLearndlMonitor', 'LaunchApp', 'LaunchTaskMonitor', 'ManageTaskSchedules',
           'WatchdogManager', 'ManageTrainingScheduler', 'KillAndRebootApp']

class LaunchLearndlMonitor(DirectCall):
    """Open the background console, optionally reloading its two web processes."""

    category = 'App'

    def run(self) -> None:
        from src.proj import PATH, Logger

        command = [sys.executable, '-m', 'src.api.learndl_monitor']
        if self.kwargs.get('restart'):
            command.append('--restart')
        try:
            subprocess.run(command, cwd=PATH.main, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            Logger.error(f'Learndl Monitor could not be opened: {exc}')


class LaunchApp(DirectCall):
    """Launch the streamlit app."""
    category = 'App'
    def run(self) -> None:
        from src.proj.util.shell import Shell
        cmd = 'uv run --frozen streamlit run src/api/interactive/launch.py'
        kwargs = {
            'done_action': 'pause',
            'title': 'Streamlit Server',
            'as_from_workspace': 'Streamlit Server',
        }
        if not MACHINE.is_macos:
            kwargs['new_on'] = 'tab'
        Shell.open(cmd , cwd=os.getcwd(), **kwargs)

class LaunchTaskMonitor(DirectCall):
    """Launch the native Task Center with confirmed operator actions."""
    category = 'App'
    def run(self) -> None:
        from src.proj.util.shell import Shell
        cmd = 'uv run --frozen python -m src.api.task_monitor.launch --open'
        kwargs = {
            'done_action': 'pause',
            'title': 'Learndl Monitor',
            'new_on': 'tab',
        }
        Shell.open(cmd , cwd=os.getcwd(), **kwargs)

class ManageTaskSchedules(DirectCall):
    """Preview, inspect, apply or roll back the unified watchdog/schedule installation."""

    category = 'App'

    def run(self) -> None:
        from src.proj import PATH, Logger

        action = self.kwargs.get('action', 'plan')
        if action not in {'plan', 'status', 'apply', 'defer', 'force', 'pending', 'cancel', 'rollback', 'upgrade',
                          'pause-tasks', 'resume-tasks', 'task-pause-status'}:
            raise ValueError(f'Unknown scheduling operation: {action}')
        command = ['bash', str(PATH.runs / 'install_schedules.sh'), action]
        if action == 'plan':
            command.append('--diff')
        if action == 'pause-tasks' and 'minutes' in self.kwargs:
            command.extend(['--minutes', str(self.kwargs['minutes'])])
        if action in {'pause-tasks', 'resume-tasks', 'task-pause-status'} and 'scope' in self.kwargs:
            command.extend(['--scope', self.kwargs['scope']])
        # Inherit the terminal for sudo prompts and installer output.
        result = subprocess.run(command, cwd=PATH.main, check=False)
        if result.returncode:
            Logger.error(f'Scheduling operation [{action}] exited with code {result.returncode}; see output above.')
            if action == 'upgrade':
                raise SystemExit(result.returncode)


class WatchdogManager(DirectCall):
    """Manage Watchdog installation and pause automatic task starts."""

    category = 'App'
    pane_workspace = None

    def run(self) -> None:
        from src.proj.util.cli import AskFor

        actions = {
            'Deferred Install / Update': 'defer',
            'Pause Business Tasks': 'business',
            'Pause System Updates': 'system',
            'Preview Changes': 'plan',
            'View Installation Status': 'status',
            'Manual Install / Update': 'apply',
            'Pending Installation Status': 'pending',
            'Cancel Pending Installation': 'cancel',
            'Roll Back Last Installation': 'rollback',
        }
        help_by_action = {
            'Deferred Install / Update': 'Install now when idle or queue a request valid for 24 hours.',
            'Pause Business Tasks': 'Pause scheduled data, training, continuous maintenance, and Baidu backup.',
            'Pause System Updates': 'Pause automatic Git updates, version patches, and Autofix.',
            'Preview Changes': 'Show pending Watchdog installation changes.',
            'View Installation Status': 'Inspect installed schedules and timer status.',
            'Manual Install / Update': 'Preview, confirm and authenticate. The installer exits if busy.',
            'Pending Installation Status': 'Show background installation status and reason.',
            'Cancel Pending Installation': 'Cancel a waiting installation request.',
            'Roll Back Last Installation': 'Restore the previous installation.',
        }
        while True:
            selection = AskFor.Options(list(actions), confirm=False, use_checkbox=True, title='Watchdog Manager',
                                       help_description='Installation manages schedules and may request sudo.',
                                       option_help=help_by_action)
            if not selection.valid or selection.result not in actions:
                return
            action = actions[selection.result]
            if action in {'business', 'system'}:
                self._pausing(action, selection.result)
            else:
                ManageTaskSchedules(action=action).run()

    def _pausing(self, scope: str, title: str) -> None:
        from src.automation.scheduling.autofix_store import state_dir
        from src.automation.scheduling.task_pause import MAX_MINUTES
        from src.proj.log import Logger
        from src.proj.util.cli import AskFor

        if not state_dir().is_dir():
            Logger.note('Pausing is available on the host where Watchdog is installed. '
                        'This checkout has no local Watchdog control state.')
            return

        presets = {'Pause for 10 minutes': 10, 'Pause for 60 minutes': 60}
        while True:
            ManageTaskSchedules(action='task-pause-status', scope=scope).run()
            selection = AskFor.Options([*presets, 'Pause for longer', 'Manual Resume'],
                                       confirm=False, use_checkbox=True, title=title)
            if not selection.valid or selection.result is None:
                return
            choice = selection.result
            if choice == 'Manual Resume':
                ManageTaskSchedules(action='resume-tasks', scope=scope).run()
                continue
            if choice == 'Pause for longer':
                value = AskFor.String(title=f'Pause duration in minutes (1 to {MAX_MINUTES})')
                if not value.valid or value.result is None:
                    continue
                try:
                    minutes = int(value.result)
                except ValueError:
                    Logger.error(f'Pause duration must be an integer from 1 to {MAX_MINUTES} minutes.')
                    continue
            else:
                minutes = presets[choice]
            if not 1 <= minutes <= MAX_MINUTES:
                Logger.error(f'Pause duration must be an integer from 1 to {MAX_MINUTES} minutes.')
                continue
            ManageTaskSchedules(action='pause-tasks', minutes=minutes, scope=scope).run()


class ManageTrainingScheduler(DirectCall):
    """Inspect or change this host's training admission policy."""

    category = 'App'

    def run(self) -> None:
        from src.automation.scheduling.training_scheduler import available, main
        from src.proj import Logger
        from src.proj.util.cli import AskFor

        if not available():
            Logger.error('Training scheduler modes require installed Watchdog training maintenance on Linux.')
            return
        choices = {
            'View Training Scheduler Status': ['status'],
            'Plan 1 (legacy)': ['mode', 'legacy'],
            'Observe Plan 2 (observe)': ['mode', 'observe'],
            'Trial Plan 2 (unified)': ['mode', 'unified'],
        }
        selection = AskFor.Options(list(choices), confirm=False, multiple=False, use_checkbox=True,
                                   title='Training Scheduler Mode',
                                   help_description='Mode changes take effect after active training releases admission.')
        if selection.valid and selection.result in choices:
            main(choices[selection.result])


class KillAndRebootApp(DirectCall):
    """Kill the streamlit app and reboot it."""
    category = 'App'
    def __init__(self , running_pid : int | None = None , **kwargs):
        self.kwargs = kwargs | {'running_pid': running_pid}
    @property
    def running_pid(self) -> int | None:
        return self.kwargs['running_pid']
    @classmethod
    def get_description(cls , running_pid : int | None = None , **kwargs) -> str:
        if running_pid is None:
            return f'Launch the streamlit app again. '
        return f'Kill the streamlit app (running pid: {running_pid}) and reboot it. '
    
    def run(self) -> None:
        if self.running_pid is None:
            to_kill = []
        else:
            current_process = psutil.Process(self.running_pid)
            children = current_process.children(recursive=True) 
            to_kill = [current_process] + children
        
        for proc in to_kill:
            try:
                proc.terminate()
            except psutil.NoSuchProcess:
                pass
        gone, alive = psutil.wait_procs(to_kill, timeout=3)
        for proc in alive:
            proc.kill()
        LaunchApp.go()
