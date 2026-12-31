"""Verify native Watchdog authorization without opening Terminal or connecting to a server."""
from __future__ import annotations

import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.ops.remote_operations import terminal

__all__ = []

_HEAD = 'a' * 40
_DIGEST = 'b' * 64


@unittest.skipUnless(os.name == 'posix', 'POSIX file permissions and locking')
class WatchdogTerminalTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.checkout = Path("/srv/server's repo; $(echo invalid)")
        self.machine = SimpleNamespace(name=terminal.UPGRADE_CLIENT, machine_main_path=Mock(return_value=self.checkout))
        paths = SimpleNamespace(main=self.root, runs=self.root / 'runs', runtime=self.root)
        project = SimpleNamespace(MACHINE=self.machine, PATH=paths)
        self.enterContext(patch.dict(sys.modules, {'src.proj': project}))
        self.enterContext(patch.object(sys, 'platform', 'darwin'))
        self.open = self.enterContext(patch.object(subprocess, 'run'))

    def test_only_fixed_interactive_ssh_command_in_private_script(self):
        terminal.launch_install_terminal(_HEAD, _DIGEST)
        self.machine.machine_main_path.assert_called_once_with(terminal.UPGRADE_HOST)
        call = self.open.call_args
        argv = call.args[0]
        self.assertEqual(argv[:3], ['/usr/bin/open', '-a', '/System/Applications/Utilities/Terminal.app'])
        self.assertEqual(len(argv), 4)
        for stream in ('stdin', 'stdout', 'stderr'):
            self.assertEqual(call.kwargs[stream], subprocess.DEVNULL)
        script = Path(argv[3])
        self.assertEqual(script.suffix, '.command')
        for target in (script, script.parent):
            self.assertEqual(target.stat().st_mode & 0o777, 0o700)
        source = script.read_text()
        command = next(line for line in source.splitlines() if line.startswith('SSH_ASKPASS_REQUIRE=never '))
        self.assertLess(source.index('/bin/rm "$0"'), source.index(command))
        words = shlex.split(command)
        self.assertEqual(words[1:-2], ['/usr/bin/ssh', '-t', '-a', '-x', '-S', 'none', '-oStrictHostKeyChecking=yes',
                                       '-oClearAllForwardings=yes', '-oPermitLocalCommand=no', '-oEscapeChar=none'])
        self.assertEqual(words[-2], terminal.UPGRADE_HOST)
        self.assertEqual(shlex.split(words[-1]), ['cd', str(self.checkout), '&&', 'bash', 'runs/install_schedules.sh',
                                                 'authorize-install', '--expected-head', _HEAD, '--expected-digest', _DIGEST])
        self.assertNotIn('sudo', source)
        self.assertNotIn('read ', source)
        self.assertNotIn('osascript', source)

    def test_requires_registered_mac_and_safe_inputs(self):
        with patch.object(sys, 'platform', 'linux'), self.assertRaises(RuntimeError):
            terminal.launch_install_terminal(_HEAD, _DIGEST)
        with patch.object(self.machine, 'name', 'other'), self.assertRaises(ValueError):
            terminal.launch_install_terminal(_HEAD, _DIGEST)
        for head, digest in [(_HEAD + ';', _DIGEST), (_HEAD, _DIGEST + '\n'), ('a', _DIGEST)]:
            with self.assertRaises(ValueError):
                terminal.launch_install_terminal(head, digest)
        for path in [Path('relative'), Path('/server/\ncontrol')]:
            self.machine.machine_main_path.return_value = path
            with self.assertRaises(ValueError):
                terminal.launch_install_terminal(_HEAD, _DIGEST)
        self.open.assert_not_called()

    def test_launch_failures_remove_script(self):
        self.open.side_effect = subprocess.TimeoutExpired('open', 10)
        with self.assertRaisesRegex(RuntimeError, 'Could not open'):
            terminal.launch_install_terminal(_HEAD, _DIGEST)
        self.assertFalse(list(self.root.rglob('*.command')))

    def test_refuse_duplicate_launch_and_recover_abandoned_script(self):
        terminal.launch_install_terminal(_HEAD, _DIGEST)
        pending = Path(self.open.call_args.args[0][-1])
        with self.assertRaisesRegex(RuntimeError, 'already opening'):
            terminal.launch_install_terminal(_HEAD, _DIGEST)
        self.open.assert_called_once()
        os.utime(pending, (1, 1))
        terminal.launch_install_terminal(_HEAD, _DIGEST)
        self.assertFalse(pending.exists())
        self.assertEqual(self.open.call_count, 2)

    def test_session_lock_and_private_directory(self):
        import fcntl

        directory = self.root / 'watchdog-terminal'
        directory.mkdir()
        directory.chmod(0o755)
        with self.assertRaisesRegex(ValueError, 'private'):
            terminal.launch_install_terminal(_HEAD, _DIGEST)
        directory.chmod(0o700)
        with (directory / 'launch.lock').open('a') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError, 'already open'):
                terminal.launch_install_terminal(_HEAD, _DIGEST)
        self.open.assert_not_called()

    @unittest.skipUnless(sys.platform == 'darwin', 'macOS lockf utility')
    def test_native_script_takes_lock_and_removes_itself_before_fake_session(self):
        directory = self.root / 'watchdog-terminal'
        script = terminal._prepare(directory, '/bin/echo ready && /bin/sleep 1')
        with subprocess.Popen(['/bin/sh', str(script)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as child:
            assert child.stdout is not None
            self.assertEqual(child.stdout.readline(), b'ready\n')
            self.assertFalse(script.exists())
            with self.assertRaisesRegex(RuntimeError, 'already open'):
                terminal.launch_install_terminal(_HEAD, _DIGEST)
            self.open.assert_not_called()
            self.assertEqual(child.wait(timeout=5), 0)
        self.assertTrue(terminal._prepare(directory, '/usr/bin/true').exists())
