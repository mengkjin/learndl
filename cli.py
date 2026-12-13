#!/usr/bin/env python3
"""Open the checkout's terminal menu in a separate workspace."""
from __future__ import annotations

import os
import shlex
import subprocess

from src.shared.project_root import checkout_python, find_project_root


def main() -> None:
    from src.proj.util.shell import Shell

    root = find_project_root(__file__)
    argv = [checkout_python(root), '-m', 'src.automation.launcher', 'cli']
    command = subprocess.list2cmdline(argv) if os.name == 'nt' else shlex.join(argv)
    Shell.open(command, cwd=str(root), done_action='pause', title='DirectCall',
               as_from_workspace='DirectCall', new_on='tab')


if __name__ == '__main__':
    main()
