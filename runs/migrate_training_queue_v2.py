"""Perform the explicit drained queue/ticket v1 to v2 transition from the old checkout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import socket
import subprocess
import sys

import portalocker

from src.automation.console import logger
from src.automation.paths import ROOT
from src.automation.scheduling import channels, install_request, priority, training_scheduler
from src.automation.scheduling.autofix_store import Store, state_dir
from src.automation.scheduling.config import runtime_dir
from src.automation.scheduling.git_update import training_blocker
from src.automation.scheduling.idle_worklist import queue_lock
from src.automation.scheduling.maintenance_gate import permit
from src.automation.version_patch import code_lease


def git(*args: str) -> str:
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def main(target: str) -> int:
    if sys.platform != 'linux' or Path.cwd().resolve() != ROOT.resolve():
        raise ValueError('Run from the server checkout as the service user')
    if not re.fullmatch('[0-9a-f]{40}', target) or git('rev-parse', '@{u}') != target:
        raise ValueError('Fetch the reviewed upstream revision before migration')
    contracts = 'configs/automation/process_contracts.json'
    before = dict(leases=1, ledger=1, queue=1, resume_ticket=1)
    directory = runtime_dir()
    with portalocker.Lock(str(directory / 'git-worker.lock'), timeout=0):
        with permit(exclusive=True, blocking=False, task_class='git'), code_lease(directory):
            if install_request.reconcile().get('phase') in install_request.ACTIVE:
                raise RuntimeError('Installation already active')
            if priority.enabled() and (reason := channels.checkout_blocker(Store(state_dir()), 'manual', unverified_only=True)):
                raise RuntimeError(reason)
            with queue_lock():
                state = training_scheduler.status()
                if (state['mode'] != state['target'] or state['requests'] or state.get('promotion')
                        or state.get('continuations') or state.get('queued_automatic')):
                    raise RuntimeError('Training admission, queue or continuations have not drained')
                if reason := training_blocker():
                    raise RuntimeError(reason)
                if git('status', '--porcelain') or git('rev-parse', '@{u}') != target:
                    raise ValueError('Checkout changed or upstream advanced')
                if (json.loads(git('show', 'HEAD:' + contracts)) != before or
                        json.loads(git('show', target + ':' + contracts)) != before | dict(queue=2, resume_ticket=2)):
                    raise ValueError('This migration supports only queue and ticket v1 to v2')
                subprocess.run(['git', 'merge', '--ff-only', target], cwd=ROOT, check=True)
                if git('rev-parse', 'HEAD') != target:
                    raise RuntimeError('Unexpected checkout after fast-forward')
        logger.info('Queue/ticket migration completed at %s. Checking version patches and installed resources.', target)
        return subprocess.run([sys.executable, '-m', 'src.automation.scheduling.installer', 'defer',
                               '--host', socket.gethostname().split('.')[0], '--approved-head', target]).returncode


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target')
    raise SystemExit(main(parser.parse_args().target))
