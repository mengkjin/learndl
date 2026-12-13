"""Stable entry points to the existing model ticket and project upgrade workflows."""
from __future__ import annotations

from pathlib import Path
import re
from shlex import join
from typing import TYPE_CHECKING, Literal, TypedDict

if TYPE_CHECKING:
    from src.automation.artifact_exchange.core import Config
    from src.res.model.workflow.model_management.tickets import TicketStore

__all__ = ['ManagedOperation', 'managed_operations', 'model_tickets',
           'project_upgrade_command', 'interactive_upgrade_command', 'UPGRADE_HOST', 'UPGRADE_CLIENT']

UPGRADE_HOST = 'mengkjin-server'
UPGRADE_CLIENT = 'Mathews-Mac'


class ManagedOperation(TypedDict):
    operation: str
    channel: Literal['ssh-or-ticket', 'model-ticket', 'interactive-ssh', 'ssh-only']
    authorization: Literal['paired', 'confirm-model-ticket', 'interactive-admin', 'server-confirmation']


def managed_operations() -> tuple[ManagedOperation, ...]:
    """Describe supported entry points and their authorization."""
    return (
        {'operation': 'host.inspect', 'channel': 'ssh-or-ticket', 'authorization': 'paired'},
        {'operation': 'training.catalog', 'channel': 'ssh-or-ticket', 'authorization': 'paired'},
        {'operation': 'training.submit', 'channel': 'ssh-or-ticket', 'authorization': 'paired'},
        {'operation': 'training.status', 'channel': 'ssh-or-ticket', 'authorization': 'paired'},
        {'operation': 'research.status', 'channel': 'ssh-or-ticket', 'authorization': 'paired'},
        {'operation': 'research.pause', 'channel': 'ssh-or-ticket', 'authorization': 'paired'},
        {'operation': 'research.resume', 'channel': 'ssh-or-ticket', 'authorization': 'paired'},
        {'operation': 'stop.preview', 'channel': 'ssh-only', 'authorization': 'server-confirmation'},
        {'operation': 'stop.status', 'channel': 'ssh-or-ticket', 'authorization': 'paired'},
        {'operation': 'analysis.ic', 'channel': 'ssh-or-ticket', 'authorization': 'paired'},
        {'operation': 'diagnostic.collect', 'channel': 'ssh-or-ticket', 'authorization': 'paired'},
        {'operation': 'report.status', 'channel': 'ssh-or-ticket', 'authorization': 'paired'},
        {'operation': 'model.archive', 'channel': 'model-ticket', 'authorization': 'confirm-model-ticket'},
        {'operation': 'model.restore_archive', 'channel': 'model-ticket', 'authorization': 'confirm-model-ticket'},
        {'operation': 'model.rename', 'channel': 'model-ticket', 'authorization': 'confirm-model-ticket'},
        {'operation': 'model.renumber', 'channel': 'model-ticket', 'authorization': 'confirm-model-ticket'},
        {'operation': 'project.upgrade', 'channel': 'interactive-ssh', 'authorization': 'interactive-admin'},
    )


def model_tickets(config: Config | None = None) -> TicketStore:
    """Use the original model outbox, approvals and signed receipts."""
    from src.automation.artifact_exchange.core import Config
    from src.res.model.workflow.model_management.tickets import TicketStore

    return TicketStore(config if config is not None else Config.load())


def project_upgrade_command(host: str, checkout: Path, installer: Path) -> list[str]:
    """Build the interactive command from the configured server checkout."""
    if (not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', host) or not checkout.is_absolute()
            or installer.is_absolute() or '..' in installer.parts):
        raise ValueError('Invalid configured remote project location')
    command = join(['cd', str(checkout)]) + ' && ' + join(['bash', str(installer), 'upgrade'])
    return ['ssh', '-t', host, command]


def interactive_upgrade_command() -> list[str]:
    """Resolve the original administrator computer and server."""
    from src.proj import MACHINE, PATH

    if MACHINE.name != UPGRADE_CLIENT:
        raise ValueError('Remote upgrade requires the registered administrator computer')
    return project_upgrade_command(UPGRADE_HOST, MACHINE.machine_main_path(UPGRADE_HOST),
                                   PATH.runs.relative_to(PATH.main) / 'install_schedules.sh')
