"""Shared warning payload. Keep common builders in warnings.py and service builders with their service."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, TypedDict

__all__ = ['Localized', 'RestartTarget', 'WarningField', 'WarningSolution', 'MonitorWarning']

Localized = tuple[str, str]


class RestartTarget(TypedDict, total=False):
    id: str
    kind: str
    pid: int
    created: float


def _present_values(items):
    return {key: value for key, value in items if value is not None}


@dataclass(frozen=True)
class WarningField:
    label: Localized
    value: str | int | Localized | None = None
    timestamp: float | None = None
    transient: bool | None = None
    failure_targets: list[RestartTarget] | None = None

    def payload(self) -> dict:
        return asdict(self, dict_factory=_present_values)


@dataclass(frozen=True)
class WarningSolution:
    id: str
    label: Localized
    operation: Literal['version_patch', 'installation_preview', 'remote_install', 'restart_dependency',
                       'restart_dependencies', 'open_task_host', 'open_mail_issue']
    target: RestartTarget | dict | None = None


@dataclass
class MonitorWarning:
    id: str
    title: Localized
    source: Localized = ('本机', 'Local')
    level: Literal['info', 'warning', 'error'] = 'warning'
    fields: list[WarningField] = field(default_factory=list)
    solutions: list[WarningSolution] = field(default_factory=list)
    sampled_at: float | None = None
    request: dict | None = None

    def payload(self) -> dict:
        return asdict(self, dict_factory=_present_values)
