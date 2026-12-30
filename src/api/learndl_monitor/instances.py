"""Coordinate experiment panels and email actions outside the HTTP server."""
from __future__ import annotations

from pathlib import Path

import portalocker

from src.ops.dashboard_processes import DashboardProcesses

from .experiment_sources import source_groups
from .services import ROOT, STATE

__all__ = ['Instances']


class Instances(DashboardProcesses):
    """Console actions, mail and selectable local and archived experiment sources."""

    def __init__(self, state=STATE):
        super().__init__(ROOT, state)

    def _operate(self, data, *, guest=False):
        if data.get('action') == 'email':
            # Packaging/mail must not hold the process-control lock.
            from src.api.learndl_monitor.experiment_mail import send_experiment

            with portalocker.Lock(str(self.state / 'email.lock'), timeout=0):
                row = next((r for r in self.discover() if r['pid'] == data.get('pid')
                            and r['created'] == data.get('created') and r['kind'] == data.get('kind')
                            and (not guest or r['origin'] == 'managed')), None)
                if row is None:
                    raise ValueError('Instance identity changed; refresh and retry')
                if not row['source']:
                    raise ValueError('Instance data source is unavailable')
                return {'mail_status': 'sent' if send_experiment(row['kind'], Path(row['source'])) else 'pending'}
        return super()._operate(data, guest=guest)

    sources = staticmethod(source_groups)
