"""Deliver Watchdog snapshots, admission errors and pending notifications in one mail worker."""
from __future__ import annotations

import json
import re

from . import config
from .watchdog_notices import queue

__all__ = ['control_notice', 'deliver']


def control_notice(detail):
    """Render legacy queued admission timeouts separately from control corruption."""
    from .maintenance_notice import PREFIX, render
    if detail.startswith('RuntimeError: ' + PREFIX):
        return render(json.loads(detail[len('RuntimeError: ' + PREFIX):]))
    if re.fullmatch(r'RuntimeError: .+: Maintenance admission timed out after one hour \(request [0-9.]+\)', detail):
        return ('Maintenance admission delayed',
                'A maintenance request waited one hour without obtaining admission.\n'
                'The reservation entered a 15-minute cooldown; this notification is not evidence '
                'of control-state corruption. Do not restore or recreate the ledger for this timeout.\n'
                'Existing work is not terminated by this timeout. Check active managed tasks and '
                'the Git worker log to identify the blocker. Subsequent attempts follow normal scheduling.\n'
                + detail)
    return ('Autofix control failure',
            'Autofix is paused; restore the existing control state.\n' + detail)


def deliver(context, sender):
    from src.ops.watchdog import (
        _deliver_alerts, _load_state, _remember_unit_failures, _reset_unit_alert, _save_state,
    )
    path = config.runtime_dir() / 'auxiliary' / 'alerts.json'
    state = _load_state(path)
    with queue() as db:
        rows = db.execute('SELECT id,data FROM snapshots WHERE id>? ORDER BY id',
                          (state.get('snapshot', 0),)).fetchall()
    for sequence, raw in rows:
        packet = json.loads(raw)
        alerts = state['alerts']
        if not state.get('snapshot'):
            alerts['unit_alerted'] = dict(packet['alerts'].get('unit_alerted', {}))
        alerts['pending_tasks'] = sorted(set(alerts['pending_tasks']) | set(packet['alerts']['pending_tasks']))
        # Seed historical receipts when migrating from the synchronous consumer.
        alerts['task_alerted'] = sorted(set(alerts.get('task_alerted', [])) | set(packet['alerts'].get('task_alerted', [])))
        if packet['probed']:
            failed = {unit for unit, _ in packet['failures']}
            for unit in set(alerts['unit_alerted']) | {event['unit'] for event in alerts.get('pending_units', [])}:
                if unit not in failed:
                    _reset_unit_alert(alerts, unit)
            state['failures'] = packet['failures']
            _remember_unit_failures(alerts, state['failures'])
        state['snapshot'] = sequence
    _save_state(path, state)
    # Receipts and cursor are owned only by this single-instance mail worker.
    failures = []
    try:
        if not _deliver_alerts(task_db=context.task_db, state=state, unit_failures=state.get('failures', []),
                               state_path=path, email_sender=sender):
            failures.append('watchdog notification delivery pending')
    except Exception as exc:
        failures.append(f'{type(exc).__name__}: {exc}')
    with queue() as db:
        db.execute('DELETE FROM snapshots WHERE id<=?', (state.get('snapshot', 0),))
        errors = db.execute('SELECT id,detail FROM errors WHERE sent=0').fetchall()
    for key, detail in errors:
        try:
            title, body = control_notice(detail)
            from .maintenance_notice import PREFIX, attachment
            files = attachment(json.loads(detail[len('RuntimeError: ' + PREFIX):])) if detail.startswith('RuntimeError: ' + PREFIX) else []
            if sender(title, body,
                      attachments=files, queue_on_failure=False, delivery_id='autofix-control:' + key):
                with queue() as db:
                    db.execute('UPDATE errors SET sent=1 WHERE id=?', (key,))
        except Exception as exc:
            failures.append(f'{type(exc).__name__}: {exc}')
    from .run_notifications import deliver_timeout_events
    from .install_request import deliver as deliver_installation
    from .upgrade_notifications import deliver_update_emails
    from .autofix import deliver as deliver_autofix
    from .maintenance_gate import configured
    from src.ops.tasks.interactive import maintain
    from src.ops.cli_recovery import deliver as deliver_cli
    # An unavailable queue must not prevent delivery from the remaining queues.
    from src.ops.maintenance_work import deliver as deliver_data_maintenance
    from src.ops.maintenance_nights import observe

    from .cuda_health import deliver as deliver_cuda

    callbacks = [lambda: deliver_cuda(sender), observe, deliver_data_maintenance, lambda: deliver_timeout_events(sender), lambda: deliver_installation(sender),
                 lambda: deliver_update_emails(sender), lambda: maintain(context.task_db, sender),
                 lambda: deliver_cli(sender), lambda: deliver_autofix(sender) if configured() else True]
    for callback in callbacks:
        try:
            if callback() is False:
                failures.append('notification delivery pending')
        except Exception as exc:
            failures.append(f'{type(exc).__name__}: {exc}')
    if failures:
        raise RuntimeError('; '.join(failures))
