"""Resume paused work under normal admission, preserving the original entrypoint and ticket."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from .config import resolve_entrypoint

__all__ = ['execute']


def execute(request):
    """Run under the normal idle training admission and supervision."""
    from src.ops.paths import ROOT
    from src.shared.python_script import as_script_main
    from src.shared.dynamic_import import dynamic_modules

    from .training_maintenance import ENTRIES, TrainingPaused, continuation, enqueue, validate_checkpoint, ticket_path

    ticket_id = request.get('resume_ticket_id', request['id'])
    ticket = json.loads(ticket_path(ticket_id).read_text())
    if (rollback_id := ticket.get('blocked_by_data_rollback')):
        from .worklist_state import AutomaticDeferred

        raise AutomaticDeferred(f'Training checkpoint {ticket_id} overlaps data rollback {rollback_id}')
    if ticket['entry'] == 'model_update':
        from .model_update_work import resume

        return resume(ticket)
    if ticket['entry'] == 'promotion':
        from . import model_lifecycle
        from .run_store import RunStore
        from src.res.model.lifecycle.lifecycle_promotion import still_requested
        from .worklist_state import AutomaticDeferred
        if not still_requested(ticket['promotion_request']):
            raise AutomaticDeferred('Paused lifecycle declaration or target was superseded')
        validate_checkpoint(ticket, 'config_files')
        validate_checkpoint(ticket)
        with continuation(ticket):
            return model_lifecycle.execute(
                request | {'promotion_request': ticket['promotion_request']}, RunStore(),
                expected_candidate=Path(ticket['model_path']))
    if ticket['worklist']:
        from .worklist_execution import ScheduleWorklist

        sys.argv = [str(ScheduleWorklist.SCHEDULE_SCRIPT)]
        return ScheduleWorklist(automatic=True, maintenance_ticket=ticket).run()
    with continuation(ticket):
        script = resolve_entrypoint(ENTRIES[ticket['entry']], ROOT)
        sys.argv = [str(script)]
        with as_script_main(script):
            main = next(iter(dynamic_modules(script))).main
            options = {'email': ticket['email'], 'short_test': ticket['short_test']}
            if 'mail_sync' in ticket:
                options['mail_sync'] = ticket['mail_sync']
            if ticket['entry'] == 'schedule':
                options.update(schedule_name=ticket['schedule_name'], resume=True,
                               base_path=ticket['model_path'])
            try:
                result = main(**options)
            except TrainingPaused as pause:
                enqueue(pause)
                return pause
        if not (result.success and result.execution_success):
            raise RuntimeError(f'Maintenance continuation failed: {ticket["model_path"]}')
        return None
