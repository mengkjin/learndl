"""Finalize task artifacts, durable results and notifications in execution order."""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from src.proj.env import Proj

if TYPE_CHECKING:
    from .autorun import AutoRunTask

__all__ = ['finish_task_delivery']


def finish_task_delivery(self: AutoRunTask, exc_type, exc_value, exc_traceback, artifact_saves_complete):
    if self.status not in ('Skipped', 'Paused'):
        from src.ops.artifact_exchange.research import finalize_task_artifacts
        try:
            finalize_task_artifacts(self, artifact_saves_complete)
        except Exception as e:
            # Delivery is auxiliary: keep the research outcome and original attachments.
            self.logger.warning(f'[artifacts] finalization failed: {e}', vb_level=0)

    try:
        self.error_messages.extend(self.logger.get_conclusions('error'))
        self.exit_message = self.logger.draw_conclusions()
    except Exception as e:
        # Never let conclusion rendering break the notification pipeline.
        self.exit_message = ''
        self.logger.error(f'AutoRunTask draw_conclusions failed: {e}')

    if self.result and self.result.reason:
        self.exit_message = '\n'.join(filter(None, (self.result.reason, self.exit_message)))

    try:
        self.catchers.exit(exc_type, exc_value, exc_traceback)
    except Exception as e:
        self.logger.error(f'AutoRunTask catcher exit failed: {e}')

    self.exit_files = [p for p in Proj.exit_files.pop_all()]

    if os.getenv('LEARNDL_MANAGED_RUN'):
        from src.ops.scheduling.recovery import record_calendar_result
        reason = self.error_message if self.execution_status == 'Error' else (self.result.reason if self.result else '')
        try:
            record_calendar_result(self.task_name, self.execution_status, reason)
        except Exception as e:
            self.logger.error(f'AutoRunTask managed result write failed: {e}')

    if self.execution_status == 'Paused':
        Proj.email_attachments.pop_all()
    else:
        from src.ops.artifact_exchange.research import delivered_report_paths
        excluded = delivered_report_paths(self._artifact_results)
        if excluded:
            self.exit_files = [p for p in self.exit_files if str(Path(p).resolve()) not in excluded]
            retained = [p for p in Proj.email_attachments.pop_all() if str(Path(p).resolve()) not in excluded]
            for p in retained:
                Proj.email_attachments.append(p.path, filename=p.filename)
        try:
            from src.ops.artifact_exchange.research import run_deferred_mail
            if self.execution_status != 'Skipped':
                run_deferred_mail(self)
            self.send_email()
        except Exception as e:
            # Email sending failures should not break the rest of cleanup.
            self.logger.error(f'AutoRunTask send_email failed: {e}')
            if getattr(self, '_autofix_primary', False):
                from src.ops.scheduling.autofix_sandbox import script_event
                script_event('mail', enabled=self.email, delivered=False, error=type(e).__name__)
        finally:
            if self.execution_status == 'Skipped':
                Proj.email_attachments.pop_all()
