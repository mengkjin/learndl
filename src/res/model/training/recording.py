"""Wrap training entry points in the current execution scope and record their outcome."""
from __future__ import annotations

from functools import wraps

from src.proj import Save
from src.res.model.lifecycle import training_history
from .context import current_context

__all__ = ['record_training']


def record_training(func):
    """Record the shared training lifecycle; failure must propagate to ScriptTool."""
    @wraps(func)
    def wrapped(self, *args, **kwargs):
        from src.proj.util.script.result import TrainingCudaUnavailable

        context = current_context()
        with context.activate(), context.permit():
            run = training_history.TrainingRun(self)
            if previous := context.previous_run():
                run.data['resumed_from_training_run'] = previous
                run.save()
            self.training_run = run
            saves = getattr(self, 'deferred_saves', None)
            try:
                try:
                    result = func(self, *args, **kwargs)
                except BaseException as error:
                    try:
                        if saves is None:
                            Save.async_wait_all(caller_name='training_history')
                    except BaseException as save_error:
                        error.add_note(f'Asynchronous write failed during cleanup: {save_error}')
                    raise
                else:
                    if saves is None:
                        Save.async_wait_all(caller_name='training_history')
            except TrainingCudaUnavailable as exc:
                run.finish('paused', exc)
                raise
            except BaseException as exc:
                ticket = context.pause_ticket(exc)
                if ticket is not None:
                    run.data['maintenance'] = ticket['maintenance']
                    run.data['checkpoint_node'] = ticket['node']
                    if 'after_stage' in ticket:
                        run.data['checkpoint_stage'] = ticket['after_stage']
                    run.finish('paused')
                else:
                    run.finish('interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed', exc)
                raise
            else:
                if saves is None:
                    run.finish('success')
                else:
                    saves.finish_run = run.finish
                return result
            finally:
                self.training_run = None
    return wrapped
