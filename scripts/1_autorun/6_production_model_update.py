#!/usr/bin/env python
# description: Continue registered production models that are due for training
# email: False
# mode: shell

import os

from src.proj import MACHINE
from src.proj.util.script import ScriptResult
from src.ops.tasks import ScriptTool


@ScriptTool('production_model_update', lock_name='daily_update', email=False, mail_sync=True)
def main():
    import psutil

    from src.api.pkgs.data import DataAPI
    from src.ops.scheduling.process_scope import members
    from src.ops.scheduling.run_store import RunStore
    from src.res.model.training.trainer import ModelTrainer

    if not (MACHINE.updatable and MACHINE.cuda_server):
        return ScriptResult.skipped('Production training requires an updatable CUDA server.')
    if not DataAPI.is_updated():
        return ScriptResult.deferred('Production training data is no longer up to date.')

    store = RunStore()
    run = store.get(os.environ.get('LEARNDL_MANAGED_RUN', ''))

    def notify(kind, message):
        if kind == 'waiting':
            candidates = []
            for active in store.active():
                if active.get('owner') != 'idle_worklist' or not active.get('pid'):
                    continue
                try:
                    if members(active):
                        candidates.append(f"{active['task']} (PID {active['pid']})")
                except (OSError, RuntimeError, psutil.Error):
                    continue
            message += '\nActive managed research processes: ' + (', '.join(candidates) or 'none identified')
        if run.get('task') == 'production_model_update' and run.get('pid') == os.getpid():
            store.event(run, f'production_{kind}', message)
        else:
            from src.proj.util.web.emailer import Email
            Email.send(f'Production Model Update - {kind}', message, archive_only=kind in {'waiting', 'training'})

    return ModelTrainer.update_models(production_notice=notify)


if __name__ == '__main__':
    raise SystemExit(main().exit_code)
