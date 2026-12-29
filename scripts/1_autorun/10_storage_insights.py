#!/usr/bin/env python3
# description: Scan project storage and publish the daily storage report
# content: Publish one storage snapshot and archive the report without sending mail.
# email: False
# mail_sync: True
# mode: shell

from src.ops.tasks import ScriptTool
from src.proj import MACHINE, PATH
from src.proj.util.script import ScriptResult


@ScriptTool('storage_insights', lock_name='daily_update', email=False, mail_sync=True)
def main():
    from src.ops.artifact_exchange.storage_insights import run_scheduled

    if not MACHINE.updatable:
        return ScriptResult.skipped('Storage scans require an updatable host.')
    if not run_scheduled(PATH.production):
        raise RuntimeError('Storage report generation or publication failed. See the storage summary.')
    return ScriptResult.success()


if __name__ == '__main__':
    raise SystemExit(main().exit_code)
