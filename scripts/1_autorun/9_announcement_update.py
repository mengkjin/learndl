#!/usr/bin/env python3
# description: Refresh exchange announcements and recover unfinished partitions
# content: Force the target date, retry unfinished downloads serially and archive the result.
# email: False
# mail_sync: True
# mode: shell

from src.ops.tasks import ScriptTool
from src.proj import CALENDAR, MACHINE
from src.proj.util.script import ScriptResult


@ScriptTool('announcement_update', email=False, mail_sync=True)
def main():
    from src.data.crawler.announcement.daily import run_scheduled

    if not MACHINE.updatable:
        return ScriptResult.skipped('Announcement updates require an updatable host.')
    day = CALENDAR.update_to(key='crawler_announcement')
    if not run_scheduled(day):
        raise RuntimeError(f'Announcement refresh incomplete for {day}. See the exchange summary.')
    return ScriptResult.success()


if __name__ == '__main__':
    raise SystemExit(main().exit_code)
