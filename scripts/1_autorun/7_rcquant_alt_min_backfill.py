#!/usr/bin/env python
# author: jinmeng
# date: 2026-12-04
# description: Backfill RCQuant alternative asset minute bars
# content: 手动回补可转债、期货和 ETF 的历史分钟线。北京时间 21:00 开始，额度耗尽或到达夜间维护截止时间时结束。
# email: false
# mode: shell

"""Run the alternative asset minute backfill as a standalone task."""
from __future__ import annotations

from src.proj import CALENDAR
from src.proj.util.script import ScriptTool


@ScriptTool('rcquant_alt_min_backfill', CALENDAR.today(), lock_name='rcquant_sec_backfill')
def main(**kwargs):
    from src.automation.nightly_maintenance import run_alt_minute_backfill

    run_alt_minute_backfill()


if __name__ == '__main__':
    main()
