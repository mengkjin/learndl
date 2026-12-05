#!/usr/bin/env python
# description: Resume continuous data maintenance
# content: 在服务器启动持续维护。日更、周更和夜间维护期间在安全断点等待。
# email: False
# mode: shell

def main(**kwargs):
    from src.automation.scheduling.data_maintenance import TASK, tick
    from src.automation.scheduling.runner import inherited_lock

    if not inherited_lock(TASK):
        raise SystemExit(tick())

    from src.automation.maintenance_work import run_continuous
    from src.proj.util.script import ScriptTool

    return ScriptTool(TASK, lock_name=TASK, email=False, mail_sync=False)(run_continuous)(**kwargs)


if __name__ == '__main__':
    raise SystemExit(main().exit_code)
