#! /usr/bin/env User/mengkjin/workspace/learndl/.venv/bin/python
# author: jinmeng
# date: 2026-05-09
# description: modify model configs
# content: modify model configs
# email: True
# mode: shell

from src.ops.tasks import ScriptTool
from src.api.cli.files import CheckFixAllConfigFiles

@ScriptTool('config_modifier')
def main(**kwargs):     
    CheckFixAllConfigFiles.go()

if __name__ == '__main__':
    main()