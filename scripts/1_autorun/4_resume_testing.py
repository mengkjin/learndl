#! /usr/bin/env User/mengkjin/workspace/learndl/.venv/bin/python
# author: jinmeng
# date: 2025-12-31
# description: Resume Testing all prediction models and sellside/pooling factors
# content: Resume Testing all prediction models and sellside/pooling factors
# email: True
# mode: shell
# parameters:
#   test_plot:
#       type: bool
#       desc: Generate the detailed PDF report
#       required: False
#       default: True
#   wait_async_save:
#       type: bool
#       desc: Finish all asynchronous writes for each model before starting the next model
#       required: False
#       default: True
#   forfeit_if_done:
#       type: bool
#       desc: Skip if already completed today
#       required: False
#       default: True

from src.proj import CALENDAR
from src.proj.util.script import ScriptTool

@ScriptTool('resume_testing' , CALENDAR.update_to() , forfeit_if_done = True)
def main(test_plot: bool = True, wait_async_save: bool = True, forfeit_if_done: bool = True):
    from src.api.pkgs.model import ModelAPI
    from src.api.pkgs.summary import SummaryAPI
    ModelAPI.resume_testing(force_resume=True, test_plot=test_plot, wait_async_save=wait_async_save)
    SummaryAPI.update()

if __name__ == '__main__':
    from argparse import SUPPRESS, ArgumentParser, BooleanOptionalAction

    parser = ArgumentParser(description='Resume testing all daily models and factors', argument_default=SUPPRESS)
    parser.add_argument('--test-plot', action=BooleanOptionalAction)
    parser.add_argument('--wait-async-save', action=BooleanOptionalAction)
    parser.add_argument('--forfeit-if-done', action=BooleanOptionalAction)
    # ScriptTool parses task metadata and the interactive runner's --key value arguments.
    options, _ = parser.parse_known_args()
    main(**vars(options))
