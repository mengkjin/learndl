#! /usr/bin/env User/mengkjin/workspace/learndl/.venv/bin/python
# author: jinmeng
# date: 2025-08-18
# description: Run Rollback Update
# content: 使用冻结的源数据批次，重算可信交易日之后的源表、因子和模型输入。
# blacklist:
#   machine: ['Mathews-Mac']
# email: True
# mode: shell
# parameters:
#   rollback_date : 
#       type : int
#       desc : Last trusted trading day (YYYYMMDD). Refresh starts on the next trading session.
#       required : True
#       default : 20250814
#   source_bundle:
#       type: str
#       desc: Absolute directory containing the frozen source manifest
#       required: False
#       default: ''

from src.proj.util.script import ScriptTool

@ScriptTool('rollback_update', '@rollback_date', own_admission=True)
def main(rollback_date: int | None = None, source_bundle: str | None = None, **kwargs):
    from src.api.pkgs.update import UpdateAPI
    assert rollback_date is not None , 'rollback_date is required'
    UpdateAPI.rollback(rollback_date, source_bundle=source_bundle or None)
        
if __name__ == '__main__':
    main()
        
    