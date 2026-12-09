#! /usr/bin/env User/mengkjin/workspace/learndl/.venv/bin/python
# author: jinmeng
# date: 2024-11-27
# description: Train Model
# content: 训练某个新模型,模型的参数在configs/train/model.yaml里定义,也可以改变其他configs
# email: True
# mode: shell
# parameters:
#   module_name : 
#       type : Options.available_modules()
#       desc : module to train , emtpy to use configs/model/default/model.yaml
#   short_test : 
#       type : [True , False]
#       desc : short test
#       prefix : "short_test/"
#   start : 
#       type : int
#       desc : start date
#   end : 
#       type : int
#       desc : end date
# file_editor:
#   name : "Model Config File Editor"
#   path: "configs/{module_name}.yaml"
#   height : 300 # optional

from src.proj.util.script import ScriptTool
from src.automation.scheduling.training_maintenance import checkpointed_script

@checkpointed_script('model')
@ScriptTool('train_model' , '@module_name' , markdown_catcher = True)
def main(module_name : str | None = None , short_test : bool | None = None , start : int | None = None , end : int | None = None , **kwargs):
    # Load training dependencies only after the CLI has collected parameters.
    from src.api.pkgs.model import ModelAPI
    ModelAPI.train_model(module_name , short_test , start = start , end = end)
        
if __name__ == '__main__':
    raise SystemExit(getattr(main(), 'exit_code', 0))
