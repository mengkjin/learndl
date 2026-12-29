#!/usr/bin/env python3
# author: jinmeng
# date: 2026-01-18
# description: Unpack Model Files
# content: 解包模型文件
# blacklist:
#   machine: ['mengkjin-server']
# email: True
# mode: shell


from src.ops.tasks import ScriptTool


@ScriptTool('unpack_model_files')
def main(**kwargs):
    from src.res.model.core.model_path import PredictorPath
    PredictorPath.UnpackModelArchives()
    
if __name__ == '__main__':
    main()
