# coding: utf-8
# author: learndl
# date: 2026-12-22
# description: Train Huatai MASTER
# content: 串行手动训练华泰九路模型，按模型定义和随机种子匹配已有构建。
# email: False
# mode: shell
# parameters:
#   branches:
#       type: str
#       desc: all 或加号分隔的模型名
#       default: 'all'
#   seeds:
#       type: str
#       desc: 逗号分隔的整数种子
#       default: '42'
#   start:
#       type: int
#       desc: 首个节点，0 使用配置
#       default: 0
#   end:
#       type: int
#       desc: 末个节点，0 使用配置
#       default: 0

"""串行手动训练华泰九路模型，按模型定义和随机种子匹配已有构建。"""
from __future__ import annotations

from src.ops.tasks import ScriptTool

__all__ = ['main']


@ScriptTool('train_ht_master')
def main(branches: str = 'all', seeds: str | int | tuple[int, ...] | list[int] = '42', start: int = 0, end: int = 0) -> None:
    from src.api.pkgs.model import ModelAPI
    from src.shared.numeric.ht_master import integer_list
    from src.proj import Logger

    builds = ModelAPI.train_ht_master(branches=branches, seeds=integer_list(seeds),
                                     start=start or None, end=end or None)
    Logger.stdout(f'HTM build indices {builds}')


if __name__ == '__main__':
    main()
