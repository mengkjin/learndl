# coding: utf-8
# author: learndl
# date: 2026-12-22
# description: Evaluate Huatai MASTER
# content: 合成逐股研究分数并输出覆盖、相似度与扣费回放表。
# email: False
# mode: shell
# parameters:
#   start:
#       type: int
#       desc: 首个信号日
#       default: 20170103
#   end:
#       type: int
#       desc: 最后交易日，0 取本地最新
#       default: 0
#   builds:
#       type: str
#       desc: 各路共用的目录序号，逗号分隔。不同序号请使用 Python 接口
#       default: '1'
#   refresh:
#       type: bool
#       desc: 重新推理，不读取已有分数缓存
#       default: True

"""合成逐股研究分数并输出覆盖、相似度与扣费回放表。"""
from __future__ import annotations

from src.ops.tasks import ScriptTool

__all__ = ['main']


@ScriptTool('evaluate_ht_master')
def main(start: int = 20170103, end: int = 0, builds: str | int | tuple[int, ...] | list[int] = '1', refresh: bool = True) -> None:
    from src.api.pkgs.model import ModelAPI
    from src.shared.numeric.ht_master import integer_list
    from src.res.model.analytic.ht_master import BRANCHES

    indices = list(integer_list(builds))
    ModelAPI.evaluate_ht_master(start, end, builds={name: indices for name in BRANCHES}, refresh=refresh)


if __name__ == '__main__':
    main()
