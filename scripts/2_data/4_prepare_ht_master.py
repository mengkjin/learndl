# coding: utf-8
# author: learndl
# date: 2026-12-22
# description: Prepare Huatai MASTER
# content: 按年读取并逐日保存六张华泰研究输入表，默认检查最近 20 个交易日。
# email: False
# mode: shell
# parameters:
#   start:
#       type: int
#       desc: 首次全量指定 20100101，0 表示最近 20 日
#       default: 0
#   end:
#       type: int
#       desc: 最后交易日，0 取本地最新
#       default: 0
#   datasets:
#       type: str
#       desc: all 或加号分隔的数据集名
#       default: 'all'
#   overwrite:
#       type: bool
#       desc: 重新生成已有日期
#       default: False

"""按年读取并逐日保存六张华泰研究输入表，默认检查最近 20 个交易日。"""
from __future__ import annotations

from src.ops.tasks import ScriptTool

__all__ = ['main']


@ScriptTool('prepare_ht_master')
def main(start: int = 0, end: int = 0, datasets: str = 'all', overwrite: bool = False) -> None:
    from src.api.pkgs.data import DataAPI

    DataAPI.prepare_ht_master(start, end, datasets=datasets, overwrite=overwrite)


if __name__ == '__main__':
    main()
