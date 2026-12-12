# coding: utf-8
# author: learndl
# date: 2026-12-12
# description: Backfill daily Alpha158
# content: 按年加载交易日线，批量计算并逐日保存 Alpha158。默认校验已有日期并补缺，支持中断续跑。
# email: False
# mode: shell
# parameters:
#   start:
#       type: int
#       desc: 首个输出日期，最早 20100101
#       default: 20100101
#   end:
#       type: int
#       desc: 最后输出日期，0 取本地最新可用交易日
#       default: 0
#   workers:
#       type: int
#       desc: 并行批次数，0 自动选择
#       default: 0
#   batch_days:
#       type: int
#       desc: 每批交易日数
#       default: 4
#   overwrite:
#       type: bool
#       desc: 强制重算指定范围内的已有文件
#       default: False

"""Run the same Alpha158 publication path as daily and continuous maintenance."""
from __future__ import annotations

from src.proj.util.script import ScriptTool

__all__ = ['main']


@ScriptTool('backfill_alpha158')
def main(start: int = 20100101, end: int = 0, workers: int = 0, batch_days: int = 4,
         overwrite: bool = False) -> None:
    from src.api.pkgs.data import DataAPI

    DataAPI.backfill_alpha158(start, end, workers=workers, batch_days=batch_days, overwrite=overwrite)


if __name__ == '__main__':
    main()
