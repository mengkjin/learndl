"""
Weekly-rank loser stock screener updater.

Identifies stocks that have consistently underperformed: in the trailing 50 weeks
they never appeared in the top 5% by weekly return but appeared in the bottom 5%
at least twice (> 2% of weeks).

Stores a boolean ``loser`` flag plus supporting statistics in ``exposure/week_rank_loser``.

Note: loads the full return history since 2007 on every call (see TODO_data.md item E8
for the proposed windowed optimisation).
"""
from __future__ import annotations
import pandas as pd
import torch
from torch.nn.functional import pad

from src.proj import CALENDAR , DB , Base , Dates
from src.shared.numeric.tensor import rank_pct
from src.data.loader import DATAVENDOR
from src.data.update.basic import BasicCustomUpdater

__all__ = ['WeekRankLoserUpdater', 'calc_week_rank_loser', 'week_rank_flags']

class WeekRankLoserUpdater(BasicCustomUpdater):
    """Registered updater for the weekly-rank loser stock screener."""
    UPDATE_ORDER = 6
    START_DATE = 20100101
    SOURCE_DATE_FLOOR = ('trade', 'day')
    DB_SRC = 'exposure'
    DB_KEY = 'week_rank_loser'

    @classmethod
    def proceed_update(cls , start : int | None = None , end : int | None = None , overwrite : bool = False , **kwargs) -> Base.UpdateFlag:
        """Update loser flags for all missing dates."""

        lower_bound = cls.effective_start_date()
        start = max(start or lower_bound, lower_bound)
        end = end or CALENDAR.updated()
        stored_dates = Dates() if overwrite else DB.dates(cls.DB_SRC , cls.DB_KEY)
        target_dates = Dates(start , end).diff(stored_dates)
        if target_dates.empty:
            cls.logger.skipping(f'{cls.DB_SRC}/{cls.DB_KEY} is up to date' , idt = 1 , vb = 1)
            return Base.UpdateFlag.SKIPPED

        for date in target_dates:
            cls.update_one(date)

        return Base.UpdateFlag.SUCCESS

    @classmethod
    def update_one(cls , date : int):
        """Compute and save loser flags for a single ``date``."""
        DB.save(calc_week_rank_loser(date) , cls.DB_SRC , cls.DB_KEY , date , indent = cls.logger.indent + 2 , vb_level = cls.logger.vb_level + 2)

def calc_week_rank_loser(date: int, *, bounded_ranks: bool = False) -> pd.DataFrame:
    """
    Loser stocks (in the last 50 weeks, never top 5% but at least twice bottom 5%)
    """
    ret_block = DATAVENDOR.get_returns_block(20070101 , date)
    ret = ret_block.loc(feature = 'close').squeeze()
    i_date = int((ret_block.date < date).sum())
    if bounded_ranks and i_date >= 499:
        # Keep the original point-in-time security grid and the entire carry history.
        # The earliest of 100 weekly endpoints uses daily returns i-499 .. i-495.
        ret = ret[:, i_date-499:i_date+1]
        i_date = 499
    top_ratio, bottom_ratio, valid_weeks, loser = week_rank_flags(ret, i_date)
    return pd.DataFrame(dict(secid=ret_block.secid, top_ratio=top_ratio.cpu().numpy(),
                             bottom_ratio=bottom_ratio.cpu().numpy(), valid_weeks=valid_weeks.cpu().numpy(),
                             loser=loser.cpu().numpy()))


def week_rank_flags(ret: torch.Tensor, i_date: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the weekly exclusion on the supplied decision-day return grid."""
    logrtn = torch.log(ret + 1)
    week_rtn = pad(logrtn.unfold(1 , 5 , 1).sum(-1) , (4 , 0) , value = torch.nan)
    week_rank = torch.floor(rank_pct(week_rtn) / 0.05).clip(0,19)

    top_ratio = (week_rank[: , i_date-245:i_date+1:5].squeeze() >= 19).to(torch.float32).mean(-1)
    bottom_ratio = (week_rank[: , i_date-245:i_date+1:5].squeeze() <= 0).to(torch.float32).mean(-1)
    valid_weeks = week_rank[: , i_date-495:i_date+1:5].squeeze().isfinite().sum(-1) >= 50
    loser = (top_ratio == 0) & (bottom_ratio > 0.02) & (valid_weeks)
    return top_ratio, bottom_ratio, valid_weeks, loser
