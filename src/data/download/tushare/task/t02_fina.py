"""Complete Tushare financial report periods shared by daily and manual downloads."""
from __future__ import annotations

from src.data.download.tushare.basic import FinaFetcher
from src.data.download.tushare.basic.financial import APIS, publish_period
from src.data.download.tushare.basic.financial_versions import STATEMENTS, fetch_snapshot, refresh_disclosures
from src.proj import Base, CALENDAR, DB, Dates

__all__ = [
    'FinaIndicator', 'IncomeStatement', 'BalanceSheet', 'CashFlow',
    'Dividend', 'Forecast', 'Express', 'MainBusiness', 'DisclosureDate',
]


class _PeriodFetcher(FinaFetcher):
    def get_data(self, date=None, date2=None):
        if date is None:
            raise ValueError('A report period is required')
        api = getattr(self.api, APIS[self.DB_KEY])
        return fetch_snapshot(self.DB_KEY, int(date), lambda **kw: self.locked_fetch(api, **kw), keep_originals=True)

    @classmethod
    def update_missing(cls) -> Base.UpdateFlag:
        # Invoked independently of the ordinary quarter window, even on a same-day retry.
        if cls.DB_KEY not in (*STATEMENTS, 'indicator'):
            return super().update_missing()
        fetcher = cls()
        if fetcher.check_server_down():
            return Base.UpdateFlag.FAILED
        api = getattr(fetcher.api, APIS[cls.DB_KEY])
        changed = refresh_disclosures(cls.DB_KEY, CALENDAR.update_to(key='tushare'),
                                      lambda **kw: fetcher.locked_fetch(api, **kw), audit=True)
        return Base.UpdateFlag.SUCCESS if changed else Base.UpdateFlag.SKIPPED

    def update_dates(self, dates, **kwargs):
        if self.check_server_down():
            return Dates()
        completed = []
        for day in Dates(dates):
            period = int(day)
            path = DB.DBPath(self.DB_SRC, self.DB_KEY).path_exact(period)
            before = path.stat() if path.exists() else None
            frame = self.get_data(day)
            if publish_period(self.DB_KEY, period, frame, expected=before, expect_absent=before is None):
                completed.append(period)
            elif not frame.empty:
                raise RuntimeError(f'{self.DB_KEY}/{period}: concurrent publication, retry required')
        return Dates(completed)


class FinaIndicator(_PeriodFetcher):
    DB_KEY = 'indicator'


class IncomeStatement(_PeriodFetcher):
    DB_KEY = 'income'


class BalanceSheet(_PeriodFetcher):
    DB_KEY = 'balance'


class CashFlow(_PeriodFetcher):
    DB_KEY = 'cashflow'


class Dividend(_PeriodFetcher):
    DB_KEY = 'dividend'


class Forecast(_PeriodFetcher):
    DB_KEY = 'forecast'
    CONSIDER_FUTURE = True


class Express(_PeriodFetcher):
    DB_KEY = 'express'
    CONSIDER_FUTURE = True


class MainBusiness(_PeriodFetcher):
    DB_KEY = 'mainbz'
    DATA_FREQ = 'y'


class DisclosureDate(_PeriodFetcher):
    DB_KEY = 'disclosure'
    CONSIDER_FUTURE = True
