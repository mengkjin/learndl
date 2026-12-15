"""Complete Tushare financial report periods shared by daily and manual downloads."""
from __future__ import annotations

from src.data.download.tushare.basic import FinaFetcher
from src.data.download.tushare.basic.financial import APIS, fetch_period, publish_period
from src.proj import Dates

__all__ = [
    'FinaIndicator', 'IncomeStatement', 'BalanceSheet', 'CashFlow',
    'Dividend', 'Forecast', 'Express', 'MainBusiness', 'DisclosureDate',
]


class _PeriodFetcher(FinaFetcher):
    def get_data(self, date=None, date2=None):
        if date is None:
            raise ValueError('A report period is required')
        api = getattr(self.api, APIS[self.DB_KEY])
        return fetch_period(self.DB_KEY, int(date), lambda **kw: self.locked_fetch(api, **kw))

    def update_dates(self, dates, **kwargs):
        if self.check_server_down():
            return Dates()
        return Dates([day for day in Dates(dates) if publish_period(self.DB_KEY, int(day), self.get_data(day))])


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
