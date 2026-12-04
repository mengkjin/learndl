"""
RiceQuant (rqdatac) initializer.
Call RcQuantInitializer.init to initialize the RiceQuant API.
"""
from __future__ import annotations
import rqdatac , re
from contextvars import ContextVar

from rqdatac.share.errors import QuotaExceeded

from src.proj import PATH , MACHINE , Logger , Base
from src.proj.util.catcher import IOCatcher

__all__ = ['RQ_PATH' , 'MinDataType' , 'RQInitializer' , 'QuotaExceeded' , 'is_quota_exceeded', 'download_quota_day']

RQ_PATH = PATH.miscel.joinpath('Rcquant')
download_quota_day: ContextVar[str | None] = ContextVar('rcquant_download_quota_day', default=None)
_QUOTA_PATTERN = re.compile(r'quota\s*exceeded', re.IGNORECASE)

def is_quota_exceeded(text : str | BaseException | None) -> bool:
    """True when *text* looks like an rqdatac daily-quota exhaustion signal."""
    if text is None:
        return False
    return bool(_QUOTA_PATTERN.search(str(text)))

class MinDataType(Base.StrEnum):
    SEC = 'sec'
    ETF = 'etf'
    FUT = 'fut'
    CB = 'cb'
    
    @property
    def instrument(self) -> str:
        return {'sec' : 'CS' , 'etf' : 'ETF' , 'fut' : 'Future' , 'cb' : 'Convertible'}[self.value]

class RQInitializer:
    @classmethod
    def init(cls , * , raise_on_quota : bool = False) -> bool:
        if night := download_quota_day.get():
            if raise_on_quota:
                raise QuotaExceeded(f'RcQuant quota exceeded earlier on {night} (Asia/Shanghai)')
            return False
        if not rqdatac.initialized(): 
            try:
                with IOCatcher() as catcher:
                    rqdatac.init(uri = MACHINE.secret.get('accounts' , 'rcquant/uri'))
                output = catcher.contents
                if _print := output['stdout']:
                    Logger.stdout(_print)
                if _error := output['stderr']:
                    key_info = re.search(r'Your account will be expired after  (\d+) days', _error)
                    if key_info:
                        Logger.alert1(f'RcQuant Warning >> {key_info.group(0)}')
                    else:
                        Logger.error(f'RcQuant Error : {_error}')
            except KeyError:
                Logger.error(f'rcquant login info not found, please check .secret/accounts.yaml')
                return False
            except QuotaExceeded as e:
                Logger.error(f'rcquant init failed: {e}')
                if raise_on_quota:
                    raise
                return False
        return True
