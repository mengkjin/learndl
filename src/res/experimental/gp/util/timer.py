"""
Timer for genetic programming
"""
from __future__ import annotations
import torch
import pandas as pd
from datetime import datetime
from functools import wraps
from typing import Any , Literal , TypeAlias
from collections.abc import Callable

from src.proj import Base
from src.res.experimental.gp.func import primas
from .memory import MemoryManager

__all__ = ['AccTimer', 'gpTimer', 'TimerLevel']

TimerLevel : TypeAlias = Literal[1,2,3,4,5]

class AccTimer(Base.BoundLogger):
    def __init__(self , key , title = '' , timer_level : TimerLevel = 3 , * , 
        indent : int = 1 , vb_level : Base.lit.VerbosityLevel = 2 , memory_check = False , **kwargs):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.key = key
        self.title = title.title()
        self.time_costs : list[float] = []
        if not title:
            self.paragraph = None
        elif timer_level != 5:
            self.paragraph = self.logger.paragraph(title , timer_level)
        else:
            self.paragraph = self.logger.timer(title , enter_vb = 0)
        self.memory_check = memory_check and torch.cuda.is_available()

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(key={self.key},count={self.count})'
    def __enter__(self):
        if self.paragraph is not None:
            self.paragraph.__enter__()
        self._init_time = datetime.now()
        if self.memory_check and torch.cuda.is_available():
            torch.cuda.empty_cache()
            self.gmem_start = torch.cuda.mem_get_info()[0] / MemoryManager.unit
        return self
    def __exit__(self, exc_type, exc_value, exc_traceback):
        time_cost = (datetime.now() - self._init_time).total_seconds()
        if self.memory_check:
            torch.cuda.empty_cache()
            mem_end  = torch.cuda.mem_get_info()[0] / MemoryManager.unit
            self.logger.success(f'Free CudaMemory {self.gmem_start:.2f}G - > {mem_end:.2f}G')

        self.time_costs.append(time_cost)
        if self.paragraph is not None:
            self.paragraph.__exit__(exc_type, exc_value, exc_traceback)

    def __bool__(self):
        return bool(self.time_costs)
    def update(self , title : str | None = None):
        if title is not None:
            self.title = title
        return self
    @property
    def time_cost(self) -> float:
        return sum(self.time_costs)
    @property
    def avg_time_cost(self) -> float:
        count = len(self.time_costs)
        total_time = sum(self.time_costs)
        return total_time / count if count > 0 else 0.
    @property
    def count(self) -> int:
        return len(self.time_costs)
    def __call__(self , func : Callable):
        @wraps(func)
        def wrapper(*args , **kwargs):
            with self:
                return func(*args , **kwargs)
        return wrapper

class gpTimer(Base.BoundLogger):
    """
    ------------------------ gp timers ------------------------
    includes:
        PTimer     : record a process and its time cost
        AccTimer   : record a series of time costs, can average later
        EmptyTimer : do nothing
    """
    _instance = None
    _primas_decorated = False
    def __new__(cls , *args , **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self , record = False , * , indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs) -> None:
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.initiate(record)

    @property
    def initiated(self) -> bool:
        return hasattr(self , 'recording')

    def initiate(self , record = False) -> None:
        if self.initiated:
            return
        self.recording = record
        self.timers : dict[str, dict[str, AccTimer]] = {}

    def __repr__(self):
        return f'{self.__class__.__name__}(timers={self.timers})'
    def __bool__(self): 
        return self.recording
    def timer(self , category : str , key : str , title : str = '' , memory_check = False , 
              timer_level : TimerLevel = 3) -> AccTimer:
        if category not in self.timers.keys():
            self.timers[category] = {}
        if key not in self.timers[category].keys():
            self.timers[category][key] = AccTimer(key, title = title, memory_check = memory_check, timer_level = timer_level, vb_level = self.vb_level)
        return self.timers[category][key].update(title)
 
    def time_table(self):
        if not self:
            return pd.DataFrame()
        times : list[tuple[str , str , float , float , int]] = []
        [times.append((cat , k , v.time_cost , v.avg_time_cost , v.count)) for cat , timers in self.timers.items() for k,v in timers.items() if v]
        
        df = pd.DataFrame(times, columns=['category' , 'name', 'total_time', 'avg_time', 'count'])
        display_kwargs : dict[str, Any] = {'display.float_format': '{:.4f}'.format}
        self.logger.display(df , title = 'Timer Table:' , **display_kwargs)
        return df

    def decorate_primas(self):
        assert not self._primas_decorated , 'Primas already decorated'
        if not self:
            return 
        for prim_name in primas.all_prim_names():
            new_prim = self.timer(prim_name , 'prima')(getattr(primas , prim_name))
            setattr(primas , prim_name , new_prim)
        self._primas_decorated = True

    def revert_primas(self):
        if not self:
            return 
        for prim_name in primas.all_prim_names():
            setattr(primas , prim_name , primas.PrimTool.registry[prim_name])
        self._primas_decorated = False