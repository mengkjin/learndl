"""
Base factor updater class for the project
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from collections import Counter, defaultdict
import json
from time import monotonic
from functools import cached_property
from typing import Any
from collections.abc import Generator

from src.proj import CALENDAR , Const , Base
from src.proj.util.functional.parallel import parallel, parallel_method
from src.proj.util.filesys.ttl_cache import DiskTTLCache
from src.data import DATAVENDOR

from .factor_calc import FactorCalculator, stats_mature_dates
from .factor_families import factor_family, group_factor_families
from .family_timings import ExecutionMode, FamilyTimings, TimingEstimates
from .update_jobs import (
    BaseUpdateJob, BaseUpdateJobList, JobChunkReport, UpdateJobDate, UpdateJobAll, UpdateJobStats,
    run_job_chunk_payload ,
)

__all__ = ['StockFactorUpdater' , 'MarketFactorUpdater' , 'AffiliateFactorUpdater' , 'PoolingFactorUpdater' , 'FactorStatsUpdater']

def _worker_limit(multiple_dates: bool) -> int:
    limit_key = 'max_workers' if multiple_dates else 'min_workers'
    return int(Const.Factor.UPDATE.get(f'update_groups_multiprocessing/{limit_key}'))


class BaseFactorUpdater(Base.BasicUpdater , metaclass=Base.Singleton):
    """manager of factor update jobs"""
    update_type : Base.lit.FactorMetaType | Base.lit.FactorStatsType

    def __init__(self , * , indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.jobs = BaseUpdateJobList(f'{self.name} Factor Jobs')
    
    def __repr__(self):
        n_jobs = len(self.jobs) if self.jobs is not None else 0
        return f'{self.name}({n_jobs} jobs)'

    @classmethod
    def parse_update_input(cls , *args , missing_since : int | None = None, **kwargs) -> dict[str , Any]:
        parsed = super().parse_update_input(*args , **kwargs) | {'all' : True}
        # Bound automatic missing-date discovery, including statistics, before jobs are built.
        if missing_since is not None and not parsed['overwrite']:
            parsed['start'] = max(parsed['start'], missing_since)
        return parsed

    @classmethod
    def proceed_update(
        cls , start : int | None = None , end : int | None = None , all : bool = True , overwrite : bool = False , timeout : int = -1 , **kwargs
    ) -> Base.UpdateFlag:
        updater = cls()
        return updater.process_jobs(start = start , end = end , all = all , overwrite = overwrite , timeout = timeout , **kwargs)
     
    @classmethod
    def fix(cls , factors : Base.alias.NamesType , start : int | None = None , end : int | None = None , timeout : int = -1 , **kwargs) -> Base.UpdateFlag:
        factors = Base.ensure_name_list(factors , [])
        if not factors:
            cls.logger.alert2('No factors to fix!')
        factors = [factor for factor in cls.factors() if factor in factors]
        if factors:
            updater = cls()
            updater.logger.note(f'Fixing {factors} from {start} to {end}!')
            return updater.process_jobs(selected_factors = factors , overwrite = True , start = start , end = end , timeout = timeout)
        return Base.UpdateFlag.SKIPPED

    @cached_property
    def groups_multiprocessing(self) -> bool:
        return Const.Factor.UPDATE.get(f'update_groups_multiprocessing/{self.update_type}')

    @cached_property
    def jobs_multithreading(self) -> bool:
        return not self.groups_multiprocessing and Const.Factor.UPDATE.get(f'update_jobs_multithreading')

    @property
    def name(self) -> str:
        """name of the updater"""
        return self.__class__.__name__

    @classmethod
    def calculators(cls , all = True , selected_factors : Base.alias.NamesType = None , updatable = True , **kwargs) -> list[FactorCalculator]:
        """get all calculators"""
        if cls.update_type == 'stats':
            kwargs = kwargs | {'is_market' : False}
        else:
            kwargs = kwargs | {'meta_type' : cls.update_type}
        return list(FactorCalculator.iter(all , selected_factors , updatable = updatable , **kwargs))

    @classmethod
    def factors(cls) -> list[str]:
        """get all factors"""
        return [calc.factor_name for calc in cls.calculators()]

    def collect_jobs(
        self , start : int | None = None , end : int | None = None , 
        all = True , selected_factors : Base.alias.NamesType = None ,
        overwrite = False , **kwargs
    ) -> None:
        """
        collect FactorCalculator jobs for all factors between start and end date
        """
        self.jobs.clear()
        if start is not None and end is not None and start > end:
            raise ValueError(f'Factor update start {start} exceeds end {end}')
        full_discovery = all and not selected_factors and not kwargs and start is None and end is None
        record_entry = DiskTTLCache.get('daily_update', f'{self.name}_empty_jobs') if full_discovery else None
        if not overwrite and record_entry and record_entry.valid_value:
            self.logger.skipping(f'There is no {self.name} Jobs to Proceed ({record_entry.time_str}) ...' , idt = 1 , vb = 1)
            return
        
        if end is None: 
            end = min(CALENDAR.updated() , Const.Factor.UPDATE.end)

        for calc in self.calculators(all , selected_factors , **kwargs):
            if self.update_type in ['affiliate']:
                ...
            elif self.update_type in ['market' , 'pooling']:
                target_dates = calc.target_dates(start , end , overwrite = overwrite)
                if len(target_dates) > 0:
                    self.jobs.append(UpdateJobAll(calc, start, end, overwrite, dates=target_dates, indent = self.indent + 2 , vb_level = self.vb_level + 2))
            elif self.update_type in ['stock']:
                target_dates = calc.target_dates(start , end , overwrite = overwrite)
                for date in target_dates:
                    self.jobs.append(UpdateJobDate(calc , date , overwrite , indent = self.indent + 2 , vb_level = self.vb_level + 4))
            elif self.update_type == 'stats':
                target_dates = calc.stats_target_dates(start , end , overwrite)
                for stats_type , dates in target_dates.items():
                    for year in np.unique(dates.dates // 10000):
                        self.jobs.append(UpdateJobStats(calc , stats_type , year , dates.dates , overwrite , indent = self.indent + 2 , vb_level = self.vb_level + 4))
            else:
                raise ValueError(f'Invalid update type: {self.update_type}')
        self.jobs.sort_jobs()

        if self.jobs:
            self.logger.success(f'Collecting {len(self.jobs)} Jobs for {self.name}' , idt = 1 , vb = 1)
        else:
            self.logger.skipping(f'There is no {self.name} Jobs to Proceed...' , idt = 1 , vb = 1)
            if not overwrite and record_entry is not None:
                record_entry.put(True, ttl_hours=8)
        
    def preview_jobs(self , start : int | None = None , end : int | None = None , 
                     all = True , selected_factors : Base.alias.NamesType = None ,
                     overwrite = False , **kwargs) -> None:
        """preview update jobs for all factors between start and end date"""
        self.collect_jobs(start , end , all , selected_factors , overwrite = overwrite, **kwargs)
        [job.preview() for job in self.jobs]

    def after_process_jobs(self , **kwargs) -> Base.UpdateFlag:
        """after process jobs"""
        failed_jobs = [job for job in self.jobs if not job.done]
        if failed_jobs:
            if len(failed_jobs) <= 10:
                self.logger.alert1(f'Remaining Failed Jobs: {failed_jobs}', idt = 1 , vb = 1)
            else:
                self.logger.alert1(f'Remaining {len(failed_jobs)} Jobs Failed: [{str(failed_jobs[:10])[:-1]},...]', idt = 1 , vb = 1)
            flag = Base.UpdateFlag.FAILED
        elif len(self.jobs) > 0:
            self.logger.success(f'All {len(self.jobs)} Jobs are Processed Successfully!' , idt = 1 , vb = 1)
            flag = Base.UpdateFlag.SUCCESS
        else:
            flag = Base.UpdateFlag.SKIPPED
        return flag

    def _log_target_dates(self, start: int | None, end: int | None, overwrite: bool) -> None:
        cutoff = int(end if end is not None else min(CALENDAR.updated(), Const.Factor.UPDATE.end))
        if self.update_type == 'stats':
            periods = {str(name): min(day, cutoff) for name, day in stats_mature_dates().items()}
        else:
            periods = {'values': cutoff}
        targets: dict[str, Counter[int]] = {name: Counter() for name in periods}
        for job in self.jobs:
            kind = job.stats_type if isinstance(job, UpdateJobStats) else 'values'
            targets[kind].update(int(day) for day in job.dates())
        summary = {name: dict(cutoff=day, current=targets[name][day],
                              earlier=sum(count for date, count in targets[name].items() if date < day),
                              dates=dict(sorted(targets[name].items()))) for name, day in periods.items()}
        mode = 'overwrite' if overwrite else 'missing'
        self.logger.stdout(f'Factor plan | stage={self.update_type} | mode={mode} | search={start}..{cutoff} | '
                           f'jobs={len(self.jobs)} | targets={json.dumps(summary, separators=(",", ":"))}', idt=1, vb=1)

    def process_jobs(self , start : int | None = None , end : int | None = None , 
                     all = True , selected_factors : Base.alias.NamesType = None ,
                     overwrite = False , timeout : float = -1 , **kwargs) -> Base.UpdateFlag:
        """
        update update jobs for all factors between start and end date
        default behavior is to collect jobs first to find all FactorCalculators then update one by one
        timeout : timeout for processing jobs in hours , if <= 0 , no timeout
        """
        started = monotonic()
        discovered_at: float | None = None
        processing_at: float | None = None
        result: Base.UpdateFlag | None = None
        try:
            self.collect_jobs(start, end, all, selected_factors, overwrite)
            discovered_at = monotonic()
            if self.update_type == 'stock':
                self.logger.stdout(f'Stock factor task discovery took {discovered_at - started:.2f}s', idt=1, vb=1)
            self._log_target_dates(start, end, overwrite)
            processing_at = monotonic()
            result = self.process_collected_jobs(timeout)
            return result
        finally:
            finished = monotonic()
            discovery = (finished if discovered_at is None else discovered_at) - started
            elapsed = 0.0 if processing_at is None else finished - processing_at
            status = result.value if result is not None else 'error'
            self.logger.stdout(f'Factor stage | stage={self.update_type} | discovery_s={discovery:.2f} | '
                               f'processing_s={elapsed:.2f} | status={status}', idt=1, vb=1)

    def process_collected_jobs(self, timeout: float = -1) -> Base.UpdateFlag:
        """Execute the already collected inventory without discovering other jobs."""
        deadline = monotonic() + timeout * 3600 if timeout > 0 else None
        for level, level_jobs in self.leveled_jobs():
            remaining = (deadline - monotonic()) / 3600 if deadline is not None else -1
            if deadline is not None and remaining <= 0:
                break
            self.process_level_jobs(level, level_jobs, timeout=remaining)

        flag = self.after_process_jobs()
        return flag

    def leveled_jobs(self) -> Generator[tuple[str, BaseUpdateJobList]]:
        """group jobs by level"""
        for level in self.jobs.levels():
            yield level , self.jobs.filter_jobs(level = level)
    
    def grouped_jobs(self , level : str , level_jobs : BaseUpdateJobList , **kwargs) -> dict[str , BaseUpdateJobList]:
        """
        group jobs by specified rules of a given level
        eg. for stock factor updater, level = 'level1' , factor_name = 'factor1'
        groups = sorted(set((job.level , job.factor_name) for job in cls.jobs))
        for level , factor_name in groups:
            yield (level , factor_name) , cls.filter_jobs(cls.jobs , level = level , factor_name = factor_name)
        """
        raise NotImplementedError(f'grouped_jobs is not implemented for {self.name}')

    def process_level_jobs(self ,
        level : str , level_jobs : BaseUpdateJobList ,
        timeout : float = -1 , **kwargs
    ) -> None:
        self.logger.stdout(f'Updating level {level} : ' + (f'{len(level_jobs)} factors' if len(level_jobs) > 8 else str(level_jobs)) , idt = 2 , vb = 2)
        assert not self.groups_multiprocessing or not self.jobs_multithreading , 'groups_multiprocessing and multithreading cannot be used together'
        deadline = monotonic() + timeout * 3600 if timeout > 0 else None

        def time_left() -> float:
            return (deadline - monotonic()) / 3600 if deadline is not None else -1

        group_jobs = self.grouped_jobs(level, level_jobs, multithreading=self.jobs_multithreading,
                                       indent=self.indent + 3, vb_level=self.vb_level + 4)
        results: dict[str, JobChunkReport] = {}
        if self.groups_multiprocessing and parallel_method('process', len(group_jobs)) == 2:
            # Payloads carry job specs, so calculators and shared inputs stay in their own process.
            DATAVENDOR.data_storage_control()
            remaining = time_left()
            if deadline is None or remaining > 0:
                process_inputs = {name: (run_job_chunk_payload, [chunk.to_payload(deadline=deadline)])
                                  for name, chunk in group_jobs.items()}
                results = parallel(process_inputs, method='process', timeout=remaining,
                                   indent=self.indent + 2, capture_mp_output=True)
                for name, report in results.items():
                    group_jobs[name].apply_report(report)
        else:
            for name, chunk in group_jobs.items():
                remaining = time_left()
                if deadline is not None and remaining <= 0:
                    break
                report = chunk.process(deadline=deadline)
                chunk.apply_report(report)
                results[name] = report

        if self.update_type == 'stock' and results:
            FamilyTimings().record([sample for report in results.values() for sample in report['timings']])
            slowest = max(results, key=lambda name: results[name]['elapsed_seconds'])
            for name, report in results.items():
                estimate = group_jobs[name].estimated_seconds
                actual = report['elapsed_seconds']
                self.logger.stdout(f'{name}: estimated work {estimate:.2f}s, elapsed {actual:.2f}s',
                                   idt=3, vb=1)
            self.logger.stdout(f'Stock level {level} slowest chunk: {slowest}', idt=2, vb=1)

    def eval_coverage(self , selected_factors : Base.alias.NamesType = None , **kwargs) -> pd.DataFrame:
        """
        update update jobs for all factors between start and end date
        **kwargs:
            factor_name : str | None = None
            level : str | None = None 
            file_name : str | None = None
            category0 : str | None = None 
            category1 : str | None = None 
        """
        dfs : list[pd.DataFrame] = []

        def load_fac(calc : FactorCalculator , date : int):
            factor = calc.eval_factor(date)
            valid_count = factor.loc[:,calc.factor_name].notna().sum()
            return pd.DataFrame({'factor' : [calc.factor_name] , 'date' : [date] , 'valid_count' : [valid_count]})
            
        for calc in self.calculators(selected_factors = selected_factors , **kwargs):
            dates = calc.stored_dates()
            calls = {date:(load_fac , {'calc' : calc , 'date' : date}) for date in dates}
            factor_coverage = parallel(calls , method = self.jobs_multithreading)
            dfs.extend(list(factor_coverage.values()))

        df = pd.concat(dfs)
        grouped = df.groupby(by='factor')
        stats : dict[str , pd.Series | Any] = {}
        stats['mean'] = grouped.mean()['valid_count']
        stats['min'] = grouped.min()['valid_count']
        stats['max'] = grouped.max()['valid_count']
        stats['std'] = grouped.std()['valid_count']
        agg = pd.concat([stats[key].rename(key) for key in stats.keys()], axis = 1)
        df.to_excel('factor_coverage.xlsx' , sheet_name='full coverage')
        agg.to_excel('factor_coverage_agg.xlsx' , sheet_name='coverage_agg_stats')
        return df

class StockFactorUpdater(BaseFactorUpdater):
    """Schedule single-date updates using family timings within each stock factor level."""
    update_type = 'stock'

    def grouped_jobs(self, level: str, level_jobs: BaseUpdateJobList, **kwargs) -> dict[str, BaseUpdateJobList]:
        by_date: dict[int, list[BaseUpdateJob]] = defaultdict(list)
        for job in level_jobs:
            assert isinstance(job, UpdateJobDate)
            by_date[int(job.date)].append(job)
        if not by_date:
            return {}

        days = {date: group_factor_families(by_date[date], lambda job: job.factor_name) for date in sorted(by_date)}
        multiple_dates = len(days) > 1
        unit_count = len(days) if multiple_dates else len(next(iter(days.values())))
        limit = min(unit_count, max(1, _worker_limit(multiple_dates)))
        use_processes = self.groups_multiprocessing and parallel_method('process', limit) == 2
        chunk_count = limit if use_processes else 1

        singleton_fingerprints = {
            family.fingerprint
            for name, calc in FactorCalculator.registry.items()
            if calc.meta_type == 'stock' and calc.level == level
            if len((family := factor_family(name)).members) == 1
        }
        history = FamilyTimings()
        estimates: dict[ExecutionMode, TimingEstimates] = {}
        units: list[tuple[float, int, str, list[BaseUpdateJob]]] = []
        for date, families in days.items():
            mode: ExecutionMode = 'serial'
            if use_processes:
                mode = 'process'
            elif parallel_method(self.jobs_multithreading, len(families)) == 1:
                mode = 'thread'
            if mode not in estimates:
                estimates[mode] = history.estimates(level, mode, singleton_fingerprints)
            means, fallback = estimates[mode]
            day_seconds = 0.0
            for family, jobs in families.items():
                members = tuple(sorted(job.factor_name for job in jobs))
                seconds = means.get((family.fingerprint, members), fallback * len(jobs))
                if multiple_dates:
                    day_seconds += seconds
                else:
                    units.append((seconds, date, family.name, jobs))
            if multiple_dates:
                units.append((day_seconds, date, '', by_date[date]))

        chunks = [BaseUpdateJobList(f'{self.name}(level={level},chunk={i + 1}/{chunk_count})', **kwargs)
                  for i in range(chunk_count)]
        if 'thread' in estimates:
            chunks[0].thread_estimates = estimates['thread']
        for seconds, _, _, jobs in sorted(units, key=lambda unit: (-unit[0], unit[1], unit[2])):
            chunk = min(chunks, key=lambda item: (item.estimated_seconds, len(item)))
            chunk.extend(jobs)
            chunk.estimated_seconds += seconds
        return {chunk.name: chunk for chunk in chunks}


class MarketFactorUpdater(BaseFactorUpdater):
    """manager of market factor update jobs"""
    update_type = 'market'

    def grouped_jobs(self , level : str , level_jobs : BaseUpdateJobList , **kwargs) -> dict[str , BaseUpdateJobList]:
        """group jobs by level and date"""
        ret = {}
        for job in level_jobs:
            chunk_jobs = BaseUpdateJobList(f'{self.name}(level={level},factor={job.factor_name})' , [job] , **kwargs)
            ret[chunk_jobs.name] = chunk_jobs
        return ret

class PoolingFactorUpdater(BaseFactorUpdater):
    """manager of pooling factor update jobs"""
    update_type = 'pooling'

    def grouped_jobs(self , level : str , level_jobs : BaseUpdateJobList , **kwargs) -> dict[str , BaseUpdateJobList]:
        """group jobs by level and factor_name"""
        ret = {}
        for job in level_jobs:
            chunk_jobs = BaseUpdateJobList(f'{self.name}(level={level},factor={job.factor_name})' , [job] , **kwargs)
            ret[chunk_jobs.name] = chunk_jobs
        return ret
        
class AffiliateFactorUpdater(BaseFactorUpdater):
    """manager of affiliate factor update jobs"""
    update_type = 'affiliate'

    def grouped_jobs(self , level : str , level_jobs : BaseUpdateJobList , **kwargs) -> dict[str , BaseUpdateJobList]:
        """group jobs by level and factor_name"""
        ret = {}
        for job in level_jobs:
            chunk_jobs = BaseUpdateJobList(f'{self.name}(level={level},factor={job.factor_name})' , [job] , **kwargs)
            ret[chunk_jobs.name] = chunk_jobs
        return ret

class FactorStatsUpdater(BaseFactorUpdater):
    """manager of factor stats update jobs"""
    update_type = 'stats'

    @cached_property
    def groups_multiprocessing(self) -> bool:
        """factor stats update does not support multiprocessing, always return False"""
        return False

    @cached_property
    def jobs_multithreading(self) -> int:
        """factor stats update does not support multithreading, always return True for jobs_multithreading"""
        return True

    def grouped_jobs(self , level : str , level_jobs : BaseUpdateJobList , **kwargs) -> dict[str , BaseUpdateJobList]:
        """group jobs by level and date"""
        assert not self.groups_multiprocessing , 'factor stats update does not support multiprocessing'
        year_jobs = level_jobs.split_by(split_keys = ['year'])
        ret = {}
        for (year,) , jobs in year_jobs.items():
            chunk_jobs = jobs.with_name(f'{self.name}(level={level},year={year})').with_kwargs(**kwargs)
            ret[chunk_jobs.name] = chunk_jobs
        return ret
