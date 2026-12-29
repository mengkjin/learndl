"""
Orchestrator for crawling exchange disclosure announcements.

Uses rotating proxies to fetch Shanghai, Shenzhen and Beijing exchange
metadata. Daily updates remember unfinished partitions for serial recovery.
"""
from __future__ import annotations
import asyncio
import portalocker
from collections import defaultdict
from typing import Any

from src.proj import MACHINE , Base
from src.proj.util.web.proxy import ProxyAPI , ProxyVerifier
from src.proj.util.web.proxy.caller import ProxyCallerList
from src.proj.util.web.proxy.ppool import AsyncAdaptiveProxyPool , UrlsType

from .const import ExchangeType
from .fetcher_task import FetcherTask
from .recovery import DailyRecovery, announcement_lock, current_recovery
from .async_race import AsyncProxyRaceExecutor
from .util import CrawlerLogger

__all__ = ["AnnouncementAgent"]

class AnnouncementAgent(Base.BasicUpdater , Base.SelectiveUpdateSupport):
    """
    Crawl and incrementally update exchange announcement metadata.

    Uses ``FetcherTask`` for per-date HTTP fetches and ``ProxyCallerList``
    for rotating proxy management.
    """
    ACCEPTABLE_UPDATE_TYPES = (Base.UpdateType.UPDATE, Base.UpdateType.ROLLBACK, Base.UpdateType.RECALC)
    START_DATE = 20160101 if MACHINE.cuda_server else 20250101
    SELECTION_PREFIX = 'announcement'

    @classmethod
    def selection_tree(cls) -> Base.UpdateMenuNode:
        return Base.UpdateMenuNode(
            label = 'Announcement' ,
            help = 'Exchange disclosure announcement crawler' ,
            children = [
                Base.UpdateMenuNode(
                    label = exchange.value.upper() ,
                    key = f'{cls.SELECTION_PREFIX}.{exchange.value}' ,
                    help = f'Crawl {exchange.value} announcements' ,
                )
                for exchange in ExchangeType
            ] ,
        )

    @classmethod
    def selective_update(
        cls ,
        selection ,
        * ,
        force : bool = False ,
        start : int | None = None ,
        end : int | None = None ,
        **kwargs ,
    ) -> Base.UpdateFlag:
        prefix = f'{cls.SELECTION_PREFIX}.'
        exchanges = [key[len(prefix):] for key in selection if key.startswith(prefix)]
        if not exchanges:
            return Base.UpdateFlag.SKIPPED
        force , start , end = Base.resolve_force_range(
            force , start , end , key = 'crawler_announcement')
        if force:
            assert start is not None and end is not None
            return cls.recalculate(start , end , exchanges = exchanges , **kwargs)
        return cls.update(exchanges = exchanges , **kwargs)

    @classmethod
    def parse_update_input(cls , *args , **kwargs) -> dict[str , Any]:
        return super().parse_update_input(*args , key='crawler_announcement' , **kwargs)

    @classmethod
    def proceed_update(
        cls , start : int , end : int , overwrite : bool , * ,
        workers: int = 10, force_update: int = 0,
        exchanges : list[str] | None = None , **kwargs
    ) -> Base.UpdateFlag:        
        flag = cls.run_with_proxy_async(
            start, end, redownload = overwrite , 
            force_update = force_update , workers = workers, 
            fallback_to_raw_ip = False, exchanges = exchanges , **kwargs)
        return flag

    @classmethod
    def prepare_proxies(cls):
        """verify the proxies"""
        with cls.logger.paragraph(f"Prepare Proxies", level = 1, vb = 1):
            for url in ExchangeType.all_urls():
                ProxyAPI.get_working_proxies(url, timeout=8.0,  workers=50)
        cls.logger.display(ProxyVerifier.stats() , vb = 1)

    @classmethod
    def get_proxy_pool(cls , urls : UrlsType = list(ExchangeType.all_urls()) , go_with_cached_proxies = False):
        """get the ProxyPool(AutoRefreshProxyPool)"""
        with cls.logger.timer(f"Warmup ProxyPool", idt = 1, vb = 1) as timer:
            proxy_pool = ProxyAPI.get_proxy_pool(urls , go_with_cached_proxies=go_with_cached_proxies)
            timer.add_key_suffix(f" found proxies {proxy_pool.num_proxies}")
            timer.set_printer('success')
        return proxy_pool

    @classmethod
    def get_async_proxy_pool(cls, urls: UrlsType = list(ExchangeType.all_urls()), go_with_cached_proxies: bool = False):
        with cls.logger.timer(f"Warmup AsyncProxyPool", idt = 1, vb = 1) as timer:
            proxy_pool = AsyncAdaptiveProxyPool(urls, go_with_cached_proxies=go_with_cached_proxies)
            timer.add_key_suffix(f" found proxies {proxy_pool.num_proxies}")
            timer.set_printer('success')
        return proxy_pool

    @classmethod
    def get_proxy_caller_list(
        cls , start: int, end: int, step: int = 1, redownload: bool = False , * , force_update: int = 0,
        use_proxy = True , go_with_cached_proxies = False, ignore_proxy_threshold : int = 0 ,
        exchanges : list[str] | None = None ,
    ) -> ProxyCallerList:
        tasks = FetcherTask.tasks_flat(
            start, end, step, redownload , force_update=force_update , exchanges = exchanges)
        if tasks:
            min_date = min(task.start for task in tasks)
            max_date = max(task.end for task in tasks)
            cls.logger.stdout(f"Total Announcement Clawing Tasks: {len(tasks)} at {min_date}~{max_date} for 3 exchanges" , idt = 1, vb = 1)
        else:
            return ProxyCallerList([])
        unique_urls = set([task.url for task in tasks])
        if use_proxy:
            target_urls = [url for url in unique_urls if sum(task.url == url for task in tasks) > ignore_proxy_threshold]
        else:
            target_urls = []
        proxy_pool = cls.get_proxy_pool(target_urls, go_with_cached_proxies)
        caller_list = ProxyCallerList({task.title: task.to_proxy_caller(proxy_pool) for task in tasks} , pool = proxy_pool)
        return caller_list

    @classmethod
    def run_with_proxy(
        cls , start: int, end: int, step: int = 1, redownload: bool = False , * , 
        force_update: int = 0, go_with_cached_proxies: bool = False,
        workers: int = 10, fallback_to_raw_ip : bool = False ,
        use_async: bool = False, race_ratio: float = 0.5, min_race_tasks: int = 2,
        max_replicas_per_task: int = 5, max_total_inflight_per_exchange: int = 20 , **kwargs
    ) -> Base.UpdateFlag:
        """parallel run all announcement tasks"""
        if use_async:
            return cls.run_with_proxy_async(
                start, end, step=step, redownload=redownload, force_update=force_update,
                go_with_cached_proxies=go_with_cached_proxies, workers=workers,
                fallback_to_raw_ip=fallback_to_raw_ip, 
                race_ratio=race_ratio, min_race_tasks=min_race_tasks,
                max_replicas_per_task=max_replicas_per_task,
                max_total_inflight_per_exchange=max_total_inflight_per_exchange,
                exchanges=kwargs.get('exchanges'),
            )
        try:
            with announcement_lock():
                caller_list = cls.get_proxy_caller_list(
                    start, end, step, redownload, force_update=force_update, use_proxy = True,
                    go_with_cached_proxies = go_with_cached_proxies,
                    exchanges = kwargs.get('exchanges'))
                if caller_list:
                    results = caller_list.execute_with_partition(max_workers=min(max(1, workers), 50) , fallback_to_raw_ip=fallback_to_raw_ip)
                    if len(results) == len(caller_list) and all(result is True for result in results):
                        return Base.UpdateFlag.SUCCESS
                    return Base.UpdateFlag.FAILED
                else:
                    return Base.UpdateFlag.SKIPPED
        except portalocker.exceptions.LockException:
            cls.logger.warning('Another announcement download is active, skipping this request')
            return Base.UpdateFlag.FAILED

    @classmethod
    async def _run_with_proxy_async(
        cls,
        start: int,
        end: int,
        step: int = 1,
        redownload: bool = False,
        *,
        force_update: int = 0,
        go_with_cached_proxies: bool = False,
        workers: int = 10,
        race_ratio: float = 0.5,
        min_race_tasks: int = 2,
        max_replicas_per_task: int = 5,
        max_total_inflight_per_exchange: int = 20,
        exchanges: list[str] | None = None,
        recovery: DailyRecovery | None = None,
        **kwargs,
    ) -> Base.UpdateFlag:
        tasks = FetcherTask.tasks_flat(
            start, end, step, redownload , force_update=force_update , exchanges = exchanges)
        if tasks:
            min_date = min(task.start for task in tasks)
            max_date = max(task.end for task in tasks)
            cls.logger.stdout(f"Total Announcement Clawing Tasks: {len(tasks)} at {min_date}~{max_date} for 3 exchanges" , idt = 1, vb = 1)
        else:
            return Base.UpdateFlag.SKIPPED
        grouped_tasks: dict[str, list[FetcherTask]] = defaultdict(list)
        for task in tasks:
            grouped_tasks[task.exchange].append(task)
        target_urls = sorted({task.url for task in tasks})
        if recovery is not None:
            recovery.pending = {task.title: task for task in tasks}
        proxy_pool = cls.get_async_proxy_pool(target_urls, go_with_cached_proxies=go_with_cached_proxies)
        if recovery is not None:
            recovery.pool = proxy_pool
        refresh_rounds = MACHINE.preference('project', 'announcement_race_refresh_rounds', default=3)
        if type(refresh_rounds) is not int or refresh_rounds < 0:
            cls.logger.warning('Invalid announcement_race_refresh_rounds, using 3')
            refresh_rounds = 3

        async def run_one_exchange(exchange: str, ex_tasks: list[FetcherTask]):
            executor = AsyncProxyRaceExecutor(
                proxy_pool,
                race_ratio=race_ratio,
                min_race_tasks=min_race_tasks,
                max_replicas_per_task=max_replicas_per_task,
                max_total_inflight_per_exchange=max_total_inflight_per_exchange,
                max_refresh_rounds=refresh_rounds,
            )
            CrawlerLogger.stdout(f"[async-race] Running {exchange} with {len(ex_tasks)} tasks and {workers} workers")
            ex_result = await executor.run_exchange_tasks(ex_tasks, workers=min(max(1, workers), 50))
            if recovery is not None:
                recovery.tried.update(ex_result.get('tried_proxies', {}))
            for task in ex_tasks:
                payload = ex_result["results"].get(task.title)
                if payload is None:
                    continue
                task_key = f"{task.start}_{task.end}_{task.exchange}"
                task.persist_payload(payload)
                if recovery is not None:
                    recovery.pending.pop(task.title, None)
                    if recovery is current_recovery.get() and task.start == end and task.added is not None:
                        recovery.updated[task.title] = task.exporter.stamp(end), task.added
                winner_attempt = ex_result.get("winner_attempt", {}).get(task.title)
                task.exporter.cleanup_temp_attempts(task_key)
                CrawlerLogger.success(
                    f"[crawler-task-finished] task={task.title} persisted_rows={len(payload)} winner={winner_attempt}",
                )
            if ex_result["errors"]:
                CrawlerLogger.alert(f"{exchange} async crawl has {len(ex_result['errors'])} failed tasks")
            return ex_result["ok"]

        exchange_results = await asyncio.gather(
            *(run_one_exchange(exchange, ex_tasks) for exchange, ex_tasks in grouped_tasks.items()),
            return_exceptions=True,
        )
        for result in exchange_results:
            if isinstance(result, BaseException):
                raise result
        return Base.UpdateFlag.SUCCESS if all(exchange_results) else Base.UpdateFlag.FAILED

    @classmethod
    def run_with_proxy_async(
        cls,
        start: int,
        end: int,
        step: int = 1,
        redownload: bool = False,
        *,
        force_update: int = 0,
        go_with_cached_proxies: bool = False,
        workers: int = 10,
        fallback_to_raw_ip: bool = False,
        race_ratio: float = 0.5,
        min_race_tasks: int = 2,
        max_replicas_per_task: int = 5,
        max_total_inflight_per_exchange: int = 20,
        exchanges: list[str] | None = None,
        **kwargs,
    ) -> Base.UpdateFlag:
        try:
            with announcement_lock():
                if fallback_to_raw_ip:
                    cls.logger.alert1("fallback_to_raw_ip is ignored in async mode")
                return asyncio.run(
                    cls._run_with_proxy_async(
                        start, end, step=step, redownload=redownload, force_update=force_update,
                        go_with_cached_proxies=go_with_cached_proxies, workers=workers,
                        race_ratio=race_ratio, min_race_tasks=min_race_tasks,
                        max_replicas_per_task=max_replicas_per_task,
                        max_total_inflight_per_exchange=max_total_inflight_per_exchange,
                        exchanges=exchanges,
                        **kwargs,
                    )
                )
        except portalocker.exceptions.LockException:
            cls.logger.warning('Another announcement download is active, skipping this request')
            return Base.UpdateFlag.FAILED
