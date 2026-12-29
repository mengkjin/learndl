"""Adaptive proxy pool: fetch, verify, refresh, and serve URLs for crawlers."""
from __future__ import annotations
import asyncio
import random
import threading
import time

from datetime import datetime , timedelta
from typing import Literal , TypeAlias
from collections.abc import Collection, Iterable

from src.proj.core import lit
from src.proj.env import Proj
from src.proj.bases import BoundLogger , ArrayLike , ensure_name_list
from .core import Proxy , ProxySet , ProxyStats , ProxyStatsSet
from .verifier import ProxyVerifier
from .finder import FreeProxyFinder as ProxyFinder
from .cache import ProxyCache
from .caller import ProxyCallerList , ProxyCallerInput

__all__ = [
    'WorkingProxies' , 'ProxyStatsSetURL' , 
    'ProxyPool' , 'AdaptiveProxyPool' , 
    'AsyncProxyPool' , 'AsyncAdaptiveProxyPool'
]

strProxy : TypeAlias = 'str | Proxy'
UrlsType : TypeAlias = ArrayLike[str] | str
DetailLevel : TypeAlias = Literal['all','none','simple']

class WorkingProxies(BoundLogger):
    TEST_PROXIES = ProxySet(["http://1.2.3.4:8080", "http://5.6.7.8:3128", "http://9.10.11.12:9999", "http://4.4.4.4:8080", "http://5.5.5.5:3129"])
    @classmethod
    def get(
        cls, target_url: str , start_with: Iterable[strProxy] = () , * , 
        min_count: int = 5, max_round: int | None = None, timeout: float = 10.0, workers: int = 50,
        dummy: bool = False, go_with_cached_proxies: bool = False, detail_level: DetailLevel = 'all',
        fresh: bool = False,
    ) -> ProxySet:
        """
        Find verified proxy URLs. Fresh discovery skips the previous pool and earlier candidates.
        """
        if target_url == 'test':
            return cls.TEST_PROXIES
        
        cls.logger.stdout(f'Get working proxies for {target_url}' + (f' with dummy verification' if dummy else '') , idt = 1, vb_level = 0 if detail_level in ['all' , 'simple'] else 'max')
        finder = ProxyFinder()
        finder_use_cache = not fresh
        if max_round is None:
            max_round = 5 if fresh else 3
        seen_endpoints = {(proxy.host.casefold(), proxy.port) for proxy in ProxySet(start_with)} if fresh else set()
        timer_vb_level = 1 if detail_level == 'all' else 'max'
        for _ in range(1 if fresh else 2):
            verified_proxies = ProxySet()
            for round in range(1 if fresh else 0, max_round + 1):
                prefix = f'Round {round} '
                if len(verified_proxies) >= min_count:
                    break
                timer_find = cls.logger.timer(f'{prefix}{"Load" if round == 0 else "Find"} Proxies', idt = 1, vb_level = timer_vb_level)
                timer_quick = cls.logger.timer(f'{prefix}Quick Verify ({timeout/2:.1f}s) for {ProxyVerifier.QUICK_VERIFY_URL}', idt = 1, vb_level = timer_vb_level)
                timer_final = cls.logger.timer(f'{prefix}Final Verify ({timeout:.1f}s) for {target_url}', idt = 1, vb_level = timer_vb_level)
                with timer_find as timer:
                    if round == 0:
                        cands = ProxyCache.get_cached_proxies('all').extend(start_with)
                    else:
                        # for a url, the first time to find proxies can use cache of other urls, but the next time should not use cache
                        cands = finder.find(use_cache=finder_use_cache)
                        finder_use_cache = False
                    timer.add_key_suffix(f', get {len(cands)} proxy candidates')
                if fresh:
                    new_candidates: list[Proxy] = []
                    for proxy in cands:
                        endpoint = (proxy.host.casefold(), proxy.port)
                        if endpoint in seen_endpoints:
                            continue
                        seen_endpoints.add(endpoint)
                        new_candidates.append(proxy)
                    cls.logger.stdout(
                        f'Proxy refresh {target_url} round {round}/{max_round}: '
                        f'{len(cands)} candidates, {len(cands) - len(new_candidates)} repeats, '
                        f'{len(new_candidates)} new', idt=1, vb_level=0,
                    )
                    cands = ProxySet(new_candidates)
                if go_with_cached_proxies and round == 0:
                    return cands
                else:
                    cands = ProxyVerifier.unverified_proxies(target_url, cands)
                if not cands:
                    continue
                with timer_quick as timer:
                    passed_proxies = ProxyVerifier.parallel_verification(cands,ProxyVerifier.QUICK_VERIFY_URL,timeout,fast_test=True,workers=workers,dummy=dummy)
                    timer.add_key_suffix(f', {len(passed_proxies)}/{len(cands)} passed')
                if not passed_proxies:
                    continue
                with timer_final as timer:
                    final_proxies = ProxyVerifier.parallel_verification(passed_proxies,target_url,timeout,fast_test=False,workers=workers,dummy=dummy)
                    timer.add_key_suffix(f', {len(final_proxies)}/{len(passed_proxies)} passed')
                verified_proxies.extend(final_proxies)
            if verified_proxies:
                break
        if not dummy and verified_proxies:
            ProxyCache.update(target_url, verified_proxies)
        return verified_proxies

class ProxyStatsSetURL(ProxyStatsSet , BoundLogger):
    """ 
    Per-URL singleton :class:`ProxyStatsSet` with optional adaptive refresh.

    One instance is kept per target URL (singleton via ``__new__``). It tracks proxy health
    for that URL and can trigger background re-discovery when valid proxies run low.
    """

    _instances : dict[str, ProxyStatsSetURL] = {}

    def __new__(cls, *args, **kwargs):
        url = str(kwargs['url'])
        assert url , "not empty url is required"
        if url not in cls._instances:
            cls._instances[url] = super().__new__(cls)
        return cls._instances[url]

    def __init__(
        self , 
        proxies: Iterable[ProxyStats | strProxy] | None = None , source: str = 'unknown' , * , 
        url: str , adaptive: bool = False,
        refresh_interval: int = 5 , refresh_max_attempts: int = 10 , refresh_threshold: float = 0.2,
        go_with_cached_proxies: bool = False, indent : int = 0, vb_level : lit.VerbosityLevel = 1,
        **kwargs
    ):
        if getattr(self, '_inited', False):
            assert url == self.url , f"url is already set to {self.url} , and cannot be changed to {url}"
            if proxies is not None:
                self.extend(proxies)
            return

        super().__init__(proxies = proxies, source = source, indent = indent, vb_level = vb_level, **kwargs)
        self.set_url(url)
        self.adaptive = adaptive
        self.init_refresh_stats(refresh_interval=refresh_interval, refresh_max_attempts=refresh_max_attempts, refresh_threshold=refresh_threshold)
        self.initial_refresh(go_with_cached_proxies)
        self._inited = True

    def __bool__(self) -> bool:
        return not self.shutdown

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.url},{len(self.proxies)} proxies,{'adaptive' if self.adaptive else 'static'},refresh_attempt={self.refresh_attempt}/{self.refresh_max_attempts})"

    def init_refresh_stats(self , refresh_interval: int = 5 , refresh_max_attempts: int = 10 , refresh_threshold: float = 0.2):
        """Initialise adaptive-refresh counters and thresholds."""
        self.refresh_enabled = self.adaptive
        self.refresh_time = datetime.now()
        self.refresh_attempt = 0
        self.refresh_interval = refresh_interval
        self.refresh_max_attempts = refresh_max_attempts
        self.refresh_threshold = refresh_threshold

    def set_url(self, url: str):
        """Store the target URL for this proxy set (immutable after first assignment)."""
        assert not hasattr(self, '_url') , "url is already set"
        self._url = url
        return self

    @property
    def url(self) -> str:
        """The target URL this proxy set was created for."""
        return self._url

    @property
    def shutdown(self) -> bool:
        """Whether the proxy pool is shutdown"""
        return self.valid_count == 0 and not (self.adaptive and self.refresh_enabled)

    def check_validity(self) -> bool:
        """Return True if at least one valid proxy exists; log a one-time shutdown notice otherwise."""
        if self.shutdown:
            self.logger.only_once(f"ProxySet for URL {self.url} shutdown , all proxies are invalid and refresh is disabled" , object = self , mark = 'shutdown_info' , printer = 'alert2')
            return False
        return self.valid_count > 0

    def refresh_proxies(self, go_with_cached_proxies: bool = False, detail_level: DetailLevel = 'all',
                        *, fresh: bool = False):
        """Discover new working proxies and replace the invalid ones in the pool."""
        old_proxies = list(self.proxies) if fresh else [proxy for proxy in self.proxies if proxy.invalid]
        new_proxies = [
            ProxyStats(proxy) for proxy in 
            WorkingProxies.get(self.url, self.proxies, go_with_cached_proxies=go_with_cached_proxies,
                               detail_level=detail_level, fresh=fresh)
        ]
        self.proxies = list(set(old_proxies + new_proxies))
        self.refresh_time = datetime.now()

    def print_status(self):
        """Print the status of the proxy pool"""
        self.logger.stdout(f"URL {self.url} has {len(self.proxies)} proxies, {self.valid_ratio:.2%} valid")

    def initial_refresh(self , go_with_cached_proxies: bool = False):
        """Refresh the proxy set with new proxies"""
        self.refresh_proxies(go_with_cached_proxies=go_with_cached_proxies , detail_level = 'simple')

    def adaptive_refresh(self):
        """
        Refresh the proxy set with new proxies under certain circumstances:
        - will only refresh if valid proxy ratio is less than the refresh threshold
        - if the number of attempts is greater than the refresh attempts, will give up to refresh
        - if less than threshold requires another refresh, it means the proxy pool is not working well, we will give up to refresh
        """
        valid_ratio = self.valid_ratio
        if (valid_ratio >= self.refresh_threshold) or not self.refresh_enabled:
            return
        prefix = f'URL {self.url} Proxies '
        refresh_time = datetime.now()
        if refresh_time - self.refresh_time < timedelta(seconds=self.refresh_interval):
            self.logger.alert1(f"{prefix}refresh re-called too soon, will wait for {self.refresh_interval}")
            time.sleep(self.refresh_interval - (refresh_time - self.refresh_time).total_seconds())
        self.refresh_proxies(detail_level = 'none')
        self.refresh_attempt += 1
        if self.proxies:
            self.logger.success(f"{prefix}valid ratio drop to {valid_ratio:.2f}, refresh to {len(self.proxies)} proxies (attempt {self.refresh_attempt}/{self.refresh_max_attempts})")
        if self.refresh_attempt >= self.refresh_max_attempts:
            self.refresh_enabled = False
            self.logger.alert1(f"{prefix}refresh count reached max attempts {self.refresh_max_attempts}, will not refresh anymore")
        elif self.valid_ratio == 0:
            self.refresh_enabled = False
            self.logger.alert1(f"{prefix}refresh failed with no new proxies, will not refresh anymore")

    @classmethod
    def from_urls(cls, urls: UrlsType , **kwargs):
        """
        Create a ProxyStatsSetURL for each URL in the list.
        do not use thread pool to create the proxy sets, because some of the proxy finders website will block the ip if too many requests are made.
        """
        urls = ensure_name_list(urls, [])
        return {url: cls(url = url, **kwargs) for url in urls}

class ProxyPool(BoundLogger):
    """Thread-safe proxy pool: acquire/release proxies with blocking wait when all are occupied."""

    def __init__(
        self, target_urls: UrlsType , * , 
        go_with_cached_proxies: bool = False ,
        adaptive: bool = False,
        indent : int = 0, vb_level : lit.VerbosityLevel = 1, **kwargs):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.initiate(target_urls, go_with_cached_proxies = go_with_cached_proxies , adaptive=adaptive , **kwargs)

    def initiate(self , target_urls: UrlsType , **kwargs):
        """Initialise the pool's lock, condition, and per-URL proxy sets."""
        if target_urls == 'test':
            self.logger.alert1("Using test mode and pseudo proxies")
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)
        self.target_urls = ensure_name_list(target_urls , [])
        self.proxies = ProxyStatsSetURL.from_urls(self.target_urls, indent=self.indent + 1, vb_level=self.vb_level + 1, **kwargs)
        
    def __len__(self) -> int:
        return len(self.target_urls)

    def __bool__(self) -> bool:
        return not self.shutdown

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.proxies})"

    @property
    def num_proxies(self) -> dict[str, int]:
        """Mapping of target URL → total proxy count (valid + invalid)."""
        return {url: len(self.proxies[url]) for url in self.target_urls}

    @property
    def shutdown(self) -> bool:
        """Whether the proxy pool is shutdown"""
        return all(proxy_set.shutdown for proxy_set in self.proxies.values())

    def print_status(self):
        """Print the status of the proxy pool"""
        for proxy_set in self.proxies.values():
            proxy_set.print_status()
        
    def acquire(self , url: str) -> ProxyStats | None:
        """Acquire a proxy, if no available proxy but some proxies are not invalid, wait until a proxy is available, otherwise return None"""
        with self.condition:
            while True:
                # condition 1: if the url proxy set is not valid, return None
                if not self.proxies[url].check_validity():
                    return None

                # condition 2: if there are available proxies, randomly select one and return it
                if proxy := self.proxies[url].pick_one():
                    return proxy

                # condition 3: if there are no available proxies, wait until a proxy is available
                self.logger.footnote(f"URL [{url}] is waiting for a proxy" , vb_level = Proj.vb.get('proxy'))
                self.condition.wait()

    def release(self, proxy: ProxyStats, success: bool, counted: bool = True) -> None:
        """Release a proxy, and update the state of this usage."""
        with self.condition:
            proxy.release(success, counted=counted, vb_level=self.vb_level + 3)
            # notify all waiting threads that the proxy state has changed
            self.condition.notify_all()

    def execute(
        self , caller_inputs : Iterable[ProxyCallerInput] , * , 
        max_workers : int = 3 , grouping_num : int = 100 , **kwargs
    ) -> list[bool | Exception]:
        """Execute caller_inputs through this pool, partitioned into groups; return all results."""
        callers = ProxyCallerList.from_inputs(caller_inputs , self)
        groups = callers.partition(grouping_num)
        for group in groups:
            group.execute(max_workers=max_workers , **kwargs)
            if group.is_unable_to_proceed():
                break
        return callers.results()

    @classmethod
    def test(cls):
        """return a test proxy pool"""
        return cls('test')

    def test_workers(self , max_workers : int = 3):
        """Smoke-test the pool by running N synthetic workers with random success/failure."""
        def test_worker(proxy: str, worker_id: int | None = None) -> bool:
            """A test worker thread"""
            # simulate work: random success or failure
            time.sleep(random.uniform(0.5, 2))
            success = random.choice([True, False , False , False ,False])  # random success or failure
            # success = True  # if you want all success, change to True

            if success:
                self.logger.note(f"Worker {worker_id} use proxy {proxy} successfully")
            else:
                self.logger.note(f"Worker {worker_id} use proxy {proxy} failed")

            return success
        self.logger.stdout('start testing proxy pool')
        workers = [('test' ,lambda proxy, i=i: test_worker(proxy, worker_id=i)) for i in range(4 * len(self))]
        return self.execute(workers , max_workers=max_workers)

class AdaptiveProxyPool(ProxyPool):
    """
    Proxy pool that can be automatically refreshed with new proxies
    init args:
        target_url: the url to verify the proxies, i.e. the target url to access
        refresh_interval: the minimum interval to refresh the proxies , if all proxies down before the interval, will exit the pool
        refresh_attempts: the maximum attempts to refresh the proxies
        refresh_threshold: the ratio of initial proxies that are remained enabled to trigger a refresh
    """
    def __init__(
        self, target_urls: UrlsType , * , 
        go_with_cached_proxies: bool = False,
        refresh_interval: int = 5 ,
        refresh_max_attempts: int = 10 ,
        refresh_threshold: float = 0.2 ,
        indent : int = 0, vb_level : lit.VerbosityLevel = 1, **kwargs
    ):
        super().__init__(
            target_urls=target_urls, 
            go_with_cached_proxies=go_with_cached_proxies,
            refresh_interval=refresh_interval,
            refresh_max_attempts=refresh_max_attempts,
            refresh_threshold=refresh_threshold,
            indent=indent, vb_level=vb_level, **kwargs)
        
    def adaptive_refresh(self):
        """Refresh the proxy pool with new proxies"""
        for proxy_set in self.proxies.values():
            proxy_set.adaptive_refresh()
                
    def execute(
        self , caller_inputs : Iterable[ProxyCallerInput] , * ,
        fallback_to_raw_ip: bool = False,
        max_workers : int = 3 , grouping_num : int = 100 , **kwargs
    ) -> list[bool | Exception]:
        """
        Execute callers with adaptive refresh: retry each group up to 10× and refresh after each attempt.

        Falls back to direct calls for still-unfinished callers when ``fallback_to_raw_ip=True``.
        """
        callers = ProxyCallerList.from_inputs(caller_inputs , self)
        groups = callers.partition(grouping_num)
        for group in groups:
            for _ in range(10):
                group.execute(max_workers=max_workers , **kwargs)
                self.adaptive_refresh()
                if group.is_unable_to_proceed():
                    break
            else:
                self.logger.alert2(f"Proxy pool is refreshed too many times, but still able to proceed, WHY?")
            if not group.is_unable_to_proceed() or callers.is_unable_to_proceed():
                break
        if fallback_to_raw_ip and not callers.all_finished:
            callers.fallback()
        return callers.results()

    @classmethod
    def test(cls , * , refresh_interval: int = 1 , refresh_max_attempts: int = 1 , refresh_threshold: float = 0.1):
        """Return an AdaptiveProxyPool pointing at the 'test' URL (uses synthetic fake proxies)."""
        return cls('test' , refresh_interval=refresh_interval , refresh_max_attempts=refresh_max_attempts , refresh_threshold=refresh_threshold)

class AsyncProxyPool(BoundLogger):
    """Asyncio-native proxy pool corresponding to ``ProxyPool``."""

    def __init__(
        self, target_urls: UrlsType, *, 
        go_with_cached_proxies: bool = False,
        adaptive: bool = False,
        indent : int = 0, vb_level : lit.VerbosityLevel = 1, **kwargs
    ):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.initiate(target_urls, go_with_cached_proxies=go_with_cached_proxies, adaptive=adaptive, **kwargs)

    def initiate(self, target_urls: UrlsType, **kwargs):
        if target_urls == 'test':
            self.logger.alert1("Using test mode and pseudo proxies")
        self.lock = asyncio.Lock()
        self.condition = asyncio.Condition(self.lock)
        self.target_urls = ensure_name_list(target_urls , [])
        self.proxies = ProxyStatsSetURL.from_urls(self.target_urls, indent=self.indent + 1, vb_level=self.vb_level + 1, **kwargs)

    def __len__(self) -> int:
        return len(self.target_urls)

    @property
    def shutdown(self) -> bool:
        return all(proxy_set.shutdown for proxy_set in self.proxies.values())

    @property
    def num_proxies(self) -> dict[str, int]:
        return {url: len(self.proxies[url]) for url in self.target_urls}

    async def acquire_async(self, url: str, *, wait: bool = True,
                            previously_tried: Collection[str] = ()) -> ProxyStats | None:
        async with self.condition:
            while True:
                if not self.proxies[url].check_validity():
                    return None
                if proxy := self.proxies[url].pick_one(previously_tried=previously_tried):
                    return proxy
                if not wait:
                    return None
                self.logger.footnote(f"URL [{url}] is waiting for a proxy" , vb_level = Proj.vb.get('proxy'))
                await self.condition.wait()

    async def release_async(self, proxy: ProxyStats, success: bool, *, counted: bool = True) -> None:
        async with self.condition:
            proxy.release(success, counted=counted, vb_level=self.vb_level + 3)
            self.condition.notify_all()

class AsyncAdaptiveProxyPool(AsyncProxyPool):
    """Asyncio-native proxy pool corresponding to ``AdaptiveProxyPool``."""

    def __init__(
        self,
        target_urls: UrlsType,
        *,
        go_with_cached_proxies: bool = False,
        refresh_interval: int = 5,
        refresh_max_attempts: int = 10,
        refresh_threshold: float = 0.2,
        indent : int = 0, vb_level : lit.VerbosityLevel = 1, **kwargs
    ):
        super().__init__(
            target_urls=target_urls,
            go_with_cached_proxies=go_with_cached_proxies,
            refresh_interval=refresh_interval,
            refresh_max_attempts=refresh_max_attempts,
            refresh_threshold=refresh_threshold,
            indent=indent, vb_level=vb_level, **kwargs)
        self.refresh_lock = asyncio.Lock()

    async def adaptive_refresh_async(self):
        await asyncio.gather(*[
            asyncio.to_thread(proxy_set.adaptive_refresh)
            for proxy_set in self.proxies.values()
        ])

    async def refresh_exhausted_url(self, url: str, *, force: bool = False) -> None:
        """Rediscover proxies after pool or retry-budget exhaustion."""
        async with self.refresh_lock:
            proxy_set = self.proxies[url]
            if force or not proxy_set.valid_count:
                # As with initial warmup, query provider discovery serially across URLs.
                await asyncio.to_thread(proxy_set.refresh_proxies, detail_level='simple', fresh=True)
                self.logger.stdout(f'Proxy refresh {url}: {proxy_set.valid_count} usable proxies', vb_level=0)
                async with self.condition:
                    self.condition.notify_all()
