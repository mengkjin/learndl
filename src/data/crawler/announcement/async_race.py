"""
Async scheduler for normal mode + race mode over a shared proxy pool.
"""
from __future__ import annotations
import asyncio
from typing import Any
from src.proj.util.web.proxy.ppool import AsyncAdaptiveProxyPool, ProxyStats

from .fetcher_task import FetcherTask
from .util import Announcement, CrawlerLogger

__all__ = ['AsyncProxyRaceExecutor']

class AsyncProxyRaceExecutor:
    """Async scheduler for normal mode + race mode over a shared proxy pool."""
    def __init__(
        self,
        pool : AsyncAdaptiveProxyPool,
        *,
        race_ratio: float = 0.5,
        min_race_tasks: int = 2,
        max_replicas_per_task: int = 5,
        max_total_inflight_per_exchange: int = 20,
        max_refresh_rounds: int = 3,
    ):
        self.pool = pool
        self.race_ratio = race_ratio
        self.min_race_tasks = min_race_tasks
        self.max_replicas_per_task = max_replicas_per_task
        self.max_total_inflight_per_exchange = max_total_inflight_per_exchange
        self.max_refresh_rounds = max_refresh_rounds

    async def _release_proxy(self, proxy, success: bool, *, counted: bool = True):
        await self.pool.release_async(proxy, success, counted=counted)

    def _is_success(self, value: Any) -> bool:
        return isinstance(value, list)

    async def _run_replica(self, task: FetcherTask, proxy_stats: ProxyStats, attempt_id: str):
        proxy = proxy_stats.url
        task_key = f"{task.start}_{task.end}_{task.exchange}"
        try:
            value = await task.fetch_payload_async(proxy, attempt_id=attempt_id)
            # Save temp payload only for successful download attempts.
            if isinstance(value, list):
                task.exporter.save_temp_attempt(task_key, attempt_id, value)
                CrawlerLogger.stdout(f"[race-attempt] saved success attempt={attempt_id} task={task.title} rows={len(value)}")
            else:
                CrawlerLogger.stdout(f"[race-attempt] no temp saved attempt={attempt_id} task={task.title} type={type(value)}")
            if self._is_success(value):
                await self._release_proxy(proxy_stats, True, counted=True)
                return {"ok": True, "payload": value, "proxy": proxy, "attempt_id": attempt_id}
            if isinstance(value, Exception):
                await self._release_proxy(proxy_stats, False, counted=True)
                return {"ok": False, "error": value, "proxy": proxy, "attempt_id": attempt_id}
            await self._release_proxy(proxy_stats, False, counted=True)
            return {"ok": False, "error": ValueError(f"Unexpected return type: {type(value)}"), "proxy": proxy, "attempt_id": attempt_id}
        except asyncio.CancelledError:
            await self._release_proxy(proxy_stats, False, counted=False)
            raise
        except Exception as e:
            await self._release_proxy(proxy_stats, False, counted=True)
            return {"ok": False, "error": e, "proxy": proxy, "attempt_id": attempt_id}

    async def _start_replica(
        self, task: FetcherTask, inflight_by_task: dict[str, set[asyncio.Task]],
        attempt_idx: dict[str, int], tried_proxies: set[str], *, wait_for_proxy: bool,
    ):
        proxy_stats = await self.pool.acquire_async(task.url, wait=wait_for_proxy, previously_tried=tried_proxies)
        if proxy_stats is None:
            return None
        tried_proxies.add(proxy_stats.url)
        attempt_idx[task.title] += 1
        attempt_id = f"{task.title}#{attempt_idx[task.title]}"
        fut = asyncio.create_task(self._run_replica(task, proxy_stats, attempt_id))
        inflight_by_task[task.title].add(fut)
        return fut

    async def run_exchange_tasks(self, tasks: list[FetcherTask], *, workers: int = 10) -> dict[str, Any]:
        if not tasks:
            return {"ok": True, "results": {}, "errors": {}, "winner_attempt": {}}
        inflight_by_task: dict[str, set[asyncio.Task]] = {task.title: set() for task in tasks}
        task_map = {task.title: task for task in tasks}
        results: dict[str, list[Announcement]] = {}
        errors: dict[str, Exception] = {}
        winner_attempt: dict[str, str] = {}
        attempt_idx = dict.fromkeys(task_map, 0)
        attempts_at_refresh = attempt_idx.copy()
        tried_proxies: dict[str, set[str]] = {title: set() for title in task_map}
        max_attempts = max(2, 2 * self.max_replicas_per_task)
        url = tasks[0].url
        refreshes = 0
        refresh_error: Exception | None = None
        max_workers = max(1, workers)
        CrawlerLogger.stdout(f"[race-run-exchange-tasks] max_workers={max_workers} max_total_inflight_per_exchange={self.max_total_inflight_per_exchange}")

        def remaining_titles() -> list[str]:
            return [title for title in task_map if title not in results
                    and attempt_idx[title] - attempts_at_refresh[title] < max_attempts]

        async def fill_slots():
            total_inflight = sum(len(v) for v in inflight_by_task.values())
            cap = min(max_workers, self.max_total_inflight_per_exchange)
            CrawlerLogger.stdout(f"[race-fill-slots] total_inflight={total_inflight} cap={cap}")
            while total_inflight < cap:
                remaining = remaining_titles()
                if not remaining:
                    break
                valid_proxy_count = self.pool.proxies[task_map[remaining[0]].url].valid_count
                threshold = max(self.min_race_tasks, int(valid_proxy_count * self.race_ratio))
                race_mode = len(remaining) < threshold
                started_any = False
                for title in remaining:
                    if total_inflight >= cap:
                        break
                    current = len(inflight_by_task[title])
                    allow = self.max_replicas_per_task if race_mode else 1
                    if current >= allow:
                        continue
                    # Process completed replicas before waiting for more proxy capacity.
                    fut = await self._start_replica(
                        task_map[title], inflight_by_task, attempt_idx, tried_proxies[title],
                        wait_for_proxy=total_inflight == 0,
                    )
                    if fut is None:
                        continue
                    started_any = True
                    total_inflight += 1
                if not started_any:
                    break

        while True:
            await fill_slots()
            all_inflight = {f for futs in inflight_by_task.values() for f in futs}
            if not all_inflight:
                if len(results) < len(task_map) and refreshes < self.max_refresh_rounds:
                    refreshes += 1
                    CrawlerLogger.note(f"[race-refresh] exchange={tasks[0].exchange} "
                                       f"round={refreshes}/{self.max_refresh_rounds}")
                    try:
                        await self.pool.refresh_exhausted_url(url, force=True)
                    except Exception as exc:
                        refresh_error = exc
                        CrawlerLogger.alert(f"[race-refresh-failed] exchange={tasks[0].exchange} "
                                            f"round={refreshes}/{self.max_refresh_rounds} error={type(exc).__name__}")
                        continue
                    refresh_error = None
                    attempts_at_refresh.update(attempt_idx)
                    continue
                break
            done, _ = await asyncio.wait(all_inflight, return_when=asyncio.FIRST_COMPLETED)
            for fut in done:
                title = next((k for k, v in inflight_by_task.items() if fut in v), None)
                if title is None:
                    continue
                inflight_by_task[title].discard(fut)
                ret = await fut
                if ret.get("ok"):
                    errors.pop(title, None)
                    results[title] = ret["payload"]
                    winner_attempt[title] = ret.get("attempt_id", "")
                    # cancel same-task replicas and don't count these cancels as success/failure
                    cancel_count = 0
                    for dup in list(inflight_by_task[title]):
                        dup.cancel()
                        cancel_count += 1
                    if inflight_by_task[title]:
                        await asyncio.gather(*inflight_by_task[title], return_exceptions=True)
                    inflight_by_task[title].clear()
                    task = task_map[title]
                    task_key = f"{task.start}_{task.end}_{task.exchange}"
                    task.exporter.cleanup_temp_attempts(task_key, keep_attempt_id=winner_attempt[title])
                    CrawlerLogger.success(
                        f"[race-winner] task={title} winner={winner_attempt[title]} "
                        f"rows={len(ret['payload']) if isinstance(ret.get('payload'), list) else 'NA'} "
                        f"cancelled_replicas={cancel_count}" ,
                    )
                else:
                    errors[title] = ret.get("error") or RuntimeError("Unknown fetch error")

        for title in task_map.keys() - results.keys():
            task = task_map[title]
            if refresh_error is not None:
                reason = f"proxy refresh failed ({type(refresh_error).__name__})"
            elif attempt_idx[title] - attempts_at_refresh[title] >= max_attempts:
                reason = "attempt limit reached"
            else:
                reason = "no available proxy"
            failure = RuntimeError(f"{title}: {reason} after {attempt_idx[title]} attempts")
            last_attempt_error = errors.get(title)
            failure.__cause__ = last_attempt_error if last_attempt_error is not None else refresh_error
            errors[title] = failure
            if attempt_idx[title]:
                task_key = f"{task.start}_{task.end}_{task.exchange}"
                task.exporter.cleanup_temp_attempts(task_key, keep_attempt_id=None)
            CrawlerLogger.alert(f"[race-failed] {failure}; last attempt error={last_attempt_error}")
        CrawlerLogger.note(
            f"[race-summary] exchange={tasks[0].exchange} total_tasks={len(task_map)} "
            f"success={len(results)} failed={len(errors)} refresh_rounds={refreshes} "
            f"proxy_attempts={sum(attempt_idx.values())}"
        )
        return {"ok": not errors, "results": results, "errors": errors, "winner_attempt": winner_attempt,
                "tried_proxies": tried_proxies}
