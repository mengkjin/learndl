"""
API for data operations of this project.
"""

from __future__ import annotations
from contextlib import ExitStack, contextmanager
from functools import partial

from src.proj import Base, Logger, PATH

from src.ops.tasks.update_records import wrap_update

__all__ = ['DataAPI']


@contextmanager
def _financial_review(day: int | None):
    """Finish at the last financial fetcher, with a fallback for interrupted core downloads."""
    if day is None:
        yield
        return
    from src.data.download.tushare.basic.financial_history import daily_revision_report
    from src.data.download.tushare.basic.financial_store import daily_financial_download
    from src.data.download.tushare.basic.financial_window import daily_windows
    from src.ops.artifact_exchange.mail_spool import retained_attachment
    from src.proj import CALENDAR
    from src.ops.artifact_exchange.research import CURRENT_TASK
    from src.ops.financial_pit_preflight import daily_scan

    notification = getattr(CURRENT_TASK.get(), 'task_run_id', None)
    with ExitStack() as review:
        review.enter_context(daily_windows(CALENDAR.update_to(key='tushare'), on_complete=review.close))
        review.enter_context(daily_financial_download(day))
        review.enter_context(daily_revision_report(
            day, notification_id=notification, retained=partial(retained_attachment, PATH.email_outbox), scan=daily_scan,
        ))
        yield


class DataAPI:
    """API for data operations of this project."""
    @classmethod
    def prepare_ht_master(cls, start: int = 0, end: int = 0, *, datasets: str = 'all',
                          overwrite: bool = False) -> int:
        """Prepare Huatai research panels on demand. Return the number of partitions written."""
        from src.data.preprocess.ht_master.panels import prepare
        return prepare(start, end, datasets=datasets, overwrite=overwrite)

    @classmethod
    def backfill_alpha158(
        cls, start: int = 20100101, end: int = 0, *, workers: int = 0,
        batch_days: int = 4, overwrite: bool = False,
    ) -> int:
        """Build or verify daily Alpha158 files, up to the last available local close."""
        from src.proj import CALENDAR
        from src.data.update.custom.alpha158 import Alpha158Updater

        available = Alpha158Updater.available_end()
        if start < Alpha158Updater.START_DATE or (end and end < start):
            raise ValueError('Alpha158 requires 20100101 <= start <= end, or end=0 for the latest close')
        if available < start:
            raise FileNotFoundError(f'Alpha158 requires trade/day from the warmup before {start}')
        if end and end > available:
            raise ValueError(f'Alpha158 end {end} exceeds available trade/day through {available}')
        dates = CALENDAR.range(start, end or available).tolist()
        completed = 0
        for day in Alpha158Updater.iter_backfill(
            dates, workers=workers, batch_days=batch_days, overwrite=overwrite,
        ):
            completed += 1
            if completed % 50 == 0 or completed == len(dates):
                Logger.stdout(f'Alpha158 verified {completed}/{len(dates)} through {day}', vb_level=0)
        return completed

    @classmethod
    def update(cls , sellside : bool = True , risk : bool = True , affiliated : bool = True): 
        """
        Update core, sellside, risk, custom, and announcement data pipelines for laptop and server roles.

        Announcement failures are reported without interrupting the full update.

        Args:
          sellside: When false, skip sellside download/update.
          risk: When false, skip risk-model update.
          affiliated: When false, skip custom/affiliated data update.

        [API Interaction]:
          expose: true
          email: true
          roles: [developer, admin]
          risk: write
          lock_num: 1
          lock_timeout: 1
          disable_platforms: [macos]
          execution_time: long
          memory_usage: high
        """
        # download data from tushare and other sources
        from src.data import CoreDataUpdater, SellsideDataUpdater, CustomDataUpdater
        from src.data.crawler import AnnouncementAgent
        from src.data.crawler.announcement.recovery import current_recovery
        from src.ops.maintenance_jobs.market_ticker_alias import prepare_daily
        from src.proj import CALENDAR
        from src.res.factor.api import RiskModelUpdater

        recovery = current_recovery.get()
        target = CALENDAR.update_to() if recovery is not None else None
        repair_ready = target is None or prepare_daily(target, allow_missing_sources=True)
        with _financial_review(target):
            wrap_update(CoreDataUpdater.update, 'download core data')
        if target is not None and not repair_ready:
            prepare_daily(target)

        # download sellside data
        wrap_update(SellsideDataUpdater.update , 'download sellside data' , skip = not sellside)

        # update risk models
        wrap_update(RiskModelUpdater.update , 'update risk models' , skip = not risk)

        # update other datas , include labels , so must be after RiskModelUpdater
        wrap_update(CustomDataUpdater.update , 'update affiliated data' , skip = not affiliated)

        announcement_error = None
        announcement_status = None
        try:
            announcement_status = wrap_update(AnnouncementAgent.update, 'update announcement data', recovery=recovery)
        except Exception as exc:
            Logger.print_exc(exc)
            announcement_error = f'Announcement update failed ({type(exc).__name__}: {exc}).'
        else:
            if announcement_status == Base.UpdateFlag.FAILED:
                announcement_error = 'Announcement update incomplete. See the failed exchanges and date ranges above.'
        if announcement_error:
            if recovery is not None and recovery.start():
                Logger.warning(f'First pass: {announcement_error} Retrying {len(recovery.pending)} partitions in background.')
            else:
                Logger.error(announcement_error)
                Logger.conclude(announcement_error, level='warning')
        if target is not None:
            from src.data.crawler.announcement.daily import log_summary

            log_summary(CALENDAR.update_to(key='crawler_announcement'), skipped=announcement_status == Base.UpdateFlag.SKIPPED)


    @classmethod
    def rollback(
        cls, rollback_date: int, risk: bool = True, affiliated: bool = True, source_bundle: str | None = None,
    ):
        """
        Rebuild verified data from the next trading session through the frozen source cutoff.

        Args:
          rollback_date: Last trusted trading session (YYYYMMDD).
          risk: Must be enabled to keep downstream labels and factors consistent.
          affiliated: Must be enabled to keep downstream data blocks consistent.
          source_bundle: Absolute path to the frozen source bundle.

        [API Interaction]:
          expose: true
          email: true
          roles: [developer, admin]
          risk: write
          lock_num: 1
          lock_timeout: 1
          disable_platforms: [macos]
          execution_time: long
          memory_usage: high
        """
        from src.ops.rollback.workflow import rollback_update

        if not (risk and affiliated):
            raise ValueError('Data rollback requires both risk and affiliated data to be rebuilt')
        rollback_update(rollback_date, source_bundle=source_bundle)
        
    @classmethod
    def prepare_predict_data(cls): 
        """
        Build or refresh the latest prediction-oriented train window (typically ~1y) via ``PreProcessorTask``.
        Run after routine ``update`` when prediction pipelines need fresh inputs.

        [API Interaction]:
          expose: true
          email: false
          roles: [developer, admin]
          risk: write
          lock_num: 1
          lock_timeout: 1
          disable_platforms: []
          execution_time: medium
          memory_usage: high
        """
        from src.data import PreProcessorTask

        wrap_update(PreProcessorTask.update , 'prepare predict data' , frame = 'predict')

    @classmethod
    def reconstruct_train_data(cls , confirm : int = 0): 
        """
        Rebuild long-history training tables (since ~2007) for models that start around 2017.

        Args:
            confirm: Prompt before updating when enabled.

        [API Interaction]:
          expose: true
          email: true
          roles: [developer, admin]
          risk: write
          lock_num: 1
          lock_timeout: 1
          disable_platforms: [macos]
          execution_time: long
          memory_usage: high
        """
        from src.data import PreProcessorTask

        if confirm:
            from src.api.cli.ask import AskFor

            if not AskFor.Confirmation(title='Are you sure to update the preprocessed data?').valid:
                return
        wrap_update(PreProcessorTask.update, 'reconstruct historical data', frame='fit', confirm=False)
    
    @classmethod
    def is_updated(cls):
        """
        Whether the dataset is updated through the latest expected trade date
        
        Args:
          No arguments
        Returns:
          bool: True iff local updated date is not before the calendar's required update-to trade date

        [API Interaction]:
          expose: true
          email: false
          roles: [user, developer, admin]
          risk: read_only
          lock_num: -1
          disable_platforms: []
          execution_time: immediate
          memory_usage: low
        """
        from src.proj import CALENDAR

        updated = CALENDAR.updated()
        update_to = CALENDAR.td(CALENDAR.update_to()) # use trade date to compare
        is_updated = updated >= update_to
        if not is_updated:
            Logger.alert1(f'Only updated to {updated}, should update to {update_to}')
        return is_updated
