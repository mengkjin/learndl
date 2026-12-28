"""
API for periodic update operations of this project.
"""

from __future__ import annotations
from functools import partial
import pandas as pd
from src.proj import Logger , MACHINE , CALENDAR , PATH , Proj
from src.proj.util.filesys.ttl_cache import DiskTTLCache

from .data import DataAPI
from .factor import FactorAPI
from .model import ModelAPI

from .trading import TradingAPI
from .summary import SummaryAPI
from .notification import NotificationAPI

from src.ops.rollback.workflow import rollback_update
from src.ops.tasks.update_records import wrap_update , print_update_records
from src.res.factor.fmp.annual_inputs import refresh_daily

__all__ = ['UpdateAPI']

class UpdateAPI:
    @classmethod
    def daily(cls):
        """
        Orchestrate the full daily refresh: data, factors, models, trading, summaries, notifications.

        Skips early when ``MACHINE.updatable`` is false or ``DataAPI.is_updated`` fails.

        [API Interaction]:
          expose: true
          email: true
          roles: [admin, developer]
          risk: write
          lock_num: 1
          lock_timeout: 1
          disable_platforms: [macos]
          execution_time: long
          memory_usage: high
        """
        if not MACHINE.updatable:
            Logger.conclude(f'{MACHINE.name} is not updatable, skip rollback update' , level = 'error')
            return
        record_entry = DiskTTLCache.get('cache_meta', 'daily_update_manual_expire')
        if not record_entry.valid_value or record_entry.valid_value < CALENDAR.update_to():
            Logger.info(f'Daily update manual set to expire due to first call to update to {CALENDAR.update_to()} ...')
            DiskTTLCache.manual_expire('daily_update')
            record_entry.put(CALENDAR.update_to())
        from src.data.crawler.announcement.recovery import daily_recovery
        from src.data.download.tushare.basic.financial_history import daily_revision_report
        from src.ops.financial_pit_preflight import daily_scan
        from src.data.download.tushare.basic.financial_store import daily_financial_download
        from src.ops.artifact_exchange.mail_spool import retained_attachment
        from src.ops.artifact_exchange.research import CURRENT_TASK

        day = CALENDAR.update_to()
        notification_id = getattr(CURRENT_TASK.get(), 'task_run_id', None)
        with daily_recovery():
            with daily_financial_download(day), daily_revision_report(
                day, notification_id=notification_id, retained=partial(retained_attachment, PATH.email_outbox), scan=daily_scan,
            ):
                DataAPI.update()
            cls._after_data_update()

    @classmethod
    def _after_data_update(cls) -> None:
        if not DataAPI.is_updated():
            Logger.conclude('Data is not updated to the latest date, skip model update' , level = 'error')
            return
        factor_start = int((pd.Timestamp(str(CALENDAR.update_to())) - pd.DateOffset(years=2)).strftime('%Y%m%d'))
        FactorAPI.update_market_factors(missing_since=factor_start)
        FactorAPI.update_stock_factors(timeout = 3, missing_since=factor_start)
        FactorAPI.update_affiliate_factors(missing_since=factor_start)
        ModelAPI.update()
        FactorAPI.update_pooling_factors(timeout = 3, missing_since=factor_start)
        FactorAPI.update_factor_stats(missing_since=factor_start)
        FactorAPI.export_factor_table()
        refresh_daily()
        ModelAPI.resume_testing(force_resume=True, daily_update_component=True, test_plot=False)
        TradingAPI.update()
        SummaryAPI.update()
        NotificationAPI.update()
        print_update_records()
        Proj.print_disk_info()

    @classmethod
    def rollback(cls, rollback_date: int, source_bundle: str | None = None):
        """
        Coordinate a rollback after the last trusted trading day.

        Args:
            rollback_date: Last trusted trading day (YYYYMMDD). Raw data for that day is retained.
            source_bundle: Absolute frozen source directory. Defaults to the configured updater directory.

        [API Interaction]:
          expose: true
          email: true
          roles: [admin, developer]
          risk: write
          lock_num: 1
          lock_timeout: 1
          disable_platforms: [macos]
          execution_time: long
          memory_usage: high
        """
        rollback_update(rollback_date, source_bundle=source_bundle)

    @classmethod
    def weekly(cls):
        """
        Extend historical fit data.

        [API Interaction]:
          expose: true
          email: true
          roles: [admin, developer]
          risk: write
          lock_num: 1
          lock_timeout: 1
          disable_platforms: [macos]
          execution_time: long
          memory_usage: high
        """
        if not MACHINE.updatable:
            Logger.conclude(f'{MACHINE.name} is not updatable, skip rollback update' , level = 'error')
            return
        if MACHINE.cuda_server:
            from src.ops.scheduling.model_update_health import refresh_dependencies

            refresh_dependencies(weekly=True)
            wrap_update(ModelAPI.prepare_fit_data, 'prepare fit data')
        print_update_records()

    @classmethod
    def tracking_port(cls):
        """
        Update tracking portfolios only.
        
        [API Interaction]:
          expose: true
          email: true
          roles: [admin, developer]
          risk: write
          lock_num: 1
          lock_timeout: 1
          disable_platforms: [macos]
          execution_time: long
          memory_usage: high
        """
        from src.res.trading import TrackingPortfolioManager
        TrackingPortfolioManager.update()
