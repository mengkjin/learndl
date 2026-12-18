# Daily Update Workflow

The current entry is `scripts/1_autorun/0_daily_update.py`, calling `UpdateAPI.daily()`.

## Data prerequisites

`DataAPI.update()` runs core downloads, sellside downloads, risk-model updates,
registered custom updaters, then announcements. Within DailyQuote, validated
`trade/day` is published before the shared adjusted-price service runs. This
intentional completion hook does not import or invoke CustomUpdater classes.

Announcement requests run independently by exchange. If an exchange exhausts
its proxies, the daily run rediscovers proxies once for that exchange and
retains the successful partitions. If the announcement step reports missing data
or raises an exception, the daily log records the error and the task summary
includes a warning. Downstream work continues when the core data freshness check
passes. Subsequent runs use the usual announcement file and freshness checks.

Tushare financial updates verify pagination and coverage before replacing each period. See [financial download checks](../modules/data_pipeline.md#tushare-downloadtushare). Historical corrections run through [continuous maintenance](../../configs/automation/README.md#continuous-data-maintenance).

The later AdjPriceUpdater checks source/output receipts and normally skips.
Only the first trading date on/after the fixed `START_DATE=19970101` can omit a
previous price panel. Missing predecessor prices trigger backward discovery and
chronological construction. Missing raw trading-day history is an explicit error;
a run's `start` parameter cannot establish a new seed date.

Queries retain automatic repair through the same price service and reload the
persisted result. Source publication and chained writes share a process lock;
outputs use atomic replacement. The registered ListingPriceUpdater refreshes the
full listing-reference table after adjusted-price prerequisites. Updater dependency
ordering is declared explicitly, with cycles and missing dependencies rejected.

For the sellside minute and L2 source fields, see the [Dongfang field dictionary](../references/dongfang_ms_l2_chars.md).

## Downstream execution

`UpdateAPI.daily()` stops downstream model work when `DataAPI.is_updated()` fails.
It updates market, stock and affiliate factors, publishes predictions and updates
model portfolios. Pooling factors, factor statistics, factor table export and
annual portfolio inputs follow. The daily run resumes factor tests only.
The [overnight production update](../../configs/automation/README.md#overnight-production-training)
handles model fitting and evaluation. The evening summary can show the previous
session's model metrics.
Trading, summaries and notifications run last.
Standalone factor updates use `scripts/3_factor/.0_update_factors.py`; data block
preparation uses `scripts/2_data/0_train_data.py`. Rollback uses
`scripts/1_autorun/3_rollback_update.py` and retains the project's recomputation
semantics rather than restoring a point-in-time database snapshot.

## Maintenance and release

Explicit data repairs live under `src/data/maintenance`, with task-specific entry points. Do not run production rebuilds as an import or deployment step.
Quiesce in-flight jobs before updating source and installed module commands together.
Keep runtime ledgers, locks, request IDs and historical manifests in place; rollback
requires the matching old source and installation snapshot, not mixed entrypoints.
