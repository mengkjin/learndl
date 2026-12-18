# Daily Update Workflow

The current entry is `scripts/1_autorun/0_daily_update.py`, calling `UpdateAPI.daily()`.

## Data prerequisites

`DataAPI.update()` runs core downloads, sellside downloads, risk-model updates,
registered custom updaters, then announcements. Within DailyQuote, validated
`trade/day` is published before the shared adjusted-price service runs. This
intentional completion hook does not import or invoke CustomUpdater classes.

Announcement requests run independently by exchange. If an exchange exhausts
its proxies with work still eligible for retry, the crawler starts one more
discovery cycle for that exchange. It queries the existing providers for up to
five rounds and bypasses the discovery cache. Each round reports how many
candidate endpoints it received, how many were repeats, and how many were new.
The crawler filters addresses from the exhausted pool and earlier rounds by
host and port before verification. Default race mode can run five replicas per
date in parallel and permits up to ten fetch attempts for that date. Successful
partitions are retained.

Daily runs track completion by exchange and Beijing calendar date. A successful
write covers the rest of that day. Yesterday's file is fetched once after Beijing
midnight if its last successful write was before midnight. Older existing files
are reused, and missing files remain eligible until a write succeeds. A valid
empty response counts as a successful write. An explicit forced date range can
refresh existing files. If the announcement step fails, the daily log records the
error and the task summary includes a warning. Downstream work continues when
the core data freshness check passes.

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
preparation uses `scripts/2_data/0_train_data.py`. The source-to-model rollback starts
from a frozen input revision. See [数据与因子回滚](#数据与因子回滚).

## Maintenance and release

Explicit data repairs live under `src/data/maintenance`, with task-specific entry points. Do not run production rebuilds as an import or deployment step.
Quiesce in-flight jobs before updating source and installed module commands together.
Keep runtime ledgers, locks, request IDs and historical manifests in place; rollback
requires the matching old source and installation snapshot, not mixed entrypoints.

## 数据与因子回滚

脚本 `scripts/1_autorun/3_rollback_update.py`、`UpdateAPI.rollback` 和 `DataAPI.rollback` 使用同一入口。`rollback_date` 表示最后一个可信交易日 D。原始行情从下一交易日开始修正。D 必须在最近十个交易日允许的范围内。D 等于本次截止日时直接结束。`DataAPI.rollback` 的 `risk` 和 `affiliated` 均需启用。

### 准备冻结的源数据

将来自现有数据提供方且核验过的源数据，按项目数据库的 Feather 表结构放在一个独立目录的 `files/` 下。默认目录为 `PATH.updater / 'rollback' / str(D)`，也可用 `source_bundle` 传绝对路径。目录根下的 `manifest.json` 包含以下字段。

| 字段 | 内容 |
| --- | --- |
| `version` | 整数 `1` |
| `trusted` 和 `cutoff` | D 和本次 Tushare 更新截止交易日，均为 YYYYMMDD 整数 |
| `files` | 每个替换分区一条记录，包含 `table`（`来源/表名`）、`date`（分区日期，按名存放时为 `null`）、`file`（相对路径）和 `sha256`（文件字节摘要） |
| `retained` | 已核验沿用原数据的表名列表，包括交易日历 |

`trade/day`、`trade/day_val`、`trade/day_moneyflow` 和 `trade/day_limit` 必须提供每个修正交易日的文件。其余登记的 Tushare 源表与分钟表逐表提供替换文件或列入 `retained`。行情分区从下一交易日起算。研报和跨公告日的财务分区按自然日处理，包含 D 之后的周末和节假日。报表以实际公告日 `f_ann_date` 为准，其他表按各自观察日期合并历史。中信行业日行情会同步更新按指数保存的时间序列。修正日期的 Tushare 备用标记在行情核验后清理，保留 D 的备用标记和原始 CSV。执行前检查清单和文件摘要，恢复时使用同一目录和同一批文件。

### 重算与恢复

统一回滚依次发布源表、日行情和停牌复权价、上市参考价、CNE5、前瞻收益标签、附属数据、市场和股票因子、组合权重及因子、日周统计、因子表导出、年度组合输入以及 fit 和 predict 的数据块。市场因子和 CNE5 读取保留的预热历史。前瞻标签与统计按收益期和交易滞后回推起点，并且只重算截至本次截止日已成熟的结果。年度组合输入从 D 重算跨日收益，从下一交易日重算成分。数据块保留受影响窗口外的日期，按正常处理器应用上市掩码，写入新的训练恢复签名，再清理原始数据块缓存。有高频因子纳入回滚计划时，预检要求对应日期的一分钟和五分钟输入已入库或包含在冻结批次。其他分钟输入尚未到达且没有受影响的已发布数据时，由后续日更填补对应分钟特征。

输入包如更改股票上市或退市日期，新旧日期都必须落在冻结的回滚区间内。增加或删除证券、改变区间外的日期时，执行器在写入前报错。此类订正需单独规划历史重算。

回滚执行器对计划中的写入文件先做备份，校验通过后才记录阶段完成。使用相同参数续跑时，执行器复核已完成的阶段，按备份还原中断阶段后重算。全部校验通过后，恢复排队工作。队列与训练断点处理见[回滚暂停与恢复](../../configs/automation/README.md#回滚暂停与恢复)。
