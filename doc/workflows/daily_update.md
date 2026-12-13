# Daily Update Workflow

The current entry is `scripts/1_autorun/0_daily_update.py`, calling `UpdateAPI.daily()`.

## Data prerequisites

`DataAPI.update()` runs core downloads, sellside downloads, risk-model updates,
registered custom updaters, then announcements. Within DailyQuote, validated
`trade/day` is published before the shared adjusted-price service runs. This
intentional completion hook does not import or invoke CustomUpdater classes.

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

## 数据与因子回滚

脚本 `scripts/1_autorun/3_rollback_update.py` 与 `UpdateAPI.rollback` 使用同一入口。参数 `rollback_date` 表示最后一个可信交易日。下一交易日才进入原始数据更新范围，备份清理保留可信日及此前的文件。日期必须在最近十个交易日允许的范围内。可信日已达到本次截止日期时，流程直接结束。

回滚脚本与 API 当前都在首笔写入前停止，直到完整的重算步骤和校验能通过统一入口执行。隔离验证已覆盖日行情、停牌复权价格、上市参考价、CNE5、前瞻收益标签、市场因子、股票因子、组合权重和因子、日周统计。

回滚执行器在工作开始前固定交易日范围与写入文件清单，并记录阶段的文件摘要。受到修正影响的原始行情从 D 的下一交易日开始。停牌复权价使用 D 的已存数据作为起点。前瞻标签逐项按持有期与交易滞后推算最早受影响日，只覆盖在本次截止日成熟的目标。CNE5 在重算暴露、系数和残差后再计算协方差和特异风险，预热读取保留的历史产物。标签写入前要确认本次复权价、上市参考价和 CNE5 残差已通过上游核验。市场因子冻结指数历史等输入，使用历史窗口预热。股票因子执行预先确定的日期任务。组合权重和对应的因子截面在同一阶段验证，统计按一日和五日成熟窗口写入。各层保留窗口外的结果行。

回滚执行器先保存旧文件，完成阶段校验后才写入完成记录。重复执行时复核已完成的阶段，按备份还原中断阶段的输出后重算。队列恢复和训练断点检查见 [回滚暂停与恢复](../../configs/automation/README.md#回滚暂停与恢复)。
