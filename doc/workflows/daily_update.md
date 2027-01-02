# Daily Update Workflow

The current entry is `scripts/1_autorun/0_daily_update.py`, calling `UpdateAPI.daily()`.

## Data prerequisites

`DataAPI.update()` validates the [shared update plan](../../src/api/pkgs/data_schedule.py)
before starting core downloads. Once the financial review and any required
price-source checks finish, ST runs before sellside downloads. CNE5 follows
sellside and precedes labels, custom indices and the other registered updates.
Announcements still run last with their separate retry policy.

The Custom registry owns ST, CNE5 and the other intermediate calculations.
`risk` controls CNE5, `affiliated` controls the remaining Custom stages including
ST, and `sellside` controls the external sellside download. The partial-update
menu shows CNE5 once under Custom and retains the `risk.cne5` selection key.
Both daily and partial updates follow the same dependency order. Partial updates
preserve forced date ranges and run only selected keys. A failed Custom job
stops subsequent calculations. A skipped update may mean its output already exists.
Ordering does not certify historical input coverage. See the
[updater declarations](../modules/data_pipeline.md#10-custom-update-layer-updatecustom).

After the data pipeline returns, `UpdateAPI._after_data_update` checks the
latest trade date before starting factors and models. Financial replay and
protected rollback keep their own isolated calculation and verification steps.

Within DailyQuote, validated
`trade/day` is published before the shared adjusted-price service runs. This
intentional completion hook does not import or invoke CustomUpdater classes.

### 复权异常

[日常隔离补算及日报](adjfactor_daily.md)已接入服务器日更，实机交付待验。复权候选及附件独立于财务变更，不改变日更发布、调度或其他任务的执行。

日更在核心下载结束后、Custom 之前按日期去重检查本次发布的行情和已存在的目标日，包含备份导入。
检测直接看原始报价，不使用补充值。无异常不新增日志、报告或成功回执。
有疑点时查日志中的 `Adjfactor review`，其中含日期、原因计数、样本代码和
`results/custom/adjfactor_governance/alerts/<年份>/<日期>-<摘要>.json` 证据路径。
同一内容只存一份。检查自身失败会记录 `Adjfactor check incomplete` 并让其他工作继续。
日常检查不改变行情发布的原有校验和失败行为。

按同一映射证券回看至多 120 个交易日，遇新上市区间不跨越。使用最近两年报告期中
实施公告早于除权日的分红记录。检查缺失、非法值、短暂归 1、前收不变时超过 1% 的尺度跳变、
除权后未调、前收变化后复权连续性差异超过 0.1% 等。映射代码 920 和其他证券分组，
前收不变且未匹配当日实施公告的因子变化中，至少 10 个大跳变且占比达到 20% 时扩查同组小变化。
读取此前一年内无歧义的告警证据，匹配原值恢复或延迟补调时用 related_date 标出此前日期。
possible_recovery 和 possible_catchup 仅供串联取证，不核销、不覆盖恢复日。
报警只提供线索，没有前次有效报价时不能凭空确认断点。处置见[复权补充](../modules/data_pipeline.md#复权因子补充与隔离读取)。

**普通交易日的复权收益偏差与价格区间**

[日行情](https://tushare.pro/document/2?doc_id=27)的 `pctchange` 是百分数，按除权前收计算。
每个合格证券日均对照 `pctchange / 100`、`close / preclose - 1`、两日原价乘各自因子推算的收益，
以及只读两日已存 adjprice 收盘得到的收益。推算使用[有效因子](../modules/data_pipeline.md#缺失复权因子的处理)，前日缺失先回查自己的历史。原报缺失仍保留在证据里。
绝对差超过 0.1 个百分点时，按价格分区、因子连续性和日行情分别提示核查。这个容差用于过滤
因子取整和行情小数误差，不能直接据此核定补充值。

独立使用 [stk_limit](https://tushare.pro/document/2?doc_id=183) 存入 `trade/day_limit` 的逐日逐股
`up_limit` 和 `down_limit`，据此适配不同板块、风险警示和历史规则。原收盘直接与两端价格比较。
各收益用 `preclose × (1 + 收益)` 还原为同一价格口径。收盘允许半分误差，原报另含涨跌幅末位舍入误差，
两种复权口径的容差取半分和前收的 0.1% 中较大者。缺行、重复或无效区间单独提示，
不套用固定比例。整个分区不可用会记录检查不完整，其余核验照常进行。

两项检查均跳过上市起前 10 个交易日、无可用上市日期、缺上一交易日报价、任一端标记停牌或
无成交，以及涨停价至少 99999 且跌停价不超过 0.01 的特殊报价。前 10 日是本项目的保守过滤窗口。
按相邻交易日判断，周末、节假日不算停牌。报价缺行也可能来自缺数，不能据此确认复牌。
独立的因子缺失、归 1、除权衔接检查仍然保留。

日志 `return_alerts` 为两项检查合并去重后的证券数，`outside_limits` 为其中越界的证券数。
同一证券日沿用原有原因，JSON 的 `return_check` 保存四种收益（小数）、与原报之差
`deviation_pp`（百分点）、当日上下限和越界的字段。如 adjprice 分区不可读，记录检查不完整，
改用推算收益记录偏差。诊断不创建或修复生产价格分区，不触发下游。另用同一计算入口在内存核对日表五价及缺行。检查失败同样进入待补查清单。

**按报警证券核对长周期版本**

按开发版服务器日更流程（部署及实机续查待验），普通交易日推算或已存复权收益与原报相差超过 0.1 个百分点时，
[历史比对](../../src/data/download/tushare/factor_review.py)按代码和本次上市日隔离，从 1997 年与本次上市日中较晚者查到报警日。
只调用 Tushare adj_factor，按最多 15 个自然年分段。每次日更最多处理两个证券日，北京自然日最多四次请求，请求间隔至少四秒。
同一证券日去重，余项下次日更续查，已校验的分段不重抓。连续三次失败移入 incomplete 待人工核对。
无报警且无积压时不查询、不另写日志。检查不调用大模型，失败只告警。

证据在 results/custom/adjfactor_governance/factor_history 下。archives 存放带摘要的逐股版本，按截止日取更早的最近存档，
仅比较重叠日期。reviews/日期/代码 的 comparison.csv 和 summary.json 记录原始行情按同股前填、仅换当日、整段重取三种收益与原报的差，
区分历史变动区间、当日是否变化、存档差异、新增偏离与覆盖缺失。历史部分按相邻实报计算，复牌及换码边界仍须核实。
因子数值差、收益差和材料不全须分开看。当天因子相同也要查历史，整段套用造成更早异常时不得直接采纳。

**日更原邮件中的复权结果**

任务结论列中文摘要。异常变更或待补交时附 `adjfactor-daily-YYYYMMDD.json`，项目日报先读 changes，再按 events 中的交易日、原码、偏差、历史变化、后继及证据位置复核。等待两个交易日仍未查清时提醒一次。原日期复查通过和历史核准分开。无变化且上次附件已留存则静默。下轮实际日更核验任务通知 ID 和原件摘要，漏交复用事件补投，不额外发邮件。回执异常只隔离该份，未决项继续在服务器保留。详见[状态与证据](adjfactor_daily.md#现行实现和处理入口)。

Announcement requests run independently by exchange. The crawler refreshes
unfinished exchanges under the [configured retry limits](#announcement-recovery).
Completed partitions leave the race.

Daily runs track completion by exchange and Beijing calendar date. A successful
write covers the rest of that day. Yesterday's file is fetched once after Beijing
midnight if its last successful write was before midnight. Older existing files
are reused, and missing files remain eligible until a write succeeds. A valid
empty response counts as a successful write. An explicit forced date range can
refresh existing files. A malformed page or missing pagination fails the fetch.
Rows outside the requested exchange or date range fail publication. A synchronous
run requires a successful result for every requested partition. The asynchronous
BSE fetch checks that the page count stays consistent and checks the total row
count when supplied. An explicit empty list with zero pages and no reported
rows is a valid empty response.

### Announcement recovery

The [scheduled announcement task](../../scripts/1_autorun/9_announcement_update.py)
runs at 07:15 and 18:05 Beijing time. At the normal 18:00 cutoff the morning
target is yesterday and the evening target is today. Each run forces all three
exchanges for its target and also picks up missing or stale partitions.
It runs the three phases below under the same download lock. The scheduled task has
a one-hour timeout. An unchanged old file cannot confirm a forced refresh.
Unverified target files stay eligible for the daily pass. If the receipt is
damaged or carries the wrong date, the partition must be newer than the
receipt. A successful retry preserves the damaged receipt for review.

During a daily run the English summary lists each exchange's unique row count,
additions from the last matching write, update time and route. It also reports
the scheduled outcome, retries and any gaps when the download is skipped.
Unknown additions indicate a missing or superseded receipt.

When the first pass fails, `UpdateAPI.daily()` launches one [recovery process](../../src/data/crawler/announcement/recovery.py)
for unfinished exchange days. Downstream work continues as soon as the core
freshness check passes. Standalone data updates and forced refreshes keep
their existing behavior. They do not start this process.

1. The [first pass](../../src/data/crawler/announcement/async_race.py) races
   proxies per exchange. After the initial pool, each exchange with unfinished
   partitions can refresh and race up to three more times, set by
   `announcement_race_refresh_rounds` in [project.yaml](../../configs/preference/project.yaml).
   Each round allows up to ten proxy attempts per partition and five concurrent
   replicas at the defaults. Completed partitions leave the race.
2. The [recovery worker](../../src/data/crawler/announcement/retry_worker.py)
   handles partitions serially, newest date first and BSE first within each
   date. It tries up to five distinct usable proxies by default, taking the
   remaining candidates from the first pass and fetching one fresh batch per
   exchange when there is room. After discovering usable proxies, it queries
   that exchange before discovering for another. `announcement_recovery_max_proxies`
   sets the per-partition limit. Zero skips this phase. Each fetch has 45 seconds.
3. After the serial proxy phase finishes for all partitions, one direct fetch
   is allowed for each remaining download failure. It clears proxy environment
   lookup and has 90 seconds, including pagination and HTTP retries. The exchange
   sees the host's outbound IP on this attempt. A partition that cannot be saved
   remains incomplete and is checked on a later run.

The background worker has no batch deadline. It rechecks completion before
fetching and holds the announcement lock through publication.

All announcement entry points, including forced downloads and recovery,
use a nonblocking `announcement-download.lock` under `PATH.runtime`. A busy
lock reports an incomplete attempt. Do not remove the lock file.
The [launcher](../../src/ops/announcement_recovery.py) starts a new session
without the parent’s daily locks. In a Linux systemd service it submits
a transient user unit so that the download can outlive the original service.
The host must have a reachable systemd user manager for the service account.
A failed handoff produces a failure receipt. Check the user manager and
the affected days before retrying. Submission can briefly remain in the
daily unit. The worker takes its own shared code lease for version safety.
Other supervised processes retain the usual scheduler rules.

The daily parent checks once at exit and returns immediately. If the worker
has finished, the daily conclusions list the result for each exchange and date.
If it is still running, `Announcement recovery still running` gives the PID or unit,
partition count and path to the final `result.json` under `PATH.runtime`.
The worker continues and publishes one atomic result there without sending
mail. Check this file and the affected partitions before marking gaps resolved.
If the worker has exited without a result, verify those partitions directly.
A skipped `already completed` invocation performs no downloads.

### Storage and delivery

The [storage task](../../scripts/1_autorun/10_storage_insights.py) is scheduled
for 08:30 Beijing time and waits for the daily execution lock. Daily updates
keep production synchronization and [summarize saved storage reports](../../runs/artifact_exchange/README.md#存储洞察日报)
without walking the tree. Both scheduled tasks use Task Center and Mail Archive
only, including failures. Check the archive for the final result. Daily email
delivery remains enabled.

### Data quality

Tushare financial updates verify pagination and coverage before replacing each period. See [financial download checks](../modules/data_pipeline.md#tushare-downloadtushare). Historical corrections run through [continuous maintenance](../../configs/automation/README.md#continuous-data-maintenance).

For the 837821.BJ to 920821.BJ transition, daily update checks the verified
collision before starting downloads. If continuous maintenance has yet to finish,
daily update resumes the same repair from its shared partition receipts. Each
old row must match the known carry and the current row must match its source
before publication. An absent target partition remains with its normal updater.
If the 2025-09-30 adjusted price is absent, the repair verifies the carry
against the single matching raw quote times its effective adjustment factor in memory.
This leaves earlier price files untouched. Daily update can fetch a missing
quote for a colliding predecessor before publishing
newer sessions. It checks other missing sources again after core downloads and
before dependent risk and custom updaters. A source mismatch or a collision
outside the frozen price window stops daily update and reports the partition.

Check the machine-local `market_ticker_alias_v1/progress.sqlite` receipts for
`prices` and `labels`. A null file version means the target was absent.
On the affected server, verify 293 price files and 154 label files, then
check the next session's prices, portfolio returns and label loading.
Original files are kept in each affected directory's
`.market_ticker_alias_v1_backup` folder for the initial revision.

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
Trading, summaries and notifications run last. The conclusions distinguish
[delayed sellside data](../modules/data_pipeline.md#sell-side-sql-downloadsellsidefrom_sqlpy)
from [unavailable tracking portfolios](../modules/trading.md#implementation-and-evaluation).
Standalone factor updates use `scripts/3_factor/.0_update_factors.py`; data block
preparation uses `scripts/2_data/0_train_data.py`. The source-to-model rollback starts
from a frozen input revision. See [数据与因子回滚](#数据与因子回滚).

### Factor plans and stage times

The archived HTML includes `Factor plan` and `Factor stage` lines. The plan
records the search window, actual factor-date counts and job count. Daily and
weekly statistics have separate maturity cutoffs. Within each group,
`current` counts targets on its cutoff and `earlier` counts targets before it.
Market and pooling jobs show their selected dates separately from the search
window. The stage reports discovery and processing seconds and the outcome.
Compare runs with the same update cadence and planned dates. Existing stock
worker timings show how processing time was distributed.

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

统一回滚依次发布源表、日行情和停牌复权价、上市参考价、回滚窗口内已发布的每日 ST 分区、CNE5、前瞻收益标签、附属数据、市场和股票因子、组合权重及因子、日周统计、因子表导出、年度组合输入以及 fit 和 predict 的数据块。市场因子和 CNE5 读取保留的预热历史。前瞻标签与统计按收益期和交易滞后回推起点，并且只重算截至本次截止日已成熟的结果。年度组合输入从 D 重算跨日收益，从下一交易日重算成分。数据块保留受影响窗口外的日期，按正常处理器应用上市掩码，写入新的训练恢复签名，再清理原始数据块缓存。有高频因子纳入回滚计划时，预检要求对应日期的一分钟和五分钟输入已入库或包含在冻结批次。其他分钟输入尚未到达且没有受影响的已发布数据时，由后续日更填补对应分钟特征。

输入包如更改股票上市或退市日期，新旧日期都必须落在冻结的回滚区间内。增加或删除证券、改变区间外的日期时，执行器在写入前报错。此类订正需单独规划历史重算。

回滚执行器对计划中的写入文件先做备份，校验通过后才记录阶段完成。使用相同参数续跑时，执行器复核已完成的阶段，按备份还原中断阶段后重算。全部校验通过后，恢复排队工作。队列与训练断点处理见[回滚暂停与恢复](../../configs/automation/README.md#回滚暂停与恢复)。

## 财务非首次版本附件

日更在最后一个财务下载任务结束时整理财务附件并串行执行当日 PIT 检查。核心下载提前退出时，仍会处理已登记的变化。按表和报告期在 `financial_disclosures/windows/` 记录 Tushare 截止日和分区文件标识。成功且内容未变也写回执，保留原分区修改时间。同一截止日重试只补未完成、回执损坏或分区变化的报告期。仅对未来报告期的预告、快报和披露日历复用已确认的空响应，文件出现即失效。

三表及指标继续按实际披露日回查最近三天并追赶游标缺口，保留历史轮查。当前进程可复用已核验的同一份下载。次日早上仍检查迟到的调整前报表。手工覆盖和回滚沿用原路径。日志分别记录下载、比对、存证、写入、附件和 PIT 耗时。

Polars 提取候选差异后逐值确认，保留重复次数和空值。类型或精度不适用时回到原比对。存证、候选检查、附件和 PIT 共用增删明细。新待补包只裁去无关证券，变动组保留全部候选，旧格式待补包可继续处理。

当已有证券及报告口径发生新披露、同日改值、日期更正、撤行或重现时，日更原邮件附带 `financial-revisions-YYYYMMDD.zip`。压缩包含 `manifest.json` 以及每组完整的前后 Feather，记录字段变化、供应商日、归档时间、已知下载时间、入库或待审状态。没有需报告的变更或待补明细时无此附件。原始下载证据继续由服务器留存。

单期明细整理或附件生成失败时，原版本回执和整理所需的快照保留在服务器 `financial_disclosures/daily/pending/` 或备用待补目录，由下一次实际执行的日更继续尝试，无需重新下载或覆盖财务分区。单期失败时仍附送其他已整理成功的明细。补送包沿用当次日更的文件名，清单中的原观测日和入库或待审状态仍以原回执为准。下轮日更按原任务邮件 ID 和附件摘要核对持久化邮件，确认后才清理待补快照。进程在邮件留存前退出时，下轮重新打包。

若主备目录均无法保存快照，日更结论会记录原始差异回执和手工补件状态。从该回执的下载时刻核对原分区版本、恢复前后候选并生成补件。持久化邮件回执损坏时保留相关快照供核对，其他明细继续处理。

v0.8.17 起，已入库的资产负债表、利润表、现金流量表、指标及相关披露、快报、预告变更按证券和报告期登记到 `financial_disclosures/daily-pit/pending/`。日更按新版规则检查受影响的可见区间，包含首次同版冲突、换码和迟至以后才生效的变化。无异常时不附预检明细。异常或检查错误随原邮件附 `financial-pit-YYYYMMDD.json.gz`，检查失败留待重试，已交付项目按邮件持久化回执清理。仅待审的下载仍按前后版本附件处理。日更检查不更换生产读值，也不自动核销。见[本机分流](financial_pit_review.md#全历史区间预检与本机分流)。

日更日志用 `Daily PIT` 标明当日无到期变化，或列出已检查分区、区间、冲突和错误数量。异常按表、证券、报告期、可见区间和字段定位。全历史检查只约束 v4 回放。日更检查发现冲突或检查本身失败时，仍进入原有后续处理，单个因子计算失败按既有任务机制记录并重试。

本机项目日报从已同步的原邮件读取附件。根据资产、负债、权益、股本、营收、每股指标和跨表主体关系筛出高风险变化，可核对交易所、巨潮资讯或发行人公告原件。日报列出已解释、仍需取证或建议作废的证据和最小处理范围。修正由用户确认，按 [PIT 作废规则](financial_pit_review.md#银河微电作废与六期指标承接)交接。
