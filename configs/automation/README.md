# Project scheduling

## Module and configuration boundaries

`src/ops` owns the watchdog, CLI recovery and scheduling control (workers,
installation, admission, recovery, Git updates and autofix). Use `src.ops.scheduling`
for scheduling commands. Workers use `src.ops.tasks` for snapshots, output storage,
remote archives and patch progress. The monitor UI in `src/api/task_monitor`
filters and pages these results. Keep worker imports independent of the UI.
See [task and operations boundaries](../../doc/architecture.md#任务与运维边界).
Publish source and installed entrypoints together in an idle maintenance window.
Historical service snapshots remain readable for rollback with matching old code.
General mail, script locks and task database helpers remain in their existing packages.

Use `scheduling.run_store.active_runs` for a read-only snapshot and
`scheduling.maintenance_activity.training_blocker` for the full activity check.
Read patch state through `src.ops.patch_ledger` and acquire leases through
`src.ops.patch_admission`. The desktop worker in `src.ops.scheduling.desktop_upgrade`
and the scheduled Git worker share bounded commands in `scheduling.checkout`.
The desktop command, opt-in setting, manual upgrade procedure and lock files stay unchanged.

The queue settings, owner and `idle_queue.lock` live in `src.ops.scheduling.idle_queue`.
Use `idle_worklist` for dispatch and execution. Installation status files use
`src.shared.file_ops.atomic_json`. Keep the existing admission locks around multi-file
changes. A single atomic file replacement cannot serialize the transaction.
`upgrade_mail_store` handles the existing `git_update_mail` table in `runs.sqlite`,
including handoff of completed patch batches. `upgrade_notifications` handles
delivery and retry. Preserve notification IDs when retrying across revisions.

This directory is the single editable source for non-training automation settings:
`tasks.yaml` registers tasks, `updates.yaml` / `backfills.yaml` set calendar times,
`maintenance.yaml` configures watchdog workers, `hosts/` supplies host overrides,
and `autofix.yaml` declares one-shot repairs. See [autofix operations](AUTOFIX.md).
Model/worklist/RL configurations and `.secret` machine settings stay in place.
The existing daily, weekly, backfill and installation shell commands use the shared
checkout launcher. See the [launcher guide](../../runs/README.md#启动入口) for
interpreter selection and [machine registration](../../doc/modules/project_infra.md#machine--srcprojenvmachinepy).

Calendar task entrypoints use stable names. At launch, the runner looks in
`scripts/1_autorun/` for either `<name>.py` or `<digits>_<name>.py`.
For example, `weekly_update.py` and `12_weekly_update.py` each serve the
`weekly_update` task. Keep exactly one matching file per entrypoint. Both
installation preview and task launch report missing or ambiguous matches.
The manual RCQuant backfill also accepts its existing dot-prefixed filename.

Training workers and the CLI use the same matching rule in `scripts/4_train/`
for `schedule_model`, `train_model`, `train_rl_experiment`, `resume_rl_experiment`
and `factor_sequence_verify`. The last three also accept a leading dot. Keep
exactly one match, including across visible and hidden variants. Installation
preview checks the scripts used by the configured workers. Launch and checkpoint
resume resolve the current filename. Renumbering a script leaves the installed
service, queue identity and prior task logs intact. Explicit Autofix declarations
continue to use the exact script path authorized for that request.

## 临时暂停 Watchdog 自动任务

在服务器 CLI Hub 选择 **Non-Research Operations → Watchdog Manager**，管理器会在当前终端工作区的分屏打开。
暂停操作需要在已安装 Watchdog 的主机和项目副本中执行。

服务器本机管理员也可从「项目管理 → Watchdog」暂停任一类或两类，并分别恢复。网页的「两类都暂停」会各自保留较晚的截止时间。
如果任一项会超过首次暂停起的上限，两类的有效截止时间都保持原值。访客可以查看两类暂停状态及其预计恢复时间。
**Pause Business Tasks** 管理日更、强制日更、周更、生产模型更新、夜间维护、持续维护、
百度网盘备份、闲时训练、自动续训、因子序列验证和 RL 实验。
**Pause System Updates** 管理自动 Git 更新、自动版本补丁和 Autofix。
两项各自显示状态和预计恢复时间，支持暂停 10 分钟、60 分钟、自定义 1 至 240 分钟和手动恢复。
每项从首次暂停起最多延长至 240 分钟。截止时间保存在本机，关闭 CLI 或重启后仍有效。

也可在服务器项目目录运行以下命令。省略 `--minutes` 时默认暂停 10 分钟。

```bash
bash runs/install_schedules.sh pause-tasks --scope business --minutes 60
bash runs/install_schedules.sh pause-tasks --scope system --minutes 10
bash runs/install_schedules.sh task-pause-status
bash runs/install_schedules.sh resume-tasks --scope business
bash runs/install_schedules.sh resume-tasks --scope system
```

旧命令省略 `--scope` 时仍同时控制两项。升级前已经生效的全局暂停保留原截止时间，
随后可分别恢复。

业务暂停后，持续维护在安全断点退出，恢复后从账本续跑。其余已获得准入的业务继续执行，
包括正在执行的一轮百度网盘备份。处理存档前，可分别检查共享执行锁和备份服务状态。
Watchdog 的监控、邮件和定时登记继续运行，手动批准的安装仍走原安装流程。
仅暂停系统更新时，业务可以继续通过正常准入；已切换但待验证的 Git 和未完成的版本迁移仍受原有保护。

首次升级后按安装预览更新 Watchdog，百度网盘备份的独立工作包和本地配置需要一并更新。

恢复后，现有 worker 在下一轮调度中处理仍符合条件的任务。暂停截止前已入队的定时请求保留各自的
时段和队列身份，按原优先级执行。截止后入队的请求按原重叠策略处理。已关闭的夜间维护、RCQuant 时段仍会过期。工作清单
和 RL 在恢复后重新检查当前配置与完成记录。

## Overnight production training

The `production_model_update` task checks registered production models daily at
00:10 Asia/Shanghai. It shares the `daily_update` execution lock with both daily
update modes. Requests queue when the lock is occupied. Production training waits
for current data and reserves fit priority for the entire batch once due models
are found. It logs contention as it happens and sends the wait and acquisition
notices once a model update starts. Batch completion has its own summary.
A completed check with no due models records `Skipped`. If data readiness changes after
admission, the attempt records `Paused` and the calendar request returns to the queue.

Daily update refreshes prediction inputs, publishes daily predictions and updates
their portfolios. It resumes factor tests before trading and summary generation.
The overnight production task handles model fits, tests and evaluation metrics.
The evening summary may show the previous trading day's model evaluation.

Daily update also records `Skipped` when a scheduled run finds a successful
record for its target trading date and `forfeit_if_done` is enabled. A started
script with a `Skipped` result archives its summary and reason without queuing SMTP,
even when the launch enables email. The prior
success record remains available for dependent tasks. A forced daily run bypasses
this check. To report an explicit result from a `ScriptTool` entrypoint, return
`ScriptResult.success()`, `ScriptResult.skipped(reason)` or
`ScriptResult.deferred(reason)`, and use `raise SystemExit(main().exit_code)` in
the CLI entry. `Success` and `Skipped` exit with code `0`, `Error` with `1`, and
deferred work with `75`. The scheduler records the result and its reason separately
from the process exit code. Both queue implementations record script failures as
`failed` and supervised termination as `killed`. A terminated attempt stays
terminal even if its process exited with code `75`.
If the parent exit code is unavailable, a managed calendar run can settle as
`skipped` when its stored script outcome and the linked execution's `skipped`
status and exit code `0` agree. The parent exit code stays unavailable.
For a systemd launch, the same service invocation must also have a verified
normal exit. The stop observer saves the invocation's exit result before the
next tick can replace it. The watchdog waits while that invocation is settling.
An explicit stop or a newly observed exit takes precedence.

## Installation and maintenance

The original RCQuant missing-minute backfill is complete and
`rcquant_sec_backfill` remains available for manual use. The server schedule
`nightly_maintenance` runs at 21:00 Asia/Shanghai and uses the existing
RCQuant execution lock. Run `plan --diff`, `apply` and `status` on the server
once to replace the old `rcquant_sec_none` timer. An installed timer that still
uses that task name runs the current nightly entrypoint. The configured handlers, cutoff and grace period are
read from `configs/automation/nightly.yaml` on each run. By default an active run
stops starting work at midnight. At 00:10 the supervisor forcibly ends runs
admitted before that cutoff, including a child whose creation crossed midnight.

For an immediate foreground run on the server, execute
`PYTHONPATH=. .venv/bin/python scripts/1_autorun/1_nightly_maintenance.py` from the checkout,
or launch `1_nightly_maintenance.py` in the Task Center. The manual run uses
the same supervisor, execution lock, checkpoints and cutoff as the timer.
A manual start uses the next configured cutoff strictly after it starts.
With the defaults, a start at or after midnight can run through the previous
night's 00:10 deadline. The shared lock still applies while the previous run
is exiting. If the run is active at 21:00,
the calendar records the slot as skipped. If it has finished, the timer runs
normally and checks the saved progress.

The first stage, `rcquant_alt_minutes`, fills gaps in `trade/cb_min`,
`trade/fut_min` and `trade/etf_min`. It walks trading dates newest first
from the day before each asset's daily update starts (currently 2023-05-31)
through 2010-01-01, handling CB, FUT and ETF in that order on each date. Futures
night sessions retain their original timestamps. The backfill checks every bar against
the requested day or its preceding night session, including Friday night for Monday.
A supplied trading-date label must also match. A mismatched provider response leaves
the gap open for retry. A mismatched raw cache is fetched again.
A confirmed empty session ends the history search for that asset. The date and
reason are stored in `PATH.miscel/Rcquant/.alt_minute_backfill/cutoffs.json`.
Other assets and newer gaps remain eligible.

Before 21:00 Beijing time or on hosts where RCQuant updates are disabled, this
stage skips before opening the quota ledger or creating its state directory.
The plan log lists the count and date range of eligible gaps per asset before
the first download. A quota limit is recorded for that night and yields to
`minute_downstream`, which can run from local data.
The installed nightly timer reads the stage list on each run. To run the backfill by itself, launch `7_rcquant_alt_min_backfill.py`
in Task Center or run it from the checkout:

```bash
PYTHONPATH=. .venv/bin/python scripts/1_autorun/7_rcquant_alt_min_backfill.py
```

### Continuous data maintenance

The server installs `learndl-aux-continuous-maintenance.timer` and its worker
with the scheduling installer. Run `plan --host mengkjin-server --diff`,
`apply` and `status` in an idle installation window. The old nightly
worker can still resume local maintenance until the new installed snapshot
enables the continuous worker. When the switch takes effect, recheck the
historical bounds and first pending items in each ledger.

The worker checks for work every minute and has no time window. The numbered
`8_continuous_maintenance.py` script uses the same supervisor. When daily,
weekly or nightly work is ready, continuous maintenance waits at the next
safe checkpoint. Its process and in-memory state remain alive, and it resumes
after the priority workers release their compute leases. Formal upgrades and verified experimental revisions use the [one-hour priority window](#upgrade-priority).
Version patches and Watchdog installation retain their own checkpoint requests.
An ordinary Git update stays pending while other business tasks hold their
leases. The Git worker requests a checkpoint exit only after verifying that
continuous maintenance holds the remaining leases. The handoff ends when the
Git worker exits or after 60 seconds if it cannot acquire its leases. After
checkout verification, continuous maintenance resumes from the ledger and can
run alongside ordinary research training. During a manual rollout, a worker
already running the older code can finish normally, and the next launch will
support this handoff. To activate it sooner, use **Pause Business Tasks**, wait
for continuous maintenance to exit at its checkpoint, and resume business
tasks. Version upgrades still request a checkpoint exit from older workers.
A separate supervisor stops the managed process group after
15 minutes without a checkpoint, persists the failing Git commit in the
scheduling runtime and alerts once. A verified different commit reopens the lane.

The checkout worklist in [continuous.yaml](continuous.yaml) declares the stable
task ID, handler, task revision, stage revisions and dependencies. Add new
handlers under `src/ops/maintenance_jobs/`. The supervisor compares
the previous effective worklist with the verified checkout before admitting
compute or reporting idle. It sends a single change report when tasks, dates
or calculation contracts change, including changes that leave an empty list.
Keep task and stage IDs across renames, moves and implementation-only changes.
Increment an affected stage revision when its inputs or outputs change.
Downstream stage contracts inherit that revision through `after`. Use a new
task revision when its whole output contract changes and a new top-level
`mechanism` when changing the maintenance protocol. The ledger also records
changes made by a rollback, so prior output receipts cannot mask an incompatible
revision that has already published to the same path.

Call the supplied safe checkpoint outside writer locks. Each task chooses its
reporting boundaries via `maintenance_stages.stage`, with a predicate reading
its durable completion receipt and a callback committing outputs and that
receipt. Call `progress` with cumulative durable work inside long stages.
Use distinct IDs for individual DataBlocks. A discovered DataBlock with
its own declaration can use `revision: retired` to stop pending work;
keep the original ID to preserve historical reports. A handler returns
a status and detail.

Keep the original manifest frozen. Add closed historical date intervals as
`ranges: [[20261130, 20261204]]` on the same task. Later extensions preserve any
fully retained intervals. A contraction stops processing withdrawn dates and
keeps completed stage receipts and reusable dated receipts inside the retained
interval. An unfinished DataBlock can rebuild against the shortened target
before publishing. Dependencies process additional upstream intervals with
their own historical outputs. Daily update continues to own dates beyond the
repair scope. Declare prerequisites in the order the handler can verify them;
the runner stops a stage if its prerequisites have not reached completion.

### Parallel factor replay

Parallel replay defaults to disabled. The current full financial replay opts
in through `maintenance_replay.jobs.financial_history_replay/financial_history_replay_v3`
in [factor.yaml](../preference/factor.yaml). The exact job ID and revision select
the override at admission and pool resizing. Other jobs retain the defaults.
Before opting in, compare serial and
parallel outputs in isolation, including an interrupted day, a priority
handoff and a worker failure. Verify throughput, memory and training overlap
on the target host. When enabled, maintenance uses consecutive trading-date ranges for the
factor-value stages of broad financial replay, formula repair, minute
consumers and fund holdings. The defaults allow four financial or formula
workers and two minute, UMR or holding workers. Formula stages containing
minute factors use the two-worker limit. Each worker keeps its date and family
caches, and the coordinator publishes validated values under the existing
output locks. PIT evidence and priority review, factor statistics, risk stages
and DataBlock publication follow their existing paths.

The next process uses the existing frozen scope, revisions and item receipts,
including a partial day. Normal priority tasks wait for the pool to drain
before receiving the compute lease. The coordinator recreates workers after
reacquiring the lease, so their caches reflect the current data. System
upgrades use the existing checkpoint handoff.

Financial workers offer a park point between completed, uncached PIT
snapshots about once per second during long ranking calculations. The
coordinator checks resource limits every ten seconds and requests a regular
pool checkpoint every minute. Priority work and resizing can request an
earlier stop. Only a fully parked pool advances the safe clock. A stop
inside a factor leaves that factor pending and retains earlier receipts.

The `maintenance_replay` settings in [factor.yaml](../preference/factor.yaml)
control concurrency and the CPU and memory reserved for other work. Managed training
normally caps the pool at two. The v3 financial job allows four calculators even
during training, subject to CPU and memory limits. It partitions values, components,
composite and residuals by date. Residuals start after risk and labels finish.
To resume serially, set the job's own `enabled: false` or set the global
`max_workers: 1` before the next process launch. Keep existing receipts.

Each pool must match the clean admitted checkout and the coordinator's
loaded financial input snapshot for financial and formula work. A mismatch
defers work to a new process. Workers cannot deploy missing dependencies.
Worker logs are drained before each receipt. A changed formula target
defers publication. After a lease handoff, the stage rechecks fingerprints
before sealing. Unchanged dates retain their existing receipts.
Idle worklist training also limits concurrency. Live resident memory is
included before the first completed date.

For v0.8.10 keep the active v3 ledger and inventory. At the first values
resume, verify the independent [earnings review](../../doc/workflows/financial_pit_review.md#earnings-20261226)
and the coordinator and worker `earnings` fingerprints. Check the frozen
profit dates against the new per-date receipts before accepting downstream
outputs. A previously sealed values stage without that scope requires review.

On the next v3 resume keep the 422-key plan and its receipts. Verify the
combined 429-key earnings digest and the 33 additional issuer versions.
Check all 40 `filing_disclosures_20261226` receipts and compare the new
`scope/filing_followup_20261226` with `filing_followup_20261226`.
The original and additional plans share one comparison per overlapping
factor date. Inspect CNE5 leverage and growth in the full exposure stage.
Count archived `prelisting_events` separately from pending observations.

Task Center shows dated ranges, estimated remaining work, throughput and
observed worker memory peaks when it receives a safe checkpoint. Stage logs
also record timing coverage, range estimates and drain latency. Use durable
item counts for completion and stage receipts for downstream admission.

While workers are active, Task Center also shows process IDs, the current
date and factor, and the latest eight warnings or errors. These observations
refresh independently of safe checkpoints. The coordinator relays worker
console output with the process ID to the existing segmented maintenance log,
which preserves alerts, repeated-hit summaries and tracebacks. Recoverable
holding errors and worker exits include the affected date and factor when
available. Checkpoint timeouts retain the most recent activity from the same
run and stage alongside the last safe checkpoint.

### Task-specific behavior

The minute downstream and formula repairs reuse their existing ledgers and
backup files. The formula repair keeps the v2 value receipts in
`stock_factor_formulas_v1/progress-v2.sqlite`. It finishes the nonfinancial
inputs and transfers outstanding statistics and blocks to the unified replay.
Use `financial_history_replay` as the completion prerequisite for these derived outputs.
When both repairs are eligible, the independent fund holding job runs before
financial replay. Its existing retry deadline and stage receipts still apply.
<a id="holding-review"></a>

The separate fund holding job audits all expected historical dates for the
12 holding factors, rewrites changed values, fills recoverable gaps, updates
eligible daily and weekly statistics and refreshes existing `holding` fit and
predict DataBlocks. Its receipts are in the machine-local
`holding_disclosures_v1/progress.sqlite`. A fixed-range holding rebuild may
retain an existing all-NaN date from a completely empty shard only if the
normal processor reproduces it in the frozen portion of that month with
matching axes and no values on the empty slice. Check the staged month,
including resumed copies, against all recomputed securities, features and
values before publication. A mismatch reopens that month only. Check
`layout.verified_empty_dates`, the fresh copy receipts and the published
coordinates. A missing live date still blocks publication. The older
`changed during publication` message also covered missing dates. Compare
the original file identity and date sets before attributing a retry to a
concurrent writer. Verify losses on both common and removed securities
against source factors and eligible fund disclosures before acceptance.

The December 2026 `holding_disclosures_v1` rebuild published 3,739 fit dates
and 101 prediction dates. On December 26 the owner closed the separate review
of the 926-date comparison without a manual audit of individual values.
Keep the comparison as historical evidence. Do not reopen it in daily reports
or schedule another rebuild based on those differences alone. Investigate
new publication failures, lost coordinates or new evidence of incorrect values.

The `market_ticker_alias` job verifies and removes the old 837821.BJ carry
from the frozen adjusted-price and return-label partitions. Daily update
can use the same receipts before it reads those inputs.

The `financial_filings` job verifies the four core tables. It reuses
the original recent and history stages. The coverage stage accepts their
published receipts, strips any legacy appended disclosures and fills every
intervening quarter through the last closed period at plan creation. Start
periods are 2012 Q4 for balance, 2018 Q4 for cash flow, 2019 Q4 for income
and 2021 Q4 for indicators. Missing partitions enter the worklist too.
A competing daily publication causes a retry and invalidates any cached
pages from before that publication. Checkpoints precede each request and
publication. Daily downloads own subsequent reporting periods.

The original `financial_replay` is retired. Its ID keeps the historical
dependency chain intact. `financial_versions` retains its independent input
receipts. No retired replay ledger is opened for new factor comparisons.
The v3 replay retained its receipts under the existing
`financial_history_replay` task. Keep the old progress databases intact.
On upgrade to v0.8.9, start with new `progress.sqlite` and `conflicts.sqlite`
under the v3 revision. Do not copy v2 checkpoints. Verify that the coordinator
and all financial workers include the [recovered Feather statements](../../doc/workflows/financial_pit_review.md#feather-历史披露补充)
in their input fingerprints and calculations. Recompare every financial factor
date, keeping existing published partitions until a checked replacement is ready.

Start with the [disclosure baseline](financial_pit_20261225_baseline.csv)
and the [Mac evidence workflow](../../doc/workflows/financial_pit_review.md#全历史重算与本机验收).
The `pit_review` stage compares all 1,382 known keys, including later blocked
boundaries. Inspect `scope/boundary_counts` and individual receipts. The
`inventory` stage freezes the cutoff, factor groups, stored dates and gaps.
Inspect unpublished factors and missing trading inputs before acceptance.
Only this revision can resume from its own per-stage receipts. Compare
`universe_errors` with completed `values` in the same stage.

A continuous segment records PIT candidates and hit counts by disclosure,
field and optional check date or factor in the additive `pit_notice_state`
table. Routine notices with unchanged repeats remain archived. A changed
candidate, new context or incomplete scan requires review. This state never
decides selection, completion or replay scope. Factor warnings include a
review reason. The notice comparison retains that reason alongside the
candidate string, so a new classification alerts even after an older run
recorded the same values. Existing untagged notices remain readable.

`financial_history_replay_v3/conflicts.sqlite` retains observed events independently
of log suppression. The existing remote publisher seals numbered pages on
the runtime share. Verify the published count against the journal before
closing a review. No event automatically changes history or starts another pass.
Use the journal for all affected factor contexts. Unchanged, previously
blocked observations with matching inputs and verified boundaries receive
per-process hit summaries. New keys, changed candidates, unexpected blocks
and uncertain matches retain individual warnings.

`financial_mainbz` (annual from 2002) and `financial_dividend` (quarterly
from 2014 Q4) independently adopt the former auxiliary receipts. A failed
query is visible in the maintenance error notification and does not block
core replay. For an OFFSET LIMIT error, inspect the endpoint, filters,
offset and limit. Add a verified partition strategy before retrying.
See [download checks](../../doc/modules/data_pipeline.md#tushare-downloadtushare).

The full replay covers existing financial factors, announcement signals,
dependent composites and residual factors. It fills eligible interior calendar
gaps. CNE5 regressions use prior trading-day exposures in chronological order.
Check four exposure components, regression and risk calendars, and residual
labels. Statistics freeze mature daily and weekly dates when the stage starts.
Outstanding formula statistics and block dates are merged by identity. Existing
fit and predict blocks are rebuilt by category, with the dependent factor
sequence job owning factorseq and factorperf. Price returns remain intact.

Continuous maintenance snapshots include `financial_conflicts` for an
active segment with warnings. Sealed notices include distinct filing
fields, affected securities, warning and candidate change counts, and
examples from the full segment. For cross-segment totals, use the complete
task logs and deduplicate by table, field, security, period and disclosure day.
Review late arrivals and outstanding issues even after a successful run.

For new reviewed financial corrections, verify the data and determine
which persisted outputs need repair using the
[financial PIT review workflow](../../doc/workflows/financial_pit_review.md).

The `fcfe_values` stage of `financial_replay` rebuilds the six
`fcfetop_*` factors using the project's cash-flow formulas. It freezes
the existing factor partitions and missing update dates with available market
data within each factor's active dates and uses
daily PIT disclosures starting at 2018Q3. The existing calculation
start dates depend on the relevant quarterly, TTM and rank windows.
Predecessor vendor-recovery receipts can be retained for audit. No supplier
FCFE coverage gate applies to the new stage.

The December 16 disclosure corrections use `fcfe_values` v2,
`reviewed_values` v3 and `exposure` v3. The ordinary `values` inventory
and its item receipts remain valid. The reviewed pass includes `cfo_cf_qtr`
from 2023-04-28 and stored income-tax factors from 2022-07-06 for the
reviewed InventisBio disclosure. Growth uses the dated revenue-per-share versions for
920819 and 920932. The new exposure contract propagates to risk, labels,
residuals, statistics and DataBlocks. Residual dates are frozen again
against stored outputs at the residual stage. Earlier factor and label
publication intents within scope still feed downstream rebuilds even if
the latest comparison finds identical values. Do not reset the ledger.

On December 19 `financial_replay` starts with `pit_review` v2. Freeze the
[444 disclosure keys](financial_pit_20261219.csv) within the task bounds as
`scope/disclosures` in the existing `financial_replay_v1/progress.sqlite`.
Keep `disclosures` receipts keyed by table, field, security, period and
availability day. Each receipt records source rows, PIT boundary checks
and candidate comparisons when available. Resume from durable items.
Treat the summary as pending [acceptance](../../doc/workflows/financial_pit_review.md).
The second inventory adds the 920249 ROIC disclosure to the original 443.
The PIT reader uses the reviewed JSON filings independently of this CSV.
Compare the snapshots at the effective date even if the logged day has no
value. Keep the [four provisional selections](../../.resources/default_data/supplement/financial/PROVISIONAL.md)
open after replay. The Markdown record is for human review only.

Next, before the broad factor inventory, `income_review` v2 compares
existing dates for 13 factors. Start at 2018-04-28 for `lpnp`, 2018Q3
for the core-profit and seven vendor EBIT/EBITDA factors, 2022-04-21
for three ROIC factors and 2022-04-29 for `ratio_cash`. Respect each
factor's own start and the frozen task bounds. Carry actual writes into
statistics and DataBlocks. These inputs have no direct CNE5 dependency.
Keep the existing risk receipts and the vendor factor definitions.
Continue `fcfe_values`, `values` and subsequent stages with their original
inventories. Count dates already compared by the priority stage toward
overlapping plans without erasing receipts or changing denominators.

The December 22 v3 review merges [23 logged keys](financial_pit_20261222.csv)
with the earlier inventory. Six replace legacy entries without logged
candidates, leaving 461 distinct keys before filtering to the frozen bounds.
Keep all effective dates in the filing JSON. A missing value on an early
vendor date can be intentional. Inspect the actual disclosure boundary.
The priority stage now compares 65 factors on existing dates, retaining
the earlier 13. Include `income_review` in the exposure dependencies for
direct leverage inputs. Keep the original broad inventory, revision and
receipts. Check downstream completion independently.

The [December 23 inventory](financial_pit_20261223.csv) adds ten keys
(471 total) across nine disclosure timelines. Advance pit_review,
income_review and reviewed_values together to v4. Leave the job revision,
ordinary values, FCFE and their scopes intact. Validate the inherited
priority receipts against the new input windows and stock universe.
Check etop_augment from 2025-04-29 before valuation_augment. Downstream
stage identities follow their declared dependencies. Retain the v3 ledger
and verify old pending items together with new correction receipts. Inspect
`scope/priority` for the loaded filing snapshot, reused dates and issuer
targets. The initial bridge verifies the old v2 input snapshot and completed
stage under matching dependencies. It also checks the security sets on
disk for all inherited dates, including in-flight v3 receipts. An old v3 date listed in
`scope/priority.recheck` requires a new `universe_verified` receipt.
For a whole job already marked complete by a legacy worker, opt in to a
one-time check by adding `priority_evidence: {revision: v1, after: [income_review]}`
under its stages in continuous.yaml. This declaration reopens the job on
reconciliation without changing its existing stage namespaces. Check the
new stage receipt and the original correction dates. Leave the declaration
in place. Active jobs already run these checks without a declaration.
If that stage was already sealed by a legacy worker and a recheck is
outstanding, advance only the priority stage revision to reopen its
descendants. Keep the original ledger. Valuation rank windows use the
production 252/756-session calendar.
Subsequent priority revisions compare
both snapshots, including withdrawals and excluded vendor dates. Review
the dependency map, start dates and [acceptance steps](../../doc/workflows/financial_pit_review.md)
before adding a batch. Advance the comparison contract as well for changed
formulas or a new raw-data baseline. A `corrections` receipt covers the
intersection of the half-open windows with the frozen dates. Verify writes
and downstream publication separately.

If a replay reports an incomplete universe, compare the missing ID sample
with the listing history and the [security ID mapping](../../.resources/default_data/mapping/code/secid.json).
The 2022-07-06 `anndt_phigh` replay needs the 837821 to 920821 mapping.
Resume in a process that has loaded the updated mapping. Duplicate IDs and
unexplained gaps still block publication. During a full replay, an obsolete
row can be removed only when a unique listing in the security description
has a valid listing interval ending on or before the factor date. A missing row may be
added by the general rule only on its verified listing date. Use the actual
strict result even if null. One reviewed exception in `financial_replay`
covers only `liab_equ/20241231` missing SZSE 001391, listed on 2024-12-30.
It requires a unique active record, a finite recalculation and unchanged
peer values. No other addition or exit is allowed for this exception.
Check `writes.listed` for the actual listing date and compare the original
rows to the backup. Verify both the repaired and recomputed IDs against the entire
listed universe. For 2025-12-05 check `delisted` for 603388 and `listed` for
688795, including the missing first-day value in `anndt_phigh` and the
numeric value in `liab_equ`. Check both the backup and the final partition.

Match `universe_errors` against `values` in the same namespace. Two identical
pre-publication universe failures park that partition while independent
comparisons continue. Pending partitions prevent dependent publication.
A changed partition, description, mapping or replay implementation allows
a fresh attempt. After a repair outside these inputs, a new worker may use
a distinct `LEARNDL_FINANCIAL_RETRY` environment token to retry parked
partitions. Keep the token stable between attempts. Never clear receipts.
Writer failures and interruptions still stop the pass.

For example, 600898 was delisted on 2025-02-10. Check the original
`anndt_phigh/20250213` backup and the scoped `writes` receipt. Its
`delisted` map records the removed security ID and effective date. A removal
alone invalidates statistics and blocks in the existing rebuild plan.
Confirm the `values` receipt and dependent rebuilds separately. Keep the
same task ID, inventory, progress database and revision when resuming.

The `reviewed_values` stage folds the December 14 leverage-factor
corrections and the inventory and R&D supplement effects into the same replay.
The earliest disclosure scope starts at 2022-03-15
to include the relevant label lookback. Equity multiplier and liquidity
ratios are recomputed over their existing history to correct the source units.
CNE5 uses the published debt-to-equity multiple in market leverage and
passes missing long-term debt shares to the existing descriptor imputation. The previous `financial_reviewed_disclosures_20261214`
and `financial_fcfe_2026q3` worklist entries have been superseded by these stages.

Register additional value repairs that affect risk inputs before `exposure` and
make `exposure` depend on their stages. The final exposure pass compares the
combined result, updates the next-session regression for changed exposures
and follows those changes through the covariance, specific risk, residual
factor and label windows. Statistics and existing DataBlocks consume the
persisted factor and risk receipts. Keep the existing task and stage IDs
when extending the range. Declare the changed data revision when the inputs
or formulas change.

The independent `financial_pit_600816` job uses the reviewed 2019-12-31 balance
sheet announced on 2020-04-30. It intersects the frozen 600816 valuation replay
calendar with existing partitions. The four EV ratios start on 2020-06-01 and
end on 2021-04-29. The longest rolling effects end on 2024-05-15. The job updates
only the 600816 row in these factor partitions, then evaluates the two affected
valuation enhancements on eligible dates, where normalization can change the
cross-section. It refreshes existing statistics and the affected date slices of
the published `value` DataBlocks. Its stage and item receipts live in a separate
`financial_pit_600816_v1/progress.sqlite` under the machine-local maintenance root.

The `financial_pit_302132` job applies the verified 2024-06-30 FCFE supplement
for the original `300114.SZ` disclosure on 2024-08-29. Its
[frozen replay list](../../.resources/default_data/maintenance/financial_pit_302132_v1.json)
contains only stored dates where the supplement changes one of the six FCFE
valuation factors and the stored value still differs from the corrected value.
Each entry records the trading date, audited stored value and corrected value,
with JSON null representing a missing value. On first admission, the job records
the intersection with local partitions. If no audited partition is present, the
job waits for data. Before publishing, it compares the stored 302132 value
with the audited input,
then refreshes existing statistics and the affected dates of the `value`
DataBlocks. Stage and item receipts are in
`financial_pit_302132_v1/progress.sqlite` under the machine-local maintenance root.
The consolidated replay stages new shards independently of legacy formula staging.

The independent `citic_industry_repair` stages fetch CITIC level-one index
histories in bounded requests, then fill absent keys or null closes in both
the per-index histories and the daily trade partitions. Existing quote values
are retained. The frozen scope starts with the benchmark calendar and ends at
its last available date at first admission. The event requires 244 trading
sessions from each index's publication date. Use local `index_basic.list_date`
first. The [CI publication-date snapshot](../../.resources/default_data/mapping/industry/citic_publication_dates.yaml)
supplies missing entries from the server's 2026-12-05 catalog. New codes
require a documented publication date. Quote dates are normalized before
alignment. Event stage v2 reuses quote and price receipts from earlier runs.
The last stage creates a sibling
of the immutable `repaired_20261117` dataset. Its receipt records the new
dataset path, the 2,319 valid test dates and the 14 trigger dates for
2017-01-03 through 2026-07-23. Training pins continue to identify the data
used by their original experiments. Both staged and reused bundles must pass
full file checksum verification before this stage can record completion.

The independent `factorseq_market_block` task runs after the CITIC repair and
before financial replay. It fills missing trading dates in the three event
histories and publishes the standard `factormarket` fit and predict DataBlocks
with 15 values and 15 validity channels. The daily factor update explicitly
schedules all three events and the 31 calculated FactorSeq stock inputs before
model data preparation. The two CNE5 exposures retain their daily risk source.
Daily predict and weekly fit preparation extend the market block through the
regular processor registry. Immutable research bundles keep their own loader.

`factorseq_stock_blocks` waits for `financial_history_replay`, checks the daily partitions,
then publishes both frames of `factorseq` and `factorperf`. Normal updates skip
each absent frame until initial publication. `factorseq_tracking_ready` checks
the stock and market task receipts and verifies the event history. Neither
task starts training. The [tracking template](../experience/model/factor_sequence/tracking.worklist.yaml)
stays outside the idle queue until explicitly enabled.

Task Center shows recent reports, delivery status and log previews for both
channels. Both maintenance emails put the result, key counts, and retry
reason in the body and attach an offline report in the standard `HtmlCatcher`
format. Nightly maintenance uses the live catcher report when available.
Continuous maintenance renders the sealed checkpoint log with the same template.
When a window never ran or the log is unavailable, the attachment records
that and includes the result summary.
Continuous maintenance shows the current safe checkpoint and a separate work
counter with the last verified item. The counter is scoped to the current
stage or substep and includes reused receipts. A current item may still be
computing. Each run's log records stage boundaries and a checkpoint summary
at most once a minute during a long stage.
Continuous maintenance seals a log when a declared stage completes, or when
24 hours have elapsed in a stage and new durable progress is available.
It starts the next log after committing the notice to the durable outbox.
SMTP retries reuse that notice and attachment. Priority-lane waits alone send
no mail. The final stage report includes worklist completion when the whole
worklist finishes with it. Later idle checks remain quiet.

Nightly maintenance archives the result of each enabled Beijing maintenance night
with a recorded plan. If the plan was empty and there is no run receipt, the
observer records a `no work` notice after the window closes. It appears in the
synchronized maintenance summary and does not send SMTP mail. Outstanding work
includes startup quota exhaustion with zero downloads, disk deferral and missed
windows. The night is keyed by its scheduled date,
including work in the grace period after midnight. Multiple attempts that
night share the result, with a separate archived follow-up if a later attempt completes
the worklist. Incomplete, interrupted and missed nights still trigger SMTP.
Upon recovery from an outage, the scheduler reports each
missed enabled night individually based on the last recorded plan. It begins
tracking at the rollout baseline. Disabled windows produce no new receipt.

From 2026-11-25, the server's `daily_update` archives the dated RQData stock
universe and that day's `get_ex_factor` and `get_split` events before the
RCQuant minute download. It publishes the three files in
`data/Miscellaneous/exfactor/daily/YYYYMMDD/`. It sends up to 1,000 IDs per
request and saves empty event tables on days without events. The split query
is keyed by book-closure date, and its output retains the ex-date. Missed
calendar days resume from their completed batches. The collector and stock
minute downloader share the dated RCQuant instrument cache.

The completed stock-minute reconstruction included the dedicated 2026-06-08
native repair, the 183 historical volume-warning dates and LZ4 conversion of
the derived periods. Its audit records remain in
`data/Miscellaneous/Rcquant/.sec_none_migration/progress.sqlite` and
`vwap_audit/` under that directory. Original files remain in `.pre_backup`
or `.native_volume_warning_days_v1_backup` beside the data they back up.
The known missing `601607.XSHG` minutes for 2008-10-24 and 2008-10-27 follow
the usual downstream missing-data rules. Daily stock downloads use Polars
IPC with Zstd for `secmin` and PyArrow Feather V2 with LZ4 for
`trade/min` and 5/10/15/30/60-minute bars.

`minute_downstream` resumes from `minute_consumers_v1_a15085f58a41f51a`
in the same ledger. A missing checkpoint reports `waiting on data`. Historical
stock-minute validation, downloads, staging cleanup and format conversions have
left the nightly task list. The plan logs the resume checkpoint and latest
trading date, groups factor names by pending range and count, and lists the
`fit` and `predict` DataBlocks. Risk tables, minute factors, UMR and statistics reuse saved receipts and freeze
the target at the historical upper bound already in the ledger. Daily update maintains the `min_chars`,
`min_chars_roll` and `min_chars_tag` source tables. The replay still rebuilds
`minc` and `mincr` from those tables, and `15mt` and `30mt` include standardized
trade counts. The replay retires the `60m` model-input cache and its
normalization statistics. The `trade/60min` quote period remains available.

`disk_reserve_gib` in `configs/automation/nightly.yaml` defaults to 50 GiB.
Nightly writes check the reserve plus temporary output size on the destination
filesystem. A `space deferred` result leaves checkpoints available for the next
scheduled or manual run.

Downstream table and factor updates publish one atomic file at a time. DataBlock
publication retains the previous bundle under each frame's
`.minute_consumers_v1_*_backup` directory. The backup uses hard links, so its
bytes remain allocated after the live bundle is replaced. While a block rebuilds,
its monthly shards and merged bundle also occupy space. The normal finish
removes the shards and keeps the rollback backup.

Continuous maintenance waits at safe checkpoints for daily and weekly updates. Writers serialize
each dated file separately and merge shared market-risk and factor-statistics
tables under a lock on that table. Nightly prepares DataBlock shards privately.
Publication and incremental updates share a lock per block and frame. Historical publication copies live dates outside the repair range. If a writer
changes the live block before publication, the next attempt reuses historical
shards and refreshes the affected live slices.

The old built-in `--config-dir runs/scheduling` resolves to this directory;
custom config directories retain their original meaning. Old Python entrypoints
and shell install commands remain supported, including services installed before
this reorganization. Apply publishes new startup commands and bootstrap bytes.
Keep the runtime directories, request identities and lock files in place.

Run the installer **as the ordinary server account**, from the deployed project.
It uses sudo only to install the fixed project units and reload/enable timers.
Do not run the complete installer with sudo. Apply enables timers; enabled idle training can start on a subsequent watchdog check.

```bash
bash runs/install_schedules.sh plan --host mengkjin-server
bash runs/install_schedules.sh apply --host mengkjin-server
bash runs/install_schedules.sh status --host mengkjin-server
bash runs/install_schedules.sh rollback --host mengkjin-server
```

`runs/install_watchdog.sh` remains a compatibility entrypoint to this installer.
The retired `--remove-legacy-cron` option directs operators to manage their own crontab.

## Removed shared-folder command queue

The legacy `ScheduledTask` / `TaskScheduler` API and its notebook example have
been removed without a compatibility layer. Daily update no longer prints or
executes commands from `PATH.share_folder/task_schedule`; it still synchronizes
shared model schedule configurations with `SharedSync.sync()`.

Use the supported entrypoints instead:

- Automatic model training: add schedule names to `configs/schedule/worklists/main.yaml`;
  watchdog's `idle_worklist` job queues eligible training for the independent worker.
- Manual training: use the existing single schedule model or schedule worklist
  entrypoint (`ScheduleModel` / `CarryOutScheduleWorkList`).
- Periodic scripts: register entrypoints and configure tasks/plans through this
  unified scheduler, as described below.

Existing `.await` / `.done` files are left untouched and are no longer consumed
by the updated daily script. They are not automatically executed, migrated, or
deleted: arbitrary shell commands cannot be converted directly into a model
worklist. Review any remaining server files and external callers separately;
imports of the removed API must be updated. This removal requires no timer,
cron, or watchdog configuration changes. Already-running Python processes keep
their loaded code until they exit; subsequent processes use the updated code.

## Configuration

- `tasks.yaml`: registered entrypoint, arguments, lock group, overlap policy,
  optional timeout (`12h`, `72h`, or `null`). Entry points are registered in code;
  configuration cannot supply arbitrary executable paths or shell commands.
- `updates.yaml`, `backfills.yaml`: named plans with `task`, `days`, and `times`.
  `days` accepts `daily` or a weekday list such as `[sat]`. `times` is a list of
  quoted `HH:MM` strings. Alternatively `every_minutes` is a positive divisor of
  1440 and cannot be combined with days/times. Plans represent local wall time.
- `maintenance.yaml`: watchdog tick, registered jobs, enabled flags, intervals,
  watched service names and bounded cache prewarming options. An explicitly empty
  job registry stays disabled. Nonempty older snapshots gain missing `cli_recovery`
  and `email_outbox` defaults; explicit per-job disables remain effective.
- `hosts/<hostname>.yaml`: timezone, default backend (`systemd` or `cron`), include
  list and explicit task overrides (`enabled`, `backend`, `days`, `times`). Duplicate
  IDs/keys are errors. Override time lists replace the old list completely.

Example override:

```yaml
overrides:
  daily_update:
    times: ['18:45', '23:20']
  rcquant_sec_backfill:
    backend: cron
```

## Calendar ownership

Systemd timers use the full YAML schedule and its explicit timezone (the shipped host uses
`Asia/Shanghai`). Preview them locally with `bash runs/install_schedules.sh plan --host mengkjin-server --diff`.

The operator owns the system crontab. Installation, drift checks, retiming and rollback
work independently of its contents. Entries left by an older installer, including a
`BEGIN LEARNDL MANAGED` block, remain under operator control. When switching to full
systemd schedules, review any overlapping cron triggers yourself to avoid duplicate runs.

A task with `backend: cron` expects an external calendar trigger managed by the operator.
Use the installed worker bootstrap with `calendar <task-id>` to register its slot for the
existing execution lane. With `default_backend: cron`, the operator also supplies the
`watchdog` and `training` triggers.

## Supervision and timeouts

Only commands launched through the installed runner have timeout protection.
Existing direct cron and direct manual script invocations are not retroactively
supervised. `runner run <task-id>` can be used manually after installation and is
supervised by the same runner as an installed timer.

Daily update and forced daily update have a 12-hour limit; weekly update has a
72-hour limit. Time starts after obtaining the execution lock and covers the
whole script including daily update's internal scheduler. Continued log output
does not reset the deadline. Each run snapshots its limit; later apply affects
new runs. Forced daily update waits up to 30 minutes for the same lock used by
normal daily update; ordinary overlapping invocations skip without error mail.

Watchdog persists termination intent, sends TERM, and after a 30-second grace
period sends KILL on a subsequent check. This is polling, not a hard real-time
deadline. Disabling/stopping watchdog prevents enforcement; the Monitor reports
missing/stale timeout heartbeats. PID creation time, ownership and session/cgroup
membership are checked before signalling. On systemd the dedicated service cgroup
also captures children that leave the original session; on cron intentionally
detached descendants cannot be guaranteed recoverable. The runner stays alive
and holds its lock until the supervised children exit.

Confirmed timeout exits are `killed` with `TIMEOUT` metadata. Watchdog sends one
durable timeout event (or a failure event followed by recovery), with delivery
retry. Python error mail and generic killed mail do not duplicate a timeout event.
SMTP cannot guarantee exactly-once delivery if a crash happens between delivery
and recording success.

## Deployment and recovery

Installed JSON snapshots, run/event SQLite data, transaction journal and rollback
backup live under the machine's `PATH.runtime/scheduling`. Plan changes no system
configuration. Apply stages and verifies units,
pauses affected timers and preserves running business processes. A running legacy
script can defer conversion until it exits. Repeated apply is idempotent.

If installation fails, inspect `transaction.json`; rerun apply to reconcile the
partial installation, or run rollback. Rollback obtains the installation lock once and
holds exclusive admission through restoration and verification. Removed units are moved
to `.learndl-disabled` backups. Historical snapshots can be restored without accessing cron.

Pulling Git changes does not publish schedule settings: apply publishes them.
It **can** change script code in a live working directory. Use reviewed deployment
versions and keep credentials outside Git. Do not grant arbitrary passwordless
sudo to the task user or execute unreviewed installer code as root.

Service checks should list persistent services only, not scheduled oneshot units.
The unified installer is the sole source of service definitions; it generates
the active units from the installed configuration.

## 回滚暂停与恢复

数据回滚执行器在 Watchdog 安装快照使用 `rollback_admission: 1` 时才可登记请求。上线时先拉取包含新准入协议的代码，再按[服务器升级说明](#一条命令升级服务器)运行 `bash runs/install_schedules.sh upgrade`。安装差异按独占维护流程处理。已运行的旧业务进程退出后，才可使用新协议。公共回滚脚本与 API 使用同一个执行器。运行参数和冻结源数据格式见[数据与因子回滚](../../doc/workflows/daily_update.md#数据与因子回滚)。

回滚执行器把请求日期、影响范围和请求 ID 持久化在共用准入目录的 `data-rollback.json`。日更、独立数据任务、交互式业务任务、训练及 Autofix 等待放行。支持检查点的训练和持续维护可以交还执行租约。系统维护仍受自身的准入规则约束。异常退出后，任务继续等待，普通 `resume-tasks` 只解除操作员设定的暂停。用 `task-pause-status` 可以查看是否有待恢复回滚。

恢复使用相同请求和冻结的输入。执行器先核对 `rollback-journal/<请求 ID>/` 中已通过的阶段，再还原并继续中断的一步。完成校验后，执行器保留原时段的待运行记录，并检查 `PATH.runtime/scheduling/maintenance-resumes` 下的训练票据。可能使用受影响数据的断点保留并标记 `blocked_by_data_rollback`，需要从验证过的数据重新训练或重新评估。输入结束日在影响范围之前的票据，以及进入训练前留下的全新空断点，可以按原顺序继续。

需要切换到旧版时，先在当前协议下完成未结束的回滚，再处理已标记的训练续跑请求。旧版调度器无法识别这些限制。保留请求、阶段备份和训练票据作为恢复依据。请求文件损坏时保持业务暂停，根据备份恢复其内容和原请求 ID。

## Idle worklist training

`maintenance.yaml` enables `idle_worklist` on CUDA Linux servers. Re-run installer
`plan` and `apply` on the server after pulling this change; an existing installed
snapshot does not pick up new YAML settings automatically.

Every 900 seconds watchdog checks shared `FitLock` occupancy and **cuda:0 memory
used / total < 20%** (not GPU compute utilization). Unknown GPU status defers work.
Inference/tests hold no fit lock but their GPU memory still counts. The shared
lock covers each trainer's fit stage, including waiting for the NN lock; data
preparation and evaluation do not hold it. This detects cooperating project
trainers, not external programs that do not take this lock.

`FitLock` now allows unlimited simultaneous holders for NN and Boost. `FitLockNN`
retains the old exclusive NN behavior and the `train_fit.lock` filename. Inference
CPU/GPU fallback consults `FitLockNN`. The preference section is `fit_lock_nn`;
legacy preference keys remain fallbacks. Existing NN processes are detectable
through the old lock; an already-running old Boost process cannot acquire the
new shared lock retroactively. Let those processes finish before enabling idle
training. OS process exit (including SIGKILL) releases the lock without cleanup.

Watchdog queues at most one schedule, in worklist order. A separate
`learndl-idle-worklist.service`/timer consumes that request and starts a fresh
Python process for exactly one schedule. It has its own cgroup and no watchdog
1 GB memory cap. With external cron scheduling, the operator supplies the minutely worker trigger. The
worker rechecks fit locks, GPU memory and configuration before launch. Completion
does not immediately start another schedule: the next 15-minute poll decides.
Manual training arriving after launch does not interrupt the automatic task;
NN fitting remains serialized by `FitLockNN`.

Success uses the existing `schedule_worklist` record, and actual training also
writes independent `training_history` provenance. `force: true` runs only once
for a given successful configuration version in automatic mode; manual worklist
execution retains its force behavior. Raw worklist edits (including comments,
reordering, or `rerun_mark`) and edits to a schedule create a new version.
`rerun_mark` is symbolic: bump it when model code changed but the schedule YAML
did not. Watchdog idle-training mail includes `Rerun mark: <value>` (`none` if
absent). Unrelated training code or data changes do not trigger reruns. Completion
uses status and configuration version only; deleting or renaming a recorded model
directory does not invalidate completion. Use a rerun mark or explicit reset to
request another attempt.

Set the optional top-level `min_code_version` to defer idle training for an
entire worklist file until the running project code reaches that version.

```yaml
min_code_version: '0.7.34'
fit:
  - example_schedule
```

Watchdog skips the waiting entries and can select work from other files.
The idle runner checks again before training, including for `force: true`.
`worklist-status` shows the required and current code versions while waiting.
Once the requirement is met, normal polling can admit the worklist. Manual
worklist runs and checkpoint continuations of already admitted fits keep their
existing behavior.

A worklist entry with `resume: true` can set `resume_build` with the canonical
`model` name, published build `name`, and `fingerprint`. It must find that saved
build. Fitting stops if it would replace an already recorded node. An entry
can set `after` to the name of an earlier entry in the same worklist. Manual
and automatic execution wait for that entry's success at its current revision.

Use `after_maintenance` to wait for a task ID from [continuous.yaml](continuous.yaml).
For example, the [MASTER worklist](../schedule/worklists/master_day.yaml) sets
`after_maintenance: alpha158_backfill` only on `master_day_alpha158`. Idle selection
and the worklist runner check the local task's committed `complete` receipt against
its current revision, stages, ranges and dependencies. A missing or unreadable
ledger, an outdated plan or a partial backfill keeps that entry waiting. Later
entries can run. The next eligible poll after completion can select it without a
reset or another Git edit. Both prerequisites apply when `after` is also present.
Use `worklist-status` to see the waiting reason. An already admitted fit keeps its
normal checkpoint continuation. Maintenance alone does not rerun successful fits.
The three [ASTGNN P0 z5 entries](../schedule/worklists/astgnn_day_p0_z5.yaml) also require
`financial_history_replay` to finish and publish the repaired `style` inputs before fitting.

For automatic `resume: true`, the trainer scans current directories for the same
schedule and chooses the highest numeric suffix with a matching effective training
definition and valid saved artifacts (the unsuffixed directory is index 1).
Creation times and worklist audit paths do not influence selection. Matching
includes model/algo, input, labels, date grid/window, loss and optimizer settings;
Callback, logging, device, compilation and execution-range settings are excluded.
Invalid or incompatible directories are logged and skipped. With no matching run,
the trainer safely creates an unused directory without clearing existing ones.
`resume: false` requests a fresh run. Explicit manual paths and interactive choices
keep their existing behavior.

Abnormal-exit retries also delegate directory selection to the trainer. Legacy
`model_path`/`resume_model_path` fields remain audit data, not directory bindings.
Retry identity, configuration version, stop suppression, cooldown, memory admission
and retry limits remain enforced.

Ordinary script errors and explicit interruptions are not retried for that version;
recoverable abnormal exits follow the bounded retry policy above. Other eligible schedules continue. A configuration version change or explicit
reset makes it eligible again. Reset preserves past run records:

```bash
.venv/bin/python -m src.ops.scheduling.idle_worklist status
.venv/bin/python -m src.ops.scheduling.idle_worklist reset SCHEDULE_NAME
```

There is no total training duration limit. By default **12 hours without stdout
or stderr output** triggers TERM; KILL follows after a 30-second grace period on
a later watchdog tick if necessary. Business output renews the deadline; watchdog
heartbeats do not. A repeatedly logging application deadlock cannot be detected
by this policy. Only the verified automatic session/cgroup is targeted.

The training script archives successful scheduled runs with their attachments
and sends handled-error reports. Watchdog archives the start notification and acts as a
fallback for abnormal exits (signals, timeout, reboot, launcher failure, or a
Python failure whose script error email was not delivered). A successful SMTP
send records an error-mail receipt, preventing a duplicate watchdog error report.
A success report cannot suppress a later abnormal failure. Successful completion
and deferred/skipped work do not generate watchdog finish mail for new workers.
For rolling upgrades, workers record `script_email_enabled: true` at launch.
Older runs without that marker retain a watchdog result in the archive unless a
script success-mail receipt exists. A confirmed normal exit needs no additional SMTP delivery.

Watchdog notifications are durable and retry failed delivery. They include the
schedule, version/Git file commits, log path and available training-history IDs.
After server restart, abnormal-exit notification is delivered when watchdog
resumes. No idle-poll or watchdog lifecycle mail is sent by this feature.

Queue, attempts, notifications and logs live under `PATH.runtime/scheduling`
(`runs.sqlite`, `idle_worklist/*.log`). To stop new automatic starts, set
`idle_worklist.enabled: false` and apply. Running work finishes and remains
supervised; do not disable `task_timeouts` while automatic work is running.

For [task launch evidence](../../doc/modules/interactive_app.md), compare each run's
`launch` record with its linked script records and archived manifest. New starts
sample the checkout again, including after a retry or resume. Missing metadata on
older runs stays unknown. The current checkout cannot establish a past launch.

## Automatic master updates

`git_auto_update` runs at its configured interval (currently 60 seconds), on server platforms only.
With scheduler version 2 it is attempted before new data work; older installations
retain Git-last behavior until installer apply. Enable/configure it in
`maintenance.yaml` and publish that configuration with installer plan/apply.
The discovery and checkout phases each have a bounded Git command budget (45 seconds by default). The remote patch catalog has a separate short deadline. Errors wait until the next poll.
Only the existing `origin` remote's `master` is fetched. A successful update queues one notification for the independent mail worker containing the host,
update time, before/after commit hashes, changed files and required follow-up.
The worker only archives the notification when the sole follow-up is `Watchdog installation: current`.
Other follow-up and unknown installation state still trigger SMTP.
Failed delivery is retried by the mail worker from a persistent outbox
in `runs.sqlite`; already delivered commit transitions are not mailed again.
Unchanged, deferred and failed pulls do not produce success mail.
Local changes (staged, unstaged, or non-ignored untracked files) generate a separate
English `Watchdog Git Update Paused` notice with host, repository, observation time,
and up to 100 Git status entries. No file contents are included. This notice
reports local checkout eligibility independently of the remote version preview.
One durable notice is queued per continuously observed dirty episode; changing
log files or worker restarts do not generate more notices. A clean observation
resets this suppression, allowing a later dirty episode to notify. Failed mail
retries retain the original snapshot. Generated files are never deleted or stashed
automatically. Move them outside the checkout or configure appropriate ignore rules
(after reviewing whether any are already tracked). These notices use the existing
mail worker and require no timer reinstall after pulling the code.
 SMTP cannot
promise exactly-once delivery if the process dies after sending but before saving
its receipt. Normal checks send no additional email. Inspect `PATH.runtime/task_watchdog/state.json`, job
`git_auto_update`, for outcome, before/after hashes, changed files and follow-up
requirements. A failed fetch/update also makes the watchdog invocation fail.

Automatic replacement requires the current branch to be `master`, no tracked,
staged or untracked changes (ignored runtime files do not count), no in-progress
Git operation, and a fast-forward with no local-only commits. It uses fetch plus
`merge --ff-only` to the exact fetched hash. It never resets, cleans, rebases,
stashes, changes branches or force-updates the working tree. Git hooks are not
executed and a newly tracked path cannot overwrite an ignored local file.

Running project training/evaluation pipelines hold a shared update lock for their
whole recorded lifecycle, including loading and final saves. This does not
serialize training or change FitLock/NN rules. The automatic updater acquires the
exclusive side of that lock. Active managed tasks, existing FitLock holders and
live training-history records also defer checkout, covering older recorded
pipelines that have not acquired the new lock. A malformed/unreadable record
blocks automatic updates until investigated. Existing training without any record
or lock cannot be reliably detected. Let such old processes finish before enabling.

A fresh watchdog process uses the new code on the next tick. Existing CLI, web,
prediction or other long-running processes are not restarted; imports performed
before a process acquires the lifecycle guard can still belong to the old code.
This is an in-place update, not an atomic versioned deployment. Manual Git commands
and external file editors do not cooperate with the update lock; avoid using them
concurrently. Killing Git during checkout can leave a partial/dirty checkout that
requires inspection; no automatic reset/rollback is attempted.

Dependencies are not installed and systemd settings are not applied automatically.
The Git notice lists dependency changes and reads the installation decision from
a fresh interpreter in the updated checkout. A failed preview is reported as unavailable.
New master code can contain bugs or require newer dependencies;
it can even prevent the next watchdog from starting, removing timeout and mail
coverage until repaired. Use a tested master and retain an external way to inspect
systemd failures. Updating worklist/schedule contents also invalidates completion
versions and can cause future idle training to run again, per worklist policy.

The Git maintenance timer also reconciles [version patches](../../scripts/.version_patch/README.md)
for local data and models after verified updates and manual pulls. Install the updated
managed bootstrap to enable migration checks before new business work.

### 仅授权远程 Watchdog 安装

服务器已完成 Git 更新、仍需安装 Watchdog 时，在登记的管理员 Mac 本机打开 Project Console，展开 **Watchdog 安装需要授权**。核对服务器、提交、核验时间和变更摘要，点击 **在终端授权安装**。旧版服务器没有发布完整核验信息时不会提供此按钮。两端更新后等待下一轮 Git 维护核验与远程监视同步，Mac 需重新加载新版控制台。无需配对远程科研。

1. Mac 通过系统 `open` 在 Terminal.app 中运行私有的一次性启动文件。文件在 SSH 启动前删除，窗口退出行为跟随终端偏好。仅连接既有的 `mengkjin-server`，要求 SSH 主机密钥已受信任。主机密钥异常时先独立核实，勿关闭校验。手机、转发请求和其他主机没有启动权限。
2. 只在独立终端中核对目标与实际差异，在服务器 `sudo` 提示下输入密码。网页不提供密码框，项目不转发或保存密码。新入口不授予免密权限，不需要 macOS 自动化控制 Terminal。终端启动失败、取消或断线时先看原窗口及服务器状态，避免重复授权。
3. 服务器执行 `bash runs/install_schedules.sh authorize-install --expected-head <完整提交> --expected-digest <差异指纹>`。使用既有安装上下文，和 Git worker 互斥，不拉取或清理文件。提交或差异变化时刷新警告后重新核对。无差异或已有进行中的安装请求时不会重复索取密码。登记前复核安装输入，登记成功后按原后台准入等待，授权最长 24 小时。
4. 警告栏显示登记中、等待、安装、失败或取消等状态。打开终端只表示发起交互。只有核验成功回执才会短暂显示成功。超过 60 秒的快照、超过 180 秒的差异核验或提交不匹配时暂停授权。失败时可在服务器运行 `bash runs/install_schedules.sh pending` 核实，未完成的安装事务需按原流程检查恢复。仍需拉取代码时使用原 **Project Upgrade (Remote)**。

### 一条命令升级服务器

Watchdog 的 Git 定时轮询先更新私有远端引用，再处理本机补丁账本和 checkout 准入。远端发现无需业务独占锁，工作目录有改动或本机已有待应用补丁时也可查看。项目管理的版本页分别显示本机代码、已应用数据版本、远端版本和从本机账本推算的远端补丁清单。抓取失败时保留上一次成功采样和采样时间。账本不可读时仍显示远端版本，补丁清单标为不可用。远端清单供查看，实际 checkout 和补丁继续使用原有锁、兼容性和校验流程。

已初始化账本的主机在补丁清单为空时，由本机项目控制台后台或 Watchdog 自动确认数据版本，包括手动拉取后的版本变化。校验当前提交、补丁目录和恢复状态后，仅更新账本，运行中的训练、日更可继续持有共享租约。

CLI Hub 的第一项 **Project Upgrade** 会在新分屏运行升级命令。成功后自动关闭分屏，失败时保留错误输出和退出码，按 Enter 关闭。
升级改变 Git HEAD 后，在原 Hub 下次确认选择时会先重载菜单。单独拉取代码可用 **Non-Research Operations → Git Pull**。
项目机器名为 `Mathews-Mac` 的本机 CLI Hub 第二项 **Project Upgrade (Remote)** 会在新分屏通过 `ssh -t mengkjin-server` 运行同一命令。远程项目目录取自机器配置。需要 sudo 时在分屏中输入服务器密码。SSH 或远程升级失败时，分屏也会保留错误输出和退出码。

服务器首次取得含 `upgrade` 的代码后，可在项目根目录运行第一行，或从客户端通过 SSH 运行第二行。

```bash
bash runs/install_schedules.sh upgrade
ssh -t mengkjin-server 'cd ~/workspace/learndl && bash runs/install_schedules.sh upgrade'
```

两个按钮共用同一条升级指令，固定按以下顺序执行：

1. **清理拉取。** 有新提交时直接执行 Git Clear Pull，即使任务正在运行。清理会丢弃已跟踪文件的未提交修改和未忽略的未跟踪文件；确认目标提交后快进。没有新提交时保留工作区，仍检查安装差异。上游变动、分叉或进程契约不兼容会中止切换。Watchdog 自动拉取仍遵守原有锁和准入规则。
2. **检查 Watchdog 安装差异。** 拉取后立即比较安装配置。没有差异时报告成功并关闭分屏。有差异时显示精简 diff（变更类别、代表条目、等待范围），再重新进行 sudo 认证。密码认证的服务器会提示输入密码，无需输入 `y`。免密 sudo 遵循主机策略。授权后登记最长 24 小时的后台安装请求，登记成功即关闭分屏，安装由后台按既有准入规则在相应资源可用时执行。用 `bash runs/install_schedules.sh pending` 查看安装状态，完整 diff 可通过 `bash runs/install_schedules.sh plan --diff` 查看。

待办版本补丁由 Watchdog 的 Git 维护轮询读取账本，资源可用时执行并验证。手动升级无需在前台等待任务空闲、补丁完成或实际安装。分屏成功退出表示拉取和安装检查或登记已完成。用 `.venv/bin/python -m src.ops.version_patch status` 查看后台补丁结果和日志路径。SSH 会话只需保持到安装差异确认或授权登记完成。

With automatic Git updates and version patches enabled, a recorded patch
failure blocks new business work. Git maintenance can still fetch a fix into
its tracking ref while the write leases are busy. It checks out the fix once
the worktree is clean and both write leases are available. After verifying the
new checkout, the worker retries the first failed or interrupted patch once per commit. This
also applies when an operator pulls the fast-forward first. The attempt
ledger prevents re-execution on the same commit across worker restarts.
Set `watchdog.jobs.git_auto_update.retry_failed_patch_on_update: false` in
`maintenance.yaml` and publish the configuration to return to explicit
`version_patch retry` during a patch failure. Existing installed settings
without this option use the default of `true`.

## Autofix maintenance

`autofix` is an explicitly installed watchdog job and independent systemd worker. Requests are declared in `autofix.yaml`. Installation requires Bubblewrap on Linux and initializes a protected, project-external ledger; ordinary code pulls do not initialize it. Admission follows the installed scheduler version described below. See [Autofix configuration and operations](AUTOFIX.md) for one-attempt IDs, script opt-in, notification ownership, sandbox prerequisites, and installation/rollback instructions.

## RL 实验：Git 配置变更后空闲运行一次

[实验代码与示例](../../src/res/experimental/rl/README.md)在 `src.res.experimental.rl`。脚本名、调度任务名、历史结果目录和续跑请求路径保持不变。只移动源码不会产生新的 YAML 请求。

`configs/strategy/rl_experiment.yaml` 是完整配置入口。`mode: single` 使用
`single` 参数；`mode: walk_forward` 使用 `walk_forward` 参数；`mode: top50_supervised` 使用 `top50_supervised` 参数。`enabled` 只控制
自动调度，手动脚本仍可执行。`rerun_mark` 是重跑标记：修改并提交即可在下一次
空闲时重新执行；成功、普通失败、崩溃或重启都不会自动重跑同一版本。

将代码和配置提交并同步到服务器后，以普通服务器账号执行一次：

```bash
bash runs/install_schedules.sh plan --host mengkjin-server
bash runs/install_schedules.sh apply --host mengkjin-server
```

检查 plan 后再 apply；apply 会启用定时器，首次发现已启用的配置也会排队。
后续只需提交 YAML 修改，不必反复安装服务。watchdog 的 `rl_experiment` 作业默认
120 秒检查一次，复用 `learndl-idle-worklist.service`，不在 watchdog 中训练。
如需停用，提交 `enabled: false`，或关闭 maintenance 中的 RL 作业并重新 apply。
禁用只取消尚未启动的请求，不中断正在进行的实验。

Git 检查每条命令最多等待 10 秒，并禁用可选的索引写锁。超时表示暂时无法核实配置，
状态记为 `waiting for git`，按 RL 检查间隔重试（默认 120 秒），不发送配置错误邮件。
不会使用旧缓存启动 RL；尚未启动的旧队列会延后，正在运行的实验不受影响，普通模型
worklist 仍可参与调度。YAML 内容或参数确实无效时仍按原规则发送配置错误通知。

```bash
python -m src.ops.scheduling.idle_worklist rl-status
python scripts/4_train/.3_train_rl_experiment.py --config_path configs/strategy/rl_experiment.yaml
```

版本由该文件最后修改的 commit 与内容指纹组成；无关 Git 提交不会触发。
配置必须已经提交，服务器存在本地修改时暂停启动。服务器忙碌期间仅执行最终同步
到本地的最新版，不重放未观察到的中间 Git 历史。已启动的任务按保存的配置继续。
训练锁、维护准入和默认 20% 显存占用阈值仍用于启动检查。12 小时无日志输出会触发超时。

统一调度下从高到低依次为生产模型更新、手动训练、模型升级、worklist 空闲训练、RL 实验和
非生产模型更新。RL 与这些任务共用训练通道。高优先级任务就绪后，RL 在安全检查点保存进度，
等活跃进程释放资源后交接。暂停记录保留原配置、采样区间和输出路径，续跑沿用 RL 优先级。
真正失败仍按原规则处理。正在按旧代码运行的任务按旧流程结束。切换版本后，可用
`training_scheduler status` 和 `idle_worklist rl-status` 核对请求与续跑状态。

自动输出位于配置结果根目录的 `automatic/<请求编号>` 子目录。原始 YAML、解析
后的 JSON、Git 来源及结果位置保存在 runtime/scheduling/rl_experiment 下；实验包的
配置中也包含来源信息。季度实验必须已有兼容行情快照；默认 `stage: all`。如果要
跨手动调用继续 `screen`/`quarters` 阶段，请使用已有 JSON 及其固定输出目录；新的
自动请求刻意使用新目录，不继承另一版本的筛选结果。

默认收件人的 RL 实验启动和训练成功通知只归档，保留 HTML 日志和 ZIP/JSON 附件。
显式收件人沿用原投递方式。脚本接手后负责收尾，Python 异常仍发信。启动准备或导入失败
由 watchdog 提醒。`no_email: true` 关闭这些通知。运行详情及失败记录可在上述 status 中查看。手动运行不消耗 Git 自动请求。


## 邮件归档与实际发送

项目通知保留原始 EML、正文和附件，沿用原通知 ID 和邮件档案同步设置。
以下规则只调整个人通知的 SMTP 投递。明确指定的收件人、因子 CSV 交付、手动发信和未列类型沿用原设置。

| 来源 | 只归档 | 继续发信并归档 |
|---|---|---|
| 数据与交易 | 已跳过的任务、独立公告下载和存储盘点的所有结果及超时 | 日更和周更报告，包括成功日更的交易组合 CSV |
| 研究训练 | 空闲训练启动、确认正常结束、计划训练成功、恢复测试成功、RL 训练成功 | 配置错误、异常结束、超时及训练失败 |
| 模型更新 | 非生产更新成功批次、生产训练等待和开训、生产脚本成功报告 | 生产批次完成明细、扫描错误和模型故障 |
| 数据维护 | 阶段进度、阶段完成、清单变更、夜间完成 | 财务 PIT 冲突或扫描不可用、等待数据、夜间未完成、错过窗口和故障 |
| 系统运维 | Git 更新且唯一后续检查为安装已是最新、版本补丁完成、安装成功、操作员主动停止 | 安装待授权、检查不可用、维护阻塞、补丁失败和其他告警 |

按任务结果、退出证据和维护摘要分流，规则见 [mail_policy.py](../../src/ops/mail_policy.py)。
只归档的调度通知在服务器存档成功后才完成队列处理。队列处理标记不能证明 SMTP 已接受。
用[邮件档案说明](../../runs/artifact_exchange/README.md#9-邮件档案和项目控制台)核对原件、同步回执和服务器发件状态。
已有 SMTP 队列和已保留的发件请求按原决定重试。此次变更不修改队列格式、通知 ID、已安装的服务或定时器。

## Pending email retry

The watchdog or its dedicated mail worker runs `email_outbox` every 60 seconds.
It retries queued SMTP messages and publishes logical notifications from
`PATH.email_outbox/.notifications/` through Artifact Exchange. Each channel uses
its own lock. Older nonempty watchdog snapshots default the missing job to enabled.

Retries take the same exclusive `.lock` as ordinary email sending, without waiting.
If a sender is active the job skips that tick. Reading, SMTP delivery and removal
of each queued message all occur under the lock. Hidden staging directories and
`dead/` are ignored. A tick processes at most 20 entries with a 20-second budget
checked between messages; in-flight SMTP is allowed to complete. Network failures
retain messages for the next tick; SMTP rejections retain the existing dead-letter
policy. Watchdog state records attempts, sent and remaining counts, lock contention
and errors. SMTP acceptance followed by a crash before local deletion can still
result in a later duplicate; this is not an exactly-once delivery protocol.

## CUDA 健康巡检

Watchdog 的 `cuda_health` 默认每 60 秒在标记为 `cuda_server` 的机器上启动独立的 PyTorch 进程初始化 CUDA，超时为 20 秒。首次失败和随后首次恢复各向原 CUDA 告警收件人发送一封邮件。事件与投递回执持久化；重启保留故障状态，投递失败按事件顺序重试。每日更新继续记录诊断，CUDA 故障邮件统一由 Watchdog 投递。故障邮件给出重启及重启无效后的驱动排查步骤。此检查针对驱动初始化，单个训练进程的显存耗尽或算子错误仍由任务报告。

训练和独立研究调用 [cuda_admission](../../src/ops/scheduling/cuda_admission.py) 执行准入，与 Watchdog 共用 [cuda_probe](../../src/ops/scheduling/cuda_probe.py) 的独立进程探测。健康事件由 [cuda_health](../../src/ops/scheduling/cuda_health.py) 记录。[通知队列](../../src/ops/scheduling/watchdog_notices.py)和[投递](../../src/ops/scheduling/watchdog_delivery.py)沿用 `watchdog-notices.sqlite` 和原回执。辅助进程继续由 `python -m src.ops.scheduling.auxiliary` 加原任务名启动，[辅助任务](../../src/ops/scheduling/auxiliary_jobs.py)按所选任务加载实现。

CUDA 初始化失败和探针无法运行分别记录并通知。探针超时、导入 PyTorch 失败等情况保留最后一次确定的 CUDA 状态。CUDA 已确认失效时，任务中心没有 starting/running 记录即视为空闲；空闲处理入口目前为空。Watchdog 只发邮件，业务队列继续按原有规则派发。旧配置缺少 `cuda_health` 时，CUDA 服务器默认启用邮件巡检，显式关闭仍生效。旧版 CUDA 排空标记迁移时，先在准入锁内为已排队请求登记重放，再释放标记。

服务器新训练在准备模型前独立复查 CUDA，失效或探测结果未知时暂缓退出。纯测试及非 CUDA 主机继续走原有流程。诊断后可由管理员在确认目标 GPU 没有使用者且硬件支持时手动执行 GPU reset。任务中心空闲只描述项目任务状态，GPU 占用需单独核实。

## 邮件大小、积压恢复与告警

邮件默认以 **30,000,000 字节的完整 SMTP MIME** 为上限（含 Base64、正文、邮件头和 CRLF）。
单个附件或分卷最多 **20,000,000 字节**；分卷先完成压缩，再根据附件容量和 MIME 剩余容量计算最少卷数，均分各卷（大小相差最多 1 字节）。例如压缩后 45 MB 分为三卷、每卷 15 MB。已生成的队列分卷保持原样，避免影响发送回执。
长正文转为完整 UTF-8 文件；过大 HTML/PDF 先打 ZIP；仍超限时生成标准 `.7z.001` 分卷。
每封编号邮件独立记录成功状态，下载全部分卷到同一目录，用 7-Zip 或 Keka 打开第一卷。
普通 ZIP 可直接解压。相关 HTML 的内嵌资源保存在 MHTML 中，需支持 MHTML 的阅读器。

服务器须能在 watchdog 的 PATH 中找到 `7zz` 或 `7z`；工具缺失时大邮件会被保留并隔离，
其他小邮件仍会发送。安装工具后显式重新入队即可。代码更新不需要重新安装 watchdog。

只读检查（不发送邮件、不创建队列目录）：

```bash
.venv/bin/python -m src.proj.util.web.mail_queue inspect
```

输出包含压缩工具、原邮件大小、每卷结果、重试时间、连接冷却、通知发送状态及文件位置。
现有旧队列无需手动转换；下一轮 watchdog 会自动处理。小邮件优先于超大历史邮件。
转换使用暂存目录和原子发布，发送成功后原 `.eml`、元数据、分卷及回执存入 `.archive/`。
失败隔离到 `dead/`；备份和隔离区不会自动删除，注意长期磁盘占用。

修正工具/配置问题后，将隔离批次重新入队（不立即发送，保留成功分卷回执）：

```bash
.venv/bin/python -m src.proj.util.web.mail_queue retry BATCH_ID
```

外部调用方自行管理重试的 `.external/` 回执使用以下命令重置未成功分卷，然后由原调用方重试：

```bash
.venv/bin/python -m src.proj.util.web.mail_queue retry RECEIPT_ID --external
```

单封提交失败延后 1、5、15、60 分钟重试，5 次后隔离；明确永久拒绝立即隔离。
连续两次连接失败或一次认证失败触发全局冷却，不消耗未提交邮件的失败次数。
失败超过 5 分钟仍未恢复时发送小型摘要，隔离事件进入下一轮通知；通知受冷却和发送预算约束。
相同错误不重复通知，变化最多每 30 分钟合并一次；已告警问题恢复后发送恢复摘要。
警告自身失败只延后重试，不产生递归警告。SMTP 完全不可用时先查看本地检查输出。

开发接口：普通 `Email.send` 由共享队列负责重试。外部重试使用
`queue_on_failure=False, delivery_id="稳定事件ID"`，或给 `send_with_smtplib` 传 `delivery_id`；
回执只由调用方重试，不进入 watchdog 的自动发送列表。相同 ID 的内容必须不变。
旧接口没有传 ID 时，超限邮件使用内容指纹复用回执，小邮件仍视为独立调用。
底层 `_deliver` 只接受上限内的单封邮件。已有实验报告账本仍可恢复，新报告复用统一打包模块。
SMTP 接受与本地回执落盘之间仍有极小的崩溃重复窗口，不能保证严格 exactly-once。


## 启动优先级与独立辅助服务（调度版本 2）

本节描述已有 v2 安装的行为；当前安装器启用下文的 v3 通道规则。
无需卸载旧 watchdog；仅拉取 Git 或重启 watchdog 不会启用新版服务结构。
`apply` 保留 autofix ID 账本、训练记录和定时任务队列；`rollback` 恢复此前安装快照，
不清空执行历史。未 apply 的旧快照继续使用旧调度方式。

启动顺序为：

1. 到期的 `git_auto_update` 优先获得安全空档。
2. `email_outbox`、`cli_recovery`、`task_monitor_cache` 在各自独立服务中运行，不占数据维护许可，也不等待彼此完成。
3. 到期日常任务及补跑优先，其次 autofix，最后自动训练/RL（含一次性 A/B 实验）。

优先级约束新任务的准入，不中断正在执行的受管任务，不拆开一个任务内部的多个模型。
定时任务仍保留原有组内锁与普通任务共享许可；autofix 独占维护许可。
统一训练队列按优先级安排模型与 RL 实验，继续检查 GPU 空闲条件。连续的高优先级日常任务可以推迟 autofix；
连续排队的训练不能越过已发现的 autofix。

独立 timer 同时唤醒时，在同一准入锁下做最终检查。训练领取前重新读取 autofix 清单，
不依赖 watchdog 已经扫描或 `pending` 文件已经出现；排队中的训练记录不算正在执行。
日常任务先登记计划时间槽，再申请许可，同一时间槽重复触发不会再执行。
等待不消耗 autofix 的一次尝试，失败重跑仍必须新增 ID。

Git 网络失败、工作区有修改等未改动代码的失败，记录后允许继续使用现有代码。
Git 因任务仍运行而等待时保留优先权，辅助工作仍可运行；当进入代码锁排空阶段时，
停止新的辅助执行，已有辅助执行有硬超时。尝试替换代码后当前 watchdog 不再派发任务，
下一轮新进程核对目标 commit、分支与工作区。结果不明会保持暂停，不自动 reset 或清理。
修复运行期间不自动替换代码。受管 worker 由项目外的引导文件先取得代码读锁，再导入业务模块。

辅助服务分别是：

- `learndl-aux-email-outbox.service`：邮件重试与调度通知投递；最大运行 120 秒。
- `learndl-aux-cli-recovery.service`：已注册 CLI 的恢复检查；最大运行 120 秒。
- `learndl-aux-task-monitor-cache.service`：缓存维护；最大运行时间为配置的 `max_seconds + 30`，最低 60 秒。

各服务有独立 timer、单实例锁和状态文件。CLI 注册/会话条件、缓存间隔及邮件重试间隔仍有效。
关闭 `email_outbox` job 只关闭普通脚本邮件 outbox 重试，调度告警投递服务仍保留。
主 watchdog 只登记事件；普通邮件仍使用原来的脚本邮件队列，调度事件由独立通知队列负责，
不把失败调度邮件再次加入脚本队列。SMTP 在发送成功但回执未保存的崩溃窗口仍可能重复投递。

查询 `runs/install_schedules.sh status` 可看到调度版本、Git 状态、日常/autofix 队列、各辅助服务状态。
辅助状态位于 `PATH.runtime/scheduling/auxiliary/`，运行状态 `running` 若对应服务已经失败，表示进程中断；
下一次到期检查会重试辅助工作。训练 `status` 的 `blocked_by`、autofix `status` 的 worker observation
说明等待原因。服务日志使用 `journalctl -u <服务名>` 查看。

### Linux 上线验收

在测试实例、空 autofix 清单下执行安装器 plan/apply；不要为了测试改写生产修复 ID。
检查 status 出现 `scheduler_version: 3`，数据 lane、Git 与辅助 timer 都启用，并检查各自 journal。
运行下面的临时夹具验收（不会启动真实训练、修复或部署生产服务）：

```bash
LEARNDL_SYSTEMD_ACCEPTANCE=1 .venv/bin/python -m unittest tests.automation.test_priority_linux -v
```

该测试要求 Linux、可用的 `systemd-run --user` 和 Bubblewrap；创建的临时测试单元自动回收。
另运行 `python -m unittest tests.automation.test_priority -v` 验证优先级、Git 核验和后台通知边界。
生产启用后观察训练与独立数据任务并行、阻塞型 autofix 等待和超时释放，以及 Git 等待代码使用者结束的行为，
不要手工重置账本来制造验收场景。本机 macOS 测试不代表 Linux/systemd 隔离验收已经通过。

## 调度 v3：通道与维护

完整执行 scheduling installer `plan --diff` / `apply` 才会启用 v3。仅拉取代码不会改变旧安装的任务编排。
日更新、周更新各有 `learndl-lane-<task>.service`，原日历服务只登记请求；各 lane 每分钟读取自己的队列。

[公告下载和存储盘点](../../doc/workflows/daily_update.md#announcement-recovery)使用独立日历任务，按北京时间每天运行，单次各限一小时。`announcement_update` 在 07:15 和 18:05 强制刷新目标日，同任务重叠时跳过，与日更共用公告下载锁。自动公告先竞速并刷新未完成交易所，再逐所串行补抓，最后才直连剩余缺口。`storage_insights` 在 08:30 等待日更执行锁，同一锁下优先执行已就绪的日更和生产更新。安装预览应分别显示每周 14 和 7 个时点。安装后检查任务中心、邮件档案和日更英文摘要。

日更普通与强制入口共享自身互斥锁。同类任务运行期间的新请求标记 `skipped_overlap`，不补跑；维护期间同类未执行请求保留最新一个。
自动研究仍使用单一 worker，完整生命周期占用研究通道；手动训练不受该队列限制，但保留资源锁和代码保护。
数据 worker 在可用内存低于 10% 时暂缓启动并记录原因；一个任务的暂缓不阻塞其他 lane。

任务配置支持 `channel: data | independent`（默认 data）以及 `window: rcquant_evening`。
RCQuant 手动任务保留 independent 通道和 rcquant_evening 窗口，但历史回补完成后已移除每日 21:01 计划，日更也不再调用回补。
窗口兼容逻辑继续保留：当天日更成功前等待，23:59 到达下载截止点后不再启动，跨日请求过期；同日触发归一到同一个请求。
分钟线下载与手动回补使用同一份每类型、每交易日的跨进程下载锁。
取得锁后重新检查原始缓存；转换失败只重做转换。样本下载 `first_n > 0` 使用隔离缓存，不写全量数据库。
原始数据及 RCQuant 派生数据均通过临时文件原子发布；远端响应后、本地保存前崩溃仍可能导致重试请求。

Autofix 顶层可设置 `blocking: none | research | research_and_data`，默认 none；autofix 本身始终串行。
实际执行时阻塞只覆盖指定业务通道，不影响独立 RCQuant。等待本身不预占业务通道。
每次申请等待最多 3600 秒，随后仅该请求冷却 900 秒；其他请求继续竞争。原始等待时间保留，同一等待每天最多提醒一次。阻塞型 autofix 实际执行最多 3600 秒（更短 timeout 有效），超时先 TERM、30 秒后 KILL，
确认子进程全部退出才释放通道，记录 timed_out，不重跑已尝试 ID。非阻塞任务保留原 timeout。
源码、配置、依赖和调度控制文件只读，仅 data/results/models/.local_resources/.logs/.cache 业务目录可写；
不自动推断业务数据冲突，需由作者选择 blocking 类型。更改已有任务声明仍要求新 ID；未声明 blocking 的历史记录不会因此重跑。

<a id="upgrade-priority"></a>

### 自动 Git 升级优先窗口

Git 由独立 `learndl-git-update.service` 检查，fetch 无需等待业务任务。普通 Git 等待不阻止新日程和训练。正式升级与[清单核验通过的实验修订](../../doc/debug/plan.md#phase-2c-版本清单与撤销演练)共用以下 v3 准入规则。

1. 固定 master 目标，核对工作区、快进、进程契约和版本。已在运行的日更、周更、夜间维护等不强停。先等待不可中断任务结束，再在准入锁下重新确认目标和占用。
2. 窗口从首次登记起最多一小时。请求可恢复训练和持续维护在各自安全断点退出。暂缓新自动日更、周更、夜间维护、持续维护、训练和续训。保留原请求与去重身份，仍按原时段和过期规则执行。手动拉取、Watchdog 状态核对、独立版本补丁不受此窗口控制。
3. 每轮检查刷新存活期限，取 180 秒与三倍轮询间隔中的较长者，且不超过原窗口截止时间。目标改变、检查失败、心跳失效或到期时解除本轮优先，检测到中断后退避 15 分钟。研究任务已取得执行锁、尚未登记可中断状态时也需等待。目标改为普通提交时，原有退避截止时间单独保存在调度元数据 `git_upgrade_retry_at`，普通提交仍可按原规则拉取。查看 `git-channel.json` 的 `reason` 与 `upgrade_window` 中的目标、类型、起止时间、心跳期限和重试时间。超时提醒沿用现有机制。
4. 独占租约下再次检查目标、活动任务和窗口。写入切换意图后，超时不能解锁。新进程核验工作区、HEAD 及预期版本，通过后按原账本规则放行。实验序号只供显示和追踪，升级补丁仍按三段正式版本判定。核验不符时先核查固定目标与清单，禁止直接删除切换状态。

该规则沿用原有锁和票据。旧记录没有窗口字段时按原规则读取。先让各服务器取得支持清单的更新器，再发布首个实验版。本地实验清单损坏时，`Proj.full_version` 显示 `.invalid` 后缀，邮件进程仍可加载。自动切换核验仍拒绝损坏的清单。无需因新增可选字段重建账本或安装引导脚本。

### 安装后的 Git 检查

同时具备执行条件时优先安装、其次 Git、再其次阻塞型 autofix；未就绪请求不拦截其他可执行工作。
启用自动 Git 更新时，直接安装或延迟安装验证成功后，下一轮自动训练先让 Git worker 检查远端。
本地已是最新、工作树有修改、历史分叉或网络检查失败时，自动训练可在下一次轮询启动。
存在可快进的提交时，Git 优先尝试更新；若其他使用者占锁或 Git worker 未能运行，
这次安装给 Git 的优先窗口从安装完成起最多 3 分钟。已开始的代码切换仍须由新进程核验。
此窗口只影响自动研究 worker 的新启动，日历任务、手动训练和已运行的训练按原有规则执行。
普通 Git 请求等待满一小时会发提醒并继续重试。代码切换必须取得独占代码锁，独立任务也参与保护。
新进程核验切换结果后开放任务；失败核验不会因等待超时而自动放行。
watchdog 在 Git 等待期间继续检查任务生命周期，避免已结束的进程记录阻塞维护；实际代码切换时同样遵守代码读锁。
v3 Git 检查结果位于 `PATH.runtime/scheduling/git-channel.json`，安装后优先检查会附上 `post_install_request_id`。失败由独立 Git 服务返回非零退出码。
普通终端 `git pull` 不遵守项目代码锁，由操作者判断风险。已导入的 Python 对象通常继续执行旧代码；
后续动态导入、子进程、新读取的配置可能混用新版本。涉及接口/锁协议/共享数据格式不兼容，或同步升级依赖和迁移数据时，
应等待受影响任务退出。仅文档或无关模块变动通常风险较低；`--ff-only` 不保证运行期间代码版本一致。

`installer status` 展示维护状态及最近 100 个日历请求的计划时间、启动延迟、等待原因和最终状态。
日志与记录保留；升级前须解决旧日历服务冲突，避免新旧 worker 同时派发。实际 Linux systemd/Bubblewrap 行为需部署后验证。

### Monitor 展示没有 ScriptTool 的受管任务

Task Monitor 的查询现在合并脚本 `task_records`、调度 `scheduling/runs.sqlite` 与
项目外 autofix 账本的执行记录。自动训练、定时任务和 autofix 的受管任务组即使没有
ScriptTool，也显示为 `watchdog` 来源，提供原始阶段、主 PID、详情中的子进程 PID 和监督日志。
这是按受管任务组展示，并不把操作系统的每个子进程都复制为独立任务；watchdog 心跳类
短检查仍沿用健康状态展示。未接入这些受管记录的外部程序不属于自动发现范围。

本机和远程任务中心用 `task_links` 中的运行 ID 将同一次调度及其脚本显示为一行。
旧闲时训练也可以通过监督日志中明确记录的脚本运行 ID 关联。展开「调度与脚本日志」，
可分别查看调度和每个脚本的状态及输出。没有单独输出文件的日历调度显示账本里的执行事件。
日更已成功完成且允许跳过时显示 `Skipped`。强制日更仍按原参数执行。
调度正常结束时，汇总行反映脚本错误、暂停或跳过等结果。历史日更仅在原始错误记录
完整匹配旧版的单一跳过原因时显示为跳过。

活动任务不受“最近一天”等时间窗口截断。PID 存活校验同时比较进程创建时间，
PID 已复用或退出显示 stale，Monitor 不负责修改调度状态。受管组不通过普通脚本 Kill 接口终止。
账本缺失时不创建，所有查询只读；已有 `_02` 可直接显示，无需重新训练。
代码同步后需让 Monitor 服务载入新代码；这不改变现有 Git/训练互斥规则，也不需重装调度单元。

本次完整 Monitor 回归 55 项通过（包含需要宿主进程读取权限的内存采样测试）；
新增覆盖无脚本数据库、旧长任务、分页计数、同进程去重、子进程保留、PID 复用、autofix 历史及只读查询。


## 在线发布与安装分级

CLI 的 `Preview Changes` 执行只读的 `plan --diff`。差异为空时只显示一行“Already up to date”。
有差异时列出待变更项、原因及需要排空的通道。有效任务、日程和监视规则从该主机合并后的配置读取。
`config` 表示可在线发布，`exclusive` 表示必须排空相关任务。`groups: null` 为全局，数组为受影响通道。

Git 更新另行检查[跨进程协议版本](process_contracts.json)。自动拉取和 `upgrade` 在切换到固定提交前读取两个提交中
租约、队列、账本和恢复票据的版本。兼容改动保持版本，破坏兼容性时提升对应版本，并随变更提供迁移步骤及旧数据测试。
版本不一致、声明损坏或删除时，受管升级在替换文件前停止，原因写入 Git 状态或显示在升级终端。
操作员应按该版本的迁移说明排空进程并处理持久状态；安装授权不能解决协议不兼容。
首次引入该声明时，旧提交的四项版本按 1 读取。

安装清单协议 2 首次需要一次经授权的迁移。预览和巡检使用相同的
`differences`，包含实际值、期望值、动作和通道。安装器验证生效配置、unit、
timer、仓库外 bootstrap、policy 及 worker 设置后才归档安装成功通知，其中
包含批准的 Git HEAD 和配置代次。已安装服务文件的执行入口发生漂移时，修复需全局独占。缺失的 policy 可由安装器恢复，Autofix
执行前仍必须检查实际 policy 文件。回滚保存旧安装清单和原副本。
已有协议 2 的安装可以直接沿用。旧清单中的源码哈希无需刷新，历史登记表保留供旧版本读取。
日志、邮件和进度代码由下一次启动的进程加载。新增受管任务或改变监视范围时，把规则写入有效配置，使安装预览能显示差异。

Git worker 只在没有其他差异且没有进行中的安装或版本补丁时，自动发布
`idle_worklist` 的 `max_gpu_memory_percent`、`recovery_delay_seconds`
和 `recovery_min_available_memory_percent`。普通用户写入配置代次，无需 sudo。
`scheduling/parameter-publications/` 记录旧值、新值、HEAD 和目标代次，
发布前校验快照内容，切换后回读生效配置；审计状态为 pending、verified 或 failed。此前已经登记的恢复时间继续沿用。

时间、周期、任务启停、任务优先级和后续启动的超时配置可在线发布。禁用生命周期监督或更换未知执行环境仍需独占。
任务 `priority` 为整数，默认 0；只在共享同一脚本锁的多个就绪日程请求之间择优，数值越大越优先，不改变独立通道并行。
运行中的任务保留原参数。已经登记的请求保存配置快照；禁用任务会取消其未启动请求并记录原因。
更改锁组/入口等执行策略时，相关旧请求先完成，避免旧请求与新锁组交错执行。
安装不终止正在运行的 oneshot service；只更新必要的定时器和未来启动配置。

`generations/<sha256>.json` 保存不可变快照，`installed.json` 原子切换为指向快照的相对符号链接，旧读取接口不变。
短暂发布锁协调队列登记、配置切换和定时器激活；补登发布期间经过的受管触发点，以原请求 ID 去重，
不补跑发布前的历史时段，不接管外部 cron。运行账本、锁文件和已成功请求 ID 均不清空。
配置发布不顺带重写 bootstrap/policy；部署框架变化才通过对应升级路径替换。

```bash
bash runs/install_schedules.sh apply --host mengkjin-server   # 在线发布，或立即尝试独占；忙则退出
bash runs/install_schedules.sh defer --host mengkjin-server   # 忙时后台等待，10 秒重试，最长 24 小时
bash runs/install_schedules.sh force --host mengkjin-server   # 预览、确认受管进程，再受控停止并安装
```

等待安装不暂停业务。提交后代码/配置/单元内容或 Git HEAD 改变、主机重启、授权过期均取消旧审批，需重新预览。
`force` 对普通在线配置直接发布；需要独占时使用后台一次性安装服务，关闭 SSH 不取消已确认的排空操作。
它只允许停止预览中的受管进程树：重新核验 PID、创建时间和会话/cgroup，先 TERM，30 秒后 KILL，排空及取得许可最多 120 秒。
新出现的受管任务需要重新预览；不杀手工任务、未知进程、Git 或其他安装进程，也不删除锁来绕过存活子进程。
若仍有非受管代码使用者阻塞，则安装失败，保留现有锁和产物。

强制停止写入独立 `installation_stops` 记录，保留安装请求 ID，阻止自动恢复和已派生的排队重试。
自然完成的任务保留原结果；需要恢复时手动决定或提交新的显式请求。
安装前失败恢复准入；事务失败尝试回滚，回滚失败或安装中断进入 `repair_required`，需显式检查和回滚。
待安装超过一小时发送提醒，同一等待状态每天最多一次；通知失败仍由独立邮件通道重试。

本机验证：`python -m unittest discover -s tests/automation`。
Linux 验收使用上文 `LEARNDL_SYSTEMD_ACCEPTANCE=1` 命令；本机测试通过不代表已经部署或完成 Linux 隔离验收。


Nightly DataBlock rebuilds use the standard preprocessors and keep checkpoints outside the writer lock. Maintenance entry points provide checkpoint and progress callbacks through `maintenance_stages.rebuild_data_block`.

### Maintenance delay diagnostics

Git checks retain their 60-second interval, with no admission cooldown after an
hour of waiting. Existing Git cooldown records resume admission attempts on the
next poll. Only one delay notice is generated per Git request, across subsequent
days and worker restarts. Existing notification timestamps count as already notified.
Completion or cancellation clears the request, so a new request may notify again.
Delivery failures still retry the original queued notice. This policy is loaded by
new workers after a code pull; no watchdog reinstall or timer change is required.

New Git, blocking-autofix and installation delay notices use English evidence snapshots.
They identify the waiting operation, UTC observation/wait/start times, elapsed durations,
last admission failure, and matching managed task identities/log paths. Active tasks are
explicitly labelled candidates, not proven lock owners. PID creation time is checked;
a dead root does not imply all descendants have exited. Missing/unreadable ledgers are
reported without creating or repairing them. Collection has a two-second query/iteration
budget and a 100-record cap; the body shows ten candidates, with larger snapshots attached
as JSON. SMTP retries retain the captured observation rather than attributing historical
blocking to newly running tasks. Legacy queued notices retain their original limited detail.


### Research notification ownership

Automatic RL (including resume) and factor-sequence research send one durable
watchdog start notice per run. Delivery retries retain the same event ID and body;
`no_email` still disables notifications. Flat request metadata is supported as well
as Git revision mappings. Previously suppressed historical start events are not replayed.
Once the worker hands execution to the script entry point, result mail belongs to
the script, including runtime errors and failed/deferred SMTP delivery. Watchdog
continues supervising the process but does not generate a second completion email,
including for later termination. Failures before that handoff (such as script import,
entry-point validation or launch preparation failures) retain watchdog failure mail.
Successful legacy runs do not receive duplicate result mail; older failed runs without
handoff evidence retain the existing receipt-based fallback. Model-training and autofix
notification policies are unchanged. Pulling this code updates new worker behavior;
no systemd timer or watchdog reinstall is required.

### Persistent Git operation blockers

The updater observes `index.lock` and unfinished merge/rebase/cherry-pick/revert
markers before fetch. After one hour of continuously observed blockage it queues
one English `Watchdog Git Update Blocked` email through the existing mail worker.
The notice includes marker paths, sizes, modification times, first observation,
elapsed wait and the last updater timeout evidence when available. Marker age is
not treated as proof that a lock is stale. Changing markers and worker restarts do
not repeat the notice; an observation with no operation markers resets the episode.
Delivery retries reuse the captured snapshot. This is a notification threshold,
not an admission cooldown: checks continue on their normal schedule.

Git subprocesses set `GIT_OPTIONAL_LOCKS=0` so read-only status checks do not refresh
the index through an optional write lock. Required locks for updates remain enabled.
On command timeout the updater sends TERM to its own subprocess group, allows five
seconds for Git cleanup, and sends KILL only if that grace expires. Termination
evidence is saved atomically to `runtime/scheduling/git-timeout.json`, without
remote URLs or command output. Forced kills, host crashes and external service
termination can still leave locks; this change never automatically removes them.
Historical locks without contemporaneous evidence cannot be attributed conclusively.

On this server the units are system-level: inspect with
`sudo journalctl -u learndl-git-update.service -n 100 --no-pager` (without `--user`).
Before manual stale-lock recovery, pause the actual Git timer, allow active Git
operations to finish and verify processes/open files. Preserve `.git/index` and
unfinished-operation markers. A code pull activates this policy for new workers;
no timer reinstall is required. An already blocked server must first resolve its
existing blocker to receive this update automatically.


Git admission waits, operation-marker blockers and dirty-checkout blockers all use
a one-hour delay-notice threshold, with one notice per persistent request/episode.
Dirty-checkout alerts start timing at first observation, not at a file's modification
time. Existing delivered/queued legacy notices remain suppressed. Git never enters
an admission cooldown, including when upgrading an existing cooldown record.
The installed Git timer polls 60 seconds after the last worker exits. After a
checkout attempt the worker releases its locks and starts a fresh Python
interpreter for local verification immediately. The verifier reads the pending
target from the ledger, checks the working tree and HEAD, and runs the usual
version-patch reconciliation. A busy lock is retried at half-second intervals
for up to five seconds of contention. The timer resumes unresolved work.
Git service logs identify the requested lock and report holder PIDs visible in
Linux `/proc/locks` at observation time. Manual starts wait outside admission
while verification is pending and recheck under the admission lock before running.
The existing Git service loads these changes from the checkout on its next start.
The Git notice and periodic installation check use the same host plan and authorization rules.

### Multiple model worklists

Only `configs/schedule/worklists/*.yaml` is loaded (no legacy file fallback). Files run by last Git committer timestamp ascending, then filename; entries retain their list order. Files without Git history wait in automatic scheduling. Each file owns its defaults and revision; changes do not invalidate other files. Duplicate schedules across files are blocked and reported; malformed files are isolated.

Use `python -m src.ops.scheduling.idle_worklist worklist-status` to inspect loaded files, Git times, records and validation errors. `reset-worklist` resets all lists. Keep the existing safe Git update boundary: finish running training before pulling this source/configuration change. No training-history migration or reset is necessary.

## Training during maintenance

On installed scheduler v3 Linux hosts, Train Model, Train Schedule Model and
manual or automatic worklists can pause after a complete fit node. The trainer
finishes saving the node's weights and records before releasing its locks.
The pause is recorded in training history and worklist status. Result email
is sent when the script eventually finishes or reports an error.

A confirmed Git fast-forward that raises the project version, an applicable
version patch or an authorized background installation can request the pause.
Ordinary Git changes wait for the existing code locks to become free. Continuous
maintenance continues alongside training until the Git worker can hand off at
a safe checkpoint.

When the [overnight production batch](#overnight-production-training) requests the fit
lock, checkpoint-aware worklist and CLI fits yield after saving their current node
and invalidating its stale predictions. Queued research waits until the batch releases the lock.

The idle worker also runs explicit [model upgrades](../strategy/MODEL_LIFECYCLE.md#one-shot-upgrades)
in isolated candidates. See the [next-version scheduler design and trial](TRAINING_SCHEDULER_NEXT_VERSION.md)
for unified admission and cooperative preemption across training classes.

The independent training worker continues paused research from the same model
directory after the production batch or maintenance releases admission.
It verifies the saved checkpoint before fitting any more nodes. Removed worklist
entries are skipped, and changed versions are evaluated by the normal worklist
rules. A paused manual batch retains its original remaining items and their order,
including entries from worklists without Git history. Before testing, the recorder
checks predictions for the refitted nodes recorded on the continuation ticket.

The pause log includes a resume ID. Cancel a continuation that is still waiting
with `python -m src.ops.scheduling.idle_worklist cancel-resume RESUME_ID`.
Use the regular task stop once a continuation has started. A cancelled
worklist version can be made eligible again with a worklist change or
`reset-worklist`.

Training processes that loaded earlier code release their locks at natural exit.
Use the scheduling install preview after pulling the release to see whether the
installed worker and timer need to be updated.

Schedule YAML under `configs/schedule/current/` and `configs/schedule/linear/` can
live at the root or in nested folders. Use a reference such as
`factorseq/factorseq_v4_graph_tracking` in a worklist or CLI. A bare filename stem still
works when it matches a single schedule. Ambiguous names list the conflicting
paths. The archive is excluded from discovery.

Folder names do not change the names of existing model outputs. The layout move
preserves worklist execution identity when Git confirms the unchanged rename.
A subsequent edit to a schedule still creates a new version. Keep the move and
its migration manifest together in the same commit.


### 统一远程操作入口

`python -m src.ops.launcher remote-operations catalog` 列出操作、通道和授权方式。Model Management 使用原有配对与逐单确认提交模型工单。`remote-operations model-tickets --id <工单ID>` 查询同一私有发件箱和回执。已确认的模型操作按原有双路径投递。

在登记的管理员 Mac 上，`python -m src.ops.launcher remote-operations project-upgrade` 与 CLI Hub 的远程升级共用 SSH 命令和主机配置。该命令要求交互终端，返回原 SSH 退出码。查看升级结果时区分安装差异已检查、已登记安装以及后台实际完成。

### 只读远程状态核查

`python -m src.ops.launcher remote-operations list` 列出当前检出支持的操作。首个操作 `host.inspect` 返回服务器已发布的摘要、数据时间和签名回执。它使用独立配对，允许 administrator 与 codex 身份，服务器仍独立校验授权和目标。

配对记录由管理员在两端 Artifact Exchange 私有状态目录保存，文件名为 `remote_operations_peer.json`，权限为 0600。填写 `client`、`server`、`actor`、`role`、`generation` 和 `key`。主机名使用现有固定 `source_host`。授权代次使用新的 32 位小写十六进制 ID，密钥使用独立生成的 32 字节随机值并用小写十六进制储存。凭据通过受保护的渠道传递和保存。 服务器可按身份使用私有 `remote_operations_peers/<actor>.json` 保存配对记录。每个文件使用独立密钥和代次，文件名与文件内的 actor 一致。更新配对时同时切换密钥与代次，再以旧工单做拒绝验证。

如果 Mac 配对记录设置 `ssh_alias`，该别名应使用已验证的主机密钥和专用受限 SSH 入口，将 `learndl-remote-operations` 固定映射到正确检出的 `python -m src.ops.launcher remote-operations accept`。式样与本机实现随主机已有的 SSH 管理方式核对。同步备用通道由现有已启用的远程监视轮次处理。

```sh
.venv/bin/python -m src.ops.launcher remote-operations submit host.inspect
.venv/bin/python -m src.ops.launcher remote-operations status <请求ID>
.venv/bin/python -m src.ops.launcher remote-operations resend <请求ID> --ticket
```

远程科研控制台在首次发送前保存请求编号。网络中断、首次响应丢失或刷新页面时，只查询该编号对应的原回执。仍无法确认时显示请求号、最后查询时间和原因，等待人工处理。人工核对前不要作为新任务提交。补投默认沿用原通道。允许切换时，在远程科研中选择 SSH 或 Syncthing，也可用 resend 的 --ssh 或 --ticket。两个通道继续使用原请求 ID 和原签名。明确拒绝或过期时不再投递。依赖检出版本的 SSH 写操作遇到自动更新的写租约时可稍后补投。验收双路投递时使用同一 ID，预期在服务器私有 `remote_operations/receipts.sqlite` 中只留一份原回执。禁用同步或撤销配对后应确认入口按只读快照降级。CLI Project Upgrade 仍走原交互入口。

### Task Center 的远程任务同步

服务器使用现有 artifact exchange publisher 配置及固定 `source_host`。
启用 `remote_monitor` 并通过调度安装 plan/apply/status 发布配置后，
`learndl-aux-remote-monitor.timer` 在每轮结束后等待 15 秒再次采样。
采样使用有界 oneshot，释放代码许可后再等待下一轮。

共享目录为 `runtime/<SHA256(source_host)>/`，主机 `heartbeat.json` 每轮更新，
`index.json` 只在任务列表或状态变化时更新。各任务的 `manifest.json` 单独描述日志代次和字节范围。
`business-schedule.json` 同步已安装的日历排期、调度账本中的完成时间及闲时训练的排期清单。
日历时间是下一次计划触发时间，队列和暂停可能推迟实际启动。持续维护和闲时训练在条件满足后启动。
旧发布端的 `data-maintenance.json` 仍可用于展示夜间和持续维护。
新版协议为 v2，本机读端同时支持 v1；切换发布器时直接承接 v1 卷和偏移，保留原字节。
永久归档升级先更新 Mac 接收端，再更新服务器发布端。已有采样 timer 和接收 LaunchAgent 直接使用新版代码。
接收端会提前归档旧版发布器仍留在共享目录中的已完成任务。

日志文件附 UTC 时间标签和字节范围，发布后只创建、删除。
每轮没有新增字节就不创建日志文件。保留最近三个原始小片，较老的连续原始片达到
64 片或 256 KiB 时合并。64 片形成的中间片可与相邻片再次累计到 256 KiB 合并，
容量合并后的历史卷封存。临时文件完整写入后再原子发布，私有 journal 保证发布、
清单切换、旧片清理在中断后能重试。本机缺卷时显示正在同步，按范围缓存避免合并后重读历史。
合并会产生额外正文传输，实际网络开销还需两机测量。

采样器恢复后从已提交偏移补到本次启动采样的文件末尾，无需回溯 15 秒时间片。
一次积压直接生成多个历史卷和尾片。每批最多读 4 MiB，积压期间连续处理，
批间检查代码维护请求，每次服务运行最多补传约 20 秒，再交由下一次定时触发继续。
日志轮换、截断无法恢复的区间会显示缺失提示并使用新代次。
脚本退出前把运行日志原子移至私有 `remote_monitor/pending/`，与运行日志应位于同一文件系统。
移交失败保留原文件。任务结束后进入「已完成」，最终输出发布完成满 7 天后，
Mac 的五分钟接收任务将分片和清单验证后写成 ZIP，并在私有 SQLite 索引中登记。
收到归档回执后，服务器撤下共享索引并释放暂存，Mac 再清理对应的共享任务目录。
释放前发现终态更正或输出补齐时，服务器发布新版清单，保留期从新版发布完成时开始计算。
服务器只接受与当前清单匹配的回执。
Mac 离线或分片未齐时，服务器继续保留日志。已有的一台 Mac 接收机负责永久归档。
日志默认保存于 `results/external/task_center/<来源主机>/`，接收索引位于
`.local_resources/artifact_exchange/remote_monitor/archive.sqlite3`。可在「已完成」选择「全部」
或通过日期筛选打开。部署前已从共享目录消失的日志不在此归档范围。
如仍需发布端直接到期删除，可在发布端 artifact exchange 配置中显式设置
`"task_log_cleanup": "publisher_expiry"`。默认值为 `"receiver_archive"`。

本机任务中心通过 Learndl Monitor 控制台启动，也可使用
`uv run --frozen python -m src.api.task_monitor.launch --open`。
「运行中」和「已完成」合并本机与 Syncthing 记录，同一台计算机上的同一次运行优先采用本机记录。
两页都可按计算机和脚本名筛选，「已完成」默认查看最近 7 天结束的任务。
「运行中」每 5 秒刷新列表，正文按需读取。
本机服务共享 64 MiB 的日志字节及渲染结果缓存，超过上限淘汰较旧内容。
两个标签页共用输出样式设置。
`Reload logs` 清除当前任务缓存，服务重启后按需重建。
远程任务分别显示上次采样和最近输出时间。主机心跳超过 60 秒显示等待新快照，
超过 3 分钟显示采样或同步延迟。采样器错误记录在 `scheduling/auxiliary/remote_monitor.json`。
已归档任务可以继续查看原有代次和日志范围。

任务中心通过 Monitor 警告栏显示本机和已同步服务器的补丁进度，包括等待、执行、待核对和部分完成。补丁失败或中断时可展开查看尝试次数和账本记录的原因，重试完成、数据版本就绪后清除该主机的警告。
补丁持有独占代码锁期间，由执行器每 15 秒更新同一共享主机目录的 `version-patch.json`。
补丁和业务任务分别显示采样时间。补丁快照超过 60 秒未更新时，页面标明上次记录的状态。
该功能沿用现有 `remote_monitor` 发布配置。

同一发布轮次在任务日志与心跳提交后，最多每 30 秒生成一份可选的 `runtime/<主机键>/host-status.json`。Project Console 使用已有 Syncthing 目录读取该快照。主机摘要独立标记 Git、安装、准入、显卡和备份状态的观测时间。采样失败保留缺项，旧发布器仍按原版本与补丁协议显示。百度网盘数据与模型归档批次和灾后恢复验收分别显示。

### GPU 时间账本

每轮服务器摘要复用资源采样，一次有界的 NVIDIA 进程查询核对任务组和运行身份。账本在 `PATH.runtime/gpu_time/ledger.sqlite`，原始明细默认保留 90 天，封存的小时和日汇总长期保留。按上海时间切日，设备按 UUID 区分。上一条有效采样最多覆盖 60 秒，缺数据、重启或时钟变化都计入缺测。共享 GPU 的整卡时间只计算一次。CPU 或 GPU 指标不可用时仍发布所能取得的主机摘要。

Project Console 的项目管理按主机与设备查看最近 24 小时、7 天、30 天和 15 分钟曲线。既有 Syncthing 目录只同步滚动曲线和分日汇总，不同步 SQLite。覆盖率和利用率分别计算。低于 10% 持续至少 5 分钟才计低利用率。闲时调度已确认可运行、仍在等待且与设备匹配的单子才可贡献待排查时长。该指标不会触发资源准入、抢占或告警。

暂停写入可在服务器的 `PATH.runtime/gpu_time/` 下创建 `disabled` 文件，移走后继续采样。历史仍可读取。使用离线样本或已验证的 `evidence/gpu/summaries.json` 恢复时，明确填写来源主机和隔离运行目录。相同版本重复导入不会增加时间。状态包只包括已封存小时和日汇总，采样明细排除在外。

```bash
.venv/bin/python -m src.ops.launcher gpu-history export --host <来源主机> --runtime <运行目录> --file <新建的汇总文件>
.venv/bin/python -m src.ops.launcher gpu-history restore --host <来源主机> --runtime <隔离运行目录> --file <汇总文件>
```


## Installation checks and authorized business retiming

The independent Git maintenance service checks installation drift on each tick,
including when automatic fetching is disabled. A fresh process checks the current
checkout before fetching, so a newly pulled revision is checked on the next tick.
The first deployment of this capability requires a normal authorized installation.
That installation records the host and configuration directory for future checks.
Older installations use the installed host and the standard configuration directory
until their next installation records the exact location.

The check compares effective tasks, schedules and supervision policy, the installation manifest protocol,
live service and timer files, timer state, desktop autostart and installed worker copies.
The Git notice snapshots that decision, including existing automatic parameter publication and timer permissions.
Checkout-only changes to logging, mail, progress reporting and documentation take effect on the next invocation.
Installation drift produces one durable email per observed difference episode,
with file/configuration differences and the exact preview and deferred-installation
commands. Unrelated commits do not repeat the notice. SMTP failures retry through
the existing notification outbox. Invalid configuration and unfinished installation
transactions are reported with state-inspection commands.

After completing the initial installation, authorize automatic business retiming
once on each Linux server, as the normal service user:

```bash
bash runs/install_schedules.sh authorize-retiming --host mengkjin-server
```

The command previews the enabled, already scheduled tasks and asks for administrator
confirmation. Use the same `--config-dir` used for installation when applicable.
It installs a root-owned standalone helper and a narrowly scoped sudoers rule under
`/usr/local/lib/learndl-retiming/<uid>/` and `/etc/sudoers.d/learndl-retiming-<uid>`.
The helper is invoked with the system Python and accepts bounded JSON on stdin.
It verifies the authorizing UID, pinned service hashes and timer structure. Its
privileged writes can change only `OnCalendar` lines of approved business timers
in the existing timezone. The operator schedules external cron entries separately. There is one permission record per service UID.

Only weekdays, times and frequency on existing schedules for authorized tasks may
change automatically. The entire effective change must qualify. New/removed tasks
or schedules, enabling/disabling tasks, entrypoints, arguments, timeouts, timezone,
backend, internal maintenance frequency and installed worker copy changes require the
normal manual preview and authorization. A mixed change also uses manual installation.
Manual installation of new tasks does not silently expand the grant. The command
above explicitly refreshes it after that installation.

Automatic retiming waits for version patches and existing installation transactions.
It uses the normal admission lock, immutable configuration publication, missed-slot
handling and rollback. Existing executions retain their policies. It sends a result
email containing the previous and new schedules and timezone. An interrupted
transaction, external unit drift or failed automatic transaction requires manual
inspection. A failed automatic transaction is not retried for the same difference.
Inspect and roll back if needed, then complete an ordinary installation to recover,
or correct the desired inputs.

Revoke the standing authorization with:

```bash
bash runs/install_schedules.sh revoke-retiming --host mengkjin-server
```

Revocation removes the root policy and sudoers rule. The remaining installed helper
has no standing authorization. Subsequent differences produce manual-action emails.
Linux privilege/systemd integration must be validated on an isolated Linux host.
macOS unit tests validate classification, notification, locking and helper validation.

## 百度网盘备份

`baidu_backup` 是 watchdog 状态作业和独立 systemd 子服务。每分钟采集子服务状态，持续上传在后台推进。首次盘点、每周增量、样本验证、暂停与恢复见[百度网盘备份运行手册](../../runs/baidu_backup/README.md)。

### 模型统一推进与非 production 追赶

`ModelAPI.scan_model_updates(models, target=None)` 可以只读查看每个构建的有效截止日、待训节点、
待测交易日、待补指标和数据状态。`ModelAPI.advance_model_updates(models, target=None)` 在模型锁内复核
后推进。省略目标日期时遵守保存的截止日。显式目标可以覆盖原日期，仍受前一个交易日和适用的项目
上限约束。项目上限及自动追赶排除名单位于 `configs/preference/model.yaml`，production 模型不受项目上限约束。
Production 自动更新同时遵守注册的截止日，从注册起点及其前置训练节点检查覆盖。预测已完整时仍会检查
数值报告和指标，按需补算。批次会继续处理可推进的模型，并汇总单模型扫描错误。

`non_production_model_update` Watchdog job 使用已有的 training worker。默认检查已完成训练的
非 production NN 和 boost 模型，缺口严格超过五个交易日才入队。到期前的正常训练间隔不算缺口。
自动扫描、已排队请求和维护续跑均须核实当前构建有成功的正式 fit 记录。部分权重、增量更新成功和
测试成功都不能单独证明首次训练完成。正式续训须覆盖原训练节点和成员，证据随构建保存在
`property.jsonl`。历史记录判定和恢复步骤见[训练工作流](../../doc/workflows/training_run.md#非生产模型的首次训练与更新)。
全库扫描在独立 training worker 中执行，扫描期间队列可接收新任务。扫描结束后重新比较优先级，
模型开始运行时在模型锁内复核实际缺口。
Hidden 输入预检返回 `input_issues`，记录下游指纹、输入位置、期望源、候选位置及恢复动作。
缺失、归档、历史身份未确认、冲突或作废的 build 不入队，其他模型照常选择。入队后才发现的
输入阻塞也会写入退出证据，与脚本异常的重试分开。恢复原 build 后，由下一轮扫描复核。
[Hidden 输入排查与迁移](../../doc/workflows/training_run.md#hidden-source-builds)。
同一构建和缺口的失败重试沿用闲时 worker 安装配置的退避、次数和资源限制；主动中止的请求不会重试。
在 unified 模式下，训练通道按生产模型更新、手动训练、模型升级、worklist 空闲训练、
RL 实验、非生产模型更新的顺序调度。
自动更新检查 hidden 固定源与 final `model_pred` 的依赖。生产更新、非生产追赶和自动续跑共用
本机依赖图。模型创建、改名、归档、恢复、作废或正式修改绑定时增量刷新。手工修改
模型配置或直接复制模型目录后，在启动自动更新前运行
`uv run --frozen python scripts/4_train/3_refresh_model_dependencies.py`。
周更全量核验。若核验失败且上次快照有效、没有已知依赖变更，继续使用上次依赖图，告警并重试。
已确认的依赖环维持暂停，直到成功核实修复。已知依赖变更却无法核实时，等待刷新后才启动新的
自动模型任务。独立因子补测继续。

先更新实际待办的上游，同一优先级内把可运行的依赖模型排在普通模型后面。批次中发现新依赖图
时，按最新关系重新排列未启动的模型。使用 `wait_async_save=False` 时无关模型可与后台保存并行，
相关下游等必要的上游产物写入成功后才能开始。上游锁暂时不可用时保留原恢复票据和模型身份。
检测到循环时停止生产与非生产自动更新及自动续跑，并显示完整依赖链。
生产批次在安全检查点停止，下一次生产批次从已保存的节点和评估记录重新对齐。

在项目台[模型管理](../../runs/artifact_exchange/README.md#服务器模型管理工单)中停更某个构建，
服务器将指纹写入 `metadata/auto_update_pause.json`。停更仅排除该构建的非生产自动追赶和自动续跑，
保留手工操作及 worklist。恢复完整归档后默认停更。重新开启仍需满足首次 fit、短测策略和输入检查。

非生产候选清单在 training worker 之间复用。数据批次变化后在可调度时检查全库，同日的迟到
输入和收益标签每小时只复查可能受影响的模型。忙碌时顺延到下一次可以选择非生产任务，只补查一次。
实际执行前依然在模型锁中复核资格、构建和缺口。构建替换、上游完成和现有恢复票据按各自规则处理。

非生产模型有输入已就绪的待训练节点时，扫描器按普通续训规则检查已有日期的权重文件。
如果训练节点仍在等待数据，先前可评估的日期可以继续测试。
文件缺失或为空时，以 `incomplete_checkpoint` 阻止入队，并按构建合并 `resume checkpoint` 告警。
候选复查会重新检查文件，修复后按正常条件入队。生产模型沿用已登记节点的修复流程。

项目控制台及模型管理显示生产 hidden 历史输入变化与循环依赖预警。Watchdog 使用现有邮件队列，
按安装配置的时区自然日合并发送一次。生产输入变化待重训验收，循环待依赖修正。运维可在本机
查看服务器同步状态。
可恢复任务在 Setup、Data 以及有后续测试的 Fit 阶段结束时检查让出请求。训练中每个
`model_date × model_num` 在权重及节点清单持久化后也检查请求。Setup 和 Data 的内存数据会在恢复时重新准备。
非 production 追赶完成 Fit 后让出时，从测试阶段续跑。

`non_production_updates.exclude_modules` 按模型模块名排除各编号目录，默认排除由独立首轮 worklist 启动的[华泰 MASTER](../../doc/modules/ht_master.md)。显式手动训练仍可用。

`non_production_updates.include_short_test` 默认为 `false`。已有 short-test 自动请求和维护续跑票据
按资格变更取消。后续重新打开开关时，工作由新一轮扫描发现。手工调用继续接受明确指定的模型。

非生产自动更新无启动邮件。成功按每台主机 10 个不同 build 归档一份通知，每行记录模型全名和实际
落盘的 fit/test 节点数。阶段回执按 `model_date × model_num` 去重，跨续跑和重试合并。
暂时无资源、维护抢占或扫描失败时保留尾批。一次完整扫描确认无可执行候选且无在途更新，或
首条待报成功已满 24 小时，即归档尾批。成功补算指标但未重新推理时记为 0/0。
每个模型的独立故障只在首次打开时告警，重试及耗尽记录可在任务中心查看。

任务中心使用 `non_production_model_update` 分类，邮件档案使用同一分类关键字。任务中心的强化学习训练与续跑归入 `rl_experiment`。
如需补齐历史非生产模型更新的分类索引，可分别在服务器与本机运行
`python -m src.api.task_monitor.model_update_history` 预览，再加 `--apply` 保存可重建的分类索引。
分类与索引读取由 `src.ops.tasks.model_update_history` 提供，每次邮件列表请求只构建一次索引。旧邮件按来源主机和 Watchdog Run ID 匹配任务记录。通知与任务原件保留，重复运行可补齐晚到记录。

独立追赶测试在当前日期各模型成员及均值预测写完后检查断点。重训触发的派生结果更新在同一测试阶段完成。
测试结束后随即完成内存汇总、报告写盘和产物交接，再释放通道。非 production 对齐和续跑关闭绘图，继续写数值报告。
非 production 自动更新会核验本次模型操作的异步写入，包括在检查前已经完成的写入。任一写入失败时，
先等同组写入结束，再报告失败。成功的写入是生成恢复票据或结束本轮更新的条件。
日更只续跑因子测试。独立调用[模型续测](../../doc/workflows/training_run.md#resume-testing)默认逐模型等待，
显式关闭逐模型等待时，可将报告、快照及 PDF 的异步写入延后到批次内核验。

#### 安装与进程契约迁移

新队列任务和测试恢复票据需要 `queue=2`、`resume_ticket=2`。旧票据可由新版继续消费。
部署时先使用现有安装流程排空训练通道，等旧 worker、Watchdog 和 production 批次退出，再切换代码与
安装快照。常规 `upgrade` 会拒绝跨契约切换。此次从 v1 升至 v2 时，在服务器项目根目录
取出已审核提交的迁移入口。脚本在维护锁、代码写锁与队列锁内复核空闲状态，只允许
指定契约变化和干净工作区的快进。遇忙时稍后重试，全程保留账本和原有调度模式。

```bash
git fetch
target=$(git rev-parse '@{u}')  # 核实这是已审核的提交
migration=$(mktemp)
git show "$target:runs/migrate_training_queue_v2.py" > "$migration" &&
  PYTHONPATH=. .venv/bin/python "$migration" "$target"
```

切换代码后由原有安装器检查差异。如果 SSH 没有 sudo 凭据，登录服务器运行
`bash runs/install_schedules.sh defer` 登记安装，随后检查 `bash runs/install_schedules.sh pending`。
确认安装配置包含 `non_production_model_update`，检查 training worker 持有新版代码，再申请 unified：

```bash
.venv/bin/python -m src.ops.scheduling.training_scheduler status
.venv/bin/python -m src.ops.scheduling.training_scheduler mode unified
```

从契约 2 回退到契约 1 前，先停用新 job 并让所有 `non_production_model_update` 队列和对应恢复
票据完成或通过现有管理入口明确取消。核对状态里没有这类在途工作后再排空并回退。保留运行账本。

### 从 v0.7.33 迁移到远程科研契约

v0.8.0 的首次迁移涉及 `leases 1→2`、`queue 2→3`、`resume_ticket 2→4`，`ledger` 保持 1。旧模块导入与启动路径已退役，正式路径见[架构迁移对照](../../doc/architecture.md#第七阶段路径对照)。切换时核对 Watchdog、systemd worker 与 Git 更新服务、桌面 CLI 自动启动、成果交换 LaunchAgent、独立备份 worker 及仓外脚本。历史账本、任务日志和已完成模型成果继续保留。升级前在旧版本完成或终止未完成的因子序列修复和强化学习实验。升级后如需重跑，使用新的运行编号。普通模型断点及已发布数据包沿用原读取流程。使用[排空迁移入口](../../runs/migrate_training_queue_v3.py)。常规自动升级和 Project Upgrade 仍拒绝跨契约切换。

v0.8.0 退役 Streamlit 研究工作台。升级前停止旧进程，移除工作台的外部自启项和书签。更新锁定环境后，通过 `runs/launch.sh`、`runs/launch.bat` 或 CLI 入口运行脚本，从项目控制台或任务中心查看状态及历史。保留任务 SQLite、日志和现有运行记录。

1. 在第一台机器开始升级前，发布负责人逐台在旧版核对所有适用的 0.7.x 补丁。缺项、失败或中断在旧版处理。已有本地账本、Git 历史和 CHANGELOG 分别保留执行结果、原实现和发布记录。空白新机可直接初始化。
2. 在维护窗口停止人工与远程提交，排空队列、运行任务和恢复票据。核对训练模式、任务中心、安装、回滚和补丁均无进行中的变更。排空后用 `bash runs/install_schedules.sh pause-tasks --scope business --minutes <分钟数>` 暂停业务并核对到期时间。给安装验证或回退留出时间。保留租约文件，备份任务库、附件、日志、待发邮件及所需模型断点。
3. 在 v0.7.34 或同契约旧版，以原服务账号从干净的检出目录执行。确认原提交与已审核的目标 SHA，提取脚本并保存在检出目录之外。`--prepare` 核对旧补丁、业务暂停、在途任务、训练队列、恢复票据、安装事务和备份条件。解决阻断项后再运行，待通过时保存旧定时器的定义、启用状态及日历配置。停表前可另外暂停系统更新，减少旧版 Git 维护干扰。

```bash
git fetch
target=$(git rev-parse '@{u}')
git show HEAD:configs/automation/process_contracts.json
git show "${target}:configs/automation/process_contracts.json"
migration=$(mktemp)
git show "${target}:runs/migrate_training_queue_v3.py" > "$migration" &&
  PYTHONPATH=. .venv/bin/python "$migration" "$target" --prepare
```

   预检输出 `Preserving failed legacy schedule resume` 表示旧版普通计划票据已被消费，续跑以脚本失败或明确中断结束。迁移器核对父任务暂停证据、票据身份与退出记录，仅对无训练优先级且不能自动重试的历史票据放行。原票据与失败账本一并保留，不会改写为成功或触发补跑。若仍提示 `no verified terminal outcome`，保留票据与 `runs.sqlite`，在旧版核对后再试。不要删除票据或手工修改账本。

4. 对步骤 3 列出的定时器执行 `sudo systemctl disable --now <定时器名称>`，以免升级中重启后重新触发旧服务。关闭并等待会使用该检出的 CLI、旧研究工作台、监控、外部 cron 和手工进程退出。等待旧 systemd 服务结束。独立脚本复核已安装单元和停止情况，取得原租约，核对队列及恢复票据并保存 SQLite 一致性快照，再执行快进。使用同一个脚本切换并在新版进程授权独立安装。切换时登记迁移暂停，自动业务和系统更新会继续等待，即使原定时暂停已经到期。快照包括持续维护总账、维护任务进度库、冻结范围及模型归档核对回执，同时保留原生产数据目录中的 DataBlock 分片。

```bash
PYTHONPATH=. .venv/bin/python "$migration" "$target"
```

5. 核对 `bash runs/install_schedules.sh pending`、`status` 和 `plan --diff`。登记回执表示已授权安装。若有安装请求，确认同一请求的 `success`、`verified`、目标 SHA 与实际单元状态。使用 `PYTHONPATH=. .venv/bin/python "$migration" "$target" --verify` 核查备份、已落盘进度和日历对账。清单使用停表前观察时刻至安装验证通过的时间段，列出已有请求及其状态、未登记排期、过期窗口和已停用任务。对账只读，遗漏项由操作员另行核查及决定是否补跑。已有请求由原调度器处理。审核 `--verify` 的结果后，使用 `resume-tasks --scope system` 恢复系统更新并核对 Git 检查和版本账本。核对训练模式、历史任务、模型和断点，再重启常驻接口并使用 `resume-tasks --scope business` 恢复业务。抽查维护续跑位置及首个到期任务。Mac 接收端见[接收服务说明](../../runs/artifact_exchange/README.md#10-v080-首次升级)。
6. 任何步骤失败时停止。保留输出、当前 HEAD、安装请求 ID 和 `contract-migrations/` 中的迁移快照与切换前 systemd 状态。快进前中断时，用原定时器回执核对现场。快进后 SSH 中断时，查询原安装请求，在结果明确前禁止重新登记。若安装已验证成功则检查实际状态。若未登记或明确失败，操作员核对主机状态及原快照后决定重试、修复事务或回退。重试沿用原命令和目标 SHA，远端出现后续提交时也继续使用本次已固定的迁移目标。回退时再次排空并保存升级后产生的回执，先在隔离环境验证快照清单内的大小、SHA-256 和可恢复性。快照中的 `machine/` 对应原主机 `PATH.lc_machine`，`miscellaneous/` 对应原 `PATH.miscel`，`data-maintenance/` 对应调度运行目录下的同名目录。结合切换后回执判断需恢复的文件，离线成对恢复原提交、匹配的账本和安装，再还原步骤 3 记录的定时器启用和运行状态。离线回退时，将调度控制目录的 `contract-cutover.json` 随回退证据移出活动目录。核对旧服务后再解除业务暂停。勿覆盖在线账本或重放已完成请求。

在开发机可用 `LEARNDL_CUTOVER_REHEARSAL=1 .venv/bin/python -m unittest tests.automation.test_cutover_rehearsal` 从 v0.7.34 标签和已部署的旧版提交演练。演练使用临时 Git 检出和合成账本，真实 systemd 安装仍需在部署窗口核验。

### 一次性远程研究训练

将已部署计划登记在 `configs/automation/remote_training.yaml`。键使用 `current/gru/gru_day_new` 这类含来源的完整引用。每项声明 `roles`、`data_revision`，并选择 `worklist: true` 或显式的 `prerequisites`。独立计划没有依赖时填写 `prerequisites: {}`。随重算或输入修订更新数据修订号。生产训练、临时参数覆盖和强制重置继续使用原入口。

在 Project Console 的服务器概览选择已配对的主机，打开 **远程科研**，读取获准计划后登记一次训练。也可通过 `remote-operations submit training.catalog` 取指纹，再调用 `remote-operations submit training.submit --parameters '{"plan":"<来源和计划>","fingerprint":"<目录中的指纹>"}'`。断线后用原请求 ID 查询或补投。登记回执表示进入闲时调度，训练进度由 `training.status` 提供。该入口使用服务器普通研究队列及既有回滚、锁和依赖检查。

请求到期后不会重新提交。若曾通过 SSH 发送，客户端先读取本地和同步回执，再通过签名的只读查询核对服务器账本。原回执可恢复时沿用其结果。网络超时、旧服务不支持查询或回复无法核实时仍显示 `uncertain`，应继续查询原单。只有确认缺少回执后才显示 `expired` 并解除待登记状态。训练进度查询可能结算已停止的任务，切换代码时需等待共享代码租约可用。

自动续跑跳过已登记的生产目录。远程任务在实际构建准备阶段再次核对生命周期，覆盖仅测试的 stage 2。成功的远程请求保留独立回执。同一版本不重复执行，Git 更新或重置触发的新任务使用自己的记录。收到 `unavailable` 后可以重新登记，结果未知时先用原 ID 查询。人工终止已结算后，查询或重新登记会记录原请求已停止，新请求使用新 ID。

### 研究暂停与安全让出

Project Console 的 **远程科研** 区分暂停新任务和安全让出。两者默认 60 分钟，最长 240 分钟，以签发时刻计算截止。提前恢复指向当前暂停代次。研究暂停只限制自动研究，包括恢复和重试。手动、生产和维护继续使用原来的准入规则。

安全让出在受管 NN、Boost 和支持检查点的 RL 路径使用现有持久化断点。等保存完成并核对后，由监督器释放进程组及其租约。无可核验断点的因子序列继续运行。Console 显示待检查点、保存、已释放、保存失败或需要复核。暂停到期后原调度按优先级恢复，数据回滚和独立停止决定仍生效。

启用前确认 Linux 调度进程均已切换到 queue 契约 3 和 resume_ticket 契约 4。低版本进程无法理解独立研究暂停。使用现有安装和版本状态入口排空、安装和核对，避免混跑。回退先关闭远程新操作，核对当前暂停与在途检查点，解除或等暂停到期后再降级。保留原队列和续跑票据，禁止删除回滚保护记录。

启动中的研究任务在首次检查点核验受管 ID、启动代次、PID 和进程创建时间。业务异步写入失败会使任务报错。可恢复的受管 RL 实验在 legacy、observe 和 unified 三种模式下都按原逻辑任务恢复，沿用已有优先级。

### 远程人工终止受管研究

在 **远程科研** 输入任务中心给出的受管 Run ID，生成在线终止预览。预览绑定启动代次、受管 Run、PID 创建时间、进程组、来源身份与本次动作，默认最多有效 120 秒。普通配对入口只允许预览和查询。SSH 中断后查询原预览状态。补投预览沿用原请求 ID 和 SSH 通道，确认终止仍需在服务器交互执行。

实际确认在服务器交互终端，以运行监督器的账号执行：

```bash
.venv/bin/python -m src.ops.launcher remote-operations stop-confirm <预览ID>
```

该命令核对终端、目标和时效，显示即将丢失的进度风险，要求输入本次确认词，并重新验证管理员凭据。允许免密批准的 sudo 策略下只提供预览。确认后再次核对进程身份，由原监督器持久化停止决定并处理进程组。查询区分已请求、已退出、已结算及产物待核验。恢复时保留终止决定，临时确认材料不参与灾备。

### 远程 IC 与诊断报告

远程科研区支持比较两个已完成构建的共同交易日 IC。输入两份完整模型名、构建名和指纹，可指定交易日起止。Mac 有同版本已归档报告时在本机比较，缺少报告才向已配对服务器登记。比较复用保存的 best / market IC 口径，不重新推理或重算数据。

诊断只接收该服务器已知的受管 Run ID。结果包括当前主机资源、Git 与准入摘要、运行终态以及限长日志中的白名单事件码。原始日志、任意文件、凭据和环境变量不进入分享目录。

远程报告助手按 `watchdog.jobs.remote_reports.interval_seconds` 生成定时器。业务暂停时可继续发布已准备的报告，冻结文件损坏的请求标记为 `needs_review`，保留原件供核对。报告助手使用普通服务账号，每次最多执行一个短任务。登记、业务完成、已发布和 Mac 已接收有独立状态。报告保存后，传输失败会重试原包。控制台在拿到本机持久接收回执后显示报告。回退前先停止接受新请求，保留报告队列、冻结结果和待发包以供核对。

### ST 历史补算

服务器已完成[五阶段 ST 历史补算](../../doc/workflows/st_repair_plan.md)。v0.8.24 起移除一次性任务。保留 `PATH.lc_machine/st_history_v1/progress.sqlite` 和备份，日更照常更新线上数据。

`financial_history_replay` 在 `financial_versions` 完成后使用冻结的上市、简称、交易日历和财务表。线上表更新不触发重新准入。原 v4 按冻结提交运行。新准入带 `full_cne5_v1` 的代次在同一风险阶段按交易日重算完整 CNE5，固定行业及上市历史摘要，按[全量重算验收](../../doc/workflows/financial_v4_acceptance.md#cne5-full)核对下游。切换前检查新增交易日和历史修订。

### 财务版本隔离回放

[复权与 CNE5 联合回放](../../doc/workflows/financial_v4_acceptance.md#可选复权衔接)使用独立的 `cne5_adj_v1` 快照和运行目录，默认停止。计算须获人工授权，可登记持续维护所有权或在未登记时使用人工 `--start-adjusted`，不使用 `--prioritize`，不沿用 v4 凭据。以下 v4 命令及运行标记仅用于原代次。

生产日更继续运行并过滤已确认的坏行。v0.8.13 将持续维护的 `financial_history_replay` 切到 v4，待运行的 v3 在既有升级检查点交接，保留进度库和生产分区。v4 只在 Linux Bubblewrap 的独立覆盖层计算，接受日更、周更和版本维护的既有优先级。

在 `PATH.lc_machine/financial_version_snapshots/v4` 准备同一截止日的生产比较底表。冻结下层包含 `data`、`interim`、`results`、`snapshot-id` 和一致性备份的 `formula.sqlite`。冻结时确认原始输入和计算覆盖，保护可变文件，复用可核实的旧分区。公式账本从 `stock_factor_formulas_v1/progress-v2.sqlite` 做 SQLite 一致性备份。隔离阶段从该备份承接待补的日频、周频统计和 fit/predict 数据块，与本轮范围去重。统计成熟日和块可读范围以阶段冻结清单为准。

在 `PATH.lc_machine/financial_version_replays/v4` 准备 `comparison.json`。新代次要求 `st_source` 对应已核验的冻结 ST 来源摘要（旧代次从原准入账本读取）、`snapshot` 对应冻结标识、`through` 对应冻结交易日历、`formula_sha256` 对应公式账本。冻结时从生产环境调用 `src.ops.maintenance_jobs.financial_replay.formula_carry_identity(through, source=冻结公式账本路径)`，将其结果写入 `formula_carry`。覆盖层复核同一摘要，统计分区或可读训练块缺失时阻断。已解释的因子变化用 `differences` 按因子登记 `from`、`through`、`securities`，有横截面证据时登记 `cross_section`。实际股票池变化用 `universe` 按因子和交易日登记。已审查的保护用 `protected` 按冲突键、候选集合和有效边界登记。未齐备时显示等待，补丁验证六期 indicator 后才准入。

日常从持续维护启动。手动启动同一代次时使用：

```bash
.venv/bin/python -m src.ops.financial_version_replay <v4-generation-directory> --baseline <v4-snapshot-directory>
# 已核准优先于正在运行的华泰回补时，追加 --prioritize
# 仅诊断，不解除暂停或请求优先
.venv/bin/python -m src.ops.financial_version_replay <v4-generation-directory> --baseline <v4-snapshot-directory> --scan-only
```

基线和比较清单就绪时，持续维护跳过之前因缺基线登记的等待间隔。旧版显式使用 `--prioritize` 时，华泰回补在月度检查点交还计算租约。新编排不再用旧回补写入面板。日更等既有优先工作仍可让 v4 交还租约。

v0.8.29 的 v4 下现有 `hold-after-values.json` 单独阻止原值后续跑、优先请求及手动复权计算。受托维护不自动重试该项。保留 `paused.json`，旧进程只识别常规暂停。此停点不能替代运行中进程的安全让行，也不会清除独占标记、旧优先请求或回执。交接前核对新旧进程及标记，见[下一阶段准备](../../doc/workflows/history_governance.md#下一阶段的-polars-合并准备)。

[联合编排与华泰单项暂停](../../doc/workflows/history_governance.md#编排和放行)保留旧停点，只有独立的原值交接核准、华泰停写并通过原有预检后，才接受新代次人工计算。用 `.venv/bin/python -B -m src.ops.joint_history status` 核对阶段和暂停。只有明确交接所有权后，持续维护才派发联合计算。

在已准入的 v4 目录放置 `focus-v4`，其他前置任务完成后只调度 v4。前置任务完成后，即使 v4 因冲突暂停，其他持续维护也保留原回执等待。核定新输入并恢复时，跳过旧暂停的重试间隔。出现 `computed.json`、`stop` 或移出该标记即解除限制。日更、周更和夜间任务保持原调度。

调度器在同一计算租约内先做[串行预检](../../doc/workflows/financial_pit_review.md#全历史区间预检与本机分流)。v0.8.24 起，提交、比较政策和冻结清单相同且预检报告及回执有效时，普通续跑跳过扫描进程，隔离入口仍逐项验证冻结输入和准入凭据。准入前的暂停可自动诊断，准入后暂停等待复核，避免因子差异引发重复扫描。手动 `--scan-only` 可强制诊断，退出码 0 表示通过，1 表示阻断或失败，75 表示让行。诊断不解除暂停。

主机升级后，本轮已有 `operator-start.json` 或 `admission.sqlite` 时，调度器核对其中的原提交、快照、截止日和比较政策。两份记录同时存在时必须一致。原提交须在主机本地当前提交的历史中。调度器在临时目录检出原提交，向隔离进程只读挂载原代码、补充和 Git 元数据，主机工作区保持原样。未完成的预检按原规则核对并复用已完成的分区。已准入时先核对原报告、披露回执和准入记录，再按原账本续算。原提交无法验证或准入凭据不符时停止并保留现场。新的预检实现及财务规则随新一轮回放启用。

仍有 `paused.json` 时，即使检查通过也需核对原暂停原因及 `admission.sqlite`。v0.8.16 及更早代次缺少预检凭据。需要改用其他计算代码或补充时，取得协调锁且确认无进程写入后，核对旧发布及未结写入并整体保留旧代次。仅为已复核的冻结底表准备新代次的比较政策和必要的调度标志，重新预检准入，不能改写旧凭据、合并覆盖层或只清除暂停。

正式计算按现有主机资源上限使用四个日期进程。先核对披露边界，再比较因子、风险、标签、成熟统计、fit/predict 及序列块。用 `computed.json` 和独立账本核对完成范围。无法解释的差异写入 `failure-sample.json` 或冲突日志和 `paused.json`，调度保持暂停。日更继续。启动底表、控制文件、覆盖层或回执发生无解释漂移时阻断恢复。

底表须包括残差标签和 `fit/style`、`fit/y`、`fit/y_lag0`。覆盖层续跑核对已有分区及块摘要，结算写入意图。若 `mmap-publication.json` 存在，先逐块检查未完成的备份与写入。计算完成后等人工验收和生产切换确认，跨日只追赶新增日期和有证据的变化日期。股票序列的正式下游入口只做读回验证。历史残留清理等 v4 和回滚核验结束后单独处理。见[验收命令、三方比对和退役清单](../../doc/workflows/financial_v4_acceptance.md)。

#### 隔离回放数值复核

v0.8.25 起，默认沿用上述严格模式。经批准后，可在新一轮 v4 的 `comparison.json` 设置 `"numeric_review": "before_acceptance"`。原暂停目录、准入库及未结写入先核对并整体保留。只携带通过摘要检查的预检分区供隔离扫描重验，重新核准提交、政策和快照。原有差异清单仍可查阅。为便于核对，本模式将所有实际数值变化纳入复核，包括此前只指定证券范围的变化。输入、股票池、候选冲突、非有限数值和存证异常仍阻断。日更及其他代次保持原有行为。

因子和 CNE5 数值写入前，协调进程先在 `admission.sqlite` 的 `value_changes` 存入因子、日期、证券、新旧值，缺失为 SQL NULL。`value_batches` 按因子和日期保存条数、摘要，`value_review` 核对总数和准入范围。让行后按原账本续算，重试不能覆盖原差异。用只读连接检查任一批次，例如

```sql
SELECT secid, old_value, new_value FROM value_changes
WHERE factor='epg_est' AND day=20230119 ORDER BY secid;
```

序列块完成后核验全部证据，`value-review.json` 列出 `scope` 和仍未审核的 `pending`。未核清时保留暂停，不能生成 `computed.json` 或切换。逐批核对每个证券的原始输入、变更日期、公式和新旧结果，保存可复查的证据。人工核准后在同目录 `value-approvals.json` 中填写相同的 `scope`，`decisions` 以 `因子/YYYYMMDD` 为键。每批须提供对应的 `digest`、布尔值 `accept` 和非空 `evidence` 证据位置。只核准全部明细均可解释的批次。缺少决策、内容变动、额外批次或拒绝均不得通过。核对实际暂停原因、原准入和写入后按同代次恢复，再验凭据。生产切换另行确认。
