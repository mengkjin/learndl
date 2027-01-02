---
name: learndl-automation
description: >-
  Develop and troubleshoot learndl watchdog, automatic scheduling, worker channels,
  autofix, Git maintenance, CLI recovery and scheduling installation. Use for automation
  control or configuration changes; not model training algorithms or monitor UI layout.
---

# Learndl automation control

## Logging

Follow the [project logging convention](../learndl-base-modules/SKILL.md#project-logging-convention):
use `Logger.stdout` or an existing Logger, never direct `print` for ordinary output.
Before project initialization/code-lock admission, use the lightweight standard-library
`logger` from `src.ops.console`; it preserves plain stdout results and stderr errors.

## Find the implementation

- `src/ops/watchdog.py`: bounded lifecycle inspection and dispatch.
- For daily intermediate calculations, use the [Custom registry](../../../doc/modules/data_pipeline.md#10-custom-update-layer-updatecustom).
  Add market transformations under `src/data/transform/` and research publications
  under `src/res/derived/`. Both use `BasicCustomUpdater` and its bound logger.
  Follow the [registration example](../../../doc/modules/data_pipeline.md#register-custom-updater).
  Verify both full and selective order, the independent risk and affiliated switches,
  and one CNE5 invocation. Preserve the separate rollback and v4 replay paths.
- For daily announcement failures, check the affected exchange dates and the
  parent’s summary. If recovery was still running, read the final receipt at
  the reported path. A completed daily task can still have gaps.
  Keep the nonblocking announcement lock separate from daily execution.
  On systemd, verify the independent user service and parent lock release.
  See [announcement recovery](../../../doc/workflows/daily_update.md#announcement-recovery).
- Verify the independent announcement refresh at 07:15 and 18:05 Beijing and
  the storage scan queued behind daily work at 08:30. Check Task Center and
  Mail Archive for both tasks, including failures. Keep their server logs in
  English. Daily runs reuse verified financial windows, check actual filings,
  then run the scoped serial PIT check before sellside updates. Inspect the
  saved storage summary without launching a scan.
- Follow [data quality governance](../../../doc/modules/data_pipeline.md#数据质量治理).
  Monitor returns and financial statements continuously and review their history in batches.
  Handle secondary feeds on demand. For market quotes and adjustment factors only,
  requery the original vendor first, rate-limit requests and verify both boundaries
  of targeted repairs. Retire matching supplements after acceptance.
  Keep only confirmed instructions and their quote evidence in the active
  adjfactor directory. Bind publication manifests separately. Use archived
  editions only for explicit [historical review](../../../doc/workflows/history_price_evidence.md).
  Keep the existing [financial PIT workflow](../../../doc/workflows/financial_pit_review.md#取证与回放约束).
  Vendor backfills alone never justify overwriting financial history or retiring supplements.
- Check active, paused and sealed continuous maintenance logs for financial
  conflicts. Use complete segments and the actual disclosure day to deduplicate.
  From v0.8.13, use the [single v4 generation](../../../configs/automation/README.md#财务版本隔离回放).
  Retain v3 receipts for historical checks. Require the six-period indicator
  patch, frozen production cutoff and formula ledger before admitting v4.
  Preserve the completed [ST repair](../../../doc/workflows/st_repair_plan.md).
  Bind st_source to the reviewed snapshot. Compare live updates at catch-up.
  Reuse a confirmed PIT scan on resume and keep post-admission pauses for review.
  Keep CNE5 estimation eligibility in the existing risk pass and preserve the
  original pause and admission records. Exclude portfolio and backtest repairs.
  Preserve both paused.json and hold-after-values.json at the values handoff.
  Check the loaded worker version, focus-v4 and prioritize-v4 before resuming
  independent maintenance. See the [handoff checklist](../../../doc/workflows/history_governance.md#下一阶段的-polars-合并准备).
  Keep the [reviewed adjustment generation](../../../doc/workflows/financial_v4_acceptance.md#可选复权衔接)
  operator-authorized. Use the continuous ownership record for managed execution.
  Never attach it to v4 or export its quote shadows as candidates.
  Follow the [joint handoff](../../../doc/workflows/history_governance.md#编排和放行).
  Verify the Huatai-only hold and old writer exit before the adjusted launch.
  Keep monthly backfill receipts for audit. The manual replay owns all six panels.
  Continuous consumers require a verified production identity, including the holding
  policy. Preflight packages cannot authorize publication, training or cleanup.
  Check [BSE inputs and dependents](../../../doc/workflows/history_bse_dependents.md)
  before values. Verify the repaired snapshot without applying a BSE supplement.
  Bind the manual generation to holding_complete_v1, preserve both
  day and day_val shadows across adjfactor, and require separate risk receipts.
  For [daily adjustment trials](../../../doc/workflows/adjfactor_daily.md), keep
  candidate prices outside production. Check the task notification ID and
  retained attachment before retrying. Never run downstream repairs from an alert.
  Follow the [v4 acceptance package](../../../doc/workflows/financial_v4_acceptance.md)
  after computation. Reconcile live changes before separately approved cutover.
  Require verified rollback and installed Baidu exclusions for `PATH.data/archive`
  before relocating the exact legacy inventory. Keep the evidence outside that tree.
  For v0.8.17 and later inspect the [serial PIT scan](../../../doc/workflows/financial_pit_review.md#全历史区间预检与本机分流)
  before admitting workers. Keep paused generations intact during diagnostics.
  Verify the same frozen financial inputs on the coordinator and workers.
  Inspect raw rows, disclosure boundaries and the frozen inventory before accepting results.
  For v0.8.10 verify the separate [profit disclosure and factor receipts](../../../doc/workflows/financial_pit_review.md#earnings-20261226)
  and matching earnings fingerprints. Keep the original v3 baseline.
  Keep the 422-key scope intact when the 429-key selection loads. Check
  the 40 incremental filing receipts, the separate frozen follow-up and
  its completed factor dates. Report prelisting events separately.
  Compare universe_errors with values within the same revision. Match the
  server conflicts.sqlite high water mark to the Mac pages and use
  `.venv/bin/python -m src.ops.financial_review_archive` on the receiver.
  Separate confirmed withdrawals, later blocks, new keys and repeated contexts.
  Keep candidate hints separate from PIT selection and
  keep items open until their source rows and downstream effects are verified.
  Keep user-authorized provisional selections open even after a successful
  replay. The [dispute notes](../../../.resources/default_data/supplement/financial/PROVISIONAL.md)
  are for human review only. Do not use them as program input.
  Follow the [PIT evidence and replay rules](../../../doc/workflows/financial_pit_review.md#取证与回放约束).
- Keep the original replay ledger intact. Inspect `financial_versions`
  period receipts and the daily actual-disclosure cursor before accepting
  `financial_history_replay`. Verify the pre-adjustment and restated values
  across their effective dates. Estimated history cannot prove a disclosure.
  The prior handoff is historical evidence only. Verify the new CNE5
  chronology, mature statistics, labels and downstream block publications.
- For holding rebuilds, distinguish live identity changes from missing dates.
  Check `verified_empty_dates` against live values and monthly recomputation,
  then verify the eligible fund universe and downstream publication.
- `src/ops/cli_recovery.py`: recovery of explicitly registered desktop CLI sessions.
- `src/ops/scheduling/`: calendar lanes, automatic research queue, admission,
  process supervision, autofix, Git updates and transactional installation.
- `src/ops/paths.py`: checkout and configuration locations. Runtime-state
  paths remain owned by the existing stores; do not derive them from module depth.
- `configs/automation/`: task registration, schedules, maintenance, hosts and
  `autofix.yaml`. Read `README.md` for operations and `AUTOFIX.md` for repair requests.

Keep UI filtering and paging in `src/api/task_monitor`. Workers use `src.ops.tasks` for snapshots, output storage, remote archives and patch progress. Read status via `src.ops.patch_ledger`, check admission and leases via `src.ops.patch_admission` and execute via `src.ops.version_patch`. Use `scheduling.run_store` for run records, `process_scope` for process identity and `run_notifications` for delivery. Use `scheduling.maintenance_activity.training_blocker` for maintenance checks. Desktop Git execution belongs in `scheduling.desktop_upgrade` and progress queries in `scheduling.desktop_status`. Manage panel processes through `src.ops.monitor_services` and `src.ops.dashboard_processes`. Do not import the UI from workers.
Use `scheduling.idle_queue` for queue identity, settings and locking. Keep dispatch in `idle_worklist`. Use `scheduling.upgrade_mail_store` for durable Git and patch notification receipts and `upgrade_notifications` for delivery. Read remote operation receipt paths from `src.ops.remote_operations.paths`. Use `src.ops.tasks.script_header` for parameter declarations without loading the runner.
Task-side handoff of closed logs lives in `src/ops/tasks/log_handoff.py`. Reuse the read-only query in `src/ops/tasks/readonly_sqlite.py` for operational evidence reads. Scheduling modules under the former monitor namespace have been removed.
Use `src.ops.scheduling` for all commands and imports. Upgrade installed
entrypoints in an idle maintenance window; historical installation snapshots
remain readable for rollback together with their matching source revision. Shared mail, logging and script locks
remain in `src/proj`; the database remains under `src/ops/tasks/database.py`.
Use `src.ops.scheduling.worklist_execution` for worklists and `src.ops.scheduling.training_resume` for maintenance continuations. Keep remote request handling and durable worklist receipts in `src.ops`.
Research tasks use `src.res.services` for CUDA checks and RL pause boundaries. Keep task decisions in `src.ops.research_services` and use `src.shared.training_pause.RLPause` for checkpoint handoff.

Use `scheduling.cuda_admission` for training and `cuda_health` for Watchdog alerts. Both use `cuda_probe`. Keep auxiliary job imports in `auxiliary_jobs`, the SQLite queue in `watchdog_notices` and delivery in `watchdog_delivery`. Publish sealed PIT journal pages through `maintenance_jobs.financial_publication` without importing replay execution. Use `annual_store` for annual portfolio generation locks and validation.

Training worklists, model schedules and RL configurations are not automation
configuration files and retain their existing locations.

## Preserve operational identities

Use the [per-process launch records](../../../doc/modules/interactive_app.md)
for version attribution. Check both scheduler and script evidence on every retry
and resume. Preserve unknown, dirty and conflicting identities through archival.

Recheck automatic update eligibility for queued retries and resumes. A build pause applies only to automatic non-production updates. See [model management](../../../runs/artifact_exchange/README.md#服务器模型管理工单).

After a training fix check the original revision, build fingerprint, fit and test receipts, retry eligibility, actual start and completion. For a completed fit with missing detailed tests, recommend pinned test-only recovery. Never reset a fit-and-test entry just to get a test. Non-production updates require a completed fit on the selected build. Check `non_production_updates.exclude_modules` as well as exact model exclusions. See the [training workflow](../../../doc/workflows/training_run.md#非生产模型的首次训练与更新).

- Daily/weekly/RCQuant lanes are independent; automatic research is single-lane
  across its full process lifecycle. Consult `channels.py` for maintenance scope.
- Ordinary Git updates do not request training exits. Ordinary Git, installation
  and blocking-autofix waits stay passive. Formal and
  manifest-verified experimental upgrades share a [one-hour admission window](../../../configs/automation/README.md#upgrade-priority).
  Respect in-flight work, keep queued identities, and preserve the fixed deadline
  across polls. Require fresh-process verification after checkout starts.
- Blocking autofix execution and maintenance admission are separately bounded;
  do not release a lease while surviving child processes still hold it.
- Managed launchers acquire the code read lock before business imports. Git
  checkout needs exclusive access and subsequent fresh-process verification.
- Successful one-shot request IDs never rerun because of a rename or config move.
  Preserve declaration fingerprints, runtime directories, service names, ledgers,
  lock paths and notification IDs when reorganizing modules.
- Use current runtime module paths. Preserve the identity of maintenance context variables and existing persisted receipts. At the v0.8.0 cutover, use the drained migration before replacing installed startup commands.

## Historical data maintenance

Business and system pauses have independent deadlines. Business pause controls
calendar and research admission, continuous maintenance, and new Baidu backup
ticks. System pause controls automatic Git, patch and Autofix admission. Retain
checkout verification and migration safety gates. Only business resume replays
calendar slots.

The fixed scheduler service discovers repair jobs in [continuous.yaml](../../../configs/automation/continuous.yaml).
Register local repairs there. Keep task IDs, stage IDs and the explicit data
revision stable across code-only changes. Follow the [maintenance runbook](../../../configs/automation/README.md#continuous-data-maintenance).

- Place checkpoints outside data writer locks. Daily, weekly and nightly work
  can cause the same process to wait. Version upgrades, version patches and
  Watchdog installation can make it exit and later resume. Ordinary Git updates
  request a bounded handoff only when continuous maintenance holds the remaining leases.
- Freeze the scope, persist per-item receipts and report durable completion with
  `maintenance_stages.stage`. Use `progress` for cumulative persisted work. Keep
  calculation versions and report identities stable when extending date ranges.
- For holding publication retries, check live identity and missing dates separately.
  Verify retained empty dates against the original block and frozen monthly slice.
  Check changed securities and values before acceptance.
  Respect the [closed December 2026 holding review](../../../configs/automation/README.md#holding-review).
  Only new failure or regression evidence warrants another investigation.
- Nightly reporting uses one result per Beijing maintenance night, including
  missed windows. Both channels attach an offline HTML report to the archived
  MIME. Retry delivery from that original MIME.
  Empty scheduled plans with no run record receive an archive-only `no work`
  notice at closure. Check the synchronized maintenance summary by Beijing date.

Use `maintenance_stages.rebuild_data_block` for DataBlock repair stages so that work items and shard counts reach the same reporter.

Use `checkpoint_item` to identify the next safe work item and `show_progress`
for validated counts after a receipt is written or verified. Task Center
shows them separately. Routine checkpoint log summaries are rate limited.

Parallel replay defaults off. Check the exact job ID and revision override in
`maintenance_replay.jobs` before assessing concurrency. Full financial v4 opts
in for four date workers, including during training. Check isolated equivalence
and host headroom before enabling additional jobs.
Verify worker checkout and financial input identities, live memory, idle
training limits and formula receipts after handoff. Parallel factor replay keeps the compute lease until all calculators have
stopped and the coordinator has handled their results. Use the existing
factor/date receipts when changing process counts or returning to serial.
Use worker activity for live diagnosis, the segmented log for alerts and
tracebacks, and the replay's journal for all PIT hits including summarized repeats.
Check new, changed, reopened and unverified warnings against the reviewed
boundaries. Activity and individual PIT snapshots do not advance the
safe-checkpoint clock. Verify an interrupted factor stays pending at handoff.
See the [parallel replay runbook](../../../configs/automation/README.md#parallel-factor-replay).

For worklists that depend on a continuous repair, put `after_maintenance` on
the consuming entry and use the stable task ID from `continuous.yaml`. Verify
the wait reason with `worklist-status` and leave the maintenance ledger to the
worker. See [idle worklist training](../../../configs/automation/README.md#idle-worklist-training).

## Version patches for local project files

When a release changes Git-ignored data, model configs, or directory layouts,
ship the migration with the version bump in `scripts/.version_patch/<version>/`.
Use ordered numbered scripts with explicit verification. Scope writes to the
affected files, back up before changing them, and handle already migrated files
and partial attempts safely. Preserve successful v0.8.0 and later patch IDs, paths, and bytes.
Retain retired 0.7.x history in the original local ledger, Git and the [v0.7 changelog](../../../doc/changelog/v0.7.md).
Put later corrections in a higher version.

Keep one-off migration, historical backfill, and version-specific helper code
with the patch under `scripts/.version_patch/<version>/`. Put Python helpers in
`support/` and load them through the shared patch runner. Keep reusable runtime
services and generic patch orchestration in `src/`. Existing released patch
imports may retain a thin compatibility entry point in `src/` to preserve
the original script bytes and success records. Keep the implementation with
the patch even in that case.

Initialize a new, empty installation at its current code version so it skips
historical migrations. Ignore empty scaffolding when checking for existing data.
Carry the original ledger with restored or imported data. If data is already
present without a registered baseline, require the operator to declare its
version with `version_patch init --baseline` before allowing business work.
Use ledger state and explicit baselines for migration decisions. File times do
not establish the data version.

Data rollback uses `rollback_control` at the outer admission boundary. Keep its durable
request and stage receipts independent of timed operator pauses. Release affected lanes
only after the bounded outputs are verified, possibly stale training checkpoints are held,
and calendar requests are preserved. See [rollback recovery](../../../configs/automation/README.md#回滚暂停与恢复).

Use `version_patch.advance_empty_ledger` for a committed version change on an initialized host with no pending patches, unfinished attempt or interface recovery. Desktop and Watchdog polling can record it during training under a shared code lease and a ledger transaction. Keep real patches under the existing exclusive leases.

Version patches are part of server code upgrades, including manual pulls. Use
the shared maintenance and code leases. Allow business work, including daily
updates, while a clean migration is pending. Report the reason when a manual
script waits. Hold new work during execution and after an incomplete or failed
patch version until verification succeeds. Keep the failure record and backups, notify by email,
and require operator retry after a failure or interruption. Use the existing
Autofix request workflow for one-off operational repairs. Follow the
[version patch guide](../../../scripts/.version_patch/README.md) for the
script interface and runbook.

## Installation and publication

Keep Watchdog focused on process supervision, admission, durable scheduling
protocols and installed resources. Apply ordinary reporting, mail, model and
worklist changes in the script or worker's business code. Follow the
[mail delivery policy](../../../configs/automation/README.md#邮件归档与实际发送).
Keep MIME, original attachments, sync and stable IDs when suppressing SMTP.
Check actual failure evidence and explicit recipients before archiving only.
Never record an archive-only task result as SMTP acceptance.
A missing installed bootstrap or policy needs a verified
installer repair.

Before changing Watchdog, name the affected host artifact or cross-process
contract. Review the service command and resources, locks and inherited FDs,
queue and ledger fields, exit evidence and resume tickets where relevant.
Cover old/new processes and in-flight requests when changing a contract.
Use effective tasks, supervision settings and installed host targets to determine
installation drift. Git email and periodic checks must use the same decision.
Source-only edits take effect on the next process start.
Keep compatible worker contract versions stable in `configs/automation/process_contracts.json`.
Change the affected version when breaking compatibility and provide a migration
for in-flight requests and persisted state. Managed Git upgrades check the two
pinned revisions before switching files.

For the v0.8.0 contract transition from v0.7.34, use the [drained migration procedure](../../../configs/automation/README.md#从-v0733-迁移到远程科研契约). Run preflight with old timers enabled, then drain and switch using the pinned migration. Preserve the maintenance checkpoint databases and frozen scope. Review the read-only calendar reconciliation before explicitly resuming system updates and business. The cutover hold outlives the timed pause. Operators handle missed triggers individually.

Use the shared installation diff in `install_state.py` for preview, application
and post-apply verification. Report required actions and whether the affected
lanes need to drain. Approved Python-only parameters publish an immutable
configuration generation with the prior/new values and Git HEAD. Preserve
queued execution policy and retry deadlines. Use the existing narrowly scoped
authorization for timers and verify copies, service files and timer state
before reporting success.

`force` previews managed scopes and stops only approved identities, with bounded
TERM/KILL escalation. Never kill unknown/manual tasks or remove lock files.
Independent `installation_stops` records must survive stale worker writes and
suppress recovery, including derived queued attempts. An interrupted transaction
fails closed; passive waiting never does. Manual Git pulls remain operator-managed
and do not authorize the automatic updater to bypass code leases.

## Validate and deploy

The local [worklist analysis observer](../../../doc/workflows/training_run.md#整组完成分析)
uses a separate Orca precheck. `scan` reconciles local private origins without
dispatch. Test delivery in isolated state with a fake transport. A closed verified
chat keeps its exact session ID for wake-up via agent send. Only `none` routes to
a new local chat. Never guess a title, overwrite an ambiguous origin or retry
under a fresh request. Keep Watchdog and training unchanged.

Run relevant tests in `tests/automation`; for monitor interactions also run
`tests/task_monitor`. Migration coverage is in `test_migration.py`.
Tests use temporary ledgers and mocked notifications, never real production IDs.
Linux isolation/service tests are opt-in; macOS passes do not verify systemd/Bubblewrap.

For an operator-requested Git clear pull followed by deferred installation, use
`bash runs/install_schedules.sh upgrade`. Manual Git Pull and Project Upgrade (including SSH) pull during active business tasks without task admission or a code lease. Project Upgrade serializes with the Git worker while pulling and checking Watchdog installation drift. Check drift immediately after pulling, including on an unchanged HEAD. When installation is needed, show the concise diff and renew interactive sudo authentication without a yes/no prompt, then register deferred installation. The foreground exits after checking drift or registering installation. The Git maintenance worker owns version patches, including empty-ledger advancement, and the installer worker owns installation admission. Do not wait for maintenance locks, patches or installation in the foreground. Preserve this behavior in regression tests and operator documentation. See the [server upgrade runbook](../../../configs/automation/README.md#一条命令升级服务器) for SSH and version patch timing.

For [installation-only approval](../../../configs/automation/README.md#仅授权远程-watchdog-安装), keep the registered Mac's warning action pinned to the checked server revision and difference digest. Use a standalone Terminal.app SSH session with interactive sudo. Never route keyboard input through the project or trigger a Git pull from this action. Keep the launch, registration and verified completion distinct and test with simulated credentials and processes.

Use `bash runs/install_schedules.sh plan --host <host> --diff`, then the authorized
`apply` and `status` workflow. The Git maintenance worker publishes only designated online parameters
when they are the entire difference. Use explicit installation for bootstrap
changes. Do not initialize a missing
production ledger as a repair shortcut. Keep rollback and old snapshot validation.

Source and operator documentation
remain authoritative for current options rather than duplicating their schemas here.

## Research artifact delivery

When adding or changing research result outputs, use
[learndl-artifact-exchange](../learndl-artifact-exchange/SKILL.md) for batch identity,
completed snapshots, Syncthing publication and experiment-panel archival.
