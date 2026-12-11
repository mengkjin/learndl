# Version patches for local project files

Use a version patch when a release changes the format or layout of local files such as
`models/` and `data/`. Commit the patch and the new `src/__version__.py` together.
The existing Autofix queue is for individual operational repair requests.

Every release starting with v0.7.11 requires an entry in the root
[CHANGELOG.md](../../CHANGELOG.md). Record the effects of each migration and
any deployment or verification steps operators need.

On each server, publish the updated scheduler and bootstrap with
`bash runs/install_schedules.sh plan --host <host> --diff` and the corresponding
`apply --host <host>` in an idle maintenance window. The Git maintenance timer
applies version patches after checkout verification or detects manual pulls on
its next tick. It checks for version patches even if Git fetching is disabled.
Automatic research, Autofix, and daily, weekly and RCQuant updates share the
same code lock. Each worker takes a read lock and checks the patch ledger before
starting a script, including when invoked by an older launcher. A patch needs
exclusive access. With a registered baseline and an intact checkout, a pending
version upgrade allows daily updates and other scripts to start using the current
data. Maintenance retries when those scripts release their leases. A manual
script reports the pending version range on stderr. If it must wait for
maintenance, it reports the reason immediately and again when the reason changes.
An active patch, an incomplete patch version, a failed attempt or an unreadable
ledger still holds new work. Calendar timers can register their slots during
maintenance. Workers resume with the existing queue, overlap and expiry rules.
Watchdog can finalize earlier runs between patch attempts.
Use an idle window for manual Git operations and stop external processes that
write the same files before updating.

For the v0.7.24 follow-up to the database rename, see the
[raw cache migration and retry conditions](../../doc/modules/data_pipeline.md#raw-cache-migration-in-v0724).

## Patch contract

Use `<version>/<number>_<name>.py`, for example `0.7.2/001_rename_config.py`.
Versions are numeric `major.minor.patch`. Numbers have at least three digits and
are unique per version. The operator ID for the example is `0.7.2/001`.
Keep successfully released patches at their original paths with their original
bytes. Use a higher version for repairs to migrations that have already succeeded.
The worker reads committed Python files and checks them against the checkout.

Each script defines `apply(ctx)` and `verify(ctx)`. The context has
`root`, `source_version` (last fully applied patch version), `target_version`
(the patch's version), `log_path`, and `backup_dir`. `verify` must return
`True` to record success. The patch gets a new backup directory and log for every
attempt. Include the usual script metadata header. The migration runner owns
locking, logging, and failure mail for these callbacks. Use the project logger
for diagnostics. Avoid logging secrets.
Keep code used only for one release beside its patches. Use
`<version>/support/<name>.py` for helpers shared with a preflight command or
migration test. The runner checks these helpers against the committed checkout
without treating them as patch entrypoints. Run subprocesses synchronously in
the patch process group. Detached processes are outside the migration contract.

Use atomic replacement for small config files. For directory moves on the same
filesystem, validate both paths and use rename instead of copying a large
dataset. Decide explicitly how already migrated files, missing files, and
conflicts should behave. Keep enough backup information to recover after a
partial run.

A version directory may contain `timeouts.json`, for example
`{"001_rename_config.py": 120}`. Values are positive integer seconds. The default
is 1,800 seconds per patch.

Illustrative patch for a single JSON model config. The actual scope and key names
should be chosen for the release.

```python
# coding: utf-8
# author: Release maintainer
# date: 2026-11-19
# description: Rename a model configuration key
# content: Back up the local model config and migrate old_key to new_key.
# email: False
# mode: os

import json
import os
import stat
import tempfile


def apply(ctx):
    path = ctx.root / 'models' / 'example' / 'config.json'
    if not path.exists():
        return  # This host has no copy of this model.
    original = path.read_bytes()
    config = json.loads(original)
    if 'old_key' in config and 'new_key' in config:
        raise ValueError(f'Conflicting keys in {path}')
    if 'old_key' not in config:
        return  # Already migrated, or verification will report a missing new_key.
    (ctx.backup_dir / 'config.json').write_bytes(original)
    config['new_key'] = config.pop('old_key')
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as stream:
        temporary = stream.name
        try:
            os.fchmod(stream.fileno(), stat.S_IMODE(path.stat().st_mode))
            json.dump(config, stream, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


def verify(ctx):
    path = ctx.root / 'models' / 'example' / 'config.json'
    if not path.exists():
        return True
    config = json.loads(path.read_bytes())
    return 'new_key' in config and 'old_key' not in config
```

## Operation and recovery

Run from the project checkout with the project's Python environment.

Monitor administrators can queue an upgrade from the local warning bar.
Pages on the same host share the request. The console processes it on a
desktop without installed scheduling, and the installed Git maintenance worker
processes it on the platform server when the execution leases are available.
On other hosts with installed scheduling, review the patch in the local
terminal using the commands below. Confirm a fresh preview if the checkout
or the execution worker changes while the request is waiting. For a failed patch, fix
the reported cause and confirm **Retry patch** in the warning details.
In Project Console → Task Center → Running, select the host to see the latest
16 KiB of the active attempt’s output and its sample time. Remote logs arrive
with the Syncthing patch heartbeat. For the complete log, run `tail -f` on the
attempt’s `log_path` on that host. New patches should log their scope, stage and
verification outcome, plus periodic processed counts during long stages.

On an initialized host, the desktop Monitor worker and the Watchdog Git worker
automatically advance the applied version when the committed checkout contains
no pending migrations. Business tasks can keep their shared leases throughout.
A pending patch, unfinished attempt or interface recovery uses normal maintenance.
Server CLI Project Upgrade leaves patch processing to the Watchdog Git worker
and proceeds directly to the installation check. See the [server upgrade runbook](../../configs/automation/README.md#一条命令升级服务器).

Scheduling and Watchdog installation has its own warning and preview.
Run the displayed `plan --diff` and `defer` commands on the target server
to review and authorize the installation in the terminal.

- `python -m src.automation.version_patch status` shows versions, pending
  patches, and attempt history. `plan` shows pending work.
- `python -m src.automation.version_patch apply` runs pending patches under the
  same locks as the timer. `apply` and `retry` report the current patch, log path,
  and verification result as the run progresses. Progress goes to stderr so
  stdout remains a single JSON result. Each fully verified batch with at least
  one patch records a single summary email for watchdog delivery, listing the
  applied patches and resulting data version. On a fresh installation, the first maintenance tick
  or `apply` registers the current code version and skips older patches. Empty
  directory scaffolding and the checkout's `results/README.md` do not count as
  existing data.
- Restore the original version ledger and its backups alongside imported data.
  Before installing or starting tasks on a host with imported files and no
  ledger, run `python -m src.automation.version_patch init --baseline <data-version>`
  with the actual version of the files. The system blocks until this is set.
  The check includes data, models, results, local Optuna and TensorBoard files,
  and task mail artifacts. File timestamps are not used to infer the version.
- A failed attempt reports the underlying exception, affected paths when
  available, and the next retry command. `status` exposes failure details and
  the notice's delivery state. The watchdog retries SMTP independently. Inspect
  `patch.log`, `failure.json`, and the `backup/` directory alongside it. For
  `0.7.2/001`, the first blocked move in `backup/experiment-results.json` names
  the source and destination. `lsof` diagnostics identify open files and their
  processes, and separately report missing tools, timeouts, and probe errors.
  Desktop portal or GVFS mount warnings outside the selected tree do not
  block the move when the probe otherwise reports no holders.
- After fixing the cause, run
  `python -m src.automation.version_patch retry 0.7.2/001` using the reported
  patch ID. The same command resumes an interrupted attempt.
- Retry can use corrected committed code on a clean fast-forward descendant
  of an already verified checkout, as long as the failed patch ID and the
  successful patches are preserved. Task admission resumes after the next
  Git maintenance verification if a checkout was still pending.
- With automatic Git updates enabled, a recorded patch failure still allows
  the Git worker to fetch a repair into its tracking ref before acquiring the
  write leases. Checkout still requires a clean, fast-forwardable worktree
  and exclusive access. The worker automatically retries the first unfinished
  patch once on each newly verified descendant commit. Set
  `watchdog.jobs.git_auto_update.retry_failed_patch_on_update: false` to require
  explicit retries. To retry the same commit after an operational fix, run the
  reported `version_patch retry` command.
- A foreground script can wait during a patch attempt without holding the
  maintenance gate or the code lease. A failed or interrupted patch ends
  the launch with `Script not started`, the patch log, and exit code `75`
  for direct command-line runs. Start it again after verification succeeds.
  Scheduled runs stay queued.
- Restore a missing or damaged ledger from backup before resuming. Keep the
  ledger with the host data when recovering a server.
  A code downgrade below the data version requires an operator-managed restore.

### Interface maintenance

Manual runs and the automatic maintenance worker share the code and maintenance
locks. Keep the watchdog available for failure notices and CLI recovery.

The CLI Hub, main console, panels and experiment dashboards stay running during
manual and automatic patches, including after a failure and during retry. New
business work still waits while a patch runs or a failed migration awaits
verification. If an individual patch detects an open file, its diagnostic
identifies the conflict for the operator.

Hosts with an interface recovery journal from an older runner can still restore
previously stopped services. The automatic Git maintenance worker retries a
`ready` journal under the maintenance and code leases. Use
`python -m src.automation.version_patch restore-services` for a manual attempt.

### Migration checks for upgrades through 0.7.9

- **0.7.2/001** verifies TensorBoard moves against file hashes, then moves or
  copies experiments. Optuna uses SQLite backup and retains the original
  database and its sidecars. Identical copies can survive a retry. Conflicting
  contents require inspection before retry.
- **0.7.2/002** fixes the original seven-day mail window and reuses durable
  artifact delivery identifiers. Confirm the publisher configuration and
  inspect `recent-mail.json` for missing or unverifiable packages.
- **0.7.3/001** moves factor residual intermediates to model snapshots.
  Already moved source directories disappear from the next discovery.
  Two existing copies are preserved for inspection. Both released entry
  point fingerprints are accepted after the open-file probe update.
- **0.7.4/001** uses a persistent move journal and per-tree fingerprints to
  resume after renames. Check destination conflicts and preserve the journal
  when investigating a partially applied layout migration.
- **0.7.5/001** renames the synchronized model archive and retargets saved
  references. A populated old and new archive requires inspecting both trees.
- **0.7.6/001** builds model properties and verifies published or durably
  prepared historical metadata. It keeps a source inventory and delivery
  journal for retry. Ambiguous historical identities are reported.
- **0.7.7/001** backs up saved YAML before renaming the status callback.
  The runner accepts successful attempts for the two known released
  fingerprints of this exact entry point.
- **0.7.7/002** consolidates legacy model batches into build indexes, remaps
  references, and keeps original batches in the attempt's backup directory.
  Inspect content verification and publication errors before resuming.

- **0.7.9/001** removes securities outside every known listing interval from
  daily all/top universe snapshots. Only changed files are backed up and replaced.
  The patch keeps surviving rows in order and does not refill rankings.

### Turnover snapshot repair in 0.7.13

`0.7.13/001` checks the local `turn_1m.20260622.feather`. For the known
legacy schema it removes the redundant `level_0` column after checking that at least one
label is `turn_fr` and every other row either carries that label or has both
a missing label and a missing signal (padding from the legacy universe reindex). The attempt backup contains the original Feather
under `turn_1m/`. Verification compares every remaining value and its dtype
with that backup. A missing local snapshot or an already valid file needs no
rewrite. Unexpected layouts fail the patch.

If `0.7.11/002` is pending or failed, its rebuild runs the same source repair
first. The original snapshot then lives in the rebuild attempt's backup.
Other dates with unexpected columns or nonnumeric signals still fail normalized
reads and require investigation.

### Data repairs in 0.7.11

- **0.7.11/001** replays the configured tracking and backtest portfolios that
  use `df_scores_v0`, `df_scores_v2`, or `df_scores_v3` from their first saved
  rebalance on or after 2026-01-01. This covers the Dongfang cutoff and uses the
  corrected Huayuan fallback and portfolio freshness rules. The earlier holdings
  seed the replay and stay in place. The platform server rebuilds the holdings,
  accounts, analysis reports and existing daily CSV entries for the affected
  tracking portfolios. Original files and output checksums are in the attempt
  backup. Receiver hosts get verified replacements through the production
  artifact channel.
- **0.7.11/002** rebuilds the 18 stock-factor categories from stored factor
  data. Fit dumps resume after their last usable date, starting no later than
  the first trading day after 2026-04-10. Predict dumps are rebuilt for the
  current prediction window. Each written dump is checked for usable values
  on its latest stored source date. The attempt backup includes the original
  dumps and `factor-datablocks.json` with the verified dates. On macOS, absent
  caches and mmap caches whose last indexed date is on or before 2026-04-10
  are skipped without reading factor sources.

If `0.7.11/002` stops at `liquidity/fit` with a string arithmetic error,
preserve the first attempt's backup. From the affected checkout, this read-only
inspection prints the first example of each extra column, text signal or
unparseable signal per factor in the failed window:

```bash
.venv/bin/python - <<'PY'
import pandas as pd
from src.res.factor.calculator import FactorCalculator

for calc in FactorCalculator.iter(category1='liquidity'):
    seen = set()
    name = calc.factor_name
    for date in calc.stored_dates(20260413, 20261124):
        data = calc.Load(date)
        for col in data.columns.difference(['date', 'secid']):
            series = data[col].dropna()
            if series.empty or (col == name and pd.api.types.is_numeric_dtype(series)):
                continue
            issue = 'extra column'
            if col == name:
                invalid = series[pd.to_numeric(series, errors='coerce').isna()]
                issue = 'numeric text' if invalid.empty else 'invalid value'
                if not invalid.empty:
                    series = invalid
            signature = (col, issue, str(series.dtype))
            if signature not in seen:
                print(name, date, *signature, repr(series.iloc[0]))
                seen.add(signature)
PY
```

After the corrected commit is verified on the server, check
`python -m src.automation.version_patch status`. If the installed Git worker
does not retry automatically and the patch is still failed, use
`python -m src.automation.version_patch retry 0.7.11/002`. Confirm verification
and business admission in `status`. The successful attempt writes
`factor-datablocks.json` in its own backup directory.

Hosts upgraded from the previous name keep using their existing
`PATH.runtime/version_autofix/` directory. The new CLI reads the same history
and backups in place. Use the new CLI and catalog path for new work.

### Model layout in 0.7.23

For a read-only file-by-file preview run
`PYTHONPATH=. .venv/bin/python scripts/.version_patch/0.7.23/support/model_layout.py`.
Upgrade receivers first so they accept the new metadata paths. In an idle window on
each host run `.venv/bin/python -m src.automation.version_patch plan`, then
`.venv/bin/python -m src.automation.version_patch apply`. Restart long-running
model and Monitor processes with the new code. The patch inventories local model
families, short tests, archived builds (including preview-only copies), and configured
external active/archived builds. Existing weights and test caches stay in place.

Each attempt records `backup/plan-location.json`. It points to the original
`model-layout.json` listing old and new relative paths, hashes, missing manifests, and unclassified
result HTML retained in place. Backup subdirectories keyed by the SHA-256 of the
absolute build path contain original moved files. The `references/` backup holds changed
Monitor or exchange records. Each affected external
`build.json` is saved before replacement. Keep this directory until verification and operator review finish.
For a conflict, compare the named files before retrying. After interruption use
`version_patch retry 0.7.23/001` so the runner reuses the recorded inventory
and checksums. Model deliveries wait for verification and can then be retried.

### Training metrics in 0.7.28

`0.7.28/001` reads the epoch tables and counts the train and validation batch
rows for each attempt, redo, phase and epoch. It writes `results/metrics/model.*.xlsx`
for existing source models and archived copies, and moves complete workbooks
from `snapshot/metrics/` to `snapshot/metrics_full/`. The patch records SHA-256 checksums for both the full
workbook and its generated summary. A retry reuses a summary when both match.
It rebuilds missing, stale or corrupt summaries from the full workbook and
validates summary-only archived previews before delivery. If both directories contain different workbooks at
the same name, the patch reports the conflict and retains both files.
Allow a maintenance window for scanning large historical workbooks. The patch
runner allows up to four hours per attempt.

Enable the usual publisher and receiver for delivery. Each package uses the
source model's build identity and contains only compact workbooks. Check the
attempt's `backup/training-metrics.json` for delivery status. If Syncthing is
unavailable, a verified package stays in the publisher outbox for normal retry.
In Project Console, open the matching build and look under Results for the
metrics workbooks. An external build with a legacy workbook on disk can be
backfilled locally. Other external builds receive their summaries from the
publisher. Update the receiver before processing backfill packets. The receiver
records file versions and delivery receipts while preserving the build's last
training status, timestamp and run history.

#### Model manifest compaction

The patch compacts source manifests under each model's lifecycle lock and
external manifests under the receiver lock, including archived builds.
Before replacing a file it saves the original at
`backup/model-manifests/**/*.json.gz` and records the original logical checksum
and backup path in the exchange state's `migrations/0.7.28-001/manifests/`.
Retries reuse that evidence across attempt directories. The attempt report
`backup/compacted-model-manifests.json` lists the backup and byte counts for
each checked manifest.

For external builds, the patch checks the indexed file before compaction, saves
the original `build.json`, then updates the member's SHA-256 and size. A pending
marker protects the interval between replacing the manifest and committing its
index. Retry the patch to finish an interrupted replacement. Build identity,
file sequence, training history and the logical approval checksum are preserved.

### Daily model historical retest in 0.7.28/002

On the production server the patch freezes the registered daily model list and
market cutoff, then runs test-only evaluation from empty prediction and analysis
snapshots using the saved configurations and weights. Standalone factor tests
are a separate daily list. Prior test snapshots and reports remain in
`models/.version-patch-0.7.28-002/<type>/<model>/original/`. Installation and
retries use per-model checksum plans. The next daily resume builds its coverage
receipt from the new results. Receiver machines record a no-op.

For the failed server replay of the three frozen GRU models, run
`PYTHONPATH=. .venv/bin/python scripts/.version_patch/0.7.28/support/retire_portfolios.py`
before retrying `0.7.28/002`. It moves the disabled screen and reinforce
snapshot directories to `models/.version-patch-0.7.28-002/retired-portfolios/`
under the maintenance and lifecycle locks, with per-file SHA-256 receipts.
The retest uses the configured analysis tasks and retains its original checks
for the remaining portfolios, predictions and reports.


### Model report bundles in 0.7.28/003

Model evaluation writes `results/basic_test.tar` and
`results/detailed_alpha_data.tar` with one Feather member per worksheet. Patch
003 converts the matching XLSX files in active and archived model directories
and in locally received builds. It runs up to four independent workbook
conversions at a time, updates the receiver's build indexes, and preserves
existing build fingerprints and report sequence numbers. The checked original
workbooks and retry plan live in `model_report_feather/` beside the version-patch
ledger. Completed files are verified before their old paths are removed.
A receiver with an in-progress model delivery must finish that delivery before
conversion. This patch also applies on hosts that already completed 001 and 002.

The historical retest patches retain their original workbook contract while
they run. Patch 003 converts those results in the same upgrade. Model Preview
opens the output bundles with the existing worksheet selector. Training metric
workbooks and exports generated from an interactive comparison retain their
existing file formats.

### Retested report reconciliation in 0.7.28/004

On the server, patch 004 checks the workbook hashes in the 002 retest plans
against the backups from 003. If 003 found a TAR alongside a verified retest
workbook, 004 installs a TAR generated from that workbook under the model lock.
It retains the previous TAR at
`models/.version-patch-0.7.28-002/<type>/<model>/reports/<report-stem>/original.tar`.
The attempt receipt records the installed checksum. If the live report has
changed independently, inspect it and the backups before retrying. Receivers
record an empty receipt. Servers that have already completed 003 can run 004
without repeating the historical test.

## Annual portfolio inputs in 0.7.30/001

The patch uses the local daily data to build annual portfolio inputs from
2017 onward. It logs progress per year, verifies every published partition,
then removes `PATH.interim / 'training_analysis_snapshot'`. Existing model
files, weights, test receipts and audit archives are outside the migration
scope. A failed build preserves the old cache. If cleanup is interrupted,
retry verifies the newly published files before continuing cleanup. A host
without daily data and without the retired cache can apply the patch without
building files. Daily update then creates files as data becomes available.
See the [annual input runbook](../../src/res/factor/fmp/annual_inputs.md).
