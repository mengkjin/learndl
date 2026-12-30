# Version patches for local project files

Use a version patch when a release changes the format or layout of local files such as
`models/` and `data/`. Commit the patch and the new `src/__version__.py` together.
The existing Autofix queue is for individual operational repair requests.

Use `src.ops.patch_ledger` for read-only discovery and status queries.
`src.ops.tasks.patch_progress` publishes `version-patch.json` during maintenance.
Use `src.ops.patch_admission` for admission checks and shared or exclusive code leases.
Keep execution and ledger updates in `src.ops.version_patch`. Existing patch imports remain valid.
The 0.8.20 recovery entry imports `training_blocker` through `git_update`.
New callers import it from `src.ops.scheduling.maintenance_activity`.
The monitor reads progress without starting the patch runner.
`src.ops.scheduling.upgrade_mail_store` hands completed batches to the existing
outbox before marking them queued. `upgrade_notifications` handles failure notices
and delivery. Keep the original batch and attempt IDs on retry.

Every release starting with v0.7.11 requires an entry in the root
[CHANGELOG.md](../../CHANGELOG.md). Record the effects of each migration and
any deployment or verification steps operators need. The root file indexes
earlier series, including [v0.7.x](../../doc/changelog/v0.7.md). Follow the
[release history rules](../../doc/README.md#版本日志) when changing series.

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

Before the first v0.8.0 upgrade, the operator confirms all applicable 0.7.x patches
on every existing installation using the old release. v0.8.0 retains the original
execution ledger and reads those attempts without replaying them. The 0.7.x scripts
and runbooks are available in Git history, with version changes in the CHANGELOG.
Starting with v0.8.0, the runner continues to check the path and digest of each
successfully executed script in the supported patch catalog. See the
[cutover runbook](../../configs/automation/README.md#从-v0733-迁移到远程科研契约).

## Patch contract

Use `<version>/<number>_<name>.py`, for example `0.8.1/001_rename_config.py`.
Versions are numeric `major.minor.patch`. Numbers have at least three digits and
are unique per version. The operator ID for the example is `0.8.1/001`.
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

- `python -m src.ops.version_patch status` shows versions, pending
  patches, and attempt history. `plan` shows pending work.
- `python -m src.ops.version_patch apply` runs pending patches under the
  same locks as the timer. `apply` and `retry` report the current patch, log path,
  and verification result as the run progresses. Progress goes to stderr so
  stdout remains a single JSON result. Each fully verified batch with at least
  one patch records a single archive-only summary listing the applied patches
  and resulting data version. Failures still trigger email. On a fresh installation, the first maintenance tick
  or `apply` registers the current code version and skips older patches. Empty
  directory scaffolding and the checkout's `results/README.md` do not count as
  existing data.
- Restore the original version ledger and its backups alongside imported data.
  Before installing or starting tasks on a host with imported files and no
  ledger, run `python -m src.ops.version_patch init --baseline <data-version>`
  with the actual version of the files. The system blocks until this is set.
  The check includes data, models, results, local Optuna and TensorBoard files,
  and task mail artifacts. File timestamps are not used to infer the version.
- A failed attempt reports the underlying exception, affected paths when
  available, and the next retry command. `status` exposes failure details and
  the notice's delivery state. The watchdog retries SMTP independently. Inspect
  `patch.log`, `failure.json`, and the `backup/` directory alongside it.
- After fixing the cause, run
  `python -m src.ops.version_patch retry <patch-id>` using the reported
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
`python -m src.ops.version_patch restore-services` for a manual attempt.

## v0.8.20 business table migration

Patch `0.8.20/001` scans each host's configured data root. The plan includes
active database and export tables, retired provider tables, reviewed hidden
features, standalone DataBlock Feather dumps and factor account Tar tables.
Feather, IPC and Parquet are read as raw Arrow data. The patch promotes named
keys, removes confirmed import ordinals, and handles the CNE5 covariance row
labels and old trading portfolio ordinals. It preserves row order, raw security
identifiers, data types, null masks and values. Already compliant tables keep
their original files. Financial version evidence, checksum-bound active minute
files, linked evidence, frozen snapshots and unclassified archives are
protected. Retired tables are inventoried without enabling any retired source.

For a read-only estimate before admission, scan into a private directory outside
the configured data root. The output is independent of the version ledger.

```bash
.venv/bin/python -c 'from pathlib import Path; from src.ops.version_patch import load_patch_support; from src.proj.env import PATH; import sys; load_patch_support("0.8.20", "flat_tables").scan(PATH.data, Path(sys.argv[1]).resolve())' '<preflight-report-directory>'
```

Allow a maintenance window sized for the local inventory and storage
throughput. The patch timeout is 24 hours. Plan for a full copy of candidate
originals, the recovery inventory and staged files. The preflight logs
candidate count and original bytes, and checks capacity before publishing.
Managed readers and writers follow the existing upgrade leases. Stop any
external writers that bypass those leases before the patch starts.

During the run, Task Center shows inventory, publication and verification
progress from `patch.log`. Each attempt records `storage-summary.json` and
`storage-exceptions.csv` under its `backup/` directory. The portable report
lists protected and unresolved paths with reasons. It includes the
`cfev`, `cfev_rank3y` and `cfev_stability` partitions of 2024-01-04 when
present and missing `secid`. These files require independent key evidence.
Other hosts can have different exceptions. Keep the inventory database and
all attempt directories with the host's existing version ledger.

A prepared receipt records both original and replacement digests before
publication. The patch retries by reusing recorded originals and checking
both hashes. After an interruption or failed attempt, resolve the reported
cause and run `python -m src.ops.version_patch retry 0.8.20/001`. Each retry
can have its own `backup/originals/` files. The journal's `backup` field
identifies the actual copy for each migrated path.

Recover an individual file from the checkout with the project Python.
The command acquires the existing exclusive maintenance and code leases,
checks the live and backup digests, then restores the original and records the
recovery. Supply a data-root relative path from the report.

```bash
.venv/bin/python -c 'from src.ops.version_patch import load_patch_support; import sys; load_patch_support("0.8.20", "flat_tables").recover(sys.argv[1])' 'Export/stock_factor/<factor>/<year>/<factor>.<date>.feather'
```

Keep the compatible reader during recovery. A code downgrade requires
coordinated restoration of the version ledger and any other affected artifacts.
