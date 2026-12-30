---
name: learndl-artifact-exchange
description: >-
  Integrate Syncthing artifact delivery when creating or changing learndl research
  scripts, model training or analysis outputs; troubleshoot publication, local
  archival and experiment-panel sources. Excludes autofix sandbox changes.
---

# Research artifacts and local archival

Follow the [project logging convention](../learndl-base-modules/SKILL.md#project-logging-convention):
use `Logger.stdout` or an existing Logger for script status and diagnostics, never
direct `print`. Preserve machine-readable CLI results and lightweight bootstrap imports.

Use `src.res.services.output_saved(path, result)` for production saves and `batch_outputs()` for nested groups. Pass through the original boolean or Future. Use `output_saved(path, result, resumed=True)` only for an account continuation that preserves historical rows. Omit `resumed` for ordinary saves and for rebuilds. Reserve `src.ops.artifact_exchange.production_sync` for explicit inventory and reconciliation. Use `services()` for research bundles. Keep RL bundle validation in `src.res.experimental.rl.bundle` and transport and receipts in `src.ops.artifact_exchange.rl`.

Resolve roles and limits with `src.shared.artifact_config.Config`. Reuse `src.proj.util.web.mail_notifications` for message retention and receipts, and `src.ops.artifact_exchange.mail_spool` for delivery. Task archive workers use `src.ops.tasks.remote_archive` directly.

Read [operator and API examples](../../../runs/artifact_exchange/README.md) before adding a producer.
Use `src/ops/artifact_exchange/core.py` for publication, `manifest.py` for member checks and `receiver.py` for receipt and recovery. Configuration lives in `src.shared.artifact_config`. Panel discovery uses `src/api/learndl_monitor/experiment_sources.py` and instance actions use `instances.py`.

Use `src.ops.tasks.model_update_history` for model update mail classification. Reuse the task index within a single listing request. Keep archived messages and notifications intact.

## Producer contract

- Choose a stable research `category`, an explicit `experiment` identity, and a unique `run_id`.
  Model training uses the full model name, not just architecture or a filename.
- Register pure analysis directories with `ArtifactSpec`. With no `members`, all ordinary
  files are copied, regardless of extension. Use `destination` only for a batch-relative directory.
  Never register a whole model root, raw dataset, checkpoint tree or weight-containing bundle.
- A batch groups all roles of one category/experiment/run. Reports go into `results/`,
  TensorBoard into `tensorboard/*.zip`, SQLite backup snapshots into `optuna/*.zip`.
  Custom research categories are supported; do not make reports/tensorboard/optuna top-level types.
- Use an existing `AutoRunTask.register_artifact(spec)` for normal task completion; use
  `research.publish_safe(...)` for independent scripts and completed failure diagnostics.
  Flush asynchronous saves and close writers before publication. Never infer completion from file age.
- Model trainers already use `research.model_run` inside their lifecycle lock. Extend that
  collector rather than publishing again from each report callback. It freezes the complete
  model `rslt()` directory and captured Optuna/TensorBoard artifacts while the model lock is held.
  Inside AutoRunTask, these are prepared private snapshots, not yet shared packages.
- AutoRunTask publishes all prepared/registered batches before HTML/Markdown catchers close,
  logs per-package outcomes through its logger, then sends mail. Internal research mail must
  use `research.defer_mail` and select attachments only after publication; do not send early.
  Standalone scripts without a task retain immediate delivery. Never defer source copying
  when a later model invocation may overwrite the same directory.
- Preserve original research errors and SMTP behavior when delivery fails. Successful package
  handoff removes only the associated analysis attachments, retaining logs/execution reports.
  Do not rewrite historical mail queues. In autofix contexts skip external delivery entirely.

## Receiver and source contract

Syncthing shares `$HOME/workspace/Syncthing`; this feature consumes only completed packages
under its `artifact_exchange/` child. Ordinary files placed there are not ready notifications:
manual materials must also use the publish CLI. Keep state and temporary files outside the share.

Write local research and operational output under `results/custom/<purpose>/` on all machines.
Use `PATH.rslt_custom` or `src.proj.env.path.custom_results(project_root)` for project results.
Preserve the dedicated test, trade, factor and gp roots.
Archive ordinary batches under `results/external/<category>/<source_host>/<experiment>/<batch>/`.
Publish model_training via `artifact_exchange/models/<experiment>/`; logical categories in manifests
remain stable. The receiver merges model updates into `external/models/<source_host>/<experiment>/<build>/`
and indexes them in `build.json`. Cumulative phase logs are `logs/train.md` and `logs/test.md`. Use the configured
stable source_host, not a fresh Wi-Fi-dependent hostname. Server originals remain; only a checked,
committed package with durable receipt is removed. Existing protocol v1 packets and legacy panel
ZIPs remain supported. Do not move historical directories when adding a new research producer.

Use the [incremental delivery contract](../../../runs/artifact_exchange/README.md#各类传递与增量恢复)
for mutable members. Keep logical sizes and SHA-256 digests in the manifest.
The sender checks the receiver acknowledgement and the private base. Mark only
real account continuations as resumed. Full rebuilds transfer complete accounts.
Always verify reconstructed bytes before installation or build merge. On a missing
base, retain the packet and request the exact frozen members through the existing
retry path. Never wait for Syncthing to drain before reporting a local handoff.

For production contention, use the saved file versions to match the failed
attempt, resumed package and receiving receipt. See the
[production handoff runbook](../../../runs/artifact_exchange/README.md#生产权重预测和组合).

The experiment panel advertises only TensorBoard/Optuna payloads identified by committed
source.json manifests or model build indexes; a report ZIP is not an experiment. Reuse the importer and shared capacity limits.

Use `src.ops.model_management` for tickets and archive operations and `src.ops.artifact_exchange.factor_sequence` for FactorSeq delivery and mail recovery. Keep server pause markers private. After a signed permanent deletion receipt, retain the host and fingerprint deletion record so delayed packages cannot recreate the copy. See [model management](../../../runs/artifact_exchange/README.md#服务器模型管理工单).

Model builds also deliver the five declared `metadata/` files. Keep per-run HTML in `logs/html/`, and preserve the receiver-owned root `build.json`, file sequence numbers and build fingerprint when changing layout. See the [model layout and migration](../../../doc/workflows/training_run.md#model-directories-since-v0723).

## Verification

Test a mixed-role round trip, source retention, shared-package removal, two hosts with the same
experiment, disabled/autofix behavior and publication failure. For panel changes verify both old
and new ZIP discovery/import. Use temporary paths and mocked notifications, never send test email.

Publish compact `results/metrics/` files as ordinary model-build reports. Historical backfills use the original build fingerprint. Keep full `snapshot/metrics_full/` files on the source and keep TensorBoard and Optuna in their existing result paths.
