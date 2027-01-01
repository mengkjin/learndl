# Training Run Workflow

1. Check that source tables and required factors are ready for the intended date range. Use `scripts/2_data/0_train_data.py` when the training blocks need to be prepared.
2. Choose a schedule from `configs/schedule/current/` or `configs/schedule/linear/`. The project can also discover machine-shared schedules. Inspect its inputs, date window, evaluation settings and lifecycle before starting.
3. Train by schedule name using the schedule script. This example starts a fresh run with stage 0, which fits and tests. Choose stage 1 for fit only or 2 for test only.

```bash
uv run --frozen python scripts/4_train/2_schedule_model.py --schedule_name NAME --resume false --stage 0
```

On a configured CUDA server, fit stages check CUDA in a fresh process before preparing the model. An unavailable device or inconclusive probe defers training. Test-only stages keep their configured device policy. See the [CUDA health checks](../../configs/automation/README.md#cuda-健康巡检).

The Python facade is `ModelAPI.schedule_model(schedule_name, resume=0, stage=0)` in `src.api.pkgs`. Follow `configs/strategy/MODEL_LIFECYCLE.md` for resume, exploratory modes and promotion, and `configs/automation/README.md` for scheduled worklists. Resume requires selecting the intended existing build and compatible configuration.

Automatic research resume skips registered production directories. Signed remote requests recheck the selected build before preparing model files, including test-only runs. See [remote training](../../configs/automation/README.md#一次性远程研究训练).

Use `resume: true` with `resume_build` in a worklist to select an exact saved model, build name and fingerprint. If a transfer chain would overwrite a completed node, the run stops before modifying the node manifest. Use `after` to evaluate a dependent model only after its prerequisite succeeds at the current revision.

Set `min_code_version` at the top of a worklist to hold its entries out of idle training until the host runs the required project version. Check the waiting reason in `worklist-status`. See [idle worklist training](../../configs/automation/README.md#idle-worklist-training).

<a id="fit-st-filter"></a>
**Optional ST sample filter.** Set `train.dataloader.exclude_st: true` in the training configuration for a new build. The default and missing legacy value are false. Ensure [daily ST partitions](../modules/data_pipeline.md#10-custom-update-layer-updatecustom) cover the sampled dates before fitting. The filter uses the sample endpoint and security ID, removes confirmed ST observations before label standardization and train/validation splitting, and reports retained unknowns. A missing required partition or invalid date/key fails the fit. Test, prediction and retrospective loaders retain their original coverage. Historical input windows, JEPA prior calibration, portfolio risk rules and stored labels remain unchanged.

For [daily MASTER](../modules/master.md), start with `master/master_day_latent`. Verify the three index histories and the daily price and target blocks. The guide covers the single-date sampler, comparison schedules and peak-memory test.

For the [daily Stock JEPA experiments](../modules/stock_jepa.md), prepare the existing day and y blocks. The 121-session encoder allows up to six missing interior bars. The ridge prior and future teacher paths use the original observations. Start fresh builds for the five schedules if the saved configurations required zero missing bars. The guide includes the [historical coverage check](../modules/stock_jepa.md#历史样本覆盖复核), paired controls and a full-date CUDA check.

For [full Stock JEPA](../modules/stock_jepa_full.md), check `day`, `y@std_lag1_20` and the local `000300.SH` series in `index_daily`. Allow prior years for calibration. Run `stock_jepa/stock_jepa_full` and `stock_jepa/stock_jepa_full_no_revision` over the same dates with the same phase budgets.

[FactorSeq tracking](../../configs/experience/model/factor_sequence/STANDARD_MIGRATION.md) uses the standard rolling schedule. A positive `train.dataloader.valid_days` reserves consecutive trading dates at the end of the daily sample before applying the label purge. The default zero retains the existing split policy. Frozen experiments remain available for historical comparison. The tracking template is inactive.

The [JEPA Rank worklist](../../configs/schedule/worklists/jepa_rank.yaml) starts at version 0.8.0 and uses `full` mode for the paired experiment. Both new builds use the same date bounds, seed, and training and evaluation settings. The control sets the JEPA loss weight to zero. See the [JEPA Rank guide](../modules/stock_jepa.md#独立排序模型).

The [Stock JEPA V3 worklist](../../configs/schedule/worklists/jepa_v3.yaml) requires 0.8.0 and schedules six fresh runs with sparse stride 4. Use the Full market panel and `std_lag1_10`. Check the [V3 guide](../modules/stock_jepa_v3.md) for the three phases, controls, validation metrics and CUDA check.

The [JEPA worklist](../../configs/schedule/worklists/jepa.yaml) pairs direct with supervised, anchor with no-revision, then runs dual and the full pair. The [MASTER worklist](../../configs/schedule/worklists/master_day.yaml) starts with the latent baseline. Both lists fit fresh models and test them using sparse mode with step 2. Only `master_day_alpha158` waits for the [continuous backfill](../modules/master.md#alpha158-日更与首次回补). Alpha360 derives features from daily prices and volumes, so it can proceed while Alpha158 waits. See [worklist prerequisites](../../configs/automation/README.md#idle-worklist-training) for admission checks.

The [MASTER follow-up worklist](../../configs/schedule/worklists/master_day_round1.yaml) queues eight fresh single-model fits after the host reaches code version 0.8.0. See the [candidate controls and evaluation settings](../modules/master.md#第一轮后续实验).

The [daily ASTGNN neutralized-label worklist](../../configs/schedule/worklists/astgnn_day_neutralized.yaml) fits and tests experiments A–D in order with sparse mode and step 2. The earlier [z5 worklist](../../configs/schedule/worklists/astgnn_day_z5.yaml) resumes two evaluations from saved checkpoints. See the [label and evaluation definitions](../modules/nn_models.md#daily-astgnn-standardized-return-comparison) for both comparisons.

The [daily ASTGNN Top50 worklist](../../configs/schedule/worklists/astgnn_day_top50.yaml) queues five fresh candidates against the archived `gru_day_new_best@2`. Use the [candidate comparisons and Top50 evaluation window](../modules/nn_models.md#daily-top50-candidates-against-the-new-gru-baseline) when reviewing their results.

The [GRU increment worklist](../../configs/schedule/worklists/archive/astgnn_day_increment.yaml) ran seven daily fits followed by nine fixed readouts. It combined the four label/readout experiments with the paired z5 graph experiments. See the [model definitions and graph diagnostics](../modules/nn_models.md#incremental-signals-for-the-frozen-daily-gru). The active [z5 L2 recovery worklist](../../configs/schedule/worklists/astgnn_day_z5_gate_l2_retry.yaml) fits and tests a fresh build following the retirement of the incomplete build. The 80/20 GRU fusion runs after the fresh fit and test succeed. The original list is archived so already completed experiments do not enter the automatic queue again.

The [daily ASTGNN base worklist](../../configs/schedule/worklists/astgnn_day_base_abc.yaml) fits and tests A, B and C in order with sparse mode and step 2. Each builds its own weights from scratch and selects its own `best` checkpoint. B and C each run three phases within a single attempt. C evaluates its two rankings from that checkpoint. See the [three objectives and score definitions](../modules/nn_models.md#daily-astgnn-industry-and-size-return-decomposition).

The [D/E/F/G worklist](../../configs/schedule/worklists/astgnn_day_base_defg.yaml) runs four independent daily fits and evaluations in order, with sparse mode and step 2. Each node runs 80 full passes with no quality retries or NaN redos. The [auxiliary targets and uniform graph](../modules/nn_models.md#daily-astgnn-fixed-budget-controls) use the same signal dates as A/B/C. No GRU fusion is queued.

The [P0 z5 worklist](../../configs/schedule/worklists/astgnn_day_p0_z5.yaml) runs [three graph controls](../modules/nn_models.md#daily-astgnn-p0-checkpoint-comparison) in sparse mode with step 2. Idle training waits for `financial_history_replay` to publish the repaired `style` inputs and record completion. Each fit produces both the validation winner and epoch 80. Compare the three `last` portfolios first, then compare `best` and `last` within each model to measure the effect of validation selection.

4. Inspect task status and output in the [interactive applications](../modules/interactive_app.md). For training metrics use the project TensorBoard launcher in `scripts/4_train/.3_tensorboard.py`. The hidden-feature RankIC histogram includes only finite epoch averages. Check `02.HiddenFeatures/RankicFiniteCount` for the number of finite features and `02.HiddenFeatures/RankicCoverage` for their fraction. A zero count skips that histogram and training continues with the same loss and selection metrics.
5. Inspect the build's evaluation reports and predictions before running a portfolio comparison. The model comparison inputs, reporting conventions and commands are documented in `src/res/model/analytic/compare/README.md`.

The built-in hidden-feature RankIC uses finite label and feature pairs for each feature.
TensorBoard averages valid batches and reports the share of features with a
valid epoch statistic. An epoch with no valid values logs a warning and leaves
its hidden-feature histogram absent.

## Experimental research

[Genetic programming](../modules/gp_strategy.md) starts from `src.res.experimental.gp.main`. The [RL experiment](../../src/res/experimental/rl/README.md) uses `src.res.experimental.rl`. The managed training script [train_rl_experiment](../../scripts/4_train/.3_train_rl_experiment.py) shares model admission and defaults to [rl_experiment.yaml](../../configs/strategy/rl_experiment.yaml). Run `python -m src.res.experimental.rl --help` for direct commands.

Keep the original result directories. For quarterly recovery the [resume worker](../../scripts/4_train/.4_resume_rl_experiment.py) selects the RL package from the recorded Git revision. Existing TOP50 work still requires a matching source fingerprint. Use the original revision for unfinished work or a separate output directory for a new study.

## Training context

Construct `ModelConfig` to inspect settings. [BaseModelConfig](../../src/res/model/config/base.py) resolves model parameters. The [date plan](../../src/res/model/lifecycle/data_plan.py) selects training and evaluation windows, including frozen folds. The [training wrapper](../../src/res/model/training/recording.py) records the run and handles pause and failure outcomes in the active context. [Training options](../../src/res/model/config/training_options.py) validate the same flags for direct calls and worklists. For an actual build, [start_model(config)](../../src/res/model/lifecycle/preparation.py) selects stages, checks admission, locks the model and hidden inputs, validates resume evidence and writes the effective configuration. Normal API and training scripts already do this.

[WorklistSpec](../../src/res/model/workflow/worklist_spec.py) validates entries and decides whether a revision is complete. [WorklistState](../../src/ops/scheduling/worklist_state.py) coordinates requests and prerequisites. [WorklistRecord](../../src/ops/scheduling/worklist_records.py) owns the same locks, request files and receipts as before. [Execution](../../src/ops/scheduling/worklist_execution.py) and [maintenance resume](../../src/ops/scheduling/training_resume.py) use the original schedule identifiers and tickets.

The normal API, scripts and direct trainer calls use [ManagedTrainingContext](../../src/ops/scheduling/training_context.py). It retains scheduler admission, checkpoint validation, pause tickets, notifications and research artifact delivery. A training failure or pause unwinds the model lock and scheduler admission in the original order. Batch updates and resumed testing always select the managed context.

For an isolated research experiment, explicitly scope the call with `with TrainingContext().activate():` using `TrainingContext` from `src.res.model.training`. This opts out of scheduler admission, operational checkpoints, notifications and delivery for the scoped call. Model locks, training history and output verification still apply. Keep scheduled jobs, production runs and maintenance resumes on the default context.

### Prediction reads and repairs

`PredictorPath.load_pred(date, closest=False)` normalizes legacy column names in memory. A historical fallback stays in its own partition. Read-only consumers never initiate a save or delivery. A missing or ambiguous legacy value column raises an error for a nonempty table.

To correct a verified local partition, call [repair_prediction_column](../../src/ops/model_management/prediction.py) with the predictor path and the exact date. This explicit action uses the raw table under its output lock and skips canonical columns. It rejects missing files, snapshot reads and mismatched dates. It does not initiate publication. New prediction and FMP saves retain the existing delivery policy.

## Effective configuration and resume precedence

| Entry | Configuration layers |
| --- | --- |
| Fresh scheduled run | Required and optional defaults, current schedule, runtime overrides |
| Fresh ad hoc run | Current model YAML, runtime overrides |
| Selected saved NN or boost build | Saved model and algorithm values, saved schedule fallback, runtime overrides |
| Linear run | Model defaults and the defining current linear schedule, with runtime overrides |

For archived builds, materialized model values and saved algorithm parameters take precedence over overlapping settings in the archived schedule. The archived schedule fills unset model values and missing algorithm parameters. The saved phase plan and its epoch budget stay paired, including builds with no saved phases. On a named NN resume, an explicit `callbacks.ActivationCheckpointing` setting from today's schedule refreshes that callback. An explicit runtime value wins. A model-path-only resume uses its saved callback settings. Selection of a different optimizer scheduler replaces its constructor settings together, so parameters from the old scheduler cannot leak into the new one. Required keys, phase budgets and model-specific constraints are validated before model preparation and saved weights are checked before a resumed fit.

Automatic resume compares expanded algorithm parameters. For archived ASTGNN builds that predate these settings, a missing `graph_aggregation` means `learned` in `astgnn`, and a missing `common_component` means `both` in `astgnn_base`. These defaults apply only during comparison. Saved files stay unchanged and explicit variants remain distinct.

The existing training history `run.json` records `effective_configuration` with each effective model and algorithm value, its layer, and the input file when available. It also records values derived from loaded inputs and adjustments from validation or runtime phase budgeting. Expanded algorithm values are listed per submodel. The diagnostic is stored alongside the run history. Saved training YAML and model or evaluation identities continue to use their existing formats.

## Training phase schedules

For a [phase-aware neural network](../modules/nn_models.md#model-defined-training-phases), add an ordered list to the schedule. The worklist's `stage` still selects fit and test. The phase plan runs inside each fit attempt.

```yaml
train:
  max_epoch: 200
  phases:
    - {name: common, max_epochs: 40}
    - {name: stock, max_epochs: 60}
    - {name: joint, max_epochs: 100, lr_multiplier: 0.2}
```

- The framework adds one `PhaseController` and removes ordinary `EarlyStoppage`. A plan alongside Global2Top raises a configuration error. Schedules without `train.phases` retain their existing callbacks. Saved builds use their saved plan on resume, including builds that predate this option.
- The sum of phase caps must fit within `train.max_epoch`. Override the model's `min_epochs`, `patience` and `min_delta` per entry. Set `patience: null` to disable the default plateau rule. Unused epochs expire. Quick and short runs scale down the budgets, keeping at least one epoch per entry. For B/C the default quick budget gives 4/6/10 and the short test gives 1/1/1.
- Each subsequent phase starts from `init_from: previous_best` by default. Use `last` for the last epoch. The default `optimizer: reset` creates a fresh optimizer and scheduler with the attempt's learning-rate multiplier times the phase multiplier. With `optimizer: keep`, inherit the same checkpoint's optimizer and scheduler with compatible parameter groups and no new rate multiplier.
- The fit log records each phase and the reason for leaving it. Epoch numbers advance across weight recalls. Metrics retain every phase. Only the last phase competes for `best`, SWA and comparisons between attempts using the configured final accuracy. Quality retry thresholds use the peak epoch within that final phase. If even the last allowed epoch falls inside the early-exit threshold, the unconditional early-exit retry is skipped. Low IC and NaN checks still apply. A NaN redo or quality retry starts at the first phase with a new network.

For fixed-pass NN comparisons, include `FullEpochBudget`, omit `EarlyStoppage`, set both `BadAttemptRetrain.max_attempt` and `max_nan_redo` to zero and disable phase patience. The phase lengths must add up to `train.max_epoch`. The callback checks completed optimizer updates against the training loader length after each epoch, including across optimizer resets. A skipped update, a changed batch count, a retry or an early finish fails the fit. Compare the logged node totals and the sum of training `batch_steps` in each compact metrics workbook. Nodes with fewer valid trading dates naturally have fewer updates.

Set `model.submodels: [best, last]` to evaluate both checkpoints from a single NN attempt. `last` keeps the final eligible epoch's original weights and BatchNorm buffers. With early stopping it tracks the actual stopping epoch. Use the fixed-pass settings above for a predetermined epoch. Check `submodel_attempts` in the compact workbook for both source epochs and attempt IDs. The workbook numbers epochs from zero. Downstream model references can select the final checkpoint with the suffix `@0@last` for member 0.

### Model directories since v0.7.23

Use `src.shared.model_provenance.metadata_path(base, name)` for model identity, properties, schedule ownership, lifecycle state and node/evaluation manifests. Use `src.shared.model_manifest.ModelManifest` for lifecycle reads and writes. Deduplicate effective configurations by content hash and preserve the logical node digest used for evaluation approvals and the top-level node keys read by installed backup workers. Preserve fingerprints on resume and leave existing weights and evaluation caches in their native locations.

Keep per-run captures in `logs/html/`. Store compact epoch workbooks in `results/metrics/` with batch counts per attempt, redo, phase and epoch. Complete batch workbooks stay in `snapshot/metrics_full/`. Only the compact workbooks enter [model-build exchange](../../runs/artifact_exchange/README.md).

The saved training parameters, schedule and production target live in `configs/`.
`metadata/` holds build/phase properties, schedule ownership, lifecycle state,
and the model and evaluation manifests when available. Since v0.7.28 the
model manifest shares identical effective configurations across nodes and keeps
historical approval checksums valid. See the [compaction patch](https://github.com/mengkjin/learndl/blob/c13ef96f441f13bbb2740705302e7bba4b7370f7/scripts/.version_patch/README.md#training-metrics-in-0728).
Training weights remain
under `archive/`. Resume testing reads intermediate predictions and group statistics
from `snapshot/`. Phase logs, lifecycle events and per-run HTML are under `logs/`;
current workbooks, plots, TensorBoard and Optuna outputs are under `results/`.
External builds follow the same categories for delivered files and keep their
receiver-owned index at the build root. See the [migration runbook](https://github.com/mengkjin/learndl/blob/c13ef96f441f13bbb2740705302e7bba4b7370f7/scripts/.version_patch/README.md#model-layout-in-0723).

普通续训检查 `archive/<编号>/<日期>/<子模型>/` 下已创建的日期目录。每个子模型需要非空的
`state_dict.pt` 或 `boost_dict.pt`，配置了 boost head 时还需要 `boost_head.pt`。
非生产自动更新在训练数据就绪后、入队前检查这些文件。缺失或空文件会阻止续训，尚未创建的训练日期仍可正常新增。
恢复时只使用同一构建可验证的权重。无法恢复时，按构建指纹退役旧目录并用 `resume: false` 重训。
正式续训仍会在 CPU 上逐个加载并校验权重。

生产和非生产自动模型更新共用本机依赖图。手工编辑输入配置或直接复制模型目录后，可用
`uv run --frozen python scripts/4_train/3_refresh_model_dependencies.py` 刷新。
周检、批内重排和非生产候选清单的复查规则见[模型统一推进](../../configs/automation/README.md#模型统一推进与非-production-追赶)。

### Hidden source builds

On the first fit, each `hidden` input, including the hidden portion of a
`combo`, selects an exact active source directory. For
`gru@daily@2@0@best`, the directory is `@2`, the model number is 0 and the
submodel is `best`. Omitted fields default to directory 1, model 0 and `best`.
The downstream build records the ordered selectors and source fingerprints in
`metadata/hidden_sources.json` before reading features. Later fits and tests
look up the same fingerprints and preserve the original feature names after
source renames. The source checkpoint date is still the latest eligible date
at or before the downstream model date. Hidden and prediction caches for
bound inputs use a separate version derived from the source fingerprint,
saved configuration and selected checkpoint content.

Each published training node records the selected upstream checkpoint and
representation version in `metadata/hidden_node_inputs.json`. Restoring
identical inputs preserves the version. When a source backfills an older
checkpoint or changes weights that a production downstream used, Project
Console identifies the affected nodes and shows their old and current source
versions. Existing downstream weights remain usable. A production operator can
request retraining through the usual lifecycle repair and validation. The daily
warning continues until the affected nodes pass validation or the downstream
leaves production. Historical builds without node-level evidence appear as
unverified. Binding them to a proven build does not invent historical node
versions.

On the host that owns the active build, inspect the source diagnostics with
`uv run --frozen python -m src.ops.model_management.hidden_source_admin inspect MODEL`.
If a fixed build was archived, use model management to restore that fingerprint
to a free active location. If an active directory contains another build or
several directories claim the original fingerprint, inspect those locations
and recover or identify the authoritative copy before continuing.

For historical models, use `adopt MODEL --build FINGERPRINT --evidence FILE`
only after verifying which exact build supplied each saved input. The JSON
file contains `references` in saved order, a parallel `builds` array of
`{"name": "build…", "fingerprint": "…"}` objects, and an `evidence` object
mapping the one-based input positions to the supporting historical records.
The command checks recorded node provenance before writing the binding and
leaves historical nodes and evaluation approvals intact.

To fully replace the sources, run
`replace MODEL --build FINGERPRINT --target NEW_MODEL --sources FILE` with the
same `references` and `builds` structure for the complete new input list.
The command creates a fresh build in the vacant target and starts fit and
test. Previous weights, predictions and approvals stay with the old build.
If fit completes only partially, use the normal resume command on the new
target after diagnosing the failure.

`retire MODEL --build FINGERPRINT --reason REASON` records retirement on an
unregistered active build while retaining its history. Repository-wide
decisions are keyed by fingerprint in
[retired_builds.json](../../configs/model/retired_builds.json). Retirement
blocks fitting, testing, and automatic updates for the identified build.

The model runtime schedules asynchronous report writes and the shared Feather
bundle codec handles serialization. Model evaluation saves `results/basic_test.tar` and
`results/detailed_alpha_data.tar`. Each bundle contains one Feather file per
report sheet. The model preview offers a read-only worksheet selector, and
model comparison reads only the needed sheets. The version patch converts
the two historical XLSX outputs. Older reports remain readable during rollout.

FMP evaluations read and write portfolio and account snapshots under
`snapshot/detailed_alpha/<task>/execution-daily-weights-v2/`. The first resume
from an older snapshot rebuilds this evaluation from the available predictions.
The universe assigns equal weights independently on each signal date. Subsequent
account updates carry the previous holdings forward to the first recalculated
date before charging turnover. The configured `trailing_5` replays up to five
previous signal dates for FMP evaluation. Prediction coverage and the dates
on which forward returns become available are tracked separately.

Daily update publishes the [annual portfolio inputs](../../src/res/portfolio/construction/annual_inputs.md)
before resume testing. Training and testing read the published annual files and use daily source
data for missing dates. Neither training nor a standalone resume-testing batch builds the cache.
Factor evaluation reads risk exposures and forward labels through the original data interfaces.

## Resume testing

Fresh detailed tests use `snapshot/detailed_alpha/factor_perf_test/factor_stats/simple-compound-v2/`.
Incremental tests reuse the existing unversioned cache in its parent directory
when no current cache exists. A matching old report and receipt still permit
a no-work resume. Continuing an unmarked report or reusing old cached metrics
marks the saved report `mixed-legacy-simple-compound-v2`. Its receipt records
the published marker. Unknown versions remain errors. Do not certify a mixed
report as a fully rebuilt result. Worklist verification still requires the
current version. The prediction recorder, basic labels and portfolio accounts
retain their existing calculations. See the
[cutover and rollback procedure](../modules/factor_engine.md#forward-return-cutover).

FactorSeq stores `simple-compound-v2` in `realized_returns.npz`, daily comparison
rows and summaries. Comparisons and fold aggregation reject unversioned
realized inputs. Rebuild those outputs only in a new experiment directory.
The realized ten-day top-decile excess uses these returns. Training-label
Rank IC is computed separately.

Test-only model resume checks `snapshot/test_resume.json` under the model lock
before loading training inputs. A completed receipt records the input cutoff,
weight and output file metadata, prediction coverage for each member and
submodel, and the dates still awaiting evaluation labels. When those inputs
are unchanged the check returns immediately. A newly available return can fill
missing basic statistics from saved predictions once the standard evaluation
label loader can read that date. An unavailable label stays pending. A sampled factor return can
refresh the factor sheets without replaying portfolio accounts. Style
correlations are cached per benchmark, date and factor name. A build without
the cache reads the missing historical cross-sections on its next evaluation.

Before publishing test outputs, the trainer writes an atomic in-progress marker
at the receipt path. Training and resumed training also mark each affected
node before replacing its weights. A training-only run leaves the affected
nodes marked for the next test. A run that completes testing replaces the
marker with a completed receipt after its writes finish and coverage is checked.
Interrupted runs recover those nodes from the marker.

With a missing, interrupted or inconsistent receipt, the ordinary test stage
checks the saved predictions. For T50, screen, reinforce and revscreen, it
checks the current-version holdings and account dates for each active submodel.
Complete history keeps the five-session lookback. A gap or newer prediction shard
moves the replay back to the first date whose results could have changed. The
portfolio history is rebuilt when the underlying files cannot establish a
reusable prefix.

In the ordinary test stage of a test-only resume, a rolling NN or Boost node
with all its assigned test dates already saved for every submodel skips loader
setup, weight loading and batch evaluation. A complete average for an unchanged
node is reused. Predictions invalidated by retraining or a routing change still
use normal evaluation.

For a single new session on a standalone NN with only daily market inputs and the
standard label source, resume can load the shorter `predict` panels. It keeps
the original test calendar and weight assignment. Preprocessing records
recent per-date content digests in the `day` and `y` mmap dumps. The planner
requires matching feature/security axes and digests over the entire input
window. Old dumps without digests and dates without a matching reference use
the ordinary panels. Older label repair can still load labels separately.

The standalone resume-testing script defaults to `test_plot=True` and
`wait_async_save=True`. Set `--no-test-plot` to keep the existing PDF and skip
plotting and PDF creation. With `--no-wait-async-save`, outstanding writes (including Feather
reports, snapshots and PDFs) can finish while the next model evaluates, even
with plotting off. A model still waits for inputs it reads back, such as
saved predictions used for averaging. Each model retains its lock until its
writes are checked, its resume receipt is finalized and its artifacts are
prepared. The batch drains all remaining writers before returning to the summary.
For same-day repeat tests, pass `--no-forfeit-if-done`.

Watchdog non-production updates confirm their asynchronous writes before a checkpoint
or final handoff. Ordinary resume testing uses the per-model default and can let
asynchronous writes overlap with the next model when explicitly requested.

The daily update passes `test_plot=False` for factor tests. The overnight production
update fills missing model tests and metrics. To regenerate a single build's
report with figures, import `ModelAPI` from `src.api.pkgs.model` and call
`ModelAPI.test_model(model_name, resume=1, test_plot=True)`.
Only a PDF generated in the current run is eligible for that run's delivery.
A missing or incompatible receipt, a new test date or an account period that
has become priceable goes through ordinary evaluation. Mixed fit/test runs,
explicit last-model-date replays, models with separate test-end diagnostics, and pinned factor-sequence builds
also use ordinary evaluation. The planner also defers to the linear evaluator when final-source coverage
leaves gaps in its signal dates.

Model Management separates local visibility from automatic updates and server storage.
Restoring a full archive leaves non-production updates paused. Retirement keeps weights
and reports for inspection, drops all snapshots and permanently disables restoration.
Reproduction requires training and testing a new build. Permanent deletion is available
seven days after retirement and also removes the received copy.
See [model ticket setup and recovery](../../runs/artifact_exchange/README.md#服务器模型管理工单).

## 非生产模型的首次训练与更新

[模型偏好](../../configs/preference/model.yaml)中的 `non_production_updates.exclude_modules` 对指定架构的所有编号目录生效。[华泰 MASTER](../modules/ht_master.md) 依赖手动准备的研究数据，默认排除在自动追赶之外。

首次 fit 由训练任务负责。Watchdog 自动追赶只接收已有成功 fit 凭据的构建。训练中途落盘的权重只证明部分节点完成。即使一次增量更新补齐当前日期的所有缺口，原 worklist 的失败记录仍需独立处理。

训练器在构建的 `property.jsonl` 中保留 `initial_training` 和最近一次完整重训 `latest_full_training` 的结果。正式续训成功并覆盖原节点日期和成员后，`initial_training.completed_by` 记录完成该次恢复的运行 ID，后续增量更新可以继续刷新 `resume_training`。维护恰好在最后一个节点后暂停时，正式续训核验已有节点并完成 fit 收尾也可取得凭据。

旧构建沿用可核实的首次训练或完整重训记录。对缺少操作类型的历史续训，按运行 ID 核对本机 `training_history` 中成功的正式 schedule 续训，要求与首次训练的模型和算法配置、起止日、覆盖参数、训练模式和生命周期选项一致。若首次记录本身是续训，须用正式训练入口按保存的配置完整续训，避免把局部更新范围当成训练目标。

只有估算时间或缺少完成证据时，自动更新跳过该构建，候选缓存按小时复查。读取证据发生异常时延后检查，保留维护续跑票据。恢复后分别核查 fit、测试和 worklist 的结果。

### 训练故障修复后的验收

手动和自动 Debug 均须逐项留证。代码修复、原构建成功、工单关闭和自动更新资格分别判定。

1. 按原 worklist、修订、模型名、构建名和指纹核对失败阶段、正式 fit 完成凭据、测试范围和报告。核查重试资格、排队与实际启动。普通脚本错误不会因代码部署自动重试。同指纹的停更限制非生产自动更新，手工操作及 worklist 单独判断。
2. 正式 fit 完整、仅缺详细测试时，优先锁定原构建补测。执行须在授权范围内，沿用原日期、模式、生命周期及配置，使用 `stage: 2`、`resume: true`、`resume_build` 和 `short_test: false`。指纹、节点或配置不匹配时停下核实，禁止退回新建构建。基础测试通过不能代替详细测试。
3. 仅当原入口的阶段和恢复参数适用、确需重新执行且已获授权时，才用 `.venv/bin/python -m src.ops.scheduling.idle_worklist reset SCHEDULE_NAME` 恢复该项调度资格。重置保留历史，沿用原参数。`stage: 0` 配合 `resume: false` 可能重新训练。参见[空闲训练调度](../../configs/automation/README.md#idle-worklist-training)。
4. 按构建确认补测运行 ID、成功终态、报告与原失败路径。独立补测保留原工单失败历史，单列验收证据，不能伪造原运行成功。未启动、缺产物或仍被阻断时保留跨日追踪，并说明缺什么、为什么没启动及下一步。不得自动解除停更。

## 将已有模型对齐到同一交易日

通过 `ModelAPI.scan_model_updates(models, target=20261231)` 检查选中 NN 或 boost 模型的训练和测试
缺口，再用 `ModelAPI.advance_model_updates(models, target=20261231)` 推进。使用模型完整名称选择各自
的构建。显式目标受项目上限及前一个交易日限制，production 豁免项目上限。省略目标时使用模型
保存的截止日。查看 [Watchdog 准入和恢复说明](../../configs/automation/README.md#模型统一推进与非-production-追赶)
以及 [历史归档补投](../../runs/artifact_exchange/README.md#模型最终验收与一次性历史补投)。

## 整组完成分析

整组完成取证及共同日期 IC 汇总均要求详细报告的 `return_version` 与运行代码一致，单成员组也检查。旧报告只保留历史证据。重做评估不能更改原训练时间、构建或成功凭据。报告已超出原任务时间区间时，另行分析并保留原清单记录。

本机 Orca 的「Learndl｜训练清单完成分析」每 15 分钟在现有工作区运行预检。预检自己执行 `tick`，退出码 3 让 Orca 跳过额外的模型会话。手动 Run now 会绕过预检，仅用于查看状态。服务器通过已登记的 SSH 主机和项目路径读取，不安装任务。机器休眠、Orca 停运、SSH 不通或本地代码缺失会延迟核验。用本机账本的快照时间和错误核对实际进度，单看 `skipped_precheck` 无法判断是否成功。

**新建和改版**　由生成清单的助手在本机 Orca 原对话运行 `.venv/bin/python -m src.ops.worklist_analysis origin NAME`。NAME 是 YAML 文件名去掉扩展名。将返回的 `analysis_origin` 行作为本次清单的顶层字段。每次改版重新生成，不能跨清单或跨提交复用。随机编号仅指向本机私有记录，真实会话、工作区和 Codex 线程 ID 均不进 Git。没有来源对话时写 `analysis_origin: none`，仍参与完成分析。

**自动补录**　首次看到无来源字段的非空清单，scan 和 tick 在本机按服务器文件提交和内容校验 Git 版本，再查项目范围内的 Orca 对话索引。核对提交时间、助手提交说明和创建路径或 Codex 提交回执。允许 24 小时内同内容分支导入及只改维护、版本门槛的前一版。仅提及提交号或标题同名不能作为归属证据。优先保留已有显式登记。补录只写本机账本，避免改变训练修订。

缺字段的 main 默认 none。其他清单查不到来源时，给新提交预留 15 分钟让回复进入索引，之后查询完整仍无匹配才记为 none。搜索关闭、索引异常、候选冲突或来源编号无效时保留原因，下一轮重新核查。确定来源后平时复用结果，不反复搜索。

```bash
.venv/bin/python -m src.ops.worklist_analysis status NAME
.venv/bin/python -m src.ops.worklist_analysis scan
.venv/bin/python -m src.ops.worklist_analysis preview NAME
.venv/bin/python -m src.ops.worklist_analysis unbind NAME
.venv/bin/python -m src.ops.worklist_analysis enable NAME
```

**证据**　scan 只刷新本机观察和来源记录，不派发。与 worklist-status 共用自动发现、修订、等待和决策接口，逐项检查原记录 success、单次正式 fit 和 test、调度来源、当前模型路径和构建、续训完成凭据、同运行号的测试与报告时间。非空整组均通过才可交接。短测、仅 fit 或仅 test、多次调用归属不明、停更、暂停、作废、后续更新覆盖测试凭据、缺报告或配置报错均保留待核查。preview 可只读检查历史清单的 `best / market` IC 摘要，至少两个共同有效日期。日期对齐无法证明股票交集或标签一致。其他评估口径需人工核对。

**派发**　首次部署只做一次 `init`，以服务器快照时间为基线，历史完成不追发。私有目录为 `PATH.lc_machine / 'worklist_analysis'`，不要同步、删除或重置账本。每次最多处理一批。核对本机项目、Orca 会话、近期助手消息与 Codex 线程，旧式显式登记仍检查原登记行。忙碌、身份不明、多处打开或清空后不发送。复核整组和历史后先持久化批次，再按以下规则处理。

- 有原对话时按原 ID 调用 `agent send`。已关闭的原对话也按此 ID 请求唤醒，不等人工打开，不转投其他对话。CLI 没有独立的标签页重开命令，后续只有 `agent show` 实际看到同一会话的唯一窗口时才将 `tab` 从 `closed` 改为 `reopened`。接收消息、启动分析与桌面标签可见分别核验。
- 来源为 none 时用 `agent launch --surface chat` 在当前本机工作区为该批次开独立对话，核对启动回执和新会话身份。不会重用上批对话。
- CLI 无原子空闲条件，最后一次检查后仍可能排队。接收端分析前后执行消息中的 verify，重新核验对话、构建、报告和摘要。只读限制也依赖接收对话遵守指令。

**防重与重试**　不带 NAME 的 status 查看全部状态。accepted 表示已接收，launched 表示新对话启动且消息已记录，agent wait 的 turn:success 只表示该轮结束，结论仍需查看原回复。uncertain 且有原请求号或启动操作号时，用 `.venv/bin/python -m src.ops.worklist_analysis retry BATCH` 在同一主机和调用身份下重放原请求，BATCH 取自 deliveries 的键。分别使用 `--retry-request` 和 `--retry-launch`。无编号、已过期或无法证明时保留待核查，禁止换号重发。

**停用**　在本机 Orca Automations 中停用这一项，或按 Orca CLI 指引核对唯一 ID 后执行 `automations edit ID --disabled --json`。恢复用 `--enabled`。单清单用 unbind 停用，enable 恢复自动发现。不会撤回已发送的消息或清除防重账本。不要修改 Watchdog、训练清单或其他排期。
