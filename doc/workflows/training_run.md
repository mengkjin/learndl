# Training Run Workflow

1. Check that source tables and required factors are ready for the intended date range. Use `scripts/2_data/0_train_data.py` when the training blocks need to be prepared.
2. Choose a schedule from `configs/schedule/current/` or `configs/schedule/linear/`. The project can also discover machine-shared schedules. Inspect its inputs, date window, evaluation settings and lifecycle before starting.
3. Train by schedule name using the schedule script. This example starts a fresh run with stage 0, which fits and tests. Choose stage 1 for fit only or 2 for test only.

```bash
uv run --frozen python scripts/4_train/2_schedule_model.py --schedule_name NAME --resume false --stage 0
```

On a configured CUDA server, fit stages check CUDA in a fresh process before preparing the model. An unavailable device or inconclusive probe defers training. Test-only stages keep their configured device policy. See the [CUDA health checks](../../configs/automation/README.md#cuda-健康巡检).

The Python facade is `ModelAPI.schedule_model(schedule_name, resume=0, stage=0)` in `src.api.pkgs`. Follow `configs/strategy/MODEL_LIFECYCLE.md` for resume, exploratory modes and promotion, and `configs/automation/README.md` for scheduled worklists. Resume requires selecting the intended existing build and compatible configuration.

The [daily ASTGNN neutralized-label worklist](../../configs/schedule/worklists/astgnn_day_neutralized.yaml) fits and tests experiments A–D in order with sparse mode and step 2. The earlier [z5 worklist](../../configs/schedule/worklists/astgnn_day_z5.yaml) resumes two evaluations from saved checkpoints. See the [label and evaluation definitions](../modules/nn_models.md#daily-astgnn-standardized-return-comparison) for both comparisons.

The [daily ASTGNN Top50 worklist](../../configs/schedule/worklists/astgnn_day_top50.yaml) queues five fresh candidates against the archived `gru_day_new_best@2`. Use the [candidate comparisons and Top50 evaluation window](../modules/nn_models.md#daily-top50-candidates-against-the-new-gru-baseline) when reviewing their results.

The [GRU increment worklist](../../configs/schedule/worklists/astgnn_day_increment.yaml) runs seven daily fits followed by nine fixed readouts. It combines the four label/readout experiments with the paired z5 graph experiments. See the [model definitions and graph diagnostics](../modules/nn_models.md#incremental-signals-for-the-frozen-daily-gru).

4. Inspect task status and output in the [interactive applications](../modules/interactive_app.md). For training metrics use the project TensorBoard launcher in `scripts/4_train/.3_tensorboard.py`.
5. Inspect the build's evaluation reports and predictions before running a portfolio comparison. The model comparison inputs, reporting conventions and commands are documented in `src/res/model/analytic/compare/README.md`.

[Genetic programming](../modules/gp_strategy.md) uses its own training entry point. Experimental reinforcement learning has separate configuration and recovery instructions in `src/res/rl_experimental/README.md`.

### Model directories since v0.7.23

The saved training parameters, schedule and production target live in `configs/`.
`metadata/` holds build/phase properties, schedule ownership, lifecycle state,
and the model and evaluation manifests when available. Since v0.7.28 the
model manifest shares identical effective configurations across nodes and keeps
historical approval checksums valid. See the [compaction patch](../../scripts/.version_patch/README.md#training-metrics-in-0728).
Training weights remain
under `archive/`. Resume testing reads intermediate predictions and group statistics
from `snapshot/`. Phase logs, lifecycle events and per-run HTML are under `logs/`;
current workbooks, plots, TensorBoard and Optuna outputs are under `results/`.

FMP evaluations read and write portfolio and account snapshots under
`snapshot/detailed_alpha/<task>/execution-daily-weights-v2/`. The first resume
from an older snapshot rebuilds this evaluation from the available predictions.
The universe assigns equal weights independently on each signal date. Subsequent
account updates carry the previous holdings forward to the first recalculated
date before charging turnover. The configured `trailing_5` replays up to five
previous signal dates for FMP evaluation. Prediction coverage and the dates
on which forward returns become available are tracked separately.
External builds follow the same categories for delivered files and keep their
receiver-owned index at the build root. See the [migration runbook](../../scripts/.version_patch/README.md#model-layout-in-0723).

Model Management keeps received copies separate from server originals. Use a confirmed
ticket to pack, restore, rename or renumber a server build. A compact archive retains
weights and reports, while resumed evaluation may need to rebuild intermediate data.
See [model ticket setup and recovery](../../runs/artifact_exchange/README.md#服务器模型管理工单).
