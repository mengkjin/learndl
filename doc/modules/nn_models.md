# Neural Network Models

Use `ModelAPI.schedule_model` for named runs and `ModelAPI.train_model` for direct module-based training. See the [training workflow](../workflows/training_run.md) for commands and resume choices.

## Configuration and inputs

- Use an active example under `configs/schedule/current/`. Schedule names are resolved by `src/proj/env/schedules.py`, and overrides are combined with the training framework settings under `configs/model/` and algorithm settings under `configs/algo/nn/`.
- `src/res/model/util/config/config.py` owns schedule and model configuration. Use the current `model.module`, label and `input` keys from a matching schedule. Keep label availability and input windows aligned to the prediction date.
- `src/res/model/util/data/module_data.py` loads and aligns input blocks and labels. `src/res/model/util/data/data_module.py` prepares training data and batches. Batch contracts live in `src/res/model/util/core/batch.py`.

## Architecture and lifecycle

- Neural models live under `src/res/algo/nn/model/`, with shared layers, losses and optimizers under the same package. For a new architecture, follow the `BaseNNModel` contract and existing registration patterns.
- `src/res/model/model_module/application/trainer.py` implements `ModelTrainer`. Training and evaluation callbacks live under `src/res/model/callback/`. The configured lifecycle governs dates, stage, checkpoints and evaluation.
- `src/res/model/util/core/model_path.py` resolves named builds and artifact paths. For checkpoint selection, exploratory training and production promotion, consult `configs/strategy/MODEL_LIFECYCLE.md`.
- Use the model comparison guide at `src/res/model/analytic/compare/README.md` to compare existing reports and optional prediction or hidden representations.

## Daily ASTGNN standardized-return comparison

The original daily z5 comparison used three fresh model names. Its [worklist](../../configs/schedule/worklists/astgnn_day_z5.yaml) now lists the two evaluation retries. The schedules cover 2017-01-03 through 2026-11-12, the common evaluation endpoint of the earlier GRU comparison. Each uses 30 days of day+style, seed 42, the same sparse rolling dates, window, optimizer and stopping policy. The three modes are alpha-only MSE, four joint losses with a per-stock beta head, and the same four losses with the directed beta graph. All three schedules cap each attempt at 200 epochs in a 2,400-trading-day window. They evaluate every second rolling model date and select the best checkpoint by validation Spearman on the 5-day target. A 21-trading-day purge at the training/validation boundary keeps the longer target from overlapping validation. The alpha-only run keeps both label columns to match eligible stocks. The independent 15m and mincr schedules are outside this worklist.

The source `y_raw5@rtn_lag1_5` supplies observed T+1 to T+6 close returns. With `train.label_normalization: standardize_first`, the loader standardizes the first column across stocks independently on each date and repeats the calculation on the effective cross section. It uses the population standard deviation, preserves missing observations and leaves the processed 20-day target in its existing units for the joint projection. The alpha head predicts 5-day return z-scores.

On a nondegenerate day the zero-prediction MSE is approximately 1, independent of stock count and daily return volatility. Fit and joint residual weights are both 1. The Frobenius correlation penalty retains weight 0.1 and the beta turnover penalty retains weight 1. The first training batch of each epoch logs the zero-prediction baseline, each weighted loss, its gradient norm on the shared GRU and its cosine with the MSE gradient.

Alongside the standard 10-day basic evaluation and Top50 report, `results/z5_daily.feather` records 5-day and 10-day RankIC, MSE against the recorded test-batch z-scores, zero-forecast MSE, relative improvement and stock count on matched observations per date. For a pooled MSE improvement, weight both MSE series by stock count before taking their ratio.

### Daily ASTGNN neutralized-label experiments

The [neutralized-label worklist](../../configs/schedule/worklists/astgnn_day_neutralized.yaml) starts four fresh daily builds with fit and test, using sparse mode and step 2. Beginning with `astgnn_day_z5_full`, each successive schedule changes one setting. The order is `astgnn_day_neu5_mse_full` (switch to the processed industry/size-neutralized label), `astgnn_day_neu10_mse_full` (extend that label to ten days), `astgnn_day_neu10_ccc_full` (change the alpha fit to CCC), and `astgnn_day_neu10_ccc_no_graph` (use per-stock beta factors). All keep the processed 20-day joint target. The first label is standardized on the effective cross section. Validation Spearman follows that first label. Use the common ten-day basic evaluation and the same Top50 portfolio for cross-run comparisons. The five-day raw-return diagnostics apply only to the earlier z5 schedules.

Use the sparse lifecycle and the same date step for each schedule, for example:

```python
from src.api.pkgs.model import ModelAPI

ModelAPI.schedule_model(
    "astgnn_day_neu5_mse_full", short_test=False, resume=0, stage=0,
    training_mode="sparse", lifecycle_options={"step": 2},
)
```
