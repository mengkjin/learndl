# Neural Network Models

Use `ModelAPI.schedule_model` for named runs and `ModelAPI.train_model` for direct module-based training. See the [training workflow](../workflows/training_run.md) for commands and resume choices.

## Configuration and inputs

- Use an active example under `configs/schedule/current/`. Schedule names are resolved by `src/proj/env/schedules.py`, and overrides are combined with the training framework settings under `configs/model/` and algorithm settings under `configs/algo/nn/`.
- `BaseModelConfig` in `src/res/model/config/base.py` resolves the parameters. `ModelConfig` in `src/res/model/config/config.py` selects stages and resume options. Its sibling modules handle schedule selection, parameter precedence, algorithm settings and architecture validation. Use the current `model.module`, label and `input` keys from a matching schedule. Keep label availability and input windows aligned to the prediction date.
- `src/res/model/data/module_data.py` loads and aligns input blocks and labels. `src/res/model/data/data_module.py` prepares training data and batches. Date windows and hidden checkpoint selection live in `lifecycle/data_plan.py` and `lifecycle/hidden_plan.py` under `src/res/model/`. Batch contracts live in `src/res/model/core/batch.py`.

## Architecture and lifecycle

[ModelComponents](../../src/res/model/composition.py) creates predictors, callbacks, loaders and metrics on demand. Training and standalone prediction share the pipeline, optimizer and compile controls in [execution](../../src/res/model/execution/). Model-specific loss and accuracy lookup follows the same [hook order](../../src/res/model/config/criteria.py) in configuration logs and evaluation.

- Neural models live under `src/res/algo/nn/model/`. For a new architecture, implement `BaseNNModel.forward_tensor(x, **kwargs)`, then add its public name and constructor path to [the registry](../../src/res/algo/registry.py). Declare nonstandard training loops and ordered inputs in `NN_CATEGORIES` and `NN_DATA_TYPES` there. Class defaults reference those entries so planning can read them without importing the network. The base class adapts `BatchInput` and unpacked tensors to this method.
- `AlgoModule.available_modules_str()` and the keys of `AlgoModule.available_modules()` use the registry metadata. Looking up a constructor loads its implementation and checks that the class is concrete. Use `AlgoModule` or `ModelAPI` to create models.
- `src/res/model/training/trainer.py` implements `ModelTrainer`. Training and evaluation callbacks live under `src/res/model/callback/`. The configured lifecycle governs dates, stage, checkpoints and evaluation.
- `src/res/model/core/model_path.py` resolves named builds and artifact paths. For checkpoint selection, exploratory training and production promotion, consult `configs/strategy/MODEL_LIFECYCLE.md`.
- Use the model comparison guide at `src/res/model/analytic/compare/README.md` to compare existing reports and optional prediction or hidden representations.

Use [model package boundaries](../architecture.md#模型分包) for new imports.
Declare a new general callback in the lazy exports of `callback/fit`, `callback/monitor` or
`callback/test`. The registry resolves the selected name and rejects ambiguous names.
Model-specific hooks remain in `callback/specific`.

## Model-defined training phases

Neural networks can opt in through [TrainingPhaseMixin](../../src/res/algo/nn/phase.py). Define `phase_specs()` with one `PhaseSpec` per name, then implement `set_phase(name)` to apply the full module policy on every entry. Use `train_only(*modules)` or `train_all()` for networks in which all parameters can ultimately be trained. These helpers clear gradients and keep frozen subtrees in evaluation mode across calls to `train()`. Models with permanently frozen teachers should explicitly preserve their own policy. Keep the default inference behavior valid when loading a plain state dict. The active phase is transient.

Use the existing `forward`, `loss` and optional `accuracy` methods for phase-dependent computations. A monitor such as `valid.common_mse` reads a component emitted by the model. Both `train` and `valid` also expose `rankic`, `total_loss` and `total_accuracy`. Choose `mode='min'` or `'max'` and declare the minimum duration, patience and minimum improvement. Set `requires_previous=True` for a phase that needs a trained representation and `can_finish=False` for an intermediate objective.

The [PhaseController](../../src/res/model/callback/fit/phase_controller.py) compares each validation result with the best result for that phase. The minimum improvement controls patience. The exact best checkpoint remains eligible for transfer even if its improvement is smaller. Optional `phase_ready(context)` can refine `context.default_ready` using read-only current metrics, best metrics, history and stale count. The controller enforces the schedule's minimum and maximum durations. Phase names may repeat, with separate counters and histories for each occurrence.

See [phase schedules](../workflows/training_run.md#training-phase-schedules) for execution rules and [AstgnnBase](../../src/res/algo/nn/model/astgnn_base.py) for a complete example.

## Daily MASTER

The [MASTER guide](master.md) covers the 24-feature baseline, Qlib Alpha158 and Alpha360 inputs, market gate, full and low-rank peer attention, matched controls and GPU test. The model accepts one daily stock cross section and one shared market row. Stocks without observed returns can supply context during fitting.

## Daily Stock JEPA

The standalone JEPA Rank model uses 41 daily observations to predict a ten-session embedding. Both return regression and capped long-only selection update its encoder through that prediction. Its paired worklist starts at version 0.8.0 and runs all rolling nodes with the JEPA loss enabled and disabled. See the [JEPA Rank training guide](stock_jepa.md#独立排序模型).

The [Stock JEPA guide](stock_jepa.md) covers the 5/20-session targets, ridge anchors, isolated return probe and two controls. The model implements [BaseNNModel](../../src/res/algo/nn/model/base.py) for both direct batches and unpacked inputs. The optimizer calls `on_optimizer_step()` on models that provide it, keeping the EMA updates outside forward passes and validation.

The [full Stock JEPA pipeline](stock_jepa_full.md) builds a 126-session sequence with 28 stock and 12 market features, then predicts a 21-session path representation. Its [training phases](../workflows/training_run.md#training-phase-schedules) fit the representation first and freeze it for return prediction. The paired control hides the revision from the return head.

## Daily ASTGNN standardized-return comparison

The original daily z5 comparison used three fresh model names. Its [worklist](../../configs/schedule/worklists/astgnn_day_z5.yaml) now lists the two evaluation retries. The schedules cover 2017-01-03 through 2026-11-12, the common evaluation endpoint of the earlier GRU comparison. Each uses 30 days of day+style, seed 42, the same sparse rolling dates, window, optimizer and stopping policy. The three modes are alpha-only MSE, four joint losses with a per-stock beta head, and the same four losses with the directed beta graph. All three schedules cap each attempt at 200 epochs in a 2,400-trading-day window. They evaluate every second rolling model date and select the best checkpoint by validation Spearman on the 5-day target. A 21-trading-day purge at the training/validation boundary keeps the longer target from overlapping validation. The alpha-only run keeps both label columns to match eligible stocks. The independent 15m and mincr schedules are outside this worklist.

The source `y_raw5@rtn_lag1_5` supplies observed T+1 to T+6 close returns. With `train.label_normalization: standardize_first`, the loader standardizes the first column across stocks independently on each date and repeats the calculation on the effective cross section. It uses the population standard deviation, preserves missing observations and leaves the processed 20-day target in its existing units for the joint projection. The alpha head predicts 5-day return z-scores.

On a nondegenerate day the zero-prediction MSE is approximately 1, independent of stock count and daily return volatility. Fit and joint residual weights are both 1. The Frobenius correlation penalty retains weight 0.1 and the beta turnover penalty retains weight 1. The first training batch of each epoch logs the zero-prediction baseline, each weighted loss, its gradient norm on the shared GRU and its cosine with the MSE gradient.

Alongside the standard 10-day basic evaluation and Top50 report, `results/z5_daily.feather` records 5-day and 10-day RankIC, MSE against the recorded test-batch z-scores, zero-forecast MSE, relative improvement and stock count on matched observations per date. For a pooled MSE improvement, weight both MSE series by stock count before taking their ratio.

### Daily ASTGNN P0 checkpoint comparison

The [P0 worklist](../../configs/schedule/worklists/astgnn_day_p0_z5.yaml) uses three fresh daily schedules with matched shared weights at initialization. Only the beta message differs across the [local beta head](../../configs/schedule/current/astgnn/astgnn_day_p0_z5_no_graph.yaml), [learned directed neighbors](../../configs/schedule/current/astgnn/astgnn_day_p0_z5_learned.yaml) and [uniform neighbors](../../configs/schedule/current/astgnn/astgnn_day_p0_z5_uniform.yaml). Both neighbor models exclude self edges and initialize the trainable gate to zero with no gate penalty.

All three use day and style over 30 trading days, seed 42 paired by node, equal weights, the standardized 5-day target and the 20-day joint explanation target. Each sparse step-2 node runs once for 80 epochs under [the fixed training budget](../workflows/training_run.md#training-phase-schedules). The public prediction uses alpha only. The beta branch affects the shared encoder through the joint losses.

Each node retains `best` by validation Spearman on the 5-day target and `last` from epoch 80 (index 79). Both enter the basic IC and detailed Top50 reports and have separate `submodel` rows in `results/z5_daily.feather`. The two rankings can coincide when the final epoch wins validation.

### Daily ASTGNN neutralized-label experiments

The [neutralized-label worklist](../../configs/schedule/worklists/astgnn_day_neutralized.yaml) starts four fresh daily builds with fit and test, using sparse mode and step 2. Beginning with `astgnn_day_z5_full`, each successive schedule changes one setting. The order is `astgnn_day_neu5_mse_full` (switch to the processed industry/size-neutralized label), `astgnn_day_neu10_mse_full` (extend that label to ten days), `astgnn_day_neu10_ccc_full` (change the alpha fit to CCC), and `astgnn_day_neu10_ccc_no_graph` (use per-stock beta factors). All keep the processed 20-day joint target. The first label is standardized on the effective cross section. Validation Spearman follows that first label. Use the common ten-day basic evaluation and the same Top50 portfolio for cross-run comparisons. Schedules with the five-day z-score target can enable the dedicated raw-return diagnostics through `model.special.astgnn_z5`.

Use the sparse lifecycle and the same date step for each schedule, for example:

```python
from src.api.pkgs import ModelAPI

ModelAPI.schedule_model(
    "astgnn_day_neu5_mse_full", short_test=False, resume=0, stage=0,
    training_mode="sparse", lifecycle_options={"step": 2},
)
```

### Daily Top50 candidates against the new GRU baseline

The [Top50 worklist](../../configs/schedule/worklists/astgnn_day_top50.yaml) uses the archived `nn@gru@gru_day_new_best@2/build20261125.074543.0`, submodel `best`, as its primary benchmark. In the historical comparison the GRU earned 29.80% annualized Top50 excess with a 44.40% maximum excess drawdown. The preceding neutralized ten-day CCC model without a graph (D) had a higher ten-day RankIC, but earned 24.77% with a 56.54% drawdown. This round tests which parts of the GRU's training transfer to the ASTGNN alpha prediction.

| Schedule | Direct comparison | Change under test |
| --- | --- | --- |
| `astgnn_day_neu10_polar` | D, `astgnn_day_neu10_ccc_no_graph` | Apply polar weights, emphasizing both tails of the ten-day label in CCC. |
| `astgnn_day_neu10_polar_mlp` | Previous row | Insert a 64-unit linear layer, LeakyReLU and 0.1 dropout before the alpha factor projection. |
| `astgnn_day_neu10_polar_mlp_top` | Previous row | Add 0.1 times SoftTopK on the first standardized label from the first epoch. |
| `astgnn_day_neu10_polar_mlp_top_graph` | Previous row | Enable the directed beta graph. Both models use the alpha prediction for stock selection. |
| `astgnn_day_z5_polar` | `astgnn_day_z5_no_graph` | Apply polar weights to the five-day standardized-return MSE. |

Polar weights follow the observed label rank. SoftTopK allocates a daily softmax portfolio using prediction scores, with temperature equal to half the cross-sectional prediction standard deviation. Its loss is the negative portfolio-weighted first label. The fixed coefficient isolates this auxiliary objective while retaining the ASTGNN joint explanation, correlation and beta stability terms. The GRU's adaptive Global2Top phase and checkpoint rules are separate mechanisms.

All five candidates use the previous daily experiment window, seed 42, 200-epoch cap, sparse mode and step 2. They select `best` by validation Spearman on the first label. The loader carries the fit-stage polar weights into both training and validation batches, so comparisons with historical equal-weight controls include the effect on checkpoint selection. Test weights are equal. Compare annualized excess **and** maximum excess drawdown on `best / univ / Top_50 / lag0` with identical costs and common dates (historical reference 2017-01-04 through 2026-11-13). Use common-date ten-day raw and neutralized RankIC and the realized return score of the top 5% to distinguish a broad ranking improvement from a head-of-book improvement.

### Incremental signals for the frozen daily GRU

The [archived daily increment worklist](../../configs/schedule/worklists/archive/astgnn_day_increment.yaml) starts with four per-stock ASTGNNs. Each uses the same 30-day day+style inputs, equal-weight alpha MSE, 20-day joint target, no beta graph, and sparse step 2. Their first labels come from the processed daily label block and are standardized again on the eligible cross-section.

| First target | Last GRU state | Last GRU state with a gated five-day change |
| --- | --- | --- |
| Ten-day industry/size-neutral return | `astgnn_day_inc_neu10` | `astgnn_day_inc_neu10_delta5` |
| Ten-day sum of risk-model residual returns | `astgnn_day_inc_res10` | `astgnn_day_inc_res10_delta5` |

The residual target is `res_lag1_10`, sourced from realized daily risk-model residuals. It is a label only. At the 96 month-ends in 2017–2024, its median within-date Spearman correlation with `std_lag1_10` was 0.735, versus 0.960 for `rtn_lag1_10` on pairwise finite stocks.

With `alpha_contrast_days: 5`, each hidden channel adds a learned signed multiple of its current value minus its mean over the five preceding states. The coefficient is the tanh of a zero-initialized parameter. This starts each paired model at the same prediction, uses only information available at the signal date, and leaves beta's readout unchanged. Zero disables the change term and preserves the existing checkpoint layout.

The last three fits are paired z5 runs. They share a fresh initialization (seed 42), the standardized five-day target from `y_raw5`, equal-weight MSE, the same twenty-day joint losses, and the historical z5 training budget. Each gets its own archive. These three schedules enable `model.special.paired_fit_seed`. The seed for data setup and each successive fit attempt derives from seed 42, the model date, the model number and the attempt stream index. Early stopping or retries at an earlier date therefore cannot change the next date’s starting weights.

| Schedule suffix | Beta update before the output layer | Extra loss |
| --- | --- | --- |
| `inc_z5_control` | Individual stock state X | 0 |
| `inc_z5_gate` | X + g A V | 0 |
| `inc_z5_gate_l2` | X + g A V | 0.01 g² |

Both gated variants initialize the shared scalar g to zero, keep the control's local beta readout initialization, and share the gate across the two window endpoints. The alpha head still consumes only the stock's own encoded state. The first training batch of each epoch logs the window-end gate, the norm ratio of gated neighbor message to local state, and the mean effective neighbor count (inverse sum of squared attention weights per stock, zero for a singleton). The z5 diagnostic also logs the cosine of the combined weighted R², correlation and turnover gradients with the MSE gradient on the shared GRU. These are sampled diagnostics. Compare the two gated candidates against the fresh paired control and its GRU blend; the archived z5 blend is a separate historical reference.

The nine [fixed readouts](../../configs/schedule/linear/gru_increment) use GRU directory 2, model 0, checkpoint `best` (`gru_day_new_best@2`, historical build `build20261125.074543.0`). Verify this build identity on the evaluation machine. One readout uses the GRU alone. Eight combine daily percentile scores with fixed weights of 80% GRU and 20% satellite, including the archived `astgnn_day_z5_no_graph` as a control. The seven fits and nine readouts have distinct model directories. Compare blends over dates where both sources exist and on their common finite stocks. The generic linear loader can otherwise return a score on a date with just one source. The two target families each select checkpoints on their own first target. All nine final readouts use the same ten-day evaluation label.

In the December increment experiment, all seven ASTGNN fits used 30 days of daily market inputs and 30 days of CNE5 style exposures. The shared encoder concatenates the two feature blocks before its input projection and GRU. The archived GRU @2 uses day inputs alone. Since the ASTGNN experiments hold style constant, the results do not isolate the effect of adding style. A paired day-only versus day+style run on the same z5 structure would isolate that input choice.

### Daily ASTGNN industry and size return decomposition

The [A/B/C worklist](../../configs/schedule/worklists/astgnn_day_base_abc.yaml) runs three independent daily GRUs registered as `astgnn_base`. Each uses 30 sessions of daily market and CNE5 style features. Eligibility uses the same signal-date industry and size exposures across all three runs. The label `z` is the adjusted close return from T+1 to T+6, standardized across eligible stocks on the signal date. The common target `c` is the equal-weight least-squares projection of `z` onto that day's industry indicators and size exposure. The stock-specific target is `z - c`. Both components retain the scale of `z`.

| Schedule | Stock-head target | Common-head target | Ranking in the test report |
| --- | --- | --- | --- |
| `astgnn_day_base_a` | Total `z` | — | Stock score (`best`) |
| `astgnn_day_base_b` | Total `z` | Common `c` | Stock score (`best`) |
| `astgnn_day_base_c` | Stock-specific `z - c` | Common `c` | Sum (`best`) and stock score (`best_stock`) |

The common head predicts an industry return from the industry's mean GRU state and a size slope from the whole date's mean GRU state. Signal-date exposures map those estimates to stocks. Realized forward returns enter only the training targets. C evaluates both rankings from a single checkpoint selected by the validation Spearman correlation of its summed score with `z`.

A keeps the original single-head training path. The [B](../../configs/schedule/current/astgnn/astgnn_day_base_b.yaml) and [C](../../configs/schedule/current/astgnn/astgnn_day_base_c.yaml) schedules use the same three phases.

| Phase | Trainable modules | Objective | Validation monitor | Min / max epochs | Patience |
| --- | --- | --- | --- | --- | --- |
| `common` | Input projection, GRU, industry and size heads | MSE against `c` | Common MSE | 10 / 40 | 10 |
| `stock` | Stock head only | MSE against B's `z` or C's `z - c` | Stock MSE | 10 / 60 | 15 |
| `joint` | All modules | Sum of equally weighted MSEs | Final score RankIC | 20 / 100 | 20 |

The stock phase holds the learned representation fixed. Joint training can change it again at 0.2 times the base learning rate. Saved B/C configurations without a phase plan retain joint training throughout.

The schedules share seed 42 with date/attempt pairing, a 2,400-session training window, a 200-epoch cap per attempt and the same chronological split and purging as the previous z5 controls. The sparse lifecycle uses step 2. Each schedule starts a fresh build with weight transfer disabled.

### Daily ASTGNN fixed-budget controls

The [D/E/F/G worklist](../../configs/schedule/worklists/astgnn_day_base_defg.yaml) runs independent daily models. Each uses seed 42, a 2,400-session window, equal weights and the same standardized five-day target as A/B/C. The [training budget](../workflows/training_run.md#training-phase-schedules) allows one attempt per node and 80 complete epochs. D/E/F retain the same day, industry and style eligibility rules and rank on the stock head trained on total `z`. The component switch changes supervision only. Size remains an encoder input even in E.

| Schedule | Auxiliary supervision or graph | Training |
| --- | --- | --- |
| [D](../../configs/schedule/current/astgnn/astgnn_day_base_d.yaml) | B's industry and size projection, with both common heads | Joint from the first epoch |
| [E](../../configs/schedule/current/astgnn/astgnn_day_base_e.yaml) | Industry mean of `z`, predicted from the industry's mean hidden state | 16 common, 32 stock, 32 joint |
| [F](../../configs/schedule/current/astgnn/astgnn_day_base_f.yaml) | Projection of `z` onto cross-sectionally centered size, with a single slope predicted from the market mean hidden state | Same as E |
| [G](../../configs/schedule/current/astgnn/astgnn_day_base_g.yaml) | Gated z5 with equal weights on every other stock and a separate 20-day joint explanation label | Joint from the first epoch |

E and F carry forward the best validation MSE checkpoint from each pretraining phase, freeze the representation during the stock phase and use 0.2 times the base learning rate in joint training. A constant size exposure produces zero size signal. G keeps the original gated model's day and style inputs, beta readout, trainable scalar gate and zero gate penalty. It computes the mean of other stocks' projected values by subtracting the current stock from the sum. There is no neighbor contribution for a singleton. The same layer processes both endpoints. The learned graph remains the default for prior schedules.
