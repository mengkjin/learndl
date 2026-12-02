# Boosting Models
**Purpose:** Gradient boosting models (LightGBM, XGBoost, CatBoost, AdaBoost) for stock return prediction and factor combination, with optional Optuna hyperparameter search.
**Key source paths:** `src/res/algo/boost/`, `configs/algo/boost/`
**Depends on:** [data pipeline](data_pipeline.md), [factor engine](factor_engine.md), [project infra](project_infra.md)

---

## Core Concepts

Boosting models share the `AlgoModule` interface with NN models, making them interchangeable in the `ModelAPI` training pipeline. The central class hierarchy:

```
BasicBoostModel (abstract)           — src/res/algo/boost/util/basic_model.py
└── [concrete back-ends]             — src/res/algo/boost/booster/
    ├── Lgbm                         — lgbm.py
    ├── XgBoost                      — xgboost.py
    ├── CatBoost                     — catboost.py
    └── AdaBoost                     — ada.py

GeneralBoostModel                    — booster/general.py
    Wraps one of the concrete back-ends selected by boost_type.

OptunaBoostModel(GeneralBoostModel)  — booster/optuna.py
    Runs an Optuna study to pick best params, then delegates to GeneralBoostModel.
```

`AVAILABLE_BOOSTS` in `booster/general.py` maps string names to concrete classes:
```python
{'lgbm': Lgbm, 'ada': AdaBoost, 'xgboost': XgBoost, 'catboost': CatBoost}
```

The `boost_type` argument to `GeneralBoostModel` / `AlgoModule.get_boost()` selects the back-end.

---

## Key Classes

### `BasicBoostModel` (abstract base) — `boost/util/basic_model.py`
Defines the interface all concrete boosters implement:
- `fit(train, valid, silent)` — train; sub-classes call `boost_fit_inputs()` to normalise inputs
- `predict(x)` — return a `BoostOutput`
- `to_dict() / load_dict()` — serialisation (each sub-class stores its own native model)
- `import_data(train, valid, test)` — loads and converts to `BoostInput` via `to_boost_input()`
- `df_input(factor_data, idx, windows_len)` — walk-forward split returning `{train, valid, test}` dicts

Parameter flow:
- `DEFAULT_TRAIN_PARAM` keys are the only valid `train_param` keys (validated in `assert_param`).
- `n_bins` in `train_param` triggers categorical label conversion; automatically capped at
  `DEFAULT_CATEGORICAL_MAX_BINS` (10) for softmax objectives.

### `GeneralBoostModel` — `booster/general.py`
Thin dispatcher that splits a flat `params` dict into three namespaces:
- Keys in `BoostWeightMethod.__slots__` → `weight_param`
- Key `'verbosity'` → `fit_verbosity` (controls log frequency)
- Everything else → `train_param`

Calling the instance (`model(x)`) wraps `x` into a `BoostInput` and calls `forward()`.

### `OptunaBoostModel` — `booster/optuna.py`

Optuna wraps fit with search, then refits with the best trial parameters. The
validation scorer uses a configured validation metric when present. Otherwise
it uses mean validation RankIC or top-5% performance for rank objectives.
Trial caps are backend-specific. Persistent studies use SQLite in the supplied
study directory or under `PATH.optuna`.

## Data Contracts

`boost/util/dataset.py` defines `BoostInput`, `BoostDataset` and `BoostOutput`.
Input aligns securities, dates and features. `X()`, `Y()`, `W()`, `SECID()`
and `DATE()` expose flattened observations. `BoostDataset` adapts them to
the native backends. `BoostOutput.to_dataframe()` exports predictions and
its `ic()`, `rankic()` and `top5pct()` methods support evaluation.

### `BoostWeightMethod` — `boost/util/weight.py`
Three-axis multiplicative weight calculator:

| Axis | Param | Options | Effect |
|------|-------|---------|--------|
| Time-series | `ts_type` | `'lin'`, `'exp'`, `None` | Recent dates get higher weight |
| Cross-sectional | `cs_type` | `'top'`, `'ones'`, `None` | Top-ranked or positive-label up-weighting |
| Benchmark | `bm_type` | `'in'`, `None` | Securities in `bm_secid` get weight ×2 |

Final weight: `w = cs_weight * ts_weight * bm_weight` (element-wise, shape `(n_sample, n_date)`).

### `LgbmPlot` — `booster/lgbm.py`
Visualisation helper accessed via `lgbm_model.plot`:

| Method | Output |
|--------|--------|
| `training()` | Loss curve with best-iteration marker |
| `importance()` | Feature importance bar chart |
| `histogram(feature_idx)` | Split-value histograms |
| `tree(num_trees_list)` | Rendered tree structures |
| `shap(train)` | SHAP summary + per-feature dependence (requires `shap` package) |
| `sdt(train)` | Single-distillation tree |
| `pdp(train)` | Partial dependence plots |

All methods save to `plot_path` when configured; methods that need a path return early if it is `None`.

---

## Custom AdaBoost Implementation

`AdaBoost` in `booster/ada.py` is a fully custom implementation (not sklearn-based):

- **Input transform**: rank-percentile → integer bins `[0, n_bins-1]`; NaN → -1
- **Label transform**: tertile rank → ternary `{-1, 0, +1}`
- **`StrongLearner`**: ensemble of `WeakLearner` stumps; weights updated via `exp(-y * y_pred)`
- **`WeakLearner`**: single decision stump selected by minimum Gini impurity (weighted `sqrt(pos*neg)` sum); stores per-bin log-odds predictions
- **Predict**: mean of stump scores, z-scored by std

Training combines train+valid before fitting (no early stopping).  Only `cs_type in ['ones', None]` is supported for weight computation.

---

## Configuration

### Boost algo configs (`configs/algo/boost/`)
| File | Booster | Key Fields |
|------|---------|-----------|
| `lgbm.yaml` | LightGBM | `objective`, `linear_tree`, `learning_rate`, `num_leaves`, `num_boost_round` |
| `xgboost.yaml` | XGBoost | `objective`, `max_depth`, `learning_rate`, `num_boost_round` |
| `catboost.yaml` | CatBoost | `objective`, `max_depth`, `learning_rate`, `num_boost_round` |
| `ada.yaml` | AdaBoost | `n_learner`, `n_bins`, `max_nan_ratio` |

### Training entry

Use a matching schedule under `configs/schedule/current/` and call
`ModelAPI.schedule_model(schedule_name)`. The schedule determines the input
source, training settings and evaluation. See the [training workflow](../workflows/training_run.md).

## Common Patterns / Gotchas

- Run factor update before training `lgbm_of_factors` — it requires pre-computed factor values
- Feature importance is only available for LGBM (`lgbm_model.plot.importance()`) and implicitly for XGBoost
- Optuna search can be slow — `DEFAULT_N_TRIALS` controls the budget; reduce for quick experiments
- `BoostInput.from_dataframe` treats the **last column** as the label — column order matters
- `eval_metric: None` must be popped before CatBoost `fit()`; this is done inside `CatBoost.fit()` automatically
- XGBoost serialisation uses a temporary JSON file (no `model_to_string` API in XGBoost)
