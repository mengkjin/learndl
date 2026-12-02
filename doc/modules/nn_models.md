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
