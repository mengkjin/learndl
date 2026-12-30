# System Overview

learndl connects Chinese A-share market data, factor research, model training, portfolio evaluation and daily operations. Interactive tools and scheduled jobs call the same research facades.

## From data to portfolio

1. [Project infrastructure](modules/project_infra.md) provides machine configuration, paths, the trading calendar, storage and logging.
2. The [data pipeline](modules/data_pipeline.md) acquires raw data, publishes validated and derived tables, and prepares model input blocks. A `DataBlock` carries a tensor and its security, date and feature coordinates. Model outputs and trading reports use their own contracts.
3. The [factor engine](modules/factor_engine.md) registers calculators, publishes factor values and provides performance analysis. Research can also use [neural models](modules/nn_models.md), [boosted models](modules/boost_models.md), [genetic programming](modules/gp_strategy.md) or [experimental portfolio policies](../src/res/experimental/rl/README.md).
4. [Trading and portfolio evaluation](modules/trading.md) consumes configured signals and publishes tracking and backtest results.
5. The [API layer](modules/api_layer.md) exposes these operations to pipeline scripts, CLI, and the [project console](modules/interactive_app.md). The [daily update](workflows/daily_update.md) documents the production order.

## Repository map

| Location | Role |
| --- | --- |
| `src/proj/`, `src/shared/` | Project infrastructure and shared numerics and resources |
| `src/data/`, `src/res/` | Data, factor research, models and portfolios |
| `src/res/experimental/` | Independent genetic programming (`gp`) and reinforcement learning (`rl`) experiments |
| `src/api/`, `src/ops/` | Application interfaces, monitoring, scheduling and maintenance |
| `scripts/` | Numbered pipeline and maintenance entry points, including explicit hidden scripts |
| `runs/` | Shell launchers, service installation and operational documentation |
| `configs/algo/`, `configs/model/` | Per-algorithm and training framework settings |
| `configs/schedule/`, `configs/experience/` | Active schedules, worklists and experiment configurations |
| `configs/strategy/`, `configs/preference/` | Model/portfolio strategy settings and application preferences |
| `configs/automation/` | Operational automation configuration |
| `tests/` | Software verification |

Use `PATH` and `MACHINE` for runtime locations. Training checkpoints, datasets, logs and generated reports have separate lifecycles from the Git-tracked source and configuration.
