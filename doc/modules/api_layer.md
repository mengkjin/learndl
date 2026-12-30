# API Layer — `src/api/`

**Purpose:** Research facades, command dispatch, interactive execution and monitoring.

**Depends on:** [project infra](project_infra.md), [data pipeline](data_pipeline.md), [factor engine](factor_engine.md), [nn models](nn_models.md), [trading](trading.md)

---

## Package Layout

```
src/api/
├── pkgs/                 # Research API facades (stable script/import surface)
│   ├── data.py           # DataAPI
│   ├── factor.py         # FactorAPI
│   ├── model.py          # ModelAPI
│   ├── trading.py        # TradingAPI
│   ├── summary.py        # SummaryAPI
│   ├── update.py         # UpdateAPI
│   ├── notification.py   # NotificationAPI
│   ├── dashboard.py      # DashboardAPI, TSBoardAPI, OptunaDBAPI
│   ├── storage.py        # create_storage_report for console and CLI
│   └── test.py           # TestAPI
├── interaction/          # Prompts, session state, history and dashboard selection
├── cli/                   # DirectCall operations
│   ├── app.py            # LaunchLearndlMonitor, LaunchTaskMonitor
│   ├── computer.py       # Machine / environment helpers
│   ├── data.py           # Data pipeline one-offs (e.g. ReconstructPreprocessedData)
│   ├── files.py          # Git, model archive, log cleanup, WezTerm config
│   ├── research.py       # Single-model schedule training
│   └── source_code.py    # Dependency checks, code hygiene
├── web/                  # Access checks, warnings, restart controls and shared page assets
├── learndl_monitor/      # Local web console and service manager
├── task_monitor/         # Task dashboard and web API
└── contract.py           # APIEndpoint discovery and [API Interaction] schema
```

---

## Import Conventions

Business entry points and the console can use shared prompts without loading terminal commands. The [interaction package](../../src/api/interaction/) depends on neither `cli` nor `pkgs`. For command-specific script forms use `src.api.cli.script_params.prompt_script_kwargs`. See [calling services without a menu](interactive_app.md#calling-services-without-a-menu).

| Use case | Import |
|----------|--------|
| Pipeline scripts & notebooks | `from src.api.pkgs import DataAPI, ModelAPI, …` |
| Shared prompts | `from src.api.interaction.ask import AskFor` |
| Storage report | `from src.api.pkgs.storage import create_storage_report` |
| One-off CLI actions | `from src.api.cli.files import ArchiveCurrentModel` |
| Launch the terminal menu | `python -m src.ops.launcher cli` |
| Endpoint schema | `from src.api.contract import APIEndpoint` |

> **Migration note:** Old paths `from src.api.data import DataAPI` and
> `from src.api.model import ModelAPI` are replaced by `from src.api.pkgs import …`.

---

## `pkgs/` — Research Facades

Thin wrappers over `src/data/`, `src/res/`, and related internals. Exported from
`src.api.pkgs`:

| Module | Class | Role |
|--------|-------|------|
| `data.py` | `DataAPI` | Data download, preprocessing, risk-model update |
| `factor.py` | `FactorAPI` | Factor updates and performance analysis |
| `model.py` | `ModelAPI` | Train, schedule, test, predict |
| `trading.py` | `TradingAPI` | Tracking update, backtest, analyze |
| `summary.py` | `SummaryAPI` | Account and model performance summaries |
| `update.py` | `UpdateAPI` | Orchestrated multi-step update pipeline |
| `notification.py` | `NotificationAPI` | Email / alert dispatch |
| `dashboard.py` | `DashboardAPI`, `TSBoardAPI`, `OptunaDBAPI` | TensorBoard, Optuna, dashboards |

Methods with a `[API Interaction]:` docstring block (see `contract.py`)
retain structured metadata for in-process callers.

---

## `cli/` — DirectCall Operations

Subclass `DirectCall` (`src.api.cli.base`) for imperative, often interactive
operations launched from the terminal menu or `DirectCall.go()`:

```python
from src.api.cli.app import LaunchLearndlMonitor
LaunchLearndlMonitor.go()
```

| Module | Examples |
|--------|----------|
| `app.py` | `LaunchLearndlMonitor`, `LaunchTaskMonitor` |
| `files.py` | `ArchiveCurrentModel`, `ClearOutdatedCatcherLogs`, `ReplaceWeztermConfig` |
| `research.py` | `ScheduleModel` |
| `data.py` | `ReconstructPreprocessedData` |
| `source_code.py` | `CheckDependencyVersion`, `CheckCodeIssues` |
| `computer.py` | Machine-specific helpers |

---

## Task Execution

The CLI and Task Center use `src.ops.tasks` for script discovery, task persistence and subprocess recording. Business facades use `src.ops.tasks.update_records` to record update outcomes.

| Class | File | Role |
|-------|------|------|
| `PathItem` | `script.py` | Script/folder discovery under `PATH.scpt` |
| `ScriptHeader`, `ScriptParamInput` | `script_header.py` | Parse the header and normalize parameter declarations |
| `ScriptParamSchema` | `param_schema.py` | Merge header metadata and signature defaults |
| `ScriptRunner` | `script.py` | Build tasks, preview commands, expose params |
| `TaskDatabase` | `database.py` | SQLite persistence for tasks |
| `TaskQueue` | `queue.py` | In-memory ordered task list with filters |
| `TaskItem` | `item.py` | Single subprocess task (run, kill, status) |
| `BackendTaskRecorder` | `recorder.py` | Capture stdout/stderr of subprocesses |

A new script execution reserves its ID and queue entry in one write transaction. Distinct arguments submitted in the same second receive an ID suffix such as `@2`. Duplicate submissions are reported with the original task ID.

Stop active tasks before restoring the interactive task history. Restore uses one SQLite write transaction and keeps both the selected backup and a snapshot of the live database before restoration. An invalid backup or interrupted write leaves the existing history intact.

### API Endpoint Contract

`src.api.contract` reads `[API Interaction]:` YAML from docstrings and exposes the operation schema. `APIEndpoint.iter_with_schema(exposed=True)` lists annotated operations.

## Entry Points

| Command | Target |
|---------|--------|
| `python -m src.ops.launcher cli` | Terminal menu via `DirectCallHub` |
| `python -m src.api.learndl_monitor` | Project Console |
| `python -m src.ops.launcher compare-models --help` | Standalone model comparison |

---

`python cli.py` and `python -m src.api.cli` start the terminal menu. Use the [v0.8.0 path table](../architecture.md#第七阶段路径对照) to update external imports.

## Design Patterns

| Pattern | Where |
|---------|-------|
| Facade | `pkgs/*` — stable surface over `src/res/` and `src/data/` |
| DirectCall | `cli/*` — imperative ops with `go()` / `run()` |
| Endpoint contract | `[API Interaction]` docstrings + `APIEndpoint` discovery |
