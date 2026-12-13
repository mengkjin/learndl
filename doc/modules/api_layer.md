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
│   └── test.py           # TestAPI
├── calls/                # DirectCall operations
│   ├── app.py            # LaunchApp, KillAndRebootApp
│   ├── computer.py       # Machine / environment helpers
│   ├── data.py           # Data pipeline one-offs (e.g. ReconstructPreprocessedData)
│   ├── files.py          # Git, model archive, log cleanup, WezTerm config
│   ├── research.py       # Schedule training lists, config validation
│   └── source_code.py    # Dependency checks, code hygiene
├── interactive/          # Streamlit app (see [interactive app](interactive_app.md))
│   ├── launch.py         # App entry point
│   ├── util/             # Session control, navigation, control panel, quick calls
│   └── pages/            # Streamlit screens
├── learndl_monitor/     # Local web console and service manager
├── task_monitor/        # Task dashboard and web API
└── util/                 # Shared API infrastructure
    ├── backend/          # ScriptRunner, TaskDatabase, TaskQueue, BackendTaskRecorder
    ├── st_frontend/      # Reusable Streamlit widgets (ParamInputsForm, YAML editor, …)
    ├── contract.py       # APIEndpoint discovery, [API Interaction] schema
    ├── direct_call.py    # DirectCall ABC
    └── wrapper.py        # wrap_update / print_update_records for pkgs
```

---

## Import Conventions

| Use case | Import |
|----------|--------|
| Pipeline scripts & notebooks | `from src.api.pkgs import DataAPI, ModelAPI, …` |
| One-off CLI / UI quick actions | `from src.api.calls.files import ArchiveCurrentModel` |
| Launch Streamlit from shell | `uv run --frozen streamlit run src/api/interactive/launch.py` |
| API console / endpoint adapter | `from src.api.util import APIEndpoint` |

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

Methods with a `[API Interaction]:` docstring block (see `util/contract.py`)
can be discovered and run from the interactive **API Console** page.

---

## `calls/` — DirectCall Operations

Subclass `DirectCall` (`util/direct_call.py`) for imperative, often interactive
operations launched from the UI quick-call buttons or `DirectCall.go()`:

```python
from src.api.calls.app import LaunchApp
LaunchApp.go()   # opens Streamlit via Shell.open
```

| Module | Examples |
|--------|----------|
| `app.py` | `LaunchApp`, `KillAndRebootApp` |
| `files.py` | `ArchiveCurrentModel`, `ClearOutdatedCatcherLogs`, `ReplaceWeztermConfig` |
| `research.py` | `CarryOutScheduleModelList`, `CheckAllConfigFiles` |
| `data.py` | `ReconstructPreprocessedData` |
| `source_code.py` | `CheckDependencyVersion`, `CheckCodeIssues` |
| `computer.py` | Machine-specific helpers |

---

## `util/` — Shared Infrastructure

### `util/backend/`

Used by both the Streamlit app and API-adapter scripts.

| Class | File | Role |
|-------|------|------|
| `PathItem` | `script.py` | Script/folder discovery under `PATH.scpt` |
| `ScriptHeader` | `script.py` | YAML header parsed from script comment block |
| `ScriptRunner` | `script.py` | Build tasks, preview commands, expose params |
| `TaskDatabase` | `task.py` | SQLite persistence for tasks |
| `TaskQueue` | `task.py` | In-memory ordered task list with filters |
| `TaskItem` | `task.py` | Single subprocess task (run, kill, status) |
| `BackendTaskRecorder` | `recorder.py` | Capture stdout/stderr of subprocesses |

### `util/contract.py` — API Endpoint Contract

Parses `[API Interaction]:` YAML blocks in docstrings. Enforces roles, risk
level, lock numbers, platform disables, execution time, and memory usage.
`APIEndpoint.iter_with_schema(exposed=True)` drives the API Console browser.

### `util/st_frontend/`

Reusable Streamlit primitives shared by the interactive app and endpoint forms:
`ParamInputsForm`, `YAMLFileEditor`, `FilePreviewer`, `SacBoundButton`, etc.

---

## Entry Points

| Command | Target |
|---------|--------|
| `python -m src.automation.launcher cli` | Terminal menu via `DirectCallHub` |
| `python -m src.automation.launcher streamlit` | Streamlit pipeline manager |
| `python -m src.automation.launcher compare-models --help` | Standalone model comparison |
| `scripts/.core/0.run_api_endpoint.py` | In-process / queued execution of `APIEndpoint` callables |

---

The legacy entry points `python cli.py` and `uv run --frozen streamlit run src/api/interactive/launch.py` remain available.

## Design Patterns

| Pattern | Where |
|---------|-------|
| Facade | `pkgs/*` — stable surface over `src/res/` and `src/data/` |
| DirectCall | `calls/*` — imperative ops with `go()` / `run()` |
| Endpoint contract | `[API Interaction]` docstrings + `APIEndpoint` discovery |
| Singleton | `SessionControl` (`SC`), `get_cached_task_db` in interactive app |
| `@ScriptTool` bridge | Scripts run via `TaskItem` → same queue as interactive UI |
