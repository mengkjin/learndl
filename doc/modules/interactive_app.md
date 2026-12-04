# Interactive Applications

Run the Streamlit pipeline manager from the repository root.

```bash
uv run --frozen streamlit run src/api/interactive/launch.py
```

The platform-specific launchers are `runs/launch.sh` and `runs/launch.bat`. The terminal menu uses `uv run --frozen python cli.py` and dispatches through `DirectCallHub`.

## Streamlit pipeline manager

`src/api/interactive/launch.py` calls `page_setup()` in `src/api/interactive/util/navigation.py`. That setup provides home, script structure, task queue, configuration editor, API console and developer-information pages. Script navigation discovers supported scripts from their paths and headers. A leading dot or underscore keeps an entry out of the normal script selector.

The backend under `src/api/util/backend/` parses script headers, builds subprocess tasks and records their output and status. The API Console discovers facade operations from their `[API Interaction]` blocks. See the [API layer](api_layer.md) for the dispatch boundary.

## Learndl Monitor

```bash
uv run --frozen python -m src.api.learndl_monitor
```

The local console in `src/api/learndl_monitor/` starts or reuses its detached service and publishes the browser URL. The task dashboard under `src/api/task_monitor/` provides its own launch and web API. Operational service configuration is documented at `configs/automation/README.md` and `runs/scheduling/README.md`.

The console connects directly to loopback when checking its own instance, probing local service readiness, or requesting a local storage scan. Desktop and environment proxy settings do not affect these requests.

Each console card has an Exit button. The confirmation covers the service and the subservices registered to its group. Project Archive Exit stops the archive, model preview, model management, storage insights, and archive-managed TensorBoard and Optuna dashboards, including dashboards left running when the archive was closed. Independently launched dashboards stay running. Full exit for Project Archive requires local administrator access.

Project Archive displays model files, model management and storage insights in tabs under a shared toolbar and warning bar. The pinned Instances tab controls their independent background services and groups running TensorBoard and Optuna instances by type. Start experiments from the model preview. Closing a tab leaves its service running. Tailscale guests can read model files in the browser, including HTML logs and paged PDF reports, and control managed experiment instances. Model management and opening files on the host require local administrator access. See the [artifact archive operator guide](../../runs/artifact_exchange/README.md#9-邮件档案和项目档案).

Use Open all in Instances to add tabs for the running services in a group or across all groups. Stop all shows the affected processes before stopping them. When the archive detects changes to imported project code or the packages of a managed dashboard, the warning bar offers a restart for the affected service.

Open Storage Insights from Project Archive or visit its `/storage` bookmark. The snapshot keeps its current source and reading position when switching tabs. In this view, the scan log appears when you request a rescan and collapses after the report is ready. The Scan report shows elapsed time since scan completion. At seven days (168 hours) after scan completion, the warning bar flags the displayed report and offers Rescan for the local computer. A newly synchronized revision has its own immediate notification. The collapsible Storage details contains Path search and sorting and Directory listing as sibling sections. The directory rows scroll independently of the page. Drag the bottom edge of the list to resize it. The page remembers the height, and double-clicking the edge restores the default. The local storage service uses the machine's email setting to decide whether to offer and send scan email.

The console and its native and Streamlit services use the same tab icon, derived from `PATH.template / 'img' / 'icon.png'`.
