# CLI and Project Console

Start the terminal menu with `python -m src.ops.launcher cli`, `bash runs/launch.sh` on macOS or Linux, or `runs/launch.bat` on Windows. The [launcher guide](../../runs/README.md#启动入口) covers interpreter selection and scheduled entry points.

Pipeline headers declare a string parameter and an optional dynamic choice source. For example, set `type: str` and `choices: schedules` for a schedule name. Supported sources are `modules`, `schedules`, `linear_schedules`, `models`, `factors`, `trackingports`, `backtestports`. The CLI reads current choices and checks the selected value again before submitting. The seven legacy `Options.available_*()` declarations still work as static aliases. Python scripts that imported the removed `Options` class should call the underlying domain queries. The CLI no longer uses `options_cache.json`.

### Calling services without a menu

The CLI and console share [create_storage_report](../../src/api/pkgs/storage.py). Callers supply the output and mail options. Scanning does not import CLI commands.
[DashboardAPI](../../src/api/pkgs/dashboard.py) accepts `optuna_dashboard(db_path=...)` and `tensorboard(log_dir=...)`. Omit the path to use the existing chooser. Optuna requires an existing SQLite file. Missing files, invalid headers and unsuccessful launcher exits raise errors. The launcher does not create a new database. Reusable prompts and session state live in [interaction](../../src/api/interaction/). Script forms remain in [cli/script_params.py](../../src/api/cli/script_params.py).

The console reads [experiment sources](../../src/api/learndl_monitor/experiment_sources.py) and manages [instances](../../src/api/learndl_monitor/instances.py) independently of the HTTP handler. Its desktop upgrade command still runs in a fresh process. The [worker](../../src/ops/scheduling/desktop_upgrade.py) rechecks the live preference before changing the checkout.

### Shared monitor components

Both applications use [web](../../src/api/web/) for access checks, warning payloads, service activity locks, restart controls and source change detection. Register common URLs in [page_assets.py](../../src/api/web/page_assets.py) and console-only URLs in [console_assets.py](../../src/api/learndl_monitor/console_assets.py). The task port serves the six common asset URLs. Use the console port for the archive, PDF viewer, comparison and storage resources. Restart existing console and task processes when deploying the moved Python modules and asset files. Page URLs and launch commands stay the same.

## Pipeline scripts and training

**Run Pipeline Script** opens a pane for selecting numbered scripts and reviewing the parameter form. The form reads YAML header defaults and the script signature, refreshes dynamic options, and supports individual edits, restoring defaults, and preview. Only **Run script** submits the task. Choose session reuse to recall business parameters for the same script. The pane discards recalled values when it closes and always uses current defaults for execution IDs and sensitive fields.

Use **Train Schedule Model** for one model. The installed scheduler runs the automatic worklist, and Project Console and Task Center show running jobs, remote research receipts and historical outputs. Model comparison remains available with `python -m src.ops.launcher compare-models --help`.

v0.8.0 retires the Streamlit workbench, its API, editor and manual worklist screens, and the generic `0.run_api_endpoint.py` launcher. Update old bookmarks and external launchers to the tools above. Task history remains in its SQLite database.

### 脚本头与入口

用 `python -m src.ops.launcher cli` 打开终端菜单，用 `python -m src.api.learndl_monitor` 打开项目控制台和任务中心。选择器列出编号流水线脚本，隐藏以 `.` 或 `_` 开头的文件及目录。自带参数解析器的脚本可在头部声明 `entrypoint: standalone` 并使用专用命令。

向终端菜单开放的每个编号流水线脚本都须以 `#` 注释形式提供 YAML 头，以空行结束，能由 [ScriptHeader.read_from_file()](../../src/ops/tasks/script_header.py) 解析。用 `@ScriptTool(task_name)` 装饰 `main()`，接入任务跟踪、锁和邮件。下面是使用动态调度选项的示例。

```python
# coding: utf-8
# author: 维护者
# date: 2026-12-25
# description: 查看调度参数
# content: 按当前调度名称查询配置
# email: False
# mode: shell
# parameters:
#   schedule_name:
#       type: str
#       choices: schedules
#       desc: 调度名称
#       required: True
#       sensitive: False

@ScriptTool(task_name)
def main(schedule_name: str):
    ...
```

`date` 用 YYYY-MM-DD，`mode` 取 `shell` 或 `os`。参数 `type` 可用 `str`、`int`、`float`、`bool` 或固定选项列表如 `[opt1, opt2]`。按需设 `default`，凭据等私密参数设 `sensitive: True`。`email`、`required`、`sensitive` 均为布尔值。字符串可声明 `choices`，按需查询、提交前复核，兼容上文七个旧选项别名。参数回忆仅在当前流水线面板显式启用。

### 任务状态与操作契约

任务中心从 `src.ops.tasks.snapshots` 取得任务和执行证据，在 `TaskMonitorRepository` 中完成界面查询。后台采样、日志分卷、远程归档和补丁进度均直接使用运维模块。新增页面复用现有分页和筛选入口，后台任务只依赖下层服务，详见[任务与运维边界](../architecture.md#任务与运维边界)。

- [财务隔离回放](../../configs/automation/README.md#财务版本隔离回放)预检按 `work_progress` 显示已检查分区和总分区，当前证券由 `item` 显示。仅收到旧版 `isolated_checkpoints` 时仍显示阶段和检查点。计算阶段收到完整指标后再显示速度、覆盖率及内存，日期范围和进程动态可独立缺省。进程活动更新不延长安全检查点的超时期限。

- 提交时先生成启动命令，然后在一个 SQLite 事务里保存执行记录和队列关联。事务提交后才更新页面缓存。复制预览命令到终端执行时，脚本记录器会登记新的执行 ID。同一脚本在同一秒提交两次时，原执行及其队列位置仍可读取。
- 数据库使用 `starting`、`running`、`complete`、`error`、`killed`、`paused` 和 `skipped`。前两种状态属于活跃执行，监控查询将它们纳入运行中筛选。脚本记录器登记 PID 和启动时间。页面刷新和 Watchdog 调用同一套收敛逻辑，优先重放已持久化的完成记录，再凭进程身份判断异常退出。
- 脚本启动时在同一事务写入独立的 `task_launch` 表，按任务 ID 和启动时间读取，删除历史时一并清理。原 `task_records` 列不变。调度器、空闲训练和 Autofix 启动进程时分别保存 `launch` 到原运行记录。采样记录正式版本、实验序号、展示版本、完整 Git HEAD 和工作区是否有改动。Git 不可用、提交变化或版本无效时保留缺口。该记录描述启动时的工作区，不能证明运行期间文件未变化。
- 远程发布的索引、清单和归档摘要保留启动证据。新旧进程可分步更新，旧任务无需迁移，旧发布端可能略过新字段。查验时核对实际启动进程、父子记录与对应归档，见[旁路观察](../debug/shadow.md)。
- 停止操作核验 PID 和进程创建时间。受调度器监管的执行使用进程组停止。移出队列只删除关联。删除历史会在事务中复核执行已结束，再移除记录、队列关联和输出引用。任务 ID、状态值与 SQLite 表沿用现有格式。

## Learndl Monitor

```bash
uv run --frozen python -m src.api.learndl_monitor
```

The **Learndl Monitor** terminal menu option restarts the controller and Project Console before opening the browser. Running tasks, background page services and experiment instances continue. To do the same from a server shell, run `uv run --frozen python -m src.api.learndl_monitor --restart --no-browser` from the checkout. The controller can reject a restart while another service operation or a local upgrade is active.

The command without `--restart` reuses a responding controller. The controller homepage at port 8500 starts Project Console on demand at port 8505. The existing private Tailscale homepage follows the same route. If startup fails, the controller shows an error and a link to retry. When an Archive process is alive but unresponsive, a local administrator can follow **Recover Project Console** from the waiting page or open `/?recovery=1`, check the displayed PID and confirm the restart. The controller verifies the PID and process creation time before stopping it. Operational service configuration is documented at [automation configuration](../../configs/automation/README.md) and in the [scheduling guide](../../runs/scheduling/README.md).

If a legacy controller does not accept a restart, on Linux use `ss -ltnp 'sport = :8500'` to find the listener. Verify its command with `ps -p PID -o pid=,args=` and its checkout with `readlink /proc/PID/cwd`. After confirming it is the checkout's `src.api.learndl_monitor --serve` process and no upgrade is underway, run `kill -TERM PID`. Check that the port is free, then run the server restart command from the current checkout.

Project Console includes Task Center, Mail Archive, Model Preview, Model Management, Model Compare and Storage Insights. Task Center retains running and finished tasks, local and remote sources, log history, report download and confirmation before termination. Mail Archive retains browser previews, attachments, marking and administrator batch management. The former standalone addresses redirect to the corresponding archive tabs and carry their filters. Project Console warnings and Model Management show automatic model dependency cycles and production hidden input changes. The desktop reads the server's last published warning snapshot. Project Console reads local model health and dependency snapshots and lists TensorBoard archives without loading the training package.

In Project Management, use Server overview to switch between synced servers. The overview shows the checkout and upstream commits, installation evidence, queue counts, GPU observations and the last backup report. Each source carries its own timestamp. A snapshot older than 60 seconds is marked as waiting, and one older than 180 seconds is marked as expired. The queue and GPU displays describe the recorded time. Task Center and the version panel provide the corresponding details. Mobile guests can view the overview with restricted fields. When a remote publisher advertises inspection and matches the administrator's local pairing, **Inspect server** can request a signed summary. If a receipt is pending, the same control checks the original request. A newer signed observation updates that server's overview.

When the server has pulled the code and needs a Watchdog installation, expand **Watchdog installation needs approval** in the warning bar. On the registered Mac, choose **Authorize in Terminal** to review the pinned changes and authenticate in a separate Terminal.app SSH session. The page never requests a password. The warning follows the server receipt through registration, waiting, installation and verification. Guests see status only. See the [Watchdog authorization guide](../../configs/automation/README.md#仅授权远程-watchdog-安装) for prerequisites and recovery.

Task Center uses the same category keys in both languages. Non-production
updates use `non_production_model_update` and RL experiments and their resumes
use `rl_experiment`. The browser adds the RL keyword once to saved lists with
room for it. Finished production updates show the model names available in the
run log, with multiple names on the same batch. In Settings, the category
view can sort alphabetically with Other at the end, by the latest completion
in the filtered list (latest start in Running), or by a custom order saved in
the browser. Keyword order determines which category wins when several match.

Model Preview opens `basic_test.tar` and `detailed_alpha_data.tar` in the
worksheet viewer. Select a sheet to see its header and sample rows. The full
Feather bundle is available through Download.

Task Center → Running shows the latest 16 KiB of output for each running version patch on the selected computers. Each entry identifies the host, patch, attempt and sample time. Remote output refreshes through the patch snapshot. For the complete output, follow the attempt’s `log_path` on the executing host.

The collapsible Watchdog business schedule above the Task Center filters in Running follows the selected computers. It shows the last successful completion and next scheduled trigger for daily, weekly, production model and nightly updates. Continuous maintenance and idle model training start when eligible. Expand training for the last completed model or schedule, queued requests and pending worklist entries. Expand maintenance for its checkpoint and recent notices with delivery states and log excerpts. Older publishers still show their maintenance summaries. The Mail Archive retains the full log for notices that include an attachment. See the [maintenance runbook](../../configs/automation/README.md#continuous-data-maintenance).

During parallel factor replay, the expanded maintenance row shows each
worker's process ID and current calculation, with recent warnings and
errors. Worker activity can advance between safe checkpoints. Use the
checkpoint and confirmed item count to check durable progress.

Common bookmarks on Project Console include `/tasks?mode=finished` for finished tasks, `/tasks?computer=remote` for remote tasks, `/mail?mode=manage` for administrator mail management, and `/settings` for settings. Existing source, run and build filters travel with the redirect from the former service address.

Open Project Management from the header or visit `/project-status`. The former `/instances` bookmark opens the same tab. Versions and patches shows the code and applied data versions, Git branch and commit, commit time, last local HEAD reflog change, and pending patch IDs and filenames. The platform server shows its local version directly. On other computers, the server row uses the Syncthing `version-patch.json` snapshot from `remote_monitor`. A sample older than 60 seconds is marked stale. Older publishers still provide the patch summary, with Git and full patch details available when the server publisher runs the updated code.

Project Management groups Computer status, Service maintenance, Versions and patches, Watchdog, and Runtime logs in that order. Each section can be collapsed. Service maintenance places controls for restarting services and stopping the archive above the Running instances list. Guests can view computer status and versions and use the instance actions permitted for their role. Local administrators can use the global maintenance controls and choose a service to read under Runtime logs, which starts collapsed.

On the platform server, Watchdog shows its most recent heartbeat and pending installation changes. Registered services and internal checks are grouped by purpose under Project operations and Business tasks. Each row explains what it does and shows its last observed execution state. Expand a row for unit names, timers, and exit times. Calendar registration and queue execution share a row for each scheduled task. The raw service and check counts reflect the installed registry. Other computers show a read-only preview of the server configuration from their checkout, including service descriptions, unit names and timers. Live execution state and pending installation changes are available on the server.

Server-local administrators can pause business tasks, automatic system updates, or both from this section. Each scope shows its own deadline and resume action. Pausing both preserves each later existing deadline. Guests can read those deadlines. The web and CLI controls use the same scheduler state and admission rules. See the [operator runbook](../../configs/automation/README.md#临时暂停-watchdog-自动任务).

The gear opens Settings with language, preview layout, navigation visibility and order, task preferences, and experiment limits. Computer status shows host CPU, memory, disk and available GPU readings, with a separate CPU and RSS breakdown for Project Console and its running services. The service table counts 100% CPU as one logical core and sums the resident memory of each service's process tree. Supported browsers also show a JavaScript heap estimate separately. Open the Syncthing management page from Other Services.

In Project Management, choose a server under **Server overview** and open **GPU Compute**. Select a device and the last 24 hours, 7 days or 30 days ending at the last completed hour. Times are displayed in Shanghai time. The view shows coverage, time-weighted utilization, peak VRAM and the time attributed to one run, shared runs, no compute process, an unknown owner or missing observations. The recent trend includes the current partial hour. Select an hour for visible run IDs, phases and missing-data reasons. Guest views omit run IDs. Historical files are read when the section is open.

On a paired server, **Remote research** opens approved one-shot training, research pause and checkpoint yield, stop previews, IC comparisons and managed-run diagnostics. Check the original receipt before resubmitting a request after a disconnect. A stop preview requires individual confirmation on the server. IC comparison uses the two exact builds and their saved reports. Diagnostics deliver bounded event codes. The console exposes a completed report only after its local receipt is verified.

The Project Management button remains available as services start and stop. Use the active tab's left and right arrows to reorder open tabs. Refreshing the browser keeps open tabs, their order and the selected tab in the current browser tab. Experiment tabs reconnect to instances that are still running. Running instances contains the bulk controls and shows single-instance services as compact rows. TensorBoard and Optuna each have a group with their own bulk controls. Start a new model experiment from Model Preview. Closing a tab leaves its service running. Stopping an instance closes its associated archive tab. Full exit stops the managed page services and archive-managed TensorBoard and Optuna instances. After exit, the controller shows a stopped page with a link to reopen Project Console.

The warning bar groups imported code changes across running services and managed dashboards. Local administrators can confirm the affected processes for a single restart batch. The controller restarts children first, then Project Console, and keeps per-process results and failed-target retry above the tabs after reconnection. Open console tabs refresh when their replacement service is ready. When Project Console itself comes back, the browser reloads the current page and restores the open tabs. Dismissing a result remembers that batch in the browser across reloads and new tabs.

In Model Management, **Show more columns** adds the saved model count, distinct checkpoint dates, submodels, and input types and details. Filters and cells show model identifiers and configuration values as stored in either language. **View** opens the build's saved model and algorithm configuration when available. Short lists and mappings fit on one line, and larger values can be expanded. Hover a cell to read its full value, drag column dividers to resize them, and scroll the table horizontally to reach later columns.

Expand **Service code changed** to see why automatic restart is waiting. Project Console groups services with the same reason and checks each process identity before showing a service-specific status. If the controller predates status reporting, restart **Learndl Monitor** from the terminal menu once.

Once Git reports a clean checkout for 30 seconds, the controller on port 8500 automatically restarts running page services whose imported source content differs from their startup snapshot. Staged, unstaged and untracked changes keep restart manual. Ignored files do not affect the check. The controller waits for upgrades, patches, installations and active service operations. Closed services stay closed. Older workers and detached experiment dashboards retain their manual restart controls. A failed automated restart is reported once per process and checkout revision, with manual retry available.

On an unmanaged desktop, a local administrator can enable Local automatic upgrades in Settings. The option is off by default. Keep the controller running. A checkout that stays clean for 30 seconds can check its configured upstream every ten minutes. Only fast-forward updates are installed. Staged, unstaged or untracked changes, a diverged branch, and active maintenance defer the update. A fresh process verifies the checkout and processes outstanding local version patches even when the network is unavailable. Real patches wait for normal maintenance admission, and a failed patch requires manual retry. The controller waits for verification before restarting affected services. Disable the option to stop new automatic work and cancel a queued automatic patch request.

Task Center warns when a remote task list is more than three minutes old. A running patch with a progress sample from the last three minutes, or a successful patch completed within that window, shows a status note while the task list catches up. Mail Archive flags unreadable manifests and missing archived files, with links to affected batches and readable mail.

Tailscale guests can read task output, confirm task termination, preview and mark mail, compare models and control managed dashboards. Host file operations, model management, mail batch operations, shared navigation settings, global restarts, upgrades and external service management require a local administrator. See the [artifact archive operator guide](../../runs/artifact_exchange/README.md#9-邮件档案和项目控制台).

Open Model Compare in Project Console to select local or synchronized builds and compare cumulative IC, Top50 returns, key metrics and training summaries. See the [model comparison guide](../../src/res/model/analytic/compare/README.md#项目控制台).

Open Storage Insights from Project Console or visit its `/storage` bookmark. The snapshot keeps its current source and reading position when switching tabs. In this view, the scan log appears when you request a rescan and collapses after the report is ready. The Scan report shows elapsed time since scan completion. At seven days (168 hours) after scan completion, the warning bar flags the displayed report and offers Rescan for the local computer. A newly synchronized revision has its own immediate notification. The collapsible Storage details contains Path search and sorting and Directory listing as sibling sections. The directory rows scroll independently of the page. Drag the bottom edge of the list to resize it. The page remembers the height, and double-clicking the edge restores the default. The local storage service uses the machine's email setting to decide whether to offer and send scan email.

The console and its native services use the same tab icon, derived from `PATH.template / 'img' / 'icon.png'`.
