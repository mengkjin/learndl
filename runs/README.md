# Runs 文件夹说明

本文件夹包含了用于自动化运行和启动learndl项目的Shell脚本。

服务器项目升级可运行 `bash runs/install_schedules.sh upgrade`。有新提交时先清理拉取，再立即检查 Watchdog 差异。没有差异直接完成；有差异则显示精简 diff 并重新进行 sudo 认证，无需输入 y，登记后退出。补丁和安装由后台处理。SSH 用法见[服务器升级说明](../configs/automation/README.md#一条命令升级服务器)。

## 项目检查

在项目根目录使用 `.venv/bin/python -m runs.check_project`。入口运行 unittest、浏览器脚本的 Node 语法检查、Ruff、Pyright 和 Python 模块声明检查。各项检查均会运行，任一项失败即返回非零。可用 `--tests tests.factors.test_factor_groups` 只筛选 Python 测试范围。

## 手动训练六个因子时序模型

六个 `factorseq_*_verify` 已直接登记到 `configs/schedule/worklist.yaml`，由普通闲时训练启动，无需准备脚本。对应 schedule 在训练启动时读取服务器 `results/custom/factor_sequence/20261031_factor_sequence_verify_01` 的已审计数据和冻结历史切分，每个候选一个模型根目录，固定种子 17、每期 3 epoch。缺少源数据、审计或切分时明确失败。日期沿用该运行，不自动延长至今天。已有其他 worklist 项保留。

以下是另行手动运行整套验证的旧入口，worklist 路线不需要执行：

在服务器项目根目录运行：

```bash
bash runs/train_factor_sequence.sh
```

默认从 2017 年验证到最新成熟标签，按服务器发现的最早因子日期加载历史。
先运行离线测试、数据构建、审计，再依次训练 MLP、GRU、M1、M2、Mask、Gate。
默认固定种子 17，每个历史训练周期 3 epoch；这是流程验证预算。
所有训练复用 `2_schedule_model.py`，每个候选模型一个根目录，邮件沿用普通 schedule 的完整模型训练结果粒度。
任一步失败即停止，日志及配置保存在 `results/custom/factor_sequence/<run_id>/`；本入口不删除旧目录，不重试旧 autofix，也不修改 worklist。

脚本前台执行；远程长时间运行可在 tmux 会话内启动。可选参数：

```bash
bash runs/train_factor_sequence.sh --run-id fs_manual_20261105
bash runs/train_factor_sequence.sh --resume-from fs_manual_20261105
bash runs/train_factor_sequence.sh --help
```

每次执行使用新的 run ID（省略则自动生成）。`--resume-from` 仅接受新版 `schedule_model` 流程的已有运行，复用其数据、日期和已完成模型；不能接旧版逐折运行。
邮件默认启用，也可传 `--recipient` 或 `--no-email`。本入口固定六个候选，不接受会扩大任务数的 `--research`、`--ablations`。

## 项目磁盘占用报告

在项目 CLI 中选择 **Non-Research Operations → Project Storage Report**，默认扫描生产项目目录，报告保存到 `results/custom/storage_reports/`，不再询问路径。扫描开始前仅询问是否在报告准备好后本地打开；报告交互提示和页面内容使用英文。

也可在项目根目录运行（默认发送邮件附件）：

```bash
uv run --frozen python -c 'from src.api.cli.computer import ProjectStorageReport; ProjectStorageReport.go(root=".")'
```

`root` 支持绝对路径；`output` 可指定 HTML 文件路径，相对路径基于扫描根目录。默认输出到 `results/custom/storage_reports/storage_<timestamp>.html`，已有文件不会覆盖。传入 `email=False` 可只保存本地报告；`recipient="you@example.com"` 可覆盖默认收件人，否则沿用项目邮箱配置（发送给发件邮箱）。发送失败仍保留报告，并沿用现有邮件队列的重试机制。

报告可离线浏览，支持目录折叠、路径搜索和同级排序。数据库展示到数据集、模型展示到模型名称，中间数据和导出分别展示到子用途和因子/模型/组合；更深层文件仍计入合计。按实际分配磁盘块统计，包含隐藏目录，不跟随软链接，硬链接只计一次；出现读取错误时会标记不完整。仅支持提供 `st_blocks` 的系统（如 Linux/macOS）。扫描期间文件可能变化，报告不是文件系统快照，也不会删除任何文件。

### 按需查看下一层目录

新报告会在 HTML 旁保存同名 `.sqlite3` 索引。索引来自首次扫描，保留文件和文件夹的占用；邮件只附加 HTML，不附加索引。默认层级内同时展示文件和文件夹，文件行不提供展开按钮。

报告默认隐藏名称以 `.` 或 `~` 开头的文件和文件夹（包括其后代）。头部可取消勾选隐藏选项，显示这些条目；该设置同时适用于搜索和动态加载，只改变展示，不影响统计总量或占比。

交互运行时，扫描前询问 **Open the report locally when ready?**（默认否）。选择是后先扫描、生成报告和处理邮件，再启动本机服务并自动打开浏览器；选择否则完成报告和邮件后结束，取消询问则不开始扫描。只有标准输入、输出均为交互终端时才询问，定时任务或重定向运行不会等待输入。程序调用仍可通过 `root` 和 `output` 参数指定路径。

浏览器打开终端打印的 `http://127.0.0.1:<port>/<session>/` 网址。在默认最底层且仍有文件或子文件夹的节点名称右侧，点击“加载下一层”即可继续查看；每次只加载一层，加载过的内容会复用。显示的仍是首次扫描时的大小，不会重新扫描磁盘。搜索、排序适用于已加载文件和文件夹，全部展开只展开已加载的文件夹。

服务仅监听本机，使用随机端口与会话地址；按 Ctrl+C 停止并结束任务。如果无法自动打开浏览器，可在同一计算机上手动打开打印的网址。服务停止后，页面已加载内容仍可查看。直接打开 HTML 或邮件附件保持静态模式，不会连接任何本机服务。旧报告未保存文件明细，需重新生成才能看到文件。

HTML 与索引需要一起保留，旧报告、索引缺失或损坏、报告被修改或与索引不匹配时，需要重新生成。索引包含生成机器指纹；Linux 使用机器 ID，其余系统使用主机名和网卡标识摘要，因此更改这些机器标识后也需重新生成报告。删除报告时可同时删除其同名 `.sqlite3` 文件。

## 文件结构

```
runs/
├── launch.sh              # 应用启动脚本（使用智能配置）
├── launch.bat             # 应用启动脚本（Windows version）
├── daily_update.sh        # 每日更新脚本
├── weekly_update.sh       # 每周更新脚本
├── computer_config.sh     # 计算机配置文件（新增）
├── install_watchdog.sh    # 统一安装器的兼容入口
├── install_schedules.sh   # 调度 plan/apply/status/rollback
├── scheduling/            # 任务、时间、维护和服务器配置
└── README.md              # 本说明文档
```

## 启动入口

在检出根目录运行 `python -m runs.check_project` 执行项目检查。全量模式会核对 Python 测试发现，运行 Python 与 Node 行为测试，并检查脚本参数、Bash 与 JavaScript 语法、Ruff、Pyright 和模块声明。使用 `--tests` 可指定 Python 用例，其他检查照常运行。运行入口使用当前检出的 Python 环境。

macOS 和 Linux 使用 `bash runs/launch.sh` 启动 CLI，Windows 使用 `runs/launch.bat`。从项目根目录也可以运行以下命令。

```bash
python -m src.ops.launcher cli
python -m src.api.learndl_monitor
python -m src.ops.launcher compare-models "first report.xlsx" "second report.xlsx"
```

`python cli.py` 继续在单独终端打开菜单。Unix 脚本从自身位置定位 checkout，依次选择 `LEARNDL_PYTHON`、该 checkout 的 `.venv` 和系统 Python 作为引导环境。统一启动器在未设置覆盖且 checkout 中没有 `.venv` 时，也会读取可用的已登记解释器。`--checkout "/path/to/another checkout"` 可显式选择另一个 checkout，参数应在子命令前。需要工作版本的解释器和依赖时先在目标 checkout 准备环境。

现有生产入口继续由同一调度器执行。

| 入口 | 任务 |
| --- | --- |
| `bash runs/daily_update.sh` | 每日更新 |
| `bash runs/weekly_update.sh` | 每周更新 |
| `bash runs/rcquant_sec_backfill.sh` | RCQuant 股票分钟线补全 |
| `bash runs/install_schedules.sh` | 用 `plan` 查看安装计划，`apply` 部署，`upgrade` 升级项目 |

`runs/computer_config.sh` 保留供已引用它的 shell 脚本读取 checkout 及 Python 路径。机器能力和生产根目录配置见[项目环境](../doc/modules/project_infra.md#machine--srcprojenvmachinepy)。

### RCQuant 股票分钟线补全
**作用**：手动限幅向前补全 `trade/min`（默认最多 5 个交易日）。历史回补已完成，日更不再触发回补，原每日 21:01 定时计划已移除；脚本、任务注册和回补实现继续保留。
- **目标脚本**：`scripts/1_autorun/.5_rcquant_sec_backfill.py`
- **参数**：`--source=bash --email=1`，可选 `--force True --max_days 5`
- **无限回补**：`--max_days none`（或 `null`、显式空字符串）；仍受配额和午夜截止限制。CLI 参数提示直接回车使用默认值 5。
- **历史范围与质量截止**：从新到旧回补，最早到 `20090101`。完整回补逐日匹配当天股票列表，SH、SZ 各需至少 5 只不同股票存在有限且大于零的分钟收盘价；已有原始缓存也会检查。任一市场不足（包括空数据），当天不写入行情库，新下载数据也不保存原始缓存，并停止本轮所有更早日期。日志记录截止日期、两市数量和已完成日期；后续运行会重新检查截止日期。`--force` 不跳过质量检查；内部 `first_n > 0` 样本下载不适用此门槛。
- **使用场景**：需要时手动补跑。服务器更新代码后需执行调度安装器的 `plan/apply/status`，才能移除已安装的定时触发；如有自行添加的旧 cron，也需移除。

### 定时任务
```bash
# 添加到crontab实现自动化
# 每日凌晨2点执行（当天已完成后 crontab 会 forfeit 跳过）
0 2 * * * /path/to/learndl/runs/daily_update.sh

# 强制重跑：忽略当天已完成记录
0 2 * * * /path/to/learndl/runs/daily_update.sh --forfeit_if_done False

# 每周日凌晨3点执行
0 3 * * 0 /path/to/learndl/runs/weekly_update.sh

```

### Learndl Monitor / Watchdog 后台维护

监控页只读任务数据库。Watchdog 负责任务状态收敛、异常日志缓存、缓存清理和受管任务超时保护。使用 `install_schedules.sh plan/apply` 发布 YAML 中的 systemd 日程。系统 crontab 由操作者单独管理，包括核对与这些日程重叠的触发时间。通过 runner 启动的日更默认限时 12 小时，周更默认限时 72 小时。参见[统一调度安装说明](../configs/automation/README.md)。

## Autofix 数据修复

通过 Git 发布一次性脚本请求，服务器独立记账并在维护窗口内隔离执行。当前任务清单为空。每个 ID 最多一次尝试，重试必须新增 ID；配置、邮件规则和首次安装见 [Autofix 使用说明](autofix/README.md)。
