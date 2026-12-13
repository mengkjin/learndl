# 异地服务器管理验收基线

2026 年 12 月 13 日。接续分支 `codex/learndl-architecture`。架构改造第 0 至 5 阶段及最终专项验收的提交为 `fda57248b4605bb561768f2634e953c51a6551f1`。验收时该提交是干净 worktree 的 HEAD。第五阶段后的服务器隔离专项验证了 CUDA、systemd、旧训练断点和生产入口。验收记录显示当时生产服务器仍运行 `a62a4e06`。生产安装、配对、训练模式、采样开销和网盘恢复密钥需在各功能的部署验收时核实。

全仓离线基线为 2,225 项，11 项失败、22 项错误、20 项跳过。新增失败和错误为零。20 项跳过均有独立补跑记录。后续全仓验收按用例 ID 与症状对照，既有失败、错误和跳过保留原口径。架构验收记录和逐项对照存于 worktree 的 `results/custom/production-acceptance/fda57248/`。

## 可重跑的回归

本阶段在隔离环境复跑 226 项，全部通过。Ruff、Pyright、17 个 JavaScript 文件的 Node 检查和 Python 模块声明检查均通过。

先断言导入和解释器来自同一 worktree，机器配置使用临时测试配置，数据、模型、任务账本、结果与日志指向隔离目录，邮件和同步关闭。使用离线环境，外部传输用测试替身。

```sh
.venv/bin/python -m runs.check_project --tests \
  tests.infra.test_package_boundaries \
  tests.infra.test_project_status \
  tests.learndl_monitor.test_monitor_guest \
  tests.learndl_monitor.test_learndl_monitor \
  tests.task_monitor.test_actions \
  tests.task_monitor.test_remote \
  tests.task_monitor.test_resources \
  tests.tasks.test_task_lifecycle \
  tests.tasks.test_task_completion_journal \
  tests.automation.test_operator_stop \
  tests.automation.test_model_tickets \
  tests.automation.test_launcher_scheduling \
  tests.automation.test_git_update \
  tests.automation.test_install_check \
  tests.automation.test_rollback_control \
  tests.automation.test_rollback_transaction \
  tests.automation.test_training_maintenance \
  tests.automation.test_baidu_backup
```

| 验收场景 | 基线夹具与预期 |
| --- | --- |
| 管理员、手机访客、Mac 本机和服务器实况 | `test_monitor_guest`、`test_learndl_monitor`、`test_project_status`。旧版本快照仍可读，访客只见允许字段 |
| 缺 GPU、探测超时、慢采集、补传 | `test_resources`、`test_remote`。保持旧日志分片、补传与单次采集；未知显卡值与数值零分开 |
| 命令终止、同时提交、任务结算 | `test_actions`、`test_operator_stop`、`test_task_lifecycle`、`test_task_completion_journal`。已完成记录优先，原运行和进程身份保持一致 |
| 手动升级、自动拉取和现有模型工单 | `test_launcher_scheduling`、`test_git_update`、`test_install_check`、`test_model_tickets`。保留非交互与交互入口各自的准入和回执 |
| 回滚未完成或中断后恢复 | `test_rollback_control`、`test_rollback_transaction`、`test_training_maintenance`。保持原回滚范围、事务证据和受影响票据 |
| 百度网盘旧历史和在途包 | `test_baidu_backup` 的模拟网盘。跨历史恢复、目录账本丢失、分包失败重试、校验失败仍可复现 |

后续的服务器摘要增加无远端、同名主机、旧发布器、乱序、未知字段、同一项目版本下两个不同 Git 提交的合成样本。用例中补丁为空只说明该范围没有补丁，不能据此推断 checkout 一致或训练阻塞。远程操作增加同单跨通道、确认后目标变化、迟到回执和恢复后旧授权重放。两类样本都从现有测试使用的临时目录创建。

## 状态备份清单

下表确定后续导出和核对的所有者。活动 SQLite 采用一致性备份和完整性检查。跨文件证据按同一稳定键和修订核对，依赖缺失时交付差异报告。密钥、当前进程身份、活租约及锁均从包内排除。

| 所有者与位置解析 | 稳定键与证据 | 恢复时的核对 |
| --- | --- | --- |
| [版本补丁](../../src/automation/version_patch.py) 的 `ledger_path`，以及[安装配置](../../src/automation/scheduling/config.py) 的 `runtime_dir` | Git SHA、补丁 ID、`installed.json` 生效代次和进程契约。架构基线 leases/queue/ledger/resume_ticket 为 2/2/1/3 | 配置摘要和数据修订必须对应。恢复旧 ledger 后核查兼容性与已登记补丁，禁止自动重打 |
| [任务数据库](../../src/tasks/task.py) 的 `TaskDatabase.get_db_path` 与 [RunStore](../../src/automation/scheduling/runtime.py) 的 `runs.sqlite` | Task ID、Run ID、队列关联、原时段、完成与输出日志、`installation_stops` | 按持久证据判终态。核对 WAL 在线快照、未决队列和人工停止 |
| [持续维护](../../src/automation/maintenance_work.py) 和 [AutoFix](../../src/automation/scheduling/autofix_store.py) | `runtime_dir()/data-maintenance/work.sqlite` 与受保护 `state_dir()` 的 ledger、可移植的身份字段。按任务、阶段、修订、分项回执关联 | 临时冻结或跨库校验修订，保留原进度。恢复端重新核对安装根与主机身份 |
| [数据回滚](../../src/automation/scheduling/rollback_control.py) 和[事务日志](../../src/workflows/rollback_transaction.py) | 原请求 ID、`data-rollback.json`、冻结 D 与截止日、`rollback-journal` 的写前副本和阶段结果 | 成组校验输入、已提交结果和写前副本。缺项时保留影响范围内的准入保护 |
| [训练维护](../../src/automation/scheduling/training_maintenance.py) 和 [Worklist](../../src/res/model/workflow/worklist_state.py) | `runtime_dir()/maintenance-resumes` 票据、`WorklistState.request_path`、配置与数据修订、模型 build 和断点摘要 | 检查被引用的节点和断点文件。按原计划优先级和回滚限制核对单次续跑 |
| [模型工单](../../src/res/model/workflow/model_management/tickets.py) 和[产物交换](../../src/automation/artifact_exchange/core.py) | 私有状态下的工单及执行回执、模型验收清单、包 ID 与发布收据。Mac 私有 `received` 单独对账 | 对照模型身份与内容摘要。排除配对材料，旧授权下的待执行消息只作证据 |
| [百度网盘备份](../../runs/baidu_backup/README.md) | `backup_service.state_dir()` 解析独立 worker 目录。格式 1 的扫描序号和云端清单摘要。将原目录账本续写与运行状态包分开 | 测试原数据与模型恢复点、云端索引及样本批次。新包配对前校验已有依赖和缺口 |

通用请求与回执、研究暂停与让出、GPU 汇总和灾后保护实现时，在各阶段补上自己的所有者、格式、同步边界、稳定键、故障回归及迁移步骤。

## 性能对照

使用同一主机、依赖和负载，比较架构基线与只读控制台。先预热 2 分钟，然后在关闭、前台一页、前台五页和全部后台的条件下各测 10 分钟，重复三次。训练和日志补传另测。记录首屏 P95、请求数、进程树 CPU 与 RSS、短命采样进程 CPU、GPU 探测次数、状态字节和同步流量。备份的 CPU、I/O、暂存上限和网络流量独立记录。真实 24 小时载荷、GPU 主机开销和部署能力待上线验收。
