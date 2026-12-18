# 项目目录与依赖边界

迁移以 `a62a4e06` 为比较基线。[文件归属清单](references/architecture_inventory.tsv)列出该提交中所有受版本控制的文件。清单记录迁移时的文件去向，后续退役的工作台、旧版本补丁和兼容入口以本页路径对照与[版本日志](../CHANGELOG.md)为准。

| 目录 | 职责 |
| --- | --- |
| `src/shared/` | 与项目环境无关的数值、文件、资源及模型元数据基础功能 |
| `src/proj/` | 机器配置、项目路径、交易日历、数据库、日志和锁 |
| `src/data/` | 下载、标准化、质量与维护、预处理及数据容器 |
| `src/res/factor/` | 因子定义、发现、计算、风险、组合和评估。共用数据类型、统计、绘图与组合操作位于 `core/` |
| `src/res/algo/`、`src/res/model/` | 算法注册及实现、模型工作流和回调。模型运行所需的配置、数据、指标、存储和训练支持位于 `runtime/` |
| `src/res/gp/`、`src/res/rl_experimental/`、`src/res/trading/` | 分属遗传规划、强化学习研究和交易业务 |
| `src/ops/tasks/` | 脚本发现、任务提交、状态判定、执行记录与队列 |
| `src/ops/rollback/` | 跨域数据回滚、重算和验证。调度层管理回滚期间的任务准入 |
| `src/ops/` | 手动任务与自动调度、Watchdog、终端启动、版本维护和成果交付 |
| `src/api/` | 公共 API、交互端点约定、CLI（`cli/`）、项目控制台（`learndl_monitor/`）和任务中心（`task_monitor/`） |
| `configs/`、`scripts/`、`runs/` | 配置协议、用户脚本和已安装入口。版本补丁保持已发布路径及内容 |
| `tests/`、`doc/`、`.resources/` | 按领域整理测试，文档与资源各自管理 |

调用从入口向业务和基础设施流动。可复用逻辑放在拥有数据或规则的领域，`shared` 只使用通用依赖。界面经公开接口调用任务与模型服务。调度调用同一任务服务，领域模块不依赖界面。终端选择和取消由界面处理，业务层接受明确选择并校验。操作系统级进程和命令工具位于 `shared`。任务暂停与成果交付仍使用现有运行协议。

包内实现优先从对象的定义模块导入。包外可从约定的公共入口使用 `PATH`、`Logger`、`DB` 等。对有实际启动收益的包使用 `src.shared.lazy_exports`，用 `TYPE_CHECKING` 和分组清单保留类型提示及公开名称。轻量包可以直接导出。类型、常量和菜单发现无需读取业务数据。实际使用数据或设备时再初始化。普通日志、脚本头和模型名称查询不需要启动研究运行时。公共数据与业务入口延迟加载具体实现，既有对象定义路径继续用于序列化和恢复。

`DB.loads` 和 `DB.loads_pl` 负责读取表格。交易缓存由 `DataBlock.load_from_db` 缓存批量结果，两个数据库入口均已移除 `fill_datavendor`。只读取表格的旧调用可删掉参数，需要数据块和缓存时从数据层调用。

已安装命令、脚本相对路径、API 限定名、因子层级、存储键和模型注册名属于兼容约定。旧模块转发时共享原实现的模块对象。包入口保留公开导出，子模块兼容文件转发到唯一实现，避免重复注册或单例。用迁移前样本核对历史任务、训练恢复和模型元数据定位。

迁移提交只保持现有行为。运行验收应对比隔离环境中的模块来源、公开 API、脚本发现、调度计划、因子和模型注册、测试收集及已知失败，再启动业务修复。各批提交记录改动范围和回退顺序，不随代码迁移生产数据。

核心契约见[任务状态与操作](modules/interactive_app.md#任务状态与操作契约)、[因子计划与发布校验](modules/factor_engine.md#batch-and-rollback-validation)和[模型配置及恢复优先级](workflows/training_run.md#effective-configuration-and-resume-precedence)。端到端回滚验收在同一冻结数据样本中检查脚本发现、入队、中断恢复和旧模型权重读取。

完整阶段和验收条件见[分阶段架构改造计划](https://chatgpt.com/space/page_d843859317208191be2573b44f34d80d)。


## 第七阶段路径对照

| 迁移前 | 当前实现 |
| --- | --- |
| `src.automation` | `src.ops` |
| `src.tasks`、`src.api.util.backend` | `src.ops.tasks` |
| `src.proj.util.script.ScriptTool`、`AutoRunTask`、`ScriptCmd` | `src.ops.tasks` |
| `src.workflows.rollback` | `src.ops.rollback` |
| `src.workflows.update_records` | `src.ops.tasks.update_records` |
| `src.api.calls`、`src.proj.util.cli` 的交互组件 | `src.api.cli` |
| `src.proj.util.shell.Shell` | `src.ops.terminal.Shell` |
| 通用进程、Git 和脚本上下文 | `src.shared.process`、`src.shared.git`、`src.shared.python_script` |
| `src.api.task_monitor.resources` | `src.shared.resource.host` |
| `src.api.util.contract`、`src.api.util.direct_call` | `src.api.contract`、`src.api.cli.base` |
| `src.api.interactive.util`、`src.api.util.st_frontend` | 研究工作台已退役。脚本参数由 `src.api.cli.script_params` 处理 |
| `src.data.util.classes` | `src.data.containers` |
| `src.res.factor.util` | `src.res.factor.core` |
| `src.res.model.util` | `src.res.model.runtime` |
| `src.res.trading.util.trade_suggestion` | `src.res.trading.trade_suggestion` |
| `src.ops.version_autofix` | `src.ops.version_patch` |

v0.8.0 删除 `src.automation` 及 119 个旧导入转发文件。CLI 使用 `python cli.py` 或 `python -m src.api.cli`。部署前更新仓库外脚本和 Notebook，排空旧任务并停止旧触发器，再重新安装生产服务。旧任务库原位读取，历史命令和堆栈保留原文。旧服务快照随对应 Git 版本用于回退。跨契约发布、排空及回退见[生产升级流程](../configs/automation/README.md#从-v0733-迁移到远程科研契约)。
