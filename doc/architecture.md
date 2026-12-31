# 项目目录与依赖边界

迁移以 `a62a4e06` 为比较基线。[文件归属清单](references/architecture_inventory.tsv)列出该提交中所有受版本控制的文件。清单记录迁移时的文件去向，后续退役的工作台、旧版本补丁和兼容入口以本页路径对照与[版本日志](../CHANGELOG.md)为准。

| 目录 | 职责 |
| --- | --- |
| `src/shared/` | 与项目环境无关的数值、文件、资源及模型元数据基础功能 |
| `src/proj/` | 机器配置、项目路径、交易日历、数据库、日志和锁 |
| `src/data/` | 下载、标准化、质量与维护、预处理及数据容器 |
| `src/data/transform/` | 基础行情与证券状态加工，包括 ST、复权价、上市参考价、多日 K 线和分钟特征 |
| `src/res/core/` | 按日对象、单日 Alpha 和多日 Alpha 集合 |
| `src/res/portfolio/` | 持仓、组合、基准、账户、约束，以及通用构建、优化和组合分析 |
| `src/res/universe/` | 股票池成员、排除规则及按月准备的股票池快照，不依赖组合 |
| `src/res/risk/` | CNE5 计算、风险模型、分析与归因 |
| `src/res/derived/` | CNE5、微盘指数、标签和研究特征的更新任务 |
| `src/res/factor/` | 因子定义、发现、计算、读取、评估和具名信号解析 |
| `src/res/algo/`、`src/res/model/` | 算法注册与实现、模型配置、训练、预测、评估与工作流。见[模型分包](#模型分包) |
| `src/res/experimental/` | [遗传规划](modules/gp_strategy.md)在 `gp`，[强化学习和 TOP50 实验](../src/res/experimental/rl/README.md)在 `rl`。两者各自加载依赖，父包不启动实验 |
| `src/res/trading/` | 交易组合和跟踪，分析任务由 `analysis.py` 按需加载 |
| `src/res/services/` | 研究任务共用的算力准入、让行与交付接口，见[研究服务](#研究服务) |
| `src/ops/model_management/` | 模型工单、清单盘点、归档、恢复和显式预测列修复 |
| `src/ops/tasks/` | 脚本发现、任务提交、状态判定、执行记录、队列、快照和远程日志归档 |
| `src/ops/rollback/` | 跨域数据回滚、重算和验证。调度层管理回滚期间的任务准入 |
| `src/ops/` | 手动任务与自动调度、Watchdog、终端启动、版本维护和成果交付 |
| `src/api/` | 公共 API（`pkgs/`）、终端交互（`interaction/`）、Web 公共组件（`web/`）、CLI（`cli/`）、项目控制台（`learndl_monitor/`）和任务中心（`task_monitor/`） |
| `configs/`、`scripts/`、`runs/` | 配置协议、用户脚本和已安装入口。版本补丁保持已发布路径及内容 |
| `tests/`、`doc/`、`.resources/` | 按领域整理测试，文档与资源各自管理 |

调用从入口向业务和基础设施流动。可复用逻辑放在拥有数据或规则的领域，`shared` 只使用通用依赖。界面经公开接口调用任务与模型服务。调度调用同一任务服务，领域模块不依赖界面。终端选择和取消由界面处理，业务层接受明确选择并校验。操作系统级进程和命令工具位于 `shared`。任务暂停与成果交付仍使用现有运行协议。

包内实现优先从对象的定义模块导入。包外可从约定的公共入口使用 `PATH`、`Logger`、`DB` 等。对有实际启动收益的包使用 `src.shared.lazy_exports`，用 `TYPE_CHECKING` 和分组清单保留类型提示及公开名称。轻量包可以直接导出。类型、常量和菜单发现无需读取业务数据。实际使用数据或设备时再初始化。普通日志、脚本头和模型名称查询不需要启动研究运行时。公共数据与业务入口延迟加载具体实现，新对象按实现模块序列化。

`DB.loads` 和 `DB.loads_pl` 负责读取表格。交易缓存由 `DataBlock.load_from_db` 缓存批量结果，两个数据库入口均已移除 `fill_datavendor`。只读取表格的旧调用可删掉参数，需要数据块和缓存时从数据层调用。

已安装命令、脚本相对路径、API 限定名、因子层级、存储键和模型注册名属于兼容约定。研究模块直接导入实现或公开领域入口，禁止为已删除模块注册别名。用迁移前样本核对历史任务、训练恢复和模型元数据定位。

迁移提交只保持现有行为。运行验收应对比隔离环境中的模块来源、公开 API、脚本发现、调度计划、因子和模型注册、测试收集及已知失败，再启动业务修复。各批提交记录改动范围和回退顺序，不随代码迁移生产数据。

核心契约见[任务状态与操作](modules/interactive_app.md#任务状态与操作契约)、[因子计划与发布校验](modules/factor_engine.md#batch-and-rollback-validation)和[模型配置及恢复优先级](workflows/training_run.md#effective-configuration-and-resume-precedence)。端到端回滚验收在同一冻结数据样本中检查脚本发现、入队、中断恢复和旧模型权重读取。

完整阶段和验收条件见[分阶段架构改造计划](https://chatgpt.com/space/page_d843859317208191be2573b44f34d80d)。


## 任务与运维边界

任务中心和项目控制台调用运维服务。调度、后台采样、补丁和归档进程可以用既有命令启动独立界面进程，运维代码本身禁止导入 `src.api`。基础设施和数据层也禁止反向导入运维模块。边界由[导入及独立进程测试](../tests/infra/test_package_boundaries.py)检查，包括函数内和类型检查分支中的直接导入。

| 功能 | 后台与共享实现 | 界面职责 |
| --- | --- | --- |
| 任务证据 | [快照](../src/ops/tasks/snapshots.py)、受管任务和训练证据在 `src.ops.tasks` | 任务中心负责筛选、分组、分页和展示 |
| 输出与归档 | [OutputStore](../src/ops/tasks/output.py) 解析、预热和清理，远程传输、读取与[归档](../src/ops/tasks/remote_archive.py)共用原有分卷和回执 | 本地、远程输出分页分别由 `output`、`remote_output` 提供 |
| 脚本元数据 | [script_header](../src/ops/tasks/script_header.py) 解析 YAML 头并规范参数，[param_schema](../src/ops/tasks/param_schema.py) 合并函数签名默认值 | [script](../src/ops/tasks/script.py) 负责脚本发现、命令预览和构建任务。包级 `ScriptHeader`、`ScriptParamInput` 可独立导入 |
| 空闲队列 | [idle_queue](../src/ops/scheduling/idle_queue.py) 维护所有者、活跃阶段、配置及 `idle_queue.lock` | 选择候选和启动任务归 [idle_worklist](../src/ops/scheduling/idle_worklist.py)。恢复、通知和暂停流程直接使用队列接口 |
| 升级通知 | [upgrade_mail_store](../src/ops/scheduling/upgrade_mail_store.py) 持有 `runs.sqlite` 中的发件记录和回执，[upgrade_notifications](../src/ops/scheduling/upgrade_notifications.py) 负责生成通知、交付与重试 | 安装检查和补丁通知共用持久化接口。检查工作树状态用 [checkout](../src/ops/scheduling/checkout.py) |
| 远程操作 | [paths](../src/ops/remote_operations/paths.py) 解析私有状态目录、共享信箱和回执数据库 | 报告查询与备份可定位回执，无需导入执行服务 |
| 运行记录 | [RunStore](../src/ops/scheduling/run_store.py) 保存运行记录、任务关联、超时与通知回执。查询活动任务用 `active_runs`，不创建账本 | 进程归属与信号由 [process_scope](../src/ops/scheduling/process_scope.py) 处理。[runtime](../src/ops/scheduling/runtime.py) 编排监督和恢复，[run_notifications](../src/ops/scheduling/run_notifications.py) 负责通知重试 |
| 维护 | [maintenance_activity](../src/ops/scheduling/maintenance_activity.py) 汇总训练锁、受管任务和训练进程证据，[patch_admission](../src/ops/patch_admission.py) 管理补丁准入和代码租约 | 日常查询不启动维护、Git 或补丁执行器 |
| 桌面升级 | [desktop_status](../src/ops/scheduling/desktop_status.py) 读取状态，[desktop_upgrade](../src/ops/scheduling/desktop_upgrade.py) 在独立进程里检查上游并快进。与 Watchdog 共用 [checkout](../src/ops/scheduling/checkout.py) | 控制台提供开关、进程入口和展示。快进后的补丁由下一进程处理 |
| 产物交换 | [core](../src/ops/artifact_exchange/core.py) 负责发布和共享归档查询，[manifest](../src/ops/artifact_exchange/manifest.py) 校验成员，[receiver](../src/ops/artifact_exchange/receiver.py) 处理收件和回执 | 发布和重试命令按需加载，只有接收命令加载收件流程。双方沿用原有协议 |
| 补丁 | [只读账本查询](../src/ops/patch_ledger.py)供[进度发布](../src/ops/tasks/patch_progress.py)和[执行器](../src/ops/version_patch.py)复用 | 任务中心展示阶段和日志，执行仍由原入口准入和持有租约 |
| 面板进程 | [服务管理](../src/ops/monitor_services.py)、[控制台进程](../src/ops/dashboard_processes.py)和实例锁由运维层管理 | 界面按原命令启动，复用进程身份、锁和日志位置 |

项目控制台和任务中心分别引用 [web](../src/api/web/) 的权限、警告、重启、服务活动锁、源码检测和公共页面资源。两个应用不互相导入，公共组件也不依赖应用入口。历史模型更新的分类和任务证据索引归 [model_update_history](../src/ops/tasks/model_update_history.py)。邮件档案在同一次列表请求中复用索引，下次请求重新读取。

终端命令调用 `src.api.pkgs`。命令和业务入口从 [interaction](../src/api/interaction/) 复用询问、确认和历史记录。共享交互不导入命令或业务入口。控制台和 CLI 共用[存储扫描](../src/api/pkgs/storage.py)。实验归档从 [instances](../src/api/learndl_monitor/instances.py) 使用实例管理，从 [experiment_sources](../src/api/learndl_monitor/experiment_sources.py) 获取数据源。HTTP 入口保留在 [experiments](../src/api/learndl_monitor/experiments.py)。

[交付沙箱检查](../src/shared/artifact_sandbox.py)独立于配置模块，保证手动拉取前已加载配置的任务仍能完成交付。拆分前启动的进程在收尾时仍会导入 `model_builds.validate_model_members`、`production.members`、`model_update_notifications.enabled_for` 和 `idle_worklist.settings`。保留这四个名称供在途进程使用，新调用直接从 `manifest`、`run_store` 和 `idle_queue` 导入。

任务作用域通过 [CURRENT_TASK](../src/proj/util/script/task_context.py) 传递，嵌套退出时恢复上层。邮件留存与 SMTP 回执由 [proj](../src/proj/util/web/mail_notifications.py) 维护，角色和限额由 [shared](../src/shared/artifact_config.py) 提供，待发送记录的交付归运维层。手动拉取和模型更新告警分别由 `src.ops.scheduling.manual_pull`、`model_update_notifications` 实现，CLI 和通知接口复用相同逻辑。

## 研究模块与中间数据

[Custom 调度入口](../src/api/pkgs/custom.py)负责发现基础加工和研究任务，[执行计划](../src/api/pkgs/data_schedule.py)负责插入卖方下载。两个目录共用一个注册表和同一套日志。任务先后关系用类属性声明，读取已发布的表走 `data.loader` 或 DB。基础数据实现不导入研究模块，因子 API 不导入更新任务，打开 Custom 菜单不加载因子或模型。详见[注册示例](modules/data_pipeline.md#register-custom-updater)和[边界测试](../tests/infra/test_research_boundaries.py)。

| 旧入口 | 新代码使用 |
| --- | --- |
| `src.data.update.custom.basic` | `src.data.update.basic.BasicCustomUpdater` |
| `src.data.preprocess.task` | `src.api.pkgs.preprocess.PreProcessorTask`，应用层为因子预处理器提供读取器 |
| `src.res.model.runtime`、`src.res.model.model_module` | 见[模型分包](#模型分包)，训练用 `src.res.model.training.trainer.ModelTrainer` |
| `src.res.gp` | `src.res.experimental.gp`，配置仍为 `configs/algo/gp/params.yaml` |
| `src.res.rl_experimental` | `src.res.experimental.rl`，直接命令改用 `python -m src.res.experimental.rl`，示例 JSON 和 notebooks 随包迁移 |
| `src.res.rl_experimental.task_mail` | `src.proj.util.web.task_mail`，重试命令使用该模块的 `main` |
| `src.data.CustomDataUpdater` | `src.api.pkgs.custom.CustomDataUpdater` |
| `src.res.factor.core.classes` 中的持仓、组合和基准 | `from src.res.portfolio import Port, Portfolio, Benchmark` |
| `src.res.factor.core.agency` 中的账户及约束 | `src.res.portfolio`。账户管理移入 `src.res.portfolio.analytics.accounts` |
| `src.res.factor.core.classes.universe`、`src.res.universe.Universe` | 组合入口 `src.res.portfolio.Universe`，成员表用 `src.res.universe.UniverseMembers`，预生成仍用 `src.res.universe.PreparedUniverse` |
| `ModelConfig.initialize(...)`、`config.start_model()` | `src.res.model.lifecycle.preparation.start_model(config)`，先构造 `ModelConfig` |
| `LifecycleState.training_options` | `src.res.model.config.training_options.training_options` |
| `src.res.model.workflow.model_management`、`workflow.hidden_source_admin` | `src.ops.model_management` 及其 `hidden_source_admin` 子模块 |
| `src.res.model.workflow` 下的 `worklists`、`worklist_state`、`execution` | `src.ops.scheduling` 下的 `worklists`、`worklist_state`、`worklist_execution` |
| `model_update.advance_model_update`、`training_maintenance.execute` | `src.ops.scheduling.model_update_work.advance_model_update`、`src.ops.scheduling.training_resume.execute` |
| FactorSeq 的训练邮件、验证汇总、审计与交付恢复 | `src.ops.artifact_exchange.factor_sequence` 中的 `send_training_result`、`send_result`、`deliver` 和 `recover_reports` |
| `src.res.factor.risk`、`core.classes.risk_model` 和 `factor.api.RiskModelUpdater` | `src.res.risk` |
| `src.res.factor.core.classes.general_model`、`src.res.general_model` | `src.res.core.dated.DatedModel` |
| `src.res.factor.core.classes.alpha_model` 中的 `Amodel`、`AlphaModel` | `src.res.core.alpha` |
| `src.res.factor.fmp` 中的生成器和优化器 | `src.res.portfolio.construction`、`src.res.portfolio.optimizer`。由 `select_creator` 选择实现 |
| `src.res.model_names`、`src.res.experiment_instances` | `src.res.model.identity.names`、`src.ops.experiment_instances` |
| `src.data.loader` 中的因子读取器 | `src.res.factor.loader`，具体加载时解析因子 |
| 微盘修复、分钟数据下游回放、FactorSeq 手工修复 | `src.ops.maintenance_jobs` 下的 `repair_microcap`、`sec_minute_downstream`、`factor_sequence_repair` |

这些旧入口已删除。仓库外脚本和本地扩展需按表改写导入，Custom 扩展放入 `data/transform` 或 `res/derived`。旧 Pickle 如果直接引用已删除的类路径，应在原版本读取并按数据表或权重字典重新导出。原有 FactorSeq 手工修复检查点绑定源码摘要，未完成任务须在原代码版本续跑。财务回放使用独立的 `src.ops.maintenance_jobs.factor_sequence` 入口。

### 按日信号与组合

`res.core` 只承载可复用的日期和信号对象。查询缺日时只回退到不晚于请求日的最近可用日，`closest=False` 要求精确匹配。预加载按可用日期和首尾闭区间取交集，`-1` 表示该端开放。内存 Alpha 集合保留全部输入。风险模型按需读取同一日期的暴露、协方差和特异风险，单例最多缓存最近使用的 32 日。长区间预热仅取首个窗口，余下日期按需读取。`StockFactor.risk_model(load=False)` 只返回单例。

[UniverseMembers](../src/res/universe/universe.py) 提供原始排除标志和筛选后的 `date`、`secid` 成员表。[Universe](../src/res/portfolio/universe.py) 解析基准成分，并用 `get()` 转成等权组合。跨指数的重叠成分在持仓构造时合并。只读查询使用 `write_cache=False`，基准投影也遵循该开关。年度成员缓存只服务 `top-1000`。月度快照仍只支持 all 和 top 系列。

通用构建器接受内存 Alpha，需要解析名称时传入 `alpha_source`。从 `src.res.portfolio.construction` 导入 `select_creator` 或 `PortfolioBuilder`。具名 Alpha 由 `src.res.factor.alpha_source.AlphaComponent` 解析，因子分析和交易入口负责绑定。详见[组合生成](../src/res/portfolio/construction/generator_array.md)。原 `SomeFactor.FullTest(start, end)` 改为从 [src.api.pkgs.factor](../src/api/pkgs/factor.py) 导入 `test_stored_factor`，调用 `test_stored_factor(SomeFactor, start, end)`。

组合构建和优化共用 [port_creator](../src/res/portfolio/port_creator.py) 的 `PortCreator`、`PortCreateResult` 和约束检查结果。优化器无需导入构建器。持仓、股票池和交易入口在实际读取行情或生成分析时再启动相应依赖。

### 研究服务

[研究服务入口](../src/res/services/__init__.py)按调用方请求的名称加载接口。研究层只在 `services/composition/` 和 `model/composition.py` 绑定运维实现。

- GP、RL 和 Optuna 通过 [services()](../src/res/services/composition/research.py) 获取训练准入、让行和实验交付服务。[研究适配器](../src/ops/research_services.py)只缓存无状态对象，每次操作重新获取任务和让行请求。独立训练同样执行 [CUDA 准入](../src/ops/scheduling/cuda_admission.py)。
- 组合、交易和预测通过 [output_saved() 与 batch_outputs()](../src/res/services/composition/outputs.py) 传递路径和原始保存结果。[生产发布](../src/ops/artifact_exchange/production.py)检查文件范围、等待异步写入并处理回执。只有[主动同步](../src/ops/artifact_exchange/production_sync.py)需要查询已批准模型。保存账户不加载训练调度。
- [年度组合输入](../src/res/portfolio/construction/annual_inputs.md)分为存储、发布和读取。ST 修复和回滚复用公开的存储接口，组合对象由读取方按需构造。

[导入测试](../tests/infra/test_research_split.py)解析显式导入、函数内延迟导入、相对导入及实际请求的按需导出。每条研究层到运维层的边都检查有无返回原模块的路径。研究层内部另检查文件、一级和二级包。动态加载与进程入口还要用[独立解释器](../tests/infra/test_research_cold_start.py)核对。

RL 在安全边界保存检查点，受管任务通过 `src.shared.training_pause.RLPause` 传递暂停原因。实验包校验文件和摘要，[交付端](../src/ops/artifact_exchange/rl.py)负责发布、回执和邮件。恢复旧实验仍使用原提交的源码与指纹。

### 模型分包

| `src/res/model/` 子包 | 主要职责 |
| --- | --- |
| `identity`、`core` | 目录枚举、名称和构建身份，以及路径、批次和模型文件类型 |
| `config`、`data`、`storage` | 配置解析和校验、数据装配、权重与检查点存取 |
| `execution` | 训练、预测和评估共享的流水线、优化器、阶段切换与编译控制 |
| `training`、`callback` | 训练循环、训练记录、SWA 和按名称装配的回调 |
| `prediction`、`evaluation`、`analytic` | 预测器与独立测试入口、指标与续测回执、报告和横向比较 |
| `lifecycle`、`workflow`、`experiment` | 构建、恢复与晋级，清单规则与更新计划，专项实验 |

使用表中领域或公开接口，测试桩直接绑定实现对象。CLI 目录选择与训练候选枚举分别保留斜线和 `@` 格式。普通模型目录查询不加载训练库。更新扫描从[算法注册表](../src/res/algo/registry.py)读取训练类别和输入顺序，核对配置、清单和评估回执。读取 mmap 的 `index.pt` 时仍需 Torch，执行阶段才按需加载训练器。裸名称仍支持按需解析因子。

模型包初始化时用 [composition](../src/res/model/composition.py) 绑定一组只读工厂。训练、显存不足后重试与独立预测按需调用同一个 `ModelComponents`。组件缓存仍归训练器或各自的配置实例。模型目录、生命周期状态、工单状态和配置凭据独立读取。训练器使用 [TrainingContext](../src/res/model/training/context.py)，默认由[运维适配器](../src/ops/scheduling/training_context.py)处理准入、暂停、恢复和交付。见[训练上下文](workflows/training_run.md#training-context)。

[BaseModelConfig](../src/res/model/config/base.py) 解析参数，[ModelConfig](../src/res/model/config/config.py) 选择执行阶段和恢复选项。`config.final_source` 解析来源和权重，`lifecycle.final_source` 校验构建和预测来源，`data.final_input` 对齐日期、证券和张量。日期计划与隐藏来源锁分别由 [data_plan](../src/res/model/lifecycle/data_plan.py) 和 [hidden_plan](../src/res/model/lifecycle/hidden_plan.py) 管理。续测依据 `evaluation.resume_evaluation` 检查回执，测试入口在 `prediction.testor`。构建目录锁、登记与可交付文件由 [BuildState](../src/res/model/core/build_state.py) 统一读取。

模型内只有 `composition.py` 直接绑定运维实现。[服务接口](../src/res/model/bindings.py)和[运维实现](../src/ops/model_services.py)分离。模型目录变更、训练准入和成果发布在调用现场获取当前进程的服务。模型构建与配置分开，清单执行、远程请求、回执与恢复归调度层。

[依赖测试](../tests/infra/test_research_split.py)验证 `res` 内文件、一级包和二级包的显式运行时导入均无环，包含函数内部导入和显式引用的 `lazy_exports` 目标，排除类型检查与示例。该检查不推断回调或跨包的运行时调用图。研究模块不反向导入应用接口。

FactorSeq 冻结配置位于 `config/factor_sequence`，实验入口使用同一套参数。标签快照由 `src.data.preprocess.factor_sequence.label_snapshot` 生成，冻结分组计划由 `model.lifecycle.factor_sequence_plan` 读取。新训练回执覆盖拆分后的数据和计划实现。历史训练数据回执按[已核对的文件摘要对](../src/res/model/experiment/factor_sequence/resume.py)核验，不能用兼容文件替代实现。完整实验仍须通过原始计划、数据和其他科学源码校验。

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
| `src.res.model.util` | 先迁至 `src.res.model.runtime`，现按[模型分包](#模型分包)使用各领域入口 |
| `src.res.trading.util.trade_suggestion` | `src.res.trading.trade_suggestion` |
| `src.ops.version_autofix` | `src.ops.version_patch` |

v0.8.0 删除 `src.automation` 及 119 个旧导入转发文件。CLI 使用 `python cli.py` 或 `python -m src.api.cli`。部署前更新仓库外脚本和 Notebook，排空旧任务并停止旧触发器，再重新安装生产服务。旧任务库原位读取，历史命令和堆栈保留原文。旧服务快照随对应 Git 版本用于回退。跨契约发布、排空及回退见[生产升级流程](../configs/automation/README.md#从-v0733-迁移到远程科研契约)。
