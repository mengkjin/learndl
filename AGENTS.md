# learndl 项目约定

## 项目入口与通用约束

- 通过 `src.api.pkgs` 的 `DataAPI`、`FactorAPI`、`ModelAPI`、`TradingAPI` 使用业务接口。模型、因子和组合参数由 `configs/` 管理。
- 遵守[目录与依赖边界](doc/architecture.md)。新调用方用目标模块或领域公共入口，包内优先引用定义模块。v0.8.0 起运维统一用 `src.ops`，首次切换前排空并替换仓库外旧启动路径。公共入口有实测启动收益时用 `src.shared.lazy_exports`。
- 只用 `src.proj.log.Logger`，禁止直接用 `print()` 或标准库 `logging`。禁止硬编码路径，用 `src.proj.env.path` 的 `PATH.xxx`。按机器配置解析数据位置，新主机用 `python -m src.ops.launcher register-machine` 注册。写入方创建所需目录。
- 新增外部抓取或数据提供方前须先征得用户同意。不要建议将 `.local_resources/` 或 `.secret/` 下的路径提交到 Git。
- 数据正确性优先，改路径或转换后重新验证。只用决策时可见的信息，基本面通过 `BS.qtr()`、`BS.ttm()` 查询，禁用原始期末值。回测计入佣金、滑点、印花税和停牌限制。

持久化业务表通过统一的 DB 或 Load/Save 入口，使用唯一的单层字符串列名和明确业务键。列化具名索引，默认行号不存储。只有生产者确认无名索引是临时行号且业务键已显式保存时才移除。单值结果构造成有名列的 DataFrame。新增旁路编码必须复用表规范并保留所属格式的回执。物理迁移用原始 Arrow 表，见[业务表规范](doc/modules/project_infra.md#flat-business-tables)。

## Python 开发与检查

- 新建或修改 `src/**/*.py`（含其中的测试）时，首条语句用模块文档字符串说明用途，之前只可有 shebang、编码声明和注释。紧接 `from __future__ import annotations`，再写其他导入或语句。显式维护模块级 `__all__`，列全公开函数、类、常量、类型别名与有意重导出，无公开接口写 `__all__ = []`。按[迁移表](doc/architecture.md#第七阶段路径对照)保留星号导入所需导出。
- 另用 [CheckCodeIssues](src/api/cli/source_code.py) 的三项存在性检查验证上述声明，交付前补齐改动模块的遗漏。`__init__.py`、`__version__.py` 豁免三项，`src/shared/numeric/**`、`src/proj/core/literals.py`、`src/proj/core/alias.py` 另豁免 `__all__`。
- `ContextVar` 声明实际值类型（含可能的 `None`），固定异构记录用 `TypedDict`，签名匹配调用方容器和字面量。路径、操作数等可空值先收窄。修正类型来源，禁止宽泛 `Any`、整片忽略或放宽检查。每行一条语句，控制流缩进（E701/E702），移除无用导入。
- 生产实现只保留一份。基准与性能探针放诊断工具，参考实现放测试。移除诊断时检查脚本、定时入口、导入和测试。
- 实质代码变更按完整项目配置运行以下检查，另显式检查改动的测试（Pyright 默认仅覆盖源码和脚本）。

```bash
.venv/bin/ruff check src scripts
.venv/bin/pyright --pythonpath .venv/bin/python src scripts
```

## 专项任务入口

按任务先读并执行下列对应章节，跨领域任务合并适用规则。项目技能维护在 `.agents/skills/`。根文件保留通用约束和触发条件，专项细节维护在对应技能或手册。

- 数据用 `DateDataAccess` 单例（`TRADE`、`BS`、`MKLINE` 等）或 `DataAPI`，原始读写用 `DB` 表接口或 `src.proj.db` 的 `Load`、`Save`。收益明确时优先向量化和 torch/polars，否则用 pandas。因子遵循 `src.res.factor` 的[定义与清洗规范](doc/modules/factor_engine.md#definitions-and-publication)。
- 按日对象和基础 Alpha 归 `src.res.core`。通用组合构建、优化和分析归 `src.res.portfolio`，具名信号在因子入口绑定。因子计算层不调用模型训练器。模型新导入按[模型分包](doc/architecture.md#模型分包)，调用方和测试直指实现或领域公共入口，不新增旧路径转发。保持 `res` 根目录仅包含领域包与 `__init__.py`。股票池成员和排除规则归 `src.res.universe`，组合入口为 `src.res.portfolio.Universe`。研究任务通过 [研究服务](doc/architecture.md#研究服务) 使用算力准入、让行与交付，`res` 内仅 `services/composition/` 和 `model/composition.py` 绑定运维实现。组合、交易和预测用 `src.res.services.output_saved` 和 `batch_outputs` 通知交付，保存路径不扫描模型。模型组件由 `ModelComponents` 按需创建，训练与预测共享的执行逻辑放在 `model/execution`。保持研究文件、一级包和二级包运行时导入无环，禁止 `ops` 和 `res` 间形成跨层导入环，含延迟导入和按需导出。预测读取只在内存规范列名，不写盘或交付。训练核心通过 [TrainingContext](doc/workflows/training_run.md#training-context) 使用调度和交付服务。
- 实验代码按领域放在 `src.res.experimental` 下，[GP](doc/modules/gp_strategy.md) 和 [RL](src/res/experimental/rl/README.md) 分别从 `gp` 和 `rl` 导入。父包不预载实验依赖。迁移时保留结果路径，历史续跑按原提交和指纹验证。
- 日更中间数据计算接入 [Custom Updater](doc/modules/data_pipeline.md#10-custom-update-layer-updatecustom)。基础加工放 `src/data/transform/`，研究产物放 `src/res/derived/`。继承 `src.data.update.basic.BasicCustomUpdater` 自动注册，用 `cls.logger` 记录进度，见[注册示例](doc/modules/data_pipeline.md#register-custom-updater)。用 `UPDATE_STAGE` 声明启动时点、`DEPENDS_ON` 声明依赖，`UPDATE_ORDER` 仅用于同阶段就绪项排序。保留独立的下载、因子和模型入口。全量和选择性更新共用顺序，选择性更新只执行已选项。
- [数据质量治理](doc/modules/data_pipeline.md#数据质量治理)按重要性分级。涨跌幅、复权收益和财务报表等核心数据同时做持续监测和集中历史排查，非核心数据按影响按需处理。行情及复权异常先限量复查原供应商，优先定向修复原始数据并验证前后衔接。仅在供应商仍未修正且证据充分时使用 supplement，原始修复验收后撤销对应补充并留档。复权现行目录只放核准指令与直接原报证据，旧审阅版本、撤销决定及实发清单独立保存，见[行情核查](doc/workflows/history_price_evidence.md)。[复权日检](doc/workflows/adjfactor_daily.md)只隔离补算、留证和登记日更邮件，生产发布及下游单独决定。财务数据沿用下述 PIT 机制，不适用行情的供应商优先修复及撤补流程。
- 财务取证、补充及回放按 [PIT 规则](doc/workflows/financial_pit_review.md#取证与回放约束)，不得凭估算或建议自动改写、核销。[Feather 历史披露补充](doc/workflows/financial_pit_review.md#feather-历史披露补充)随逐值证据交付，纳入 v3 全量回放，核对主进程及计算进程输入指纹，不继承 v2 回执。新回放按[全历史重算与本机验收](doc/workflows/financial_pit_review.md#全历史重算与本机验收)核对冲突归档和后续更正边界，保留旧账本。v4 启动前核对[全历史区间预检](doc/workflows/financial_pit_review.md#全历史区间预检与本机分流)，不得复用旧代次准入或凭汇总自动选行。v4 完算后按[验收包](doc/workflows/financial_v4_acceptance.md)核对生产追赶与回退，切换单独确认。仅按清单归档已退役文件，百度备份排除数据根下的 `archive/`。历史回放先查[同版候选与区间回执](doc/workflows/financial_pit_review.md#同版候选预检与分区验收)，保留既有进度。日更财务检查按[增量与附件流程](doc/workflows/daily_update.md#财务非首次版本附件)串行执行。独立公告下载和日更按[补抓流程](doc/workflows/daily_update.md#announcement-recovery)核验最终回执与分区。存储盘点独立执行，日更只读摘要。两项独立任务只归档不发信，公告和存储的服务器日志用英文。
- 独立手动代次 `cne5_adj_v1` 按[行情与下游准入](doc/workflows/history_bse_dependents.md)在原值阶段前核验已定向重取的北交所行情与估值，不在回放中补写，按[验收包](doc/workflows/financial_v4_acceptance.md#可选复权衔接)核对严格持有期和分阶段回执。不得插入既有 v4，也不得将原始行情或估值副本列入切换清单。按[联合交接](doc/workflows/history_governance.md#编排和放行)保留两份旧停点并核实华泰已让出。六张面板由手动代次统一补缺和重建，持续维护只读核验正式发布。
- 模型开发、训练、续跑及目录按 [learndl-models](.agents/skills/learndl-models/SKILL.md#entry-points-and-model-contracts)。非生产自动更新先查[排除项与正式 fit 凭据](doc/workflows/training_run.md#非生产模型的首次训练与更新)。仅缺测试时锁定原构建补测，禁止直接重置含训练的清单。模型管理和交付按 [learndl-artifact-exchange](.agents/skills/learndl-artifact-exchange/SKILL.md)。
- 本机 Orca 新建或改版非空待训练清单时，由生成清单的助手在原对话运行 `.venv/bin/python -m src.ops.worklist_analysis origin 清单名`（不带 .yaml），按[整组完成分析](doc/workflows/training_run.md#整组完成分析)写入顶层 `analysis_origin`。无原对话用 `none`，旧清单自动补录。
- 业务 API 和控制台不导入终端命令。共用提示、选项和会话放在 `src.api.interaction`，该包不导入 `cli` 或 `pkgs`。显式传参的看板调用和存储扫描保持无交互。
- 项目控制台与任务中心不互相导入。共享 Web 组件放在 `src.api.web`，业务查询放在相应运维模块。脚本头和参数声明使用 `src.ops.tasks.script_header` 或 `src.ops.tasks` 公共入口。
- 遵守[任务与运维边界](doc/architecture.md#任务与运维边界)。后台查询、日志归档和进度发布直接使用 `src.ops.tasks`，运维层禁止导入 `src.api`，基础设施和数据层禁止导入 `src.ops`。

- 调度、历史修复、Watchdog、版本补丁及手动或自动升级按 [learndl-automation](.agents/skills/learndl-automation/SKILL.md)。租约、队列、账本或恢复票据变更须核对新旧进程及持久状态，破坏兼容性时更新 `configs/automation/process_contracts.json` 并提供迁移步骤。变更[手动升级行为](configs/automation/README.md#一条命令升级服务器)须有明确需求并同步回归测试和运维文档。[仅授权远程安装](configs/automation/README.md#仅授权远程-watchdog-安装)使用独立原生终端，不拉取代码，项目不接收密码。
- 故障分流、归档、旁路试修与任务版本取证按 [learndl-debug-knowledge](.agents/skills/learndl-debug-knowledge/SKILL.md)。仅收录自然发生的故障，历史授权不得沿用。
- 终端、控制台和编号脚本按[脚本头与入口](doc/modules/interactive_app.md#脚本头与入口)。

## 可视化报告

默认交付可独立打开的单个 HTML，含用户所说的 Canvas 报告。用户明确指定其他格式时从其要求。保存到 `results/custom/<主题>/<报告名>.html`，内嵌图表、数据、样式和交互脚本，不依赖 Cursor、React 运行环境、本地服务或 CDN。交付前将文件单独复制到其他目录，用普通浏览器离线检查主要图表、明细交互和窄屏布局。回复给出报告链接并直接展示关键图表图片。

## 文档与发布

- 发现重要或有长期价值的功能缺口、架构缺陷或改进时，自动简记到 [ROADMAP.md](ROADMAP.md) 并合并同类项。按[路线图规则](doc/README.md#路线图)在同次交付中划掉完成项并按月归档，保留部分完成项，单列实测须通过后才归档。
- 每次升级、跨模块重构或重要接口、配置、流程变更，交付前从[文档导航](doc/README.md)和 [索引](doc/_index.yaml) 定位受影响说明，对照源码、配置、测试复核职责、入口、命令和步骤。仅修订有变化的内容并一同交付。开发约定或专项流程变化同步本文件和相关技能，包内 README 已详述的引用其路径。迁移、改名或源码调整同步导航、引用和索引，检查路径与链接。
- 文档出错时原处标注 `<!-- STALE: reason -->`，运行 `uv run --frozen python scripts/0_check/.2_update_context.py --mode stale`。
- 正式版本保留三段赋值，实验修订遵循[版本清单与撤销演练](doc/debug/plan.md#phase-2c-版本清单与撤销演练)。正式升级按 [learndl-release](.agents/skills/learndl-release/SKILL.md) 和[版本日志规则](doc/README.md#版本日志)在同次变更中将匹配的 `## v<version>` 置于 [CHANGELOG.md](CHANGELOG.md) 各版本之首，保留全部历史。发布复核运行 `python -m unittest tests.automation.test_version_patch.ReleaseNotesTest`。
