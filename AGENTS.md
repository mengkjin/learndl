# learndl 项目约定

## 可视化报告

- 本项目新建或更新可视化报告时，默认交付一个可独立打开的 HTML 文件。用户所说的 “Canvas 报告” 也采用此格式。用户明确指定其他交付格式时，按其要求执行。
- 将报告保存到 `results/custom/<主题>/<报告名>.html`。把图表、数据、样式和必要的交互脚本内嵌在文件里，使其复制到其他目录后仍能用普通浏览器离线打开，无需 Cursor、React 运行环境、本地服务或 CDN。
- 交付前，在浏览器中离线打开单独复制的 HTML，检查主要图表、明细交互及窄屏布局。聊天回复中给出报告链接，并将关键图表作为图片直接展示。

## 项目入口

项目技能统一维护在 `.agents/skills/`。通过 `src.api.pkgs` 的 DataAPI、FactorAPI、ModelAPI 和 TradingAPI 使用相应业务接口。模型、因子和组合参数由 `configs/` 管理。

目录职责、依赖方向及历史路径兼容约定见 [项目目录与依赖边界](doc/architecture.md)。
新调用方使用目标模块或领域公共入口。包内优先引用定义模块。v0.8.0 后运维代码统一使用 `src.ops`。首次切换前须排空并替换仓库外旧启动路径。对有实测启动收益的公共入口使用 `src.shared.lazy_exports`。

## Logging
Always use `src.proj.log.Logger` — never `print()` or stdlib `logging` directly.

## Python module declarations
- Apply these requirements when creating or editing `src/**/*.py`, including test modules under `src/`.
- Add a module-level docstring describing the module's purpose. It must be the first Python statement; shebangs, encoding declarations, and comments may precede it.
- Add `from __future__ import annotations` immediately after the module docstring, before ordinary imports and other statements.
- Define an explicit module-level `__all__` listing the intended public functions, classes, constants, type aliases, and intentional re-exports. Keep it synchronized with API changes; use `__all__ = []` for modules with no public API.
- Preserve public exports required by existing star-import consumers. Use the current module paths listed in [the architecture migration table](doc/architecture.md#第七阶段路径对照).
- Follow the existing `CheckCodeIssues` exemptions: `__init__.py` and `__version__.py` are exempt from all three presence checks; `src/shared/numeric/**`, `src/proj/core/literals.py`, and `src/proj/core/alias.py` are additionally exempt from the `__all__` presence check.
- Verify these declarations using the three presence checks in `src/api/cli/source_code.py` (`CheckCodeIssues`), in addition to Ruff and Pyright. Fix reported omissions in changed modules before completing the work.

## Path conventions
- **Never hardcode paths.** Use `PATH.xxx` from `src.proj.env.path`.
- Resolve machine-specific data locations through the registered machine profile. Register new hosts with `python -m src.ops.launcher register-machine`. Writers create the directories they use.

## Data and factors
- Correctness first; re-verify when changing data paths or transforms.
- Prefer vectorization and torch/polars when it clearly pays off; otherwise pandas.
- Data access: use `DateDataAccess` singletons (`TRADE`, `BS`, `MKLINE`, …) or `DataAPI`.
- Raw data I/O: use the `DB` table facade or `Load` and `Save` from `src.proj.db`.
- Factors: follow patterns under `src.res.factor` — choose the appropriate `FactorCalculator` subclass and implement `calc_factor(self, date: int)`. The metaclass registers concrete calculators.
- Respect existing cleaning choices: forward-fill → winsorize → industry neutralize → z-score.
- Point-in-time discipline for fundamental data: use `BS.qtr()` / `BS.ttm()`, never period-end raw values.
- 财务冲突按证券、报告期、字段和实际披露版本取证。人工修正写入对应的 `<table>/<secid>.json`，并验证修正前后的 PIT 查询。每日核对持续维护的完整分段日志，按实际披露版本去重，未经验收的冲突继续跟踪。取证、入库要求和历史验收见[财务数据冲突处理](doc/workflows/financial_pit_review.md)。
- `financial_replay` 先逐项取证，再优先回放直接相关的财务因子。核对 `scope/priority` 的复用范围和 `corrections` 的实际生效区间。检查 `universe_errors` 时同时查同阶段的 `values`，未解决分区阻止阶段验收。候选建议仅供核查，`pit_review` 完成或查到数值均不能自动核销冲突。
- 财务三表按实际披露日回查更正，按报告期核对默认合并表及调整前版本。单季和 TTM 研究查询按[历史序列与估算边界](doc/workflows/financial_pit_review.md#历史序列与估算边界)处理可见的累计基数。真实披露事件使用 `strict_financial_history()`，插值结果不得作为取证依据。旧回放、`financial_versions` 和 `financial_history_replay` 分别验收，禁止跨公式复用回执。
- 财务回放交接保留原账本。旧回放完成暴露阶段后记录 `handoff`，新回放独立核对因子，再验证统计、CNE5 和训练块中仍有效的旧产物。依赖这些产物的训练等待新回放完成。
- 用户明确指定暂用的争议候选在补充来源标为 `provisional`，另记入[暂用值记录](.resources/default_data/supplement/financial/PROVISIONAL.md)。该文件仅供人工查阅，不参与程序读取。暂用项仍待证据核销。

日更公告首轮失败后仅补抓未完成的交易所日期分区。所有公告下载共用独立互斥锁，补抓不继承日更执行锁。按[日更流程](doc/workflows/daily_update.md#announcement-recovery)核对主进程汇总。若日更先结束，按“仍在进行”提示中的路径检查最终回执和分区。任务成功或重复调用跳过均不能证明全部分区完整。

## 真实故障经验

维护[故障经验库](doc/debug/README.md)时仅收录自然发生的故障，排除预防性审查、加固及专门构造的审查失败。截图优先核对问答中的实际现象。原文及证据索引只留本机，历史授权不得沿用。财务 PIT 可自主取证和建议选值，取证结果不自动改写或核销生产数据。

[每日确认归档](doc/debug/README.md#每日确认归档)在本机全量记录真实故障。待确认方案只供排查，已确认且实际修复并验证后可作参考，原任务验收另行留证。否决、撤回和性能退化记为反例，禁止复用。跨日追踪未决项。财务补充逐版验证首版是否遮蔽后续更正。

故障分流按[分流步骤](doc/debug/README.md#收录和分流)分别说明触发条件与实际阻断，检查依赖、转换前后数据和同一任务的有效状态。证据不足时列出最小只读核查，保留待查。

[旁路观察和隔离试修](doc/debug/shadow.md)不得接管日报或发布。仅同因可复现的 R1 辅助改动可在副本试修，逐项和合批独立复判。历史缩小样本只用于演练，缺少原任务验收时不得核销。

核查任务版本时以[各进程启动记录](doc/modules/interactive_app.md)为准。保留父子差异、工作区改动和未采集项，不以当前 Git 提交回填历史。固定观察期用同一起点的最新累计快照，不叠加各批次。

## Historical data maintenance

- Register local historical repairs in `configs/automation/continuous.yaml`. Keep the task ID, stage IDs and explicit data revision stable across code-only updates. Freeze the repair scope, persist item receipts and mark finished stages.
- Call continuous-maintenance checkpoints outside writer locks. A checkpoint may wait in the same process for daily, weekly or nightly work, or unwind for a code update, version patch or Watchdog installation. See the [maintenance runbook](configs/automation/README.md#continuous-data-maintenance).
- Route DataBlock repairs through `maintenance_stages.rebuild_data_block` so task identity and shard progress reach Task Center.
- For holding publication retries, compare the live identity and missing dates separately. Verify retained empty dates against the original block and the frozen monthly slice. Check changed securities and values before accepting the result.
- Report durable stage completion with `maintenance_stages.stage`; use `progress` for cumulative persisted work in long stages. Keep report identities stable when extending a historical date range.

## Model training
- 自动更新非生产模型前检查 `non_production_updates.exclude_modules` 与构建的正式 fit 完成凭据。[华泰 MASTER](doc/modules/ht_master.md) 默认手动启动。手动和自动 Debug 修复训练异常后按[训练验收](doc/workflows/training_run.md#训练故障修复后的验收)逐构建核实原工单、fit、测试、重试资格和实际启动结果。仅缺测试时锁定原构建补测，禁止直接重置含训练的清单。未恢复须跟踪。
- [FactorSeq 跟踪配置](configs/experience/model/factor_sequence/STANDARD_MIGRATION.md)须等待对应的数据块验收。旧工作清单中已暂停的训练只凭匹配票据续跑，归档目录不参与新任务发现。
- 通过[模型管理工单](runs/artifact_exchange/README.md#服务器模型管理工单)按构建指纹管理停更、归档、作废与删除。完整恢复后默认停更。作废不可恢复，保留删除凭据，避免旧同步包重建副本。
- Entry: `ModelAPI.schedule_model(schedule_name)` — schedule configs live in `configs/schedule/current/`.
- For idle training that needs a historical repair, set `after_maintenance` on the dependent entry in `configs/schedule/worklists/` to the task ID in [continuous.yaml](configs/automation/continuous.yaml). See [worklist prerequisites](configs/automation/README.md#idle-worklist-training).
- Do not instantiate NN/boost classes directly; go through `AlgoModule` / `ModelAPI`.
- New architectures: subclass `BaseNNModel` in `src/res/algo/nn/model/`, implement `forward_tensor(x, **kwargs)`, and add the public name and constructor path in `src/res/algo/registry.py`.
- For staged NN training, define phase behavior and freezing in the model with `TrainingPhaseMixin`. Set the order and budgets in [train.phases](doc/workflows/training_run.md#training-phase-schedules). The shared `PhaseController` handles transitions and is incompatible with Global2Top.

## Backtesting and strategies
- Model all trading costs: commission, slippage, stamp duty, suspension limits.
- No lookahead: only information available at decision time.

## Script conventions
Every numbered pipeline script exposed to the terminal menu must have a YAML header block (lines starting with `#`, terminated by a blank line) that is parseable by `ScriptHeader.read_from_file()`:
```python
# coding: utf-8
# author: ...
# date: YYYY-MM-DD
# description: Short title
# content: Longer description
# email: True | False
# mode: shell | os
# parameters:
#   param_name:
#       type: str | int | float | bool | [opt1, opt2]
#       choices: schedules  # Optional dynamic source for a str parameter
#       desc: explanation
#       required: True | False
#       default: value
#       sensitive: False  # Set True for credentials and other private values.
```
Wrap `main()` with `@ScriptTool(task_name)` for task tracking, locking, and email.

## Interactive tools

- Start the terminal menu with `python -m src.ops.launcher cli`. Use `python -m src.api.learndl_monitor` for the Project Console and Task Center.
- The script selector lists numbered pipeline scripts. Files and directories starting with `.` or `_` are hidden. Scripts with their own argument parser can declare `entrypoint: standalone` and use a dedicated command.
- The CLI queries declared dynamic choices on demand and rechecks them before submission. Legacy script headers accept the seven original option spellings as static aliases. Parameter recall is explicit and limited to the current pipeline pane.

## 项目文档维护

从 `doc/README.md` 进入项目总览、模块说明和工作流。每次版本升级、跨模块重构或重要接口、配置、运行流程变更后，必须在交付前完成文档复核。

- 在对话中发现重要或有长期价值的功能缺口、架构缺陷或改进想法时，自动记入根目录的 [ROADMAP.md](ROADMAP.md)。每项只写功能或问题名称和简要描述，合并已有的同类条目。
- 完成相应功能改造或缺陷修复后，在同一次交付中用 Markdown 删除线（`~~…~~`）划掉路线图上的对应条目，可注明完成版本。单列的真机或实网验收在实际通过后标记完成。
- 根据实际变更和 `doc/_index.yaml` 找到受影响的说明，逐项对照当前源码、配置和测试，核实模块职责、使用入口、命令示例与操作步骤。将必要修订与实现一同交付。
- 开发约定或专项操作步骤发生变化时，同步修订本文件及 `.agents/skills/` 中对应的指引。包内 README 已详细说明的内容，在项目文档中引用其路径。
- 文档迁移、改名或对应源码调整时，同步维护导航、引用和索引。交付前检查改动涉及的路径和链接；复核后内容仍准确的，保留原文。

When a doc is found to be wrong, add `<!-- STALE: reason -->` inline and run:
```bash
uv run --frozen python scripts/0_check/.2_update_context.py --mode stale
```

## Data fetching policy
Ask the human before any new external scrape or introducing a new data provider.

## Repository hygiene
Do not suggest committing paths under `.local_resources/` or `.secret/` to git.

Watchdog 手动安装按生效任务、监视配置和实际安装目标的差异判定。Git 邮件与定期巡检共用同一判定。更改租约、队列、账本或恢复票据时，检查新旧进程和持久状态的兼容性；破坏兼容性的变更需更新 `configs/automation/process_contracts.json` 并提供迁移步骤。

正式版本保留三段赋值。实验清单仅影响完整显示版本与自动更新优先级。正式升级时核对累计修改并移除清单。按[版本清单与撤销演练](doc/debug/plan.md#phase-2c-版本清单与撤销演练)检查连续修订、人工修改与前向撤销。正式升级和已核验的实验升级共享[一小时优先窗口](configs/automation/README.md#upgrade-priority)，普通提交不请求训练退出。切换开始后必须由新进程核验。

服务器手动清理拉取并更新 Watchdog 时，使用 `bash runs/install_schedules.sh upgrade`。手动 Git Pull、Project Upgrade 及其 SSH 远程入口默认在业务任务运行时也直接拉取，不以任务中心状态、维护锁或代码租约作为拉取条件。Watchdog 自动拉取继续遵守任务准入和锁。两个 Project Upgrade 入口拉取后立即检查 Watchdog 安装差异，没有新提交也照常检查。无差异即报告成功；有差异时显示精简 diff，按主机策略重新进行 sudo 密码认证，无需输入 y，登记延时安装后退出。前台不等待空闲、版本补丁或实际安装。版本补丁由后台 Git 维护按账本和原有准入规则执行，空补丁版本可在共享代码租约和账本事务下自动推进。变更此行为须有明确需求并同步维护回归测试及运维文档。SSH 调用与版本补丁时序见[升级说明](configs/automation/README.md#一条命令升级服务器)。

## Post-edit checks (substantive code changes)

Starting with v0.7.11, every version bump must ship a release entry at the top
of the repository's `CHANGELOG.md` in the same release change. Use a
`## v<version>` heading matching `src/__version__.py` and describe the actual
changes since the preceding release, including migrations and operator actions
when applicable. Retain prior entries. Release review runs
`python -m unittest tests.automation.test_version_patch.ReleaseNotesTest`.
```bash
.venv/bin/ruff check src scripts
.venv/bin/pyright --pythonpath .venv/bin/python src scripts
```


### Python checks and diagnostic boundaries

- Run Ruff with the full project configuration and Pyright with the project interpreter. Check changed tests explicitly because the main Pyright include list covers source and scripts.
- Give `ContextVar` its actual value type, including `None` when appropriate. Use `TypedDict` for fixed mixed-type records, and match signatures to the containers and literals passed by callers.
- Narrow optional values before using them, including paths and operands. Fix the type at its source instead of adding broad `Any`, blanket ignores or weaker lint settings.
- Put each statement on its own line and use indented control-flow blocks (`E701/E702`). Remove imports when their callers disappear.
- Keep one production implementation. Benchmark drivers and profiling hooks belong in diagnostic tools, and reference implementations belong in tests. Removing a diagnostic also requires checking its scripts, scheduled entry points, imports and tests.

### Model directory layout

Use `metadata_path` from `src.shared.model_provenance` for model identity, schedule ownership, lifecycle state and node/evaluation manifests. Keep training configuration under `configs/`, weight nodes under `archive/`, resume data under `snapshot/`, run captures under `logs/html/` and research outputs under `results/`. See [the training workflow](doc/workflows/training_run.md#model-directories-since-v0723).

Keep compact epoch workbooks in `results/metrics/`, with batch counts per attempt, redo, phase and epoch. Keep complete batch workbooks in `snapshot/metrics_full/` and deliver only the compact workbooks through model-build exchange.

Use `src.shared.model_manifest.ModelManifest` for lifecycle reads and writes. Preserve the logical node digest used by evaluation approvals and the top-level node keys used by installed backup workers.
