# learndl 文档

从 [系统总览](overview.md) 了解数据、研究、交易与自动化之间的关系。可在 Git、编辑器，或将 `doc/` 作为 vault 在 Obsidian 中阅读。

## 模块

- [项目目录与依赖边界](architecture.md)记录代码归属、[任务与运维边界](architecture.md#任务与运维边界)、[按日信号与组合](architecture.md#按日信号与组合)、[研究服务与输出交付](architecture.md#研究服务)、[模型分包](architecture.md#模型分包)和[旧导入迁移表](architecture.md#研究模块与中间数据)。
- [异地服务器管理验收基线](references/remote_management_baseline.md)记录阶段回归与灾备范围。

- [项目基础设施](modules/project_infra.md)与 [终端启动](modules/shell_opener.md)
- [数据管线](modules/data_pipeline.md)、[Custom 注册示例](modules/data_pipeline.md#register-custom-updater)与 [因子引擎](modules/factor_engine.md)
- [神经网络](modules/nn_models.md)与 [Boosting 模型](modules/boost_models.md)
- 研究实验包括[遗传规划](modules/gp_strategy.md)和[强化学习组合与 TOP50](../src/res/experimental/rl/README.md)
- [日频 MASTER 模型族与单卡验证](modules/master.md)、[华泰 MASTER 九路实验](modules/ht_master.md)与[输入字典](references/ht_master_features.md)
- [Stock JEPA 日线实验](modules/stock_jepa.md)、[完整版输入字段和训练管线](modules/stock_jepa_full.md)与[V3 多周期修正和配对排期](modules/stock_jepa_v3.md)
- [交易与组合](modules/trading.md)
- [API 层](modules/api_layer.md)与 [CLI 与项目控制台](modules/interactive_app.md)

## 工作流与参考

- [真实故障经验库与历史盲测](debug/README.md)、[每日自动 Debug 计划](debug/plan.md)、[旁路观察和隔离试修](debug/shadow.md)和[财务 PIT 取证手册](debug/pit.md)
- [每日更新](workflows/daily_update.md)、[复权收益日检与日报](workflows/adjfactor_daily.md)、[训练运行](workflows/training_run.md)与 [策略开发](workflows/strategy_dev.md)
- [前瞻收益版本、生产切换与回退](modules/factor_engine.md#forward-return-cutover)
- [下一阶段的 Polars 合并准备](workflows/history_governance.md#下一阶段的-polars-合并准备) · [历史治理手动诊断](../diagnostics/history_202701/README.md)
- [统一历史重算的启动决策及 Polars 对照基准](workflows/history_governance.md) · [北交所定向重取及取证](workflows/history_bse_sources.md) · [北交所下游准入](workflows/history_bse_dependents.md) · [残差持有期](workflows/history_residual_audit.md)
- [分析师一致预期审计与历史修复](workflows/consensus_repair.md)
- [财务数据冲突处理与 PIT 补充](workflows/financial_pit_review.md)
- [联合编排与华泰单项暂停](workflows/history_governance.md#编排和放行) · [复权预验与清理边界](workflows/history_price_evidence.md#服务器预验与清理边界) · [v4 完算、生产切换与退役归档](workflows/financial_v4_acceptance.md)
- [v4 前的 ST、Universe 与重要下游历史修复](workflows/st_repair_plan.md)
- [百度网盘备份与恢复](../runs/baidu_backup/README.md)
- [东方分钟与 L2 字段字典](references/dongfang_ms_l2_chars.md)与 [RCQuant 数据接入说明](references/rcquant_readme.md)
- [样本覆盖率改造计划](archive/plans/coverage_verify_config_49cccbb6.plan.md)与 [双分支依赖升级计划](archive/plans/双分支依赖升级.plan.md)记录历史方案。

## 维护

从[项目约定](../AGENTS.md)查通用规则和专项入口。日常查阅先按标题或关键词定位所需章节，历史记录从下方两个主文件进入。

`doc/_index.yaml` 记录文档与源码的对应关系。修改行为时同步更新受影响的文档，保留与主题相关的包内 README 路径。对待查的描述在原处写入 <code>&lt;!-- STALE: reason --&gt;</code>，核实并修正后移除标记。

从仓库根运行维护脚本，查看受影响的文档和待查标记。

```bash
uv run --frozen python scripts/0_check/.2_update_context.py --mode changed --target src/data/loader/trade_data.py
uv run --frozen python scripts/0_check/.2_update_context.py --mode stale
```

### 版本日志

[CHANGELOG.md](../CHANGELOG.md) 保留当前主、次版本系列，历史索引放在第一条发布记录之前。按需查当前版和前一版，跨系列时从索引查前一版。自 v0.7.11 起，每次正式升级都在同一次变更中把与 `src/__version__.py` 匹配的 `## vX.Y.Z` 放在首个二级标题，按列表记录相对上一版的实际变化、兼容性、迁移和必要操作。详细步骤链接到相应手册。

主版本或次版本变化时，把上一系列完整移至 `doc/changelog/vX.Y.md`，保留版本标题、正文及倒序，更新根文件的当前系列和历史索引。保留更早的索引和归档。核对迁移前后的版本顺序、数量和内容，修正相对链接，检查引用及锚点。按[发布技能](../.agents/skills/learndl-release/SKILL.md)运行发布检查。

### 路线图

[ROADMAP.md](../ROADMAP.md) 只列待开发功能、架构与代码优化、待真机或实网验收。按主题合并同类项，简述问题和验收目标，进度明细与证据留在专项文档或任务记录中。

- 部分完成时只划掉已完成的部分，保留未决内容。开发已交付但仍需实测时，将验收单列，实际通过后才可划掉。
- 完成时在同一次交付中用 `~~…~~` 标记并将原条目移到 `doc/roadmap/YYYY-MM.md`，可注明版本。按归档月份追加，保留附注和链接。新月份在根文件历史归档处加链接，月档回链根文件。
- 迁移时核对每个原条目的去向、状态和内容，修正相对链接。两个归档目录均由 `doc/_index.yaml` 按目录关联到根文件。
