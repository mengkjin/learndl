# learndl 文档

从 [系统总览](overview.md) 了解数据、研究、交易与自动化之间的关系。可在 Git、编辑器，或将 `doc/` 作为 vault 在 Obsidian 中阅读。

## 模块

- [项目目录与依赖边界](architecture.md)记录代码归属、迁移清单和路径兼容约定。
- [异地服务器管理验收基线](references/remote_management_baseline.md)记录阶段回归与灾备范围。

- [项目基础设施](modules/project_infra.md)与 [终端启动](modules/shell_opener.md)
- [数据管线](modules/data_pipeline.md)与 [因子引擎](modules/factor_engine.md)
- [神经网络](modules/nn_models.md)、[Boosting 模型](modules/boost_models.md)与 [遗传规划](modules/gp_strategy.md)
- [日频 MASTER 模型族与单卡验证](modules/master.md)、[华泰 MASTER 九路实验](modules/ht_master.md)与[输入字典](references/ht_master_features.md)
- [Stock JEPA 日线实验](modules/stock_jepa.md)、[完整版输入字段和训练管线](modules/stock_jepa_full.md)与[V3 多周期修正和配对排期](modules/stock_jepa_v3.md)
- [交易与组合](modules/trading.md)
- [API 层](modules/api_layer.md)与 [CLI 与项目控制台](modules/interactive_app.md)

## 工作流与参考

- [真实故障经验库与历史盲测](debug/README.md)、[每日自动 Debug 计划](debug/plan.md)、[旁路观察和隔离试修](debug/shadow.md)和[财务 PIT 取证手册](debug/pit.md)
- [每日更新](workflows/daily_update.md)、[训练运行](workflows/training_run.md)与 [策略开发](workflows/strategy_dev.md)
- [财务数据冲突处理与 PIT 补充](workflows/financial_pit_review.md)
- [百度网盘备份与恢复](../runs/baidu_backup/README.md)
- [东方分钟与 L2 字段字典](references/dongfang_ms_l2_chars.md)与 [RCQuant 数据接入说明](references/rcquant_readme.md)
- [样本覆盖率改造计划](archive/plans/coverage_verify_config_49cccbb6.plan.md)与 [双分支依赖升级计划](archive/plans/双分支依赖升级.plan.md)记录历史方案。

## 维护

- [未来开发计划](../ROADMAP.md)记录项目的功能缺口、架构优化和待验收事项。

`doc/_index.yaml` 记录文档与源码的对应关系。修改行为时同步更新受影响的文档，保留与主题相关的包内 README 路径。对待查的描述在原处写入 `<!-- STALE: reason -->`。

从仓库根运行维护脚本，查看受影响的文档和待查标记。

```bash
uv run --frozen python scripts/0_check/.2_update_context.py --mode changed --target src/data/loader/trade_data.py
uv run --frozen python scripts/0_check/.2_update_context.py --mode stale
```
