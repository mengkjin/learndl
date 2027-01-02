# 2027 年 1 月历史治理手动诊断

本目录保留本轮历史调查的复核方法。默认测试发现不会选取 `check_*.py`。这里的证券集合、日期、证据摘要及旧版补充数量只适用于对应取样。正式日更、持续维护、生产验收均不依赖此目录。

在仓库根目录运行整组手动自检，无需发起下载或历史回放。

```bash
.venv/bin/python -B -m unittest discover -s diagnostics/history_202701 -t . -p 'check_*.py'
```

- `check_adjustment_snapshot`、`check_supplement`、`check_closed_listing` 复核旧版补充与上市主体。旧簿存于 [20270102 审计目录](../../.resources/default_data/audit/adjfactor/20270102/)，不要移回活动目录。
- `check_financial_bse*`、`check_financial_price*` 与其余 `check_history_*`、`check_consensus_coverage` 复核本批行情、冻结窗口、重叠和对照工具。部分历史路径已经退役。通过自检不代表当前实机输入已通过准入。
- `history_*.py`、`consensus_coverage.py` 是独立取证工具。实际取证需先核对[历史治理说明](../../doc/workflows/history_governance.md)中的外部样本、输出目录和命令。不要作为常规测试运行。

持续适用的行为由 [数据测试](../../tests/data/) 和 [运维测试](../../tests/automation/) 覆盖，包括同证券前填、换码、日更告警、接力续查，以及阻止旧回放自动插入新步骤。
