# 华泰 MASTER 九路重建实验

这套实验检验自建信号能找回多少华泰的截面排序、头部持仓与组合增量。研究依据为[华泰 2025 年 2 月 21 日报告公开副本](https://www.scribd.com/document/973651561/华泰证券-金工深度研究-与时偕行-Ai模型如何应对数据漂移-250221)图表 27–34、53–56、59 和[华泰金工署名转载](https://www.53ai.com/news/AIjinrong/2025030152679.html)。公开材料没有确认 SQL 表 `huatai.master_combined` 对应哪一版模型。这里以九路等权方案为研究假设，原表只进入评估。

首轮由 [ht_master_round1](../../configs/schedule/worklists/ht_master_round1.yaml) 安排九路 seed 42 训练，要求 v0.8.4，并等待 `ht_master_backfill` 验证 2010-01-04 至 2026-12-23 的六张输入表。[联合编排](../workflows/history_governance.md#编排和放行)期间由手动代次统一重建和补缺，发布后只核验。勿并行执行下方独立准备或训练命令。清单采用完整预算，训练和测试截止 2026-12-23。后续扩种子及回放使用手动入口。[自动更新策略](../../configs/preference/model.yaml)通过 `non_production_updates.exclude_modules` 排除 `ht_master` 的编号目录。

## 运行顺序

在已注册的主机上从项目根目录运行。先检查基础数据与磁盘，再选少量日期验收。首次历史构建必须显式指定起点。

```bash
PYTHONPATH=. .venv/bin/python scripts/2_data/4_prepare_ht_master.py --start 20100101
PYTHONPATH=. .venv/bin/python scripts/4_train/4_train_ht_master.py --seeds 42
PYTHONPATH=. .venv/bin/python scripts/5_test/4_evaluate_ht_master.py --start 20170103 --builds 1
```

最后一条仅适用于九路均在 1 号目录的情况。已有其他试验构建时，以训练返回的每路目录编号为准。以下 Python 示例按实际编号做评估，可分阶段执行。

```python
from src.api.pkgs import DataAPI, ModelAPI

DataAPI.prepare_ht_master(start=20100101)
first = ModelAPI.train_ht_master()
result = ModelAPI.evaluate_ht_master(builds=first)
```

先核对首轮覆盖和单卡资源，再手动扩至五种子。保存首轮编号并追加新结果。

```python
extra = ModelAPI.train_ht_master(seeds=(43, 44, 45, 46))
all_builds = {name: first[name] + extra[name] for name in first}
result5 = ModelAPI.evaluate_ht_master(builds=all_builds)
```

- 单路可传 `branches='htm_pv1+htm_a158_master'`，数据可传 `datasets='htpv1+hta158'`。每个种子依次跑所选支路。使用 `ModelAPI.schedule_model`，以 `resume_selection='latest'` 匹配训练定义和种子，明确选 `full` 预算。中断后可重跑相同命令，缺少可恢复节点的构建可能另开目录。单独通过通用训练脚本启动时也需选择 full。
- 特定编号通过 `builds={'htm_pv1': [1, 3], 'htm_mf93_gru': [2]}` 指定。每支路内不允许重复随机种子。评估读取指定目录 0 号模型的 best 权重、第一列预测。没有早于信号日的节点时该路留空。缺失模型目录列入构建表并告警，损坏的配置或推理异常会中止。必须至少有一路样本外预测。
- 两条默认模型基准是 `master@master_day_alpha158@1` 与 `gru@gru_day_new@2`。可传 `baselines={'master_dense':'master@master_day_dense@1'}` 替换，空映射关闭额外模型对照。回放前检查这些归档是否在本机可用。回放默认通过项目 FinalSource 重新推理，只有确认历史面板和市场输入未变时才可传 `refresh=False` 复用预测缓存，变更训练输入后也要重新训练。
- 手动追加日线后调用 `DataAPI.prepare_ht_master()`，默认只检查最近 20 个交易日并跳过已有合法分区。更长缺口显式给起点。补齐旧分钟、财报、分析师或风险数据后，对受影响日期指定 `overwrite=True`。修订日线时检查后续最多 480 日的滚动影响，先修复已存在的原始 Alpha158。

## 数据与覆盖

[数据准备](../../src/data/preprocess/ht_master/panels.py)按年读日线，逐日向 `exposure` 写六个独立的 float32 宽表，首列为 secid。日线需要 479 个交易日预热，风险暴露使用当日行业哑变量和 size。基础分区整日缺失会明确失败。分钟线可缺，相关 24 列保留为空。财务通过 FinData 的披露时点接口，报告同时受发布日期与数据分区时间限制。详见[逐列定义、单位和近似等级](../references/ht_master_features.md)。

个股以信号日有正收盘和成交量为准。对每列有效样本按中位数上下 5 倍 MAD 截尾，零 MAD 时改用总体标准差，再按行业去均值并对行业内中心化市值回归，最后截面标准化。缺行业单列一组，缺市值用当日中位数。缺失字段保留 NaN，加载器在内存中转成保留值。前向时单列缺失置为标准化后的零，整期缺失由时间掩码排除，末期全缺时只退出该支路。停牌空窗不填前值，新股无需连续有效 70 日。标签未知的股票仍参与截面交互和推理，只在监督与指标计算时跳过。

- `hta158` 优先读取原 `exposure/alpha158`，对未收录股票用相同 Qlib 内核补算。13 个当日字段独立可用，滚动字段只保留对应窗口及前一日均有效的结果。
- `htmf93` 采用分档资金流、成交与流通规模数据。开尾盘用分钟涨跌估算净流，大额用股票当日成交额前 10% 分钟代理，无法识别逐笔主动方或订单大小。
- `htf64` 含 27 项财务及预期、37 项量价。序列取前 11 个已结束自然月的最后交易日，加上信号日，月末不重复取今天。
- `htpv1/5/20` 用截至信号日的复权 K 线，窗口从信号日向前对齐。周、月为 5、20 个交易日，序列内部无重叠，允许上市初期的短窗口。
- `market84` 按需读取沪深 300、中证 500、中证 1000 和中证全指，分别取当日收益和五个窗口的收益均值、收益波动、成交额均值比及波动比。保留成交额均值比的原始水平。四指数当天窗口不全时，六路门控模型当天不可用，量价路独立运行。

## 训练与显存

[九份配置](../../configs/schedule/current/ht_master/)共用[模型](../../src/res/algo/nn/model/ht_master.py)。每批一个交易日，使用交易后一天收盘起算的项目行业市值中性化收益，损失为负 Pearson IC，以验证集 Spearman 选优。AdamW 学习率 0.001，权重衰减 0.0001，最多 200 轮，早停耐心 10 轮。

| 配置名 | 个股序列 | 主干 | 目标 | 最长训练日 |
|---|---|---|---|---:|
| htm_pv1 | 60 × 6 日线 | 注意力池化 GRU | 10 日 | 2400 |
| htm_pv5 | 40 × 6 五日线 | 同上 | 10 日 | 2400 |
| htm_pv20 | 24 × 6 二十日线 | 同上 | 10 日 | 2400 |
| htm_a158_gru、htm_a158_master | 10 × 158 | GRU、MASTER | 10 日 | 2400 |
| htm_mf93_gru、htm_mf93_master | 10 × 93 | GRU、MASTER | 10 日 | 1440 |
| htm_f64_gru、htm_f64_master | 12 × 64 | GRU、MASTER | 20 日 | 1920 |

固定最后 240 个交易日槽位验证，节点间隔 240 日，按日历在训练与验证之间剔除 11 或 21 日，节点前 skip_horizon 为 12 或 22 日。可用历史不足时缩短训练，正式窗口至少留 720 日训练位置。少于 51 个有效标签的日期跳过。真实有效日数以训练批次记录为准。

后三组都以市场序列投影 Q、K，股票特征投影 V，时间注意力结果经 tanh 做逐特征残差缩放。可将 gate 改为 none 或温度 3 的 linear 做对照。GRU 压紧有效历史，MASTER 用 4 头时序注意力、2 头同日股票注意力和末时点查询池化，隐藏宽度 64。默认 `peer_mode=dense` 每次取 256 个查询，保留所有有效股票作为键值。显存仍不足时可单独建立 `latent` 对照，默认 32 个隐向量。切换模式需要另训并分开标注。

训练按一支路一进程内任务串行执行。宽表使用临时内存映射，缓存批次只存行号，按需展开。每千万条有效股票日的 158 维映射约 6.32 GB，需在 minibatch 所在盘预留空间。激活重计算由既有 CUDA OOM 回退触发。单卡验收运行下列测试，另核对实际全训练的峰值、耗时和吞吐。

```bash
.venv/bin/python -m unittest tests.models.test_ht_master.HTMTest.test_cuda_full_cross_section
```

## 合成和回放

[合成器](../../src/res/model/analytic/ht_master/signals.py)先对每支路各有效种子取均值，再按当天有效股票做总体 z-score，最后按股票等权平均可用支路。只剩一路也保留，零路输出 NaN。五个结果分别为三路量价 `htm_pv_combined`、三路门控 GRU `htm_gru_combined`、三路 MASTER `htm_master_combined`、六路门控 `htm_gated_combined` 以及九路 `htm_combined`。

[评估器](../../src/res/model/analytic/ht_master/engine.py)每次在 `results/custom/ht_master/` 新建目录。完成标志为最后生成的 `summary.csv`。结果仅供本机研究。

| 文件 | 核对项 |
|---|---|
| builds.csv | 来源表达式、实际种子、构建指纹、节点清单摘要和缺失原因 |
| signals_年份.feather | 按日期、股票保存各路分数、有效种子数、五种合成、支路数、九路齐备标记、上市天数及华泰覆盖标记 |
| coverage.csv | 行情和华泰两个分母、逐日覆盖、全路断档、缺失对照和上市不足 90 天、90–364 天、至少 365 天的分组覆盖 |
| daily.csv | 同股票排序相关、Top 50/100/250 交集、华泰前 50 在候选前 250 中的数量、规模与行业差、控制量价神经网络和行业市值后的残差相关、10/20 日 IC、RankIC、换手和扣费后收益 |
| paired.csv | 使用相同可调仓日的三路、三路加华泰、三路加自建收益及逐日净收益差。共同输入缺失时全部持仓不动 |
| summary.csv | 分区、年份和市场涨跌分组的日均指标、未年化 RankICIR、净收益、年化及最大回撤。涨跌组按全指近 20 日涨跌幅之和划分，分组净值只串联入选日期 |

截至 2025-04-22 为开发期，2025-04-23 至 2026-11-16 为留出期，之后停止读取华泰 MASTER，继续对自建信号及对照做收益跟踪。各段重置账户，跨段与未到期收益剔除。上市天数仅作诊断。华泰相似度只对同日共同股票计算，收益 IC 使用各自可配对样本。指标缺失时先看样本数量，缺失对照不记零。

组合对照从 [use_daily](../../configs/strategy/trading_port.yaml) 取华源 v5、东方 v3 和 gru_day_V1 三路，按项目 Amodel 预处理与合成。只使用对应日期的记录，缺一整路时该组合当天缺分。断更后配对表只比较三路与三路加自建。所有组合采用统一的研究口径，按当日分数选前 50，下一交易日收盘等权调仓，涨停禁买、跌停禁卖、停牌冻结，资金不足时按比例缩减买入。佣金每边 3 bp，滑点每边 10 bp，卖出印花税在 2023-08-28 前取 10 bp、此后 5 bp。缺报价持仓按最后价格冻结，需核对 frozen 和退市情况。未模拟逐笔成交、冲击、整手、退市清算和实盘筛选缓冲。卖方数据历史真实到账时刻仍需另核，回放假定次日收盘前可用。
