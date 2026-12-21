# Stock JEPA V3 单模型实验

[模型](../../src/res/algo/nn/model/stock_jepa_v3.py)用截至 T 日的个股、市场历史和金融先验预测未来状态的变化。模型独立输出一个选股分数，不读取其他模型的预测。所有变体使用新构建，旧版 Full 和 Rank 权重保持原有格式。

## 配对排期

[独立 worklist](../../configs/schedule/worklists/jepa_v3.yaml) 要求项目版本至少为 0.8.0。六个调度均在 [stock_jepa](../../configs/schedule/current/stock_jepa/) 下，按表中顺序进入空闲训练队列。各项从数据准备开始，包含拟合和测试。自动运行要求 worklist 已提交，并已同步到训练机。

| 调度 | 变体 | 检验内容 |
| --- | --- | --- |
| stock_jepa_v3 | top | 多周期目标、锚点修正、截面交互和头部损失全部开启 |
| stock_jepa_v3_no_jepa | no_jepa | 同维度、同截面交互和头部损失。直接用收益监督学习先验映射和历史分支，关闭教师与未来状态损失 |
| stock_jepa_v3_history | history | 仅用历史分支，金融先验和修正坐标置零 |
| stock_jepa_v3_prior | prior | 在 history 上加入 16 维岭回归先验 |
| stock_jepa_v3_revision | revision | 开启先验映射、教师和门控修正，关闭截面交互和头部损失 |
| stock_jepa_v3_peers | peers | 在 revision 上加入 32 个共享向量，最后一阶段只用 MSE |

首轮按项目探索模式 `sparse`、`step: 4` 在 2017-01-03 至 2026-12-16 间每四个候选模型日期选一个，保留每个入选节点的 1,000 日训练窗口。抽稀只改变重训频率，拟合仍每 5 日用一个完整截面。种子 42，启用配对训练种子。按相同成熟信号日和交易日核对收益与覆盖率。主模型与 no_jepa 比较两种训练方案的净差异，首阶段监督目标、参数更新和选轮指标会不同。peers 对 top 隔离头部损失。历史报告中采用其他重训频率的模型只作参考。

```bash
.venv/bin/python -m src.ops.scheduling.idle_worklist worklist-status
.venv/bin/python -m unittest tests.models.test_stock_jepa_v3 tests.models.test_jepa_full_data
```

## 输入和目标

复用 [Full 的点时数据面板和逐年先验](stock_jepa_full.md)，需要现有 day、y 的 `std_lag1_10` 及本地 index_daily 的 000300.SH。保留最早训练年份前至少两年的行情用于暖机和先验校准。每个节点验证开始前冻结标准化统计与岭回归系数，随权重归档，推理不重新拟合。不要用未来标签筛选历史股票池。

- 189 行原始日线构成 126 行 40 维描述符。取末 120 日，前 100 日按每 5 日打包，末 20 日逐日编码。逐日部分另附 8 维非线性特征。两层四头 Transformer 输出 96 维上下文。
- 先验沿用 5 和 21 日回归统计。V3 的状态目标从 T+1 收盘起算，分别使用 T+2 至 T+6、T+11、T+21 的日变化。最短路径也要求入场日有效，较远的缺口只屏蔽尚未走完的周期。训练和验证隔离 21 日，节点前跳过 22 日。
- 各周期有 11 个显式坐标。它们包括波动、下行波动、振幅、换手、最大回撤，前后段换手和收益变化，累计对数收益、正收益日占比、最差单日收益、累计收益截面分位。另有 8 个 EMA 教师坐标，只编码窗口内的逐日量价和相对市场变化，排除跨越历史边界的滚动统计。按周期分别在有效截面标准化，共 57 维。
- 收益头使用 T 日描述符、最近 20 日描述符均值、历史上下文、原始先验、锚点和门控修正。前向分数不读取未来路径、可用性掩码或标签。测试和推理只传历史。

## 训练及验收

三个阶段分别最多 8、6、4 轮，使用[项目阶段控制器](../workflows/training_run.md#training-phase-schedules)。每次切换从上一阶段验证最优点恢复并重建优化器。

1. 表征阶段用在线映射拟合教师目标，历史网络估计相对 EMA 锚点的修正。两项误差分别计算，修正梯度不会更新锚点。门控修正按当日全体股票去均值。仅在优化器更新后推进 EMA。按验证 `loss_jepa` 最小选轮。纯监督变体用 MSE 和验证 RankIC。
2. 冻结表征，按标准化 10 日收益训练读出层。缺少标签的股票仍可为截面交互提供历史信息。
3. 学习率降至 0.2 倍，微调读出层与修正预测器，history 和 prior 微调历史池化层。top 与 no_jepa 在 MSE 上增加前 5% 和 1% 的限权软排序损失。两个收益阶段均按验证 RankIC 选轮。

核对 `results/metrics/` 中的 `valid_epoch_accuracies`。表征阶段的 `revision_r2` 是修正相对单独锚点的平方误差改善率。分组列 `risk_r2`、`change_r2`、`return_r2`、`rank_r2`、`embedding_r2` 分别对应风险与交易活跃度、前后段变化、累计收益、收益分位及教师坐标。`revision_cos` 是修正和目标残差的余弦，`coverage` 是股票与周期组合中有效的比例。工作簿按批次取平均。风险预测改善不能证明收益排序改善，还要看样本外 RankIC、前 5% 标准分和同成本下的 Top 50 超额、回撤与换手。

CUDA 支持时按 512 股分块执行 BF16 历史编码，截面交互、门控去均值和排序损失保留整日截面。启用项目的显存不足重试，必要时重算历史编码。4090 实际峰值需要在服务器运行以下检查，并核对真实任务的完整首个节点。

```bash
.venv/bin/python -m unittest tests.models.test_stock_jepa_v3.StockJEPAV3Test.test_full_date_cuda
```
