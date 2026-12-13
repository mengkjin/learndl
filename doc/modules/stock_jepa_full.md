# Stock JEPA 完整版 · A 股日频输入与训练

用 T 日收盘时可见的个股和市场状态，预测 T+1 至 T+21 的路径表征。收益头负责把冻结后的表征转成股票排序分数。默认的两个调度共用数据、表示目标、参数规模与随机种子。

| 调度 | 收益头能看到的内容 |
| --- | --- |
| [stock_jepa/stock_jepa_full](../../configs/schedule/current/stock_jepa/stock_jepa_full.yaml) | 40 维历史均值、16 维先验、128 维锚点、128 维修正量 |
| [stock_jepa/stock_jepa_full_no_revision](../../configs/schedule/current/stock_jepa/stock_jepa_full_no_revision.yaml) | 同一组输入，最后 128 维固定为零。表示阶段仍训练修正分支 |

[原论文附录 B、C](https://arxiv.org/html/2610.07006v1#A2) 给出 28 个个股特征、12 个市场特征及六个分组。[附录 F](https://arxiv.org/html/2610.07006v1#A6) 描述年度扩展拟合和时间切分。下文的逐列公式是针对项目 A 股数据的设计。窗口选取兼顾一周、一个月和一个季度，蜡烛形态与滚动统计的构造也参考了 [Qlib Alpha158 的定义](https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py)。

## 原始数据和样本时钟

| 项目来源 | 读取范围 | 作用 |
| --- | --- | --- |
| [day](../../src/data/preprocess/processors/trade.py) | 复权开、收、高、低、VWAP，流通换手率 `turn_fl` | T−188 至 T 共 189 个交易日，前 63 天给滚动统计暖机，随后生成 126 行。前五列保留现有日线复权和 VWAP 缺失时用收盘价替代的口径 |
| [index_daily](../../src/data/preprocess/jepa_full.py) 的 `000300.SH` | 沪深 300 指数收盘点位，对齐项目交易日历 | 提供大盘基准。缺失点位保留为空，重复日期报错 |
| 同一日线面板的当日横截面 | 按交易日逐日取有效股票，包含历史上有记录、后来退出的股票 | 计算等权收益、离散度、市场宽度与活跃比例。先计算市场，再选择建模股票 |
| 日线与指数的后续已实现数据 | T+1 至 T+21 | 仅拟合和验证表示损失时使用。测试、预测和回放无需未来路径 |
| [y](../../src/data/preprocess/processors/labels.py) 的 `std_lag1_20` | T+1 收盘至 T+21 收盘 | 项目已有的行业和规模中性化收益排序标签。按有效截面标准化，用于训练收益头和计算 RankIC |

股票池使用日线证券轴。避免用标签是否存在定义市场。全市场等权刻画一只普通股票所处的环境，沪深 300 则反映大盘权重股的走势。两者可以区分普涨和大盘股集中上涨。市场特征在同一天对所有股票相同，靠与个股历史、相对市场暴露的交互影响排序。财报、卖方预期、宏观发布值和日内数据均无需额外接入。

## 40 列字段字典

列号从 1 开始，机器可读顺序见 [FEATURE_NAMES](../../src/data/preprocess/jepa_full.py)。价格记为 O、C、H、L、V，其中 V 为 VWAP。令 r 为日对数收益，u 为日线块的原始流通换手率，m 为逐日等权市场对数收益，b 为沪深 300 日对数收益。所有窗口含当日，收益按日求和。输入波动率和离散度用总体标准差，均不年化。

| 列 | 字段 | 定义与用途 |
| --- | --- | --- |
| 1–4 | ret_1, ret_5, ret_21, ret_63 | 1、5、21、63 日累计 r，区分短期反转和趋势 |
| 5–6 | gap, intraday | ln(O/前收)、ln(C/O)，分解隔夜与日内变动 |
| 7–9 | vol_5, vol_21, vol_63 | r 的 5、21、63 日标准差 |
| 10 | downside_21 | 21 日 min(r,0) 的均方根，保留下行风险 |
| 11 | parkinson_21 | 21 日 ln(H/L) 平方均值除以 4ln2，再开方 |
| 12–14 | range, close_position, close_vwap | ln(H/L)、收盘在当日对数高低价区间的位置、ln(C/V) |
| 15–16 | drawdown_21, position_63 | 距 21 日最高收盘的正对数距离、收盘在 63 日最高价和最低价之间的位置 |
| 17–19 | log_turnover, turn_mean_5, turn_mean_21 | ln(1+u)、5 和 21 日 u 均值 |
| 20–22 | turn_cv_21, impact_21, return_turn_corr_21 | 21 日 u 的变异系数、绝对日收益之和除以换手率之和、r 和 u 的相关系数。价格冲击为单位换手代理，单位取决于 u |
| 23–25 | excess_1, excess_5, excess_21 | 1、5、21 日累计 r−m，扣除同期市场方向 |
| 26–28 | beta_63, idio_vol_63, market_corr_21 | 63 日 r 对 m 带截距回归的斜率和残差标准差，21 日 r 和 m 的相关系数 |
| 29–32 | ew_ret_1, ew_ret_5, ew_ret_21, ew_vol_21 | m 在 1、5、21 日的累计值及 21 日标准差 |
| 33–35 | dispersion, breadth, active_fraction | 当日 r 的截面标准差、上涨家数与下跌家数之差除以相邻两天收盘均有效的股票数、昨收有效且今日有收盘和正换手的股票数除以昨收有效数 |
| 36–40 | csi300_ret_1, csi300_ret_5, csi300_ret_21, csi300_ret_63, csi300_vol_21 | 1、5、21、63 日累计 b 和 21 日标准差 |

- 等权市场每天重新等权。取相邻两日有正收盘的股票，先平均 C/前收，再取自然对数。平收收益为零。缺失收盘的股票仍可能进入活跃比例分母。该比例衡量行情覆盖和交易活跃度，精确的涨跌停、停牌、买卖限制由组合评估处理。
- 位置统一为 2 × ln(C/低点) / ln(高点/低点) − 1，平盘为零。各统计量独立检查其窗口。缺口、无效价格和无法定义的比值保留空值，按相应历史块均值填补，标准化后为零。
- 入样要求 189 日内至少 180 行六列有效，首尾有效且 T 日换手为正。有效行要求五个价格均为正、换手非负且六列有限。市场历史 126 行需全部有效，缺口会报告日期。完整的 21 天后续行情才参与教师损失。缺收益的股票可参与表示学习，收益损失仅在有标签的股票上计算。拟合或验证截面需要超过 50 个可监督样本。
- 缩小股票池会改变市场均值、分散度、相对强弱和先验估计。研究和部署应保持相同市场范围。按证券编号取前若干只仅适合验证管线。

## 先验、训练与推理

1. **年度先验。** 对每个训练年份，用早于该年首个交易日且已走完 21 日的历史样本拟合一次。历史起点由所加载的日线和指数覆盖确定，早于 189 日暖机的记录无资格。原点价格为 T 日收盘，5 和 21 日各算累计对数收益、日收益样本标准差、含初始收盘的最深对数回撤（非正）、相对逐日等权市场的累计超额。更换训练年份时，上一年末此前未兑现的样本也会按到账日期补入。[增量岭回归](../../src/data/preprocess/jepa_ridge.py)
2. **历史标准化。** 累积 64 位统计量。每列用截至该块的历史均值和标准差，未观察列置零。岭回归保留截距，斜率惩罚为 20。为了按块累积后能重新标准化旧样本，历史设计矩阵保留未截断值。在应用时把标准化特征和预测截到 ±8。将八项预测按该块历史目标矩标准化，拼接八项残差尺度相对目标尺度的对数比，得到 16 维先验。后八维在同一块内共享。
3. **时间隔离。** 项目按节点滚动。默认 1,000 个交易日、每 5 日抽一个截面。按时间划分训练和验证，删除 T+21 触及首个验证日的训练样本。验证期开始前重新拟合一次先验，贯穿验证和该节点的样本外预测。最晚拟合信号日为节点前第 23 个交易日。每个节点重新训练。[组批与切分](../../src/res/model/runtime/data/jepa.py)
4. **表示阶段。** 模型把 126×40 的序列按每 7 天一组编码成 18 个时间块。两个半窗分别遮住连续 21 天，六组输入各以 25% 概率整组遮蔽。教师编码后续 21×40，无掩码。在线先验映射拟合教师，历史表示预测教师相对移动平均锚点的标准化位移，分支间截断梯度。用验证集 JEPA 损失最小的权重进入下一阶段。[完整模型](../../src/res/algo/nn/model/stock_jepa_full.py)
5. **收益阶段。** 关闭掩码和教师更新，冻结表征，只训练 312→256→1 的 MLP。使用项目 MSE，按验证 RankIC 选权重。模型保存验证边界前的均值、标准差、斜率和残差参数，共 408 个数。推理时只提供 189 天原始数据所衍生的历史，自动从权重恢复变换，避免短窗口重拟合。
6. **评价。** 未来 21 行的长窗指标与历史存在自然重叠，潜空间损失会奖励部分易于持续的状态。检验新增预测信息时，将两个调度按日期和股票对齐，比较逐日 RankIC 差、年度稳定性和覆盖率。用至少覆盖持有期的分块重采样评估差异。组合评估另按相同成交规则、佣金、印花税、滑点、涨跌停和停牌约束处理。

与[论文的下游评估](https://arxiv.org/html/2610.07006v1#A4)有几处差异。项目的监督任务选 T+1 收盘起的 20 日中性化收益，保留交易滞后。论文预测 T 收盘起的 21 日累计对数收益。这里用各历史块自己的目标矩，并在验证前冻结先验至本节点结束。网络压缩为两层四头，教师与锚点的 EMA 衰减率取 0.99。[原项目版](stock_jepa.md)则用 11 个描述符和 10 日监督标签，两版的 RankIC 应在相同目标下重算后比较。

## 单独检查输入

以下示例只读取本地数据，复核一个预测日的原始历史、标准化结果和当年先验。检查其他年份时，相应修改年度边界和数据范围。这里的年度先验用于研究训练样本。生产预测由模型读取归档参数。

```python
import numpy as np
import torch

from src.proj import Logger
from src.res.model.runtime.data.jepa import JEPAPanel
from src.res.model.runtime.data.module_data import ModuleData

data = ModuleData.initialize(
    ['day'], ['std_lag1_20'], 'fit', filter_date='20220101~20241227', use_day_universe=True,
).load()
panel = JEPAPanel(data)
stop = len(panel.dates)
rows = panel.eligible[:, -1].nonzero().flatten()
raw = panel.sequence(rows, stop - 126, stop)
annual = panel.calibration(int(np.searchsorted(panel.dates, 20240101)))
history = annual.standardize(raw)
prior = annual.prior(raw[:, -1])
assert len(rows) and torch.isfinite(history).all() and torch.isfinite(prior).all()
Logger.stdout(f'{panel.dates[-1]}  history={tuple(history.shape)}  prior={tuple(prior.shape)}')
```

## 运行与资源

常规预处理继续产出 day 和 y。额外依赖是本地沪深 300 日收盘数据。历史校准还需要最早训练年份开始前的已兑现样本。保留至少两年的前置历史，能覆盖 189 日暖机和 21 日结果并增加可拟合截面。日线或指数到期较早时，将评估终点设为二者共同覆盖的交易日。以下命令走[项目阶段控制](../workflows/training_run.md#training-phase-schedules)，先按探索预算运行。

```python
from src.api.pkgs.model import ModelAPI

ModelAPI.schedule_model(
    'stock_jepa/stock_jepa_full', short_test=False, resume=0, stage=0,
    training_mode='quick', lifecycle_options={'window': 600, 'max_epoch': 6, 'step': 2},
    override={'model.end_date': 20241227},
)
```

完整训练使用 `training_mode='full'`，表示阶段最多 12 轮，收益头 6 轮。运行配对对照时替换为 `stock_jepa/stock_jepa_full_no_revision`，保持相同起止时间、窗口和预算。

市场数据按日存一行，个股特征按证券和日期各存一次。组批时按需展开历史。5,600 股 × 4,500 日 × 28 列 FP32 约 2.63 GiB 主机内存，另需原始行情、标签与临时数组。6,000 股单批历史和未来输入分别约 115.4 MiB 和 19.2 MiB。注意力只沿股票各自的时间轴计算。CUDA 检查在两个阶段各执行两次参数更新，并记录峰值，分配预算为 20 GiB。

本地 CPU 使用 6,000 股合成截面完成了两个阶段各两次前向、反向和 AdamW 更新。按底层存储去重，自动求导为反向传播保存的张量在表示阶段约 3,088 MiB，在收益阶段约 32 MiB。该统计不包含所有临时分配、CUDA 工作区和分配器缓存。4090 的实际峰值仍需用下面的 CUDA 测试测量。

```bash
.venv/bin/python -m unittest tests.models.test_jepa_full_features tests.models.test_jepa_ridge tests.models.test_jepa_full_data tests.models.test_stock_jepa_full_model
.venv/bin/python -m unittest tests.models.test_stock_jepa_full_model.StockJEPAFullTest.test_full_date_cuda
```

## 本地数据复核

**全市场覆盖。** 加载 2022-01-04 至 2024-12-27 的日线，证券轴共 5,614 只。2024 年截至 12 月 27 日共 240 个交易日，每日符合历史输入条件的股票为 4,966 至 5,218 只，中位数为 5,107 只。末日有 5,338 只有效收盘，5,215 只入样。入样股票的 126×28 个股历史共有 18,398,520 个值，其中 68,872 个需按历史统计填补，约占 0.37%。用 2024 年前已兑现的 1,278,407 条股票日样本拟合后，末日所有入样股票的 16 维先验均为有限值。这里检查的是历史输入可用性，实际监督样本量还取决于标签覆盖。

**小样本调度。** 另一次 CPU 测试通过 `ModelAPI.schedule_model` 运行两个调度。市场和个股均限于编号顺序前 256 只，起始数据为 2020 年，训练节点为 2024-10-31。固定种子 42，窗口 200 日，每 5 日取一个截面，固定组批顺序，训练 28 个截面，验证 8 个截面。表示和收益阶段各跑一轮，两个阶段使用相同的基础学习率。测试从 2024-11-01 到 2024-12-27，共 41 个交易日，每日 216 至 218 只股票。测试前向只收到历史输入，两个调度均完成权重归档。

| 收益头 | 逐日 RankIC 均值 |
| --- | ---: |
| 可读修正量 | 0.2292 |
| 修正量置零 | 0.1934 |

股票按编号截取会改变市场特征，20 日收益标签高度重叠。以上结果用于检查训练、验证、测试和对照是否跑通。判断修正量的长期增益还需要全市场多节点配对检验。本次未执行组合回测和 GPU 显存测量。
