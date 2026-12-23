# 华泰 MASTER 输入字典

对应[手动实验](../modules/ht_master.md)与[字段顺序](../../src/shared/numeric/ht_master.py)。下表列出清洗前的定义和单位，证券号不计入维数。A 表示项目可直接读取或按公开公式计算，B 表示方向相同但口径、窗口或分母有推断，C 表示使用了不同层级的数据代理。等级描述可观测程度，任何一列均未经华泰内部生产代码逐值核对。

股票特征逐列用当日有效样本去极值、中性化及标准化。分母为零、不可见财报、无报告、缺失行情与计算未定义保留 NaN。下文 O、C、H、L、P、V、T 分别为复权开、收、高、低、均价、反向复权股数和流通换手率，r 为 C 的单日简单收益。

## MoneyFlow93

[计算路径](../../src/data/preprocess/ht_master/flow.py)使用 trade/day_moneyflow、day、day_val、min。sm、md、lg、elg 分别表示小、中、大、特大单。日分档量由手乘 100 转股，金额由万元乘 10000 转元。分钟量额已经是股和元。买入减卖出记为净额或净量。开盘为分钟 0–29，尾盘为 210–239。分钟收盘相对前一分钟收盘的涨、跌、平分别乘 +1、−1、0，首分钟与本分钟开盘比。大额分钟为全天成交额排名前 10% 的有效分钟，个数向上取整。

| 序号 | 字段 | 等级 | 来源与计算 | 原始单位 |
|---:|---|:---:|---|---|
| 1 | `buy_sm_mix` | B | buy_sm_amount / 四档买卖金额总和 | 比值 |
| 2 | `buy_md_mix` | B | buy_md_amount / 四档买卖金额总和 | 比值 |
| 3 | `buy_lg_mix` | B | buy_lg_amount / 四档买卖金额总和 | 比值 |
| 4 | `buy_elg_mix` | B | buy_elg_amount / 四档买卖金额总和 | 比值 |
| 5 | `sell_sm_mix` | B | sell_sm_amount / 四档买卖金额总和 | 比值 |
| 6 | `sell_md_mix` | B | sell_md_amount / 四档买卖金额总和 | 比值 |
| 7 | `sell_lg_mix` | B | sell_lg_amount / 四档买卖金额总和 | 比值 |
| 8 | `sell_elg_mix` | B | sell_elg_amount / 四档买卖金额总和 | 比值 |
| 9 | `amount_hhi` | B | 八项分档买卖金额占比的平方和 | 比值 |
| 10 | `buy_sm_vol_float` | B | (day_moneyflow.buy_sm_vol) / float_share | 比值 |
| 11 | `sell_sm_vol_float` | B | (day_moneyflow.sell_sm_vol) / float_share | 比值 |
| 12 | `net_sm_vol_float` | B | (buy_sm_vol − sell_sm_vol) / float_share | 比值 |
| 13 | `buy_md_vol_float` | B | (day_moneyflow.buy_md_vol) / float_share | 比值 |
| 14 | `sell_md_vol_float` | B | (day_moneyflow.sell_md_vol) / float_share | 比值 |
| 15 | `net_md_vol_float` | B | (buy_md_vol − sell_md_vol) / float_share | 比值 |
| 16 | `buy_lg_vol_float` | B | (day_moneyflow.buy_lg_vol) / float_share | 比值 |
| 17 | `sell_lg_vol_float` | B | (day_moneyflow.sell_lg_vol) / float_share | 比值 |
| 18 | `net_lg_vol_float` | B | (buy_lg_vol − sell_lg_vol) / float_share | 比值 |
| 19 | `buy_elg_vol_float` | B | (day_moneyflow.buy_elg_vol) / float_share | 比值 |
| 20 | `sell_elg_vol_float` | B | (day_moneyflow.sell_elg_vol) / float_share | 比值 |
| 21 | `net_elg_vol_float` | B | (buy_elg_vol − sell_elg_vol) / float_share | 比值 |
| 22 | `buy_sm_amount_float` | B | (day_moneyflow.buy_sm_amount) / circ_mv | 比值 |
| 23 | `sell_sm_amount_float` | B | (day_moneyflow.sell_sm_amount) / circ_mv | 比值 |
| 24 | `net_sm_amount_float` | B | (buy_sm_amount − sell_sm_amount) / circ_mv | 比值 |
| 25 | `buy_md_amount_float` | B | (day_moneyflow.buy_md_amount) / circ_mv | 比值 |
| 26 | `sell_md_amount_float` | B | (day_moneyflow.sell_md_amount) / circ_mv | 比值 |
| 27 | `net_md_amount_float` | B | (buy_md_amount − sell_md_amount) / circ_mv | 比值 |
| 28 | `buy_lg_amount_float` | B | (day_moneyflow.buy_lg_amount) / circ_mv | 比值 |
| 29 | `sell_lg_amount_float` | B | (day_moneyflow.sell_lg_amount) / circ_mv | 比值 |
| 30 | `net_lg_amount_float` | B | (buy_lg_amount − sell_lg_amount) / circ_mv | 比值 |
| 31 | `buy_elg_amount_float` | B | (day_moneyflow.buy_elg_amount) / circ_mv | 比值 |
| 32 | `sell_elg_amount_float` | B | (day_moneyflow.sell_elg_amount) / circ_mv | 比值 |
| 33 | `net_elg_amount_float` | B | (buy_elg_amount − sell_elg_amount) / circ_mv | 比值 |
| 34 | `buy_sm_vol` | A | day_moneyflow.buy_sm_vol | 股 |
| 35 | `sell_sm_vol` | A | day_moneyflow.sell_sm_vol | 股 |
| 36 | `net_sm_vol` | A | buy_sm_vol − sell_sm_vol | 股 |
| 37 | `buy_md_vol` | A | day_moneyflow.buy_md_vol | 股 |
| 38 | `sell_md_vol` | A | day_moneyflow.sell_md_vol | 股 |
| 39 | `net_md_vol` | A | buy_md_vol − sell_md_vol | 股 |
| 40 | `buy_lg_vol` | A | day_moneyflow.buy_lg_vol | 股 |
| 41 | `sell_lg_vol` | A | day_moneyflow.sell_lg_vol | 股 |
| 42 | `net_lg_vol` | A | buy_lg_vol − sell_lg_vol | 股 |
| 43 | `buy_elg_vol` | A | day_moneyflow.buy_elg_vol | 股 |
| 44 | `sell_elg_vol` | A | day_moneyflow.sell_elg_vol | 股 |
| 45 | `net_elg_vol` | A | buy_elg_vol − sell_elg_vol | 股 |
| 46 | `buy_sm_amount` | A | day_moneyflow.buy_sm_amount | 元 |
| 47 | `sell_sm_amount` | A | day_moneyflow.sell_sm_amount | 元 |
| 48 | `net_sm_amount` | A | buy_sm_amount − sell_sm_amount | 元 |
| 49 | `buy_md_amount` | A | day_moneyflow.buy_md_amount | 元 |
| 50 | `sell_md_amount` | A | day_moneyflow.sell_md_amount | 元 |
| 51 | `net_md_amount` | A | buy_md_amount − sell_md_amount | 元 |
| 52 | `buy_lg_amount` | A | day_moneyflow.buy_lg_amount | 元 |
| 53 | `sell_lg_amount` | A | day_moneyflow.sell_lg_amount | 元 |
| 54 | `net_lg_amount` | A | buy_lg_amount − sell_lg_amount | 元 |
| 55 | `buy_elg_amount` | A | day_moneyflow.buy_elg_amount | 元 |
| 56 | `sell_elg_amount` | A | day_moneyflow.sell_elg_amount | 元 |
| 57 | `net_elg_amount` | A | buy_elg_amount − sell_elg_amount | 元 |
| 58 | `active_day_vol` | B | net_mf_vol | 股 |
| 59 | `active_day_vol_share` | B | (net_mf_vol) / 全日成交股数 | 比值 |
| 60 | `active_day_vol_float` | B | (net_mf_vol) / float_share | 比值 |
| 61 | `active_day_amount` | B | net_mf_amount | 元 |
| 62 | `active_day_amount_share` | B | (net_mf_amount) / 全日成交额 | 比值 |
| 63 | `active_day_amount_float` | B | (net_mf_amount) / circ_mv | 比值 |
| 64 | `active_open_vol` | C | 开盘分钟有符号股数之和 | 股 |
| 65 | `active_open_vol_share` | C | (开盘分钟有符号股数之和) / 全日成交股数 | 比值 |
| 66 | `active_open_vol_float` | C | (开盘分钟有符号股数之和) / float_share | 比值 |
| 67 | `active_open_amount` | C | 开盘分钟有符号成交额之和 | 元 |
| 68 | `active_open_amount_share` | C | (开盘分钟有符号成交额之和) / 全日成交额 | 比值 |
| 69 | `active_open_amount_float` | C | (开盘分钟有符号成交额之和) / circ_mv | 比值 |
| 70 | `active_close_vol` | C | 尾盘分钟有符号股数之和 | 股 |
| 71 | `active_close_vol_share` | C | (尾盘分钟有符号股数之和) / 全日成交股数 | 比值 |
| 72 | `active_close_vol_float` | C | (尾盘分钟有符号股数之和) / float_share | 比值 |
| 73 | `active_close_amount` | C | 尾盘分钟有符号成交额之和 | 元 |
| 74 | `active_close_amount_share` | C | (尾盘分钟有符号成交额之和) / 全日成交额 | 比值 |
| 75 | `active_close_amount_float` | C | (尾盘分钟有符号成交额之和) / circ_mv | 比值 |
| 76 | `large_day_vol` | B | net_lg_vol + net_elg_vol | 股 |
| 77 | `large_day_vol_share` | B | (net_lg_vol + net_elg_vol) / 全日成交股数 | 比值 |
| 78 | `large_day_vol_float` | B | (net_lg_vol + net_elg_vol) / float_share | 比值 |
| 79 | `large_day_amount` | B | net_lg_amount + net_elg_amount | 元 |
| 80 | `large_day_amount_share` | B | (net_lg_amount + net_elg_amount) / 全日成交额 | 比值 |
| 81 | `large_day_amount_float` | B | (net_lg_amount + net_elg_amount) / circ_mv | 比值 |
| 82 | `large_open_vol` | C | 开盘大额分钟有符号股数之和 | 股 |
| 83 | `large_open_vol_share` | C | (开盘大额分钟有符号股数之和) / 全日成交股数 | 比值 |
| 84 | `large_open_vol_float` | C | (开盘大额分钟有符号股数之和) / float_share | 比值 |
| 85 | `large_open_amount` | C | 开盘大额分钟有符号成交额之和 | 元 |
| 86 | `large_open_amount_share` | C | (开盘大额分钟有符号成交额之和) / 全日成交额 | 比值 |
| 87 | `large_open_amount_float` | C | (开盘大额分钟有符号成交额之和) / circ_mv | 比值 |
| 88 | `large_close_vol` | C | 尾盘大额分钟有符号股数之和 | 股 |
| 89 | `large_close_vol_share` | C | (尾盘大额分钟有符号股数之和) / 全日成交股数 | 比值 |
| 90 | `large_close_vol_float` | C | (尾盘大额分钟有符号股数之和) / float_share | 比值 |
| 91 | `large_close_amount` | C | 尾盘大额分钟有符号成交额之和 | 元 |
| 92 | `large_close_amount_share` | C | (尾盘大额分钟有符号成交额之和) / 全日成交额 | 比值 |
| 93 | `large_close_amount_float` | C | (尾盘大额分钟有符号成交额之和) / circ_mv | 比值 |

## Fundamental64

[计算路径](../../src/data/preprocess/ht_master/fundamental.py)按实际披露版本访问 FinData，MV 为 day_val.total_mv。同比增速用本期减四季前，除以四季前绝对值。稳定性用最近 20 个季末的均值除以样本标准差，要求最新值和至少 8 期可用。季节性意外值为当季同比增量减此前 8 期同比增量均值，标准化时再除以历史增量标准差，至少 4 期历史。分析师预期选信号年 Q4，在当天与 90 个自然日前各取过去 360 天每机构最新预测的等权均值，计算变动除以前值绝对值。报告日期与存储分区时间都不得超过各自截止日。

| 序号 | 字段 | 等级 | 来源与计算 | 原始单位 |
|---:|---|:---:|---|---|
| 1 | `BPLF` | A | 最新归母权益 equ@acc / MV | 比值 |
| 2 | `EPTTM` | A | 归母净利润 TTM / MV | 比值 |
| 3 | `CFPTTM` | A | 经营现金流净额 TTM / MV | 比值 |
| 4 | `DPTTM` | A | day_val.dv_ttm / 100 | 比值 |
| 5 | `SG1Y` | B | 营业收入 TTM 同比增速 | 比值 |
| 6 | `EG1Y` | B | 归母净利润 TTM 同比增速 | 比值 |
| 7 | `CFG1Y` | B | 经营现金流净额 TTM 同比增速 | 比值 |
| 8 | `OPG1Y` | B | 营业利润 oper_np TTM 同比增速 | 比值 |
| 9 | `ROED1Q` | B | 单季净利润 / 权益的环比差 | 比值 |
| 10 | `ROETTM` | B | npro@ttm / equ@ttm | 比值 |
| 11 | `ROATTM` | B | npro@ttm / ta@ttm | 比值 |
| 12 | `ROICTTM` | B | roic@ttm，沿用财务指标单位 | 原指标 |
| 13 | `GPTTM` | A | gp@ttm / sales@ttm | 比值 |
| 14 | `NPTTM` | A | npro@ttm / sales@ttm | 比值 |
| 15 | `SV5Y` | B | 营业收入 TTM 稳定性 | 比值 |
| 16 | `EV5Y` | B | 净利润 TTM 稳定性 | 比值 |
| 17 | `CFV5Y` | B | 经营现金流 TTM 稳定性 | 比值 |
| 18 | `ROEV5Y` | B | ROE TTM 稳定性 | 比值 |
| 19 | `ATOTTM` | B | sales@ttm / ta@ttm | 比值 |
| 20 | `CFR` | B | ncfo@ttm / sales@ttm | 比值 |
| 21 | `CD2D` | B | 流动负债 / 负债 | 比值 |
| 22 | `SUE` | B | 单季净利润标准化季节性意外值 | 比值 |
| 23 | `SUR` | B | 单季收入标准化季节性意外值 | 比值 |
| 24 | `UEPERC` | B | 单季净利润季节性意外值 / 去年同期净利润绝对值 | 比值 |
| 25 | `CONEPS` | C | analyst/report.eps 预期变动率 | 比值 |
| 26 | `CONROE` | C | analyst/report.roe 预期变动率 | 比值 |
| 27 | `CONNP` | C | analyst/report.np 预期变动率 | 比值 |
| 28 | `RET5D` | A | 5 日收益 | 比值 |
| 29 | `RET1M` | B | 20 日收益 | 比值 |
| 30 | `RET12M` | B | C[t−20] / C[t−240] − 1 | 比值 |
| 31 | `WRET3M` | B | 近 60 日 r 按 T 和半衰期 30 日加权平均 | 比值 |
| 32 | `STD1M` | B | r 的 20 日标准差 | 比值 |
| 33 | `VSTD1M` | B | V 的 20 日标准差 | 股 |
| 34 | `ATR1M` | B | 近 20 日 max(H,昨收) − min(L,昨收) 的均值 | 复权元 |
| 35 | `IVR1M` | C | 近 20 日 r 对股票等权市场收益回归的残差波动 | 比值 |
| 36 | `TURN1M` | B | T 的 20 日均值 | 百分点 |
| 37 | `TSTD1M` | B | T 的 20 日标准差 | 百分点 |
| 38 | `BTURN1M` | B | T 的 20 日均值 / 480 日均值 | 比值 |
| 39 | `KMID` | A | (C−O)/O | 比值 |
| 40 | `KLEN` | A | (H−L)/O | 比值 |
| 41 | `KMID2` | A | (C−O)/(H−L) | 比值 |
| 42 | `KUP` | A | (H−max(O,C))/O | 比值 |
| 43 | `KUP2` | A | (H−max(O,C))/(H−L) | 比值 |
| 44 | `KLOW` | A | (min(O,C)−L)/O | 比值 |
| 45 | `KLOW2` | A | (min(O,C)−L)/(H−L) | 比值 |
| 46 | `KSFT` | A | (2C−H−L)/O | 比值 |
| 47 | `KSFT2` | A | (2C−H−L)/(H−L) | 比值 |
| 48 | `STD10D` | A | r 的 10 日标准差 | 比值 |
| 49 | `VSTD10D` | A | V 的 10 日标准差 | 股 |
| 50 | `TSTD10D` | A | T 的 10 日标准差 | 百分点 |
| 51 | `CORRC10D` | B | r 与 C 的 10 日相关系数 | 比值 |
| 52 | `CORRO10D` | B | r 与 O 的 10 日相关系数 | 比值 |
| 53 | `CORRH10D` | B | r 与 H 的 10 日相关系数 | 比值 |
| 54 | `CORRL10D` | B | r 与 L 的 10 日相关系数 | 比值 |
| 55 | `CORRVWAP10D` | B | r 与 P 的 10 日相关系数 | 比值 |
| 56 | `CORRV10D` | B | r 与 V 的 10 日相关系数 | 比值 |
| 57 | `CORRT10D` | B | r 与 T 的 10 日相关系数 | 比值 |
| 58 | `CORRVC10D` | B | V 与 C 的 10 日相关系数 | 比值 |
| 59 | `CORRVO10D` | B | V 与 O 的 10 日相关系数 | 比值 |
| 60 | `CORRVH10D` | B | V 与 H 的 10 日相关系数 | 比值 |
| 61 | `CORRVL10D` | B | V 与 L 的 10 日相关系数 | 比值 |
| 62 | `CORRVVWAP10D` | B | V 与 P 的 10 日相关系数 | 比值 |
| 63 | `L2H` | A | L / H | 比值 |
| 64 | `VWAP2C` | A | P / C | 比值 |

## 多频量价共用的六列

[聚合代码](../../src/data/preprocess/ht_master/panels.py)在交易日 t 向前取 w=1、5、20 日，R 为窗口前一日复权收盘，缺失时用窗口首个有效开盘。成交额除以复权股数得到同口径均价。

| 序号 | 字段 | 等级 | 来源与计算 | 原始单位 |
|---:|---|:---:|---|---|
| 1 | `open` | B | 首个有效 O / R − 1 | 比值 |
| 2 | `close` | B | 末日 C / R − 1 | 比值 |
| 3 | `high` | B | 最高 H / R − 1 | 比值 |
| 4 | `low` | B | 最低 L / R − 1 | 比值 |
| 5 | `vwap` | B | 窗口总成交额 / 窗口总 V / R − 1 | 比值 |
| 6 | `volume` | B | 窗口总 V / (w × 最近 60 日 V 均值) | 比值 |

## Alpha158

使用[项目 Qlib 实现](../../src/shared/numeric/qlib.py)并保留原始列顺序。优先读已持久化截面，未收录股票按可用窗口现场补算。方向占比用正变化之和、负变化绝对值之和或两者的差除以变化绝对值总和。代码对部分除数加极小正数。

| 序号 | 字段 | 等级 | 来源与计算 | 原始单位 |
|---:|---|:---:|---|---|
| 1 | `KMID` | A | (C−O)/O | 比值 |
| 2 | `KLEN` | A | (H−L)/O | 比值 |
| 3 | `KMID2` | A | (C−O)/(H−L) | 比值 |
| 4 | `KUP` | A | (H−max(O,C))/O | 比值 |
| 5 | `KUP2` | A | (H−max(O,C))/(H−L) | 比值 |
| 6 | `KLOW` | A | (min(O,C)−L)/O | 比值 |
| 7 | `KLOW2` | A | (min(O,C)−L)/(H−L) | 比值 |
| 8 | `KSFT` | A | (2C−H−L)/O | 比值 |
| 9 | `KSFT2` | A | (2C−H−L)/(H−L) | 比值 |
| 10 | `OPEN0` | A | O/C | 比值 |
| 11 | `HIGH0` | A | H/C | 比值 |
| 12 | `LOW0` | A | L/C | 比值 |
| 13 | `VWAP0` | A | P/C | 比值 |
| 14 | `ROC5` | A | 5 日 窗口前收盘/C | 比值 |
| 15 | `ROC10` | A | 10 日 窗口前收盘/C | 比值 |
| 16 | `ROC20` | A | 20 日 窗口前收盘/C | 比值 |
| 17 | `ROC30` | A | 30 日 窗口前收盘/C | 比值 |
| 18 | `ROC60` | A | 60 日 窗口前收盘/C | 比值 |
| 19 | `MA5` | A | 5 日 C 均值/C | 比值 |
| 20 | `MA10` | A | 10 日 C 均值/C | 比值 |
| 21 | `MA20` | A | 20 日 C 均值/C | 比值 |
| 22 | `MA30` | A | 30 日 C 均值/C | 比值 |
| 23 | `MA60` | A | 60 日 C 均值/C | 比值 |
| 24 | `STD5` | A | 5 日 C 标准差/C | 比值 |
| 25 | `STD10` | A | 10 日 C 标准差/C | 比值 |
| 26 | `STD20` | A | 20 日 C 标准差/C | 比值 |
| 27 | `STD30` | A | 30 日 C 标准差/C | 比值 |
| 28 | `STD60` | A | 60 日 C 标准差/C | 比值 |
| 29 | `BETA5` | A | 5 日 C 时间趋势斜率/C | 比值 |
| 30 | `BETA10` | A | 10 日 C 时间趋势斜率/C | 比值 |
| 31 | `BETA20` | A | 20 日 C 时间趋势斜率/C | 比值 |
| 32 | `BETA30` | A | 30 日 C 时间趋势斜率/C | 比值 |
| 33 | `BETA60` | A | 60 日 C 时间趋势斜率/C | 比值 |
| 34 | `RSQR5` | A | 5 日 C 时间趋势 R² | 比值 |
| 35 | `RSQR10` | A | 10 日 C 时间趋势 R² | 比值 |
| 36 | `RSQR20` | A | 20 日 C 时间趋势 R² | 比值 |
| 37 | `RSQR30` | A | 30 日 C 时间趋势 R² | 比值 |
| 38 | `RSQR60` | A | 60 日 C 时间趋势 R² | 比值 |
| 39 | `RESI5` | A | 5 日 C 时间趋势末日残差/C | 比值 |
| 40 | `RESI10` | A | 10 日 C 时间趋势末日残差/C | 比值 |
| 41 | `RESI20` | A | 20 日 C 时间趋势末日残差/C | 比值 |
| 42 | `RESI30` | A | 30 日 C 时间趋势末日残差/C | 比值 |
| 43 | `RESI60` | A | 60 日 C 时间趋势末日残差/C | 比值 |
| 44 | `MAX5` | A | 5 日 最高 H/C | 比值 |
| 45 | `MAX10` | A | 10 日 最高 H/C | 比值 |
| 46 | `MAX20` | A | 20 日 最高 H/C | 比值 |
| 47 | `MAX30` | A | 30 日 最高 H/C | 比值 |
| 48 | `MAX60` | A | 60 日 最高 H/C | 比值 |
| 49 | `MIN5` | A | 5 日 最低 L/C | 比值 |
| 50 | `MIN10` | A | 10 日 最低 L/C | 比值 |
| 51 | `MIN20` | A | 20 日 最低 L/C | 比值 |
| 52 | `MIN30` | A | 30 日 最低 L/C | 比值 |
| 53 | `MIN60` | A | 60 日 最低 L/C | 比值 |
| 54 | `QTLU5` | A | 5 日 C 的 80% 分位/C | 比值 |
| 55 | `QTLU10` | A | 10 日 C 的 80% 分位/C | 比值 |
| 56 | `QTLU20` | A | 20 日 C 的 80% 分位/C | 比值 |
| 57 | `QTLU30` | A | 30 日 C 的 80% 分位/C | 比值 |
| 58 | `QTLU60` | A | 60 日 C 的 80% 分位/C | 比值 |
| 59 | `QTLD5` | A | 5 日 C 的 20% 分位/C | 比值 |
| 60 | `QTLD10` | A | 10 日 C 的 20% 分位/C | 比值 |
| 61 | `QTLD20` | A | 20 日 C 的 20% 分位/C | 比值 |
| 62 | `QTLD30` | A | 30 日 C 的 20% 分位/C | 比值 |
| 63 | `QTLD60` | A | 60 日 C 的 20% 分位/C | 比值 |
| 64 | `RANK5` | A | 5 日 当日 C 在窗口内的平均秩/天数 | 比值 |
| 65 | `RANK10` | A | 10 日 当日 C 在窗口内的平均秩/天数 | 比值 |
| 66 | `RANK20` | A | 20 日 当日 C 在窗口内的平均秩/天数 | 比值 |
| 67 | `RANK30` | A | 30 日 当日 C 在窗口内的平均秩/天数 | 比值 |
| 68 | `RANK60` | A | 60 日 当日 C 在窗口内的平均秩/天数 | 比值 |
| 69 | `RSV5` | A | 5 日 (C−最低 L)/(最高 H−最低 L) | 比值 |
| 70 | `RSV10` | A | 10 日 (C−最低 L)/(最高 H−最低 L) | 比值 |
| 71 | `RSV20` | A | 20 日 (C−最低 L)/(最高 H−最低 L) | 比值 |
| 72 | `RSV30` | A | 30 日 (C−最低 L)/(最高 H−最低 L) | 比值 |
| 73 | `RSV60` | A | 60 日 (C−最低 L)/(最高 H−最低 L) | 比值 |
| 74 | `IMAX5` | A | 5 日 最高 H 首次位置/天数 | 比值 |
| 75 | `IMAX10` | A | 10 日 最高 H 首次位置/天数 | 比值 |
| 76 | `IMAX20` | A | 20 日 最高 H 首次位置/天数 | 比值 |
| 77 | `IMAX30` | A | 30 日 最高 H 首次位置/天数 | 比值 |
| 78 | `IMAX60` | A | 60 日 最高 H 首次位置/天数 | 比值 |
| 79 | `IMIN5` | A | 5 日 最低 L 首次位置/天数 | 比值 |
| 80 | `IMIN10` | A | 10 日 最低 L 首次位置/天数 | 比值 |
| 81 | `IMIN20` | A | 20 日 最低 L 首次位置/天数 | 比值 |
| 82 | `IMIN30` | A | 30 日 最低 L 首次位置/天数 | 比值 |
| 83 | `IMIN60` | A | 60 日 最低 L 首次位置/天数 | 比值 |
| 84 | `IMXD5` | A | 5 日 最高与最低位置差/天数 | 比值 |
| 85 | `IMXD10` | A | 10 日 最高与最低位置差/天数 | 比值 |
| 86 | `IMXD20` | A | 20 日 最高与最低位置差/天数 | 比值 |
| 87 | `IMXD30` | A | 30 日 最高与最低位置差/天数 | 比值 |
| 88 | `IMXD60` | A | 60 日 最高与最低位置差/天数 | 比值 |
| 89 | `CORR5` | A | 5 日 C 与 log(V+1) 的相关系数 | 比值 |
| 90 | `CORR10` | A | 10 日 C 与 log(V+1) 的相关系数 | 比值 |
| 91 | `CORR20` | A | 20 日 C 与 log(V+1) 的相关系数 | 比值 |
| 92 | `CORR30` | A | 30 日 C 与 log(V+1) 的相关系数 | 比值 |
| 93 | `CORR60` | A | 60 日 C 与 log(V+1) 的相关系数 | 比值 |
| 94 | `CORD5` | A | 5 日 C 日比与 log(V 日比+1) 的相关系数 | 比值 |
| 95 | `CORD10` | A | 10 日 C 日比与 log(V 日比+1) 的相关系数 | 比值 |
| 96 | `CORD20` | A | 20 日 C 日比与 log(V 日比+1) 的相关系数 | 比值 |
| 97 | `CORD30` | A | 30 日 C 日比与 log(V 日比+1) 的相关系数 | 比值 |
| 98 | `CORD60` | A | 60 日 C 日比与 log(V 日比+1) 的相关系数 | 比值 |
| 99 | `CNTP5` | A | 5 日 上涨天数占比 | 比值 |
| 100 | `CNTP10` | A | 10 日 上涨天数占比 | 比值 |
| 101 | `CNTP20` | A | 20 日 上涨天数占比 | 比值 |
| 102 | `CNTP30` | A | 30 日 上涨天数占比 | 比值 |
| 103 | `CNTP60` | A | 60 日 上涨天数占比 | 比值 |
| 104 | `CNTN5` | A | 5 日 下跌天数占比 | 比值 |
| 105 | `CNTN10` | A | 10 日 下跌天数占比 | 比值 |
| 106 | `CNTN20` | A | 20 日 下跌天数占比 | 比值 |
| 107 | `CNTN30` | A | 30 日 下跌天数占比 | 比值 |
| 108 | `CNTN60` | A | 60 日 下跌天数占比 | 比值 |
| 109 | `CNTD5` | A | 5 日 涨跌天数占比差 | 比值 |
| 110 | `CNTD10` | A | 10 日 涨跌天数占比差 | 比值 |
| 111 | `CNTD20` | A | 20 日 涨跌天数占比差 | 比值 |
| 112 | `CNTD30` | A | 30 日 涨跌天数占比差 | 比值 |
| 113 | `CNTD60` | A | 60 日 涨跌天数占比差 | 比值 |
| 114 | `SUMP5` | A | 5 日 C 上涨幅度占比 | 比值 |
| 115 | `SUMP10` | A | 10 日 C 上涨幅度占比 | 比值 |
| 116 | `SUMP20` | A | 20 日 C 上涨幅度占比 | 比值 |
| 117 | `SUMP30` | A | 30 日 C 上涨幅度占比 | 比值 |
| 118 | `SUMP60` | A | 60 日 C 上涨幅度占比 | 比值 |
| 119 | `SUMN5` | A | 5 日 C 下跌幅度占比 | 比值 |
| 120 | `SUMN10` | A | 10 日 C 下跌幅度占比 | 比值 |
| 121 | `SUMN20` | A | 20 日 C 下跌幅度占比 | 比值 |
| 122 | `SUMN30` | A | 30 日 C 下跌幅度占比 | 比值 |
| 123 | `SUMN60` | A | 60 日 C 下跌幅度占比 | 比值 |
| 124 | `SUMD5` | A | 5 日 C 涨跌幅度占比差 | 比值 |
| 125 | `SUMD10` | A | 10 日 C 涨跌幅度占比差 | 比值 |
| 126 | `SUMD20` | A | 20 日 C 涨跌幅度占比差 | 比值 |
| 127 | `SUMD30` | A | 30 日 C 涨跌幅度占比差 | 比值 |
| 128 | `SUMD60` | A | 60 日 C 涨跌幅度占比差 | 比值 |
| 129 | `VMA5` | A | 5 日 V 均值/V | 比值 |
| 130 | `VMA10` | A | 10 日 V 均值/V | 比值 |
| 131 | `VMA20` | A | 20 日 V 均值/V | 比值 |
| 132 | `VMA30` | A | 30 日 V 均值/V | 比值 |
| 133 | `VMA60` | A | 60 日 V 均值/V | 比值 |
| 134 | `VSTD5` | A | 5 日 V 标准差/V | 比值 |
| 135 | `VSTD10` | A | 10 日 V 标准差/V | 比值 |
| 136 | `VSTD20` | A | 20 日 V 标准差/V | 比值 |
| 137 | `VSTD30` | A | 30 日 V 标准差/V | 比值 |
| 138 | `VSTD60` | A | 60 日 V 标准差/V | 比值 |
| 139 | `WVMA5` | A | 5 日 绝对收益乘 V 的变异系数 | 比值 |
| 140 | `WVMA10` | A | 10 日 绝对收益乘 V 的变异系数 | 比值 |
| 141 | `WVMA20` | A | 20 日 绝对收益乘 V 的变异系数 | 比值 |
| 142 | `WVMA30` | A | 30 日 绝对收益乘 V 的变异系数 | 比值 |
| 143 | `WVMA60` | A | 60 日 绝对收益乘 V 的变异系数 | 比值 |
| 144 | `VSUMP5` | A | 5 日 V 增量占比 | 比值 |
| 145 | `VSUMP10` | A | 10 日 V 增量占比 | 比值 |
| 146 | `VSUMP20` | A | 20 日 V 增量占比 | 比值 |
| 147 | `VSUMP30` | A | 30 日 V 增量占比 | 比值 |
| 148 | `VSUMP60` | A | 60 日 V 增量占比 | 比值 |
| 149 | `VSUMN5` | A | 5 日 V 减量占比 | 比值 |
| 150 | `VSUMN10` | A | 10 日 V 减量占比 | 比值 |
| 151 | `VSUMN20` | A | 20 日 V 减量占比 | 比值 |
| 152 | `VSUMN30` | A | 30 日 V 减量占比 | 比值 |
| 153 | `VSUMN60` | A | 60 日 V 减量占比 | 比值 |
| 154 | `VSUMD5` | A | 5 日 V 增减量占比差 | 比值 |
| 155 | `VSUMD10` | A | 10 日 V 增减量占比差 | 比值 |
| 156 | `VSUMD20` | A | 20 日 V 增减量占比差 | 比值 |
| 157 | `VSUMD30` | A | 30 日 V 增减量占比差 | 比值 |
| 158 | `VSUMD60` | A | 60 日 V 增减量占比差 | 比值 |

## 市场序列 Market84

[指数读取代码](../../src/data/preprocess/special_dataset.py)从 index_daily 读取。每个位置独立按当时已结束的交易日计算，均值、总体标准差都含当日。输入门控前作 asinh 变换。

| 序号 | 字段 | 等级 | 来源与计算 | 原始单位 |
|---:|---|:---:|---|---|
| 1 | `csi300_ret` | A | 000300.SH 当日 pct_chg | 百分点 |
| 2 | `csi300_ret_mean5` | A | 000300.SH 的 5 日pct_chg 均值 | 百分点 |
| 3 | `csi300_ret_std5` | A | 000300.SH 的 5 日pct_chg 总体标准差 | 百分点 |
| 4 | `csi300_amount_mean5` | A | 000300.SH 的 5 日成交额均值 / 当日成交额 | 比值 |
| 5 | `csi300_amount_std5` | A | 000300.SH 的 5 日成交额总体标准差 / 当日成交额 | 比值 |
| 6 | `csi300_ret_mean10` | A | 000300.SH 的 10 日pct_chg 均值 | 百分点 |
| 7 | `csi300_ret_std10` | A | 000300.SH 的 10 日pct_chg 总体标准差 | 百分点 |
| 8 | `csi300_amount_mean10` | A | 000300.SH 的 10 日成交额均值 / 当日成交额 | 比值 |
| 9 | `csi300_amount_std10` | A | 000300.SH 的 10 日成交额总体标准差 / 当日成交额 | 比值 |
| 10 | `csi300_ret_mean20` | A | 000300.SH 的 20 日pct_chg 均值 | 百分点 |
| 11 | `csi300_ret_std20` | A | 000300.SH 的 20 日pct_chg 总体标准差 | 百分点 |
| 12 | `csi300_amount_mean20` | A | 000300.SH 的 20 日成交额均值 / 当日成交额 | 比值 |
| 13 | `csi300_amount_std20` | A | 000300.SH 的 20 日成交额总体标准差 / 当日成交额 | 比值 |
| 14 | `csi300_ret_mean30` | A | 000300.SH 的 30 日pct_chg 均值 | 百分点 |
| 15 | `csi300_ret_std30` | A | 000300.SH 的 30 日pct_chg 总体标准差 | 百分点 |
| 16 | `csi300_amount_mean30` | A | 000300.SH 的 30 日成交额均值 / 当日成交额 | 比值 |
| 17 | `csi300_amount_std30` | A | 000300.SH 的 30 日成交额总体标准差 / 当日成交额 | 比值 |
| 18 | `csi300_ret_mean60` | A | 000300.SH 的 60 日pct_chg 均值 | 百分点 |
| 19 | `csi300_ret_std60` | A | 000300.SH 的 60 日pct_chg 总体标准差 | 百分点 |
| 20 | `csi300_amount_mean60` | A | 000300.SH 的 60 日成交额均值 / 当日成交额 | 比值 |
| 21 | `csi300_amount_std60` | A | 000300.SH 的 60 日成交额总体标准差 / 当日成交额 | 比值 |
| 22 | `csi500_ret` | A | 000905.SH 当日 pct_chg | 百分点 |
| 23 | `csi500_ret_mean5` | A | 000905.SH 的 5 日pct_chg 均值 | 百分点 |
| 24 | `csi500_ret_std5` | A | 000905.SH 的 5 日pct_chg 总体标准差 | 百分点 |
| 25 | `csi500_amount_mean5` | A | 000905.SH 的 5 日成交额均值 / 当日成交额 | 比值 |
| 26 | `csi500_amount_std5` | A | 000905.SH 的 5 日成交额总体标准差 / 当日成交额 | 比值 |
| 27 | `csi500_ret_mean10` | A | 000905.SH 的 10 日pct_chg 均值 | 百分点 |
| 28 | `csi500_ret_std10` | A | 000905.SH 的 10 日pct_chg 总体标准差 | 百分点 |
| 29 | `csi500_amount_mean10` | A | 000905.SH 的 10 日成交额均值 / 当日成交额 | 比值 |
| 30 | `csi500_amount_std10` | A | 000905.SH 的 10 日成交额总体标准差 / 当日成交额 | 比值 |
| 31 | `csi500_ret_mean20` | A | 000905.SH 的 20 日pct_chg 均值 | 百分点 |
| 32 | `csi500_ret_std20` | A | 000905.SH 的 20 日pct_chg 总体标准差 | 百分点 |
| 33 | `csi500_amount_mean20` | A | 000905.SH 的 20 日成交额均值 / 当日成交额 | 比值 |
| 34 | `csi500_amount_std20` | A | 000905.SH 的 20 日成交额总体标准差 / 当日成交额 | 比值 |
| 35 | `csi500_ret_mean30` | A | 000905.SH 的 30 日pct_chg 均值 | 百分点 |
| 36 | `csi500_ret_std30` | A | 000905.SH 的 30 日pct_chg 总体标准差 | 百分点 |
| 37 | `csi500_amount_mean30` | A | 000905.SH 的 30 日成交额均值 / 当日成交额 | 比值 |
| 38 | `csi500_amount_std30` | A | 000905.SH 的 30 日成交额总体标准差 / 当日成交额 | 比值 |
| 39 | `csi500_ret_mean60` | A | 000905.SH 的 60 日pct_chg 均值 | 百分点 |
| 40 | `csi500_ret_std60` | A | 000905.SH 的 60 日pct_chg 总体标准差 | 百分点 |
| 41 | `csi500_amount_mean60` | A | 000905.SH 的 60 日成交额均值 / 当日成交额 | 比值 |
| 42 | `csi500_amount_std60` | A | 000905.SH 的 60 日成交额总体标准差 / 当日成交额 | 比值 |
| 43 | `csi1000_ret` | A | 000852.SH 当日 pct_chg | 百分点 |
| 44 | `csi1000_ret_mean5` | A | 000852.SH 的 5 日pct_chg 均值 | 百分点 |
| 45 | `csi1000_ret_std5` | A | 000852.SH 的 5 日pct_chg 总体标准差 | 百分点 |
| 46 | `csi1000_amount_mean5` | A | 000852.SH 的 5 日成交额均值 / 当日成交额 | 比值 |
| 47 | `csi1000_amount_std5` | A | 000852.SH 的 5 日成交额总体标准差 / 当日成交额 | 比值 |
| 48 | `csi1000_ret_mean10` | A | 000852.SH 的 10 日pct_chg 均值 | 百分点 |
| 49 | `csi1000_ret_std10` | A | 000852.SH 的 10 日pct_chg 总体标准差 | 百分点 |
| 50 | `csi1000_amount_mean10` | A | 000852.SH 的 10 日成交额均值 / 当日成交额 | 比值 |
| 51 | `csi1000_amount_std10` | A | 000852.SH 的 10 日成交额总体标准差 / 当日成交额 | 比值 |
| 52 | `csi1000_ret_mean20` | A | 000852.SH 的 20 日pct_chg 均值 | 百分点 |
| 53 | `csi1000_ret_std20` | A | 000852.SH 的 20 日pct_chg 总体标准差 | 百分点 |
| 54 | `csi1000_amount_mean20` | A | 000852.SH 的 20 日成交额均值 / 当日成交额 | 比值 |
| 55 | `csi1000_amount_std20` | A | 000852.SH 的 20 日成交额总体标准差 / 当日成交额 | 比值 |
| 56 | `csi1000_ret_mean30` | A | 000852.SH 的 30 日pct_chg 均值 | 百分点 |
| 57 | `csi1000_ret_std30` | A | 000852.SH 的 30 日pct_chg 总体标准差 | 百分点 |
| 58 | `csi1000_amount_mean30` | A | 000852.SH 的 30 日成交额均值 / 当日成交额 | 比值 |
| 59 | `csi1000_amount_std30` | A | 000852.SH 的 30 日成交额总体标准差 / 当日成交额 | 比值 |
| 60 | `csi1000_ret_mean60` | A | 000852.SH 的 60 日pct_chg 均值 | 百分点 |
| 61 | `csi1000_ret_std60` | A | 000852.SH 的 60 日pct_chg 总体标准差 | 百分点 |
| 62 | `csi1000_amount_mean60` | A | 000852.SH 的 60 日成交额均值 / 当日成交额 | 比值 |
| 63 | `csi1000_amount_std60` | A | 000852.SH 的 60 日成交额总体标准差 / 当日成交额 | 比值 |
| 64 | `allshare_ret` | A | 000985.CSI 当日 pct_chg | 百分点 |
| 65 | `allshare_ret_mean5` | A | 000985.CSI 的 5 日pct_chg 均值 | 百分点 |
| 66 | `allshare_ret_std5` | A | 000985.CSI 的 5 日pct_chg 总体标准差 | 百分点 |
| 67 | `allshare_amount_mean5` | A | 000985.CSI 的 5 日成交额均值 / 当日成交额 | 比值 |
| 68 | `allshare_amount_std5` | A | 000985.CSI 的 5 日成交额总体标准差 / 当日成交额 | 比值 |
| 69 | `allshare_ret_mean10` | A | 000985.CSI 的 10 日pct_chg 均值 | 百分点 |
| 70 | `allshare_ret_std10` | A | 000985.CSI 的 10 日pct_chg 总体标准差 | 百分点 |
| 71 | `allshare_amount_mean10` | A | 000985.CSI 的 10 日成交额均值 / 当日成交额 | 比值 |
| 72 | `allshare_amount_std10` | A | 000985.CSI 的 10 日成交额总体标准差 / 当日成交额 | 比值 |
| 73 | `allshare_ret_mean20` | A | 000985.CSI 的 20 日pct_chg 均值 | 百分点 |
| 74 | `allshare_ret_std20` | A | 000985.CSI 的 20 日pct_chg 总体标准差 | 百分点 |
| 75 | `allshare_amount_mean20` | A | 000985.CSI 的 20 日成交额均值 / 当日成交额 | 比值 |
| 76 | `allshare_amount_std20` | A | 000985.CSI 的 20 日成交额总体标准差 / 当日成交额 | 比值 |
| 77 | `allshare_ret_mean30` | A | 000985.CSI 的 30 日pct_chg 均值 | 百分点 |
| 78 | `allshare_ret_std30` | A | 000985.CSI 的 30 日pct_chg 总体标准差 | 百分点 |
| 79 | `allshare_amount_mean30` | A | 000985.CSI 的 30 日成交额均值 / 当日成交额 | 比值 |
| 80 | `allshare_amount_std30` | A | 000985.CSI 的 30 日成交额总体标准差 / 当日成交额 | 比值 |
| 81 | `allshare_ret_mean60` | A | 000985.CSI 的 60 日pct_chg 均值 | 百分点 |
| 82 | `allshare_ret_std60` | A | 000985.CSI 的 60 日pct_chg 总体标准差 | 百分点 |
| 83 | `allshare_amount_mean60` | A | 000985.CSI 的 60 日成交额均值 / 当日成交额 | 比值 |
| 84 | `allshare_amount_std60` | A | 000985.CSI 的 60 日成交额总体标准差 / 当日成交额 | 比值 |
