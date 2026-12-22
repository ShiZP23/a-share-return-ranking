# StockLab 次日收益预测与单向反转实验

我们用最近 15 个交易日的行情预测 308 只股票的次日收盘对数收益。将 Sprint 16 的单向反转接入 StockLab 主模型后，测试 Rank-IC 从 0.08327 上升到 **0.09247**，验证 Rank-IC 从 0.09629 降到 **0.09411**。测试期曾参与多轮研究，这组结果属于回顾性对照，尚需用新日期验证。

## 固定模型结果

主表沿用 [Sprint 的评分口径](https://github.com/ShiZP23/a-share-return-ranking/blob/0ccd83bb1e807fb67eb4942edf5297756f539401/experiments/sprint19/audit19.py)。相邻两天均交易的股票才参与评分，验证期有 77 个评分日，测试期有 184 个评分日、56,658 个股票日。Rank-IC 为每日 Spearman 相关的等权平均。MSE 按有效股票日汇总，表内乘以 10⁴，越低越好。

| 方法 | 验证 Rank-IC | 测试 Rank-IC | 测试 MSE × 10⁴ |
|---|---:|---:|---:|
| 双轴 Transformer 复训 | 0.08301 | 0.07252 | 4.52894 |
| 加入历史事件检索与校准 | 0.08776 | 0.07460 | 4.50791 |
| 再加入多任务融合 | 0.08889 | 0.07608 | 4.50692 |
| 再加入 Sprint 16 单向反转 | 0.09424 | 0.08691 | 4.50254 |
| Sprint 19 复训 | 0.09883 | 0.08746 | 4.50249 |
| StockLab 主模型 | 0.09629 | 0.08327 | 4.50067 |
| **StockLab 主模型加单向反转** | **0.09411** | **0.09247** | **4.49726** |
| StockLab 旧组合加单向反转 | — | 0.09229 | 4.49605 |

StockLab 的原始口径按收益发生日筛选当日可交易股票，包含跨验证期末到测试期首的预测，共 185 天、56,973 个股票日。主模型加反转在该口径下的 Rank-IC 为 **0.09113**，MSE × 10⁴ 为 **4.49667**。旧组合仅提供测试期预测。

[汇总结果](aggregate.json) 包含分阶段评分、两种口径的对照、按信号月份汇总的结果、15 日分块配对区间，以及去掉辅助网络的结果。所有结果均来自固定训练路线。未重跑滚动路线或历史候选搜索。

## 模型怎样组合

1. **MASTER 学习相对强弱。** [市场门控与双轴注意力](stocklab/master.py) 结合过去 15 天的走势和股票间关系，普通股再用同业关系和窗口内已兑现的相似走势微调。
2. **事件模型替换异常股票的预测。** [事件树](stocklab/limit_model.py) 预测隔夜和日内收益，日内权重为 0.25。[历史检索](stocklab/events.py) 根据训练期分段样本外的相似事件，补入估计隔夜误差的一半。
3. **单向反转作用于合并后的预测。** [组合脚本](combine.py) 直接调用原仓库的 `turnover__floor_vwap_750`。收盘价相对 VWAP 的偏离决定修正方向，市场状态和已有反转信号影响强度。市场状态分位数只用 2022–2023 年的 353 个完整窗口估计。

每个信号日最晚使用当日 15:00 可见的信息，窗口内的历史案例只使用已兑现的收益。StockLab 的输入按收益发生日标记，反转按前一交易日计算。次日交易标记只用于评分。主模型与旧组合分别计算，旧组合的额外新闻图修正不进入主模型。

## 复现步骤

本分支使用独立的 Git 历史。请将主分支的 [0ccd83b 版本](https://github.com/ShiZP23/a-share-return-ranking/tree/0ccd83bb1e807fb67eb4942edf5297756f539401) 放在另一目录，按其 [复现说明](https://github.com/ShiZP23/a-share-return-ranking/blob/0ccd83bb1e807fb67eb4942edf5297756f539401/docs/reproduction.md) 安装依赖。建议在空的本地输出目录中开始。脚本将运行产物写入主分支目录下的 `outputs/stocklab/`。

以下 PowerShell 命令从本分支根目录执行，使用已安装依赖的 Python。设置 `SPRINT_ROOT` 指向主分支目录，课程数据目录 `splits` 与之同级。合成测试不需要课程数据。

```powershell
$env:SPRINT_ROOT = (Resolve-Path ../a-share-return-ranking).Path
$env:PYTHONUTF8 = '1'
python -m unittest -v test_transfer
```

### 复算 StockLab 主模型

还需小组内部的 StockLab 交接包。快速路径使用 `replay/anchor.npz` 和 `replay/round.npz`。从权重重建时需要 `model/features.npz` 中的每日情绪与短窗系数，以及 `model/relations/graphs.npz` 中的关系图。若有 `results/stack_audit.csv`，脚本会额外复算旧组合。以下示例假定交接包放在同级目录。

```powershell
$env:STOCKLAB_DIR = (Resolve-Path ../StockLab_Handoff/StockLab).Path
python combine.py
```

如需训练新的 MASTER 并重建事件库，可执行以下命令。也可将 `--checkpoint` 指向交接包中的原始 MASTER 权重。重训受运行环境影响，数值可能有差异。

```powershell
python -m stocklab.retrain
python combine.py --checkpoint "$env:SPRINT_ROOT/outputs/stocklab/master.pt"
```

### 复训 Sprint 固定路线

此路线使用课程行情和新闻，不依赖 StockLab。若同时设置了 `STOCKLAB_DIR`，完整评估还会读取旧组合预测做交叉对照。原始双轴模型按验证集早停，种子为 42 和 1024。辅助网络只训练固定融合所依赖的分支。Sprint 19 沿用已公布的 `independent__veto__300` 及其校准参数。

```powershell
python train.py
python bank.py
python auxiliary.py
python heads.py
python evaluate.py
python evaluate.py --without-aux
python check.py
```

主模型和辅助网络默认会复用已有的本地缓存。使用 `python train.py --fresh` 可以重新训练双轴模型。仓库仅包含代码和汇总指标。原始数据、新闻、训练权重、私有缓存和逐股预测均留在本地。


## 固定权重消融

设置上述两个目录后，将 `--checkpoint` 指向交接包中的原始 MASTER 权重。脚本读取交接包的事件库和短窗系数，核对重建误差，输出到 `$env:SPRINT_ROOT/outputs/stocklab/ablation.json`。

```powershell
$checkpoint = Get-ChildItem "$env:STOCKLAB_DIR/model/results/master_*/model.pt" | Select-Object -First 1
python ablation.py --checkpoint $checkpoint.FullName
```

[消融汇总](ablation.json) 中的 IC 差值为完整模型减去对照，MSE 改善量为对照减去完整模型。区间按 15 个连续交易日配对循环抽样 10,000 次，未校正多次选择。各项对照冻结模型权重，重算下游门控。移除事件分支时，原事件股改用普通股基础分，保持短窗修正的适用范围。仅移除历史误差检索时，仍保留事件树预测。

| 对照 | 测试 Rank-IC | 测试 MSE × 10⁴ |
|---|---:|---:|
| 完整模型 | 0.09247 | 4.49726 |
| 移除 MASTER 得分 | 0.07829 | 4.49718 |
| 移除同业与活跃度 | 0.08747 | 4.49825 |
| 移除事件分支 | 0.08858 | 4.51807 |
| 仅移除事件误差检索 | 0.09248 | 4.49728 |
| 移除普通股短窗修正 | 0.09145 | 4.49737 |
| 关闭反转 | 0.08327 | 4.50067 |
| 每天满强度反转 | 0.08513 | 4.49847 |
