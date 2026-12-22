import json
from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/"outputs"/"revised"
s=json.loads((OUT/"summary.json").read_text())
te=s["test"]
val=s["validation"]
a=s["comparisons"]
news=s['news']
ev=s['events']
tail=ev[0]['gain_share']+ev[2]['gain_share']
def ci(data):
    l,h=data
    return f"[{l:+.4f}, {h:+.4f}]"
lines=["# 课程大作业复测说明","","## 评分结果",
       "","同一批 184 个交易日、56,658 个有效股票日。日均 Rank-IC 越高越好，MSE 越小越好。全零预测没有可区分的排名。",
       "","| 模型 | 验证 Rank-IC | 测试 Rank-IC | 测试 MSE | 相对全零的 MSE 降幅 |",
       "| --- | ---: | ---: | ---: | ---: |"]
for key,name in zip(["zero","ridge_raw","ridge_rank","dual_tf","static_base","static_event","wf_base","wf_event"],
                    ["全零","Ridge 学习收益","Ridge 学习排名","双轴 Transformer","静态校准","静态校准加检索","滚动融合校准","滚动融合校准加检索"]):
    m=te[key]
    v=f"{val[key]['mean_rank_ic']:.5f}" if key in val and key!='zero' else "—"
    ic=f"{m['mean_rank_ic']:.5f}" if key!='zero' else "—"
    lines.append(f"| {name} | {v} | {ic} | {m['mse']:.7e} | {1-m['mse']/te['zero']['mse']:+.3%} |")
lines+=["","两个滚动实验逐段重新拟合，没有单一的验证集分数。各列用同一组未四舍五入的指标计算，负降幅表示误差上升。",
        "","## 检索的独立贡献",
        "","每组比较用相同的股票日配对。收益误差减少量以 10⁻⁶ 为单位，正数表示改善。按连续 15 日移动分块抽样 10,000 次。",
        "","| 比较 | Rank-IC 变化及 95% 区间 | MSE 减少量及 95% 区间 | MSE 更低的天数 |",
        "| --- | ---: | ---: | ---: |"]
for name,label in [("static_base_to_static_event","静态模型加入检索"),("wf_base_to_wf_event","滚动组合加入检索"),
                   ("zero_to_static_event","静态检索相对全零"),("zero_to_wf_event","滚动检索相对全零"),
                   ("static_event_to_wf_event","滚动检索相对静态检索")]:
    d=a[name]
    ic="—" if name.startswith('zero') else f"{d['ic_lift']:+.5f} {ci(d['ic_ci'])}"
    lines+=[f"| {label} | {ic} | {d['mse_gain_e6']:+.4f} {ci(d['mse_ci_e6'])} | {d['days_lower_mse']}/184 |"]
lines+=["","## 静态检索的分组误差","",
        "预测与实际列为组内平均次日对数收益，单位为基点。贡献率是各组减少的平方误差除以全部样本减少的平方误差，负值表示该组变差。",
        "","| 当日近似状态 | 股票日 | 实际 | 校准 | 校准加检索 | 对总改善的贡献 |","| --- | ---: | ---: | ---: | ---: | ---: |"]
for row,n in zip(ev,["接近涨停","冲高回落","接近跌停","触低回升","大幅上涨","大幅下跌","常态偏强","常态偏弱"]):
    u=row["means_bps"]
    lines+=[f"| {n} | {row['n']} | {u['target_log_ret']:+.1f} | {u['static_base']:+.1f} | {u['static_event']:+.1f} | {row['gain_share']:.2%} |"]
lines+=["",f"接近涨停和跌停两组共 368 条，占全部样本 0.65%，贡献了静态校准模型加入事件检索后净误差改善的 {tail:.2%}。接近跌停仅 37 条，跨时期稳定性有待确认。",
        "","## 检索库的抽样敏感性","",
        "Transformer 与 Ridge 分数固定。十次都只启用事件信号和波动率校准，独立同群预测分支关闭。主结果使用种子 42。下表检验的是历史库抽样，不能据此判断神经网络多次重训的波动。",
        "","| 种子 | Rank-IC | MSE |","| ---: | ---: | ---: |"]
for seed,r in s["sensitivity"].items():
    lines+=[f"| {seed.split('_')[1]} | {r['mean_rank_ic']:.6f} | {r['mse']:.7e} |"]
lines+=["","## 研究边界与核算","",
       "- 旧版 50 组实验中有五次测试审计。此次仅重跑主线及同口径对照，复用已有测试时段，不能视作新的盲测。区间未校正模型选择。课程示例的 150 日结果不作为倍数比较依据。",
       "- 按当天信息先预测全体股票，再进行评分。原始测试表 185 × 308 条记录都保留，包含 7 条当日交易而次日停牌的记录。最后一个测试日没有后续标签。",
       "- 基础新闻按收盘对齐，清洗标题并去重，缓存改为 v2。事件库按历史拟合窗口构建，近邻及类别先验均排除查询日前后 15 日。训练分数包含样本内预测。",
       "- 静态与滚动两组均与各自的无检索模型配对。区间跨零表示本次检验尚不足以确认方向。日线划分是代理指标，无法观察未成交订单。",
       "- 文件位置、完整实验设置及复现命令见 [项目说明](../../README.md)。"]
(OUT/"复测说明.md").write_text("\n".join(lines)+"\n")
