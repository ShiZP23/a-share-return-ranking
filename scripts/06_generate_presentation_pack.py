"""Build all numeric slides from the corrected paired comparisons and saved scores."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"outputs"
SRC, DEST = ROOT/"revised",ROOT/"presentation"
NAMES = {"zero":"全零预测","ridge_raw":"Ridge 回归收益","ridge_rank":"Ridge 回归排名",
         "dual_tf":"双轴 Transformer","static_base":"静态模型，幅度校准",
         "static_event":"静态模型，加入检索","wf_base":"滚动融合，幅度校准","wf_event":"滚动融合，加入检索"}
KEYS = dict(zip(NAMES,["Zero","Raw","Rank","Dual","Base","Event","Roll","Final"]))
def main():
    s = json.loads((SRC/"summary.json").read_text())
    te,val=s["test"],s["validation"]
    lines=[]
    def define(name,value):
        lines.append(r"\newcommand{\%s}{%s}"%(name,value))
    def pct(x,digits=2):
        return f"{100*x:.{digits}f}"+r"\%"
    for k,tag in KEYS.items():
        t=te[k]
        define(tag+"IC",f"{t['mean_rank_ic']:.4f}" if k!="zero" else "---")
        define(tag+"MSE",f"{t['mse']*1e4:.4f}")
        define(tag+"Gain",pct(1-t["mse"]/te["zero"]["mse"],3))
        if k in val:
            define(tag+"Val",f"{val[k]['mean_rank_ic']:.4f}")
    events=s["events"]
    n=sum(events[i]["n"] for i in [0,2])
    share=sum(events[i]["gain_share"] for i in [0,2])
    define("TailShare",pct(share,1))
    define("TailCount",n)
    define("TailFreq",pct(n/te["zero"]["n_samples"]))
    for row,tag in zip(events,["Up","Break","Down","Rebound"]):
        define(tag+"N",row["n"])
        for k,col in [("target_log_ret","Obs"),("static_base","Pre"),("static_event","Post")]:
            define(tag+col,f"{row['means_bps'][k]:+.0f}")
    for tag,key in [("Static","static_base_to_static_event"),("Rolling","wf_base_to_wf_event"),
                    ("VsZero","zero_to_wf_event"),("VsStatic","static_event_to_wf_event"),
                    ("FixedZero","zero_to_static_event")]:
        d=s["comparisons"][key]
        for suffix,x,ci,prec in [("IC",d["ic_lift"],d["ic_ci"],4),("MSE",d["mse_gain_e6"],d["mse_ci_e6"],2)]:
            if x is None:
                continue
            define(tag+suffix+"Diff",f"{x:+.{prec}f}")
            define(tag+suffix+"CI",f"[{ci[0]:+.{prec}f}, {ci[1]:+.{prec}f}]")
    for tag,q in zip(["First","Second","Third"],s["quarters"].values()):
        define(tag+"Days",q["wf_event"]["n_days"])
        for k,short in [("static_event","Fixed"),("wf_base","Control"),("wf_event","Fused")]:
            define(tag+short,f"{q[k]['mean_rank_ic']:.4f}")
    for field,tag,scale in [("mean_rank_ic","IC",1),("mse","MSE",1e4)]:
        values=[row[field]*scale for row in s["sensitivity"].values()]
        define("Seed"+tag+"Range",f"{min(values):.5f} 至 {max(values):.5f}")

    # Latest Sprint 10-19 verified metrics & monthly trajectories (if available)
    s19_dir = ROOT / "sprint19"
    if (s19_dir / "fixed_test.csv").exists() and (s19_dir / "rolling_test.csv").exists():
        f19 = pd.read_csv(s19_dir / "fixed_test.csv").set_index("model")
        r19 = pd.read_csv(s19_dir / "rolling_test.csv").set_index("model")
        p19 = pd.read_csv(s19_dir / "paired.csv")
        imp19 = pd.read_csv(s19_dir / "impact.csv")

        define("FMixedIC", f"{f19.loc['ref', 'ic']:.4f}")
        define("FMixedMSE", f"{f19.loc['ref', 'mse'] * 1e4:.4f}")
        define("FMixedWorst", f"{f19.loc['ref', 'worst']:.4f}")
        define("FMixedSD", f"{f19.loc['ref', 'sd_month']:.4f}")

        define("RMIC", f"{r19.loc['ref', 'ic']:.4f}")
        define("RMMSE", f"{r19.loc['ref', 'mse'] * 1e4:.4f}")
        define("RMWorst", f"{r19.loc['ref', 'worst']:.4f}")
        define("RMSD", f"{r19.loc['ref', 'sd_month']:.4f}")

        define("PriorFixIC", f"{f19.loc['prior', 'ic']:.4f}")
        define("PriorFixMSE", f"{f19.loc['prior', 'mse'] * 1e4:.4f}")
        define("PriorFixWorst", f"{f19.loc['prior', 'worst']:.4f}")
        define("PriorFixSD", f"{f19.loc['prior', 'sd_month']:.4f}")

        define("PriorRollIC", f"{r19.loc['prior', 'ic']:.4f}")
        define("PriorRollMSE", f"{r19.loc['prior', 'mse'] * 1e4:.4f}")
        define("PriorRollWorst", f"{r19.loc['prior', 'worst']:.4f}")
        define("PriorRollSD", f"{r19.loc['prior', 'sd_month']:.4f}")

        define("LatestFixIC", f"{f19.loc['selected', 'ic']:.4f}")
        define("LatestFixMSE", f"{f19.loc['selected', 'mse'] * 1e4:.4f}")
        define("LatestFixWorst", f"{f19.loc['selected', 'worst']:.4f}")
        define("LatestFixSD", f"{f19.loc['selected', 'sd_month']:.4f}")
        define("LatestFixExBest", f"{f19.loc['selected', 'ex_best']:.4f}")
        define("LatestFixBOne", f"{f19.loc['selected', 'block_1']:.4f}")
        define("LatestFixBTwo", f"{f19.loc['selected', 'block_2']:.4f}")
        define("LatestFixBThree", f"{f19.loc['selected', 'block_3']:.4f}")

        define("LatestRollIC", f"{r19.loc['selected', 'ic']:.4f}")
        define("LatestRollMSE", f"{r19.loc['selected', 'mse'] * 1e4:.4f}")
        define("LatestRollWorst", f"{r19.loc['selected', 'worst']:.4f}")
        define("LatestRollSD", f"{r19.loc['selected', 'sd_month']:.4f}")
        define("LatestRollExBest", f"{r19.loc['selected', 'ex_best']:.4f}")
        define("LatestRollBOne", f"{r19.loc['selected', 'block_1']:.4f}")
        define("LatestRollBTwo", f"{r19.loc['selected', 'block_2']:.4f}")
        define("LatestRollBThree", f"{r19.loc['selected', 'block_3']:.4f}")

        define("LatestFixNoFBIC", f"{f19.loc['no_fallback', 'ic']:.4f}")
        define("LatestRollNoFBIC", f"{r19.loc['no_fallback', 'ic']:.4f}")
        define("LatestFixNoOnIC", f"{f19.loc['no_online', 'ic']:.4f}")
        define("LatestRollNoOnIC", f"{r19.loc['no_online', 'ic']:.4f}")

        def get_p19(track, ref):
            row = p19[(p19["track"] == track) & (p19["reference"] == ref) & (p19["block"] == 15)].iloc[0]
            return row

        pf_fb = get_p19("fixed", "no_fallback")
        pr_fb = get_p19("rolling", "no_fallback")
        pf_ref = get_p19("fixed", "ref")
        define("LatestFixFBDiff", f"{pf_fb['delta_ic']:+.5f}")
        define("LatestFixFBCI", f"[{pf_fb['ic_low']:+.5f}, {pf_fb['ic_high']:+.5f}]")
        define("LatestRollFBDiff", f"{pr_fb['delta_ic']:+.5f}")
        define("LatestRollFBCI", f"[{pr_fb['ic_low']:+.5f}, {pr_fb['ic_high']:+.5f}]")
        define("LatestFixRefDiff", f"{pf_ref['delta_ic']:+.4f}")
        define("LatestFixRefCI", f"[{pf_ref['ic_low']:+.4f}, {pf_ref['ic_high']:+.4f}]")

        im_f = imp19[imp19["track"] == "fixed"].reset_index(drop=True)
        im_r = imp19[imp19["track"] == "rolling"].reset_index(drop=True)
        m_df = pd.DataFrame({
            "m": np.arange(1, len(im_f) + 1),
            "fix_ic": im_f["selected"].values,
            "roll_ic": im_r["selected"].values,
            "fix_gain_milli": im_f["gain"].values * 1e3,
            "roll_gain_milli": im_r["gain"].values * 1e3,
            "stops": im_f["stops"].values,
        })
        m_df.to_csv(DEST / "monthly_s19.dat", sep=" ", index=False, float_format="%.6f")

        fd19 = pd.read_csv(s19_dir / "fixed_daily.csv")
        rd19 = pd.read_csv(s19_dir / "rolling_daily.csv")
        d19_df = pd.DataFrame({
            "day": np.arange(1, len(fd19) + 1),
            "fix_ic": fd19["ic_selected"].values,
            " fix_roll15": fd19["ic_selected"].rolling(15, min_periods=15).mean().values,
            "roll_ic": rd19["ic_selected"].values,
            "roll_roll15": rd19["ic_selected"].rolling(15, min_periods=15).mean().values,
            "fix_ref_roll15": fd19["ic_ref"].rolling(15, min_periods=15).mean().values,
        })
        d19_df.columns = ["day", "fix_ic", "fix_roll15", "roll_ic", "roll_roll15", "fix_ref_roll15"]
        d19_df.to_csv(DEST / "daily_s19.dat", sep=" ", na_rep="nan", index=False, float_format="%.7f")

    lines.append("")
    (DEST/"results.tex").write_text("\n".join(lines))
    daily=pd.read_csv(SRC/"daily.csv",header=[0,1],index_col=0)
    daily=daily.loc[daily.index.notna()]
    data=daily[("wf_event","rank_ic")].astype(float)
    assert len(data)==te["wf_event"]["n_days"]
    chart=pd.DataFrame({"day":np.arange(1,len(data)+1),"ic":data.values,
                        "rolling":data.rolling(15,min_periods=15).mean().values})
    chart.to_csv(DEST/"daily_ic.dat",sep=" ",na_rep="nan",index=False,float_format="%.7f")
    snapshot=dict(coverage=s["coverage"],protocol=s["configuration"],test=s["test"],
                  tail_n=n,tail_share=share,comparisons=s["comparisons"])
    (DEST/"presentation_metrics_snapshot.json").write_text(json.dumps(snapshot,indent=2,ensure_ascii=False))
    print("Saved",DEST/"results.tex")
if __name__=="__main__":
    main()
