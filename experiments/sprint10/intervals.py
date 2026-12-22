"""Visualize paired differences from the archived rolling model."""
import json
from protocol import OUT
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
from matplotlib import font_manager


def main():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next((f for f in ['PingFang SC','Hiragino Sans GB','Noto Sans CJK SC','Microsoft YaHei','SimHei'] if f in fonts), None)
    plt.rcParams.update({'font.family':[cjk or 'DejaVu Sans', 'DejaVu Sans'],'axes.unicode_minus':False})
    winner = json.loads((OUT/'freeze.json').read_text())['winner']
    pairs = pd.read_csv(OUT/'paired.csv')
    pairs = pairs[(pairs.reference=='wf_event') & (pairs.block==15)]
    direct = pd.read_csv(OUT/'shrink_paired.csv')
    data = pd.concat([pairs,direct],ignore_index=True)
    labels = ['固定校准','拟合后缩放','滚动校准','隔夜与日内','动态权重','残差预测','等权融合','原模型直接缩放']
    names = [m+'   '+label if m!='postfit' else label for m,label in zip(data.model, labels)]
    blue,gray,ink = '#00796B','#59748A','#122E43'
    fig, axes = plt.subplots(1,2,figsize=(11,5.6))
    fig.subplots_adjust(left=.20,right=.955,top=.748,bottom=.165,wspace=.19)
    fig.text(.036,.90,'相对原滚动模型的变化' if cjk else 'Paired differences vs. original rolling model',
             fontsize=19,weight='bold',color=ink)
    fig.text(.036,.831, '横线为配对重采样的 95% 区间，两图均为向右改善。绿色标记历史验证选中的方案。'
             if cjk else '95% paired intervals. Positive values favor the variant. Teal marks the preselected model.',
             fontsize=11,color=gray)
    for ax,(key,lo,hi,heading) in zip(axes,[
        ('delta_ic','ic_low','ic_high','Rank-IC 增量' if cjk else 'Rank-IC change'),
        ('gain_e6','low_e6','high_e6','MSE 减少量  (× 10⁻⁶)' if cjk else 'MSE reduction (× 1e-6)')]):
        ax.axvline(0,color=ink,lw=1,ls='--',alpha=.65)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#E3EAF0',linewidth=.7)
        for i,row in data.iterrows():
            c = blue if row.model==winner else gray
            if row.model==winner:
                ax.axhspan(i-.42,i+.42,color='#E1F4F0',zorder=-1)
            ax.plot([row[lo],row[hi]],[i,i],lw=2,color=c,solid_capstyle='round')
            ax.scatter(row[key],i,color=c,s=61,edgecolor='white',zorder=3)
        ax.set_ylim(len(data)-.5,-.5)
        ax.set_title(heading,fontsize=12,color=ink,pad=10)
        ax.set_yticks(range(len(data)),(names if cjk else data.model) if ax==axes[0] else [])
        ax.xaxis.set_major_locator(ticker.MaxNLocator(5))
        ax.tick_params(axis='both',length=0,pad=8,colors=ink,labelsize=10)
        ax.spines[:].set_visible(False)
        ax.margins(x=.075)
    fig.text(.036,.037,'184 个交易日   /   15 日移动块   /   10,000 次重采样   /   未校正多重比较'
             if cjk else '184 days   /   15-day blocks   /   10,000 replicates   /   no multiplicity adjustment',
             color=gray,fontsize=10)
    fig.savefig(OUT/'intervals.png', dpi=160, facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    main()
