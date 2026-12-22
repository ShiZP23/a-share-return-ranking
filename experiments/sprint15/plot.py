"""Monthly and block-level comparison of the frozen rolling forecast and supplement."""
from regimes import OUT
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

def draw():
    path=Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
    if not path.exists():
        print('Chinese font not installed. Skipping chart.')
        return
    font=FontProperties(fname=str(path))
    a=pd.read_csv(OUT/'rolling_months.csv',index_col=0)
    b=pd.read_csv(OUT/'oneway_rolling_months.csv',index_col=0)
    assert a.index.equals(b.index)
    q=pd.read_csv(OUT/'rolling_test.csv',index_col=0)
    o=pd.read_csv(OUT/'oneway_rolling_test.csv',index_col=0)
    labels=['原 RM','双向修正（主实验）','单向修正（补充实验）']
    colors=['#576a81','#bc5929','#037669']
    fig,(left,right)=plt.subplots(1,2,figsize=(12,4.85),gridspec_kw={'width_ratios':[1.8,1]})
    fig.subplots_adjust(left=.054,right=.985,wspace=.17,bottom=.16,top=.715)
    fig.text(.043,.90,'反转修正能否跨时段保持 0.09 以上？',fontproperties=font,fontsize=18,color='#18344d')
    fig.text(.043,.819,'滚动模型的月均 Rank-IC',fontproperties=font,fontsize=12,color='#18344d')
    fig.text(.686,.819,'连续三个月内的日均 Rank-IC',fontproperties=font,fontsize=12,color='#18344d')
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelsize=9,colors='#597084',pad=5)
        ax.grid(axis='y',lw=.7,color='#e1e7ef')
        ax.set_axisbelow(True)
        ax.axhline(.09,color='#526682',ls=(0,(3,3)),lw=1.2)
    left.set_ylim(0,.21)
    left.set_yticks([0,.03,.06,.09,.12,.15,.18,.21])
    for series,label,color in zip([a.ref,a.selected,b.selected],labels,colors):
        left.plot(np.arange(9),series,'o-',lw=2.2,ms=5,color=color,label=label)
    left.legend(frameon=False,ncol=1,loc='upper right',prop=font)
    left.set_xticks(np.arange(9),a.index,rotation=24,ha='right')
    right.set_ylim(0,.15)
    right.set_yticks([0,.03,.06,.09,.12,.15])
    for i,(row,color) in enumerate(zip([q.loc['ref'],q.loc['selected'],o.loc['selected']],colors)):
        values=row[['block_1','block_2','block_3']].to_numpy(float)
        bars=right.bar(np.arange(3)+.26*(i-1),values,width=.235,color=color)
        right.bar_label(bars,fmt='%.3f',padding=3,color='#30445b',fontsize=8,rotation=0)
    right.set_xticks(np.arange(3),['2025.05–07','2025.08–10','2025.11–26.01'])
    fig.savefig(OUT/'regimes.png',dpi=145)
    plt.close(fig)
if __name__=='__main__':draw()
