from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import pandas as pd
import numpy as np
from inputs17 import OUT

def plot():
    path=Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
    if not path.is_file():return
    font=FontProperties(fname=str(path))
    fig,axes=plt.subplots(2,1,figsize=(10.4,6.3),sharex=True)
    fig.subplots_adjust(left=.105,right=.97,bottom=.10,top=.815,hspace=.33)
    fig.text(.045,.925,'两条路线各有两个月超过 0.09',fontsize=17,color='#102e43',fontproperties=font)
    fig.text(.045,.871,'按交易日取月均 Rank-IC    /    虚线为目标值    /    测试期为 2025 年 5 月至 2026 年 1 月',fontsize=10.5,color='#466173',fontproperties=font)
    for ax,k,title in zip(axes,['fixed','rolling'],['固定划分','滚动扩展']):
        x=np.arange(9)
        m=pd.read_csv(OUT/f'{k}_months.csv',index_col=0)
        a=pd.read_csv(OUT/f'{k}_test.csv',index_col=0)
        ax.set_title(title+'    全期 %.5f     去掉 5 月 %.5f'%(a.at['selected','ic'],a.at['selected','ex_best']),loc='left',fontsize=11,color='#163d50',fontproperties=font)
        ax.set_ylim(.0,.22)
        ax.set_yticks([0,.05,.09,.15,.2])
        ax.set_xticks(x,[s[2:].replace('-','.') for s in m.index])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7,colors='#4b6471',labelsize=10)
        ax.grid(axis='y',lw=.7,color='#d9e3e8')
        ax.axhline(.09,color='#526578',ls=(0,(4,4)),lw=1.2)
        ax.plot(x,m.prior,'s-',ms=5,color='#b47c48',lw=1.5,label='上轮补充')
        ax.plot(x,m.selected,'o-',ms=6,color='#007a75',lw=2,label='本轮预选')
        j=np.argmin(m.selected.to_numpy())
        ax.text(j,m.selected.iloc[j]-.018,'%.4f'%m.selected.iloc[j],ha='center',va='top',fontsize=9,color='#00645d')
        ax.legend(prop=font,frameon=False,loc='upper right',ncol=2)
    fig.savefig(OUT/'monthly.png',dpi=165)
    plt.close(fig)
if __name__=='__main__':plot()
