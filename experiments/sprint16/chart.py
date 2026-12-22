from pathlib import Path
from lab import OUT
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

def plot():
    path=Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
    if not path.is_file():return
    font=FontProperties(fname=str(path))
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.95),sharey=True)
    fig.subplots_adjust(top=.75,left=.07,right=.98,bottom=.18,wspace=.09)
    fig.text(.045,.905,'两条路线都在 8—10 月低于目标',fontproperties=font,fontsize=17,color='#102e43')
    fig.text(.046,.836,'每个点为该时段内每日 Rank-IC 的平均值。虚线标出 0.09 目标。',fontproperties=font,fontsize=11,color='#415b6b')
    for ax,track,title in zip(axs,['fixed','rolling'],['固定划分','滚动扩展']):
        ax.set_xlim(-.38,2.4)
        ax.set_ylim(.025,.151)
        ax.set_xticks([0,1,2],['2025.05–07','2025.08–10','2025.11–2026.01'])
        ax.set_yticks([.03,.06,.09,.12,.15])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6,colors='#40576a',labelsize=10)
        ax.set_title(title,fontproperties=font,color='#1b3545',fontsize=12,pad=10)
        ax.grid(axis='y',lw=.7,color='#dde6eb')
        ax.axhline(.09,color='#526578',ls=(0,(4,4)),lw=1.4)
        a=pd.read_csv(OUT/(track+'_test.csv'),index_col=0)
        b=pd.read_csv(OUT/('filter_'+track+'_test.csv'),index_col=0)
        groups=np.arange(3)
        for offset,row,label,color,symbol in [
            (-.14,a.loc['ref'],'原基线','#788da4','s'),(0,a.loc['selected'],'主实验预选','#bc5c32','o'),
            (.14,b.loc['selected'],'补充实验','#007d71','D')]:
            val=row[['block_1','block_2','block_3']].to_numpy(float)
            ax.plot(groups+offset,val,symbol,ms=8,label=label,color=color)
            if offset>.1:
                for i,v in enumerate(val):
                    y=max(row[f'block_{i+1}'],a.loc['selected',f'block_{i+1}'],a.loc['ref',f'block_{i+1}'])+.007
                    if .084<y<.095:y=.096
                    ax.text(i+.14,y,f'{v:.4f}',ha='center',color=color,fontsize=10,fontweight='bold')
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,frameon=False,prop=font,loc='lower center')
    fig.savefig(OUT/'blocks.png',dpi=145)
    plt.close(fig)
if __name__=='__main__':plot()
