from pathlib import Path
from news18 import OUT
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

def plot():
    path=Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
    if not path.is_file():return
    fp=FontProperties(fname=str(path))
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.9),sharey=True)
    fig.subplots_adjust(top=.73,left=.085,right=.985,bottom=.23,wspace=.09)
    fig.text(.045,.902,'四类市场中，历史期的排序增益仅在固定模型的一类市场中保留',fontsize=15.2,fontproperties=fp,color='#12324a')
    fig.text(.045,.83,'相对第十六轮单向反转方案的日均 Rank-IC 变化，横轴按当日市场涨跌和个股收益分散程度分组',fontsize=10,fontproperties=fp,color='#435b70')
    d=pd.read_csv(OUT/'decomposition.csv')
    for ax,t,title in zip(axes,['fixed','rolling'],['固定划分','滚动扩展']):
        u=d[d.track==t]
        x=np.arange(4)
        ax.set_title(title,fontsize=12,fontproperties=fp,color='#183649',pad=10)
        ax.set_xticks(x,['下跌 / 低','下跌 / 高','上涨 / 低','上涨 / 高'],fontproperties=fp)
        ax.set_yticks([-.015,-.01,-.005,0,.005,.01,.015])
        ax.set_ylim(-.018,.016)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6,labelsize=9,colors='#455b70')
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.7,color='#d9e3e8')
        ax.axhline(0,color='#62798a',lw=1.2)
        for delta,key,color,label in [(-.18,'dev','#177d7b','历史预选期'),(.18,'test','#bc5628','测试期')]:
            ax.bar(x+delta,u[key],width=.33,color=color,label=label)
            for idx,v in enumerate(u[key]):
                ax.text(idx+delta,v+(.0006 if v>=0 else -.0006),f'{v:+.4f}',fontsize=7.5,
                    ha='center',va='bottom' if v>=0 else 'top',color=color)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,prop=fp,bbox_to_anchor=(.5,.03))
    fig.savefig(OUT/'states.png',dpi=155)
    plt.close(fig)
if __name__=='__main__':plot()
