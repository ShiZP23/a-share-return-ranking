"""Separate absolute performance from the effect of disabling the gate."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from law19 import OUT

def plot():
    path=Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
    if not path.is_file():return
    face=FontProperties(fname=str(path))
    d=pd.read_csv(OUT/'impact.csv')
    fig,(ax,bx)=plt.subplots(2,1,sharex=True,figsize=(10.3,6.2),gridspec_kw={'height_ratios':[1.2,1]})
    fig.subplots_adjust(left=.1,right=.974,top=.81,bottom=.15,hspace=.43)
    fig.text(.045,.919,'回退在六个月改善排序，8–10 月仍未达标',fontproperties=face,fontsize=17,color='#102e43')
    fig.text(.045,.864,'两条路线采用相同的回退日期。下图以关闭回退的相同模型为对照。',fontproperties=face,fontsize=10.5,color='#466173')
    ax.set_title('每月平均 Rank-IC',loc='left',fontproperties=face,color='#113750',fontsize=11)
    bx.set_title('启用回退带来的 Rank-IC 变化',loc='left',fontproperties=face,color='#113750',fontsize=11)
    ax.set_ylim(.015,.215)
    ax.set_yticks([.03,.06,.09,.12,.15,.18,.21])
    ax.axhline(.09,color='#546978',lw=1.4,ls=(0,(4,4)))
    bx.set_ylim(-.0022,.0069)
    bx.set_yticks([-.002,0,.002,.004,.006])
    bx.axhline(0,color='#637b8c',lw=1.2)
    for cur in [ax,bx]:
        cur.spines[:].set_visible(False)
        cur.set_axisbelow(True)
        cur.grid(axis='y',color='#dbe6ed',lw=.8)
        cur.tick_params(axis='both',length=0,pad=7,labelsize=9.5,colors='#39586c')
    x=np.arange(9)
    for track,title,color,sym,delta in [('fixed','固定划分','#067d74','o',-.175),('rolling','滚动扩展','#bd5c29','s',.175)]:
        t=d[d.track==track]
        ax.plot(x,t.selected,color=color,marker=sym,label=title,lw=1.8,ms=5.8)
        bx.bar(x+delta,t.gain,width=.34,color=color)
    ax.legend(prop=face,loc='upper right',frameon=False,ncol=2)
    bx.set_xticks(x,[m[2:].replace('-','.') for m in t.month])
    fig.text(.098,.035,'各月回退天数依次为 '+'、'.join(map(str,t.stops))+' 天，共 37 天。',fontproperties=face,fontsize=10,color='#466173')
    fig.savefig(OUT/'fallback.png',dpi=145)
    plt.close(fig)
if __name__=='__main__':plot()
