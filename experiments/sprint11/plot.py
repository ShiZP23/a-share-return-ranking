"""Month-by-month paired differences vs. E3."""
from model import OUT
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, font_manager

data=pd.read_csv(OUT/'months.csv').set_index(['month','model'])
family=next((k for k in ['PingFang SC','Hiragino Sans GB','Noto Sans CJK SC','Microsoft YaHei'] if k in {font.name for font in font_manager.fontManager.ttflist}),None)
plt.rcParams.update({'font.family':[family or 'DejaVu Sans','DejaVu Sans'],'axes.unicode_minus':False})
fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
fig.subplots_adjust(left=.105,bottom=.14,right=.966,top=.75,hspace=.39)
ink='#17344A'
fig.text(.045,.902,'相对 E3 的逐月表现' if family else 'Month-by-month differences from E3',size=19,color=ink,weight=600)
fig.text(.046,.84,'两图均为正值表示改善。M 由历史验证选出，RM 为复测后关注的探索组合。' if family else 'Positive values favor each variant. M was preselected. RM is exploratory.',color=ink,fontsize=11)
for ax,col,title,english in zip(axes,['ic','mse'],['Rank-IC 增量','MSE 减少量 (× 10⁻⁶)'],['Rank-IC lift','MSE reduction (× 1e-6)']):
    tab=data[col].unstack()
    index=np.arange(len(tab))
    for key,label,color,dist in [('M','M  市场状态','#156F88',-.18),('RM','RM  市场状态 + 风格剥离','#D87836',.18)]:
        values=(tab[key]-tab.E3)*(1 if col=='ic' else -1e6)
        ax.bar(index+dist,values,width=.33,label=label if family else key,color=color,zorder=3)
    ax.set_title(title if family else english,loc='left',color=ink,pad=7,fontsize=11)
    ax.axhline(0,lw=.9,color=ink,zorder=2)
    ax.tick_params(length=0,pad=6,labelsize=9,colors=ink)
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',color='#E4EBEF')
    ax.margins(x=.025,y=.11)
axes[0].legend(loc='lower right',ncol=2,frameon=False,bbox_to_anchor=(1,1.01),fontsize=10,borderaxespad=0)
axes[1].set_xticks(index,tab.index)
fig.text(.046,.034,'184 个评分日  /  各月单独核算  /  月度结果不用于选模' if family else '184 days. Monthly results were not used for selection.',fontsize=9,color='#647886')
fig.savefig(OUT/'months.png',dpi=155)
