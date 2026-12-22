"""Monthly change in IC for both preselected models."""
from engine import OUT
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import FormatStrFormatter

style=next((s for s in ['PingFang SC','Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC']
            if s in {f.name for f in font_manager.fontManager.ttflist}),None)
plt.rcParams.update({'font.family':[style or 'DejaVu Sans','DejaVu Sans'],'axes.unicode_minus':False})
months=pd.read_csv(OUT/'months_test.csv',index_col=0)
scores=pd.read_csv(OUT/'test.csv',index_col=0)
fig,ax=plt.subplots(figsize=(10.6,4.9))
fig.subplots_adjust(left=.109,right=.973,top=.72,bottom=.198)
ink='#172E41'
fig.text(.046,.878,'两个预选模型的逐月 Rank-IC 变化' if style else 'Monthly Rank-IC changes for preselected models',
         size=18,color=ink)
fig.text(.046,.80,'正值表示优于各自的基线。横轴按预测信号日划分月份。' if style else 'Positive means higher than the corresponding baseline.',size=10,color=ink)
x=np.arange(len(months))
for base,chosen,txt,delta,color in [('static','F_mixed','固定模型',-.19,'#087D82'),('RM','R_mixed','滚动模型',.19,'#CB672A')]:
    diff=scores.ic[chosen]-scores.ic[base]
    label=(txt+'  全期 ' if style else chosen+'  ')+f'{diff:+.5f}'
    ax.bar(x+delta,months[chosen]-months[base],width=.355,color=color,label=label,zorder=3)
ax.axhline(0,lw=1,color=ink,zorder=2)
ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
ax.set_xticks(x,months.index)
ax.tick_params(length=0,labelsize=9,pad=8,colors=ink)
ax.spines[:].set_visible(False)
ax.grid(axis='y',color='#E1E9F0')
ax.margins(x=.025,y=.09)
ax.legend(loc='lower right',ncol=2,frameon=False,bbox_to_anchor=(1,1.095),fontsize=10,borderaxespad=0)
fig.text(.046,.052,'184 个评分日    /    56,658 个有效股票日    /    全期结果按交易日等权计算' if style else '184 days   /   56,658 stock-days   /   Daily averages',size=10,color='#587288')
fig.savefig(OUT/'months.png',dpi=140,facecolor='white')
