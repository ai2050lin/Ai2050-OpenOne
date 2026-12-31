"""Static research figure. Cluster intervals and net hits on the original top token."""
from p4773_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4773')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,
 'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold'})
ink='#153552';teal='#007D79';orange='#B6512B';blue='#2D6495'
q=read(R/'conclusion.json');c=read(R/'cross_conclusion.json');d=read(R/'demo_conclusion.json')
v=read(R/'diagnostic.json');s=read(R/'single_conclusion.json')
fig,ax=plt.subplots(1,2,figsize=(12.4,5.1),dpi=124)
fig.subplots_adjust(left=.127,right=.955,top=.70,bottom=.22,wspace=.58)
fig.text(.035,.9,'同一答案词，任务效应可以反向',weight='bold',fontsize=19)
fig.text(.035,.819,'P4773    /    Llama-3.1-8B    /    末位下一词    ·    左图固定答案 country，右图比较双头关闭后的首选恢复',fontsize=11)
a=ax[0];a.set_title('复述减分类的激活差',loc='left',pad=13)
a.set_yticks([2,1,0],['主试','等长问句','四条示范'])
a.axvline(0,color='#c2d0d6',lw=1.3)
for i,h in enumerate([q['contrasts']['country']['full']['z'],c['country']['0']['dz'],d['country']['0']['dz']]):
    for n,(m,l,r)in enumerate(h):
        y=2-i+.13-.26*n;color=[teal,orange][n]
        a.errorbar(m,y,xerr=[[m-l],[r-m]],fmt='o'if not n else 's',color=color,capsize=3,label=['11873','10544'][n]if not i else None)
        a.text((r+.055 if m>=0 else l-.055),y,f'{m:+.2f}',ha='left'if m>=0 else 'right',va='center',color=color)
a.set(xlim=(-2.04,.86),ylim=(-.45,2.5));a.legend(ncol=2,frameon=False,loc='lower left',bbox_to_anchor=(-.04,-.36))
b=ax[1];b.set_title('净救回原首选（条）',loc='left',pad=13)
b.axvline(0,color='#c2d0d6',lw=1)
b.set_yticks([2,1,0],['A/B 旧题 · 768','X/Y 旧题 · 480','地名新提示 · 1280'])
for i in range(3):
    if i<2:
        z=s[['AB','XY'][i]]['arms']
        vals=[z[k]['saved']-z[k]['harm'] for k in ['predict','only7212']]
    else:vals=[v['place']['arms']['joint']['changed']-v['place']['arms']['predict']['changed'],None]
    for n,m in enumerate(vals):
        y=2-i+.145-.29*n
        if m is None:b.text(1,y,'单元未测',va='center',color='#627b89');continue
        b.barh(y,m,height=.20,color=[blue,orange][n],label=['预测 16 单元','仅预测 7212'][n]if not i else None)
        b.text(m+(1 if m>=0 else -1),y,f'{m:+d}',ha='left'if m>=0 else'right',va='center')
b.set(ylim=(-.45,2.5));b.legend(ncol=2,frameon=False,loc='lower left',bbox_to_anchor=(-.04,-.36))
for a in ax:
    a.tick_params(length=0,pad=6,colors=ink);a.set_axisbelow(True);a.grid(axis='x',alpha=.15)
fig.text(.035,.027,'误差线为地名聚类 95% 区间。两项补测与单元拆分为探索性。首选恢复以原模型为准，包含原模型答错的情况。',fontsize=9,color='#49677b')
fig.savefig(R/'readout.png')
