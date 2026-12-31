"""Static scientific figure of the two prespecified comparisons."""
from p4786_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4786')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})

fig,axes=plt.subplots(2,3,figsize=(11.5,6.0))
fig.subplots_adjust(top=.80,bottom=.15,hspace=.56,wspace=.29,left=.085,right=.965)
fig.text(.04,.94,'浅层比词嵌入更容易读出类别，撤去深层候选群的效果因任务而异',fontsize=16,weight='bold')
fig.text(.04,.883,'上排 · 跨问法类别中心检索，129 个物体，26 个候选类       下排 · 双问命中后撤群，和等幅对照比较',fontsize=10.5)
for i,(tag,title) in enumerate(zip(MODELS,['Qwen3-14B','GLM-4-9B','Llama-3.1-8B'])):
    a=axes[0,i];g=read(atlas/(tag+'.json'));x=g['layers']
    a.set_title(title,pad=9)
    a.set_ylim(-4,104);a.set_yticks([0,25,50,75,100]);a.set_axisbelow(True);a.grid(axis='y',color='#e5edf2')
    for k,l,c,s,start in [('name','物名','#147e82','o-',0),('last','问句末位','#8651a4','s--',1)]:
        a.plot(range(start,7),[100*r[k]['accuracy']for r in x[start:]],s,color=c,ms=4,label=l,lw=1.8)
    a.set_xticks(range(7),[str(r['layer'])for r in x])
    a.set_xlabel('hs 层号')
    if not i:a.set_ylabel('类别命中率 (%)');a.legend(frameon=False,ncol=2,fontsize=8,loc='lower right')
    ax=axes[1,i];ax.axvline(0,color='#96a8b5',lw=1)
    stats=read(R/tag/'stats.json')['summary'][:3]
    for j,r in enumerate(stats):
        color='#255487'
        ax.plot(r['ci']['t'],[2-j]*2,color=color,lw=2)
        ax.scatter([r['net']],[2-j],s=28,color=color)
    ax.set_yticks([2,1,0],[f"{names[j]}  {r['qualified']}" for j,r in enumerate(stats)],fontsize=9)
    ax.set_xlim(-.39,.39);ax.set_ylim(-.65,2.65);ax.set_xticks([-.3,0,.3]);ax.set_xlabel('净损伤 (nat)')
for a in axes.flat:a.tick_params(length=0)
fig.text(.04,.035,'属性旁数字为合格物体数。横线为九项校正后的配对 t 区间，正值表示撤目标群损伤更大。首词命中不保证完整答案正确。',fontsize=9.5)
fig.savefig(R/'paths.png',dpi=128)
