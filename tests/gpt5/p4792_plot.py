"""Static science figure. Does not modify any client resource."""
from p4792_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4792')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})
tags=list(MODELS);names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
fig=plt.figure(figsize=(12,6.2));a,b=fig.subplots(1,2,gridspec_kw={'width_ratios':[1,1.1]})
fig.subplots_adjust(left=.142,right=.965,top=.72,bottom=.233,wspace=.19)
fig.text(.035,.91,'撤去 32 个候选单元后，哪个步骤发生了变化？',fontsize=17,weight='bold')
fig.text(.035,.843,'每行合并两种问法，仅含自然答案唯一命中、内容从首个续写词元开始且答到边界的题。两种问法涉及相同物体。',fontsize=10.4,color='#476074')
col='#147773';alt='#ba5535';gray='#8395ac'
values=[];labels=[]
for tag,n in zip(tags,names):
    stats=read(R/tag/'summary.json')
    for k,l in [(0,'颜色'),(2,'用途')]:
        s=[x for x in stats if x['task']==k]
        v=sum(x['valid']for x in s)
        f=sum(x['off']['flips']for x in s)
        u=sum(x['control']['flips']for x in s)
        rr=[sum(x[y]['rescueAfterChange'][1]for x in s)for y in ['paraphrase','same','other']]
        values.append((v,f,u,sum(x['exactChanged']for x in s),rr));labels.append(n+'  '+l)
for ax in [a,b]:
    ax.set_ylim(5.65,-.6);ax.set_yticks(range(6),labels if ax==a else ['']*6);ax.tick_params(length=0)
    ax.grid(axis='x',color='#e7ecf0');ax.set_axisbelow(True)
    for y in [1.5,3.5]:ax.axhline(y,color='#d8e0e7',lw=.85)
a.set_title('首选词元改变次数 / 合格回答数',loc='left',pad=20)
b.set_title('完整短答改变后，逐字恢复了几次？',loc='left',pad=20)
for y,(v,f,u,n,rr) in enumerate(values):
    for j,(num,c)in enumerate([(f,col),(u,gray)]):
        d=y+(-.16 if j==0 else .16)
        a.barh(d,num,height=.24,color=c);a.text(num+.33,d,f'{num}/{v}',va='center',fontsize=9,color=c)
    for j,(num,c)in enumerate(zip(rr,[col,'#3f64a4',alt])):
        d=y+(j-1)*.236;b.barh(d,num,height=.18,color=c)
        b.text(num+.31,d,f'{num}/{n}' if n else '无可判样本',va='center',fontsize=8.3,color=c)
for ax,v in [(a,max(max(x[1:3])for x in values)),(b,max(max(x[4])for x in values))]:
    ax.set_xlim(0,v*1.25+2);ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5,integer=True))
for ax,ls in [(a,[(col,'撤值群'),(gray,'等幅对照')]),(b,[(col,'同物改述'),('#3f64a4','同值异物'),(alt,'异值异物')])]:
    ax.legend(handles=[matplotlib.patches.Patch(color=c,label=l)for c,l in ls],loc='upper center',bbox_to_anchor=(.5,-.055),ncol=len(ls),frameon=False,fontsize=9.5)
fig.text(.035,.048,'判读范围    右图包括首选未变、后文改变的完整短答。逐字恢复可能仅恢复措辞。两端任一达到长度上限的对照不计入右图分母。',fontsize=9.7,color='#39556b')
fig.savefig(R/'results.png',dpi=140)
