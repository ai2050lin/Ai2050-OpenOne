"""Static scientific figure of the two prespecified comparisons."""
from p4784_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4784')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})

g=read(R/'conclusion.json')['groups']
fig,ax=plt.subplots(1,2,figsize=(11.8,4.85),dpi=145)
fig.subplots_adjust(left=.113,right=.966,bottom=.218,top=.749,wspace=.45)
fig.text(.032,.905,'单引文与双引文下，撤除或替换区域写入的影响',size=16,weight='bold')
fig.text(.033,.827,'Llama-3.1-8B   /   P4784     ·     正值表示正确答案相对另一候选的优势减小     ·     框架等权，线段为 95% 重采样区间',size=10,color='#425e78')
for a,kind,title in zip(ax,['word','code'],['直接输出主题词','按映射输出答码']):
    n=g[kind+'_all_double']['frames']
    a.set_title(f'{title}   ·   {n} 个引文框架',loc='left',pad=10)
    tests=['off8','opposite8','off24','off27','offPair']+(['swapPair','samePair']if kind=='code'else [])
    names=['撤 H8 提问','反指 V','撤 H24 示范','撤 H27 示范','撤双头示范']+(['反码表','反码表换人']if kind=='code'else [])
    a.set_yticks(np.arange(len(tests)),names)
    a.set_ylim(len(tests)-.55,-.55)
    a.grid(axis='x',alpha=.19);a.axvline(0,color='#889eae',lw=1)
    a.tick_params(length=0,pad=6)
    for k,c,shape,d,lbl in [('single','#28788a','o',-.14,'单引文'),('double','#b04b26','D',.14,'双引文')]:
        q=g[kind+'_all_'+k]['scores']
        x,lo,hi=-np.array([q[t]['change'] for t in tests]).T
        a.errorbar(x,np.arange(len(x))+d,xerr=[x-hi,lo-x],fmt=shape,color=c,ms=4.6,capsize=2,label=lbl)
    a.set_xlabel('正确词与对手的分差损失（logit）',labelpad=6)
ax[0].legend(loc='lower right',frameon=False,fontsize=9)
fig.text(.035,.041,'仅纳入基线全对且通过分层校准的组。反码表换人保持目标输出相同。两面板入选框架不同，跨任务比较另见 matched.csv。',size=9,color='#425e78')
fig.savefig(R/'paths.png')
