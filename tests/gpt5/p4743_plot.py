"""Offline static scientific exhibits, no client integration."""
from p4743_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4743')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':130})
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
palette=['#087166','#B35427','#335393']
data=[read(R/f'{k}_metrics.json')for k in MODELS]
fig,axs=plt.subplots(2,2,figsize=(12.6,8.1))
fig.subplots_adjust(top=.845,left=.08,bottom=.12,right=.98,wspace=.20,hspace=.45)
fig.suptitle('P4743   同一跨名方向在不同读取条件下的作用',fontsize=16,y=.98,fontweight='bold')
for ax in axs.flat:
    ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
    ax.tick_params(labelsize=10)
for j,m in enumerate(data):
    ax=axs[0,0];a=m['details']['all']
    ax.bar(np.arange(5)+.25*(j-1),[100*a[k]for k in ['free_alias','free_reverse','free_third','ind','free_half']],width=.235,color=palette[j],label=names[j])
    ax.set_xticks(range(5),['真异名','反向','第三物','独立物对','真名半量'])
    ax=axs[0,1];x=np.arange(5)+.25*(j-1)
    ax.bar(x,[100*a[k]for k in ['free_alias','first_alias','last_alias','g_alias','u_alias']],color=palette[j],width=.235)
    ax.set_xticks(range(5),['自由','前二 Gate','后三 Gate','全部 Gate','全部 Up'])
    ax=axs[1,0]
    for ix,t in enumerate(['daily','plant']):
        pred=m['pred'][t]
        ax.plot([0,1,2,3],[pred[k]['auc'] for k in ['lex','hs0','hs8','hs14']],marker='os^'[j],color=palette[j],lw=2,ls='--' if ix else '-')
    ax.set_xticks(range(4),['词形类别','词嵌入','hs[8]','hs[14]'])
    ax=axs[1,1]
    q=[m['pred']['all'][k]for k in ['lex','hs0','hs8','hs14']]
    ax.bar(np.arange(4)+.25*(j-1),[100*(1-k['e']/q[0]['e'])for k in q[1:]]+[100*(1-q[-1]['cos']/q[0]['cos'])],width=.235,color=palette[j])
    ax.set_xticks(range(4),['能量 · 0','能量 · 8','能量 · 14','方向 · 14'])
for ix,(ax,title)in enumerate(zip(axs.flat,['同色供体 · 相对不补的色差减误率（%）','固定相同真异名方向 · 色差减误率（%）','获益判断 AUC · 实线日常，虚线植物','预测 MSE 相对词形类别基线的降低率（%）'])):
    ax.set_title(title,loc='left',fontsize=11,pad=12)
    ax.axhline(.5 if ix==2 else 0,color='#718190',lw=.8)
fig.legend(loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False)
fig.text(.07,.028,'每模型 368 组，每组四物双名双问。上排以自然输出为目标，负值代表误差增加。下左按组判别，下右按行计误差。',fontsize=10)
fig.savefig(R/'gain.png',dpi=145)
