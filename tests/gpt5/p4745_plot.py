"""Offline static scientific exhibits, no client integration."""
from p4745_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4745')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':130})
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
palette=['#087166','#B35427','#335393']
data=[read(R/f'{k}_metrics.json')for k in MODELS]
fig,ax=plt.subplots(2,2,figsize=(12.8,7.7))
fig.subplots_adjust(left=.074,right=.973,top=.84,bottom=.125,wspace=.23,hspace=.51)
fig.text(.048,.944,'跨名称方向优势在哪里形成，又在哪里消失？',weight='bold',fontsize=17)
fig.text(.048,.897,'每模型 491 组同色物体 · 正值表示真别名比同色错物更接近自身方向 · 以不同物体作参照',fontsize=10)
for a in ax.flat:
    a.axhline(0,color='#70859b',lw=.85)
    a.tick_params(length=0,pad=5,labelsize=9)
    a.grid(axis='y',alpha=.18)
for j,(k,v) in enumerate(zip(MODELS,data)):
    main=v['qual']['main'];c=palette[j];p=main['stages']
    ax[0,0].plot([0,1,2],[p['name'+str(u)][1]for u in [0,8,14]],color=c,marker=['o','s','^'][j],label=names[j])
    cut=read(R/f'{k}.json')['model']['blocks']-5
    ax[0,1].plot(range(15,cut+1),[p['write'+str(u)][1]for u in range(15,cut+1)],color=c,marker=['o','s','^'][j],ms=3)
    tests=v['tests']
    for i,key in enumerate(['input','output','angle']):
        t=tests[key];y=t['mean']
        ax[1,0].errorbar(i+(j-1)*.18,y,[[y-t['lo']],[t['hi']-y]],color=c,marker=['o','s','^'][j],capsize=4)
    b=main['branches']
    ax[1,1].bar(np.arange(3)+(j-1)*.23,[b[key]['rmsFromFinal']for key in ['stopAtt','stopMLP','stopBoth']],width=.211,color=c)
for a,title in zip(ax.flat,['A   物名词片均值的方向优势','B   末位相对 hs[14] 新增写入的方向优势','C   入口夹角配平后，真别名还有优势吗？','D   固定后五层分支写入，方向优势偏离多少？']):
    a.set_title(title,loc='left',pad=12,fontsize=11)
ax[0,0].set_xticks([0,1,2],['词嵌入','hs[8]','hs[14]'])
ax[0,0].set_ylabel('真、错余弦之差')
ax[0,1].set_xticks([15,18,21,24,27,30,33,35]);ax[0,1].set_xlabel('hs 层号（Llama 截至 27）')
ax[1,0].set_xticks([0,1,2],['深层入口','十一色读出','配平后读出'])
ax[1,0].set_ylabel('真、错余弦之差')
ax[1,1].set_xticks([0,1,2],['固定注意力','固定 MLP','同时固定'])
ax[1,1].set_ylabel('相对自由读取的均方根偏差')
fig.legend(*ax[0,0].get_legend_handles_labels(),ncol=3,loc='upper right',frameon=False,bbox_to_anchor=(.985,.985))
fig.text(.05,.035,'A 与 B 测量位置不同。C 为分层组自助 99.5833% 区间。D 固定自然响应为比较目标，分支效应包含后续补偿。方向优势不等于答对。',fontsize=10)
fig.savefig(R/'directions.png',dpi=140)
