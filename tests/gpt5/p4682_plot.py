"""Static scientific figures from the family-level tables. Never calls a model."""
from p4682_panel import *
import os
folder=ROOT/'tests/gpt5_temp/p4682_fonts'
check_write(folder,2**20)
os.environ['MPLCONFIGDIR']=str(folder)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.right':False,'axes.spines.top':False,
    'axes.edgecolor':'#b0bec8','text.color':'#1d3445','axes.labelcolor':'#415361','ytick.color':'#415361','xtick.color':'#415361'})
green,blue,red,gray,purple='#007c72','#376997','#b84d24','#70818e','#725795'
labels=['Qwen3-14B','GLM-4-9B']
summ=[read(B/f'{tag}_summary.json') for tag in models]
atlas=[read(B/f'{tag}_atlas.json') for tag in models]

def figpair(header,sub,h=5.0):
    f,axes=plt.subplots(1,2,figsize=(11.8,h))
    f.subplots_adjust(top=.715,bottom=.23,left=.078,right=.98,wspace=.25)
    f.text(.042,.90,header,fontsize=16,weight='bold')
    f.text(.042,.805,sub)
    for ax,name in zip(axes,labels):ax.set_title(name,weight='bold')
    return f,axes
def save(fig,name,note):
    fig.text(.042,.044,note,fontsize=9)
    fig.savefig(B/(name+'.png'),dpi=140)
    plt.close(fig)
def bar(ax,arr,names,colors):
    x=np.arange(len(arr))
    a=np.array(arr)
    ax.axhline(0,c=gray,lw=.7)
    ax.bar(x,a[:,0],color=colors,width=.7)
    ax.errorbar(x,a[:,0],yerr=abs(a[:,1:].T-a[:,0]),fmt='none',ecolor='#29384a',capsize=3)
    ax.set_xticks(x,names)
f,axs=figpair('互换外层与内芯材料后，模型读到了哪一条信息？','固定原问题，从 B8 起只替换材料记录段的键或值。B28 起保留末位，沿用原问的前文缓存。')
for ax,r in zip(axs,summ):
    bar(ax,[r['scores'][k]['margin'] for k in ['base','K','V','early','middle','bridge','free']],
        ['原问','仅 K','仅 V','仅前段\n8–19','仅后段\n20–27','两段\n8–27','自然\n互换'],[gray,blue,blue,purple,purple,green,red])
    ax.set_ylabel('目标色领先量（logit）')
save(f,'bridge','正值表示目标色领先其余十色。误差线为 32 对材料整组重抽的逐项 95% 区间，512 条异色问句。自然互换另行完整前向。')

f,axs=figpair('同样的材料词，末位状态何时开始随问题分化？','每对材料交叉改变部位分配、陈述顺序和所问部位，将最终提问位置对材料互换的响应分成四部分。')
for j,(ax,r) in enumerate(zip(axs,atlas)):
    v=np.array([p['fraction'] or [np.nan]*4 for p in r['different']['layers']])
    ax.stackplot(np.arange(1,41),*v[1:].T,colors=[gray,blue,green,red])
    ax.set(ylim=(0,1),xlim=(1,40),xticks=[1,8,14,20,28,36,40],xlabel='已执行的层数')
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    for n in [8,20,28,36]:ax.axvline(n,c='white',lw=.8,ls='--',alpha=.9)
    if j==0:ax.set_ylabel('分配变化的平方范数占比')
from matplotlib.patches import Patch
f.legend([Patch(facecolor=c) for c in (gray,blue,green,red)],['分配主效应','分配 × 语序','分配 × 问题部位','三者交互'],loc='lower center',bbox_to_anchor=(.5,.071),ncol=4,frameon=False)
save(f,'atlas','hs[0] 末位均为同一标点，差分为零，故从 hs[1] 开始。能量占比仅描述状态结构，未衡量单条因果贡献。')

f,axs=figpair('深层功能群能保留多少材料互换的效果？','B28–35 各取 128 个末位 MLP 单元。切断时恢复原题乘积，仅留时恢复其他单元。蓝色为同层活跃对照。')
for ax,r in zip(axs,summ):
    bar(ax,[r['scores'][k]['margin'] for k in ['bridge','cut','ctrl','none','keep','ctrlkeep']],
        ['主路径','切断\n候选','切断\n对照','全部\n恢复原题','仅留\n候选','仅留\n对照'],[green,red,blue,gray,green,blue])
    ax.set_ylabel('目标色领先量（logit）')
save(f,'group','所有分支仍计算注意力并保留残差直通。误差线为按材料对重抽的逐项 95% 区间。自然问句全词表 KL 另行检验。')
f,axs=figpair('从问题前半程能提前预测什么？','五组特征把两种材料按所问部位排列，均值基线只看材料记录与问尾的平均状态。')
for j,(ax,r) in enumerate(zip(axs,summ)):
    p=r['prediction']
    for name,c,marker in [('role',green,'o'),('order',blue,'^'),('bag',red,'s'),('shuffle',gray,'x')]:
        v=np.array([p[name+str(k)]['third'] for k in [0,8,20]])
        ax.plot(np.arange(3),v[:,0],color=c,marker=marker,linewidth=1.8)
    ax.set(xlim=(-.12,2.12),xticks=[0,1,2],xticklabels=['词嵌入','hs[8]','hs[20]'])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=1))
    ax.set_ylabel('最高第三色命中率')
    ax.grid(axis='y',alpha=.17)
f.legend(axs[0].lines,['按角色','按顺序','两均值','扰乱角色'],loc='lower center',bbox_to_anchor=(.5,.082),ncol=4,frameon=False)
save(f,'forecast','同一批未见材料和问法，第三色从原色、目标色以外的九个候选中选择。这里只报告预报命中，区间及其他终点见明细。')
f,axs=figpair('前面读过材料，后面还要再读一次吗？','留出 512 条异色问句。前段为 B8–27 传入末位，晚段为 B28–39 从材料记录重读。所有分支保持原问的提问缓存。')
for ax,tag in zip(axs,models):
    q=read(B/f'{tag}_late.json')['branches']
    keys=['base','bridge','late','both','cut','ctrl','keep','ctrlkeep']
    a=[[v*100 for v in q[k]['rate']] for k in keys]
    bar(ax,a,['原问','仅\n前段','仅\n晚段','两段\n联合','切断\n候选','切断\n对照','仅留\n候选','仅留\n对照'],
            [gray,blue,purple,green,red,gray,green,gray])
    ax.set_ylim(-1,118)
    for j,v in enumerate(a):
        ax.text(j,v[2]+2.4,'%.0f'%v[0],ha='center',fontsize=9)
    ax.set_ylabel('目标色胜率（%）')
save(f,'late','后四项在两段联合读取下控制 B28–35 的末位 MLP 乘积增量。柱顶为百分比，误差线为按材料对重抽的逐项 95% 区间。')
