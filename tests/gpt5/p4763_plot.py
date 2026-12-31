"""Raw effect with paired intervals, native activation heatmaps, downstream contrasts."""
from p4763_atlas import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4763')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','figure.dpi':120})
db={k:read(release/f'{k}.json')for k in MODELS}
rep=read(R/'conclusion.json')
names=['Qwen3   B34 · 3 单元','GLM-4   B33–39 · 32 单元','Llama 3.1   B30–31 · 32 单元']
fig=plt.figure(figsize=(13,8))
fig.text(.043,.938,'同一群神经元，在什么语境下会改变首选词？',fontsize=18,weight='bold')
fig.text(.043,.889,'P4763    /    关闭目标群相对关闭匹配群的额外损失（nat）    /    正数表示目标群更支持原首选，负数表示相对抑制',color='#48677d')
spec=fig.add_gridspec(2,3,left=.117,right=.963,top=.80,bottom=.186,hspace=.49,wspace=.25,height_ratios=[1.3,1])
for i,k in enumerate(MODELS):
    ax=fig.add_subplot(spec[0,i]);ax.axvline(0,color='#8399ac',lw=1)
    for n,t0 in enumerate(tasks):
        v,l,h=rep[k]['panels'][t0]['ci']['matched']
        ax.errorbar(v,6-n,xerr=[[v-l],[h-v]],fmt='o',color='#007a70'if l>0 else '#b94f2b'if h<0 else'#8796a3',capsize=4,lw=2)
    ax.set_title(names[i],loc='left',pad=10);ax.set_yticks(np.arange(7)[::-1],list(titles.values())if i==0 else ['']*7)
    ax.set_ylim(-.6,6.6);ax.axhline(3.5,color='#bfced8',lw=.8,ls='--')
    ax.tick_params(axis='x',labelsize=9)
ax=fig.add_subplot(spec[1,:])
s=np.load(R/'qwen'/'scores.npz');doc=read(R/'qwen.json')
for j,(i,label,c)in enumerate([(3278,'问典型颜色 · white','#006e68'),(3279,'问标签文字 · blue','#466ab0')]):
    ops=['clean','off','both','gate','up','restore','alt']
    vals=np.exp(s['lp'][i,[doc['arms'].index(a)for a in ops]])*100
    bar=ax.bar(np.arange(len(ops))+(j-.5)*.36,vals,.34,color=c,label=label)
    ax.bar_label(bar,fmt='%.1f',fontsize=9,padding=2)
ax.set_xticks(np.arange(7),['原样','关三单元','关上游','关后补 Gate','关后补 Up','关后补三单元','关后补匹配组'])
ax.set_ylim(0,62);ax.set_ylabel('各自原首选概率（%）');ax.legend(loc='upper right',ncol=2,frameon=False)
ax.set_title('同一条百合标签写着 blue，Qwen 怎样回答两个不同的问题？',loc='left',pad=10)
fig.text(.045,.087,'上图各面板横轴独立，线段为 95% 区间。前三行每行 640 个词，余下每行 80 个物体、按 20 个类别重采。灰点区间含零。',fontsize=10)
fig.text(.045,.042,'下图是留出后选出的实例。上游同时关 B29/H14、B32/H9、B31 与 B32 末位 MLP。两种问法的原首选词不同。',fontsize=10)
fig.savefig(R/'paths.png');plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(14,10),gridspec_kw={'width_ratios':[.85,1,1]})
fig.subplots_adjust(left=.09,right=.97,wspace=.45,top=.845,bottom=.19)
fig.text(.04,.945,'原生单元逐行追踪   /   语境改变时，写入的符号和强度怎样变化？',fontsize=18,weight='bold')
fig.text(.04,.903,'每格是对应留出条件的平均 z = SiLU(Gate) × Up。各模型按自身最大绝对值设色，保留原始单位。',fontsize=11)
for j,(k,ax) in enumerate(zip(MODELS,axs)):
    data=db[k];order=sorted(data['groups'][data['parent']['group']]['ids'],key=lambda l:int(l[1:l.index('/')]))
    m=np.array([[data['nodes'][v]['contexts'][t]['avg'] for t in tasks]for v in order])
    vmax=np.max(abs(m))
    im=ax.imshow(m,cmap='RdBu',vmin=-vmax,vmax=vmax,aspect='auto',interpolation='nearest')
    ax.set_yticks(range(len(order)),order,fontsize=8);ax.set_xticks(range(7),titles.values(),rotation=40,ha='right',fontsize=9)
    ax.set_title(names[j],loc='left',pad=12)
    if not j:
        for iy,ix in np.ndindex(m.shape):ax.text(ix,iy,f'{m[iy,ix]:.1f}',ha='center',va='center',fontsize=8,color='white' if abs(m[iy,ix])>vmax*.5 else'#1e2a3c')
    cb=fig.colorbar(im,cax=ax.inset_axes([0,-.155,1,.02]),orientation='horizontal')
fig.text(.04,.031,'红色代表负激活，蓝色代表正激活。组内各单元的 Down 列不同，不能按颜色判断促进或抑制。原值、上游激活和逐行反例可从功能卡回查。',fontsize=10)
fig.savefig(R/'units.png');plt.close(fig)
