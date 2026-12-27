"""Standalone, local-only experiment figures. Same receiver paired in all cells."""
from p4683_atlas import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4683_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
teal='#137976';blue='#375f9d';gold='#b95722';grey='#607482';ink='#193347'
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.right':False,'axes.spines.top':False,
    'axes.edgecolor':'#b0bec8','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink})
labels=['Qwen3-14B','GLM-4-9B']
stats=[read(B/f'{tag}_summary.json') for tag in models]
def chart(title,desc,h=5):
    fig,axes=plt.subplots(1,2,figsize=(12,h))
    fig.subplots_adjust(top=.735,bottom=.23,left=.075,right=.975,wspace=.23)
    fig.text(.045,.9,title,fontsize=16,weight='bold')
    fig.text(.045,.816,desc,fontsize=10)
    for ax,label in zip(axes,labels):ax.set_title(label,fontsize=11)
    return fig,axes
def save(f,key,note):
    f.text(.045,.045,note,fontsize=9)
    f.savefig(B/(key+'.png'),dpi=130)
    plt.close(f)
def bars(ax,x,labs,colors):
    a=np.asarray(x)
    idx=np.arange(len(a))
    ax.bar(idx,a[:,0],width=.66,color=colors)
    ax.errorbar(idx,a[:,0],yerr=abs(a[:,1:].T-a[:,0]),color=ink,fmt='none',capsize=3)
    ax.set_xticks(idx,labs,fontsize=9)
    ax.axhline(0,color=ink,lw=.75)
    ax.set_ylabel('目标色领先量')
f,axes=chart('同一颗珠子换序，怎样让另一问的状态继续有效？','固定原问末位起点。目标色分数减最高其余色，正值表示目标色领先。每个模型 1,152 条异色问句。')
for ax,q in zip(axes,stats):
    bars(ax,[q['effects'][k]['m'] for k in ['J','order','shift','align','bodyK','bodyV','bodyKV','tailKV']],
        ['同序\n参照','换序\n直移','只校正\n均值','平移后\n反射','描述段\nK','描述段\nV','描述段\nK+V','问尾\nK+V'],[grey,gold,teal,blue,blue,blue,teal,grey])
save(f,'swap','右四项沿用换序直移的末位输入，每层只换指定的前文缓存。误差线为按 24 个材料组重抽的 95% 区间。两模型纵轴各自标定。')
f,axes=chart('同一输入方向在不同材料上的响应','每三行固定外层材料，内芯依次改变。展示新面板前 8 组第一问法、先外后内、问外层的全部 72 行。蓝绿为正，橙色为负。',6.2)
for tag,ax in zip(models,axes):
    d=B/tag[0]
    site=np.load(d/'site.npz')
    fit=np.load(B/f'{tag}_fit.npz')
    y=(site['plus1g']*site['plus1u']-site['g0']*site['u0'])[0:576:8,:64]/fit['scale'][0]
    cmap=LinearSegmentedColormap.from_list('v',[gold,'#f6f6f3',teal])
    im=ax.imshow(y,cmap=cmap,vmin=-2,vmax=2,aspect='auto')
    for j in range(9,72,9):ax.axhline(j-.5,color='#fefefe',lw=.8)
    ax.set_xticks(np.arange(0,64,10),fit['sel'][0,::10],fontsize=8)
    ax.set_xlabel('B28 原生单元编号（开发排序）')
    ax.set_yticks(np.arange(4,72,9),range(1,9));ax.set_ylabel('材料组')
cax=f.add_axes([.33,.113,.4,.017]);f.colorbar(im,cax=cax,orientation='horizontal',ticks=[-2,-1,0,1,2])
save(f,'map','单元乘积变化除以开发集的均方根。色阶截于 ±2，原值见 delta.npy。跨模型单元编号不对应。')
f,axes=chart('注意力、Gate 和 Up 的八种组合','B28 换序直移后，关掉的分支恢复到原问值。三位数字依次为注意力、Gate、Up。每个格子都保留末位输入变化。')
for ax,q in zip(axes,stats):
    bars(ax,[q['effects']['order'+format(k,'03b')]['m'] for k in range(8)],[format(k,'03b') for k in range(8)],
         [grey]*4+[blue]*3+[teal])
save(f,'gates','误差线为分组 95% 区间。000 仅余直接输入变化，111 为全部分支恢复。两者之差衡量本层新增计算对行为的净影响。')
f,axes=chart('从早期状态预测跨序移植结果','先封存十一色分数，再执行深层干预。左图为平均绝对误差，越小越好。右图从排除原色与目标色的九色中选择最强者。')
names=['嵌入\n角色','hs8\n角色','hs20\n均值','hs20\n五组','hs20\n位置','hs20\n角色']
for ax,kind,title in zip(axes,['mae','third'],['边界误差','最高第三色命中率（%）']):
    for j,q in enumerate(stats):
        xx=np.arange(6)+(j-.5)*.38
        a=np.array([q['forecasts'][key]['order'][kind] for key in ['role0','role8','mean20','plain20','position20','role20']])*(100 if kind=='third' else 1)
        ax.bar(xx,a[:,0],width=.34,color=[teal,blue][j],label=labels[j])
        ax.errorbar(xx,a[:,0],yerr=abs(a[:,1:].T-a[:,0]),capsize=2,color=ink,fmt='none')
    ax.set_xticks(range(6),names,fontsize=9);ax.set_title(title)
    ax.set_ylim(0,ax.get_ylim()[1]*1.23)
    ax.legend(frameon=False,ncol=2,loc='upper left',fontsize=9)
save(f,'forecast','角色特征使用已知题面位置。误差线为按组重抽的 95% 区间。能猜中最高第三色与能判断第三色会否挡住目标是两个问题。')
f,axes=chart('从词嵌入到末层，问法差分在哪些层对语序敏感？','同珠内芯问减外层问，比较两种陈述顺序下末位差分的平均余弦。两问末位原始词元相同，hs[0] 差为零，不定义余弦。')
for tag,ax in zip(models,axes):
    for name,label,c in [('legacy','P4680 旧材料',grey),('new','本轮新材料',teal)]:
        hs=read(B/f'{tag}_{name}.json')['hs']
        ax.plot(range(1,41),[x[4] for x in hs[1:]],color=c,lw=2,label=label)
    ax.axvline(28,color=gold,ls='--',lw=1)
    ax.set(xlim=(1,40),ylim=(-.35,1.05),xlabel='末位 hs 层号',ylabel='跨序余弦')
    ax.legend(loc='lower left',ncol=2,fontsize=8,frameon=False)
save(f,'depth','全材料描述性统计。竖线为干预入口 hs[28]。余弦表示几何对齐程度，无法单独证明模型因果使用。')
