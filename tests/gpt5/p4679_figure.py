"""Local static scientific plots; no client dependencies."""
from p4679_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4679_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.edgecolor':'#b0bec8','text.color':'#1d3445','axes.labelcolor':'#415361','ytick.color':'#415361','xtick.color':'#415361'})
pal=['#12797b','#b95720','#6c59a1','#3468a4','#657885']
labels=['Qwen3-14B','GLM-4-9B']
def frame(title,sub):
    fig,axes=plt.subplots(2,2,figsize=(11,7.2))
    fig.subplots_adjust(top=.83,bottom=.125,left=.095,right=.97,hspace=.49,wspace=.22)
    fig.text(.052,.927,title,fontsize=17,weight='bold')
    fig.text(.052,.875,sub,fontsize=10)
    return fig,axes
def save(fig,name,note):
    fig.text(.052,.03,note,fontsize=9)
    fig.savefig(B/(name+'.png'),dpi=144)
    plt.close(fig)
fig,axes=frame('何时读出提问角色，何时增加操作强度？','新物体组  ·  48 个物体，各有英中两名。上排为开发集阈值单题判断，下排为固定部位顺序后两问的投影差。')
frames=['verb','ordinal']
texts=['前置动词','后置序号']
for j,tag in enumerate(models):
    raw=np.load(B/f'{tag}_trace.npz')
    t=raw['projection'][:,:768]
    for h,ax in enumerate(axes[:,j]):
        for (l,r,c) in [(14,20,pal[3]),(24,28,pal[1])]:ax.axvspan(l,r,color=c,alpha=.1)
        ax.set_xlim(8,34)
        ax.set_xticks([8,12,14,16,18,20,24,26,28,32,34])
        ax.axhline(50 if not h else 0,color='#62778c',lw=.75,ls=':')
        ax.set(title=labels[j] if not h else '',ylabel='内外方向正确率（%）' if not h else '内问减外问（d 单位）',xlabel='状态层 hs')
        if not h:ax.set_ylim(0,104)
    for k in range(2):
        p=t.reshape(41,-1,8)[:,:,k*4:k*4+4]
        hit=((p-raw['threshold'][:,None,None])*np.array([-1,1,-1,1])>0).mean((1,2))*100
        amp=(p[:,:,1::2]-p[:,:,::2]).mean((1,2))
        for ax,v in zip(axes[:,j],[hit,amp]):
            ax.plot(v,color=pal[k],label=texts[k],lw=2)
    axes[0,j].legend(frameon=False,loc='lower right',ncol=2)
save(fig,'roles','蓝带为 B14–19，橙带为 B24–27。共享方向 d 来自 P4677 开发集。单题读出受阈值漂移影响，配对投影差不需要阈值。')

fig,axes=frame('抹平句末的分支差异，哪一步影响颜色竞争？','只统计新物体中的异色问句  ·  D 越大，越倾向按要求区分内外。误差线按 24 组中的有效组重抽，表示逐项 95% 区间。')
for j,tag in enumerate(models):
    result=read(B/f'{tag}_metrics.json')
    for k,ax in enumerate(axes[:,j]):
        vals=result['real_'+frames[k]]['D']
        arr=np.array([vals[v] for v in ['natural','E000','Esave','Erandom','L000','Lsave','Lrandom','both']])
        xx=np.arange(len(arr))
        ax.axhline(0,lw=.7,color='#737f89')
        ax.bar(xx,arr[:,0],color=[pal[v] for v in [3,1,0,4,1,0,4,2]],width=.71)
        ax.errorbar(xx,arr[:,0],yerr=abs(arr[:,1:].T-arr[:,0]),fmt='none',color='#2d4052',capsize=3)
        ax.set_xticks(xx,['自然','早段\n钳制','早段\n补 d','早段\n随机','晚段\n钳制','晚段\n补 d','晚段\n随机','两段\n钳制'])
        ax.set_title(labels[j]+'   /   '+texts[k])
        ax.set_ylabel('D（分差）')
save(fig,'causal','早段 B14–19，晚段 B24–27。钳制只消去每层当前分支差异，残差照常传递。补回剂量取自实测损失，仅用于因果诊断。')

fig,axes=frame('同样多的切换，哪种方案连带损伤更少？','曲线为整体策略，不按测试题挑选剂量。圆点为实测，菱形为等切换率的混合期望。只在原本答对的行内计算。')
for j,tag in enumerate(models):
    result=read(B/f'{tag}_metrics.json')
    for k,ax in enumerate(axes[:,j]):
        r=result[('real','material')[k]+'_both']['dose']
        for i,name in enumerate(['fixed','adaptive']):
            a=r[name]
            ax.plot(np.array(a['success'])*100/r['N'],np.array(a['damage'])*100/r['S'],'o-',color=pal[i],label=['固定幅度','预测幅度'][i],ms=5)
            if 'equal' in r:ax.scatter([r['equal']*100],[a['matched'][0]*100],color=pal[i],marker='D',s=68,edgecolor='white',zorder=4)
        if 'equal' in r:ax.axvline(r['equal']*100,lw=1,color=pal[4],ls=':')
        ax.set(title=labels[j]+'   /   '+['日常物体','材料组合'][k]+f"（异色 {r['N']}，同色 {r['S']}）",xlabel='异色切换成功率（%）',ylabel='同色损伤率（%）')
        ax.legend(frameon=False,loc='upper left')
save(fig,'protect','两策略均由 hs[20] 预报切换符号。各面板单独匹配，不外推到更高成功率。行数含同一物体的多问法，不能作为独立样本数。')

fig,axes=frame('为什么只调剂量仍会失败？','日常物体  ·  上排从单题 hs[20] 提前预测。下排使用正负两侧全部实测结果，给出单一方向在九个剂量档上的事后上限。')
for j,tag in enumerate(models):
    m=read(B/f'{tag}_metrics.json')['real_both']
    e=read(B/f'{tag}_extra.json')['real_all']
    v=read(B/f'{tag}_limits.json')['real_all']
    ax=axes[0,j]
    vals=[e['coefR'][0],v['coefCentered'][0],m['pred']['joint20']['indiv'][0],m['pred']['bag20']['indiv'][0]]
    ax.bar(range(4),vals,color=[pal[3],pal[1],pal[0],pal[4]],width=.65)
    ax.axhline(0,lw=.6,color=pal[4])
    for i,y in enumerate(vals):ax.text(i,y+(.04 if y>0 else -.11),f'{y:.3f}',ha='center')
    ax.set_xticks(range(4),['操作量\n总变化','操作量\n去共同项','十一色个体\n五位置特征','十一色个体\n均值特征'])
    ax.set(title=labels[j],ylabel='相对零预测的误差降幅 R',ylim=(-.55,1.1))
    ax=axes[1,j]
    counts=[v['either'],v['onlyTwoColor'],v['neverEvenTwo']]
    ax.barh([2,1,0],np.array(counts)*100/v['count'],height=.56,color=[pal[0],pal[1],pal[4]])
    ax.set_yticks([2,1,0],['曾赢十一色','只赢原颜色','未赢原颜色'])
    ax.set(xlim=(0,80),xlabel='占原答对异色行的比例（%）')
    for i,c in enumerate(counts):ax.text(c*100/v['count']+1,2-i,f"{c}/{v['count']}",va='center')
save(fig,'limits','操作量是反问与原问在 hs[28] 沿 d 的投影差。去共同项减掉同框同语种的平均变化，仅用于诊断。下排各行互斥。')
