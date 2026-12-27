"""Standalone figures. Material set estimates use paired interventions."""
from p4680_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4680_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.edgecolor':'#b0bec8','text.color':'#1d3445','axes.labelcolor':'#415361','ytick.color':'#415361','xtick.color':'#415361'})
palette=['#167d78','#b95621','#6c59a1','#3468a4','#657885','#bea039']
labels=['Qwen3-14B','GLM-4-9B']
stats=[read(B/f'{tag}_summary.json') for tag in models]
extras=[read(B/f'{tag}_mechanism.json') for tag in models]
def figure(title,sub):
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.8))
    fig.subplots_adjust(top=.745,bottom=.24,left=.08,right=.98,wspace=.23)
    fig.text(.048,.902,title,fontsize=16,weight='bold')
    fig.text(.048,.815,sub,fontsize=10)
    for ax,label in zip(axes,labels):ax.set_title(label)
    return fig,axes
def save(fig,name,note):
    fig.text(.048,.045,note,fontsize=9)
    fig.savefig(B/(name+'.png'),dpi=140)
    plt.close(fig)
def bars(ax,values,names,cols):
    a=np.array(values)
    pos=np.arange(len(values))
    ax.bar(pos,a[:,0],color=[palette[k] for k in cols],width=.67)
    ax.errorbar(pos,a[:,0],yerr=abs(a[:,1:].T-a[:,0]),fmt='none',color='#2d4052',capsize=3)
    ax.axhline(0,lw=.75,color='#495d71')
    ax.set_xticks(pos,names)
fig,axes=figure('固定接收状态，哪一部分能把答案切到另一种材料？','1,152 条异色问句  ·  正值表示目标色超过其余十色。每种方案都沿用当前问句的前文缓存。')
for j,ax in enumerate(axes):
    a=stats[j]['material']['effects']
    bars(ax,[a[k]['margin'] for k in ('base','A','R','joint','ut','sc','uc','order')],
       ['原问','共享\n方向','自身\n残差','两者\n联合','目标\n相同','原料\n相同','两者\n都换','同物\n换序'],[4,3,0,0,2,2,1,1])
    ax.set_ylabel('目标色领先量')
save(fig,'transfer','后四项均在共享方向上加入等幅供体残差。误差线为 24 组重抽 95% 区间。自身联合直接使用另一问的末位状态。')
fig,axes=figure('目标色升高和原色降低，可以分别测量','相对两种材料都换的供体，比较只保留目标材料或只保留原材料时的变化。各色分数先减去其余九色的平均值。')
for j,ax in enumerate(axes):
    q=read(B/f'{models[j]}_roles.json')
    bars(ax,[q[k][s] for k in ('ut','sc') for s in ('goal','source')],
         ['目标色\n保留目标','原色\n保留目标','目标色\n保留原料','原色\n保留原料'],[0,1,0,1])
    ax.set_ylabel('相对分数变化')
save(fig,'roles','分析为事后分解。绿色柱表示目标色分数变化，橙色柱表示原色分数变化。零线以下为受抑制。')
fig,axes=figure('换成同色的另一种材料，目标优势还剩多少？','624 条可配对异色问句  ·  保持供体的原材料不变，比较目标材料匹配与错配。异材料对照排除了两边材料词元重合。')
for j,ax in enumerate(axes):
    v=extras[j]['transfer']
    bars(ax,[v['identical'],v['different']],['同一种目标材料','同色不同目标材料'],[3,0])
    ax.set_ylabel('目标色领先量增益')
    for k,z in enumerate([v['identical'],v['different']]):
        ax.text(k,z[0]*.5,f"{z[0]:+.2f}",ha='center',va='center',color='white' if abs(z[0])>.4 else '#243443',weight='bold')
save(fig,'color','误差线为 12 个配对组重抽 95% 区间。编码修正后只重算补充干预。不同材料的语义和词形都发生变化。')
fig,axes=figure('能否提前预报赢家和最高第三色？','在 hs[28] 联合干预前分别封存预测。最高第三色从排除原色和目标色的九种颜色中选取。')
for j,ax in enumerate(axes):
    q=stats[j]['material']['predict']['joint']
    keys=['joint0','joint8','bag20','joint20']
    for h,(kind,label) in enumerate([('top','十一色赢家'),('third','最高第三色')]):
        data=100*np.array([q[k][kind] for k in keys])
        pos=np.arange(4)+.19*(2*h-1)
        ax.bar(pos,data[:,0],width=.35,label=label,color=palette[h])
        ax.errorbar(pos,data[:,0],yerr=abs(data[:,1:].T-data[:,0]),fmt='none',color='#243443',capsize=2)
    ax.set(ylim=(0,100),ylabel='正确率（%）')
    ax.set_xticks(range(4),['嵌入','hs[8]','hs[20]\n均值','hs[20]\n五组特征'])
    ax.legend(frameon=False,loc='upper left',ncol=2)
save(fig,'predict','统计全部异色行。第三色实际阻挡仅发生在目标色超过原色、仍输给其他候选时。分母和报警数见各模型明细。')
fig,axes=figure('同一个输入方向，为什么单元响应能反号？','Qwen3-14B  ·  B28 第 14250 号单元，固定雪外层与外层问题，仅换内芯。两题在末位加入相同向量 d。')
for ax,values,name in zip(axes,extras[0]['plus']['example'][:2],['烟灰内芯  ·  soot','草内芯  ·  grass']):
    i,g,u,g1,u1,dz=values
    terms=[(g1-g)*u,g*(u1-u),(g1-g)*(u1-u),dz]
    assert extras[0]['plus']['example_unit']==14250 and abs(sum(terms[:3])-dz)<.00001
    ax.set_title(name)
    ax.set_ylim(-5.2,5.7)
    ax.axhline(0,lw=.7,color='#495d71')
    rects=ax.bar(['门变化 × 原值','原门 × 值变化','两者交互','合计'],terms,width=.63,color=[palette[k] for k in [3,2,4,1 if dz<0 else 0]])
    ax.bar_label(rects,fmt='%+.3f',padding=3)
    ax.set_ylabel('乘积增量')
save(fig,'neuron','前三项相加得到末项。两项较大的变化互相抵消，合计方向随材料翻转。这里测量单元内部乘积，未直接测其单独对答案的作用。')
