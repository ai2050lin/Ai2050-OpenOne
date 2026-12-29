"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4703_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4703_fonts'
check_write(fontdir,2<<20)
os.environ['MPLCONFIGDIR']=str(fontdir)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':'#afbdc6','axes.labelcolor':'#354f64','xtick.color':'#314962',
    'ytick.color':'#314962','text.color':'#173148','axes.titleweight':'bold'})
green,blue,rust,gray,purple='#007a70','#386897','#bd5031','#728698','#69539c'
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
def draw(key,title,caption,labels,data,error=True,shades=None):
    fig,axs=plt.subplots(1,3,figsize=(13,4.4),sharex=True,sharey=True)
    fig.subplots_adjust(top=.76,left=.14,bottom=.24,wspace=.15,right=.985)
    fig.text(.035,.895,title,weight='bold',fontsize=15)
    fig.text(.035,.045,caption,fontsize=10)
    points=np.array(data)
    x=np.arange(len(labels))[::-1]
    a=min(0,points.min());b=max(0,points.max());span=max(b-a,1e-5)
    for ax,name,v in zip(axs,names,points):
        ax.set_title(name,pad=10)
        ax.set_yticks(x,labels)
        ax.tick_params(axis='y',length=0)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e2eaef')
        ax.axvline(0,color=gray,lw=.85)
        ax.set_xlim(a-.08*span,b+.39*span)
        ax.set_ylim(-.6,len(x)-.4)
        for idx,pos in enumerate(x):
            col=shades[idx] if shades else blue
            if error:
                mid,lo,hi=v[idx]
                ax.plot([lo,hi],[pos,pos],lw=2,color=col)
                ax.scatter([mid],[pos],s=34,color=col,zorder=3)
                val=f'{mid:+.1f}'
            else:
                mid=hi=v[idx];val=f'{mid:.0f}' if key in ('low','selection')else f'{mid:.2f}'
                ax.barh(pos,mid,height=.58,color=col)
            ax.text(hi+.03*span,pos,val,va='center',fontsize=10)
    fig.savefig(R/(key+'.png'),dpi=160)
    plt.close(fig)


def collection(s):return [read(R/f'{tag}_{s}.json')for tag in MODELS]
def pc(v):return 100*np.asarray(v)
s=[v['all']for v in collection('stats')]
on=[v['on']['effect']for v in s]
tr=collection('trace')
draw('routes','提问选中实验物时，哪条路能恢复自然换名的变化？',
 '十一色向量恢复率 R（%）。全部从原句的末四处状态出发。末行直接取自然换名后的六处 V，作为重生成的参照。线段为组重抽 95% 区间。',
 ['仅直接读取','仅六处转送','两条同时打开','直接 + 错组等幅','直接 + 自然六处'],
 pc([[v[k]['R'] for k in ('direct','indirect','joint','wrongJoint','naturalPair')]for v in on]),shades=[blue,purple,green,rust,gray])
draw('source','只让六处接收物名干预，哪些信息能传到输出？',
 '只经六处 V 转送，固定末四直接物名缓存。各行是对自然换名的十一色恢复率 R（%）。较晚起算时保留此前自然计算。',
 ['从 B0 换 K','从 B0 换 V','从 B0 换 K/V','从 B8 换 K/V','从 B14 换 K/V','等幅错组'],
 pc([[v[k]['R'] for k in ('key','value','indirect','late8','late14','wrong')]for v in on]),shades=[gray,blue,green,purple,purple,rust])
draw('suppress','改问另一个物体，原物名的变化还有多大作用？',
 '未选中 / 选中能量比（%）。首行在 B14 起的六处 V 上统计，其余为输出。固定增量两行只改变接收者。不同读数不能直接解释成信息损耗。',
 ['六处 V 写入','输出 · 直接','输出 · 六处','固定选中增量','固定旁物增量','输出 · 联合'],
 pc([[t['from0']['read']['ratio']]+[u['suppress'][k]for k in ('direct','indirect','fixedOn','fixedOff','joint')] for t,u in zip(tr,s)]),
 shades=[gray,blue,purple,green,green,rust])
fig,axes=plt.subplots(1,3,figsize=(13,4.25),sharey=True)
fig.subplots_adjust(left=.067,right=.98,bottom=.23,top=.78,wspace=.13)
fig.text(.035,.90,'只改六处能读到的物名，它们会重新写出多少自然换名的变化？',weight='bold',fontsize=15)
for name,ax,v in zip(names,axes,tr):
    ax.set_title(name)
    for k,c,txt in [('from0',green,'B0 起'),('from8',blue,'B8 起'),('from14',rust,'B14 起')]:
        z=v[k]['blocks'];x=[int(l)for l in z];y=pc([val['on']['recovery']for val in z.values()])
        ax.plot(x,y[:,0],lw=1.8,label=txt,color=c)
        ax.fill_between(x,y[:,1],y[:,2],color=c,alpha=.14)
    ax.axvline(14,ls=':',lw=1,color=gray)
    ax.axhline(0,lw=.8,color=gray)
    ax.set_xticks([0,8,14,20,26,max(x)])
    ax.grid(axis='y',alpha=.2)
axes[0].legend(frameon=False,fontsize=9,ncol=3)
fig.text(.035,.055,'横轴为块号，纵轴为该层六处 V 的恢复率（%）。所指为实验物。B14 起将这些 V 送至末四位置。各层自然变化的分母不同。')
fig.savefig(R/'layers.png',dpi=158)
plt.close(fig)
