"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4702_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4702_fonts'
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
        ax.set_xlim(a-.08*span,b+.42*span)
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
st=collection('stats')
allst=[v['all']for v in st]
pred=[v['all']for v in collection('forecast')]
geom=collection('geometry')
draw('paired','倒序并改问另一个物体时，配套能恢复多少变化？',
 '相对不干预的十一色平方误差降幅（%）。前三行目标为原顺序反指，末行目标为原顺序替换物名。线段为按组重抽 95% 区间。',
 ['只换物名 K/V','只换六处 V','两组配套','原序换名 · 配套'],
 pc([[s['turn']['transfer'][k]for k in ('name','six','pair')]+[s['other']['transfer']['pair']]for s in allst]),
 shades=[gray,blue,green,purple])
draw('order','倒序后，六处 V 传递的是所指物体还是提及序号？',
 '换物减同物，单位为自然换目标方向的投影百分点。正值更跟随所指物体，负值更跟随提及序号。两行一组。',
 ['左右 · 六处','左右 · 配套','大小 · 六处','大小 · 配套'],
 pc([[s[k][z]for k in ('0','1')for z in ('order','orderPaired')]for s in st]),shades=[blue,green,blue,green])
draw('distance','保持提及顺序拉开距离，以及固定距离改变顺序',
 '倒序换物减同物投影差的对比（百分点）。中间两格距离均为 14 词元。移动八词元说明句也改变了上下文。',
 ['先提及 · 距 14','先提及 · 距 22','后提及 · 距 6','后提及 · 距 14','同距 · 先减后'],
 pc([[s['effects']['2'][k]for k in ('nearFirst','farFirst','nearSecond','farSecond','equal')]for s in st]),
 shades=[green,blue,blue,green,purple])
draw('remaining','改问另一个物体后，原物名的差异还剩下多少？',
 '未选中 / 选中时的差异能量（%）。前四行用隐状态的换名差，末行用物名 V 干预的输出差。量纲不同，不能解释成沿途损失率。',
 ['hs8 · 六处','hs14 · 六处','hs14 · it','hs14 · 冒号','输出 · 物名 V'],
 pc([[v['8']['six']['remaining'],v['14']['six']['remaining'],v['14']['it']['remaining'],v['14']['last']['remaining'],p['energy']]for v,p in zip(geom,pred)]),
 shades=[gray,green,green,green,rust])
draw('forecast','留出 32 组新物名，能预报改问之后的作用吗？',
 '十一色作用向量恢复率 R（%）。负数表示不及预测零。这里允许知道原指向的实测作用，未使用改问后的测试输出。纯早期结果另报。',
 ['固定倍率','按条件倍率','词形与位置','hs8 联合','hs14 倍率','hs14 联合'],
 pc([[v[k]['R']for k in ('fixed','frame','surface','joint8','scale14','joint14')]for v in pred]),
 shades=[gray,gray,gray,blue,purple,green])
