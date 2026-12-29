"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4701_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4701_fonts'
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
        ax.set_xlim(a-.08*span,b+.36*span)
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
st=[v['all']for v in collection('stats')]
def pc(entries):return 100*np.asarray(entries)
draw('branches','同样的六个词元，哪条通路能带走原问题的指向？',
    '前三行是沿自然换目标方向的投影 p（%）。末两行是从中点恢复原输出的误差降幅（%），分母不同。线段为按 40 组重抽的 95% 区间。',
    ['只换 K','只换 V','同时换 K、V','从中点恢复 K','从中点恢复 V'],
    pc([[v['p'][k]for k in ['K','V','KV']]+[v['rescue'][k]for k in ('restoreK','restoreV')]for v in st]),shades=[rust,green,blue,rust,green])
draw('controls','只把六处 K、V 搬到原句，哪种变化最像换了目标？',
    '沿自然换目标方向的投影 p（%）。每两行一组，同一行在三模型间对照。颠倒顺序会一起改变物体到提问的距离。',
    ['换标签、换物','换标签、同物','倒序、换物','倒序、同物','换关系、换物','换关系、同物'],
    pc([[v['p'][k]for k in ('layout','role','ordinal','order','cross','relation')]for v in st]),shades=[green,gray]*3)
draw('gain','用两个供体估计倍率，能预测第三个供体的作用吗？',
    '十一色向量恢复率 R（%），以零变化预测为基线。短线段为 95% 区间。已知来源实测效应和两条目的端效应。',
    ['换标签、同物','倒序、同物','换关系、同物','只换目标'],
    pc([[v[k]['two']['R']for k in ('same','order','relation','focus')]for v in collection('gain')]),shades=[green,blue,purple,rust])
draw('roles','原模型自然换指向时，分数跟着什么走？',
    '探索分解 • 左右与大小关系分别计算后合并。四项占选择词切换总能量的比例（%）。跟随对象仍可利用词形，不能据此认定跨名身份。',
    ['所指对象','提及序号','选择词','顺序 × 选择词'],
    pc([[v['all'][k]for k in ('object','ordinal','cue','cueOrder')]for v in collection('roles')]),shades=[green,rust,blue,gray])
fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
fig.subplots_adjust(top=.75,bottom=.26,left=.065,right=.97,wspace=.13)
fig.text(.04,.90,'相同词元的隐状态何时开始区分布局与指向的组合？',weight='bold',fontsize=15)
for ax,name,v in zip(axes,names,collection('trace')):
    ax.set_title(name)
    for pref,col,label in [('six',green,'中间六处'),('last',purple,'末位冒号')]:
        layers=[int(k[len(pref):])for k in v if k.startswith(pref)and v[k]['total']]
        y=pc([v[pref+str(k)]['total'] for k in layers])
        ax.plot(layers,y[:,0],'.-',color=col,label=label,lw=2,ms=9)
        ax.fill_between(layers,y[:,1],y[:,2],color=col,alpha=.13)
    ax.set_xticks(layers)
    ax.set_ylim(0,100)
    ax.grid(axis='y',color='#e2eaef')
axes[0].legend(frameon=False)
fig.text(.04,.05,'横轴为块入口 hs 层号，纵轴为布局 × 选择词交互占四格变化的比例（%）。hs[0] 分母为零，未画。仅表示状态差异，不判定因果。')
fig.savefig(R/'trace.png',dpi=155)
plt.close(fig)
