"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4698_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4698_fonts'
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
fields=[read(R/f'{tag}_stats.json')for tag in MODELS]
details=[read(R/f'{tag}_detail.json')for tag in MODELS]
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
        ax.set_xlim(a-.08*span,b+.29*span)
        ax.set_ylim(-.6,len(x)-.4)
        for idx,pos in enumerate(x):
            col=shades[idx] if shades else blue
            if error:
                mid,lo,hi=v[idx]
                ax.plot([lo,hi],[pos,pos],lw=2,color=col)
                ax.scatter([mid],[pos],s=34,color=col,zorder=3)
                val=f'{mid:+.1f}'
            else:
                mid=hi=v[idx];val=f'{mid:.0f}' if key=='low'else f'{mid:.3f}'
                ax.barh(pos,mid,height=.58,color=col)
            ax.text(hi+.03*span,pos,val,va='center',fontsize=10)
    fig.savefig(R/(key+'.png'),dpi=160)
    plt.close(fig)
draw('factor','单独改变一种问法条件，较晚窗口的优势变化多少？','单位为百分点。点为 16 格配对平均差，线段为四物组重抽的 98.75% 区间。正数表示较晚窗口的相对表现上升。',
    ['换前缀','调换语序','冒号换成 is','距离加 2'],[[np.array(d['window']['factors'][k])*100 for k in ('1000','0100','0010','0001')]for d in fields])
draw('bridge','原题与末四位交换  |  较晚窗口减较早窗口','前两行比较原题。后两行配平位置、平均两个前缀，按接收端前文分组。线段为 95% 区间，正数表示较晚窗口更接近全开。',
    ['原题一','原题二','配平后，二减一','互换后，二减一'],[np.array([d['window']['rows'][i]['W']for i in (16,22)]+[d['window']['bridge'][k]for k in ('matched','swapped')])*100 for d in fields],True,[blue,blue,green,purple])
draw('low','供体领先不超过 1 分时，预测对了多少次？','前三行只计翻转前后两个赢家均正确。末两行看是否出现第三种颜色，检出不要求猜中颜色名称。每个模型的合格事件数不同。',
    ['直接用供体','绝对加性','供体加修正','第三色检出','第三色误报'],[[d['main']['models'][k]['low']['strict']for k in ('donor','add','joint')]+[d['main']['models']['joint']['low'][k]for k in ('thirdTP','thirdFP')]for d in fields],False,[gray,blue,green,green,rust])
draw('error','55 个分差的平均绝对误差  |  总误差与去问法均值误差','每模型 160 个新物名 × 16 种问法，先逐题计算 55 个分差。去均值只用于事后评分。读数越低越好。',
    ['总量 · 直接供体','总量 · 修正后','去均值 · 直接供体','去均值 · 修正后'],[[d['main']['models'][k][e]for e in ('mae','individual')for k in ('donor','joint')]for d in fields],False,[gray,green,gray,green])
arms=np.load(R/'q/arms.npz');pred=np.load(R/'q/blind.npz')
fig,ax=plt.subplots(figsize=(9.6,3.7))
fig.subplots_adjust(left=.075,right=.97,bottom=.24,top=.76)
fig.text(.05,.88,'亚麻靠垫读取皮围巾的 V   |   灰色减棕色的分差',fontsize=15,weight='bold')
fig.text(.05,.04,'Qwen3-14B  ·  第 17 行。实测修正量刚好让灰色超过棕色，预报的修正量不足。',fontsize=10)
ax.axhline(0,color=gray,lw=1,ls='--')
for points,col,lab,marker in [([arms['base'][16],arms['dynamic'][17]],green,'实测','o'),([pred['jointBase'][16],pred['joint'][17]],rust,'提前预报','s')]:
    y=[p[3]-p[2]for p in points]
    ax.plot([0,1],y,marker=marker,ms=7,color=col,lw=2,label=lab)
    for i,v in enumerate(y):ax.text(i+.03,v+(.15 if not i else 0),f'{v:+.3f}',color=col,va='center')
ax.set_xticks([0,1],['围巾的自然颜色','靠垫读取围巾后'])
ax.set_xlim(-.06,1.19);ax.set_ylim(-2.5,.55)
ax.legend(loc='upper left',ncol=2,frameon=False)
fig.savefig(R/'example.png',dpi=160)
plt.close(fig)
