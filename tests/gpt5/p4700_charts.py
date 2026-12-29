"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4700_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4700_fonts'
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
relays=[read(R/f'{tag}_relay.json') for tag in MODELS]
atlas=[read(R/f'{tag}_atlas.json') for tag in MODELS]
strength=[read(R/f'{tag}_strength.json')for tag in MODELS]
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

draw('selection','选中第一物体时，替换它的 V 有多大影响？','单位为十一色分数变化的平方和之比。分母为选中参照物时的变化。点为组汇总，线段为 95% 区间。',
  ['供体 1','供体 2','供体 3'],[[v['focus'][str(j)]['ratio']for j in (1,2,3)]for v in atlas],True,[blue,blue,blue])
draw('low','低领先翻转与第三色事件  |  每模型 1,776 条有向替换中按供体领先 ≤ 1 筛选','前三行是翻转前后都预测正确的次数。第三色检出只要求判断是否出现，未要求猜中色名。各模型事件分母不同。', 
    ['直接供体','绝对加性','供体加修正','第三色检出','第三色误报'],[[d['focal']['methods'][k]['low']['strict']for k in ('donor','add','joint')]+[d['focal']['methods']['joint']['low'][k]for k in ('thirdTP','thirdFP')]for d in fields],False,[gray,blue,green,green,rust])
draw('relay','换入另一目标的信息，能恢复多少自然变化？','单位为方向投影百分比，100 表示沿自然切换方向走了同样远，可能仍有偏离。问尾为末四位，缓存从 B14 开始替换。', 
   ['问尾 hs14','问尾 hs20','问尾 hs26','选择词 K/V','中间六位 K/V','七位联合 K/V'],[[np.array(d['effects'][k]['p'])*100 for k in ('state14','state20','state26','cue','relay','cache')]for d in relays],True,[blue,blue,blue,rust,green,purple])
draw('strength','目标为第一物体  |  个体修正幅度的预测误差','按每条有向边计算实际与预测修正向量长度之差的绝对值。旧样本中位数为事后增加的固定强基线。越小越好。',
   ['零修正','模型预报','旧样本中位数'],[[d['focal']['norm'],d['focal']['normMAE'],s['focal']['constantError']]for d,s in zip(fields,strength)],False,[gray,blue,green])
fig,ax=plt.subplots(1,2,figsize=(11,4.6))
fig.subplots_adjust(top=.78,bottom=.24,wspace=.35,left=.11,right=.96)
fig.text(.035,.89,'Qwen  ·  固定场景，改变指向  |  三个供体轮换',size=15,weight='bold')
fig.text(.035,.045,'色块显示最终赢家。每行是接收者，每列是供体。对角线为未替换的自然回答。仅替换第一物体名称的 V。',size=10)
pal=['#343c46','#3f70b0','#976646','#818b94','#358068','#f2a044','#f5b1c4','#8a63ad','#bf5043','#eff2f5','#f6d45b']
namescn=['黑','蓝','棕','灰','绿','橙','粉','紫','红','白','黄']
obj=['咖啡布丁','巧克力饼干','草莓蛋糕','香草派']
m=np.load(R/'qwen_matrix.npz')['observed'][0]
for a,f,t in zip(ax,[0,2],['指向第一物体','指向柠檬']):
    a.set_title(t,pad=7)
    a.set_xticks(range(4),obj);a.set_yticks(range(4),obj)
    a.set_xlim(-.5,3.5);a.set_ylim(3.5,-.5)
    a.tick_params(length=0,pad=6)
    for i in range(4):
        for j in range(4):
            k=m[f,i,j].argmax()
            a.add_patch(plt.Rectangle((j-.48,i-.48),.96,.96,color=pal[k],ec='none'))
            a.text(j,i,namescn[k],va='center',ha='center',color='#1b3242'if k in (5,6,9,10)else 'white',weight='bold')
    for sp in a.spines.values():sp.set_visible(False)
fig.savefig(R/'matrix.png',dpi=155)
plt.close(fig)
