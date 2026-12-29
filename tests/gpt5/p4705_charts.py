"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4705_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4705_fonts'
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
def pct(d):return 100*np.array(d)

def charts():
    allstats=collection('stats')
    diag=collection('detail')
    obs=[a['binary']['parts']for a in allstats]
    draw('gain','01   |   输入扰动等长时，哪个方向更能推动换指？',
        '十一色有符号投影 ×100。每模型 32 组、512 个方向，线段为组重抽 95% 区间。每层以物名和背景增量中的较小范数配平。',
        ['物名打分 S','背景内容 U','异物同格 W','随机方向 1','随机方向 2'],
        pct([[v[k]['projection']for k in 'SUWRT']for v in obs]),shades=[green,blue,rust,gray,gray])
    draw('match','02   |   变化有多大，方向有多准？',
        '前三行是响应长度相对换指目标的比值（%），后三行是十一色整体余弦 ×100。相近长度可以对应完全不同的颜色变化。',
        ['物名 · 长度','背景 · 长度','错物 · 长度','物名 · 方向','背景 · 方向','错物 · 方向'],
        pct([[v[k][j]for j in ['rms','cosine']for k in 'SUW']for v in obs]),shades=[green,blue,rust]*2)
    draw('cycle','03   |   三个物体，查询换一种说法还能选对吗？',
        '净命中为选中物体的单问首选命中率减另外两物的平均命中率（百分点）。排除三物单问全同组。X/Y/Z 仅为伪对应。',
        ['大小原词','大小近义提示','字母标签','无匹配提示'],
        pct([[v['cycle'][k]['behavior']for k in ('literal','meaning','letter','null')]for v in allstats]),
        shades=[blue,green,purple,gray])
    draw('route','04   |   循环移动物名 V，作用是否跟着问题指向走？',
        '比较正逆置换之差与正逆改指转送之差。横轴为总体余弦 ×100，零附近表示没有稳定对齐。主检另用未归一化内积。',
        ['大小原词','大小近义提示','字母标签','无匹配提示'],
        pct([[v['cycle'][k]['cosine']for k in ('literal','meaning','letter','null')]for v in allstats]),
        shades=[blue,green,purple,gray])
    draw('predict','05   |   提前预测有符号响应和增益，是否胜过模板？',
        '相对训练均值的误差改善（%）。负值表示误差增加。hs[8] 和 hs[14] 使用两种可见提示的早层特征，在测试新干预前封存。',
        ['响应 · 模板','响应 · hs[8]','响应 · hs[14]','增益 · 模板','增益 · hs[8]','增益 · hs[14]'],
        pct([[v['pred'][k]['scores'][m]for k in ['S','gS']for m in ['frame','h8','h14']]for v in allstats]),shades=[gray,blue,green]*2)
    draw('conditional','06   |   还缺哪类信息？给出已测响应后的诊断',
        '相对训练均值的误差改善（%）。各行借用测试物体的额外实测信息，只用来定位误差。最后一行还使用本格真实导数。',
        ['两物单问差','同物其他模板','本格真实换指差','本格最佳投影'],
        pct([[v['estimate'][k]for k in ['single','other','known','optimal']]for v in collection('cond')]),
        shades=[blue,purple,green,gray])

def case():
    z=np.load(R/'q/test.npz')
    i=183
    def contrast(k):return float(z[k][i,8]-z[k][i,0])
    fig,(ax,by)=plt.subplots(1,2,figsize=(13,4.5),gridspec_kw={'width_ratios':[1.2,1]})
    fig.subplots_adjust(top=.76,left=.082,right=.96,bottom=.27,wspace=.36)
    fig.text(.038,.89,'铁勺在右，李子切片在左    /    同样大小的干预，改变红黑分差的能力不同',weight='bold',fontsize=15)
    for k,tone,label in [('S',green,'物名打分'),('U',blue,'背景内容'),('W',rust,'异物同格')]:
        xs=[-.25,-.1,0,.1,.25] if k!='W'else [-.1,0,.1]
        ys=[contrast(k+('p' if x>0 else 'm')+('1' if abs(x)==.1 else '2'))-contrast('base')if x else 0 for x in xs]
        ax.plot(xs,ys,'o-',color=tone,label=label)
    ax.set_title('沿各方向正负微调六处 V')
    ax.legend(frameon=False);ax.axhline(0,color=gray,alpha=.5,lw=1)
    ax.set_xlabel('相对剂量');ax.set_ylabel('红减黑的分差变化');ax.grid(alpha=.15)
    pred=np.load(R/'q/pred.npz')
    values=[(contrast('Sp1')-contrast('Sm1'))/.2]+[pred[k][i,8]-pred[k][i,0]for k in ['frame','h8','h14']]
    by.barh([3,2,1,0],values,height=.62,color=[green,gray,blue,purple])
    by.set_yticks([3,2,1,0],['实测','模板','hs[8]','hs[14]'])
    by.set_xlim(-.8,2.1);by.set_title('物名方向的红黑分差斜率')
    by.axvline(0,color=gray,lw=.9)
    for j,v in enumerate(values):
        by.text(v+(.06 if v>0 else -.06),3-j,f'{v:+.3f}',ha='left'if v>0 else 'right',va='center')
    fig.text(.03,.045,'Qwen3-14B 测试索引 183。原问题指向铁勺。斜率用 ±0.10 的分差相减后除以 0.20。小幅扰动没有令首选从黑转红。')
    fig.savefig(R/'case.png',dpi=160);plt.close(fig)
if __name__=='__main__':
    case()
    if (R/'llama_cond.json').exists():charts()
