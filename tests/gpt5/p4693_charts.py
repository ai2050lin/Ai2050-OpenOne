"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4693_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4693_fonts'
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
names=['Qwen3-14B','GLM-4-9B']
def panel(title,subtitle,h=5):
    f,axs=plt.subplots(1,2,figsize=(12,h))
    f.subplots_adjust(top=.727,bottom=.215,left=.082,right=.973,wspace=.265)
    f.text(.032,.904,title,fontsize=16,weight='bold')
    f.text(.032,.817,subtitle)
    for a,n in zip(axs,names):a.set_title(n,pad=12)
    return f,axs
def save(f,key,note):
    f.text(.032,.051,note,fontsize=9)
    f.savefig(B/(key+'.png'),dpi=145)
    plt.close(f)

def result(m,name):
    return read(B/f'{m}_{name}.json')
chinese=list('黑蓝棕灰绿橙粉紫红白黄')
from matplotlib.patches import Rectangle
palette=['#303c49','#417bb1','#88614d','#64748b','#157b64','#bd5a21','#ae4b78','#80529d','#b13d39','#fafafa','#ebc24b']
def matrix():
    f,axes=panel('同一物名内容，换一个接收者，赢家会怎样变？','横向选供体，纵向选接收者。每格显示十一色赢家与领先第二名的分差。细框对角线为原物自然回答。',6.6)
    for ax,m in zip(axes,models):
        case=result(m,'effects')['example']
        ax.set_xlim(0,4)
        ax.set_ylim(4,0)
        ax.set_xticks(np.arange(4)+.5,['苔藓','海洋','雪','土壤'])
        ax.set_yticks(np.arange(4)+.5,['苔藓','海洋','雪','土壤'])
        ax.tick_params(length=0)
        ax.set_title(names[models.index(m)],pad=9)
        it=iter(case['values']['dynamic'])
        for i in range(4):
            for j in range(4):
                y=np.array(case['natural'][i]if i==j else next(it))
                first=y.argmax()
                gap=y[first]-np.sort(y)[-2]
                ax.add_patch(Rectangle((j+.02,i+.02),.96,.96,facecolor=palette[first],edgecolor='#142b42'if i==j else '#e6ecef',linewidth=1.5))
                ax.text(j+.5,i+.5,f'{chinese[first]}  {gap:.2f}',ha='center',va='center',
                        color='#1c3143'if first in [9,10]else 'white',weight='bold')
        for spine in ax.spines.values():spine.set_visible(False)
    save(f,'map','首问样例。只换 B14–39 末四位置直接读取的物名 V，接收者的其他前缀保持原样。组内每个物体都轮流担任两种角色。')
matrix()
def chart(title,sub,key,xlabels,fn,colorset,foot,fmt='.1%'):
    f,axes=panel(title,sub,5.6)
    for ax,m in zip(axes,models):
        values=fn(m)
        ax.grid(axis='y',alpha=.17)
        ax.set_axisbelow(True)
        ax.set_xticks(np.arange(len(values)),xlabels)
        bars=ax.bar(np.arange(len(values)),values,color=colorset,width=.65)
        ax.bar_label(bars,labels=[format(v,fmt)for v in values],padding=4,fontsize=9)
        if fmt.endswith('%'):
            ax.set_ylim(0,1.05)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        else:ax.set_ylim(0,1.2*max(values))
    save(f,key,foot)
def controls(m):
    d=result(m,'effects')
    return [d[k]['behavior']['follow']/d[k]['behavior']['unequal']for k in ['dynamic','fixed','input','equal','other','near']]
chart('输入幅度和写入幅度分别配平后，颜色由谁决定？','首问中，供受体原赢家不同的配对有多少改选供体颜色？后五项用自然状态计算直接写入，再逐层加入问尾。','gain',
    ['动态替换','冻结写入','等幅 V','等幅写入','供体 QK','非物名'],controls,[green,blue,gray,purple,blue,rust],
    '后三项每层写入残差流的总范数相同。供体 QK 用同一 V 差，非物名对照把该差移到紧跟物名的位置。')
chart('四物组内，换供体与换接收者各解释多少变化？','按组内十一色中心化分数的平方和分解，两种主效应取两种加入顺序的平均。每组、每问等权。','structure',
    ['供体主效应','接收者主效应','两者交互余项'],lambda m:[v[0]for v in result(m,'effects')['full']['equalQuartet']],
    [green,blue,rust],'统计分解使用每组的 12 个有向配对。对角线不参加拟合。这些份额描述样本内变化，不能换算成知识存储比例。')
f,axes=panel('供体的首两名越接近，第三种颜色越容易胜出','横轴为供体自然分差，颜色取十一色内赢家。仅纳入供受体原赢家不同的配对。分箱在预测前确定。',5.7)
for ax,m in zip(axes,models):
    data=result(m,'score')
    items=[data[k]['behavior']for k in ['low','mid','high']]
    for i,(key,name,c) in enumerate([('follow','跟随供体',green),('third','第三色胜出',rust)]):
        bars=ax.bar(np.arange(3)+.34*(i-.5),[v[key]/v['unequal'] for v in items],width=.33,color=c,label=name)
        ax.bar_label(bars,labels=[f"{v[key]}/{v['unequal']}" for v in items],padding=3,fontsize=9)
    ax.set_xticks([0,1,2],['≤ 1','1 至 3（含 3）','> 3'])
    ax.legend(frameon=False,loc='upper left',ncol=2)
    ax.set_ylim(0,1.24)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
save(f,'weak','剩余比例为保留接收者原赢家。分箱用实测自然分差，只用于评分。一个供体在每种问法下对应三个接收者。')

chart('低领先供体下，提前说对翻转两端有多难？','分母为实际发生翻转的配对。最后一列用真实自然分数替换预报，保留预测的个体调制项。','prediction',
    ['直接套供体','差分核','联合预报','给真实自然分数'],lambda m:[result(m,'score')['low'][key]['strict']/result(m,'score')['low']['joint']['changes']for key in ['donor','difference','joint']]+[result(m,'limits')['low']['trueScores']['strict']/result(m,'score')['low']['joint']['changes']],[blue,gray,green,rust],
    '最后一列是事后诊断，前三列在运行 B14 之前已经封存。只报「会变色」不计为严格命中。')
f,axes=panel('苔藓读取土壤的物名 V，两个模型都选棕色，原因相同吗？','第二问，配对 2102。Qwen 的土壤原本选灰，GLM 的土壤原本已选棕。展示与判别相关的五种颜色。',6)
for ax,m in zip(axes,models):
    source=B/m[0]
    with np.load(source/'arms.npz') as z, np.load(source/'forecast.npz')as p:
        vals=np.array([z['base'][700],z['base'][703],z['dynamic'][2102],p['joint'][2102]])
    vals=vals-vals.mean(1,keepdims=True)
    for j,(idx,name,col)in enumerate([(4,'绿',green),(3,'灰',gray),(8,'红','#c93c57'),(2,'棕','#90522c'),(9,'白',blue)]):
        ax.bar(np.arange(4)+.158*(j-2),vals[:,idx],color=col,width=.15,label=name)
    ax.axhline(0,color='#a6acb3',lw=.8)
    ax.set_ylim(-2.4,7.65)
    ax.set_xticks(np.arange(4),['苔藓原分','土壤原分','换后实测','换前预报'])
    ax.legend(frameon=False,loc='upper center',ncol=5,fontsize=9)
save(f,'soil','纵轴为各色分数减去十一色平均分。Qwen 实测棕比红高 0.111，预报选白。GLM 实测和预报都选棕。此例为事后选取。')
chart('扣掉供体和接收者主效应，预报遗漏了多少？','事后按每个四物组、每种问法分解已封存的 ε。比较纯配对项在 55 个分差上的平均绝对幅度。','residual',
    ['实测配对项','预报配对项'],lambda m:[result(m,'residual')['nonadditive'][k][0] for k in ['real','pred']],
    [green,rust],'幅度以分数计。两模型的预测与实测方向余弦区间均跨零。预测幅度小仅是问题之一，单纯放大也没有方向保证。','.4f')
