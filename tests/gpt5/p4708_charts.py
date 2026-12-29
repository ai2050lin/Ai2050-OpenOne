"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4708_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4708_fonts'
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
def draw(key,title,caption,labels,data,error=True,shades=None,digits=2):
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
        ax.set_xlim(a-.08*span,b+.44*span)
        ax.set_ylim(-.6,len(x)-.4)
        for idx,pos in enumerate(x):
            col=shades[idx] if shades else blue
            if error:
                mid,lo,hi=v[idx]
                ax.plot([lo,hi],[pos,pos],lw=2,color=col)
                ax.scatter([mid],[pos],s=34,color=col,zorder=3)
                val=f'{mid:+.{digits}f}'
            else:
                mid=hi=v[idx];val=f'{mid:.0f}' if key=='third' else f'{mid:.2f}'
                ax.barh(pos,mid,height=.58,color=col)
            ax.text(hi+.03*span,pos,val,va='center',fontsize=10)
    fig.savefig(R/(key+'.png'),dpi=160)
    plt.close(fig)
def sample():
    data=np.load(R/'q/endpoints.npz')
    fig,ax=plt.subplots(figsize=(10,4.75))
    fig.subplots_adjust(top=.74,bottom=.21,left=.20,right=.945)
    fig.text(.04,.899,'枫叶还是牛油果皮？换入六处状态后，重读提示词改变了答案',fontsize=15,weight='bold')
    fig.text(.041,.79,'牛油果皮的绿色占优',color=green,weight='bold')
    fig.text(.805,.79,'枫叶的红色占优',color=rust,weight='bold')
    for i,c in enumerate('obckvm'):
        def pair(a):
            v=data['14'+c+a][4]
            return float(v[8]-v[4])
        start=pair('0');end=pair('F')
        col=green if end<0 else rust
        ax.plot([start,end],[5-i]*2,color=gray,lw=1.7)
        ax.scatter(start,5-i,s=55,facecolor='white',edgecolor=gray,linewidth=1.6,zorder=3)
        ax.scatter(end,5-i,c=col,s=50,zorder=4)
        ax.text(end+(.24 if end>0 else -.24),5-i,f'{end:+.2f}',ha='left' if end>0 else 'right',va='center',color=col,weight='bold')
    ax.set_yticks(range(6),['K、V 同时取均值','只对 V 取均值','只对 K 取均值','遮相邻 the','遮提示 small','正常重读'][0:])
    ax.axvline(0,color=blue,lw=1)
    ax.set_xlim(-6.6,3.7);ax.set_ylim(-.6,5.6);ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e2eaef')
    fig.text(.04,.053,'Qwen3-14B   ·   hs[14]   ·   第 4 题（零基）     ○  原状态      ●  换入 large 对应的六处状态      横轴为红减绿分差')
    fig.savefig(R/'case.png',dpi=165)
    plt.close(fig)
def makeplots():
    tables=[read(R/f'{t}_causal.json')for t in MODELS]
    pred=[read(R/f'{t}_predicted.json')for t in MODELS]
    ex=[read(R/f'{t}_extra.json')for t in MODELS]
    pairs=[read(R/f'{t}_paircheck.json')for t in MODELS]
    draw('route','双物题与三物近义题对重读提示词的依赖',
        'hs[14]，各条件相对正常读取的整换效应增量。正值表示整换更能削弱原颜色，横线为 95% 分组区间。',
        [s+'  '+v for s in ['双物','三物']for v in ['遮提示','平均 K','平均 V','平均 KV']],
        [[d[m][c]['gain']for m in ['binary','near']for c in 'bkvm']for d in pairs],shades=[blue,purple,green,gray]*2)
    palette=[purple,green,gray,blue]*2
    draw('split','真实换指时，可读方向和余项各改变多少颜色分差？',
        '三物近义题中的原指颜色减新指颜色。正数表示原指优势下降。联合变化 = 可读方向 + 余项 + 交互。横线为按物体组重抽的 95% 区间。',
        [s+'   '+l for l in ['8','14']for s in ['可读方向','正交余项','交互','联合']],
        [[d['near'][l]['all']['o'][k]for l in ['8','14']for k in ['P','R','I','F']]for d in tables],shades=palette,digits=3)
    draw('cue','阻断指向词重读，是否放大换指作用？',
        'hs[14] 三物近义题。比较各自基线上的整换损失。正数表示整换作用更强。K 或 V 取同前文三个指向的均值。单位为分。',
        ['遮提示 − 正常','遮相邻 − 正常','遮提示 − 遮相邻','平均 K − 正常','平均 V − 正常','平均 KV − 正常'],
        [[d['near']['14']['all']['delta']['F'][k]for k in ['b-o','c-o','b-c','k-o','v-o','m-o']]for d in tables],
        shades=[blue,gray,green,purple,purple,green],digits=3)
    draw('reuse','可读投影的位移能量与输出贡献（%）',
        'hs[14]。能量按接收者的逐词长度配平。输出贡献将交互各分一半，再沿整换的十一色响应投影，可以为负。两项分母不同。',
        ['双物位移能量','双物输出贡献','三物位移能量','三物输出贡献'],
        [[100*np.asarray(v)for k in ['binary','near']for v in [d[k]['14']['energy'],x[k]['14']['Pshapley']]]for d,x in zip(tables,ex)],
        shades=[blue,purple]*2)
    draw('gain','双物新问法的提前预测减误率（%）',
        '只用提示及六处状态。基准为旧训练均值。个体增益差在评分时按布局与指向去均值。横线为 95% 分组区间。',
        [s+'  '+l for s in ['共同响应','接收差','增益差','个体增益差']for l in ['0','14']],
        [[100*np.array(d[k]['R']['ctx'+l]) for k in ['common','receiver','gainDelta','gainDelta_ind'] for l in ['0','14']]for d in pred],
        shades=[gray,green]*4,digits=1)
    draw('third','三物近义题的第三色越界预报（题数）',
        '若整换后赢家落在原始前两名之外，记作越界。每模型 288 题。预测使用 hs[14] 提问状态，同时预测自然前二和新赢家。',
        ['实际越界','检出','其中颜色也正确','漏报','误报'],
        [[d['tri']['main']['all']['ctx14']['positive'][0]]+[d['tri']['main']['all']['ctx14'][k]for k in ['tp','idCorrect','fn','fp']]for d in pred],
        False,[blue,green,purple,rust,gray])
if __name__=='__main__':
    sample()
    if len(sys.argv)==1:makeplots()
