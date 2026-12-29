"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4707_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4707_fonts'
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
                mid=hi=v[idx];val=f'{mid:.4f}' if key=='strict' else f'{mid:.2f}'
                ax.barh(pos,mid,height=.58,color=col)
            ax.text(hi+.03*span,pos,val,va='center',fontsize=10)
    fig.savefig(R/(key+'.png'),dpi=160)
    plt.close(fig)
def example():
    x=np.load(R/'q/endpoints.npz')
    opt=[colors.index(k)for k in ['green','brown','yellow']]
    labs=['原样','等幅随机','删除','按预测槽救援','等幅错槽','反向注入','六处全换']
    y=np.array([x[k][379,opt]for k in ['base','14noise','14drop','14rescue','14wrong','14flip','14whole']])
    m=y[:,0]-y[:,1:].mean(1)
    fig,axes=plt.subplots(1,2,figsize=(12,4.35),gridspec_kw={'width_ratios':[1.22,1]})
    fig.subplots_adjust(left=.13,right=.974,top=.74,bottom=.215,wspace=.18)
    fig.text(.034,.90,'把 quick 指向 fast 的黄瓜片，改变两维指向信号会怎样？',fontsize=15,weight='bold')
    x0=np.arange(7)[::-1]
    for j,c in enumerate([green,'#99552b','#c0951a']):
        axes[0].scatter(y[:,j],x0,c=c,s=41,zorder=5,marker=['o','D','^'][j])
    axes[0].set_title('绿 ●                 棕 ◆                 黄 ▲     ｜   候选色分数',pad=10)
    axes[0].set_xlim(7,17.4)
    axes[0].set_yticks(x0,labs)
    axes[1].set_title('绿减去棕、黄平均分  ｜  相对原样',pad=10)
    axes[1].axvline(0,color=gray,lw=1)
    axes[1].set_xlim(-2.04,.93)
    axes[1].set_yticks(x0,['']*7)
    for j,a in enumerate(m-m[0]):
        axes[1].barh(x0[j],a,color=[gray,gray,rust,green,purple,rust,blue][j],height=.5,zorder=3)
        axes[1].text(max(0,a)+.08,x0[j],f'{a:+.3f}',va='center')
    for ax in axes:
        ax.set_ylim(-.6,6.6);ax.tick_params(axis='y',length=0);ax.grid(axis='y',color='#e2eaef')
    fig.text(.035,.042,'Qwen3-14B   ·   第 379 题（零基）   ·   hs[14]   ·   原始分差 5.682。图示七种条件下，十一色赢家均为绿色。')
    fig.savefig(R/'case.png',dpi=155)
    plt.close(fig)
if __name__=='__main__':
    example()
    if len(sys.argv)>1:sys.exit(0)
    stats=[read(R/(tag+'_stats.json'))for tag in MODELS]
    def get(t,l,m):return t[str(l)][str(m!='binary')][m]
    seq=[(l,k)for k in ['binary','exact','near','null']for l in (8,14)]
    labels=[s+'   '+str(l)for s in ('双物原词','三物原词','三物近义','三物无匹配')for l in [8,14]]
    draw('decode','从六处提问状态识别所指位置的准确率（%）','每组先列 hs[8]，后列 hs[14]。双物机会水平 50%，三物 33.3%。线段为按 32 组重抽的 95% 区间。',labels,
        [[100*np.array(get(t,l,k)['decode']['score'])for l,k in seq]for t in stats],shades=[blue,green]*4)
    draw('effect','三物近义题中，删除、救援与反向注入怎样改变颜色优势？','单位为百分之一分。正值分别代表删除有损、救援胜删除或错槽、反向注入有损。短线为 95% 分组区间。',
        [s+'   '+str(l)for s in ['等幅随机减删除','救援减删除','救援减错槽','双倍随机减反向']for l in (8,14)],
        [[100*np.array(get(t,l,'near')['margin'][k])for k in ['net','recover','specific','reverse']for l in (8,14)]for t in stats],shades=[blue,green]*4)
    draw('predict','提前预测接收状态变化的减误率（%）','上四行以旧训练均值为基准。个体行按布局和指向扣除测试组均值，仅用于评估。横线为 95% 分组区间。',
        [s+'   '+str(l)for s in ['共同响应','接收差','个体接收差','增益差']for l in (0,14)],
        [[100*np.array(t['pred'][k]['R']['h'+str(l)])for k in ['common','receiver','receiver_individual','gainDelta']for l in (0,14)]for t in stats],shades=[gray,green]*4)
    detail=[read(R/(tag+'_specific.json'))for tag in MODELS]
    draw('transfer','三个物体的单问首选颜色各不相同时，有多少场景能三问全对？','原词、近义、无匹配各计 3 族条件。同组条件相关，三问独立前向。无匹配以预排假对应计分。单位为场景百分比。',
        [s+'  '+j for s in ['原词','近义','无匹配']for j in ['全对','全答同色']],
        [[100*v/d[k]['nDistinct']for k in ['exact','near','null'] for v in [d[k]['complete']['base'],d[k]['constant']]]for d in detail],False,[green,gray]*3)
    if not (R/'llama_null.json').exists():sys.exit(0)
    zz=[read(R/(tag+'_null.json'))for tag in MODELS]
    draw('strict','hs[14] 的指向分数严格归零后，颜色优势下降多少？','单位为分。主删除扣等幅高斯，严格删除扣等幅坐标打乱。全换另含其他信号，三者不能相加。',
        [s+'  '+j for s in ['双物原词','三物近义']for j in ['主删除','严格删除','六处全换']],
        [[v for k in ['binary','near'] for v in [get(t,14,k)['margin']['net'][0],z['14'][k]['zero']['net'][0],get(t,14,k)['margin']['control'][0]]]for t,z in zip(stats,zz)],False,[blue,green,gray]*2)
