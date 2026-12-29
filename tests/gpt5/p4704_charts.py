"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4704_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4704_fonts'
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
    a=[v['all']for v in collection('stats')]
    draw('route','01   |   同一对物体，更换指向后，哪些变化能传到答案？',
         '每个模型 32 组 × 32 个指向条件。横轴为六处 V 转送效果的复现率 R（%），线段为按组重抽的 95% 区间。负数表示比不动更差。',
         ['只换物名打分 S','只换背景总分 L','只换背景内容 U','换全部 Q','只换非名 K','只换非名 V'],
         pct([[v['effect'][k]['R']for k in ['F100','F010','F001','Qall','bgK','bgV']]for v in a]),shades=[blue,gray,green,purple,gray,green])
    draw('cross','02   |   同样改变物名打分，互换两个物体的键和值后，方向还相同吗？',
         '相对转送目标的有符号投影（%）。每行内的非物名竞争和内容不动。负值表示改指后的作用方向与目标相反。',
         ['原 K、V','交换两名 K','交换两名 V','同时交换 K、V'],
         pct([[v['projections'][k]for k in ['orig','K','V','KV']]for v in a]),shades=[blue,purple,rust,green])
    draw('margins','03   |   三项配套后，平均边际贡献有多大？',
         '按全部 6 种接通顺序计算 Shapley 值（百分点）。联合回放被设计为 100%，贡献依赖这组操作及其边界。',
         ['物名打分 S','背景总分 L','背景内容 U'],
         pct([[v['parts'][k]['marginal']for k in 'SLU']for v in a]),shades=[blue,gray,green])
    b=collection('layers')
    fig,axes=plt.subplots(1,3,figsize=(13,4.35),sharey=True)
    fig.subplots_adjust(top=.76,left=.065,bottom=.24,wspace=.12,right=.985)
    fig.text(.03,.902,'04   |   提问转向另一个物体，原物名还写入多少？',fontsize=15,weight='bold')
    fig.text(.03,.035,'比值用对数轴。两条曲线分别是头平均注意力份额与 O 投影后的写入平方和，量纲不同。低于 1 表示未选时减弱。')
    for ax,v,name in zip(axes,b,names):
        ax.set_title(name)
        ax.axhline(1,color=gray,lw=.8)
        ax.plot(v['share'],label='未选 / 选中 · 注意力份额',color=blue)
        ax.plot(v['ratio'],label='未选 / 选中 · 写入能量',color=rust)
        ax.set_yscale('log');ax.set_xlabel('原生块编号')
        ax.grid(axis='y',alpha=.2)
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(R/'layers.png',dpi=160);plt.close(fig)
    pred=collection('pred')
    for key,file,title in [('point','predict','预测未来写入'),('individual','individual','扣掉每格共同起伏后，预测物体差异')]:
        fig,axes=plt.subplots(1,3,figsize=(13,4.7),sharey=True)
        fig.subplots_adjust(top=.73,left=.08,bottom=.24,wspace=.15,right=.985)
        fig.text(.03,.902,'05   |   '+title,fontsize=15,weight='bold')
        fig.text(.03,.041,'横轴为三种预测目标。纵轴为相对均值的误差改善（%），负值代表误差增加。B15 至各模型末层，每层按训练组均方尺度归一。')
        for ax,v,name in zip(axes,pred,names):
            ax.set_title(name)
            for j,(c,label,tone)in enumerate(zip(['frame','h0','h8','h14'],['模板','嵌入','hs[8]','hs[14]'],[gray,purple,blue,green])):
                y=pct([v[k][key][c] for k in ('A','dA','dV')])
                ax.bar(np.arange(3)+(j-1.5)*.19,y[:,0],width=.18,color=tone,label=label,
                     yerr=np.maximum(0,np.stack([y[:,0]-y[:,1],y[:,2]-y[:,0]])),error_kw={'elinewidth':.85,'ecolor':'#213145'})
            ax.axhline(0,color='#344867',lw=.8);ax.set_xticks([0,1,2],['物名写入','换向写入差','六处 V 差'])
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper right',ncol=4,bbox_to_anchor=(.98,.97),frameon=False)
        fig.savefig(R/(file+'.png'),dpi=160);plt.close(fig)
if __name__=='__main__':charts()
