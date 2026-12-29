"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4697_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4697_fonts'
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
def plot(kind,title,caption):
    fig,axs=plt.subplots(1,3,figsize=(13,4.8))
    fig.subplots_adjust(left=.065,right=.977,wspace=.29,top=.78,bottom=.235)
    fig.text(.038,.9,title,fontsize=15,weight='bold')
    fig.text(.04,.045,caption,fontsize=10,color='#354f64')
    for tag,ax,name in zip(MODELS,axs,names):
        d=read(R/f'{tag}_stats.json');e=read(R/f'{tag}_error.json')
        ax.set_title(name,pad=9)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e0e7ed')
        if kind=='paired':
            paired=read(R/f'{tag}_paired.json')
            for j,c in [(12,blue),(6,rust)]:
                dep=describe(tag)['blocks']
                vals=np.array(paired['end'+str(j)]['held'])*100
                ax.plot([0,1],vals,color=c,marker='o',lw=2)
                for xx,v in enumerate(vals):
                    ax.text(xx+(.055 if xx==1 else -.055),v,f'B{dep-j-6}–{dep-j-1}  {v:.1f}%',ha='left'if xx else 'right',va='center',color=c,fontsize=9)
            ax.set_xlim(-.92,1.92)
            ax.set_ylim(-2,104)
            ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
            ax.set_xticks([0,1],['第一问','第二问'])
        def bars(y,labs,c,fmt,err=None):
            x=np.arange(len(y))
            y=np.array(y)
            low=y if err is None else np.array(err)[:,1]
            high=y if err is None else np.array(err)[:,2]
            ax.bar(x,y,color=c,width=.68)
            if err is not None:ax.errorbar(x,y,yerr=[y-low,high-y],fmt='none',ecolor='#344e61',capsize=3)
            diff=max(high.max(),0)-min(low.min(),0)
            ax.set_ylim(min(low.min()-.15*diff,0) if low.min()<0 else 0,high.max()+.19*diff)
            for j,v in enumerate(y):
                ax.text(j,high[j]+.025*diff if v>=0 else low[j]-.025*diff,format(v,fmt),ha='center',fontsize=9,va='bottom'if v>=0 else'top')
            ax.set_xticks(x,labs)
            ax.axhline(0,color=gray,lw=.7)
        if kind=='example':
            case=e['case']['scores']
            bars([case[k]['rb'] for k in ['rec','don','actual','predRec','predFinal']],['辣酱','枫糖浆','替换后','预测前值','预测后值'],[blue,green,purple,gray,rust],'.2f')
            ax.axvline(2.5,color=gray,ls=':')
        if kind=='boundary':
            a=np.array([d['natural'][k]['mae']for k in ['h0natural','h4natural','h8natural','h14natural','natural']])
            x=np.arange(len(a))
            ax.plot(x,a[:,0],marker='o',color=blue)
            ax.fill_between(x,a[:,1],a[:,2],alpha=.14,color=blue)
            ax.scatter(x[-1],a[-1,0],color=rust,s=55,zorder=3)
            ax.set_ylim(a[:,1].min()-.13,a[:,2].max()+.12)
            for i,y in enumerate(a[:,0]):
                ax.text(i,a[i,2]+.015,'%.3f'%y,ha='center')
            ax.set_xticks(x,['嵌入','hs4','hs8','hs14','联合'])
            ax.set_xlabel('自然首选命中  '+' → '.join(str(d['natural'][k]['correct'])for k in ['h0natural','h4natural','h8natural','h14natural','natural']))
        if kind=='depth':
            dep=describe(tag)['blocks']
            a=np.array([d['test']['end'+str(j)]['recovery']for j in (12,6,0)])*100
            selected=read(R/f'{tag}_choice.json')['selection']
            labs=[f'B{dep-j-6}–{dep-j-1}'for j in (12,6,0)]
            bars(a[:,0],labs,[green if selected=='end'+str(j)else blue for j in (12,6,0)],'.1f',a)
            ax.set_xlabel('窗口后剩余层数      12   /   6   /   0')
            ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        if kind=='roles':
            a=np.array([e['error'][k]['projected']for k in 'MRDI'])*100
            bars(a[:,0],['共同水平','接收者','供体','交互'],[blue,green,rust,purple],'.1f',a)
            ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        if kind=='winner':
            t=d['low'];j=t['joint']
            bars([t[k]['strict']for k in ['donor','add','joint']]+[j['thirdTP'],j['thirdFP']],['跟随供体','加性','联合','检出','误报'],[gray,blue,green,green,rust],'.0f')
            ax.axvline(2.5,color=gray,ls=':')
            ax.set_xlabel('真实翻转 %d 次       第三色 %d 次'%(j['changes'],j['third']))
    fig.savefig(R/(kind+'.png'),dpi=144)
    plt.close(fig)
if __name__=='__main__':
    plot('paired','固定同一批物体   |   换问法会让两个窗口的强弱顺序反转吗','事后配对复核，仅用 70 个留出组。蓝线为窗口后还剩 12 层，橙线为还剩 6 层。纵轴是对完整替换变化的恢复率。')
    plot('example','辣酱读取枫糖浆的内容   |   红色减棕色的分差','前三柱为模型实际分差，后两柱为提前预测。分差为正表示红色领先棕色，最终赢家还要与其余九色比较。')
    plot('boundary','从物名到问尾   |   55 个颜色分差的平均绝对误差','越低越好。每模型 848 道自然输入，阴影为按四物组重抽的 95% 区间。联合使用 hs8、hs14 和问法均值校正。')
    plot('depth','物名 V 替换   |   对齐剩余深度后，哪个窗口能恢复干预效果','绿色为在 36 组首问中选出的窗口。图示为其余 70 组第二问恢复率和 95% 区间。各窗均为六层，参照为 B14 至末层全开。')
    plot('roles','事后误差分解   |   四项预测误差在总误差上的投影','每项为该项误差与总误差内积除以总误差平方和。总计 100%，包含交叉项。该值依赖当前预测方法，不能视作因果贡献。')
    plot('winner','供体领先不超过 1 分   |   左三柱为严格翻转命中数，右两柱为联合预测的第三色事件','严格翻转要求接收者原赢家和替换后赢家均正确。检出只判定第三色事件发生，另外统计三色全对。')
