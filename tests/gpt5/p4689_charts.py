"""Offline scientific charts. Rows in a material family share one bootstrap weight."""
from p4689_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4689_fonts'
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

from p4689_review import load,center
def charts():
    labels=['新类别 · 问法1','新类别 · 问法2','植物 · 问法1','植物 · 问法2']
    def items(tag):
        return [read(B/f'{tag}_{field}.json')[f]for field in ['food','plant']for f in '12']
    f,axs=panel('能否预测模型最看好的两种颜色相差多少？','按模型实际首两名的顺序计算分差，绝对误差越低越好。问法 1 用开发集输出校准，问法 2 只看开发集早期状态。')
    x=np.arange(4)
    for ax,tag in zip(axs,models):
        for off,key,c,label in [(-.24,'mean',gray,'仅问法均值'),(0,'raw',blue,'未校准＋个体'),(.24,'14',green,'校准＋个体')]:
            y=[r['metrics'][key]['mae']for r in items(tag)]
            bars=ax.bar(x+off,y,.22,color=c,label=label)
            ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=2)
        ax.set_xticks(x,labels,fontsize=9)
        ax.set_ylim(0,ax.get_ylim()[1]*1.25)
        ax.legend(frameon=False,ncol=3,fontsize=8,loc='upper center')
        ax.set_ylabel('平均绝对误差')
    save(f,'margin','P4689   |   每问法 64 个新物体 × 2 部位，185 种跨科植物 × 2 名称 × 2 部位。预测对象是模型自身的十一色分数。')
    f,axs=panel('同一物体换个问法，预测器能识别赢家变化吗？','实线左侧为翻转检出率，右侧为稳定题误报率。两列各用自己的分母，条内标出实际题数。')
    for ax,tag in zip(axs,models):
        for j,r in enumerate(items(tag)):
            d=r['flips']['wording']['14']
            for sign,key,other,c in [(-1,'tp','fn',green),(1,'fp','tn',rust)]:
                a=d[key];n=a+d[other]
                ax.barh(j,sign*a/n,height=.58,color=c)
                ax.text(sign*(a/n+.02),j,f'{a}/{n}',ha='left' if sign>0 else 'right',va='center',fontsize=9)
        ax.axvline(0,color='#32465b',lw=1)
        ax.set_yticks(x,labels,fontsize=9)
        ax.set_xticks([-.8,-.4,0,.4,.8],['80%','40%','0','40%','80%'])
        ax.set_xlim(-1.05,1.05);ax.invert_yaxis()
        ax.set_xlabel('← 真实翻转中检出                  稳定题中误报 →')
    save(f,'flips','P4689   |   两端赢家都提前预测。检出变化也可能猜错具体颜色。稳定基线在每一组都不报变化。')
    doc=read(B/'identity.json')
    sub=read(B/'specificity.json')['same_genus']
    doc['nested']=dict(objects=sub['n'],**{t:dict(diff=sub[t]) for t in models})
    f,axs=panel('更换物种名称后，花叶响应还能区分个体吗？','左图按独立物种计数，右图扣掉两个正确色后，比较同配色错物与真异名的距离差。正值表示真异名更接近。')
    ax=axs[0];ax.set_title('双模型共同合格筛选',pad=12)
    b=ax.barh(range(4),[doc[k]['objects']for k in ['total','both','strict','clean']],color=[gray,blue,green,purple])
    ax.bar_label(b,padding=3);ax.invert_yaxis();ax.set_xlim(0,210)
    ax.set_yticks(range(4),['留出','双名双部位','有等长错物','无词片重叠'])
    ax=axs[1];ax.set_title('错物距离 − 真名距离，按科重抽 95% 区间',pad=12)
    ax.axvline(0,color=gray,lw=1,ls='--')
    for j,k in enumerate(['strict','clean','nested']):
        if doc[k]['objects']:
            for h,t in enumerate(models):
                m,l,u=doc[k][t]['diff']
                ax.plot([l,u],[j*2+h]*2,lw=2,color=[green,purple,rust][j])
                ax.plot(m,j*2+h,'o',color=[green,purple,rust][j])
    ax.set_yticks(range(6),['等长 · Qwen','等长 · GLM','无重叠 · Qwen','无重叠 · GLM','同属 · Qwen','同属 · GLM'])
    ax.invert_yaxis()
    save(f,'identity','P4689   |   右图同属为事后对照，28 种、4 科。每物种先平均错物，再平均合格问法。区间未对供体复用单独校正。')
    f,axs=panel('水煮蛋外侧    |    十一种颜色如何竞争','新问法 2（第 260 行）。每条横线连接同一颜色的联合预测值和模型实测值。各自减去十一色均值。',5.8)
    case={}
    for ax,tag in zip(axs,models):
        rows,y,p=load(tag,'food')
        case[tag]={}
        for rid in [256,258,260]:
            i=next(j for j,r in enumerate(rows)if r['id']==rid)
            r=rows[i]
            raw=np.load(B/tag[0]/'arms.npz')['base'][rid].astype(float)
            a=y[i,0];v=p['14'][i,0];m=p['mean'][i,0]
            case[tag][rid]=dict(row=r,raw=raw.tolist(),scores=a.tolist(),mean=m.tolist(),residual=(v-m).tolist(),prediction=v.tolist(),
                top2=[colors[j]for j in a.argsort()[-2:][::-1]],winner=colors[v.argmax()])
        x=np.arange(11)
        ax.hlines(x,a,v,lw=2,color='#c8d6de');ax.axvline(0,color=gray,ls='--',lw=.6)
        ax.scatter(v,x,label='预测',color=rust,s=33);ax.scatter(a,x,label='实测',color=green,s=33)
        ax.set_yticks(x,list('黑蓝棕灰绿橙粉紫红白黄'));ax.invert_yaxis()
        ax.legend(frameon=False,loc='upper right',fontsize=8,ncol=2)
    save(f,'case','P4689   |   Here is the hard boiled egg.   /   State the usual color of its outside. Answer:     只考察模型的回答，不指定蛋壳颜色。')
    write(B/'case.json',case)
if __name__=='__main__':charts()

