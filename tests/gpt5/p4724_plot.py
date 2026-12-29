"""Static scientific figures for the offline P4724 report."""
from p4724_score import *
import os
check_write(R,1<<28)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4724')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':125})
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
pal=['#127675','#b65420','#4a6198','#678192','#9e466d']
def start(title,label):
    fig,axes=plt.subplots(1,3,figsize=(11.7,4),sharey=True)
    for ax,name in zip(axes,names):
        ax.set_title(name,fontsize=12)
        ax.set_axisbelow(True);ax.grid(axis='y',alpha=.2)
    fig.suptitle(title,fontsize=14,fontweight='bold')
    axes[0].set_ylabel(label)
    return fig,axes
def finish(fig,axes,path):
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,ncol=len(l),loc='lower center',frameon=False)
    fig.subplots_adjust(top=.77,bottom=.23,left=.08,right=.985,wspace=.12)
    fig.savefig(R/path,bbox_inches='tight',pad_inches=.16)
    plt.close(fig)
def plot():
    fig,axes=start('同一对物种换问花色与花季  /  写入方向有多相似？','跨属性余弦 · 84 对学名')
    for ax,t in zip(axes,MODELS):
        r=read(R/t/'results.json')
        v=np.array(r['trace']).mean((1,2))
        for j,label in enumerate(['Gate 差路径','Up 差路径','总写入差']):
            ax.plot(v[:,j+6],color=pal[j],label=label,lw=1.9,ls=['-','--',':'][j])
        ax.axvline(len(v)-4,color='#929aa3',lw=1)
        ax.set_xlabel('块号（竖线为干预位置）')
    finish(fig,axes,'paths.png')
    fig,axes=start('抹去物种写入差，再按同一幅度补回不同方向','候选分差恢复率 %')
    for ax,t in zip(axes,MODELS):
        v=read(R/t/'results.json')['recovery']['latin']['R']
        for j,(k,label) in enumerate([(2,'Gate 差'),(4,'Up 差'),(8,'正交余项'),(10,'随机'),(12,'换属性')]):
            y=v[k]*100
            ax.bar(j,y,.74,color=pal[j],label=label)
            ax.annotate(f'{y:.1f}',(j,y),xytext=(0,4 if y>=0 else -12),textcoords='offset points',ha='center',fontsize=9)
        ax.axhline(0,c='#718497',lw=.8);ax.set_xticks([]);ax.margins(y=.18)
    finish(fig,axes,'rescue.png')
    fig,axes=start('赢家翻转  /  真正提前预测与事后替换对照','检出的真实翻转占比 %')
    for ax,t in zip(axes,MODELS):
        rows=list(read(R/t/'boundary.json').values())
        n=sum(v['events']for v in rows)
        for j,(k,label) in enumerate([('full','hs[14] 预测'),('known_start','给真实起点'),('known_effect','给真实增量')]):
            m=sum(v[k][0]for v in rows)
            y=m/n*100
            ax.bar(j,y,.65,color=pal[j],label=label)
            ax.annotate(f'{m}/{n}',(j,y),xytext=(0,4),textcoords='offset points',ha='center',fontsize=9)
        ax.set_xticks([]);ax.margins(y=.22)
    finish(fig,axes,'flips.png')
    fig,axes=start('同一对物种，换问题后哪条路径恢复得更多？  /  事后对照','Up 减 Gate 的恢复率差（百分点）')
    for ax,t in zip(axes,MODELS):
        v=read(R/t/'interaction.json')
        ax.axhline(0,c='#718497',lw=1)
        for j,(key,label) in enumerate([('up_minus_gate_flower','花色'),('up_minus_gate_season','花季')]):
            mid,lo,hi=np.array(v[key])*100
            ax.errorbar(j,mid,yerr=[[mid-lo],[hi-mid]],fmt='o',color=pal[j],ms=8,capsize=6,lw=2,label=label)
            ax.annotate(f'{mid:+.1f}',(j,mid),xytext=(12,0),textcoords='offset points',va='center')
        ax.set_xlim(-.45,1.65);ax.set_xticks([0,1],['花色','花季']);ax.set_xlabel('按物种对重抽的 95% 区间')
    finish(fig,axes,'interaction.png')
if __name__=='__main__':plot()
