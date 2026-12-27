"""Offline scientific charts. Rows in a material family share one bootstrap weight."""
from p4690_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4690_fonts'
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

def charts():
    def stats(tag):return read(B/f'{tag}_objects.json')
    plants=read(B/'plants.json')
    f,axs=panel('同一套参数怎样区分类别？','使用原问的四物均值方向，识别另一问法中的物体类别。末位含全部上下文，物名位置只能看见前缀。',5.4)
    for tag,ax in zip(models,axs):
        data=read(B/f'{tag}_route.json')
        y=np.array(data['last'])
        ax.plot(y[:,1],lw=2,color=green,label='末位 · 全部 96 物')
        ax.plot(y[:,2],lw=1.7,color=blue,label='末位 · 同类无重叠 33 物')
        ax.plot([0,4,8,14],[data['suffix'][str(k)][1] for k in [0,4,8,14]],'o--',color=rust,label='末四位联合')
        ax.axhline(.125,ls=':',color=gray)
        ax.set_ylim(0,1.05);ax.set_xlim(-.4,40)
        ax.set_xticks([0,4,8,14,20,26,32,40])
        ax.set_xlabel('隐藏状态层号')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(frameon=False,fontsize=8,loc='lower right')
    save(f,'route','每类 4 个参照物，两个部位的相似度取均值。虚线基准为随机八选一。无重叠指物名与同类参照物无共享词片。')
    f,axs=panel('去掉类别方向后，原模型偏离类别颜色的幅度','横轴为干预位置。纵轴为十一色分数变化沿该类参照方向的投影。正值表示偏离该类。误差线按物体重抽。',5.4)
    for tag,ax in zip(models,axs):
        d=stats(tag)['effect']
        for j,(key,label,c)in enumerate([('remove','去类别方向',green),('perm','等幅乱序',gray),('half','回补一半',blue)]):
            a,lo,hi=np.array([d[k][key]for k in ['8','14']]).T
            ax.bar(np.arange(2)+(j-1)*.23,a,.21,color=c,label=label)
            ax.errorbar(np.arange(2)+(j-1)*.23,a,yerr=[a-lo,hi-a],fmt='none',capsize=3,color='#223546')
        ax.axhline(0,color=gray,lw=.7)
        ax.set_xticks(range(2),['hs[8]','hs[14]'])
        ax.legend(frameon=False,ncol=3,fontsize=8,loc='upper left')
        ax.set_ylim(top=ax.get_ylim()[1]*1.28)
    save(f,'causal','三组乱序方向取均值。参照方向通过开发样本的类别标签构造。完整恢复原值用于检查计算回放。')
    f,axs=panel('预测初始分布与预测换问后的变化，哪一种更难？','相对只用参照物总体均值的均方误差变化。正值表示误差下降，按相同的 96 个物体比较。',5.4)
    for tag,ax in zip(models,axs):
        d=stats(tag)['metrics']
        for j,(key,label,c)in enumerate([('given','给定类别',gray),('direct','直接预测',blue),('joint','分组＋残差',green)]):
            a=[100*(1-r[key]['mse'][0]/r['mean']['mse'][0])for r in d.values()]
            bars=ax.bar(np.arange(3)+(j-1)*.245,a,.225,color=c,label=label)
            ax.bar_label(bars,fmt='%.1f',padding=2,fontsize=8)
        ax.axhline(0,color=gray,lw=.75)
        ax.set_xticks(range(3),['初始','改问 1 增量','改问 2 增量'])
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        low,high=ax.get_ylim()
        ax.set_ylim(min(low-5,-4),high*1.4+3)
        ax.legend(frameon=False,fontsize=8,ncol=3,loc='upper left')
    save(f,'prediction','所有预测均在 B14 前封存。初始和两个增量的误差分母不同。直接预测和分组预测都使用 hs[14]。')
    f,axs=panel('鲜蛤外侧    |    十一种颜色随问法如何变化？','横轴为模型分数减去十一色平均值。圆点为原问与新问，三角为预测的新问赢家所在分布。',5.7)
    for tag,ax in zip(models,axs):
        data=read(B/f'{tag}_case.json')['scores']
        x=np.arange(11)
        ax.hlines(x,data['start'],data['end'],color='#b9cad0',lw=2)
        ax.scatter(data['start'],x,s=38,facecolors='white',edgecolors=blue,label='原问')
        ax.scatter(data['end'],x,s=23,c=green,label='改问 2')
        ax.scatter(data['endEstimate'],x,s=24,marker='^',c=rust,label='改问 2 预测')
        ax.set_yticks(x,list('黑蓝棕灰绿橙粉紫红白黄'))
        ax.set_ylim(10.6,-2)
        ax.legend(ncol=3,fontsize=8,frameon=False,loc='upper center')
    save(f,'case','Think about the fresh clam.   /   Name the typical color of its outside. Answer:     仅统计候选颜色中的竞争结果。')
    f,axs=panel('同属同色的两个物种，换名后能否保持相对方向？','配对内两物种的末位差向量在学名、俗名之间求余弦。右侧深层仍是状态读数，输出另按去正确色的花叶差检验。',5.4)
    for tag,ax in zip(models,axs):
        for key,label,c in [('all','全部 42 对',green),('clean','无跨名重叠 33 对',blue)]:
            d=plants[key][tag]
            line=np.array([d['last'+str(k)]['avg']for k in range(41)])
            ax.plot(line[:,0],color=c,label=label)
            ax.fill_between(range(41),line[:,1],line[:,2],color=c,alpha=.11)
        ax.axhline(0,color=gray,lw=.8);ax.set_xlabel('隐藏状态层号')
        ax.legend(frameon=False,fontsize=8,loc='upper left')
        ax.set_ylim(top=ax.get_ylim()[1]*1.34)
    save(f,'individual','阴影为按属整组重抽的逐层 95% 区间。学名、俗名内均按相同物种号顺序作差。词形、位置和词长仍可能产生影响。')
if __name__=='__main__':charts()
