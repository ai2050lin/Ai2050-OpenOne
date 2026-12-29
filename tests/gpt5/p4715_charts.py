"""Offline, publication-style interval plots. No client code."""
from p4715_score import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4715_fonts'
check_write(fontdir,4<<20)
os.environ['MPLCONFIGDIR']=str(fontdir)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':'#b4c2cb','xtick.color':'#435d72',
    'ytick.color':'#1c3852','text.color':'#173148','axes.titleweight':'bold','axes.unicode_minus':False})
teal,blue,rust,muted,violet='#00766b','#306b9f','#ad431f','#6a8191','#7147a3'
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
def figure(stem,title,note,cats,labels,values,foot,series,unit=100,cols=None):
    n=len(labels);height=2.03+n*.73
    fig,axes=plt.subplots(1,3,figsize=(13.0,height),sharey=True)
    fig.subplots_adjust(left=.136,right=.96,top=1-1.50/height,bottom=.60/height,wspace=.17)
    fig.text(.022,1-.31/height,title,weight='bold',fontsize=15)
    fig.text(.022,1-.63/height,note,color='#425e73',fontsize=10)
    fig.text(.022,.18/height,foot,color='#425e73',fontsize=9.5)
    colors0=cols or [teal,blue,rust]
    for j,k in enumerate(cats):
        fig.text(.022+.216*j,1-.94/height,'●  '+k,color=colors0[j],fontsize=10,weight='bold')
    data=unit*np.array(values)
    a=min(0,data.min());b=max(0,data.max());width=b-a
    for i,ax in enumerate(axes):
        ax.set_title(names[i],fontsize=11,pad=7)
        ax.set_yticks(np.arange(n),labels);ax.tick_params(axis='y',length=0,pad=7)
        ax.set_ylim(n-.5,-.5);ax.axvline(0,lw=.9,color='#8ba2b2')
        ax.set_xlim(a-.05*width,b+.34*width)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis='x',alpha=.15);ax.spines['left'].set_visible(False)
        ax.tick_params(axis='x',labelsize=8)
        for h in range(n):
            if h%2==0:ax.axhspan(h-.48,h+.48,color='#f3f7f9',zorder=-1)
            for j,(avg,lo,hi) in enumerate(data[i,h]):
                y=h+(j-(len(cats)-1)*.5)*(.32 if len(cats)<3 else .265)
                color=colors0[j];ax.plot([lo,hi],[y,y],color=color,lw=1.9)
                ax.scatter([avg],[y],s=26,color=color,zorder=4)
                digits=2 if stem=="forecast" or unit!=100 else 1
                ax.text(hi+.04*width,y,f'{avg:.{digits}f}'+series,fontsize=9,va='center',color=color)
    fig.savefig(R/(stem+'.png'),dpi=148);plt.close(fig)

def banana():
    fig,axes=plt.subplots(1,3,figsize=(12.9,4.9),sharey=True)
    fig.subplots_adjust(left=.068,right=.978,top=.71,bottom=.19,wspace=.10)
    fig.text(.03,.918,'同一份“雪与草”的内部变化，交换香蕉和煤炭的位置',weight='bold',fontsize=16)
    fig.text(.03,.842,'纵轴为黄色减黑色的分数。正值偏黄，负值偏黑。每个模型内，两条曲线使用完全相同的干预向量。',fontsize=10)
    fig.text(.03,.77,'●  A 香蕉 · B 煤炭',color=teal,weight='bold')
    fig.text(.27,.77,'◆  A 煤炭 · B 香蕉',color=violet,weight='bold')
    fig.text(.03,.048,'横轴为内部操作剂量。正向来自 A 减 B，负向反过来。只比较黄色与黑色，五个点为实测值，连线用于阅读。',color=muted)
    for j,tag in enumerate(MODELS):
        x=np.load(R/'cross'/tag[0]/'test.npz')['grid'][0,:,0]
        a=axes[j];a.axhline(0,color='#95a6b3',lw=1)
        a.set_title(names[j],fontsize=11)
        for i,color in enumerate([teal,violet]):
            a.plot([-.5*2,-.5,0,.5,1],x[i,:,10]-x[i,:,0],color=color,marker=['o','D'][i],lw=2,ls=['-','--'][i])
        a.set_xticks([-1,-.5,0,.5,1])
        a.grid(alpha=.12)
    fig.savefig(R/'banana.png',dpi=152);plt.close(fig)
def draw():
    check_write(R,1<<28)
    b=[read(R/f'{tag}_behavior.json')['test']for tag in MODELS]
    figure('calibration','同一对物体，选中物名后能答对颜色吗？',
       '限定两种单问均稳定且彼此异色的物体。上下两种读出更换了问尾，不能把物名题答案当作颜色题内的中间状态。',
       ['按标签 A / B','按先后顺序'],['物名选中','颜色首选','目标色净胜'],
       [[[z[k][m] for k in ['label','ordinal']] for m in ['name','color','net']] for z in b],
       '物名为二选一，颜色为十一选一，净胜为目标色首选减另一物颜色首选。横线为按物体对重抽的 98.33% 区间。','%')
    if not all((R/f'{tag}_score.json').exists() for tag in MODELS):return
    banana()
    v=[read(R/f'{tag}_score.json')for tag in MODELS]
    figure('rescue','同一份输入变化，能否替代接收者自身的变化？',
        '相对窗口中点的平方误差降幅（%）。恢复受体自身的正负半步干预结果，负数意味着误差更大。',
        ['原始效果','减去操作均值后'],['其他物体','标签对调供体','等长乱序','反向操作','固定 Q','重算 Q'],
        [[[z['rescue'][k][m] for m in ('raw','within')] for k in ('donor','wrong','noise','negative','fixedQ','freeQ')] for z in v],
        '每模型 80 对 × 两种物体顺序 × 四个固定供体。重算 Q 使用相应的自由查询中点和自体对照，不能与其他行直接相减。','%')
    figure('forecast','只给自然输入，能提前预测哪个接收者响应更强吗？',
       '个体预测相对只用操作均值的误差降幅（%）。均值只在评分时扣除，留出干预之前已封存预测。',
       ['词嵌入','hs[8]','hs[14]'],['单位方向','增益','二阶曲率','有符号响应'],
       [[[z['prediction'][k][m]['R'] for m in ('e0','h8','h14')] for k in tasks] for z in v],
       '每模型 80 个留出物体对。三模型使用相同的物体切分与四个供体。区间为按物体对重抽 4,000 次的 98.33% 区间。','%')
    figure('components','响应变化中有多少来自接收物体？',
       '先扣除每种操作的共同变化，再计算接收者之间可以跨供体复用的能量比例（%）。另列换位奇分量占原始能量的比例。',
       ['接收者 · 去均值后','换位奇分量 · 总量中'],['单位方向','增益','二阶曲率','有符号响应'],
       [[[z['structure'][k][m]for m in ('receiverAfterCenter','odd')]for k in tasks]for z in v],
       '两列分母不同，不能相加。换位奇分量为交换两个物体位置前后响应之差的一半。受体差异可能包括词形和位置影响。','%')
if __name__=='__main__':draw()
