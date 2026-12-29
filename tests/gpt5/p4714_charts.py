"""Offline, publication-style interval plots. No client code."""
from p4714_score import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4714_fonts'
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
                digits=1 if unit==100 and stem!='prediction' else 2
                ax.text(hi+.04*width,y,f'{avg:.{digits}f}'+series,fontsize=9,va='center',color=color)
    fig.savefig(R/(stem+'.png'),dpi=148);plt.close(fig)

from p4714_disjoint import L
def draw():
    check_write(R,1<<27)
    def zs(tag,k='summary'):return [read(b/f'{tag}_{k}.json') for b in [R,L]]
    p=[zs(t)for t in MODELS]
    sets=['主试 · 词片有重叠','追加 · 物名词片隔离']
    f=[zs(t,'factor')for t in MODELS]
    figure('contrast','指令影响与直接匹配倾向，可以同时存在',
        '用八种排列拆解“第一个物名减第二个物名”的首词元分差。单位为 logit，正值表示偏向相应物体。',
        ['直接匹配字母','按指令选择目标'],['主试 X/Y','隔离组 X/Y','主试 A/B','Group X/Y','Group A/B'],
        [[[pair[i][k]['name'][a]['signed'] for a in ['literal','target']]for i,k in [(0,'test'),(1,'test'),(0,'ABnew'),(0,'XYold'),(0,'ABold')]]for pair in f],
        '指令项大于零说明模型响应了关系词。若它比直接匹配项的绝对值小，仍可能有一种指令选错。横线为 98.33% 区间。','',unit=1,cols=[violet,teal])
    rows=['陈述 S','提问 P','后续查询 Q','S + P 固定 Q','S + P 重算 Q','S + P + Q','仅早段交换','仅继承末段']
    figdata=lambda fn:[[[fn(z,k)for z in pair] for k in ['100','010','001','110','bothFree','111','early','prior']] for pair in p]
    figure('replay','只换两个标签，哪一路能重现自然换标的颜色响应？',
        '横轴为相对不改变输出的平方误差降幅（%）。每个模型、每套材料各 48 对物体，384 次有方向的换标。',
        sets,rows,figdata(lambda z,k:z['causal']['replay'][k]),
        '区间为按物体对重抽的 98.33% 区间。各行都与自然换标作比较，共享信息会重复计入，不能相加。','%')
    figure('behavior','同样两个标签，要求选另一个时还能选对吗？',
        '横轴为物名首词元二选一命中率（%）。每行 192 题，二选一机会水平为 50%。提示支持或冲突按目标位置定义。',
        ['相同标签','另一个标签'],['主试无提示','隔离组无提示','主试提示支持','主试提示冲突','改用 A / B','改用 Group','两者都改'],
        [[ [pair[i]['behavior'][k][a]['name'] for a in ['same','other']] for i,k in [(0,'test'),(1,'test'),(0,'support'),(0,'conflict'),(0,'ABnew'),(0,'XYold'),(0,'ABold')]] for pair in p],
        '只看两种物名候选。目标由两句里的标签分配、问题参考字母和关系指令共同决定。误差线为 98.33% 区间。','%')
    figure('prediction','扣除相同操作的平均变化，个体差异还能预测多少？',
        '横轴为个体变化的平方误差降幅（%），0 表示与只报共同操作持平。预测在留出组第 14 块之前封存。',
        ['嵌入核','hs[8]','hs[14]'],['主试联合变化','隔离组联合变化','主试非加性','隔离组非加性','主试救援变化','隔离组救援变化'],
        [[ [pair[i]['predict'][k][a]['R'] for a in ['e0','h8','h14']] for k in ['full','onTop','peer']for i in (0,1)]for pair in p],
        '预测和实测在评分时分别去掉每种操作的物体均值。非加性为三路联合变化减去三路各自单换变化之和。误差线为 98.33% 区间。','%')
    v=[zs(t,'receiver')for t in MODELS]
    figure('receiver','把同一操作交给别的物体执行，能恢复多少个体差异？',
       '横轴为去掉操作均值后，相对不救援的平方误差降幅（%）。正值代表有效，负值代表加大误差。每套材料 24 个配对块。',
       sets,['异物内部变化','随机内部变化','异物输出变化'],
       [[[z[k]['centeredR'] for z in pair]for k in ['peerInReceiver','randomInReceiver','donorOwnResponse']]for pair in v],
       '探索性对照。前两行让接收者继续运行，末行直接复制异物的十一色变化。误差线为配对块重抽的 98.33% 区间。','%')
    figure('rescue','相同操作的内部信号能否跨物体救援？',
       '将原标签和换标状态置于中点，再补回另一个物体对的半差。横轴为十一色输出回到原状的误差降幅（%）。',
       ['异物同操作','等长乱序'],['主试总体','隔离组总体','主试相同','隔离组相同','主试另一个','隔离组另一个'],
       [[[pair[i]['causal'][k][a] for a in ('peer','noise')]for k in ['all','same','other']for i in (0,1)]for pair in p],
       '异物半差使用自然长度，随机对照匹配原物体半差长度。各行以 24 个配对块重抽 98.33% 区间。','%',cols=[teal,rust])
if __name__=='__main__':draw()
