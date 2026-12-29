"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4709_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4709_fonts'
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
        ax.set_xlim(a-(.08 if error or a>=0 else .28)*span,b+.30*span)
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
            side=-1 if not error and mid<0 else 1
            ax.text(hi+side*.03*span,pos,val,va='center',ha='left'if side>0 else 'right',fontsize=10)
    fig.savefig(R/(key+'.png'),dpi=160)
    plt.close(fig)
from p4709_score import load,margins
cmap=LinearSegmentedColormap.from_list('signed',['#9b412b','#e5a889','#fffaf2','#87c8be','#006256'])
def grid(ax,x,lim,dot=False):
    ax.imshow(x,origin='lower',vmin=-lim,vmax=lim,cmap=cmap)
    for (j,i),value in np.ndenumerate(x):
        text=f'{value:+.1f}'if abs(value)>=.05 else '0'
        ax.text(i,j,text,va='center',ha='center',color='white'if abs(value)>.72*lim else '#163348',fontsize=8.5)
        if dot and (levels[i],levels[j]) in anchor:
            ax.scatter([i+.35],[j+.35],color='#203243'if abs(value)<.72*lim else '#fffaf2',s=8)
    ax.set_xticks(range(6),['−.5','0','.25','.5','.75','1'])
    ax.set_yticks(range(6),['−.5','0','.25','.5','.75','1'])
    ax.tick_params(length=0,labelsize=9)
def case():
    r,A,p,y,I,S=load('qwen')
    i=100;assert 'cucumber skin' in r[i]['text']and colors[p[i]]=='green'and colors[p[i^1]]=='red'
    z=np.concatenate([A['y'],y])
    gap=margins(z,p)
    fig,axs=plt.subplots(1,3,figsize=(12.8,4.9),gridspec_kw={'width_ratios':[1,1,1.37]})
    fig.subplots_adjust(left=.056,top=.76,bottom=.25,right=.976,wspace=.32)
    fig.text(.036,.898,'黄瓜皮与葡萄汁   /   同一段材料，改变指向',fontsize=16,weight='bold')
    fig.text(.036,.825,'Qwen3-14B · 三物原词     格内是绿减红的分差。青色偏绿，棕色偏红。右上小点为校准剂量。',fontsize=10.5)
    for ax,j,title in zip(axs[:2],[i,i^1],['从黄瓜皮指向葡萄汁','从葡萄汁指向黄瓜皮']):
        m=np.zeros((6,6))
        for k,(a,b)in enumerate(anchor+hold):m[levels.index(b),levels.index(a)]=z[k,j,4]-z[k,j,8]
        grid(ax,m,4.1,True);ax.set_title(title,pad=9,fontsize=11)
        ax.set_xlabel('六处状态剂量 a',fontsize=10)
    axs[0].set_ylabel('提示 V 剂量 b',fontsize=10)
    ax=axs[-1];ax.set_title('固定 a = 0.5，黄瓜皮换向',fontsize=11,pad=9)
    ax.axhline(0,color=gray,lw=.9);ax.grid(axis='y',alpha=.18)
    pick=[(anchor+hold).index((.5,b))for b in levels]
    truth=gap[pick,i]
    ax.plot(levels,truth,'o-',color=green,lw=2,label='实测')
    for key,col,label,marker in [('local',blue,'局部双线性','s'),('saturated',rust,'饱和曲线','^')]:
        a=[k for k,j in enumerate(pick)if j>=9]
        ax.scatter(np.array(levels)[a],margins(S[key],p)[np.array(pick)[a]-9,i],marker=marker,color=col,s=42,label=label)
    ax.set_xticks(levels,['−.5','0','.25','.5','.75','1'])
    ax.set_xlabel('提示 V 剂量 b',fontsize=10)
    ax.set_ylim(-3,9);ax.legend(loc='upper right',frameon=False,fontsize=9)
    fig.text(.036,.045,'热图按离散剂量排列。右图只在未测点标出预报。负剂量沿反方向延伸，分差远比局部直线外推平缓。',fontsize=10)
    fig.savefig(R/'case.png',dpi=170);plt.close(fig)
def surfaces():
    fig,axs=plt.subplots(3,4,figsize=(12.2,9.55))
    fig.subplots_adjust(top=.863,left=.108,bottom=.108,wspace=.22,hspace=.25,right=.985)
    fig.text(.045,.943,'换指后的颜色竞争   /   两条路径如何共同改变分差',fontsize=16,weight='bold')
    fig.text(.045,.905,'模型各自单问偏好不同的物体对 · 双向平均 · 青色支持原目标，棕色支持另一目标，统一色标 ±3 分',fontsize=10.5)
    for r,tag in enumerate(MODELS):
        value=np.load(R/f'{tag}_surface.npz')['preference']
        for c,title in enumerate(['双物 · 原词','双物 · 近义','三物 · 原词','三物 · 近义']):
            ax=axs[r,c];grid(ax,value[:,:,c].T,3)
            if not r:ax.set_title(title,fontsize=11,pad=10)
            if not c:ax.set_ylabel(names[r]+'\n提示 V 剂量 b',fontsize=10)
            if r==2:ax.set_xlabel('六处状态剂量 a')
    fig.text(.045,.027,'纵向变化反映换提示 V 的作用，横向变化反映换六处状态的作用。两物版以等长背景替代首件物体。格距不代表连续剂量间距。',fontsize=10)
    fig.savefig(R/'surface.png',dpi=155);plt.close(fig)
def metrics():
    docs=[read(R/f'{t}_metrics.json')for t in MODELS]
    tr=[read(R/f'{t}_transfer.json')for t in MODELS]
    draw('contrast','单换与联合换指   /   本物相对另一物的领先减少了多少','分数按各模型的单问偏好测量。误差线是按物体组重抽的 95% 区间。联合减单换之和为交互项。',
         ['只换六处状态','只换提示 V','联合换','交互项'],[[d['effects'][k]['all']for k in ['h','v','full','interaction']]for d in docs],shades=[blue,green,purple,rust])
    draw('roles','同一组物体   /   换提示 V 比换六处状态多改变多少分','正值表示提示 V 的单换效应更大，负值表示六处状态的单换效应更大。区间按物体组重抽，双向平均。',
         ['双物 · 原词','双物 · 近义','三物 · 原词','三物 · 近义'],[d['effects']['advantage']['cell']for d in docs],shades=[blue,green,blue,green])
    draw('initial','初始十一色分差   /   自然输出揭晓之前的预报','相对旧题训练均值的误差降幅（%）。前三项使用同一种复合核，第四项仅用物名区域和问句的相似度。',
         ['词嵌入','hs[8]','hs[14]','hs[14] 简单基线'],[[100*d['initial']['primary'][k]['R']for k in ['full0','full8','full14','plain14']]for d in docs],False,[gray,blue,green,purple])
    draw('transfer','未测剂量   /   分差预报能否离开校准范围','相对维持原分差的误差降幅（%）。负值表示更差。前两条使用九格，四条件共享只用本题两端点及其他词族的曲线。',
         ['内插 · 局部','内插 · 饱和','内插 · 四条件共享','外推 · 局部','外推 · 饱和','外推 · 四条件共享'],
         [[100*d[s][k]['R']for s in ['interp','extra']for k in ['local','saturated','four']]for d in tr],False,[blue,green,purple]*2)
if __name__=='__main__':
    case()
    if len(sys.argv)==1:surfaces();metrics()
