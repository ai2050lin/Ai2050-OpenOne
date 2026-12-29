"""Static local figures; no client changes."""
from p4737_forecast import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4737')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':128})
p=['#08766a','#c44e26','#3758a0','#8694a1']
names=['Qwen 9998','GLM 8436','Llama 7726']
v=[read(R/f'{t}_results.json')['sets'] for t in MODELS]
def figure(title):
    fig,ax=plt.subplots(1,2,figsize=(11.4,4.6))
    fig.subplots_adjust(top=.75,bottom=.24,left=.07,right=.98,wspace=.22)
    fig.suptitle(title,fontsize=15,fontweight='bold',y=.98)
    return fig,ax
def legend(fig,a):
    fig.legend(*a.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.91),ncol=4,frameon=False,fontsize=10)
def bars(ax,labels,M,keys,lims,pos=1,fmt='%.1f'):
    n=len(labels);w=.8/n
    for k,l in enumerate(labels):
        v=np.array(M)[:,k]
        ax.bar_label(ax.bar(np.arange(len(keys))+(k-(n-1)/2)*w,v,w*.96,label=l,color=p[k]),fmt=fmt,fontsize=8.6,padding=2)
    ax.set_xticks(np.arange(len(keys)),keys,fontsize=9);ax.set_ylim(*lims)
    ax.axhline(0,c='#8394a4',lw=.7);ax.tick_params(axis='y',labelsize=8)
def overview():
    f,axes=figure('恢复同等长度的状态后，哪个方向更有用？')
    for j,k in enumerate(['upGain','gain']):
        m=[[100*a['all']['arms'][i][k]for i in ['P','S','R']]for a in v]
        bars(axes[j],['目标投影 P','等长余项 S','原长余项 R'],m,names,(-18,115))
        axes[j].set_title(['目标单元 Up 误差降幅（%）','十一色输出误差降幅（%）'][j],fontsize=11)
    legend(f,axes[0])
    f.text(.055,.082,'P4737   ·   288 个物体 × 2 种新问法。P 和 S 逐题等长。原长 R 仅作参照，包含绝大部分状态差异。',fontsize=9)
    f.text(.055,.03,'基准为持续遮挡选定头对物名与 object 的读取。降幅为负表示误差增加。',fontsize=9)
    f.savefig(R/'projection.png');plt.close(f)
    f,ax=figure('Qwen 9998   /   熟蛋黄一题中，几次写入怎样改变激活？')
    d=R/'qwen';t=np.load(R/'qwen_end.npz')['raw'][:,159]
    x=np.arange(4)
    ax[0].bar(x,t,color=[p[0]if h>0 else p[1]for h in t],width=.54)
    ax[0].plot(x,t.cumsum(),color=p[2],marker='o',label='累积投影')
    for i,h in enumerate(t):ax[0].text(i,h+(1.5 if h>0 else -3),f'{h:+.2f}',ha='center',fontsize=9)
    ax[0].set_xticks(x,['B32 末','B33 注意力','B33 MLP','B34 注意力'],fontsize=9)
    ax[0].set_ylim(-28,27);ax[0].axhline(0,c='#8394a4',lw=.7)
    ax[0].set_title('沿 Up 方向的未归一化写入与累积值',fontsize=11)
    g=np.load(d/'map.npz')['g'][:6,159,3]
    ax[1].bar_label(ax[1].bar(range(6),g,color=[p[2],p[3],p[0],p[1],p[2],p[1]]),fmt='%.3f',fontsize=9,padding=3)
    ax[1].set_xticks(range(6),['自然','双遮','P','R','P + R','S'],fontsize=9);ax[1].axhline(0,c='#8394a4',lw=.7);ax[1].set_ylim(-.6,.45)
    ax[1].set_title('临时补回不同方向后的 Up',fontsize=11)
    legend(f,ax[0]);f.text(.05,.065,'第 159 行   ·   最终累积投影 +2.71，抵消比例 93.93%。目标投影纠正符号，原长余项对恢复十一色输出更有效。',fontsize=9)
    f.savefig(R/'egg.png');plt.close(f)
def matched():
    f,axes=figure('配平群体扰动后，后五块 MLP 在缓冲还是放大？')
    m=[read(R/f'{t}_matched.json')for t in MODELS]
    for i,k in enumerate(['G','C']):
        data=[[100*v['all'][k]['ratio']]for v in m]
        x=np.arange(3);a=axes[i];val=np.ravel(data)
        a.bar_label(a.bar(x,val,width=.55,color=[p[0]if h>0 else p[1]for h in val]),fmt='%+.1f%%',padding=2)
        a.set_xticks(x,names,fontsize=9);a.set_title(['同群其余 31 单元','活跃对照 31 单元'][i],fontsize=11)
        a.set_ylim(min(0,min(val))*1.24-3,max(0,max(val))*1.25+3);a.axhline(0,c='#8394a4',lw=.7)
    f.text(.5,.86,'正值表示缓冲，负值表示放大。两图纵轴范围不同。',ha='center',fontsize=10)
    f.text(.045,.08,'P4737   ·   事后等幅补测。每题取两组实际写入中较小的长度，正反向平均。相对效应受分母大小影响。',fontsize=9)
    f.text(.045,.028,'缓冲率 = 1 − 自由响应的十一色位移平方和 / 后五块 MLP 固定时的位移平方和。',fontsize=9)
    f.savefig(R/'matched.png');plt.close(f)
if __name__=='__main__':
    overview()
    if (R/'llama_matched.json').exists():matched()
