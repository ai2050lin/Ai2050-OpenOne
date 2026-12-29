"""Offline, publication-style interval plots. No client code."""
from p4718_score import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4718_fonts'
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


def curves(S):
    fig,axes=plt.subplots(1,3,figsize=(13,4.5),sharey=True)
    fig.subplots_adjust(left=.065,right=.98,top=.74,bottom=.21,wspace=.14)
    fig.text(.024,.91,'同一等幅操作在不同问法下如何改变方向？',weight='bold',fontsize=15)
    fig.text(.024,.83,'末位差分向量的配对余弦   /   实线为改问尾，虚线为去掉前文字母。灰色区间为施加操作的 B14–25。',fontsize=10)
    fig.text(.025,.045,'B26 起停止注入，提示缓存固定为中点。圆点为十一色响应的余弦，和隐藏状态分开计量。各模型横轴按本身层数显示。',fontsize=9)
    for j,ax in enumerate(axes):
        ax.set_title(names[j],fontsize=11)
        ax.axvspan(14,25,color='#e8eef4');ax.set_ylim(-.45,1.04);ax.grid(axis='y',alpha=.15);ax.axhline(0,color=muted,lw=.8)
        for k,color in [('V',teal),('QK',rust)]:
            for i,st in enumerate(['-','--']):
                a=S[j]['angle'][k][i];y=np.array(a['depth'])
                x=np.arange(len(y))+14
                ax.plot(x,y[:,0],ls=st,color=color,lw=1.8,label=k+[' 改问尾',' 去字母'][i])
                ax.fill_between(x,y[:,1],y[:,2],color=color,alpha=.065)
                ax.scatter(x[-1]+2+i*.7,a['output'][0],color=color,marker=['o','D'][i],s=26)
        ax.set_xticks([14,19,25,x[-1],x[-1]+2.4],['B14','19','25',str(x[-1]),'输出'])
    axes[0].legend(loc='lower left',ncol=2,fontsize=8,frameon=False)
    fig.savefig(R/'turn.png',dpi=152);plt.close(fig)
if __name__=='__main__':
    check_write(R,1<<26)
    S=[read(R/f'{k}_score.json')for k in MODELS]
    curves(S)
    B=[read(R/f'{k}_balance.json') for k in MODELS]
    figure('balance','回补 V 相对回补 Q/K 的优势，随输入幅度变化','正值表示 V 减误更多，负值表示 Q/K 减误更多。两种幅度各用对应的完整响应作参照。',['原始长度','逐层等幅'],['字母指代','同前文直问物名','完全去字母'],[[[c[k] for k in ('original','balanced')] for c in b['cells']]for b in B],'单位为百分点。相同接收者、供体和层位，改变三路余项长度。区间按接收者对重抽，未覆盖其他供体。','',cols=[rust,teal])
    figure('rescue','等幅后，哪一路最能恢复供体差异？','在 B14–25 对每个供体、每一层分别配平 Q、K、V 余项长度。以只留共同方向为基线，比较十一色斜率的平方减误。',['字母指代','同前文直问物名','完全去字母'],['仅 Q','仅 K','仅 V','Q + K','Q + V','K + V'],[[[c['causal'][k]for c in a['cells']]for k in ['Q','K','V','QK','QV','KV']]for a in S],'横线为 80 个接收物体对重抽的 98.33% 区间。联合回补含两条等幅输入，单路指标不能相加。','%')
    for met,name,unit in [('direction','方向预测 · 与实测向量的平均余弦',1),('gain','强度预测 · 相对训练均值的平方减误',100)]:
        figure(met,name,'字母指代新句式，与上轮相同的原长余项定义。只使用训练端点、当前及更早的自然状态。',['V 内容','Q/K 选择'],['词嵌入','hs[8]','hs[14]','错配供体','去接收差异'],[[[a['cells'][0][k][h][met]for k in ('V','QK')]for h in ('embed','h8','h14','wrong','noReceiver')]for a in S],'区间按 80 接收对重抽，三模型两路径调整至 99.17%。错配供体保留接收信息。','%' if unit==100 else '',unit,[teal,rust])
