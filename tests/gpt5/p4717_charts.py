"""Offline, publication-style interval plots. No client code."""
from p4717_score import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4717_fonts'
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


if __name__=='__main__':
    check_write(R,1<<26)
    S=[read(R/f'{k}_score.json') for k in MODELS]
    figure('rescue','个体余项通过哪条路径恢复十一色响应？','新句式 × 独立供体组   /   固定接收起点，比较相对只用共同方向的平方误差下降率。负值表示误差增大。',['余项救援减误率'],['回补一半','只回补 V','只回补 Q、K','等幅错物','等幅乱序'],[[[s['cells'][1][2]['rescue'][k]] for k in ['half','V','QK','wrong','noise']] for s in S],'横线为 80 对接收者配对重抽的 98.33% 区间。各路单独回补的得分不相加。','%')
    rows=[(0,0),(0,1),(1,0),(1,1),(0,2),(1,2)]
    figure('forecast','换供体与换句式，特殊交互还可预测吗？','先扣掉接收者与供体各自的平均响应。预测只用自然前向至 hs[14] 的状态及上轮训练集。',['相对零交互的减误率'],['旧句 × 旧组','旧句 × 上轮组','新句 × 旧组','新句 × 上轮组','旧句 × 独立组','新句 × 独立组'],[[[s['cells'][j][u]['pred']['h14']] for j,u in rows] for s in S],'最后一行为主检验。区间只反映接收者抽样变化，供体每组固定四对。','%',cols=[blue])
    figure('interaction','只看接收者与供体的特殊交互','新句式 × 独立组   /   在双中心化的十一色响应上，比较各条件对完整交互的恢复程度。',['交互减误率'],['只回补 V','只回补 Q、K','换用旧共同方向','两路相加','半量外推'],[[[s['cells'][1][2]['interaction'][k]]for k in ['V','QK','anchor','additive','doubleHalf']]for s in S],'每路都使用实测干预响应。换用旧共同方向时保留原余项。这些结果不计入提前预测。','%',cols=[violet])
