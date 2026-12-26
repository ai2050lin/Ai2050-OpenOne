from p4651_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4651_sourcemap')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.unicode_minus':False})
fig,axes=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
fig.subplots_adjust(left=.14,right=.98,top=.72,bottom=.24,wspace=.14)
fig.text(.035,.89,'同色两株花，哪部分更新能拉开分差？',fontsize=18,weight='bold',color='#142e43')
fig.text(.035,.805,'每次仅保留一类训练来源，分别配平嵌入行和首层 Q、K、V 矩阵的更新范数',color='#344f64')
for i,ax in enumerate(axes):
    data=read(L/('q2_summary.json'if not i else 'g2_summary.json'))
    ax.set_title(['Qwen3-14B','GLM-4-9B'][i],fontsize=12,loc='left',pad=6)
    for j,key in enumerate(['epithetEq','genusEq']):
        for h,(p,col,label) in enumerate([('teach','#14776d','教学对象'),('other','#bd5819','同属另一株')]):
            k=j+.17-.34*h
            val=data[key][p][0]
            ax.barh(k,val,height=.28,color=col,label=label if not j else None,zorder=2)
            ax.text(val+.035,k,'%.3f'%val,va='center',fontsize=10,color='#1d3548')
    ax.set_xlim(0,2.13);ax.set_ylim(-.48,1.46)
    ax.set_yticks([0,1],['仅种加词','仅属名'])
    ax.set_xticks([0,.5,1,1.5,2])
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='x',color='#dbe2ea',linewidth=.7)
    ax.spines['bottom'].set_visible(False)
axes[0].legend(loc='upper left',bbox_to_anchor=(-.3,-.16),ncol=2,frameon=False,fontsize=10)
fig.text(.48,.085,'横轴为目标色对其余十色的平均分差增量，64 个方向',fontsize=10,color='#344f64')
fig.savefig(L/'source.png',dpi=115)
