"""Offline static scientific exhibits, no client integration."""
from p4741_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4741')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':130})
names=['Qwen 9998','GLM 8436','Llama 7726'];p=['#08766a','#bb4e1f','#3658a7']
data=[read(R/(tag+'_metrics.json'))for tag in MODELS]
fig,A=plt.subplots(2,2,figsize=(12.7,7.9));fig.subplots_adjust(top=.84,left=.065,bottom=.11,right=.98,wspace=.19,hspace=.44)
fig.suptitle('同一格式变化如何产生个体差异    P4741  ·  每模型 320 对物体',fontsize=15,y=.98,fontweight='bold')
for ax in A.flat:
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True);ax.axhline(0,color='#8a98a2',lw=.8)
for j,r in enumerate(data):
    def bars(ax,vals):
        ax.bar(np.arange(len(vals))+(j-1)*.26,np.array(vals)*100,width=.24,color=p[j],label=names[j])
    bars(A[0,0],[r['effects'][k]['within']for k in ['shared','swapKV','swapX','swapBoth']])
    bars(A[0,1],[r['effects']['shared']['within']]+[r['branch'][k]['toTarget']['within']for k in ['att','mlp','rms','both']])
    A[1,0].plot(range(3),[100*r['early'][str(k)]['format']['within']for k in [0,8,14]],marker='os^'[j],color=p[j],lw=2)
    bars(A[1,1],[r['dose'][k]['all']['strict']/r['dose'][k]['all']['events'] for k in ['hs14','trueS','trueD','linear']])
for ax,title,labels in zip(A.flat,['四格交换后的个体响应减误率 (%)','后五层固定分支后的个体响应减误率 (%)','在深层干预前预测个体响应，减误率 (%)','越界档位与前后赢家全部命中率 (%)'],[
    ['原配','只换 KV','只换末位','两者均换'],['原配','固定注意力','固定 MLP','固定 RMS 尺度','两支均固定'],['嵌入','hs[8]','hs[14]'],['提前预测','给真实斜率','给真实起点','两者均给']]):
    ax.set_title(title,pad=9);ax.set_xticks(range(len(labels)),labels,fontsize=9)
fig.legend(*A[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,.944))
fig.text(.5,.025,'前三图扣除同问法均值，负值代表比零残差更差。右下图分母为各模型实际越界事件，后三组提供真实深层读数，仅作诊断。',ha='center',fontsize=10)
fig.savefig(R/'cross.png');plt.close(fig)
