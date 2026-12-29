"""Offline static scientific exhibits, no client integration."""
from p4742_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4742')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':130})
names=['Qwen 9998','GLM 8436','Llama 7726'];p=['#08766a','#bb4e1f','#3658a7']
data=[read(R/(tag+'_metrics.json'))for tag in MODELS]
fig,axs=plt.subplots(2,2,figsize=(12,7.7))
fig.subplots_adjust(top=.84,left=.075,bottom=.12,right=.98,wspace=.22,hspace=.44)
fig.suptitle('颜色怎么排，名称能否互换？    P4742   ·   每模型 392 对同色物体',fontsize=15,y=.987,fontweight='bold')
for ax in axs.flat:
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
for j,d in enumerate(data):
    ax=axs[0,0]
    levels=[0,8,14]
    ax.plot([0,1,2],[100*d['early'][str(k)]['rank']for k in levels],label=names[j],marker='os^'[j],color=p[j],lw=2.1)
    ax.set_xticks([0,1,2],['词嵌入','hs[8]','hs[14]'])
    ax=axs[0,1]
    lens=d['lens'];x=np.array([int(k)for k in lens if int(k)>=14])
    ax.plot(x,[100*lens[str(k)]['win']/3136 for k in x],color=p[j],lw=2)
    ax.scatter(x[-7],[100*lens[str(x[-7])]['win']/3136],color=p[j],marker='os^'[j])
    ax=axs[1,0]
    ax.bar(np.arange(3)+.24*(j-1),[100*d['cross'][k]['alias'] for k in ['all','daily','botanical']],color=p[j],width=.22)
    ax.set_xticks([0,1,2],['全部','日常物体','同属植物'])
    ax=axs[1,1]
    ax.bar(np.arange(3)+.24*(j-1),[100*d['GU']['gate'],100*d['targetSplit']['gateOfEffect'],100*d['suffixSplit']['gateOfEffect']],color=p[j],width=.22)
    ax.set_xticks([0,1,2],['单元激活差','单元干预净效应','后五层斜率净效应'])
for ax,title in zip(axs.flat,['提前预测 D 的 55 对排序一致率（%）','自然路径逐层读出与最终赢家相同（%）','跨名称补回相对不补回的减误率（%）','Gate 对三个不同量的有符号投影（%）']):
    ax.set_title(title,loc='left',fontsize=11,pad=11)
for ax in axs[1]:ax.axhline(0,color='#67737e',lw=.85)
axs[0,1].set_xticks([14,20,26,32,34,40],['14','20','26','32','34','40'])
fig.legend(loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False)
fig.text(.07,.026,'上右为中间层近似读出，点标目标块入口。下左负值表示误差增大。下右各组分别归一化，Up 为余量，不能跨组相加。',fontsize=10)
fig.savefig(R/'formation.png',dpi=165)
