"""Offline static scientific exhibits, no client integration."""
from p4744_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4744')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':130})
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
palette=['#087166','#B35427','#335393']
data=[read(R/f'{k}_metrics.json')for k in MODELS]
fig,axes=plt.subplots(2,3,figsize=(12,6.8),height_ratios=[1,.85])
lab=['本身','真别名','第三物','独立+','独立−']
for j,(k,v)in enumerate(zip(MODELS,data)):
    ax=axes[0,j];mat=np.array(v['corr'])
    ax.imshow(mat,cmap='GnBu',vmin=0,vmax=1)
    ax.set_xticks(range(5),lab,fontsize=9);ax.set_yticks(range(5),lab,fontsize=9)
    ax.tick_params(length=0);ax.set_title(names[j],fontsize=12,pad=7)
    for i in range(5):
        for t in range(5):ax.text(t,i,f'{mat[i,t]:.2f}',ha='center',va='center',color='white'if mat[i,t]>.56 else '#18344c')
    ax=axes[1,j];u=v['qual']['all'];q=read(R/f'{k}_geometry.json')['all']
    x=np.array([q['isometry'],u['adv'][2],u['adv'][3],u['components'][0],u['components'][1]])*100
    labels=['保角估算*','自由读取','固定 Gate','其中平行','其中正交']
    ax.barh(range(5),x,color=['#8796a2',palette[0],palette[1],palette[2],'#7C5295'],height=.54)
    ax.set_yticks(range(5),labels,fontsize=9);ax.invert_yaxis()
    ax.set_xlim(-1.2,25);ax.set_xticks([0,5,10,15,20]);ax.axvline(0,lw=.7,c='#53636d')
    ax.tick_params(length=0,labelsize=9)
    for i,t in enumerate(x):ax.text(max(0,t)+.3,i,f'{t:+.2f}',va='center',fontsize=9)
fig.subplots_adjust(left=.09,right=.986,bottom=.122,top=.85,wspace=.4,hspace=.46)
fig.text(.025,.945,'五方向增益相关性与等能量下的跨名恢复',fontsize=16,weight='bold')
fig.text(.025,.90,'上排　每模型 3,328 个接收状态，数值为各方向增益 λ 的相关系数。独立正反来自同一物对。',fontsize=10)
fig.text(.025,.445,'下排　真别名相对同色第三物的优势（占删除误差的百分点）。平行与正交两项之和为固定 Gate 后的优势。',fontsize=10)
fig.text(.025,.035,'* 保角估算用了后五层入口夹角与实测输出长度，仅为事后参照。三模型共同答对的 34 组中，删除未改变赢家。',fontsize=10)
fig.savefig(R/'gain.png',dpi=145)
