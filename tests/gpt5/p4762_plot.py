from p4762_atlas import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4762')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','figure.dpi':120})
data=read(R/'conclusion.json')
fig=plt.figure(figsize=(12,7.1))
fig.text(.05,.933,'一个神经元能改变首选词，但一个群能接替所在层吗？',fontsize=18,weight='bold')
fig.text(.05,.88,'P4762   /   末位原生 MLP 乘积单元   /   模型内独立选群   /   首步全词表',color='#48677d')
spec=fig.add_gridspec(2,2,left=.13,right=.962,top=.788,bottom=.17,hspace=.83,wspace=.46,height_ratios=[.94,1])
colors=['#007871','#4869ac','#b94f2b']
axes=[fig.add_subplot(spec[0,j])for j in range(2)]
for ax,name,label in zip(axes,['vsControl','recovery'],['关闭候选群比关匹配群多损失多少？','仅留候选群能挽回多少整层损失？']):
    ax.axvline(0,color='#8295a5',lw=1)
    for j,(k,r)in enumerate(data.items()):
        m,l,h=r['ci'][name]
        ax.errorbar(m,2-j,xerr=[[m-l],[h-m]],fmt='o',color=colors[j],capsize=4,lw=2)
        ax.text(h+.025*(.75 if name=='recovery'else .25),2-j,f'{m:+.3f}',va='center')
    ax.set_xlim(*((-.62,.31) if name=='recovery'else (-.165,.137)))
    ax.set_ylim(-.52,2.52);ax.set_yticks([2,1,0],['Qwen3','GLM-4','Llama 3.1'])
    ax.set_title(label,loc='left',pad=12);ax.set_xlabel('原首选词的对数概率差（nat）')
ax=fig.add_subplot(spec[1,:]);x=np.arange(3);fp=np.load(R/'qwen/scores.npz')
for j,(arm,lab)in enumerate(zip(['clean','soloOff','trioOff'],['原样','关 9998','关 9998、7339、15287'])):
    vals=100*np.exp(fp['lp'][[1716,1720,1772],A.index(arm)])
    rect=ax.bar(x+(j-1)*.225,vals,.204,label=lab,color=colors[j])
    ax.bar_label(rect,fmt='%.2f',padding=2,fontsize=9)
ax.set_xticks(x,['snow  雪','lightning  闪电','cabinet  柜子'])
ax.set_ylabel('首步 white 概率（%）');ax.set_ylim(0,67)
ax.set_title('Qwen3 B34   /   相同颜色问法，三个原本首选 white 的实例',loc='left',pad=9)
ax.legend(loc='upper right',ncol=3,frameon=False)
fig.text(.05,.077,'上图每模型 512 条留出前缀，误差线为配对抽样 95% 区间。Llama 仅留群平均恢复 23%，三模型均未达到 50% 门槛。',fontsize=10)
fig.text(.05,.034,'下图为另列的迁移样本。闪电关单元后首选变为下划线，关三单元后变为 blue。候选群、历史三单元和上游路径分开检验。',fontsize=10)
fig.savefig(R/'paths.png')
