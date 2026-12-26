"""Scientific figure for local audit, no UI dependencies."""
from p4651_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4651_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.unicode_minus':False})
fig,axs=plt.subplots(2,2,figsize=(13,8.2))
fig.subplots_adjust(hspace=.57,wspace=.24,left=.075,right=.97,top=.84,bottom=.14)
fig.text(.047,.94,'首层共同学习能否区分同属、同色的两株花？',fontsize=20,weight='bold',color='#162D43')
fig.text(.048,.890,'P4651    /    32 科、64 个教学方向    /    仅修改学名输入行与首层注意力 Q、K、V 投影    /    不写回模型',fontsize=11,color='#3b556b')
for j,(tag,name,color) in enumerate(zip(sys.argv[1:],['Qwen3-14B','GLM-4-9B'],['#14776d','#bd5819'])):
    data=read(L/(tag+'_plant.json'))
    v=read(L/(tag+'_plant_function.json'))
    cases=[('首步嵌入梯度沿总方向的投影占比（%）',['残差','Q','K','V'],np.array(data['proj'])*100),
           ('去掉该路回传后，教学分差增益减少多少',['去 Q','去 K','去 QK','去 V','仅残差'],np.array([data['contrast'][k][0]for k in ['dropQ','dropK','dropQK','dropV','dropAll']])),
           ('联合学习两步后，新颜色分差的变化',['教学原问','换问法','真俗名','叶色','错物学名','错物俗名'],np.array(v['f']['joint']['d'])),
           ('同一预算下，真俗名相对错物俗名的增益',['只学嵌入','只学投影','独学重组','共同学习'],np.array([v['f'][k]['aliasLessOther'] for k in ['eqE','eqW','eqInd','eqJ']]))]
    for ax,(title,labels,yy) in zip(axs.flat,cases):
        ax.set_title(title,loc='left',fontsize=13,color='#183449',pad=13)
        pos=np.arange(len(labels))+(j-.5)*.36
        ax.bar(pos,yy[:,0],width=.31,color=color,label=name,zorder=2)
        ax.vlines(pos,yy[:,1],yy[:,2],color='#122f45',linewidth=1.3,zorder=3)
        ax.set_xticks(np.arange(len(labels)),labels,fontsize=10)
        ax.grid(axis='y',color='#dbe2ea',alpha=.8,zorder=0)
        ax.axhline(0,color='#526a78',linewidth=1)
        ax.tick_params(length=0,pad=6)
        ax.spines['bottom'].set_visible(False)
axs[0,0].legend(frameon=False,loc='upper left',fontsize=10)
fig.text(.06,.04,'细线为科级配对重抽的 95% 区间。分差指目标色分数减去其余十色的 logsumexp。各面板纵轴不同，投影占比不代表因果份额。',fontsize=10,color='#3b556b')
fig.savefig(L/'results.png',dpi=145)
