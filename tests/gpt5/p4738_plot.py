"""Static local figures; no client changes."""
from p4738_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4738')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':128})
p=['#08766a','#c44e26','#3758a0','#8694a1']
names=['Qwen 9998','GLM 8436','Llama 7726']
v=[read(R/f'{t}_results.json')['sets']['all'] for t in MODELS]
fig,axs=plt.subplots(1,2,figsize=(11.8,4.9))
fig.subplots_adjust(top=.75,bottom=.21,left=.095,right=.94,wspace=.39)
fig.suptitle('三格乘法检验与十一色响应恢复   |   P4738',fontsize=16,fontweight='bold',y=.975)
for k,(ax,M,title,legend) in enumerate(zip(axs,[
 [[x['axis']['semantic'][r]for r in ('A','C')]+[x['early']['14']['C']]for x in v],
 [[x['rescue']['both'+r]['gain']for r in ['three','8','14']]for x in v]],
 ['单元交互减误率（相对猜零）','十一色减误率（相对保持双钳）'],
 [['三格单项 A','三格双项 C','hs14 双项 C'],['三格恢复','hs8 恢复','hs14 恢复']])):
    ax.set_title(title,pad=29,fontsize=12)
    for i,(txt,col)in enumerate(zip(legend,[p[2],p[0],p[1]])):
        u=np.arange(3)+.216*(i-1);val=np.array(M)[:,i]*100
        ax.barh(u,val,height=.18,label=txt,color=col)
        for pos,num in zip(u,val):
            ax.text(num+(2 if num>=0 else -2),pos,f'{num:.2f}' if num>99 else f'{num:.1f}',ha='left' if num>=0 else 'right',va='center',fontsize=9)
    ax.set_yticks(np.arange(3),names);ax.invert_yaxis()
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.002),frameon=False,ncol=3,fontsize=8.6,columnspacing=1.3)
    ax.set_xlim(min(-20,np.min(M)*100-20),124);ax.axvline(0,color='#486273',lw=.75)
    ax.set_xlabel('减误率（%）');ax.tick_params(axis='both',labelsize=9,length=0);ax.spines['left'].set_visible(False)
fig.text(.5,.047,'每模型 288 个名称 × 2 种新问法   ·   白黑对比轴来自旧样本   ·   两图分母不同   ·   负值表示误差增加',ha='center',fontsize=10)
fig.savefig(R/'transfer.png')
