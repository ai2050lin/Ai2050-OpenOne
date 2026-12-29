from p4753_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4753')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':10,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':135})
a=read(R/'conclusion.json')
fig,axs=plt.subplots(2,2,figsize=(12,7.6))
fig.subplots_adjust(left=.095,right=.97,bottom=.13,top=.84,hspace=.53,wspace=.34)
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
colors=['#1860a0','#c46126','#008376']
for ax,title,labs in zip(axs.flat,['两义都答对的组数  / 192','跨模型的类别关系相关','消融超过等幅对照多少  / 千分之一 KL','双删与异措辞恢复  / 千分之一 KL'],
        [['真词','错词 A','错词 B','it','只给提示'],['嵌入','物名 hs8','末位 hs14','头份额','深层乘积'],['共享群','独有群'],['双删','同属性回填','错属性回填']]):
    ax.set_title(title,loc='left',pad=11);ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True);ax.tick_params(length=0)
    ax.set_xticks(range(len(labs)),labs)
for i,(k,m)in enumerate(a['models'].items()):
    c=colors[i];x=(i-1)*.24
    axs[0,0].bar(np.arange(5)+x,m['natural']['both'],width=.23,label=names[i],color=c)
    edge=[a['geometry'][v]['adjust'][i]for v in ['name0','name8','last14','mass','product0']]
    axs[0,1].plot(range(5),edge,'o-',lw=1.4,ms=5,label=['Q–G','Q–L','G–L'][i],color=['#603997','#9a6721','#576475'][i])
    kl=read(R/(k+'_effects.json'))['kl']['all']
    low=np.array([kl[key]for key in ['shared','unique']])*1000
    axs[1,0].errorbar(np.arange(2)+x,low[:,0],yerr=[low[:,0]-low[:,1],low[:,2]-low[:,0]],fmt='o',color=c,capsize=4)
    axs[1,1].bar(np.arange(3)+x,np.array(kl['kl'])[[7,12,13]]*1000,width=.23,color=c)
axs[0,0].set_ylim(0,192);axs[0,1].legend(frameon=False,ncol=3,loc='lower left',fontsize=8)
axs[1,0].set_xlim(-.55,1.55);axs[1,0].axhline(0,color='#68778a',lw=.85)
fig.legend(*axs[0,0].get_legend_handles_labels(),frameon=False,ncol=3,loc='upper right',bbox_to_anchor=(.98,.978))
fig.text(.05,.944,'P4753    上下文选择与共享参数的功能分工',fontsize=16,weight='bold')
fig.text(.05,.9,'上排左为 48 个新多义词。右为 32 类的跨模型关系，扣除词形、长度和类别加性项。',fontsize=10)
fig.text(.05,.04,'下排为 128 个物体 × 4 属性的全词表效应。误差线按类别重抽 95% 区间。KL 越小，越接近自然输出。仅测首词元。',fontsize=10)
fig.savefig(R/'paths.png')
