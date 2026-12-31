from p4757_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4757')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':10,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':135})

s=read(R/'conclusion.json')
fig,axes=plt.subplots(2,2,figsize=(13,8.6))
fig.subplots_adjust(left=.075,right=.97,top=.825,bottom=.147,wspace=.24,hspace=.575)
colors=['#11659c','#ae4d26','#007767']
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
titles=['真词相对同场景错词的响应优势','两场景均选对目标词义的组数（共 64 组）','旧群消融对内容选择的影响','选剂量后对较弱场景分差的改善']
for i,(ax,title,labs) in enumerate(zip(axes.flat,titles,[['0','8','14','20','倒七','倒三','末块前','输出'],
        ['原词','真实错词','占位 it'],['原样减受损','超过等幅组','超过错词','超过 it'],
        ['相对受损','相对错位','相对随机','相对反向']])):
    ax.set_xticks(range(len(labs)),labs)
    ax.set_title(title,loc='left',pad=14);ax.grid(axis='y',alpha=.21);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
    ax.axhline(0,color='#748796',lw=.75)
    if i>1:ax.set_xlim(-.48,3.48)
for j,(key,v) in enumerate(s['scores'].items()):
    color=colors[j];offset=(j-1)*.232
    u=np.array([p['vsWrong']for p in v['lens'].values()])
    axes[0,0].plot(u[:,0],color=color,label=names[j],marker=['o','s','^'][j],markersize=5,lw=1.75)
    axes[0,0].fill_between(np.arange(len(u)),u[:,1],u[:,2],color=color,alpha=.08)
    bars=axes[0,1].bar(np.arange(3)+offset,[p['double']for p in v['controls']],.22,color=color)
    axes[0,1].bar_label(bars,padding=4,fontsize=9)
    for ax,cols in zip(axes[1],[['damage','vsControl','moreWrong','moreIt'],['gain','shuffle','random','reverse']]):
        arr=np.array([v['ci'][c]for c in cols])
        ax.errorbar(np.arange(4)+offset,arr[:,0],yerr=abs(arr[:,1:]-arr[:,:1]).T,fmt=['o','s','^'][j],capsize=3,lw=1.4,color=color)
axes[0,1].set_ylim(0,70)
fig.legend(*axes[0,0].get_legend_handles_labels(),frameon=False,ncol=3,loc='upper right',bbox_to_anchor=(.975,.962))
fig.text(.04,.93,'P4757    共同首词元之后，旧群能否改变词义选择？',fontsize=16,weight='bold')
fig.text(.04,.875,'留出 32 个多义词，各用两种句式。两个候选均先给定 particular。只按下一内容词的对数概率差计算响应，句号另计。')
fig.text(.04,.062,'左上仅输出点使用最终分数，其他点为中间层近似读出。右上更换物名，沿用原候选。右下的选量包含零剂量。')
fig.text(.04,.032,'阴影与误差棒为按词或互换词对重采的 95% 区间。下排各自使用独立纵轴。若区间跨过零，不能确认该方向的平均效应。')
fig.savefig(R/'paths.png')
