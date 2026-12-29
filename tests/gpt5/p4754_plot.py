from p4754_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4754')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':10,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':135})

a=read(R/'conclusion.json')
fig,axs=plt.subplots(2,2,figsize=(12.6,8.1))
fig.subplots_adjust(left=.075,right=.975,bottom=.13,top=.835,hspace=.55,wspace=.24)
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
colors=['#2164a1','#ba561e','#008376']
for ax,title,labs in zip(axs.flat,['词义分差优势    真词减 it，logit','深层乘积预测    相对均值的误差降幅，%','新物体的四属性救援    KL × 1000','GLM 质地    独有群的方向与幅度，KL × 1000'],
        [['近 · 有效在前','近 · 有效在后','远 · 有效在前','远 · 有效在后'],['嵌入','hs8','hs14','hs14 类内'],['双删','均值','hs14','错位预测'],['只换幅度','只换方向','两者同换','两单项之和']]):
    ax.set_title(title,loc='left',pad=12);ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
    ax.set_xticks(range(len(labs)),labs)
for i,(k,s)in enumerate(a['scores'].items()):
    c=colors[i];x=(i-1)*.24
    axs[0,0].bar(np.arange(4)+x,np.array(s['role']['delta']['cells']).flatten(),width=.23,label=names[i],color=c)
    vals=s['tests']['all']['relative'][1:4]+[a['posthoc'][k]['specific']['reduction'][3]]
    axs[0,1].bar(np.arange(4)+x,np.array(vals)*100,width=.23,color=c)
    axs[1,0].bar(np.arange(4)+x,np.array(s['tests']['all']['kl'])[[6,7,10,11]]*1000,width=.23,color=c)
for i,key in enumerate(['texture','bridge']):
    v=a['scores']['glm']['tests'][key]['kl']
    x=axs[1,1].bar(np.arange(4)+(i-.5)*.36,np.array([v[17],v[16],v[19],v[17]+v[16]])*1000,
        width=.35,color=['#ba561e','#ecb586'][i],label=['新物体','上轮物体'][i])
    axs[1,1].bar_label(x,fmt='%.1f',padding=2,fontsize=9)
axs[1,1].set_ylim(0,115);axs[1,1].legend(frameon=False,loc='upper left',fontsize=9)
fig.legend(*axs[0,0].get_legend_handles_labels(),frameon=False,ncol=3,loc='upper right',bbox_to_anchor=(.98,.975))
fig.text(.04,.94,'P4754    物体身份、提示顺序与激活救援',fontsize=16,weight='bold')
fig.text(.04,.897,'上排左为 32 对提示 × 2 个目标词的角色交换。上排右与下排左为 32 类 128 个新物体的四属性测试。',fontsize=10)
fig.text(.04,.04,'KL 越小，下一词分布越接近自然输出。类内降幅为事后去掉各类均值后的比较。右下只换独有群，保留共享群原值。',fontsize=10)
fig.savefig(R/'paths.png')
