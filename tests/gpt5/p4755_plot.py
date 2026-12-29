from p4755_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4755')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':10,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':135})

r=read(R/'conclusion.json')
fig,ax=plt.subplots(2,2,figsize=(12.8,8.3))
fig.subplots_adjust(left=.075,right=.97,top=.826,bottom=.135,wspace=.23,hspace=.53)
keys=['last8','last14','last20','lastroute','lastdeep','product0','product3']
labels=[['方向正确','双向选对','真词独中'],['8','14','20','选头层','倒四层','原乘积','受损乘积'],
        ['双组阻断','钳注意力','钳 MLP','同时钳制'],['对阻断','对错位','对等幅随机']]
titles=['标准布局   角色互换的 128 组词义','跨语序角色位移   去布局均值后的余弦','并行路径   首词分布偏差 KL × 1,000','联合预测   对照减预测的 KL × 1,000']
for a,names,title in zip(ax.flat,labels,titles):
    a.set_xticks(range(len(names)),names);a.tick_params(length=0,pad=6)
    a.set_title(title,loc='left',pad=12);a.set_axisbelow(True);a.grid(axis='y',alpha=.21)
    a.axhline(0,color='#708293',lw=.7)
for j,(k,s)in enumerate(r['scores'].items()):
    color=['#22669d','#b65020','#00806d'][j];off=(j-1)*.24
    t=s['natural'];u=s['tests']['sense']
    bars=ax[0,0].bar(np.arange(3)+off,[r['exploratory'][k]['positive'],t['nBase'],t['extra']],.22,
        label=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B'][j],color=color)
    ax[0,0].bar_label(bars,padding=3,fontsize=9)
    vals=np.array([r['roleGeometry'][k]['states'][g]['order'] for g in keys])
    ax[0,1].plot(vals[:,0],color=color,marker=['o','s','^'][j],lw=1.8,markersize=5)
    ax[0,1].fill_between(range(7),vals[:,1],vals[:,2],color=color,alpha=.09)
    ax[1,0].bar(np.arange(4)+off,1000*np.array(u['kl'])[[3,5,6,7]],.22,color=color)
    v=1000*np.array([u['gap'][h]for h in ['vsAB','vsShuffle','vsRandom']])
    ax[1,1].errorbar(np.arange(3)+off,v[:,0],yerr=abs(v[:,1:]-v[:,:1]).T,fmt='o',capsize=4,lw=1.5,color=color)
ax[0,0].set_ylim(0,149)
ax[1,1].set_xlim(-.5,2.5)
fig.legend(*ax[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.975,.963),frameon=False,ncol=3)
fig.text(.04,.928,'P4755    语序变化、词义选择与神经元群救援',weight='bold',fontsize=16)
fig.text(.04,.878,'同一词交换包含与排除的主题。左上从方向正确到双向选对，再排除占位词 it 也能双中的情况。其余各图使用 1,024 题。')
fig.text(.04,.045,'阴影与误差棒按 32 个主题对重采样。右下正值表示下一词分布更接近原模型。完整释义另按 256 题的正确分差检验。')
fig.savefig(R/'paths.png')
