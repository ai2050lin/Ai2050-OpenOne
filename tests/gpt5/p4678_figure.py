"""Scientific atlas. Common layer axes, untranslated native indices in trace.npz."""
from p4678_metrics import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4678_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.edgecolor':'#b0bec8','text.color':'#1d3445','axes.labelcolor':'#415361','ytick.color':'#415361','xtick.color':'#415361'})
pal=['#19787a','#aa5523','#765899','#3162b3']
fig,axs=plt.subplots(3,2,figsize=(11,9))
fig.subplots_adjust(top=.866,left=.083,right=.976,bottom=.105,hspace=.55,wspace=.21)
fig.text(.05,.945,'从句末状态到共同操作，再到个体颜色响应',fontsize=18,weight='bold')
fig.text(.05,.904,'P4678    /    两种干扰顺序的词数、焦点候选位置和回答末尾相同。顺序随问法改变，角色由文本指定。',fontsize=10)
for j,(tag,title) in enumerate(zip(models,['Qwen3-14B','GLM-4-9B'])):
    x=read(B/f'{tag}_metrics.json')
    a,b,c=axs[:,j]
    for k,(color,label) in enumerate(zip(pal,['短问','等长无干扰','目标在后','目标在前'])):
        a.plot(np.arange(29),np.array(x['trace'])[:29,k],lw=2,c=color,label=label)
    a.set_title(title,loc='left',weight='bold')
    a.axvspan(24,28,color='#325a7e',alpha=.07)
    a.set(xlim=(0,28),xticks=[0,4,8,14,20,24,28],ylabel='沿共享方向的内外差',xlabel='状态层 hs    /    阴影为注意力钳制段')
    a.legend(ncol=2,loc='upper left',frameon=False,fontsize=9)
    for k,label in enumerate(['目标在后','目标在前']):
        z=[x['forecast']['joint'+str(d)]['focus'][2+k] for d in depths]
        b.plot(range(4),np.array(z)[:,0]*100,c=pal[2+k],marker='o',label=label,lw=2)
    b.axhline(50,c='#9f9f9f',ls=':')
    b.set(ylim=(-5,105),xticks=range(4),xticklabels=['嵌入','hs[4]','hs[8]','hs[14]'],ylabel='操作方向正确率（%）',xlabel='只用单条输入预测    /    虚线为 50%')
    b.legend(frameon=False,ncol=2,loc='lower center')
    z=x['interventions']['both']
    data=[x['behavior']['both']['direct']]+[[x['behavior']['both']['direct'][0]-z[k]['Dloss'][0]] for k in ('cut','partial','sham','restored')]
    for k,y1 in enumerate(data):
        value=y1[0]
        c.bar(k,value,color=[pal[0],pal[1],pal[3],'#8796a7',pal[0]][k],width=.6)
        c.annotate(f'{value:.3f}',(k,value),xytext=(0,4),textcoords='offset points',ha='center')
    c.margins(y=.24)
    c.set(xticks=range(5),xticklabels=['自然','钳注意力','补共享方向','补随机方向','全恢复'],ylabel='内外颜色分差信号 D')
    for ax in (a,b,c):
        ax.grid(axis='y',alpha=.15)
        ax.set_axisbelow(True)
fig.text(.052,.032,'上、中    160 个名称。下    106 个内外异色名称，合并两种干扰顺序。补回量由自然轨迹计算，仅用于机制诊断。',fontsize=9)
fig.savefig(B/'atlas.png',dpi=135)
fig,axes=plt.subplots(1,2,figsize=(10.8,3.95))
fig.subplots_adjust(top=.77,bottom=.23,left=.08,right=.966,wspace=.22)
fig.text(.048,.898,'同一操作进入 B28 后，个体响应差异由哪些路径承担？',fontsize=16,weight='bold')
for ax,tag,title in zip(axes,models,['Qwen3-14B','GLM-4-9B']):
    x=read(B/f'{tag}_metrics.json')['branches']
    for i,key in enumerate(['residual','attn','gate','up']):
        v,lo,hi=np.array(x[key]['share'])*100
        ax.errorbar(i,v,yerr=[[v-lo],[hi-v]],color=pal[i],fmt='o',capsize=4,lw=2)
        ax.annotate(f'{v:+.1f}%',(i,hi),xytext=(0,6),textcoords='offset points',ha='center')
    ax.axhline(0,lw=.8,color='#9b9b9b')
    ax.margins(y=.28)
    ax.set(xlim=(-.5,3.5),xticks=range(4),xticklabels=['其余路径','注意力','Gate','Up'],ylabel='有符号投影份额（%）')
    ax.set_title(title,loc='left',weight='bold')
fig.text(.047,.052,'同语言同格扣除共同响应，按 40 组重抽 97.5% 区间。其余路径含残差和 B29–39 后续计算。负值表示抵消。',fontsize=9)
fig.savefig(B/'parts.png',dpi=135)
fig,axs=plt.subplots(1,2,figsize=(10.6,4.0))
fig.subplots_adjust(top=.78,bottom=.24,left=.075,right=.97,wspace=.18)
fig.text(.055,.90,'同一方向改用固定幅度，能多切换多少答案？',fontsize=16,weight='bold')
for tag,title,ax in zip(models,['Qwen3-14B','GLM-4-9B'],axs):
    x=read(B/f'{tag}_metrics.json')
    f=read(B/f'{tag}_dose.json')['joint14']
    t=x['interventions']['both']
    for i,(name,vals,den,color) in enumerate([
        ('切到对面正确颜色',[x['both']['baseline'],t['predict']['flips'],f['hits'],t['oracle']['flips']],424,pal[0]),
        ('原答对的同色题受损',[0,t['predict']['same_damage'],f['same_hurt'],t['oracle']['same_damage']],t['predict']['same_base'],pal[1])]):
        loc=np.arange(4)+.37*i-.185
        ax.bar(loc,np.array(vals)/den*100,width=.35,color=color,label=name+' / '+str(den))
        for xx,val in zip(loc,vals):
            ax.annotate(str(val),(xx,val/den*100),textcoords='offset points',xytext=(0,4),ha='center')
    ax.set(ylim=(0,83),ylabel='各自分母内的比例（%）',xticks=range(4),xticklabels=['不动','预测幅度','固定幅度*','给定符号'])
    ax.set_title(title,loc='left',weight='bold')
    ax.legend(frameon=False,fontsize=8.5,loc='upper left')
fig.text(.052,.061,'柱上为题数。* 事后用预测符号选取已实测的正负单位干预。最后一组由实验者指定正确符号。',fontsize=9)
fig.savefig(B/'switch.png',dpi=135)
