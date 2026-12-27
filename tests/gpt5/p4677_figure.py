"""Scientific atlas. Common layer axes, untranslated native indices in trace.npz."""
from p4677_metrics import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4677_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                     'axes.edgecolor':'#b0bec8','text.color':'#1d3445','axes.labelcolor':'#415361','ytick.color':'#415361','xtick.color':'#415361'})
pal=['#19787a','#aa5523','#765899','#3162b3']
fig,axs=plt.subplots(3,2,figsize=(11,8.7))
fig.subplots_adjust(top=.86,bottom=.096,left=.082,right=.97,hspace=.55,wspace=.19)
fig.text(.055,.94,'从句末状态到颜色竞争',fontsize=19,weight='bold')
fig.text(.055,.898,'P4677    /    上两排用 160 个名称，末排只计内外异色的 106 个名称。双指令分别交换角色和部位顺序。',fontsize=10)
for j,(tag,label) in enumerate(zip(models,['Qwen3-14B','GLM-4-9B'])):
    ax,b,c=axs[:,j]
    x=read(B/(tag+'_metrics.json'))
    q=read(B/(tag+'_explore.json'))
    trace=np.load(B/tag[0]/'trace.npz')
    u=np.sqrt(trace['states'][:,1].mean(1))
    for col,k,l in zip(pal,[4,1,2,3],['指令措辞','部位顺序','角色 × 顺序','直接问内外']):
        ax.plot(u[:,k],label=l,c=col,lw=2)
    ax.set_title(label,loc='left',weight='bold')
    ax.set_ylabel('单位状态对比量 RMS')
    ax.set_ylim(0,u[:,:5].max()*1.42)
    ax.legend(fontsize=8,ncol=2,frameon=False,loc='upper left')
    v=np.array(q['trajectory'])
    for col,k,l in zip(pal,[1,2,3,4],['双指令两套','直接问两套','双指令与直接问','扣共同响应后']):
        b.plot(v[:,0],v[:,k],c=col,lw=1.8,label=l)
    b.legend(fontsize=8,ncol=2,frameon=False,loc='lower right')
    b.set(ylabel='末位焦点差方向余弦',ylim=(-.52,1.08))
    for a in [ax,b]:
        a.axvline(28,ls=':',color='#8b939d')
        a.grid(axis='y',alpha=.19)
        a.set(xlim=(0,40),xlabel='状态层 hs   ·   虚线为单次干预入口',xticks=[0,8,14,20,28,34,40])
    vals=[x['all'][4],x['all'][0],x['all'][1],x['all'][5]]
    c.barh(range(4),vals,color=[pal[3],pal[2],pal[2],pal[0]],height=.55)
    c.set_yticks(range(4),['直接四问','指令 A','指令 B','指令八问'])
    for k,count in enumerate(vals):
        c.text(count+1,k,str(count),va='center',weight='bold')
    c.set(xlim=(0,106),xlabel='全部答对的名称数',xticks=[0,25,50,75,106])
    c.invert_yaxis()
    c.axvline(53,ls=':',color='#8b939d')
fig.text(.055,.021,'注    余弦比较同一名称内的变化方向。相似不保证答对。直接问为 What / Which，指令 A 为 Target / Ignore，B 为 Select / Avoid。',fontsize=9)
fig.savefig(B/'atlas.png',dpi=140)
fig,axs=plt.subplots(2,2,figsize=(10.8,6.3))
fig.subplots_adjust(top=.85,bottom=.15,left=.08,right=.975,hspace=.5,wspace=.2)
fig.text(.055,.925,'角色信号离答对还有多远？',fontsize=17,weight='bold')
for j,(tag,label) in enumerate(zip(models,['Qwen3-14B','GLM-4-9B'])):
    a,b=axs[:,j]
    x=read(B/(tag+'_metrics.json'))
    v=np.array(read(B/'boundary.json')[tag]['all'])
    for i,col in enumerate(pal[:2]):
        xs=np.arange(4)+.34*i-.17
        a.bar(xs,v[i,1:],width=.32,color=col,label=['指令 A','指令 B'][i])
        for xx,y in zip(xs,v[i,1:]):
            a.text(xx,y+2,str(y),ha='center')
    a.legend(frameon=False)
    a.set(ylim=(0,110),ylabel='名称数 / 106',xticks=range(4),xticklabels=['方向正确','超过底色偏向','两色四格全对','十一色全对'])
    a.set_title(label,loc='left',weight='bold')
    for i,(k,col) in enumerate(zip(['ko_common','half','rescue','ko_active','ko_random'],[pal[2],pal[3],pal[0],'#718194','#718194'])):
        u,l,h=x['direct_test']['arms'][k]['loss']
        b.errorbar(i,u,yerr=[[u-l],[h-u]],fmt='o',color=col,capsize=5)
        b.text(i,h+.021,format(u,'.3f') if abs(u)>.0005 else '≈0',ha='center',fontsize=9)
    b.set(ylim=(-.07,.58),xlim=(-.5,4.5),xticks=range(5),xticklabels=['钳制共享群','恢复一半','完全恢复','活跃对照','随机对照'],ylabel='直接问内外分差信号损失')
    b.axhline(0,c='#bdc5cd',lw=.8,zorder=-1)
    b.set_title('B28 末位    /    每群 64 个单元',loc='left',fontsize=10)
fig.text(.05,.04,'上    每套指令需四格均正确，逐步加入固定偏向、顺序效应与其他九色。   下    误差线为配对组重抽 97.5% 区间。',fontsize=9)
fig.savefig(B/'boundary.png',dpi=140)
fig,ax=plt.subplots(2,2,figsize=(11.6,7))
fig.subplots_adjust(top=.85,bottom=.15,left=.075,right=.89,hspace=.43,wspace=.2)
fig.text(.055,.935,'同一层中，哪些头和门控单元对两种问法有响应？',fontsize=17,weight='bold')
fig.text(.055,.89,'蓝色偏向直接问的内外差，红色偏向双指令角色与顺序交互。颜色表示层内份额之差，保留原生编号顺序。',fontsize=10)
for j,(tag,label) in enumerate(zip(models,['Qwen3-14B','GLM-4-9B'])):
    data=np.load(B/tag[0]/'trace.npz')
    for i,(kind,name) in enumerate([('head','全部 Q 头，送入 O 前'),('units','Gate × Up，每 128 个单元一列')]):
        z=data[kind][:,2:4,:].astype(float)
        z/=np.maximum(z.sum(2,keepdims=True),1e-24)
        if i:
            z=z.reshape(40,2,-1,128).sum(3)
        w=z[:,1]-z[:,0]
        a=ax[i,j]
        im=a.imshow(w,cmap='RdBu',aspect='auto',vmin=-.05,vmax=.05,
                    extent=(-.5,data[kind].shape[-1]-.5,39.5,-.5),interpolation='nearest')
        a.set_title(label+'    /    '+name,fontsize=10,loc='left')
        a.set(yticks=[0,8,14,20,28,34,39],ylabel='块 B',xlabel='MLP 单元编号' if i else 'Q 头编号')
bar=fig.colorbar(im,cax=fig.add_axes([.91,.22,.014,.57]))
bar.set_label('响应平方份额之差')
fig.text(.055,.034,'每层、每种对比量分别归一到总和 1。白色可表示两者都弱或份额接近。取色截断在 ±5 个百分点。仅描述激活，未逐头消融。',fontsize=9)
fig.savefig(B/'native.png',dpi=145)

