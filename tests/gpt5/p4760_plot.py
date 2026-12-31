from p4760_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4760')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':10,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':135})

s=read(R/'conclusion.json')
fig,axes=plt.subplots(2,2,figsize=(13,8.6))
fig.subplots_adjust(left=.075,right=.97,top=.795,bottom=.147,wspace=.24,hspace=.575)
colors=['#11659c','#ae4d26','#007767']
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']

titles=['跨表达方向相似性 · 目标词减去 work','换入另一义后，原义领先分数损失多少？','早期传播和后续重读各分得多少损失？','换入另一义后，哪些路径能恢复分差？']
for ax,title in zip(axes.flat,titles):
    ax.set_title(title,loc='left',pad=12);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);ax.axhline(0,color='#456078',lw=.8)
def mark(ax,x,z,c):
    ax.errorbar(x,z[0],yerr=[[z[0]-z[1]],[z[2]-z[0]]],color=c,capsize=3,fmt='o',ms=6)
for r,(k,col) in enumerate(zip(MODELS,colors)):
    y=s['models'][k];v=y['full']['ci']
    q=[u['word_specific']for u in y['geometry'].values()]
    axes[0,0].plot(range(1,8),[a['same'][0]for a in q[1:]],color=col,label=names[r])
    for j,z in enumerate(q[1:]):mark(axes[0,0],j+1,z['same'],col)
    for ax,labs in [(axes[0,1],['open','blocked','comp']),(axes[1,0],['earlyAvg','lateAvg']),(axes[1,1],['repairKV','repairAcross','repairSpecific'])]:
        for j,n in enumerate(labs):mark(ax,j+(r-1)*.15,v[n],col)
axes[0,0].set_xticks(range(8),['0','1','4','8','14','20','D−3','D']);axes[0,0].set_ylabel('两义差向量的余弦');axes[0,0].set_xlabel('hs 编号（0 层同词差为零）')
axes[0,1].set_xticks(range(3),['允许重读','禁止重读','禁止 − 允许']);axes[0,1].set_ylabel('配对分差损失（nat）')
axes[1,0].set_xticks(range(2),['B8–13 已经传播','B14 起目标词 KV']);axes[1,0].set_ylabel('两种替换顺序的平均贡献（nat）');axes[1,0].set_xlim(-.5,1.5)
axes[1,1].set_xticks(range(3),['原始 KV 回填','跨表达等幅补回','等幅补回胜 work']);axes[1,1].set_ylabel('完整释义分差增量（nat）')
fig.text(.06,.949,'P4760   |   同一个词换了语境，后续位置如何读取？',size=18,weight='bold')
fig.text(.06,.899,'48 个新词  ·  每词两义  ·  四套场景  ·  96 道主测题',size=11)
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,loc='upper right',bbox_to_anchor=(.98,.945),frameon=False)
fig.text(.06,.062,'误差线为按目标词重采样的 95% 区间。右上最后一列为负，表示允许重读时换词位造成的损失更大。',size=10)
fig.text(.06,.028,'分差由完整候选的逐片对数概率计算，独立于自由续写判读。跨表达补回使用同词另一套场景和已知损伤幅度。',size=10)
fig.savefig(R/'paths.png',facecolor='white');plt.close(fig)
fig,ax=plt.subplots(2,3,figsize=(14,8));fig.subplots_adjust(left=.074,right=.966,bottom=.165,top=.827,hspace=.38,wspace=.22)
for r,k in enumerate(MODELS):
    y=s['models'][k];xx=np.array(list(map(int,y['trace'])));z=np.array([u['end']for u in y['trace'].values()])
    for i,a in enumerate(ax[:,r]):
        a.grid(axis='y',alpha=.18);a.set_axisbelow(True)
        if i==0:
            a.axvline(14,color='#8192a6',ls='--',lw=1)
            for n,c,lab in [(1,colors[0],'换词位'),(2,'#7d7796','只禁读'),(3,colors[1],'联合'),(4,colors[2],'换后回填')]:
                a.plot(xx,z[:,n],color=c,label=lab,lw=1.9)
            a.set_title(names[r],loc='left',pad=9)
            a.set_xticks([8,14,20,26,xx[-1]])
        else:
            data=y['extra']['family']
            loss=np.array([a['loss'] for a in data]);blocked=np.array([a['blocked']for a in data])
            a.axhline(0,color='#8192a6',lw=.8);a.axvline(0,color='#8192a6',lw=.8)
            lim=min(loss.min(),blocked.min())-.55,max(loss.max(),blocked.max())+.55
            a.plot(lim,lim,color='#8192a6',lw=.9,ls='--')
            a.scatter(loss,blocked,c=np.where(loss>blocked,'#185a99','#a44623'),s=21,alpha=.76)
            a.set_xlabel('开放重读的损失（nat）')
            for j in {int(loss.argmax()),int((blocked-loss).argmax())}:
                a.annotate(data[j]['word'],(loss[j],blocked[j]),xytext=(-4,5),ha='right'if loss[j]>np.mean(lim)else 'left',textcoords='offset points',fontsize=8)
ax[0,0].set_ylabel('末位相对原样的 RMS 差');ax[1,0].set_ylabel('禁读后的损失（nat）')
fig.text(.06,.939,'逐层传播与逐词例外',size=19,weight='bold')
fig.legend(*ax[0,0].get_legend_handles_labels(),ncol=4,loc='upper right',bbox_to_anchor=(.975,.963),frameon=False)
fig.text(.06,.056,'上排为各模型自身残差单位，横轴为 hs 编号，竖虚线标出禁读起点。下排每点为一个词的两义平均。',size=10)
fig.text(.06,.023,'下排蓝点为重读放大损失，棕点为反向或相同，虚线为两侧相等。接近横轴或纵轴时，不宜只凭单题正负解释机制。',size=10)
fig.savefig(R/'layers.png',facecolor='white')
