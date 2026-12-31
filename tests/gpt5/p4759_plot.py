from p4759_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4759')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':10,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':135})

s=read(R/'conclusion.json')
fig,axes=plt.subplots(2,2,figsize=(13,8.6))
fig.subplots_adjust(left=.075,right=.97,top=.795,bottom=.147,wspace=.24,hspace=.575)
colors=['#11659c','#ae4d26','#007767']
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']

titles=['同一词与场景的交互方向能否跨句式重现？','新词族、新句式下能否提前预测深层方向？','等幅四格修复比各对照多恢复多少？','自由续写与短语排名分别发生了什么？']
for i,(ax,title) in enumerate(zip(axes.flat,titles)):
    ax.set_title(title,loc='left',pad=12)
    ax.grid(axis='y',alpha=.18)
    ax.axhline(0,color='#456078',lw=.8)
    ax.set_axisbelow(True)
def add(ax,x,z,c):
    if z is None:return
    ax.errorbar(x,z[0],yerr=[[z[0]-z[1]],[z[2]-z[0]]],color=c,capsize=3,fmt='o',ms=6)
for j,(k,color) in enumerate(zip(MODELS,colors)):
    a=s['models'][k]
    v=sorted(a['traces'].items(),key=lambda item:int(item[0]))
    ax=axes[0,0]
    y=[(b[-1]['gap'][0] if b[-1]else np.nan)for t,b in v]
    ax.plot(range(len(v)),y,marker='o',color=color,label=names[j],lw=1.9)
    for t,(l,b)in enumerate(v):
        if b[-1]:add(ax,t,b[-1]['gap'],color)
    for h,name in enumerate(['single','four','projected']):
        add(axes[0,1],h+.15*(j-1),a['forecast']['14'][name]['cos'],color)
    for h,name in enumerate(['rescue','vsSingle','vsRandom','vsShift']):
        add(axes[1,0],h+.155*(j-1),a['primary']['ci'][name],color)
    vals=[a['natural']['arms']['flip']['change'],a['natural']['arms']['flip']['sameSense'],a['primary']['arms']['flip']['lost'],a['natural']['n']]
    bars=axes[1,1].bar(np.arange(4)+.25*(j-1),vals,width=.235,color=color)
    axes[1,1].bar_label(bars,padding=3,fontsize=9)
ax=axes[0,0];ax.set_xticks(range(9),['0','4','8','14','20','D−7','D−3','D−1','D']);ax.set_ylabel('末位余弦减错组余弦');ax.set_xlabel('hs 序号（D 为模型块数，0 层无交互方向）')
ax=axes[0,1];ax.set_xticks(range(3),['单句','显式四格','单句后投影']);ax.set_ylabel('hs[14] 预测与真实方向的余弦')
ax=axes[1,0];ax.set_xticks(range(4),['相对受损','相对单句','相对随机','相对错族']);ax.set_ylabel('完整释义分差增量（nat）')
ax=axes[1,1];ax.set_xticks(range(4),['续写变字','变字仍支持','候选失位','明确串义']);ax.set_ylabel('反转后题数（每模型 128 题）');ax.margins(y=.23)
fig.text(.06,.951,'P4759   |   高维方向的可预测性与语义修复',size=19,weight='bold')
fig.text(.06,.90,'留出 32 个词族  ·  每族双词双场景  ·  反转末位 hs[D−3] 的交互分量',size=11)
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,loc='upper right',bbox_to_anchor=(.98,.946),frameon=False)
fig.text(.06,.059,'误差线为按家族重采样的 95% 区间。等幅修复使用真实幅度，仅检验方向。右下四栏可以重叠。',size=10)
fig.text(.06,.027,'候选失位指目标完整释义由领先变为不领先。明确串义要求原文支持目标义，反转后的自由续写明确采用另一场景义。',size=10)
fig.savefig(R/'paths.png',facecolor='white')
plt.close(fig)
fig,axes=plt.subplots(3,4,figsize=(12,9.7))
fig.subplots_adjust(left=.125,right=.9,top=.86,bottom=.11,wspace=.19,hspace=.25)
for r,k in enumerate(MODELS):
    q=np.load(R/f'{k}_relations.npz');at=read(R/f'{k}.json')['at']
    for j,n in enumerate((4,8,14,at)):
        ax=axes[r,j];v=q[f'end_{n}']
        pic=ax.imshow(v,vmin=-1,vmax=1,cmap='RdBu_r',interpolation='nearest')
        ax.set_xticks([0,15,31]);ax.set_yticks([0,15,31]);ax.tick_params(length=2,labelsize=8)
        if not j:ax.set_ylabel(names[r],fontsize=12,labelpad=14)
        if not r:ax.set_title(['hs[4]','hs[8]','hs[14]','hs[D−3]'][j])
        ax.set_xlabel(f'同组均值 {np.diag(v).mean():.3f}    最近邻 {int((v.argmax(1)==np.arange(32)).sum())}/32',fontsize=9,labelpad=1)
fig.colorbar(pic,cax=fig.add_axes([.92,.25,.013,.45]),label='余弦')
fig.text(.064,.952,'跨句式交互方向   |   末位全维余弦矩阵',size=17,weight='bold')
fig.text(.064,.912,'行是句式 A 的 32 个新家族，列是句式 B 的同一批家族。每格独立比较一对四格交互向量。',size=11)
fig.text(.064,.03,'对角线为相同的目标词和场景，仍包含词形。最近邻按有符号余弦计算。词组次序见 relations.md。',size=10)
fig.savefig(R/'matrix.png',facecolor='white')
