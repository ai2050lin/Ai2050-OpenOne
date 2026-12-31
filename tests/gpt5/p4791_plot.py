"""Static science figure. Does not modify any client resource."""
from p4791_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4791')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})
fig=plt.figure(figsize=(12,5.65));a,b=fig.subplots(1,2,gridspec_kw={'width_ratios':[1,1]})
fig.subplots_adjust(left=.114,right=.953,top=.704,bottom=.25,wspace=.34)
fig.text(.035,.9,'同一批花卉换个问法，门控仍强，写入方向却会变',fontsize=17,weight='bold')
fig.text(.035,.82,'GLM-4-9B  /  B36 第 1925 号单元      每行同一批 36 个花卉名。左图另含非花卉组 81 个名字，用途问句含 65 个。',fontsize=10,color='#4c6176')
data=byitem(R);nat=read(R/'natural.json');pos=np.arange(4)
col='#167472';alt='#bd5d35'
for ax in [a,b]:
    ax.set_ylim(3.55,-.6);ax.set_yticks(pos,['类别填空','类别问答','颜色问答','用途问答'] if ax==a else ['']*4)
    ax.tick_params(length=0);ax.grid(axis='x',color='#e1e8ed');ax.set_axisbelow(True)
a.set_title('Gate 区分花卉组的能力（AUC）',loc='left',pad=19)
a.axvline(.5,color='#7d8e9b',ls='--',lw=1)
for y,d in enumerate(nat):
    x=d['gate'][0];z=d['ctrlGate'][0]
    a.plot([x,z],[y,y],color='#c7d3de',lw=2)
    a.scatter([x,z],[y,y],s=58,color=[col,'#7e8c99'],zorder=3)
    a.text(x-.034,y-.145,f'{x:.3f}',ha='right',color=col,weight='bold')
    a.text(z-.024,y+.05,f'{z:.3f}',ha='right',color='#637584')
a.set_xlim(.29,1.028);a.set_xticks([.3,.5,.7,.9,1]);a.set_xlabel('绿色为 1925，灰色为对照 7888，虚线为随机水平',labelpad=11,fontsize=9.5)
b.set_title('花卉组乘积激活 z 的正负分布',loc='left',pad=19)
for y in pos:
    vals=np.array([x['raw']['z'] for x in pick(data,y)if x['raw']['group']=='flower'])
    jit=np.random.default_rng(4791+y).uniform(-.2,.2,size=len(vals))
    b.scatter(vals,y+jit,c=np.where(vals>0,col,alt),s=21,alpha=.78,lw=0)
    b.text(22,y+.04,f'{sum(vals<0)}/36 为负',ha='right',color=alt,fontsize=10)
b.axvline(0,color='#8795a4',lw=1);b.set_xlim(-6,22.5);b.set_xticks([-4,0,4,8,12])
b.set_xlabel('每点一个名字。橙色为负写入，绿色为正写入',labelpad=11,fontsize=9.5)
fig.text(.035,.049,'行为边界    452 道新题中单独消融改变首选 3 次。上游联合消融改变的 21 条完整短答中，仅恢复 1925 救回 1 条。',fontsize=10.1,color='#344d66')
fig.savefig(R/'figure.png',dpi=145)
