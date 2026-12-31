"""Research figure. Actual averaged activation by stimulus and selector-only paired effect."""
from p4774_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4774')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,
 'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold'})
q=read(R/'conclusion.json')['results'];d=read(R/'select_conclusion.json')
fig,ax=plt.subplots(1,2,figsize=(12,5.1),dpi=120)
fig.subplots_adjust(left=.145,right=.95,top=.72,bottom=.22,wspace=.57)
fig.text(.04,.9,'B31 / 7212    ·    同一个词元的三种作用',weight='bold',fontsize=18)
fig.text(.04,.82,'Llama-3.1-8B    /    左侧每格 96 条提示。右侧固定两句话，只换选择词 A 或 B，按 48 个句对计算 95% 区间。',fontsize=11)
a,b=ax;a.set_title('主试    /    Up 均值',loc='left',pad=14)
a.set_yticks([3,2,1,0],['非音乐，未写 music','非音乐，标签含 music','音乐，未写 music','音乐，候选含 music'])
b.set_title('双句补测    /    选音乐减选非音乐的 Up',loc='left',pad=14)
b.set_yticks([2,1,0],['music 在候选行','在第一句标签','在第二句标签'])
for n,(f,c) in enumerate([('country','#08786f'),('rock','#a54118')]):
    for k,h in enumerate(['non00','non10','music00','music01']):
        m=q[f]['conditions'][h]['meanUp'];y=3-k+.14-.28*n
        a.barh(y,m,height=.195,color=c,label=f if not k else None)
        a.text(m+(.045 if m>0 else -.045),y,f'{m:+.2f}',color=c,va='center',ha='left'if m>=0 else'right')
    for k in range(3):
        m,l,r=d[f][str(k)]['responses']['up']['clean'];y=2-k+.105-.21*n
        b.errorbar(m,y,xerr=[[m-l],[r-m]],fmt='o'if not n else's',color=c,capsize=4,label=f if not k else None)
        b.annotate(f'{m:+.3f}',(r,y),xytext=(6,0),textcoords='offset points',ha='left',va='center',color=c)
a.set_xlim(-1.20,1.95);a.set_ylim(-.48,3.45)
b.axvline(0,color='#bfd0db',lw=1.2);b.margins(x=.28);b.set_ylim(-.40,2.4)
for t in [a,b]:
    t.tick_params(length=0,pad=6,colors='#19334b');t.set_axisbelow(True);t.grid(axis='x',alpha=.14)
    t.legend(frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(0,-.34))
fig.text(.04,.026,'负值表示内容分支的方向。实际写入还要乘以 SiLU(Gate)，输出效果取决于当时的候选词。',fontsize=9,color='#47647b')
fig.savefig(R/'function.png')
