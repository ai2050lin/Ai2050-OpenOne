from p4795_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4795')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})
data=read(R/'stats.json')
rows={r['arm']:r for r in data['counts'] if r['scope']=='fruit'}
answers={r['arm']:r for r in csv.DictReader((atlas/'responses.csv').open(encoding='utf-8-sig')) if r['seq']=='12'}
fig,(a,b)=plt.subplots(1,2,figsize=(12.7,5.9))
fig.subplots_adjust(left=.16,right=.96,top=.74,bottom=.22,wspace=.60)
fig.text(.035,.90,'阻断物名读取后，哪些路径能恢复原色？',fontsize=18,weight='bold')
fig.text(.036,.835,'P4795    /    GLM-4-9B-Chat-HF     ·     13 个水果各两种问法，合计 26 条配对记录     ·     仅在首个颜色词之前干预',color='#49667a')
keys='natural cut match zOff erase eraseZ only onlyCtrl wideBack'.split()
labels=['原样','单撤 B26 四头','等幅撤对照头','单撤 B36 色群','撤 B14–35 物名项','再补 B36 原色群','只恢复 B26 四头 *','只恢复对照头 *','同物另一问回填 V *']
a.set_title('完整回答中保留原色的条数',loc='left',pad=12)
b.set_title('蔓越莓 #12  ·  原词与最强对手的分差',loc='left',pad=12)
b.axvline(0,color='#b2bfcb',lw=1,zorder=0)
for i,k in enumerate(keys):
    c='#0b786f' if k in ['only','wideBack'] else '#607d9a'
    n=rows[k]['held'];a.barh(i,n,color=c,height=.61)
    a.text(n+.35,i,str(n),va='center',weight='bold')
    x=float(answers[k]['margin']);b.barh(i,x,color='#c0683b'if x<0 else c,height=.61)
    b.text(x+(.035 if x>=0 else -.035),i,'%+.2f'%x,va='center',ha='left' if x>=0 else 'right')
for ax in (a,b):
    ax.set_yticks(range(9),labels);ax.set_ylim(8.65,-.65);ax.tick_params(length=0)
    ax.axhline(3.5,color='#d7dfe5',lw=.85)
a.set(xlim=(0,29),xticks=[0,5,10,15,20,26])
b.set(xlim=(-1.85,1.95),xticks=[-1,0,1])
fig.text(.036,.105,'*  补充对照。完整回答按单一颜色词判定。右图原词为带空格的小写 red，竞争者可变，分差为负时首词改变。',fontsize=10)
fig.text(.036,.047,'明确换色的 5 条中，恢复四头救回 4 条，等幅对照救回 0 条。面包果仍答浅棕色。样本不足以确认水果专属路径。',fontsize=10,color='#725334')
fig.savefig(R/'route.png',dpi=155)
