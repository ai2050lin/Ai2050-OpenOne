"""Static science figure. Does not modify any client resource."""
from p4790_donors import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4790')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})
import csv
d=list(csv.DictReader((atlas/'replication.csv').open(encoding='utf-8-sig')))
fig,(a,b)=plt.subplots(1,2,figsize=(12,5.35),gridspec_kw=dict(width_ratios=[1,1.3]))
fig.subplots_adjust(left=.08,right=.962,bottom=.27,top=.73,wspace=.29)
fig.text(.036,.897,'第 1925 号单元如何影响“花”和“植物”的竞争？',fontsize=17,weight='bold')
fig.text(.036,.817,'GLM B36   /   旧材料去除两例后，294 个名字、328 行语境，每行两种问法。重复名称与改写均保留。',color='#486076',fontsize=10.6)
a.set_title('门控大小随物体组变化',loc='left',pad=15)
b.set_title('激活符号与分差作用同向 655 / 656 次',loc='left',pad=15)
rng=np.random.default_rng(4790)
for ax in (a,b):ax.axhline(0,lw=.8,c='#8a99ab',zorder=0)
b.axvline(0,lw=.8,c='#8a99ab',zorder=0)
for j,label in enumerate(['其他材料','花卉']):
    z=[x for x in d if (x['value']=='flower')==bool(j)]
    gate=[float(x['gate'])for x in z]
    color=['#5077a0','#008373'][j]
    a.scatter(j+rng.uniform(-.22,.22,len(gate)),gate,s=15,alpha=.48,c=color,edgecolors='none')
    a.hlines(np.median(gate),j-.29,j+.29,lw=2.6,color='#172e45')
    b.scatter([float(x['z'])for x in z],[float(x['effect'])for x in z],s=20,alpha=.64,c=color,edgecolors='none',label=label)
a.set(xticks=[0,1],xticklabels=['其他材料','花卉'],ylabel='SiLU(Gate)',xlim=(-.5,1.5))
b.set(xlabel='单元激活 z = SiLU(Gate) × Up',ylabel='原分差 − 撤除该单元后的分差')
b.legend(loc='upper left',frameon=False)
b.annotate('反例  primrose',xy=(2.3154,-.06706),xytext=(2.7,-.23),color='#ad492e',arrowprops={'arrowstyle':'->','color':'#ad492e'})
fig.text(.036,.064,'分差取 flower 分数减 plant 分数。绝大多数非花卉的作用接近零。单独撤除 1925 只改变 2 次全词表首选。',color='#455c73')
fig.savefig(R/'unit.png',dpi=130)
