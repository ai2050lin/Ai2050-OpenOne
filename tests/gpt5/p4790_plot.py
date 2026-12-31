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
fig=plt.figure(figsize=(12,5.65));a,b=fig.subplots(1,2,gridspec_kw={'width_ratios':[1.2,1]})
fig.subplots_adjust(left=.109,right=.95,top=.724,bottom=.235,wspace=.43)
fig.text(.036,.905,'都回答 plant，换入九个单元后，谁更能提高 flower 的分数？',fontsize=16.5,weight='bold')
fig.text(.036,.832,'GLM-4-9B  ·  B36  ·  供体按 type 首词分组，复问沿用原名单。分差为 flower 与 plant 的原始输出分数之差。',color='#446177',fontsize=10.4)
s=read(H/'summary.json')
a.set_title('10 个新受体上的分差优势',loc='left',pad=21,fontsize=12)
b.set_title('蒲公英原句逐字恢复次数',loc='left',pad=21,fontsize=12)
pal=['#116f70','#be6338'];names=['仅换 Gate','仅换 Up','两支一起换']
a.axvline(0,color='#8da3b1',lw=1)
for i,op in enumerate(['gate','up','joint']):
    for f in [0,1]:
        e=s['contrasts'][f'bc{f}{op}'];lo,hi=e['ci'];y=2-i+.15-.3*f
        a.hlines(y,lo,hi,color=pal[f],lw=2)
        a.scatter(e['mean'],y,s=60,c=pal[f],marker='os'[f],zorder=3,label=['type 问法','kind 问法'][f]if i==0 else None)
        a.text(hi+.006,y,'%.3f'%e['mean'],va='center',color=pal[f],fontsize=9.4)
        for z,k in enumerate(['B','C']):
            v=next(x for x in s['rescue'] if x['form']==f and x['row']==0 and x['arm']==op and x['group']==k)
            y=5-i*2-z
            b.barh(y+.15-.30*f,v['original'],height=.225,color=pal[f])
            b.text(v['original']+.14,y+.15-.30*f,str(v['original'])+'/9',va='center',color=pal[f],fontsize=9.3)
a.set(yticks=[2,1,0],yticklabels=names,xlim=(-.026,.205),ylim=(-.48,2.49),xticks=[0,.05,.1,.15,.2])
b.set(yticks=range(5,-1,-1),yticklabels=[v+' · '+k for v in ['Gate','Up','联合']for k in ['花卉','其他植物']],xticks=[0,3,6,9],xlim=(0,10.7),ylim=(-.58,5.58))
for ax in [a,b]:
    ax.tick_params(length=0,pad=6);ax.grid(axis='x',color='#e5ecf0');ax.set_axisbelow(True)
a.legend(frameon=False,ncol=2,bbox_to_anchor=(1.08,1.175),loc='upper right',fontsize=9.3,handletextpad=.25,columnspacing=.9)
fig.text(.036,.105,'左图为花卉供体减其他植物供体，横线为受体与供体对双向重抽的 95% 区间。9 对中仅 2 对同时匹配第二竞争词。',fontsize=10)
fig.text(.036,.05,'右图仅为一个已知案例。225 个新名字中，没有观察到符合预设条件的 flower → plant 降级。',fontsize=10,color='#586d80')
fig.savefig(R/'overview.png',dpi=145)
