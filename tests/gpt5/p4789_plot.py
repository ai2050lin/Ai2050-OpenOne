"""Static science figure. Does not modify any client resource."""
from p4789_results import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4789')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})
fig=plt.figure(figsize=(12.3,6.15))
a,b=fig.subplots(1,2,gridspec_kw={'width_ratios':[1.15,1]})
fig.subplots_adjust(left=.103,right=.955,top=.73,bottom=.245,wspace=.37)
fig.text(.037,.915,'同一物名换语境，哪些信息随之改变？',fontsize=18,weight='bold')
fig.text(.037,.847,'P4789    /    左图用 32 个多义词比较方向，右图用另设的 224 个物体比较真实干预。两图样本及指标不同。',color='#486076',fontsize=10.5)
a.set_title('语境变化与类别差异的方向相似度',loc='left',pad=24,fontsize=12)
b.set_title('撤除后不再命中原类别的物体数',loc='left',pad=24,fontsize=12)
pal=['#13776e','#c57837','#3b61a1']
raw=[]
for i,(tag,label) in enumerate(zip(MODELS,['Qwen','GLM','Llama'])):
    src=read(atlas/(tag+'.json'))
    y=2-i
    group={r['stage']:r['mean']for r in src['poly'] if r['filter']=='all'and r['subset']=='all'}
    values=[group[k]for k in ['last0','last8','last14','last'+str(src['layer']),'z','ctrl_z']]
    for j,val in enumerate(values):
        a.add_patch(plt.Rectangle((j-.477,y-.43),.954,.86,color=pal[i],alpha=.06+min(.74,abs(val)*1.7),lw=0))
        a.text(j,y,f'{val:.2f}',ha='center',va='center',color='white'if abs(val)>.32 else '#102b3c',weight='bold',fontsize=10.5)
    a.text(-.62,y,label,va='center',ha='right',weight='bold')
    s=read(R/tag/'stats.json')['fresh']['type']
    raw.append(s);b.text(-.35,y,label+'   '+str(s['n'])+' 个',ha='right',va='center',fontsize=10)
    for j,key in enumerate(['off','active']):
        ny=y+.16-.32*j;v=len(s[key]);col=['#13776e','#879aaf'][j]
        b.barh(ny,v,.24,color=col)
        b.text(v+.12,ny,str(v),ha='left',va='center',weight='bold',color=col)
a.set_xlim(-.5,5.5);b.set_xlim(0,max(max(len(x[k]) for x in raw for k in ['off','active']),3)*1.21)
for ax in [a,b]:ax.set(ylim=(-.51,2.51),yticks=[],xticks=[])
for j,v in enumerate(['嵌入','hs[8]','hs[14]','深层入口','固定群','活跃群']):
    a.text(j,-.62,v,ha='center',va='top',fontsize=9)
fig.text(.616,.191,'■  固定群',color='#13776e');fig.text(.728,.191,'■  等幅活跃对照',color='#687c93')
fig.text(.037,.095,'左图为跨问法的平均余弦。同一 of 的词嵌入差为零，按约定记 0。前四列是残差状态，后两列是单元激活，仅作观察。',fontsize=9.5)
fig.text(.037,.042,'右图只计两种表达自然命中者，使用 type 主问。未完成、改用同义或上下位词也可能丢失标签，不能全部算作事实错误。',fontsize=9.5)
fig.savefig(R/'overview.png',dpi=145)
