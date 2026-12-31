"""Static science figure. Does not modify any client resource."""
from p4792_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4792')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})
from matplotlib.colors import LinearSegmentedColormap
fig,ax=plt.subplots(figsize=(12,5.9))
fig.subplots_adjust(left=.185,right=.97,top=.735,bottom=.266)
model=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
rows=[];labs=[]
for task in (0,2):
    for name,tag in zip(model,MODELS):
        v=csv.DictReader((atlas/(tag+'_relations.csv')).open(encoding='utf-8-sig'))
        values=[float(y['difference'])for y in v if int(y['task'])==task and y['scope']=='all'and y['noNounOverlap']=='True'and (y['location']=='name0'or y['location'].startswith('end')or y['location']in ['units','ctrl'])]
        assert len(values)==7
        rows.append(values);labs.append(('颜色' if task==0 else '用途')+'   '+name)
fig.text(.036,.904,'同值异物在不同问法中，内部响应有多相似？',fontsize=17,weight='bold')
fig.text(.036,.827,'每格为同值异物减异值异物的平均余弦相似度。按模板居中，排除物名词片重叠，按接收者平均。颜色 113 名，用途 110 名。',fontsize=10.2,color='#476074')
lim=max(np.abs(rows).max(),.45)
cmap=LinearSegmentedColormap.from_list('rel',list(zip([0,.1,.52,1],['#fbe1cf','#f5f7f7','#92d6cb','#12645e'])))
ax.imshow(rows,aspect='auto',vmin=-lim/9,vmax=lim,cmap=cmap)
ax.set_yticks(range(6),labs);ax.set_xticks(range(7),['物名嵌入','末位嵌入','末位 hs[8]','末位 hs[14]','深层块入口','候选群乘积','对照群乘积'])
ax.tick_params(length=0,pad=8);ax.axhline(2.5,c='white',lw=4);ax.axvline(4.5,c='white',lw=4)
for i,row in enumerate(rows):
    for j,x in enumerate(row):
        ax.text(j,i,f'{x:.3f}',ha='center',va='center',weight='bold' if j==5 else 'normal',color='white'if x>.68*lim else '#15374b')
fig.text(.036,.109,'深层块为 Qwen、GLM 的 B36 和 Llama 的 B28。候选群和对照群分别合并该属性各值的单元并去重，维数可不同。',fontsize=9.5)
fig.text(.036,.055,'这是同值关系的观察图。末位嵌入重复时，去均值后常接近零。更高的相似度不能单独证明该群决定事实。',fontsize=9.5)
fig.savefig(R/'relations.png',dpi=140)
