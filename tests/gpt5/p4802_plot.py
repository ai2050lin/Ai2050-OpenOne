from p4802_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4802')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})



def get(name):
    return list(csv.DictReader((atlas/(name+'.csv')).open(encoding='utf-8-sig')))
from matplotlib.colors import LinearSegmentedColormap
fig=plt.figure(figsize=(16,7.4));a=fig.add_axes([.067,.245,.45,.475]);p=fig.add_axes([.633,.245,.33,.475])
fig.text(.045,.91,'GLM    |    三个单元怎样影响十一种候选颜色？',fontsize=21,weight='bold')
fig.text(.045,.84,'P4802     /     同首词、长度与领先匹配的 31 对知识问答     ·     三个单元分别消融     ·     不改后续生成',fontsize=12)
grid=get('effects');ids=[9562,12412,1409];r=[next(x for x in grid if int(x['unit'])==h and x['panel']==k) for h in ids for k in ('primaryColor','primaryName')]
v=np.array([[float(t[k])for k in colors]for t in r]);mx=abs(v).max()
cmap=LinearSegmentedColormap.from_list('rd',['#154e83','#519aba','#faf9f4','#ec9560','#ad381f'])
im=a.imshow(v,cmap=cmap,vmin=-mx,vmax=mx,aspect='auto')
a.set_xticks(range(11),list(cn));a.set_yticks(range(6),[str(i)+'  '+s for i in ids for s in ['颜色','名称']]);a.tick_params(length=0)
for j in (1.5,3.5):a.axhline(j,color='white',lw=4)
a.set_title('B36 单元消融后，各色相对其余十色的平均变化',loc='left',pad=17,fontsize=13)
cb=fig.colorbar(im,cax=fig.add_axes([.069,.155,.445,.018]),orientation='horizontal')
cb.outline.set_visible(False);cb.set_label('logit   /   英文四种形式与中文色词等权，蓝色降低，橙色升高')
p.set_title('整答未通过的题数    /    各 31 题',loc='left',pad=17,fontsize=13)
arms=['trio','shared','all','ctrlAll','both','rescueZ']
for j,(key,col) in enumerate([('primaryColor','#175583'),('primaryName','#c0602e')]):
    vals=[int(next(x['lost']for x in get('panels')if x['panel']==key and x['arm']==k))for k in arms]
    bar=p.barh(np.arange(len(arms))+.34*j,vals,height=.30,label=['颜色','名称'][j],color=col)
    p.bar_label(bar,padding=4,fontsize=10)
p.set_yticks(np.arange(len(arms))+.17,['去三单元','去共享八单元','去全部十一单元','等幅对照','阻断上游两支','阻断后补十一单元'])
p.invert_yaxis();p.margins(x=.20);p.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.46,-.10))
fig.text(.045,.043,'注意    颜色题与名称题的答案长度不同。整答未通过包括附加文字与截断，不能一律视作事实错误。热图表示候选分数，不能单独证明知识存储。',fontsize=10)
fig.savefig(R/'competition.png',dpi=160)
