"""Static scientific plots of sign, paired gain, and role-specific accuracy."""
from p4769_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4769')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,
 'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold'})
ink='#153552';teal='#007D79';orange='#B6512B';blue='#2D6495'



z=read(R/'stats.json');groups=read(R/'classes.json')
fig,axes=plt.subplots(2,2,figsize=(13,8.6),dpi=115)
fig.subplots_adjust(top=.81,bottom=.125,left=.112,right=.962,hspace=.66,wspace=.32)
fig.text(.041,.93,'相同词语换角色，编号竞争如何改变？',size=20,weight='bold',color=ink)
fig.text(.042,.87,'P4769   /   Llama-3.1-8B   /   64 个留出物体   /   主试验每种措辞 256 对   ·   下排为补充示例校准，使用同一批物体',size=11)
def bars(ax,title,labels,values,xlim,cn):
    ax.set_title(title,loc='left',fontsize=12,pad=14);ax.set_yticks(np.arange(len(labels)),labels)
    ax.set_xlim(xlim);ax.invert_yaxis();ax.axvline(0,lw=.8,color='#97a4b2')
    ax.tick_params(length=0,pad=6,colors=ink);ax.set_xticks([])
    for j,x in enumerate(values):
        v=x[0]if type(x)==list else x
        ax.barh(j,v,.53,color=cn[j],alpha=.90)
        if type(x)==list:ax.plot(x[1:],[j,j],color=ink,lw=2)
        ax.text(max(0,x[2]if type(x)==list else x)+.015*(xlim[1]-xlim[0]),j,f'{v:+.3f}',va='center',fontsize=10)
labs=['列表在后 · 近','列表在后 · 远','列表在前 · 近','列表在前 · 远']
for ax,form,title in zip(axes[0],['instruction','follow'],['01   Instruction / Quote','02   Follow / Ignore']):
    a=z[form]['cross'];data=[a[k]['listRole']for k in ['00','01','10','11']]
    bars(ax,title+'   ·   切列表来源的角色效应',labs,data,(-.024,.139),[teal if v[0]>0 else orange for v in data])
v=[groups['aligned'][k]['meanLoss']for k in LABELS]
bars(axes[1,0],'03   关闭类别组后，正确类别领先缩小量',['水果','鸟类','交通工具','工具','国家','城市','运动','颜色'],v,(-2.4,2.56),[teal if x>0 else orange for x in v])
a=np.load(R/'calib/scores.npz')['category'][641*4+3]
ids=read(R/'calib/audit.json')['arms']
bars(axes[1,1],'04   北京样本 641  /  城市相对国家的领先',['原样','关类别组','关匹配组','关四组并集','只恢复类别组'],[a[ids.index(k)]for k in ['clean','off3','ctrl3','union','stageBack']],(-1.2,1.23),[blue,orange,blue,orange,teal])
fig.text(.042,.047,'上排为执行与引用的空格分差之差在消融前后减少的量，横线为 95% 区间。下排固定“ 1.”后测首片，正负分开。北京例实际到达该位置。',fontsize=10)
fig.savefig(R/'roles.png',facecolor='white')
