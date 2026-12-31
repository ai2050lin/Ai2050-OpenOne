"""Static scientific figure of intervention timing and frozen outcomes."""
from p4787_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4787')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})

fig,(a,b)=plt.subplots(1,2,figsize=(11,5.1),gridspec_kw=dict(width_ratios=[1,1]))
fig.subplots_adjust(left=.12,right=.96,top=.68,bottom=.22,wspace=.23)
fig.text(.035,.91,'撤去候选神经元群后，完整回答怎样变化？',fontsize=17,weight='bold')
fig.text(.035,.825,'P4787    /    两种问法都命中同一参考值的物体与属性组合，每行按本模型合格数计算。',fontsize=11,color='#47637d')
for i,(m,name) in enumerate(zip(MODELS,['Qwen','GLM','Llama'])):
    d=read(R/m/'stats.json')['all']
    t=read(R/m/'timing.json')[-1]
    n=d['q'];assert n==t['n']
    y=2-i;cnt=t['at0']['n']+t['at1']['n']
    a.barh(y,cnt/n,color='#116d84',height=.46);a.barh(y,1-cnt/n,left=cnt/n,color='#d9e5ed',height=.46)
    a.text(cnt/n/2,y,str(cnt),va='center',ha='center',color='white',weight='bold')
    a.text((cnt/n+1)/2,y,str(n-cnt),va='center',ha='center',weight='bold')
    a.text(-.04,y,f'{name}   {n}',va='center',ha='right',weight='bold')
    for j,k in enumerate(['off','equal']):
        counts=d['arms'][k];wrong=counts.get('alternate',0);kept=counts['target'];unknown=n-kept-wrong
        yj=y+.17-.34*j
        b.text(-.03,yj,['撤群','等幅'][j],ha='right',va='center',fontsize=9)
        for left,val,c in [(0,kept,'#116d84'),(kept,unknown,'#d9e5ed'),(kept+unknown,wrong,'#b75526')]:
            b.barh(yj,val/n,left=left/n,color=c,height=.24)
        b.text(.03,yj,f'{kept}   /   {unknown}   /   {wrong}',va='center',weight='bold',color='white',fontsize=9)
for ax,label in zip((a,b),['原回答首次匹配属性词的位置','两次干预后完整回答的判定']):
    ax.set_title(label,loc='left',pad=13,fontsize=12)
    ax.set(ylim=(-.55,2.55),xlim=(0,1),yticks=[],xticks=[])
fig.text(.12,.184,'前两个词元（深色）  /  更晚（浅色）',color='#315269')
fig.text(.584,.184,'保留参考值  /  未决  /  命中其他值（橙色）',color='#315269')
fig.text(.035,.065,'只干预生成第 1、2 个词元的计算。匹配位置为事后描述。未决包括截断、否定、多值及词表未识别，不能直接判错。',fontsize=9,color='#49677f')
fig.savefig(R/'paths.png',dpi=180)
