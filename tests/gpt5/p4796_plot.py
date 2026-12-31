from p4796_readout import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4796')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})
g=load()
st=read(folder/'stats.json')
q={x['arm']:x for x in st['summary']if x['scope']=='all'and x['role']=='both'}
fig,(a,b)=plt.subplots(1,2,figsize=(13.5,6.25))
fig.subplots_adjust(left=.145,right=.97,top=.74,bottom=.215,wspace=.57)
fig.text(.03,.897,'物名读取得到的颜色，能否区分同色物体？',fontsize=18,weight='bold')
fig.text(.03,.836,'P4796    /    GLM-4-9B-Chat-HF     ·     38 个受体、40 组问法、80 条部位回答     ·     含非水果对照与未达严格资格的诊断材料',color='#49667a')
a.set_title('阻断后明确换色的 23 条  ·  救回原色数',loc='left',pad=13)
b.set_title('大蕉果肉 #1137  ·  Yellow 对最强其他词的分差',loc='left',pad=13)
keys=['erase','only','onlyCtrl','alias','wrong','noMLP','noAttention','noLate','fineLate','plusBoth']
labels=['撤物名直读','仅恢复 B26 四头','等幅恢复对照头','四头读同物中文名','四头读同皮色错物','四头去 MLP 来源','四头去注意力来源','四头去 B14–25 来源','去 B14–25 后配平','撤直读后补两层色群']
b.axvline(0,color='#8da8ba',lw=1,zorder=0)
for i,k in enumerate(keys):
    n=q[k]['rescue'];x=g[83][k]['margin']
    a.barh(i,n,height=.61,color='#0b786f'if k=='only'else '#51789a')
    a.text(n+.35,i,str(n),va='center')
    b.barh(i,x,height=.61,color='#0b786f' if x>0 else '#ba6037')
    b.text(x+(.065 if x>=0 else -.065),i,'%+.2f'%x,ha='left'if x>0 else 'right',va='center')
for ax in (a,b):
    ax.set_yticks(range(len(keys)),labels);ax.set_ylim(9.7,-.65);ax.tick_params(length=0)
    for k in (2.5,4.5,8.5):ax.axhline(k,color='#d7dfe5',lw=.85)
a.set(xlim=(0,23),xticks=[0,5,10,15,20,23])
b.set(xlim=(-4.6,1.15),xticks=[-4,-3,-2,-1,0,1])
fig.text(.03,.107,'左图按完整回答中的单色判定。右图仅示一个成功例，原词大小写也会影响分差。芒果出现反例，换入真名后答绿，错物反而答橙。',fontsize=10)
fig.text(.03,.05,'上游去除操作仅作用于四头读取的 V 来源分量。主方向无物体通过严格双问资格，不能从该图认定已找到身份绑定机制。',fontsize=10,color='#725334')
fig.savefig(folder/'identity.png',dpi=155)
