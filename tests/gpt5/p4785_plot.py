"""Static scientific figure of the two prespecified comparisons."""
from p4785_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4785')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})

D=read(R/'conclusion.json')
ink='#142e49';teal='#12756d';blue='#3357a6';rust='#a94a21'
fig,axes=plt.subplots(1,3,figsize=(13,4.95),dpi=130)
fig.subplots_adjust(left=.10,right=.969,bottom=.255,top=.713,wspace=.62)
fig.text(.036,.9,'同一组引文中，注意力写入与神经元激活怎样影响答案？',fontsize=17,weight='bold')
fig.text(.037,.815,'P4785    /    Llama-3.1-8B      ·      前两图为正确候选相对对手的分差损失，横线为框架重采样 95% 区间',fontsize=10)
for a in axes:
    a.axvline(0,lw=.9,color='#98a7b7');a.grid(axis='x',alpha=.18);a.tick_params(length=0,pad=6)
def series(a,points,d,c,s,label):
    v,l,h=np.array(points).T
    a.errorbar(v,np.arange(len(v))+d,xerr=[v-l,h-v],fmt=s,ms=5,color=c,capsize=2,label=label)
def config(a,title,labels):
    a.set_title(title,loc='left',pad=16,fontsize=12)
    a.set_yticks(range(len(labels)),labels);a.set_ylim(len(labels)-.5,-.5)
a,b,c=axes
config(a,'撤除 H8 提问写入',['竞争句','等长无关句','竞争减无关','无关时远减近'])
for name,y,col,mark,label in [('word',-.13,teal,'o','主题词'),('code',.13,blue,'D','答码')]:
    pts=[[r['loss'],r['lo'],r['hi']]for r in D['distance']if r['kind']==name and r['control']=='clean'and r['group']=='all']
    series(a,pts,y,col,mark,label)
config(b,'单头换入示范写入 · 答码',['只反码','只换人','两者同换','撤除'])
for name,y,col,mark in [('24',-.13,teal,'o'),('27',.13,blue,'D')]:
    pts=[D['code']['all']['arms'][k+name]['loss']for k in ['swap','wrong','same','off']]
    series(b,pts,y,col,mark,'H'+name)
for ax in [a,b]:ax.legend(loc='upper center',bbox_to_anchor=(.5,-.115),ncol=2,frameon=False,columnspacing=.85,handletextpad=.25,fontsize=9)
config(c,'预测误差相对均值的降幅',['嵌入均值','hs[8]','hs[14]','hs[17]'])
vals=list(csv.DictReader((release/'forecast.csv').open(encoding='utf8')))
for name,y,col,mark,label in [('10857',-.13,teal,'o','10857'),('group',.13,blue,'D','8 单元')]:
    v=[100*float(r['gain'])for r in vals if r['panel']=='all'and r['residual']=='0'and r['node']==name and r['level']!='mean']
    c.plot(v,np.arange(4)+y,linestyle='none',marker=mark,ms=5,color=col,label=label)
c.legend(loc='upper center',bbox_to_anchor=(.5,-.115),ncol=2,frameon=False,columnspacing=.8,handletextpad=.25,fontsize=9)
from matplotlib.ticker import PercentFormatter
c.xaxis.set_major_formatter(PercentFormatter(100,0))
fig.text(.036,.046,'H8 与 B17 按竞争题正确组统计。右图按 128 个框架交叉验证，负值表示不及训练均值。预测激活的精度与救回首选分开核验。',fontsize=9,color='#425e78')
fig.savefig(R/'paths.png')
