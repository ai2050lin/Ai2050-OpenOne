from p4794_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4794')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})
x=read(R/'firstStats.json')
m=[r for r in csv.DictReader((atlas/'late_pairs.csv').open(encoding='utf-8-sig'))if r['tier']=='free'and r['valid']=='True']
assert len(m)==30
fig,(a,b)=plt.subplots(1,2,figsize=(12,5.55))
fig.subplots_adjust(left=.135,right=.94,top=.735,bottom=.25,wspace=.55)
fig.text(.036,.892,'量名可以延后出现，早期损伤带来的额外增益很小',fontsize=17,weight='bold')
fig.text(.036,.82,'P4794   /   GLM-4-9B-Chat-HF      B36 与 B38 每个物理量各 32 个候选单元，干预后自由生成。',fontsize=10.5)
a.set_title('首次撤除后有多少条回答改变？',loc='left',pad=14)
for j,(arm,c,lab)in enumerate([('both','#117c79','联合撤除'),('equal','#93a7bc','等幅对照')]):
    u,v=[next(z for z in x['counts']if z['scope']==k and z['arm']==arm)for k in ('all','primary')]
    bars=a.barh(np.arange(3)+(j-.5)*.33,[u['flip'],u['n']-u['held'],v['n']-v['held']],height=.25,color=c,label=lab)
    a.bar_label(bars,padding=4)
a.set_yticks(range(3),['首词元改变 / 226','未检出量名 / 226','主检验未检出 / 84'])
a.invert_yaxis();a.set_xlim(0,64);a.legend(frameon=False,loc='lower right');a.tick_params(length=0,pad=7)
b.set_title('再撤同两群，原量名的领先分差下降多少？',loc='left',pad=14)
z=np.array([[float(r[k+'Lossboth'])for r in m]for k in ['clean','hit']])
b.plot([0,1.6],[0,1.6],'--',color='#94a9be',lw=1.3,zorder=1)
for v,c,lab in [('True','#117c79','量名保留'),('False','#c56232','量名未检出')]:
    sub=z[:,[r['hitbothHold']==v for r in m]]
    b.scatter(*sub,color=c,s=38,edgecolor='white',lw=.5,label=lab,zorder=2)
b.set(xlabel='无早期损伤  /  logit',ylabel='有早期损伤  /  logit',xticks=[0,.5,1,1.5],yticks=[0,.5,1,1.5],ylim=(-.06,1.6),xlim=(-.06,1.6))
b.legend(loc='upper left',frameon=False);b.tick_params(length=0)
fig.text(.036,.09,'左图按预定首句或换行计分，未检出包括格式变化。右图固定同一段延后前文，每点一个物名，虚线表示作用相等。',fontsize=10)
fig.text(.036,.035,'自然延后 30 名，两种历史条件均有 3 名未检出原量名。主检验和延后检验均不足预定 85 名，结果仅供探索。',fontsize=10,color='#50647c')
fig.savefig(R/'reappearance.png',dpi=160)
