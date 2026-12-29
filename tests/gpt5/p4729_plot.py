"""Offline scientific figures for the local Phase 4729 report."""
from p4729_score import *
import os
check_write(R,1<<28)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4729')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':120})
model=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
pal=['#08776f','#b85621','#435aa4','#859aad']
def graph(name,title,caption,fn):
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for i,(a,t) in enumerate(zip(axes,MODELS)):
        a.set_title(model[i],fontsize=11,pad=9)
        a.grid(axis='y',color='#dfe7ea',lw=.65);a.set_axisbelow(True);a.tick_params(labelsize=8)
        fn(i,a,R/t)
    fig.subplots_adjust(left=.06,right=.985,top=.775,bottom=.22,wspace=.28)
    fig.text(.03,.92,title,fontsize=14,weight='bold')
    fig.text(.03,.043,caption,fontsize=9)
    fig.savefig(R/(name+'.png'));plt.close(fig)
def forecast_curve(i,a,d):
    stats=read(d/'stats.json')['predict']
    for lab,c in [('all',pal[3]),('new',pal[0])]:
        y=np.array(stats[lab]['curve'])*100
        x=np.arange(len(y))
        a.plot(x,y[:,0],color=c,lw=2,label='未见属' if lab=='new' else '全部')
    a.fill_between(x,y[:,1],y[:,2],color=c,alpha=.13)
    a.set_xticks([0,8,14,20,len(x)-1])
    a.axhline(0,color='#425670',lw=.7)
    a.set_ylim(-35,102)
    for k in (14,len(x)-1):
        a.scatter(k,y[k,0],s=20,color=c)
        a.annotate(f'{y[k,0]:.1f}',(k,y[k,0]),xytext=(-4,7),textcoords='offset points',fontsize=8,ha='right')
    if not i:a.legend(loc='upper left',frameon=False,fontsize=8)
def rescue(i,a,d):
    h=read(d/'stats.json')['physical']['main']
    f=read(d/'diff.json')['physical']['projected']
    points=[h['proj'],h['fake'],f['common'],f['individual']]
    for j,v in enumerate(points):
        x,l,r=np.array(v)*100
        a.bar(j,x,width=.68,color=[pal[0],pal[3],pal[2],pal[1]][j])
        a.plot([j,j],[l,r],color='#182e4d',lw=1.3)
        a.text(j,r+2,f'{x:.1f}',fontsize=9,ha='center')
    a.set_ylim(min(-3,min(t[1] for t in points)*100-3),110)
    a.set_xticks(range(4),['投影','随机','共同','个体'])
def sample(i,a,d):
    r=read(d/'check.json')['sample']['odd']
    y=np.array([r[k]for k in ['full','proj','rest','fake']])
    a.axhline(0,color='#425670',lw=.8)
    a.bar(range(4),y,color=[pal[2],pal[0],pal[1],pal[3]],width=.64)
    a.set_xticks(range(4),['全向','投影','余项','随机'])
    a.margins(y=.27)
    for j,v in enumerate(y):
        a.annotate(f'{v:+.4f}',(j,v),xytext=(0,5 if v>=0 else -12),textcoords='offset points',ha='center',fontsize=8)
graph('forecast','预测 XW  ·  不同层输入相对零预测的误差降幅（%）','横轴为进入第几块前的状态。深色线为 40 个未见属四株组，浅带为逐点 98.33% 区间。预先选定 hs[14] 为主判。',forecast_curve)
graph('rescue','在原模型中只加回投影，能恢复多少功能响应（%）','前两列比较全体与等幅随机拆分。后两列只看同属同色配对，分开两株的平均响应和响应半差。竖线为 98.33% 区间。',rescue)
graph('sample','Danthonia intermedia  ·  黄减白分差的有符号响应','同属中点、学名花色写入、全剂量。每柱为正负注入后的 logit 分差之半差，正值推向黄，负值推向白。各模型剂量不同。',sample)

