"""Static scientific figure of trigger coverage and factual outcomes."""
from p4788_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4788')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})

fig=plt.figure(figsize=(12,6.6))
a,b=fig.subplots(1,2,gridspec_kw={'width_ratios':[1,1.22]})
fig.subplots_adjust(left=.112,right=.968,top=.745,bottom=.18,wspace=.35)
fig.text(.035,.925,'开头与内容词分开干预后，模型说出的属性值怎样变化？',fontsize=17,weight='bold')
fig.text(.035,.858,'P4788   /   直接事实续写。左侧从每模型 369 条留出记录逐步筛选，右侧只看两种表达均在预定位置命中参考值的记录。',color='#486076',fontsize=10.5)
pal=['#536f89','#197c77','#cbb99c']
for i,(tag,name) in enumerate(zip(MODELS,['Qwen','GLM','Llama'])):
    st=read(R/tag/'stats.json')['all'];rev=read(R/tag/'review.json')['stem']
    y=2-i
    for j,n in enumerate([rev['fired'],st['double'],st['n']]):
        ypos=y+.24-.24*j
        a.barh(ypos,n,height=.17,color=pal[j])
        a.text(n+7,ypos,str(n),va='center',weight='bold',fontsize=9)
    a.text(-10,y,name,ha='right',va='center',weight='bold',fontsize=11)
    for j,k in enumerate(['natural','open','content','both','lateEnergy']):
        x=st['arms'][k];n=st['n']
        kept=x['count'].get('keep',0);loss=len(x['switch']);wide=len(x['broad'])
        u=n-loss-wide-kept
        col=('#ebf3f6'if not loss else '#f6dccc')
        b.add_patch(plt.Rectangle((j-.465,y-.39),.93,.78,color=col,linewidth=0))
        b.text(j,y+.115,f'{kept} / {n}',weight='bold',ha='center',va='center',fontsize=11)
        b.text(j,y-.15,f'{loss} · {wide} · {u}',ha='center',va='center',fontsize=9,color='#8d3a21'if loss else '#415369')
    b.text(-.57,y,name,va='center',ha='right',weight='bold')
for ax,title in zip((a,b),['从触发到两问准确对齐','保留参考值 / 合格数']):
    ax.set_title(title,loc='left',pad=26,fontsize=12)
    ax.set(ylim=(-.54,2.54),xticks=[],yticks=[])
a.set_xlim(0,421);b.set_xlim(-.5,4.5)
for i,v in enumerate(['原样','只撤开头','只撤内容','联合撤除','内容等幅']):b.text(i,2.58,v,ha='center',va='bottom',fontsize=9)
for x,c,v in zip([.11,.23,.343],pal,['受体触发','双问命中','双问对齐']):
    fig.text(x,.125,'■',color=c,fontsize=12);fig.text(x+.02,.125,v,fontsize=9)
fig.text(.537,.125,'下排各数依次为  换值 · 宽泛 · 其余未决',fontsize=10)
fig.text(.035,.043,'含同物不同属性，按记录计。宽泛只指词表中的上位描述。达到上限、多值、否定或未识别均未判错。主检验另按每物一题。',fontsize=9,color='#516a7c')
fig.savefig(R/'windows.png',dpi=165)
