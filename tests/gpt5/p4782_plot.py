"""Static scientific figure of the two prespecified comparisons."""
from p4782_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4782')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})

data=read(R/'conclusion.json')['groups']
fig,axs=plt.subplots(1,3,figsize=(11,5.75),sharey=True)
fig.subplots_adjust(left=.215,right=.96,top=.77,bottom=.18,wspace=.35)
fig.text(.03,.915,'同一对引文，三种首词元判分',fontsize=19,weight='bold')
fig.text(.03,.85,'Llama-3.1-8B    /    有四条示范    /    各列按完整词表第一名计数    /    语义与大小写列使用同一批题',fontsize=11)
items=[('clean','原样'),('topic','H8 换另一指向 V'),('rule','H8 换另一规则 V'),('erasepair','撤去双头示范写入'),('crosspair','双头换另一规则'),('off','撤去 H8 指向写入'),('fix','撤后恢复 10857'),('lockpair','撤后恢复双头示范写入'),('otherRulepair','撤后回填另一规则')]
for ax,(name,field,title,c) in zip(axs,[('word','semantic','主题对即可','#23668a'),('word','ok','主题和大小写都对','#12786b'),('code','ok','答码正确','#644f96')]):
    g=data['demo_'+name];n=g['n']
    vals=[g['scores'][k][field]for k,_ in items]
    yy=-np.arange(len(items))
    ax.set_title(title+f'  / {n}',fontsize=12,pad=9)
    ax.set_xlim(0,n*1.19);ax.set_ylim(-8.55,.55)
    ax.set_yticks(yy,[v for _,v in items])
    ax.tick_params(length=0,pad=7)
    ax.set_xticks([])
    ax.barh(yy,[n]*len(items),color='#edf1f5',height=.52)
    ax.barh(yy,vals,color=c,height=.52)
    for y,v in zip(yy,vals):ax.text(n*1.04,y,str(v),va='center',color=c,weight='bold')
    for y in [-.5,-2.5,-4.5]:ax.axhline(y,color='#dce3e8',lw=.6)
fig.text(.03,.085,'另一规则仅交换大小写或答码映射。双头指 B17/H24、H27，仅干预示范答案的写入。',fontsize=10)
fig.text(.03,.037,'P4782    /    主题分合并首字母大小写，答码分不能单独证明语义选择。行为资格和反例见报告。',fontsize=9,color='#536b80')
fig.savefig(R/'paths.png',dpi=150)
