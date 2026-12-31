"""Static scientific figure of the two prespecified comparisons."""
from p4783_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4783')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})

g=read(R/'conclusion.json')['groups']
fig,axs=plt.subplots(1,2,figsize=(11,6.15),sharey=True)
fig.subplots_adjust(left=.26,right=.95,top=.77,bottom=.193,wspace=.28)
fig.text(.035,.91,'从提问区到答案，哪些干预改变了选择？',fontsize=18,weight='bold')
fig.text(.035,.846,'Llama-3.1-8B   /   四条示范   /   两位说话者主题不同   /   每列均含全部 64 个引文框架',fontsize=11)
labels=[('H4off','撤 B14/H4'),('H5match','邻头等幅对照'),('H4restoreV','撤后恢复 H8 的 V'),('H4wrong','撤后填入错误主题 V'),('H4restoreZ','撤后恢复 10857'),('H8speaker','H8 换说话者'),('H8selected','H8 换被问者主题'),('H8other','H8 换未问者主题'),('rule24','H24 换示范规则'),('rule27','H27 换示范规则'),('rulePair','双头换示范规则')]
for ax,kind,caption,col in zip(axs,['word','code'],['直接答主题','输出指定码'],['#156688','#804a89']):
    z=g[kind+'_all_different'];ss=z['scores']
    ax.set_title(caption+'    原样 '+str(ss['clean']['ok'])+' / '+str(z['n']),loc='left',fontsize=12,pad=12)
    ax.axvline(0,color='#8a9aa7',lw=1)
    ax.set_yticks(-np.arange(len(labels)),[v for _,v in labels]);ax.tick_params(length=0,pad=6)
    ax.set_ylim(-10.65,.65)
    for k in [-4.5,-7.5]:ax.axhline(k,color='#cbd3df',lw=.65)
    for u,(arm,_) in enumerate(labels):
        r=ss[arm];v,lo,hi=r['change']
        ax.plot([lo,hi],[-u]*2,color=col,lw=1.7)
        ax.scatter(v,-u,color=col,s=24,zorder=3)
        ax.text(1.04,-u,str(r['ok']),transform=ax.get_yaxis_transform(),ha='left',va='center',color=col,weight='bold')
    ax.margins(x=.065)
fig.text(.035,.075,'点为相对原样的平均分差变化，线为按引文框架重采的 95% 区间。每列右侧为严格首选正确题数。',fontsize=10)
fig.text(.035,.034,'左列合并大小写计算主题分差，右列计算正确码减错误码。横轴分列定标。全部材料含未通过资格的分组，分层结果见正文。',fontsize=9,color='#536b80')
fig.savefig(R/'paths.png',dpi=145)
