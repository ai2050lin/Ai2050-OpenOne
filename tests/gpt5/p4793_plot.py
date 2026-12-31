from p4793_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4793')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})
data=read(R/'analysis.json')
fig,(a,b)=plt.subplots(1,2,figsize=(12.5,5.7))
fig.subplots_adjust(left=.14,right=.96,top=.72,bottom=.27,wspace=.59)
fig.text(.035,.899,'GLM B36   ·   动作词与知识细节的分工',fontsize=17,weight='bold')
fig.text(.035,.814,'主比较 123 个物体，按同一前缀自然生成。右侧仅统计干预后短答发生变化的接收者，两问法合并。',fontsize=10.5)
a.set_title('整句发生变化的数量',loc='left',pad=14)
q={x['arm']:x for x in data['counts']if x['scope']=='primary'}
for d,(k,label,c)in enumerate([('','候选群','#117c79'),('control','等幅活跃对照','#95a6bc')]):
    v=[q[k+s]['changes']for s in ['A','D','AD']]
    bars=a.barh(np.arange(3)+(d-.5)*.31,v,height=.25,color=c,label=label)
    a.bar_label(bars,padding=4)
a.set_xlim(0,9);a.set_yticks(range(3),['只撤动作群','只撤细节群','两处联合撤除']);a.set_xticks([0,2,4,6,8]);a.invert_yaxis()
b.set_title('供体回填后逐字恢复的数量',loc='left',pad=14)
for d,(k,label,c)in enumerate([('same','同细节类异物','#345dab'),('other','异细节类异物','#bb552b')]):
    subset=[x for x in data['rescue']if x['scope']=='all']
    v=[x[k]for x in subset]
    bars=b.barh(np.arange(3)+(d-.5)*.31,v,height=.25,color=c,label=label)
    b.bar_label(bars,labels=[f"{x[k]} / {x['n']}"for x in subset],padding=4)
b.set_xlim(0,9);b.set_xticks([0,2,4,6,8]);b.set_yticks(range(3),['只撤动作群','只撤细节群','两处联合撤除']);b.invert_yaxis()
for ax in (a,b):
    ax.tick_params(length=0,pad=7);ax.set_axisbelow(True);ax.grid(axis='x',color='#e1e7ef');ax.legend(ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.48,-.12))
fig.text(.036,.048,'主比较中，单撤细节群与联合撤除的输出逐条相同。未检出互斥知识换值。逐字恢复可能来自相同用词。',fontsize=10,color='#43576a')
fig.savefig(R/'results.png',dpi=135)
