"""Static scientific plots of sign, paired gain, and role-specific accuracy."""
from p4772_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4772')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,
 'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold'})
ink='#153552';teal='#007D79';orange='#B6512B';blue='#2D6495'



q=read(R/'conclusion.json')['results']
tra=read(R/'transfer_conclusion.json')['results']['transfer']
data=read(R/'decision.json')['neutral']['scores']
fig,ax=plt.subplots(1,2,figsize=(13,6.2),dpi=125)
fig.subplots_adjust(left=.09,right=.953,top=.716,bottom=.20,wspace=.47)
fig.text(.037,.91,'同一末问词，交换示范答案后会切换任务吗？',fontsize=19,weight='bold')
fig.text(.038,.84,'P4772    /    Llama-3.1-8B    ·    每对要求模型既能复述原词，又能选对主题。横轴为两问都答对的比例。',fontsize=11)
def draw(a,title,names,vals,colors):
    a.set_title(title,loc='left',fontsize=12,pad=17);a.set_xlim(0,116)
    y=np.arange(len(names));a.set_yticks(y,names);a.set_ylim(len(names)-.5,-.5)
    a.set_xticks([0,25,50,75,100],['0','25%','50%','75%','100%']);a.tick_params(length=0,pad=5,colors=ink)
    a.axvline(50,color='#a3b4bd',ls='--',lw=1)
    for j,(v,t)in enumerate(vals):
        a.barh(j,100*v/t,height=.56,color=colors[j])
        a.text(100*v/t+1.8,j,str(v)+'/'+str(t),va='center',fontsize=9.5,color=ink)
draw(ax[0],'01   固定末问词，改变示范规则',['国家','乡村','音乐','交通','国家','乡村','音乐','交通'],[(v['both'],v['n'])for f in ['neutral','literal']for v in q[f].values()],[teal]*4+[orange]*4)
draw(ax[1],'02   中性 A/B 下，三类 country 题',['原样','关 11873','关正向八单元','关全部九个','关两头','关两头后补九个'],[(data[k]['both'],384)for k in ['clean','u11873','pos','pair','joint','joint_pair']],[teal,blue,blue,blue,orange,orange])
fig.text(.04,.083,'■  A/B',color=teal,weight='bold');fig.text(.117,.083,'■  Term/Topic',color=orange,weight='bold')
fig.text(.3,.083,'右图两头为 B23/H13 与 B30/H12。补回九个单元未恢复原有双问表现。')
fig.text(.04,.03,'虚线为一半，左图要求各域分别过半。每域 32 句复用四种顺序与标签组合，不能按 128 个独立样本解释。',size=9)
fig.savefig(R/'roles.png')
