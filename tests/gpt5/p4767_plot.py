"""Static scientific plots of sign, paired gain, and role-specific accuracy."""
from p4767_score import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4767')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,
 'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold'})
ink='#153552';teal='#007D79';orange='#B6512B';blue='#2D6495'


db=read(R/'conclusion.json')
fig,axs=plt.subplots(2,2,figsize=(12,7.6),dpi=116)
fig.subplots_adjust(top=.84,bottom=.13,hspace=.72,wspace=.37,left=.12,right=.96)
fig.suptitle('P4767    |    同一对神经元，换行后作用会改变',x=.04,ha='left',y=.977,fontsize=19,fontweight='bold',color=ink)
fig.text(.04,.91,'Llama 3.1 8B    ·    64 个留出物体，三种语言，两套问法。每对提示的长度相同，只有末词元不同。',color=blue,fontsize=11)
def bar(ax,title,labels,values,colors,m,fmt='%.0f'):
    ax.set_title(title,loc='left',pad=10,fontsize=12)
    y=np.arange(len(labels));ax.barh(y,values,color=colors,height=.6);ax.set_yticks(y,labels);ax.set_xlim(0,m);ax.set_xticks([]);ax.invert_yaxis()
    for j,h in enumerate(values):ax.text(h+m*.015,j,fmt%h,va='center')
    ax.spines['bottom'].set_visible(False)
a=db['by'];b=db['bridge']['conditions']
bar(axs[0,0],'01   负激活出现次数（每行 768 条）',['4790   冒号','4790   换行','5099   冒号','5099   换行'],[a['nl'+str(t)]['clean']['negative'][i]for i in range(2)for t in range(2)],[blue,orange,blue,orange],850)
bar(axs[0,1],'02   H14 各位置干预后的首选变化（共 1,536 条）',['关整头','去除末位 V','仅留末位 V','去除物名 V'],[b[k]['flips']for k in ('off','nolast','onlylast','noobject')],[orange,orange,teal,teal],480)
bar(axs[1,0],'03   新问法的空格分差平均绝对误差',['词形与长度','词嵌入','hs[8]','hs[14]'],[db['forecast']['frame1'][k]['gap'][0]for k in ['lex','emb','hs8','hs14']],[blue,blue,teal,teal],2.45,'%.3f')
bar(axs[1,1],'04   恢复原首选的次数（各行分母不同）',['双关后补均值','双关后补预测值','上游受损补真值'],[db['paired']['all'][k]['recovered']for k in ['offTomean','offTohs14','jointToboth']],[blue,teal,orange],92)
for txt,total in zip(axs[1,1].texts,[85,85,471]):txt.set_text(txt.get_text()+' / '+str(total))
fig.text(.04,.04,'限制    hs[14] 在新问法上漏掉全部 20 次空格胜出。局部回填能恢复输出，但不能据此断言掌握了完整续写。',fontsize=10,color=ink)
fig.savefig(R/'paths.png',facecolor='white')
