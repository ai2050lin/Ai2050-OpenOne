"""Static scientific plots of sign, paired gain, and role-specific accuracy."""
from p4766_score import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4766')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,
 'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold'})
ink='#153552';teal='#007D79';orange='#B6512B';blue='#2D6495'

l=read(R/'llama_report.json')
a=l['arms'];g=read(R/'glm_combined.json');q=read(R/'qwen_report.json')
fig,axs=plt.subplots(2,2,figsize=(13,8),dpi=138)
fig.subplots_adjust(top=.84,bottom=.136,hspace=.66,wspace=.35,left=.10,right=.963)
fig.suptitle('P4766    |    首词元的竞争会改变整条续写',x=.045,ha='left',y=.972,fontsize=19,fontweight='bold',color=ink)
fig.text(.046,.9,'Llama 3.1 8B    ·    先用 28 组词定位子群，再用 72 组新词复核。旧 120 例按关群后出现空格选取。',color=ink,fontsize=11)
def bar(ax,names,v,colors,r,fmt='%d'):
    y=np.arange(len(names));ax.barh(y,v,height=.56,color=colors);ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlim(0,r)
    for j,val in enumerate(v):ax.text(val+r*.015,j,fmt%val,va='center',color=ink)
    ax.set_xticks([]);ax.spines['bottom'].set_visible(False)
def head(ax,title):ax.set_title(title,loc='left',pad=10,fontsize=12)
ax=axs[0,0];head(ax,'01    新词复制时，独立空格成为首选的次数（共 72 次）')
labels=['原样','关 32 个','关格式 4 个','只留格式 4 个','关内容候选 4 个']
acts=['clean','off','formatOff','formatKeep','contentOff']
bar(ax,labels,[a[j]['plainHits'][2]for j in acts],[blue,orange,orange,teal,blue],12)
ax=axs[0,1];head(ax,'02    旧题中，正确单词直接成为首选的次数（共 120 次）')
bar(ax,labels,[a[j]['old'][0]for j in acts],[blue,orange,orange,teal,blue],85)
ax=axs[1,0];head(ax,'03    Qwen    同一物体换问法，Up 符号随目标色改变')
v=list(q['sign'].values())
bar(ax,['9998   白色负','7339   黄色负','15287   黑色正'],[100*z['target'][0]/z['target'][1]for z in v],[teal,teal,orange],128,'%.1f%%')
ax.set_xlabel('限两问均命中。分母分别为 94、100、104，换问另一色均为 0。',fontsize=9)
ax=axs[1,1];head(ax,'04    GLM    关群后原首两名分差扩大（68 对）')
for j,(x,y)in enumerate([('hit','gap'),('miss','gap'),('hit','gapCtrl'),('miss','gapCtrl')]):
    z,b,c=g['all'][x]['ci'][y]
    ax.errorbar(z,j,xerr=[[z-b],[c-z]],fmt='o',color=[teal,blue][j%2],capsize=4,linewidth=2)
ax.set_yticks(range(4),['命中 vs 原样','未中 vs 原样','命中 vs 对照','未中 vs 对照']);ax.set_ylim(3.55,-.55);ax.axvline(0,color='#9FAFB9',ls='--');ax.set_xlabel('固定首两名的 logit 分差变化，横线为 95% 区间',fontsize=9)
fig.text(.046,.035,'边界    关闭全群对复制和近义词指令的平均差异影响接近零。Qwen 符号不保证答对。GLM 命中指符合原文下一词片。',fontsize=10,color=ink)
fig.savefig(R/'paths.png',facecolor='white')
