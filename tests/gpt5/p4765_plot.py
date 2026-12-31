"""Static scientific plots of sign, paired gain, and role-specific accuracy."""
from p4765_score import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4765')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,
 'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold'})
ink='#153552';teal='#007D79';orange='#B6512B';blue='#2D6495'
db=read(R/'conclusion.json')
q=read(release/'qwen.json');g=db['glm']['pairs']['natural'];l=read(R/'llama_diagnostics.json')['roles']
fig=plt.figure(figsize=(14,8.1),facecolor='#f6f8fb')
fig.text(.047,.932,'同一个神经元群，改变的是信号、首选还是答案？',fontsize=19,weight='bold')
fig.text(.047,.885,'P4765    三组独立固定名单    /    上游直接投影、真实关断、候选竞争与行为命中分开计量',fontsize=11)
def axes(x,y,w,h,title):
    a=fig.add_axes([x,y,w,h],facecolor='#f6f8fb');a.tick_params(length=0,colors=ink)
    a.set_title(title,pad=12,loc='left',fontsize=12,color=ink)
    return a
a=axes(.09,.545,.381,.236,'Qwen   |   颜色题答对时 Up 的正号比例（事后分析）')
colors=['white','yellow','black','red','green','blue','purple','pink']
d=q['exploratoryColor'];keys=list(q['crossRole']['upFlip'])
im=np.array([[d[c][k]['positive']/d[c]['n']for c in colors]for k in ['B34/U9998','B34/U7339','B34/U15287']])
a.imshow(im,cmap='Blues',aspect='auto',vmin=0,vmax=1)
a.set_xticks(range(8),[n+'\n'+str(d[c]['n'])+'题' for n,c in zip('白黄黑红绿蓝紫粉',colors)])
a.set_yticks(range(3),['9998','7339','15287'])
for (j,i),v in np.ndenumerate(im):a.text(i,j,f'{v:.0%}',color='white'if v>.54 else ink,ha='center',va='center')
a=axes(.586,.545,.367,.236,'Qwen   |   反号次数，分母均为 435')
xs=np.arange(3)
for j,(m,name,c)in enumerate([('directFlip','只减两头投影',blue),('headFlip','真实关双头',teal),('ctrlFlip','关邻头',orange)]):
    y=[d['ALL'][k][m] for k in ['B34/U9998','B34/U7339','B34/U15287']]
    bars=a.bar(xs+(j-1)*.23,y,.205,label=name,color=c);a.bar_label(bars,padding=2,fontsize=9)
a.set_xticks(xs,['9998','7339','15287']);a.legend(loc='upper left',frameon=False,fontsize=9);a.set_ylim(0,21)
a=axes(.136,.167,.323,.218,'GLM   |   关群减原样，174 对，单位 nat')
a.axvline(0,color='#a1afbd',lw=1)
for i,(s,k)in enumerate([('first','entropy'),('second','entropy'),('first','gap'),('second','gap')]):
    v,lo,hi=g[s]['ci'][k];c=teal if s=='first'else orange
    a.plot([lo,hi],[i,i],color=c,lw=2.8);a.scatter([v],[i],color=c,edgecolors='white',zorder=2)
    a.text(1.02,i,f'{v:+.3f}',transform=a.get_yaxis_transform(),va='center',color=c)
a.set_yticks(range(4),['原文命中 · 熵','未中 · 熵','命中 · 首两名分差','未中 · 首两名分差']);a.set_ylim(3.52,-.52)
a=axes(.586,.167,.367,.218,'Llama   |   同一个词换任务，两问均答对 / 388')
for pos,(metric,arm,clr,title) in enumerate([('both','clean',blue,'自由首选'),('both','off',orange,'关群后首选'),('forceBoth','clean',teal,'原样限定两选')]):
    vals=[l[str(i)][arm][metric]for i in xs];bars=a.bar(xs+(pos-1)*.25,vals,.22,color=clr,label=title);a.bar_label(bars,padding=2,fontsize=9)
a.set_ylim(0,max(10,max(x.get_height()for x in a.patches)*1.42))
a.set_xticks(xs,['Answer:','The answer is','The word is']);a.legend(loc='upper left',frameon=False,ncol=3,fontsize=8)
fig.text(.048,.067,'区间按题干对重采 4,000 次。GLM 的 174 对中有 153 对首选 the 或 a。Qwen 统计仅限给色题，Llama 词对交换顺序，独立词共 194 个。',fontsize=10,color='#47617a')
fig.savefig(R/'paths.png',dpi=110)
