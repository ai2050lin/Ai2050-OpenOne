"""Static scientific plots of sign, paired gain, and role-specific accuracy."""
from p4771_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4771')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,
 'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold'})
ink='#153552';teal='#007D79';orange='#B6512B';blue='#2D6495'



q=read(R/'conclusion.json')['byDomain'];b=read(release/'calib.json')
fig,axes=plt.subplots(1,3,figsize=(14,5.4),dpi=120)
fig.subplots_adjust(left=.065,right=.97,top=.705,bottom=.23,wspace=.36)
fig.text(.025,.90,'同一个词，何时触发负写入？',fontsize=20,weight='bold')
fig.text(.026,.823,'P4771    /    Llama-3.1-8B    ·    前三行追踪 B31/11873，交通行追踪 B31/1978。各域 32 组留出，区间按句对重采。',fontsize=11)
for n,(ax,title,lim,keys) in enumerate(zip(axes,['词形与提示对 Up 的影响','关闭前后的目标词分差','示范校准，仅换答题栏'],[(-1.1,.46),(-3.65,.55),(-8,4)],[['引用 − 中性','选项 − 引用'],['应答目标词','应答另一词'],['复述原词','选取主题']])):
    ax.set_title(title,loc='left',size=12,pad=30)
    ax.set_xlim(*lim);ax.set_ylim(3.53,-.5);ax.axvline(0,lw=1,color='#a4b8c6')
    ax.set_yticks(range(4),['国家','乡村','音乐','交通']);ax.tick_params(length=0,colors=ink,pad=5)
    for k,dom in enumerate(types):
        h='1978' if k==3 else '11873'
        for r,color in enumerate([teal,orange]):
            if n==0:v,lo,hi=q[dom]['contrasts'][['quote-neutral','choice-quote'][r]][h]['up']
            if n==1:v,lo,hi=q[dom]['cells']['choice'+str(r)]['drop']['u'+h]
            if n==2:v,lo,hi=b[dom][['term','topic'][r]]['all']['activation'][h]['clean']['z']
            y=k+(.15 if r else -.15)
            ax.barh(y,v,height=.2,color=color,alpha=.8)
            ax.plot([lo,hi],[y,y],color=ink,lw=1.3)
            ax.text(lo-.018*(lim[1]-lim[0]) if v<0 else hi+.018*(lim[1]-lim[0]),y,f'{v:+.2f}',ha='right'if v<0 else 'left',va='center',size=9,color=color)
            if not k:ax.text(.47*r,1.055,'●  '+keys[r],color=color,transform=ax.transAxes)
    ax.set_xlabel(['Up 变化','原样减单关  (logit)','有符号激活 z  ·  探索性'][n],labelpad=8)
fig.text(.026,.048,'负分差表示该单元压低目标词相对对手的得分。交通的中性、引用题未全过行为门。右图复用主实验原句，属事后校准。',size=10)
fig.savefig(R/'roles.png')
