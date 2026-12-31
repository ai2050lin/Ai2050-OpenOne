"""Static scientific plots of sign, paired gain, and role-specific accuracy."""
from p4768_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4768')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,
 'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold'})
ink='#153552';teal='#007D79';orange='#B6512B';blue='#2D6495'


db=read(R/'conclusion.json')
z=db['new'];ar=z['arms']
fig,axs=plt.subplots(2,2,figsize=(12.8,8.2),dpi=125)
fig.subplots_adjust(top=.815,bottom=.115,hspace=.62,wspace=.37,left=.123,right=.959)
fig.text(.042,.932,'同一个冒号前，格式指令如何影响下一词元？',size=20,weight='bold',color=ink)
fig.text(.043,.876,'P4768    /    Llama-3.1-8B 基础版    /    64 个留出物体 × 3 语言 × 3 属性 × 2 格式    /    新句式 1,152 条，组内等长',size=11)
def bars(ax,title,names,amounts,colors,lim,frm):
    ax.set_title(title,loc='left',pad=13,fontsize=12.5)
    ax.set_yticks(range(len(names)),names);ax.tick_params(length=0,pad=6,colors=ink)
    ax.set_xlim(lim);ax.invert_yaxis();ax.axvline(0,color='#a3b6c5',lw=.85)
    ax.set_xticks([])
    for j,(v,c)in enumerate(zip(amounts,colors)):
        x=v[0]if type(v)==list else v
        ax.barh(j,x,.51,color=c,alpha=.89)
        if type(v)==list:
            ax.plot(v[1:],[j,j],color=ink,lw=2)
        ax.text((max(0,v[2])if type(v)==list else x)+.017*(lim[1]-lim[0]),j,format(x,frm),va='center',fontsize=10)
bars(axs[0,0],'01   列表首选空格的次数  /  每格 64 条',['英语','中文','西班牙语'],[sum(db['strata'][l+'_'+a+'_1']['space']for a in attr)for l in LANG],[blue]*3,(0,220),'d')
axs[0,0].set_title('01   列表首选空格  /  每种语言 192 条，短答均为 0',loc='left',pad=13,fontsize=12)
bars(axs[0,1],'02   格式配对领先缩小量  /  logit',['切格式来源','同层另头','同头错来源','切物名来源'],[z['otherStyle']['loss'][k]for k in ['fmtCut','fmtCtl','fmtWrong','objCut']],[teal,blue,blue,orange],(-.035,.29),'.3f')
bars(axs[1,0],'03   切格式来源的效果  /  分属性与语言',['颜色','形状','质地','英语','中文','西班牙语'],[db['byTask'][k]['compression']for k in attr+LANG],[teal]*3+[blue]*3,(0,.42),'.3f')
bars(axs[1,1],'04   首选偏离原样的次数  /  越低越接近原样',['双来源切除','回填候选 16','回填对照 16','回填末层 2'],[ar[k]['flips']for k in ['cutBoth','allBack','ctrlBack','terminalBack']],[ink,orange,blue,blue],(0,204),'d')
fig.text(.042,.04,'横线为按物体重采样的 95% 区间。格式来源指 B14/H12 读取的指令词段。回填 B29 候选群净增 2 次偏离，未确认其承担中介作用。',size=10)
fig.savefig(R/'paths.png',facecolor='white')
