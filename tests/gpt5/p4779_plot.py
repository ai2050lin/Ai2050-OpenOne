"""Static scientific figure of the fixed head and neuron measurements."""
from p4779_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4779')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})

def plot():
    v=read(R/'conclusion.json')
    fig,axes=plt.subplots(2,2,figsize=(12,7.7))
    fig.subplots_adjust(left=.085,right=.975,top=.815,bottom=.165,wspace=.26,hspace=.45)
    fig.text(.031,.946,'P4779    更换答码与排列后，10857 的作用跟着什么变化？',size=16,weight='bold')
    qualifier='全部通过行为门' if v['allEligible']else '含未过行为门的条件，仅作全池诊断'
    fig.text(.031,.897,f'Llama-3.1-8B   /   {v["retained"]} 题   /   {qualifier}   /   按引文对重采样',size=10)
    titles=['单元救援    绝对分差误差的减少量','单元救援    方向对比及 98.33% 区间','阻断上游    Up 变号题目比例（%）','跨表达替换    主题与答码的分差效应']
    for ax,title in zip(axes.flat,titles):
        ax.set_title(title,loc='left',size=11,pad=12)
        ax.tick_params(length=0,pad=5);ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
        ax.axhline(0,color='#8493a0',lw=.9);ax.margins(y=.18,x=.12)
    a1,a2,a3,a4=axes.flat
    for k,(key,lab,mark,color)in enumerate([('letter','字母选择','o','#18599c'),('role','角色选择','s','#aa5019')]):
        x=np.arange(3)+(k-.5)*.19;g=v['groups'][key]
        q=np.array([v['effects'][key][p]['gain'] for p in ['second','RY','weather']])
        a2.errorbar(x,q[:,0],yerr=abs(q[:,1:]-q[:,:1]).T,fmt=mark,color=color,ms=6,capsize=4,label=lab)
        y=[g['arms'][f'off{mask}']['flip']*100/g['n']for mask in [1,2,4,3,5,7]]
        a3.bar(np.arange(6)+(k-.5)*.36,y,width=.34,color=color)
    a2.legend(frameon=False,loc='upper right',bbox_to_anchor=(1.01,1.62),ncol=2,fontsize=10)
    a2.set_xticks(range(3),['第二项 − 首项','R/Y − L/X','天气 − 体育'])
    a3.set_xticks(range(6),['H8','H24','H27','8+24','8+27','三头'])
    cells=list(csv.DictReader((release/'order.csv').open(encoding='utf8')))
    for k,(lab,col,mark)in enumerate([('首项','#236b68','o'),('第二项','#974778','s')]):
        series=[np.mean([float(r['gain'])for r in cells if r['token']==w and int(r['rank'])==k])for w in words]
        a1.bar(np.arange(4)+(k-.5)*.36,series,width=.34,color=col,label=lab)
    a1.set_xticks(range(4),words);a1.legend(frameon=False,ncol=2,loc='upper left',fontsize=9)
    for k,(p,lab,col,mark)in enumerate([('T','主题 T','#236b68','o'),('C','答码 C','#974778','s')]):
        z=np.array([v['groups']['all']['windows'][w][p] for w in ['mid','b19','b20','tail','joint']])
        a4.errorbar(np.arange(5)+(k-.5)*.16,z[:,0],yerr=abs(z[:,1:]-z[:,:1]).T,fmt=mark,color=col,ms=6,capsize=4,label=lab)
    a4.set_xticks(range(5),['B15–18','B19','B20','B19–20','B15–20']);a4.legend(frameon=False,ncol=2,loc='upper left',fontsize=9)
    fig.text(.032,.083,'上排    双头阻断后恢复 10857。左图按正确答码及其展示位置汇总，右图正值表示前一组改善更多。',size=10)
    fig.text(.032,.037,'下排    左图为真实阻断，H8 属于 B15，H24 与 H27 属于 B17。右图合并问法，误差线为 95% 区间，越高越依赖匹配。',size=10)
    fig.savefig(R/'orthogonal.png',dpi=140);plt.close(fig)
if __name__=='__main__':plot()
