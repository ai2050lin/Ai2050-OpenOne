"""Static scientific figure. Primary endpoints plus natural contrasts."""
from p4777_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4777')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})
def plot():
    v=read(R/'conclusion.json');states=list(csv.DictReader((release/'states.csv').open(encoding='utf8')))
    fig,(ax,b)=plt.subplots(1,2,figsize=(11,4.9),gridspec_kw={'width_ratios':[1.15,1]})
    fig.subplots_adjust(left=.068,right=.98,top=.76,bottom=.28,wspace=.24)
    fig.text(.037,.923,'P4777    同一个主题换答码后，跨表达写入保留了什么？',size=16,weight='bold')
    fig.text(.038,.853,'Llama-3.1-8B     /     64 对新引文     /     位置、角色与话题均衡     /     末冒号首词元',color='#526d83')
    ax.set_title('末位换指能量    保留的主题项与答码项',loc='left',size=11)
    b.set_title('B15–18 联合替换    接收题的平均正确码分差',loc='left',size=11)
    for q in (ax,b):q.grid(axis='y',alpha=.22);q.tick_params(length=0,pad=6);q.set_axisbelow(True)
    ax.set_ylim(0,55)
    b.axhline(0,color='#8fa1ae',linewidth=.8)
    for h,(key,col,mark,label)in enumerate(zip(names2,['#15569b','#ac5314'],['o','s'],['字母接收','角色接收'])):
        r=[x for x in states if x['node'].startswith('hs')and x['form']==key]
        layers=[int(x['node'][2:])for x in r]
        for fld,style in [('orderEvenTopic','-'),('orderEvenCode','--')]:
            ax.plot(layers,[float(x[fld])*100 for x in r],color=col,marker=mark,ms=4,lw=1.7,ls=style)
        u=v['results'][key]
        eligible=all(u[t]['eligible']for t in ['X','Y'])
        val=np.array([u['codes']['arms']['mid'+k]['margin']for k in ['00','01','10','11']])
        mid,lo,hi=val.T
        b.errorbar(np.arange(4)+(h-.5)*.20,mid,yerr=[mid-lo,hi-mid],marker=mark,ms=6,color=col,lw=1.6,capsize=3,ls='none',label=label+('' if eligible else '（诊断）'))
    ax.axvspan(15,19,color='#afc8d6',alpha=.20);ax.set_xticks([8,14,16,19,21,24,28,31])
    ax.set_yticks([0,10,20,30,40,50],[f'{v}%' for v in range(0,51,10)]);ax.set_xlabel('hs 索引，阴影为 B15–18 输入到输出')
    fig.text(.116,.163,'实线为主题项    ·    虚线为答码项',size=10)
    b.set_xticks(range(4),['同主题\n同码','同主题\n异码','异主题\n同码','异主题\n异码']);b.set_xlim(-.45,3.45)
    b.legend(loc='upper center',bbox_to_anchor=(.48,-.20),ncol=2,frameon=False)
    fig.text(.037,.091,'左图按主题对齐、平均两种引文顺序，除以平均前总换指能量。右图为跨表达供体，误差线为按句对重采样的 95% 区间。',size=9.4)
    fig.text(.037,.038,'两主题仅含音乐与食物。自然状态的能量比例不能解释为因果贡献，整组干预也不能分配到单个成员。',size=9.4,color='#536b80')
    fig.savefig(R/'competition.png',dpi=150)
if __name__=='__main__':plot()
