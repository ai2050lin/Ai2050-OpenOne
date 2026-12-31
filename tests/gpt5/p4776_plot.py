"""Static scientific plot of original-scale outcomes, no client assets."""
from p4776_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4776')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})
def plot():
    d=read(R/'conclusion.json')['results']
    fig,axes=plt.subplots(1,3,figsize=(13,5.6),gridspec_kw=dict(width_ratios=[1,1,1.12]))
    fig.subplots_adjust(left=.095,right=.98,top=.72,bottom=.2,wspace=.53)
    fig.text(.032,.91,'P4776   /   哪些写入改变了末位选择？',fontsize=17,weight='bold')
    fig.text(.032,.829,'Llama-3.1-8B    48 对新场景 × 16 种组合。每种问法 768 题，按首词元计分。',fontsize=11)
    for ax,title in zip(axes,['撤掉 B14–20 的写入','换成反指状态，再恢复写入','另一种问法 · 只改变一个因素']):
        ax.set_title(title,loc='left',fontsize=11,pad=17);ax.tick_params(length=0)
        ax.grid(axis='x',color='#e3ebf0',linewidth=.7);ax.set_axisbelow(True)
    for ax,labels in zip(axes[:2],[['原样','7 个头','56 个单元','两组联合','等幅对照'],['换 hs[14]','恢复头','恢复单元','两组恢复','跨说法恢复','换 hs[21]']]):
        ax.set_yticks(range(len(labels)),labels);ax.set_ylim(len(labels)-.45,-.55);ax.set_xlim(0,873);ax.set_xticks([0,192,384,576,768])
    ax=axes[2];ax.set_yticks(range(4),['位置','字母','角色','答案类别']);ax.set_ylim(3.6,-.6)
    ax.axvline(0,lw=1,color='#8394a2')
    for ix,(form,col,label) in enumerate([('letter','#007870','字母选择'),('role','#af5116','角色原词')]):
        f=d[form];b=f['arms']
        for ax,keys in zip(axes[:2],[['clean','offH','offM','offHM','peerHM'],['state14','state14H','state14M','state14HM','state14Other','state21']]):
            x=[b[k]['hit']for k in keys];y=np.arange(len(x))+.17*(2*ix-1)
            ax.barh(y,x,height=.28,color=col,label=label)
            for a,v in zip(x,y):ax.text(a+10,v,str(a),color=col,va='center',fontsize=8.7)
        x=np.array([f['mismatch'][k]['excess']for k in ['otherPos','otherLabel','otherRole','otherAnswer']])
        axes[2].errorbar(x[:,0],np.arange(4)+.13*(2*ix-1),xerr=np.abs(x[:,1:]-x[:,:1]).T,color=col,capsize=3,fmt='o' if not ix else 's',ms=5)
    axes[0].legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(-.08,-.11))
    fig.text(.40,.09,'左、中为答对数。右为相对四因素全匹配的分差绝对误差增量及 95% 区间。',fontsize=9)
    fig.text(.042,.026,'头与单元编号先在发现集固定。描述问法的资格另列。整层状态互换与候选群干预分开判定。',fontsize=9,color='#406078')
    fig.savefig(R/'formation.png',dpi=138)
if __name__=='__main__':plot()
