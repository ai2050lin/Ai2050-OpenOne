"""Standalone scientific report figure for P4775; no client changes."""
from p4775_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4775')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#17344c','axes.labelcolor':'#17344c','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#17344c'})
def plot():
    d=read(R/'conclusion.json')['results'];c=read(R/'cross_conclusion.json')['results']
    fig,axes=plt.subplots(1,3,figsize=(13.4,5.5),gridspec_kw=dict(width_ratios=[1,1.02,1]))
    fig.subplots_adjust(left=.11,right=.98,top=.72,bottom=.23,wspace=.44)
    fig.text(.035,.91,'P4775   /   选中哪一句，谁在传递指向？',fontsize=17,weight='bold')
    fig.text(.035,.83,'Llama-3.1-8B    每个词族 48 对场景，轮换语序、选择方式和目标。仅评估首词元。',fontsize=10.5)
    for ax,title in zip(axes,['两次选择均答对 ／ 192','换成相反指向后答对 ／ 384','补测 · 跨说法救援答对 ／ 192']):
        ax.set_title(title,loc='left',fontsize=11,pad=17);ax.tick_params(length=0)
        ax.grid(axis='x',color='#e3ebf0',linewidth=.7);ax.set_axisbelow(True)
    ax=axes[0];ax.set_yticks(range(6),['字母','先后顺序','说话人原词','近义词','无字母描述','错位提示'])
    ax.set_ylim(5.6,-.6);ax.set_xlim(0,220);ax.set_xticks([0,48,96,144,192]);ax.axvline(96,ls='--',color='#788998',lw=1)
    ax=axes[1];ax.set_yticks(range(4),['原样','只换末位','只换缓存','一起换']);ax.set_ylim(3.65,-.65);ax.set_xlim(0,442);ax.set_xticks([0,96,192,288,384])
    ax=axes[2];ax.set_yticks(range(6),['原样','反指受损','同向整态','反向整态','同向差值','换句差值']);ax.set_ylim(5.6,-.6);ax.set_xlim(0,220);ax.set_xticks([0,48,96,144,192])
    for ix,(fam,col) in enumerate([('country','#007d77'),('rock','#b55821')]):
        f=d[fam];g=c[fam]['letter']['all']
        for ax,x in zip(axes,[[f[k]['arms']['clean']['both']for k in modes],[f['letter']['arms'][k]['hits']for k in ['clean','state','cache','both']],[g[k]['hit']for k in ['clean','damage','same','opposite','difference','other']]]):
            y=np.arange(len(x))+.18*(2*ix-1)
            ax.barh(y,x,height=.29,color=col,label=fam)
            for a,b in zip(x,y):ax.text(a+ax.get_xlim()[1]*.012,b,str(a),color=col,va='center',fontsize=8.7)
    axes[0].legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(-.05,-.115))
    fig.text(.405,.097,'字母题，hs[21] 末位与此后前缀 KV',ha='left',fontsize=9)
    fig.text(.709,.097,'短模板，近义词 → 字母题（供体未过门）',ha='left',fontsize=9)
    fig.text(.035,.035,'虚线为双中资格门槛（须超过一半）。右图沿用句对，更换问法，属探索性干预。答对与恢复原首选分开计。',fontsize=9,color='#406078')
    fig.savefig(R/'routing.png',dpi=145)
if __name__=='__main__':plot()
