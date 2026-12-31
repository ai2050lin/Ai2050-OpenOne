"""Static scientific figure of the two prespecified comparisons."""
from p4778_stats import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4778')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,
 'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':10,'text.color':'#19334b','axes.labelcolor':'#19334b','axes.titleweight':'bold','xtick.color':'#536b80','ytick.color':'#19334b'})
def plot():
    v=read(R/'conclusion.json')['results']
    fig,grid=plt.subplots(2,2,figsize=(11.2,6.6),sharex='col',sharey='col',gridspec_kw={'width_ratios':[1,1.15]})
    fig.subplots_adjust(left=.108,right=.974,top=.8,bottom=.19,wspace=.22,hspace=.25)
    fig.text(.035,.942,'P4778    恢复一个神经元能救回多少？扩大干预层段会改变什么？',size=15,weight='bold')
    fig.text(.035,.889,'Llama-3.1-8B   /   每组 64 对引文   /   末位首词元   /   误差线按句对配对重采样，95% 区间',size=10)
    for row,(tag,label) in enumerate([('new','体育与天气 · L/R'),('old','音乐与食物 · 诊断')]):
        ax,b=grid[row]
        if not row:
            ax.set_title('双头阻断后    正确码分差的绝对误差减少量',loc='left',size=10)
            b.set_title('跨表达替换    同主题异码与异主题同码的分差之差',loc='left',size=10)
        ax.set_ylabel(label,labelpad=8)
        for q in (ax,b):
            q.grid(axis='y',alpha=.2);q.axhline(0,color='#758898',linewidth=1)
            q.tick_params(length=0,pad=5);q.set_axisbelow(True);q.margins(y=.15,x=.1)
        for h,(key,col,mark,title)in enumerate(zip(names2,['#18599c','#b15314'],['o','s'],['字母选择','角色选择'])):
            u=v[tag][key]['all']
            for q,vals in [(ax,[u['restore']['both']['branches'][k]for k in ['G','U','GU','equal']]),
                     (b,[u['window'][k]for k in windows])]:
                mid,lo,hi=np.array(vals).T
                q.errorbar(np.arange(4)+(h-.5)*.16,mid,yerr=[mid-lo,hi-mid],marker=mark,ms=5,color=col,lw=1.5,capsize=3,ls='none',label=title)
    ax.set_xticks(range(4),['只恢复 Gate','只恢复 Up','恢复乘积','等幅对照'])
    b.set_xticks(range(4),['B15–18','加 B14','加 B19–20','两侧都加'])
    fig.legend(*ax.get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.982,.921),ncol=2,frameon=False)
    fig.text(.035,.082,'左侧越高，越接近原题分差。右侧正值表示主题匹配占优，负值表示答码匹配占优。新旧面板的主题、示范与码词同时变化。',size=9.5)
    fig.text(.035,.036,'旧题含回放首选不一致的材料，整行仅为连续分差诊断。剔除相关句对的复核另见报告。',size=9.4,color='#536b80')
    fig.savefig(R/'chain.png',dpi=145)
if __name__=='__main__':plot()
