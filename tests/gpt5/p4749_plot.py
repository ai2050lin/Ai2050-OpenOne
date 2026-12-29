"""Static local figure. Fraction of the blocked-vs-native margin error removed."""
from p4749_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4749')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':10,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':130})

if __name__=='__main__':
    fig,(a,b)=plt.subplots(1,2,figsize=(12.6,5.5))
    fig.subplots_adjust(left=.112,right=.96,top=.746,bottom=.215,wspace=.43)
    fig.text(.025,.91,'词内回看受阻后，恢复哪些缓存最有效？',size=18,weight='bold')
    fig.text(.025,.839,'新物种与新问法   /   259 对同色植物，每模型 1,036 行   /   固定受损的末位入口，逐层重算后续读取',size=10.5)
    dat=[read(R/(k+'_results.json'))['new']for k in MODELS]
    for ax,labels,title,vals in [
        (a,['物名 K','物名 V','物名 KV','提问段 KV','全部前缀 KV'],'实测 · 恢复后分差误差降幅（%）',np.array([np.array(m['removed'])[[2,3,4,13,16]]for m in dat])),
        (b,['词嵌入','hs[8] 物名','全局参照','近邻参照','全局 · 对内差'],'预报 · 相对基线的误差降幅（%）',np.array([[m['forecastPct'][n] for n in ('embedding','name8','global','local')]+[m['residualPct']['global']]for m in dat]))]:
        ax.set_title(title,loc='left',pad=14)
        low,high=min(vals.min(),0),max(vals.max(),0)
        gap=(high-low)*.017
        ax.set_xlim(low-9*gap,high+9*gap)
        ax.axvline(0,color='#9aa7b6',lw=.8)
        for i,(name,c)in enumerate(zip(['Qwen3-14B','GLM-4-9B','Llama-3.1-8B'],['#29549a','#007d70','#b6500a'])):
            y=np.arange(5)+(i-1)*.25
            ax.barh(y,vals[i],height=.21,color=c,label=name)
            for q,v in zip(y,vals[i]):
                ax.text(v+(gap if v>=0 else -gap),q,f'{v:.1f}',va='center',ha='left'if v>=0 else'right',size=8.5)
        ax.set_yticks(np.arange(5),labels);ax.invert_yaxis()
        ax.spines[['left','bottom']].set_visible(False);ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True);ax.grid(axis='x',alpha=.16)
    fig.legend(*a.get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.015,.066),ncol=3,frameon=False)
    fig.text(.026,.033,'左图比较十一色 55 个分差与自然状态的偏离。右图预测 15 种干预的有符号变化，基线为训练均值，对内差以零为基线。负数表示误差增加。',size=9,color='#486477')
    fig.savefig(R/'paths.png',dpi=115);plt.close(fig)
