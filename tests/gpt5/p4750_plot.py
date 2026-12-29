"""Static local figure. Paired interaction ablations and out-of-sample forecasts."""
from p4750_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4750')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':10,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':130})

if __name__=='__main__':
    fig,(a,b)=plt.subplots(1,2,figsize=(12.6,5.35))
    fig.subplots_adjust(left=.136,right=.957,top=.748,bottom=.228,wspace=.54)
    fig.text(.026,.915,'物名 K 和 V 的交互从哪里来，能提前预测吗？',size=17,weight='bold')
    fig.text(.026,.84,'259 对同花色植物，双名称双向互换    /    每模型 1,036 行，各测两个层位    /    负值表示能量或误差增加',size=10.5)
    dat=[read(R/(k+'_scores.json'))for k in MODELS]
    left=np.array([[x['interaction']['remove'],x['interaction']['clamp'],*x['interaction']['reduction'][1]]for x in dat])
    right=np.array([[x['forecast'][g]['pct']['joint']for g in ['a','v','j','pair']]for x in dat])
    for ax,labels,title,vals in [(a,['去掉当前层乘积','固定后续 Q','固定 Q · 较早层','固定 Q · 较晚层'],'实测 · 末端交互能量降幅（%）',left),
            (b,['选择变化','内容变化','头内乘积','同色两物交互差'],'预报 · 联合核的误差降幅（%）',right)]:
        ax.set_title(title,loc='left',pad=15)
        low,high=min(vals.min(),0),max(vals.max(),0)
        gap=(high-low)*.019
        ax.set_xlim(low-9*gap,high+9*gap)
        ax.axvline(0,color='#9aa7b6',lw=.8)
        for i,(name,c)in enumerate(zip(['Qwen3-14B','GLM-4-9B','Llama-3.1-8B'],['#29549a','#007d70','#b6500a'])):
            y=np.arange(4)+(i-1)*.25
            ax.barh(y,vals[i],height=.20,color=c,label=name)
            for q,v in zip(y,vals[i]):
                ax.text(v+(gap if v>=0 else -gap),q,f'{v:.1f}',va='center',ha='left'if v>=0 else'right',size=8.5)
        ax.set_yticks(np.arange(4),labels);ax.invert_yaxis()
        ax.spines[['left','bottom']].set_visible(False);ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True);ax.grid(axis='x',alpha=.16)
    fig.legend(*a.get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.015,.07),ncol=3,frameon=False)
    fig.text(.025,.028,'左图按 55 个分差的四格交互平方计量。右图以训练均值为基线，对内差以零为基线。实际干预使用全维，内容和乘积预测每个 KV 头抽取 4 个坐标。',size=9,color='#486477')
    fig.savefig(R/'paths.png',dpi=111);plt.close(fig)
