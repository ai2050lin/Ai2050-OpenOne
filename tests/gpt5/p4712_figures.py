"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4712_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4712_fonts'
check_write(fontdir,2<<20)
os.environ['MPLCONFIGDIR']=str(fontdir)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':'#afbdc6','axes.labelcolor':'#354f64','xtick.color':'#314962',
    'ytick.color':'#314962','text.color':'#173148','axes.titleweight':'bold'})
green,blue,rust,gray,purple='#007a70','#386897','#bd5031','#728698','#69539c'
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']

def intervals(fn,title,subtitle,labels,values,foot,units='',palette=None):
    n=len(labels)
    fig,axes=plt.subplots(1,3,figsize=(12.6,2.35+n*.50),sharey=True,sharex=True)
    fig.subplots_adjust(left=.143,right=.966,top=1-1.40/fig.get_figheight(),bottom=.68/fig.get_figheight(),wspace=.15)
    fig.text(.025,1-.34/fig.get_figheight(),title,weight='bold',fontsize=15)
    fig.text(.025,1-.66/fig.get_figheight(),subtitle,color='#526c83',fontsize=10)
    fig.text(.025,.21/fig.get_figheight(),foot,color='#526c83',fontsize=9.5)
    d=np.array(values);lo=min(0,d.min());hi=max(0,d.max());span=hi-lo
    for i,(ax,data) in enumerate(zip(axes,d)):
        ax.set_title(names[i],fontsize=11,pad=10)
        ax.set_yticks(np.arange(n),labels);ax.tick_params(axis='y',length=0,pad=8)
        ax.set_ylim(n-.45,-.55);ax.axvline(0,lw=1,color='#92a1b2')
        ax.set_xlim(lo-.06*span,hi+.41*span)
        ax.grid(axis='x',alpha=.15);ax.spines['left'].set_visible(False)
        ax.tick_params(axis='x',labelsize=8)
        for j,(val,left,right)in enumerate(data):
            col=palette[j] if palette else (green if left>0 else rust if right<0 else gray)
            ax.plot([left,right],[j,j],color=col,linewidth=2.1)
            ax.scatter([val],[j],color=col,zorder=4,s=32)
            ax.text(right+span*.045,j,(f'{val:+.1f}' if units else f'{val:+.2f}')+units,va='center',fontsize=9.5,color=col)
    fig.savefig(R/(fn+'.png'),dpi=155)
    plt.close(fig)
def make_charts():
    data=[read(R/(k+'_causal.json')) for k in MODELS]
    pred=[read(R/(k+'_predict.json')) for k in MODELS]
    source=[read(R/(k+'_sources.json')) for k in MODELS]
    intervals('qualification','同一个原词出现在另一组，模型能排除它吗？',
      '正值偏向指定对象，负值偏向首个干扰物。分差按单问偏好不同的组计算，两个出场顺序等权。',
      ['无重复 · 异组','无重复 · 同组','有重复 · 异组','有重复 · 同组','扣去无重复后\n组别效应'],
      [[d['diff']['cells'][j] for j in [1,5,3,7]]+[d['diff']['main']]for d in data],
      '仅看近义问法和第一个目标。最后一行给出校正后的 98.33% 区间，其他为逐项 95% 区间。轴单位为颜色分差。')
    intervals('rescue','消去组别差异后，哪些提示 K 能救回原来的路径作用？',
      '以两种组别的 K 中点为受损基线，比较 H 与 V 两条路径之差的平方误差降幅。各层补回幅度相同。',
      ['同词换物','换词族及物体','仅换句式','词族、物、句式全换','随机乱序'],
      [[np.array(d['rescue'][j]['R'])*100 for j in ['same','lex','frame','joint','noise']] for d in data],
      '40 组物体，按供体关系合并为 10 个重抽块，区间为探索性 95%。使用接收题真实的半差长度。','%')
    intervals('origin','组别差异如何到达提示词，再影响两条路径？',
      '以直接交换提示 K 的变化为参照。上半为 K 投影，下半为路径差投影。正值与完整交换同向，允许超过 100%。',
      ['K · 组别词直传','K · 其余位置','K · 两路联合','输出 · 组别词直传','输出 · 其余位置','输出 · 两路联合'],
      [[np.array(d[key][j]['proj'])*100 for key in ['K','A'] for j in ['mark','rest','all']] for d in source],
      '从 B8 开始仅改变提示词可见的指定缓存。B14–25 提示 K 送给后十处，其他输入保留。投影不是独立责任份额。','%',[purple,blue,green]*2)
    fields=['K','S','P','W','signed','route']
    labels=['提示 K 差','QK 分数差','注意力份额差','写入长度','有符号写入','路径优势']
    intervals('prediction','不看新题的后层结果，hs[14] 能提前预测什么？',
      '相对于训练均值的平方误差降幅。前五项仅计 B15–25，最后一项为 H 与 V 引起的十一色分数差。',
      labels,[[np.array(d[j]['by']['early14']['R'])*100 for j in fields] for d in pred],
      '40 个新物体组，逐项 95% 区间。高于零只说明胜过均值，还需比较词嵌入、简化匹配核和条件均值。','%')
if __name__=='__main__':make_charts()
