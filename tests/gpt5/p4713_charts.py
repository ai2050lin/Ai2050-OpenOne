"""Offline, publication-style interval plots. No client code."""
from p4713_score import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4713_fonts'
check_write(fontdir,4<<20)
os.environ['MPLCONFIGDIR']=str(fontdir)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':'#b4c2cb','xtick.color':'#435d72',
    'ytick.color':'#1c3852','text.color':'#173148','axes.titleweight':'bold','axes.unicode_minus':False})
teal,blue,rust,muted,violet='#00766b','#306b9f','#ad431f','#6a8191','#7147a3'
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
def figure(stem,title,note,cats,labels,values,foot,series,unit=100,cols=None):
    n=len(labels);height=2.03+n*.73
    fig,axes=plt.subplots(1,3,figsize=(13.0,height),sharey=True)
    fig.subplots_adjust(left=.136,right=.96,top=1-1.50/height,bottom=.60/height,wspace=.17)
    fig.text(.022,1-.31/height,title,weight='bold',fontsize=15)
    fig.text(.022,1-.63/height,note,color='#425e73',fontsize=10)
    fig.text(.022,.18/height,foot,color='#425e73',fontsize=9.5)
    colors0=cols or [teal,blue,rust]
    for j,k in enumerate(cats):
        fig.text(.022+.216*j,1-.94/height,'●  '+k,color=colors0[j],fontsize=10,weight='bold')
    data=unit*np.array(values)
    a=min(0,data.min());b=max(0,data.max());width=b-a
    for i,ax in enumerate(axes):
        ax.set_title(names[i],fontsize=11,pad=7)
        ax.set_yticks(np.arange(n),labels);ax.tick_params(axis='y',length=0,pad=7)
        ax.set_ylim(n-.5,-.5);ax.axvline(0,lw=.9,color='#8ba2b2')
        ax.set_xlim(a-.05*width,b+.34*width)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis='x',alpha=.15);ax.spines['left'].set_visible(False)
        ax.tick_params(axis='x',labelsize=8)
        for h in range(n):
            if h%2==0:ax.axhspan(h-.48,h+.48,color='#f3f7f9',zorder=-1)
            for j,(avg,lo,hi) in enumerate(data[i,h]):
                y=h+(j-(len(cats)-1)*.5)*(.32 if len(cats)<3 else .265)
                color=colors0[j];ax.plot([lo,hi],[y,y],color=color,lw=1.9)
                ax.scatter([avg],[y],s=26,color=color,zorder=4)
                digits=1 if unit==100 else 2
                ax.text(hi+.04*width,y,f'{avg:.{digits}f}'+series,fontsize=9,va='center',color=color)
    fig.savefig(R/(stem+'.png'),dpi=148);plt.close(fig)
def draw():
    zs=[read(R/f'{tag}_summary.json') for tag in MODELS]
    ds=[read(R/f'{tag}_diagnostic.json') for tag in MODELS]
    figure('selection','选 A 组内和选 B 组外，模型能找到同一目标吗？',
       '要求选中间物体。正值偏向目标，负值偏向逐字匹配的干扰物，其余选择计零。',
       ['指定组内','另一组外'],['物名首词片','十一色首选'],
       [[ [z['behavior'][h][k]for h in ['in','out']]for k in ['nameNet','net']] for z in zs],
       '单位为净首选率的百分点。物名用全 32 组，颜色仅计两物单问异色的组。区间按组重抽，逐指标 98.33%。','',cols=[blue,rust])
    figure('sources','哪些位置把组别变化传到提示词？',
       'B8 起只换提示词能读到的指定缓存。以 B14–25 整换提示 K 的变化为目标，按平方误差降幅比较。',
       ['提示 K 的重建','反指路径差的重建'],['布局和组号','描述词','物名','提问前六处','三句陈述整体','陈述与提问联合'],
       [[[z['source'][k][h]['R']for h in ('K','A')]for k in pieces]for z in zs],
       '每模型 256 个接收条件，32 组重抽的 95% 区间。各路允许信息重叠，数值不可相加。负值表示比不换更差。','%')
    figure('rescue','消去组别差异后，哪种供体能恢复原来的路径差？',
      '比较实测救援与用 hs[14] 预报的救援。为使量纲一致，均为 16 个供体配对块内降误差率的等权均值。',
      ['实测','普通 K 距离','下游割线加权'],['同词换物','只换词族','只换句式','三项全换','A/B 重命名','内外反匹配'],
      [[[ci(np.asarray(v)[:,j])for v in [z['actual'],z['pred']['euclid14'],z['pred']['secant14']]]for j in range(6)]for z in zs],
      '各层按真实接收题半差等幅，区间按配对块重抽。这里衡量的是两种干预之差，未测自由生成。','%',cols=[teal,muted,violet])
    figure('metric','哪种距离更能提前预报救援？',
       '横轴为预测与实测救援率的平均绝对误差，单位为百分点，越小越好。各模型独立拟合。',
       ['六种等幅条件平均','只看三项全换'],['旧面板固定值','普通 K 距离','注意力加权','下游割线加权'],
       [[[z['metrics'][k][h]for h in ['mae','joint']] for k in ['fixed','euclid14','read14','secant14']]for z in zs],
       '16 个供体配对块，探索性 95% 区间。三种距离以 hs[14] 为预报入口，固定值不使用新题状态。','')
if __name__=='__main__':draw()
