"""Offline scientific charts. Rows in a material family share one bootstrap weight."""
from p4685_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4685_fonts'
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
names=['Qwen3-14B','GLM-4-9B']
def panel(title,subtitle,h=5):
    f,axs=plt.subplots(1,2,figsize=(12,h))
    f.subplots_adjust(top=.727,bottom=.215,left=.082,right=.973,wspace=.265)
    f.text(.032,.904,title,fontsize=16,weight='bold')
    f.text(.032,.817,subtitle)
    for a,n in zip(axs,names):a.set_title(n,pad=12)
    return f,axs
def save(f,key,note):
    f.text(.032,.051,note,fontsize=9)
    f.savefig(B/(key+'.png'),dpi=145)
    plt.close(f)

def pair(name):return [read(B/f'{tag}_{name}.json') for tag in models]
def line(ax,x,y,c,label,marker=None,style='-'):
    ax.plot(x,y,style,label=label,color=c,marker=marker,lw=2)
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
def run():
    main=pair('metrics')
    f,axs=panel('问法改变后，材料和部位还能对应起来吗？','同一对材料轮换内外位置。每根柱为 192 题，分母来自 24 对材料的重复测量。')
    for ax,d in zip(axs,main):
        for g,c,dx in [(0,blue,-.18),(16,green,.18)]:
            y=[d['different'][f'{j}g{g}']['000']['original'] for j in range(3)]
            bars=ax.bar(np.arange(3)+dx,y,.34,color=c,label='正常位置' if not g else '问题位置 +16')
            ax.bar_label(bars,padding=2)
        ax.set(ylim=(0,230),yticks=[0,48,96,144,192],ylabel='原题答对数',xticks=range(3),xticklabels=['原词','同义','切开前后'])
        ax.legend(loc='lower left',ncol=2,fontsize=9)
    save(f,'questions','间隔只改 RoPE 序号。切开前后分别按外侧、内侧计分，切开后仍看得见外侧，需结合歧义对照。')
    f,axs=panel('从末位状态看同一对材料的内外关系','分别求外侧、内侧问题的换料差，再将两者相减。纵轴为该向量与原词提问向量的余弦。')
    for ax,tag in zip(axs,models):
        d=np.load(B/f'{tag}_profiles.npz')
        for q,key,label,c in [(1,'cosRepeat','同义提问',green),(2,'cosRepeat','切开前后',rust),(1,'otherPair','错配材料',gray),(1,'otherVocab','固定提问换陈述词',blue)]:
            line(ax,range(1,41),d[f'diff_{q}_0_{key}'][1:].mean((1,2)),c,label)
        ax.set(xlim=(1,40),xticks=[1,8,14,20,28,34,40],ylim=(-.23,1.06),xlabel='完成的层数',ylabel='平均余弦')
    f.subplots_adjust(top=.66)
    f.legend(*axs[0].get_legend_handles_labels(),ncol=4,loc='center',bbox_to_anchor=(.5,.768),frameon=False,fontsize=9)
    save(f,'map','24 对异色材料，正常位置，两种陈述词表取平均。错配按同顺序错开两对。嵌入层差为零，余弦无定义。')
    f,axs=panel('把前八层的新增计算转向，答案会怎样变？','删除新增差后，按每个词元原有的幅度加回。角度越大，保留的原方向投影越少。')
    for ax,d in zip(axs,pair('dose')):
        for theta,c,label in [(0,green,'原方向'),(60,blue,'旋转 60°'),(90,rust,'正交 90°')]:
            keys=['E']+[f'a{theta}_{i}'for i in range(1,5)]
            y=[d['all'][k]['goal'] for k in keys]
            line(ax,np.arange(5)/4,y,c,label,'o')
            ax.text(1.03,y[-1],str(y[-1]),color=c,va='center',weight='bold')
        ax.set(xticks=np.arange(5)/4,xlim=(-.02,1.16),ylim=(0,196),yticks=[0,48,96,144,192],ylabel='目标色胜出数',xlabel='加回剂量')
        ax.legend(loc='upper left',fontsize=9)
    save(f,'dose','每格 192 题，包括原来已预测目标色的题目。只改 hs[8] 记录段，B28 起沿用原题问题缓存。')
    f,axs=panel('各条路径能提前预测到什么程度？','纵轴是预测分差增益的平均绝对误差，越低越好。仅用模板是事后增加的强对照。')
    for ax,d,diag in zip(axs,main,pair('diagnostic')):
        for j,(key,label,c) in enumerate([('constant','常数',gray),('template','仅模板',blue),('match','嵌入匹配',green)]):
            y=d['prediction'][key]['mae'] if key!='template' else diag['templateMAE']
            bars=ax.bar(np.arange(3)+(j-1)*.265,y,width=.25,color=c,label=label)
            ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=2)
        ax.set_xticks(range(3),['末位 H','记录缓存 R','问题缓存 Q'])
        ax.set_ylim(0,ax.get_ylim()[1]*1.26)
        ax.legend(ncol=3,loc='upper right',fontsize=8)
    save(f,'forecast','每模型 1,152 条异色题。效应定义为全换分差减去缺该路径的分差。三项含有重叠交互，不可直接相加。')
    f,axs=panel('相近的末位方向，是否依赖相同的信息来源？','分别从完整换料中去掉一条路径。数值越高，去掉该路径后目标色的竞争优势下降越多。')
    for ax,d in zip(axs,main):
        arr=np.array([d['paths'][str(i)]['mean']for i in range(3)])
        ax.imshow(arr,aspect='auto',cmap='BuGn',vmin=0,vmax=6)
        ax.set_xticks(range(3),['末位 H','记录缓存 R','问题缓存 Q'])
        ax.set_yticks(range(3),['原词','同义','切开前后'])
        for (i,j),v in np.ndenumerate(arr):
            ax.text(j,i,f'{v:.3f}',ha='center',va='center',fontsize=13,color='white'if v>3 else '#173148')
    save(f,'paths','每格 384 题，单位是十一色竞争分差。均值可能掩盖逐题正负抵消，原始逐题数值见 paths.csv。')
    f,axs=panel('排除原色和目标色，哪个竞争者最强？','比较对完整换料结果中其余九色第一名的预测。常数预测也在评分时屏蔽两色。')
    for ax,d in zip(axs,main):
        y=[d['prediction'][k]['third'] for k in ['constant','mean','order','match']]
        bars=ax.bar(range(4),y,color=[gray,blue,purple,green],width=.62)
        ax.bar_label(bars,padding=3)
        ax.set(xticks=range(4),xticklabels=['常数','均值','顺序','嵌入匹配'],ylim=(0,540),ylabel='命中数 / 1,152')
    save(f,'third','命中第三色与预测第三色真正夺位是两个指标。后者还要求目标色超过原色、却没有超过其余竞争者。')
    if '--main' in sys.argv:return
    f,axs=panel('把问题说清楚后，能否找到内侧？','每种问法 192 题。外侧固定问切开前能看见的颜色，柱高表示内外两个问题同时答对。')
    for ax,d in zip(axs,pair('clarity')):
        h=d['differentHidden']
        y=[h['bothOld'],h['bothNew'],d['differentRevealed']['bothNew']]
        bars=ax.bar(range(3),y,color=[gray,green,blue],width=.6)
        ax.bar_label(bars,padding=3)
        ax.set(xticks=range(3),xticklabels=['切开后可见','切开前隐藏','切开会显露'],ylim=(0,201),yticks=[0,48,96,144,192],ylabel='内外同时正确数')
    save(f,'clarity','探索性补测。第二种与外侧问题只差 visible / hidden 一个词元，第三种同时改了两个词元。')
if __name__=='__main__':run()
