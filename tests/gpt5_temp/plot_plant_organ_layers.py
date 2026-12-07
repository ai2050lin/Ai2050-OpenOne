"""Plot the frozen discovery and held curves from a completed run, without reselecting any window."""
import json
import os
from pathlib import Path

root=Path(__file__).resolve().parents[2]
out=root/'tests/gpt5/result/plant_organ_colour_layers_v1'
os.environ['MPLCONFIGDIR']=str(root/'tests/gpt5_temp/mpl_plant_organ_layers_3715')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

font=r'C:\Windows\Fonts\msyh.ttc'
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
                     'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
record=Path(json.loads((out/'run-location.json').read_bytes())['record'])
work=Path(json.loads((record/'review.json').read_bytes())['scratch'])
result=json.loads((work/'conclusion.json').read_bytes())['sites']
fig,axes=plt.subplots(2,1,figsize=(9.2,6.35),sharex=True,layout='constrained')
fig.suptitle('Qwen3-14B 换问花或果时，哪一层能预报颜色分数的变化？',fontsize=17,fontweight='bold')
for ax,key,title,upper,ticks in zip(axes,('organ','answer'),('读出 flower / fruit 所在位置','读出模型即将作答的位置'),(36,105),([0,10,20,30],[0,25,50,75,100])):
    data=result[key]
    start=data['frozen_start_hs']-1
    ax.axvspan(start-.4,start+2.4,color='#D9D0B6',alpha=.58,linewidth=0,label='发现组选定窗口')
    ax.axhline(10,color='#777777',ls=':',lw=1.0)
    for rows,label,color,style in ((data['discovery_cv'],'发现组 · 逐属交叉验证','#545A66','--'),
                                   (data['held']['common'],'留出组 · 俗名问法一','#007775','-'),
                                   (data['held']['latin'],'留出组 · 学名问法二','#A24713','-')):
        ax.plot(np.arange(-1,40),[100*(1-r['mae']/r['mean']) for r in rows],color=color,ls=style,lw=2,label=label)
    ax.set_xlim(-1.3,39.3)
    ax.set_ylim(-8,upper)
    ax.set_yticks(ticks)
    ax.set_ylabel('平均误差降幅（%）')
    ax.set_title(title,loc='left',fontsize=13)
    ax.grid(axis='y',alpha=.15)
    ax.text(0,10.6,'10% 门槛',color='#666666',va='bottom',fontsize=9)
axes[0].legend(loc='upper left',frameon=False,ncol=2,fontsize=9)
axes[1].set_xticks([-1,4,9,14,19,24,29,34,39],['嵌入','B4','B9','B14','B19','B24','B29','B34','B39'])
axes[1].set_xlabel('原模型的解码块（B0 为第 1 块，B39 为末块）')
fig.savefig(out/'花果颜色的逐层预测.png',dpi=160,bbox_inches='tight')
