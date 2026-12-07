"""Render already registered prediction and intervention endpoints from the archived report."""
import json
import os
from pathlib import Path

root=Path(__file__).resolve().parents[2]
out=root/'tests/gpt5/result/object_span_colour_mediation_v1'
os.environ['MPLCONFIGDIR']=str(root/'tests/gpt5_temp/mpl_3711_colour')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

font_manager.fontManager.addfont(r'C:\Windows\Fonts\msyh.ttc')
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=r'C:\Windows\Fonts\msyh.ttc').get_name(),
                     'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'font.size':11})
with (out/'run-location.json').open() as f:
    record=Path(json.load(f)['record'])
report=json.loads((Path(json.loads((record/'review.json').read_bytes())['scratch'])/'conclusion.json').read_bytes())
fig,axs=plt.subplots(1,2,figsize=(10.9,4.05),layout='constrained')
fig.suptitle('Qwen3-14B 读到的颜色信息与干预效应',fontsize=17,fontweight='bold')
pos=np.arange(4)
colors=('#246282','#b25629')
for frame,color,offset in zip(('0','1'),colors,(-.18,.18)):
    panel=report['predictions'][frame]
    vals=[panel['mae']]+[panel['baselines'][k]['mae'] for k in ('embedding','mean','spelling')]
    bars=axs[0].bar(pos+offset,vals,width=.34,color=color,label='问法'+str(int(frame)+1))
    axs[0].bar_label(bars,fmt='%.2f',fontsize=9,padding=2)
axs[0].set_xticks(pos,['八头实测','物名嵌入','训练均值','物名拼写'])
axs[0].set_ylim(0,2.6)
axs[0].set_title('88 个物名 · 预测十一种颜色的分数',loc='left')
axs[0].set_ylabel('平均绝对误差（logit，越低越好）')
axs[0].legend(frameon=False,ncol=2,loc='upper left',fontsize=9)
items=['green-0','green-1','gray-0','gray-1']
for metric,color,offset,label in zip(('source','rescue'),colors,(-.09,.09),('切断物名写入','恢复末层单元')):
    vals=[report['cells'][k][metric]['matched_median'] for k in items]
    axs[1].scatter(vals,pos+offset,s=48,color=color,label=label,zorder=3)
axs[1].axvline(0,color='#777777',lw=.8)
axs[1].axvline(.10,color='#555555',ls='--',lw=1)
axs[1].annotate('预设效应下限',(.098,2.6),ha='right',fontsize=9)
axs[1].set_yticks(pos,['绿色 · 问法1','绿色 · 问法2','灰色 · 问法1','灰色 · 问法2'])
axs[1].set_ylim(3.6,-.65)
axs[1].set_xlim(-.045,.12)
axs[1].set_title('40 个绿灰参照物名 · 每色每式 20 个',loc='left')
axs[1].set_xlabel('相对等幅对照的分差变化中位数（logit）')
axs[1].legend(frameon=False,ncol=2,loc='lower center',fontsize=8)
for ax in axs:
    ax.tick_params(length=3)
fig.savefig(out/'预测与路径干预.png',dpi=160,bbox_inches='tight')
