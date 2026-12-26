from p4664_base import *
import os
check_write(B,1<<27)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4664_mpl')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import csv
ink='#12334b'
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.unicode_minus':False,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink})
f,axs=plt.subplots(2,2,figsize=(11.5,6.8))
f.subplots_adjust(left=.1,right=.965,bottom=.158,top=.785,wspace=.23,hspace=.52)
f.text(.047,.938,'换入同类物体的 V，颜色判断偏移更小',weight='bold',size=17)
f.text(.047,.881,'P4664    新问法 Its normal color is    /    各图横轴为目标色对十个竞争色的分差漂移 RMS，越小越接近原始状态。')
for i,tag in enumerate(['qwen','glm']):
    d=read(B/(tag+'_comparison.json'))['all']
    example=[r for r in csv.DictReader((B/(tag+'_cross.csv')).open(encoding='utf-8-sig')) if r['target']=='草莓']
    v=[float(r['rms']) for r in example]
    for j,row in enumerate([d['rms'],v]):
        ax=axs[j,i]
        labels=['同类同色','跨类同色','同类异色','跨类异色'] if j==0 else ['石榴 · 红','玫瑰 · 红','香蕉 · 黄','玉米 · 黄']
        ax.barh([4,3,1.8,.8],row,.68,color=['#008280','#93acbd']*2)
        ax.set_yticks([4,3,1.8,.8],labels)
        ax.tick_params(length=0,pad=6)
        ax.set_xlim(0,[.8,1.95][i])
        ax.spines[:].set_visible(False)
        ax.grid(axis='x',lw=.65,color='#dde6e8')
        ax.set_axisbelow(True)
        ax.set_title(['Qwen3-14B','GLM4-9B'][i]+['   /   240 个物体均值','   /   单个目标「草莓」'][j],loc='left',weight='bold',size=12)
        for h,x in zip([4,3,1.8,.8],row):ax.text(x+.015*ax.get_xlim()[1],h,f'{x:.3f}',va='center',size=10)
f.text(.047,.035,'青色为同类，灰色为跨类。各模型用自己的分数尺度。每个目标的两种异色参照保持颜色相同，物名等长、与目标不共享词片。',size=10)
f.savefig(B/'cross.png',dpi=115,bbox_inches='tight',pad_inches=.21)
