"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4703_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4703_fonts'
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
q=dict(np.load(R/'q/arms.npz'))
j=59
values=[q[label][j] for label in ['baseReplay','direct','indirect','joint','wrongJoint']]+[q['base'][2*j+1]]
fig,ax=plt.subplots(figsize=(11.8,4.15))
fig.subplots_adjust(left=.13,right=.94,top=.76,bottom=.235)
fig.text(.032,.895,'山羊耳朵换成玻璃盘  /  单开任一路都选白，合起来才选绿',fontsize=15,weight='bold')
x=np.arange(6)[::-1]
ax.set_yticks(x,['原样','只开直接','只开六处','两路同时打开','直接 + 错组等幅','自然问玻璃盘'])
vals=np.array([v[9]-v[4]for v in values])
ax.barh(x,vals,height=.59,color=[gray,blue,purple,green,rust,green])
ax.axvline(0,color='#677787',lw=.8)
ax.set_xlim(-3.8,5.8)
for p,value,v in zip(x,vals,values):
    lab={9:'白',4:'绿',3:'灰'}[int(v.argmax())]
    ax.text(value+(.11 if value>=0 else -.11),p,f'{value:+.2f}   {lab}胜',ha='left' if value>=0 else 'right',va='center')
ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
fig.text(.032,.046,'Qwen3-14B  ·  第 118 行  ·  横轴为白减绿的分数差，标注为十一色首选。错配时绿超过白，但灰又超过绿。仅表示模型偏好。')
fig.savefig(R/'case.png',dpi=160)
plt.close(fig)
