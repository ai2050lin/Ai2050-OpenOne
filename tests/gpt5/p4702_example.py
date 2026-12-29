"""One held-out case, illustrating competition with a third color."""
from p4702_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4702_fonts')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#afbdc6','axes.labelcolor':'#354f64','xtick.color':'#314962','ytick.color':'#314962','text.color':'#173148'})
a=np.load(R/'q/arms.npz')
u=np.array([a['base'][2050],a['base'][2048],*[a[k][1]for k in ('name','turn6','turnPair','turnWrong')]])
fig,ax=plt.subplots(figsize=(11.5,4.05))
fig.subplots_adjust(left=.075,right=.98,bottom=.26,top=.76)
fig.text(.038,.888,'铜勺与棉裙  /  倒序移植时，哪一组缓存能让首选从白转红？',weight='bold',fontsize=15)
ax.set_xticks(range(6),['原问棉裙','自然问铜勺','只换物名','只换六处 V','正确配套','错配玻璃桥'])
ax.grid(axis='y',color='#e3ebef');ax.set_axisbelow(True)
ax.axvspan(3.55,4.45,color='#e1f5ed',zorder=-1)
for off,k,n,c in [(-.21,8,'红','#c24b33'),(0,9,'白','#68747e'),(.21,1,'蓝','#3165a0')]:
    x=np.arange(6)+off
    ax.scatter(x,u[:,k],s=52,color=c,label=n,zorder=5)
    for j,p in enumerate(x):
        ax.text(p,u[j,k]+(.37 if k!=1 else -.65),f'{u[j,k]:.2f}',ha='center',color=c,fontsize=8)
ax.set_ylim(10.4,18.8)
ax.set_ylabel('颜色分数')
ax.legend(frameon=False,ncol=3,loc='lower right')
fig.text(.038,.054,'Qwen3-14B  ·  留出第 2050 行  ·  展示十一色中的三色。正确配套后红色只领先蓝色 0.048 分。颜色为模型偏好。')
fig.savefig(R/'case.png',dpi=156)
plt.close(fig)
