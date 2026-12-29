"""Offline static scientific exhibits, no client integration."""
from p4746_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4746')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':130})
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
palette=['#087166','#B35427','#335393']
data=[read(R/f'{k}_metrics.json')for k in MODELS]

fig,ax=plt.subplots(2,3,figsize=(13.0,7.3))
fig.subplots_adjust(left=.073,right=.972,top=.8,bottom=.16,wspace=.20,hspace=.49)
fig.text(.055,.934,'跨名称对齐增强后，能恢复多少颜色分差？',fontsize=18,weight='bold')
fig.text(.055,.88,'每模型 384 组同色四物 · 方向优势为真别名与错物的余弦差 · 分差误差越小越好',fontsize=11)
colors=['#146f69','#ae4f24','#46638f']
for j,(label,v) in enumerate(zip(names,data)):
    a,b=ax[:,j];z=v['qual']['main'];g=z['U']
    for u in [a,b]:
        u.grid(axis='y',color='#dde4e7',alpha=.8)
        u.set_axisbelow(True)
        u.spines['bottom'].set_color('#9baeb9')
        u.spines['left'].set_color('#9baeb9')
        u.tick_params(length=0,pad=6)
    a.set_title(label,fontsize=12,loc='left',pad=10)
    for idx,stage in enumerate(['natural','noHistory']):
        y=[g['embed'][0]]+[g[stage+str(q)][0] for q in range(1,9)]
        a.plot(range(9),y,marker=['o','s'][idx],markersize=4,color=colors[idx],lw=2.3,ls=['-','--'][idx])
        a.text(8.3,y[-1],f'{y[-1]:.3f}',color=colors[idx],va='center',fontsize=10)
    a.set_xlim(-.2,10.6);a.set_xticks(range(0,9,2),['嵌入','2','4','6','hs[8]'])
    a.set_ylim(0,1.16*max(w['qual']['main']['U']['natural'+str(i)][0]for w in data for i in range(1,9)))
    b.set_title(['B24–28','B22–24','B15–16、B21'][j]+'  末位写入',loc='left',fontsize=11,pad=9)
    yy=[z['MSE'][k] for k in [1,2,11,4,5]]
    b.bar(range(5),yy,width=.64,color=['#687d90','#9caebc','#476298',colors[0],colors[1]])
    b.set_xticks(range(5),['删除','删近邻','嵌入救','预测救','错配救'],fontsize=9)
    b.set_ylim(0,max(yy)*1.23)
    for i,f in enumerate(yy):b.text(i,f+.028*max(yy),f'{f:.3f}',ha='center',va='bottom',fontsize=9)
ax[0,0].set_ylabel('物名方向优势 U')
ax[1,0].set_ylabel('55 个分差的均方误差')
fig.legend(ax[0,0].lines,['自然','禁止物名词内回看'],frameon=False,loc='upper right',bbox_to_anchor=(.97,.976),ncol=2)
fig.text(.055,.058,'删除只去掉窗口内相对同组均值的个体写入。预测救援使用截至 hs[14] 的信息。上下两项为分开干预，未验证整条中介链。',fontsize=10)
fig.savefig(R/'formation.png',dpi=148)
