"""Static local figures; no client changes."""
from p4739_panel import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4739')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':128})
p=['#08766a','#c44e26','#3758a0','#8694a1']
names=['Qwen 9998','GLM 8436','Llama 7726']
data=[read(R/f'{tag}_results.json')['sets']['object'] for tag in MODELS]
m=[read(R/f'{tag}_metric.json')['object'] for tag in MODELS]
def draw():
    fig,A=plt.subplots(1,3,figsize=(12.8,4.65))
    fig.subplots_adjust(top=.71,bottom=.23,left=.067,right=.974,wspace=.34)
    fig.suptitle('浅层能否提前预测深层变化？    P4739  ·  384 个物体 × 两种新问法',fontsize=15,y=.985,fontweight='bold')
    for j,(ax,title) in enumerate(zip(A,['Gate 和 Up 增量','下游敏感度','直接回填后的十一色恢复'])):
        ax.axhline(0,color='#778799',lw=.9)
        values=[]
        for i,d in enumerate(data):
            for key in ([0,1] if j==0 else [j+2]):
                points=[100*(d['arms']['z'+k]['recovery'] if j==2 else d['early'][k]['skill'][key]) for k in ['0','8','14']]
                values.extend(points)
                ax.plot(np.arange(3),points,marker='o' if key!=1 else 's',ms=5,linestyle='--'if key==1 else '-',lw=2,color=p[i],label=names[i]if key!=1 else None)
        ax.set_title(title,pad=11)
        ax.set_xticks([0,1,2],['词嵌入','hs[8]','hs[14]'])
        ax.set_xlim(-.2,2.2)
        ax.tick_params(length=0,pad=5)
        r=max(0,max(values))-min(0,min(values))
        ax.set_ylim(min(0,min(values))-.1*r,max(0,max(values))+.1*r)
        ax.grid(axis='y',alpha=.13);ax.set_ylabel('减误率（%）')
    fig.legend(*A[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.92),ncol=3,frameon=False)
    fig.text(.5,.049,'左图实线为 Gate，虚线为 Up。前两图对照为训练均值，右图对照为保持双钳。低于零表示误差增加。',ha='center',fontsize=10)
    fig.savefig(R/'prediction.png')
    fig,ax=plt.subplots(1,3,figsize=(12,4.4),sharey=True)
    fig.subplots_adjust(top=.76,bottom=.22,left=.06,right=.98,wspace=.16)
    fig.suptitle('固定同一写入方向后，后五层如何改变读取增益',fontsize=15,fontweight='bold',y=.979)
    for i,(a,d) in enumerate(zip(ax,data)):
        vals=np.array([z['aligned']for z in list(d['sensitivity'].values())[4:]]).reshape(5,2)-1
        for j,lab in enumerate(['固定注意力输出','固定 MLP 输出']):
            a.bar(np.arange(5)+.38*(j-.5),vals[:,j]*100,width=.36,color=p[j],label=lab)
        start=[35,35,27][i]
        a.set_xticks(np.arange(5),['B'+str(start+v)for v in range(5)])
        a.set_title(names[i]);a.axhline(0,lw=.8,color='#778799')
        a.grid(axis='y',alpha=.15);a.tick_params(length=0)
    ax[0].set_ylabel('相对自由响应的投影变化（%）')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.917),ncol=2,frameon=False)
    fig.text(.5,.042,'每次只固定一个分支，后续继续计算。正值表示固定后增益上升，负值表示固定后增益下降。',ha='center',fontsize=10)
    fig.savefig(R/'sensitivity.png')
if __name__=='__main__':draw()
