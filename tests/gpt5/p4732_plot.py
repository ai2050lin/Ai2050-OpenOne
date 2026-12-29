"""Static scientific figures. No client data or code."""
from p4732_panel import *
import os
check_write(R,1<<28)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4732')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'text.color':'#18344c','axes.labelcolor':'#18344c','axes.titleweight':'bold','figure.dpi':135})
pal=['#08776f','#b85621','#435aa4','#859aad']
def apple():
    d=R/'qwen';a=read(d/'arms.json')
    L=np.load(d/'path.npz')['logits']
    m=L[:,:,:,9]-L[:,:,:,4]
    fig,axs=plt.subplots(1,2,figsize=(10,4.1))
    for ax,j,label in zip(axs,[377,379],['flesh','edible interior']):
        ax.set_title(label,pad=10)
        for c,i,l in zip(pal,['natural','anchor','off32','fill_h14'],['自然','关 9998','关 32 单元','预测回填']):
            y=m[::2,a.index(i),j]
            ax.plot(range(34,40),y,color=c,label=l,lw=2,marker='o',ms=4)
            ax.text(39.12,y[-1]-(1.55 if i=='off32' and j==377 else 0),f'{y[-1]:+.2f}',fontsize=9,color=c,va='center')
        ax.set(xlim=(33.8,40),ylim=(-6,21),xticks=range(34,40),xticklabels=['B'+str(i)for i in range(34,40)])
        ax.grid(axis='y',color='#dfe7ea');ax.axhline(0,color='#667580',lw=.9);ax.tick_params(labelsize=9)
    axs[0].set_ylabel('白减绿分差')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.925),ncol=4,frameon=False,fontsize=9)
    fig.text(.045,.928,'青苹果果肉  /  两种问法关闭同一单元，后续轨迹分开',fontsize=14,weight='bold')
    fig.subplots_adjust(left=.085,right=.98,top=.72,bottom=.18,wspace=.18)
    fig.text(.045,.045,'Qwen3-14B   ·   各块后套用最终归一化与输出矩阵。只有 B39 是实际首词分差，其他点是中间读数。',fontsize=9)
    fig.savefig(R/'apple.png');plt.close(fig)
def compare():
    names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
    fig,axs=plt.subplots(1,3,figsize=(10,4.3))
    for ax,tag,name in zip(axs,MODELS,names):
        r=read(R/f'{tag}_report.json')['new']
        y=[r['blocking']['both'][k] for k in ['True','h14','mean','Active']]
        ax.set_title(name,pad=12,fontsize=11)
        ax.bar(range(4),y,color=pal,width=.65);ax.axhline(0,color='#657688',lw=.8)
        ax.set_xticks(range(4),['真群','预测','均值','活跃群'])
        ax.tick_params(labelsize=9)
        ax.grid(axis='y',color='#dfe7ea');ax.set_axisbelow(True)
        lo=min(0,min(y));hi=max(y);span=hi-lo
        ax.set_ylim(lo-.2*span,hi+.2*span)
        for j,v in enumerate(y):ax.text(j,v+(.045*span if v>=0 else -.08*span),f'{v:.1f}',ha='center',fontsize=9)
    fig.subplots_adjust(left=.075,right=.985,top=.78,bottom=.22,wspace=.26)
    fig.text(.04,.92,'末位同时屏蔽物名和部位后，哪种回填能恢复颜色分差？',fontsize=14,weight='bold')
    fig.text(.04,.075,'47 个物体 × 2 种问法 × 2 个部位，按各模型双遮后的十一色分差平方误差归一。负数表示损伤增加。',fontsize=9)
    fig.text(.04,.025,'真群与活跃群回填各题自然激活，预测采用 hs[14]，均值只用训练集。各图纵轴独立。',fontsize=9)
    axs[0].set_ylabel('误差减少（%）')
    fig.savefig(R/'rescue.png');plt.close(fig)
if __name__=='__main__':apple();compare()
