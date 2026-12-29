"""Static local scientific figures for P4722. No client assets."""
from p4722_score import *
import os
check_write(R,1<<30)
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/plot4722')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'axes.labelcolor':'#374959','text.color':'#193348','axes.titleweight':'bold','figure.dpi':145})
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
labels=['花色','叶色','叶序','花季']
def traceplot():
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
    for ax,tag,title in zip(axes,MODELS,names):
        f=np.load(R/tag/'test.npz')
        for a,u,c in zip([f['hs'],*f['branch'].transpose(1,0,2,3,4)],['末位残差状态','注意力写入','门控乘积','MLP 写入'],['#34346f','#db7939','#187e80','#a24577']):
            y=a[:,test][:,:,off].mean((1,2))
            if u=='末位残差状态':y=y[1:]
            start=1
            ax.plot(np.arange(len(y))+start,y,color=c,label=u,linewidth=1.8)
        ax.grid(axis='y',alpha=.2)
        ax.set_ylim(-.1,1.04)
        ax.set_title(title)
        ax.set_xlabel('已完成的层数')
        ax.axhline(0,c='#a9b6c0',lw=.8)
    axes[0].set_ylabel('跨问题物种差向量的平均余弦')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='lower center',frameon=False)
    fig.suptitle('同一对物种，换问题后还沿着相同方向变化吗？',fontsize=14,fontweight='bold')
    fig.subplots_adjust(left=.075,right=.99,bottom=.27,top=.76)
    fig.savefig(R/'trace.png',bbox_inches='tight',pad_inches=.14)
    plt.close(fig)
def matrix():
    fig,axes=plt.subplots(2,3,figsize=(10.7,7.3))
    for col,(tag,title) in enumerate(zip(MODELS,names)):
        data=read(R/tag/'summary.json')
        for ax,k in zip(axes[:,col],list(data)[1:]):
            y=np.array(data[k]['recovery'][1])*100
            vals=y.copy();np.fill_diagonal(vals,np.nan)
            mat=ax.imshow(vals,cmap='RdBu',norm=TwoSlopeNorm(0,vmin=-100,vmax=100))
            for i,j in itertools.product(range(4),repeat=2):
                text=f'{y[i,j]:.0f}'if i!=j else '自救'
                ax.text(j,i,text,color='#8e989d'if i==j else 'white'if abs(y[i,j])>55 else '#172737',ha='center',va='center',fontsize=11)
            ax.set_title(f'{title}  ·  B{k}',fontsize=11)
            ax.set(xticks=range(4),yticks=range(4),xticklabels=labels,yticklabels=labels)
            if not col:ax.set_ylabel('来源属性')
            if ax==axes[1,col]:ax.set_xlabel('目标属性')
            for spine in ax.spines.values():spine.set_visible(False)
            ax.tick_params(length=0)
    fig.suptitle('等幅跨属性救援   /   留出 132 属，恢复率 %',fontsize=15,fontweight='bold')
    fig.subplots_adjust(top=.885,bottom=.13,wspace=.26,hspace=.32,left=.072,right=.985)
    fig.text(.5,.018,'蓝色表示接近原响应，红色表示偏离更远。自救为回放正控，色阶截于 ±100%，数字保留实际值。',ha='center',fontsize=10)
    fig.savefig(R/'matrix.png',bbox_inches='tight',pad_inches=.17)
    plt.close(fig)
def coverage():
    fig,axs=plt.subplots(1,3,figsize=(12,3.6),sharey=True)
    for ax,tag,name in zip(axs,MODELS,names):
        bh=read(R/tag/'summary.json')['behavior']
        for f,color,txt in zip(range(3),['#126b75','#d2813e','#abb3bf'],['完整学名','只有属名','Unknown']):
            y=np.array([b['full'][f]/b['known']*100 for b in bh])
            ax.bar(np.arange(4)+(f-1)*.247,y,width=.235,color=color,label=txt)
        ax.set_xticks(np.arange(4),[f"{a}\nn={b['known']}" for a,b in zip(labels,bh)])
        ax.set_ylim(0,104);ax.set_title(name);ax.grid(axis='y',alpha=.2)
    axs[0].set_ylabel('候选集命中率 %')
    fig.legend(*axs[0].get_legend_handles_labels(),ncol=3,loc='lower center',frameon=False)
    fig.suptitle('自然问答基线   /   长问法，有目录记录的物种',fontsize=14,fontweight='bold')
    fig.subplots_adjust(top=.77,bottom=.275)
    fig.savefig(R/'coverage.png',bbox_inches='tight',pad_inches=.15)
    plt.close(fig)
if __name__=='__main__':traceplot();matrix();coverage()
