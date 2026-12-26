from p4669_eval import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4669_mpl')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
ink='#18334b'
teal='#057d79'
brown='#b64c1c'
violet='#6b54a2'
mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':11,'text.color':ink,
 'xtick.color':ink,'ytick.color':ink,'axes.titlecolor':ink,'axes.spines.top':False,
 'axes.spines.right':False,'axes.edgecolor':'#dbe3e9','axes.unicode_minus':False})
tags=['qwen','glm']
titles=['Qwen3-14B','GLM-4-9B']
data=[read(B/(v+'_summary.json'))for v in tags]
def setup(title,subtitle,rows=1):
    fig,axes=plt.subplots(rows,2,figsize=(11.8,5.7 if rows==1 else 8.4),squeeze=False)
    fig.subplots_adjust(left=.083,right=.966,top=.75 if rows==1 else .8,bottom=.25 if rows==1 else .16,hspace=.5,wspace=.26)
    fig.text(.045,.922,title,fontsize=18,weight='bold')
    fig.text(.045,.847 if rows==1 else .87,subtitle,fontsize=11,color='#395b70')
    for ax in axes:
        for j in range(2):ax[j].set_title(titles[j],loc='left',weight='bold',fontsize=12)
    return fig,axes
def save(fig,name,note,ax=None):
    if ax is not None:
        fig.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.084),ncol=4,frameon=False)
    fig.text(.045,.038,note,fontsize=10)
    fig.savefig(B/(name+'.png'),dpi=138)
    plt.close(fig)
def main():
    fig,axes=setup('问花还是问叶   /   换问词、换位置，还能辨认焦点吗？',
        '在 A 模板上取花叶梯度差，在 B 模板上预测。每株的两种属性次序都判对才得分。')
    for ax,doc in zip(axes[0],data):
        for i,(kind,desc,col) in enumerate([('plant2','旧 98 株，留组',teal),('latin2','另 80 株学名',violet),('common2','同株俗名',brown)]):
            m,lo,hi=np.array([doc['at'][str(k)]['raw'][kind]['paired'][:3]for k in layers]).T*100
            x=np.arange(3)+.25*(i-1)
            ax.bar(x,m,label=desc,color=col,width=.219)
            ax.errorbar(x,m,yerr=np.maximum(0,[m-lo,hi-m]),fmt='none',ecolor=ink,capsize=3)
        ax.set_ylim(0,108)
        ax.axhline(50,ls=':',c=ink)
        ax.set_xticks(range(3),['B20','B28','B34'])
        ax.set_yticks(range(0,101,25),[f'{j}%'for j in range(0,101,25)])
    save(fig,'focus','误差线为分组重抽 99.167% 区间。虚线为 50% 保守门槛。输入是已测梯度，图中分数表示焦点辨识。',axes[0,0])
    fig,axes=setup('读取方向从哪里来   /   逐层反向传播的分解',
        '在 98 株上，对花叶两问的末位红减绿梯度作差。每项投影到 B20 的焦点差，保留正负号。')
    for ax,d in zip(axes[0],data):
        for off,kind,txt,c in [(-.18,'attn','注意力',teal),(.18,'mlp','MLP',brown)]:
            ax.bar(np.arange(21,40)+off,[d['formation'][str(j)][kind]*100 for j in range(21,40)],width=.36,label=txt,color=c)
        ax.axhline(0,lw=.7,color=ink)
        ax.set_xticks(np.arange(21,40,3),['B'+str(k)for k in range(21,40,3)])
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=100,decimals=0))
        ax.grid(axis='y',alpha=.18)
    save(fig,'formation','从右到左读。柱高之和再加最终读出项等于 100%。数值为梯度分解，各层可相互抵消。',axes[0,0])
    fig,axes=setup('抹去末位焦点差，哪些群能恢复原有响应？',
        '五个题型群合并后的十一色分差恢复投影，逐层单独干预。横轴为注入层，纵轴为物体与问题。')
    keys=['food0','plant2','latin2','common2','plant4','season4']
    labs=['皮肉','花叶','学名花叶','俗名花叶','叶序组','花季组']
    values=np.array([[[d['at'][str(k)]['rescue'][key]['recover']['joint'][0]*100 for k in layers]for key in keys]for d in data])
    vmax=max(abs(values).max(),.01)
    cmap=LinearSegmentedColormap.from_list('cause',['#b04618','#f6f7f5','#046c67'])
    for ax,m in zip(axes[0],values):
        ax.imshow(m,aspect='auto',vmin=-vmax,vmax=vmax,cmap=cmap)
        ax.set_xticks(range(3),['B20','B28','B34'])
        ax.set_yticks(range(6),labs,fontsize=10)
        for i,j in np.ndindex(m.shape):
            ax.text(j,i,f'{m[i,j]:+.2f}%',ha='center',va='center',c='white' if abs(m[i,j])>.67*vmax else ink)
    save(fig,'atlas','正值沿原响应恢复，负值进一步偏离。叶序组和花季组的问句都包含这两种属性，此处仅看它们对颜色分数的影响。')
if __name__=='__main__':
    check_write(B,1<<26)
    main()
