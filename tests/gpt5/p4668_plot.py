"""Color knowledge figures. Every plotted value comes from an observed branch."""
from p4668_eval import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4668_mpl')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
ink='#152e46'
teal='#007979'
gold='#ba501d'
purple='#67499b'
mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':11,'text.color':ink,
 'xtick.color':ink,'ytick.color':ink,'axes.titlecolor':ink,'axes.spines.top':False,
 'axes.spines.right':False,'axes.edgecolor':'#dbe3e9','axes.unicode_minus':False})
names=['Qwen3-14B','GLM-4-9B']
data=[read(B/(v+'_summary.json'))for v in ['qwen','glm']]
color_map=LinearSegmentedColormap.from_list('lake',['#eff8f8','#83d4ce','#085760'])
def setup(title,subtitle,rows=1):
    fig,axes=plt.subplots(rows,2,figsize=(11.8,5.8 if rows==1 else 8.2),squeeze=False)
    fig.subplots_adjust(left=.082,right=.968,top=.755 if rows==1 else .818,bottom=.254 if rows==1 else .14,hspace=.54,wspace=.24)
    fig.text(.044,.927,title,fontsize=18,weight='bold')
    fig.text(.044,.85 if rows==1 else .874,subtitle,fontsize=11,color='#395b70')
    return fig,axes
def save(fig,name,note):
    fig.text(.046,.044,note,fontsize=10)
    fig.savefig(B/(name+'.png'),dpi=142)
    plt.close(fig)
def plot_depth():
    fig,axes=setup('花色与叶色   /   等幅修正传播多久，会改变写入份额吗？',
                   '98 株，固定 B12 物名干预。各点用同一最终受损状态评分。合并五个题型群，统一修正向量长度。')
    for i,d in enumerate(data):
        ax=axes[0,i]
        ax.set_title(names[i],loc='left',weight='bold',fontsize=12)
        cells=[(20,19),(20,5),(28,5),(34,5)]
        selected=[d['effects'][f'b{k}d{n}']['plant_flower_leaf']['red'] for k,n in cells]
        for label,c,values in [
            ('该层题型群',teal,[v[f'from{k}_'][0]for v,(k,n) in zip(selected,cells)]),
            ('保持夹角的随机方向',gold,[np.mean([v[f'rot{j}_'][0]for j in range(3)])for v in selected]),
            ('始终用 B20 的修正',purple,[v['from20_'][0]for v in selected])]:
            ax.plot(np.arange(4),np.array(values)*100,marker='o',ms=6,lw=2,c=c,label=label,
                    ls='--' if c==purple else '-')
        ax.set_xticks(range(4),['B20\n19 层','B20\n5 层','B28\n5 层','B34\n5 层'])
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=100,decimals=0))
        ax.grid(axis='y',alpha=.2)
    bounds=[a.get_ylim() for a in axes[0]]
    for ax in axes[0]:ax.set_ylim(min(0,min(a for a,b in bounds)),max(101,max(b for a,b in bounds)))
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.079),ncol=3,frameon=False)
    save(fig,'depth','横轴上排为注入位置，下排为允许传播的层数。纵轴为写入项在红减绿总差上的投影，可受抵消影响。')
def plot_atlas():
    fig,axes=setup('跨属性调用图谱   /   相同剂量下，不同群如何影响颜色分数',
                   '每格为十一色去均值变化的均方根 × 1,000。每群 64 个单元，每个模型使用自己的统一剂量。',2)
    for i,d in enumerate(data):
        matrices=[]
        for k in (20,34):
            frame=d['atlas'][f'b{k}d{39-k}']
            matrices.append(np.array([frame['food'if j<2 else 'plant'][v]['color']for j,v in enumerate(labels)])*1000)
        top=np.max(matrices)
        for a,k,m in zip(axes[:,i],[20,34],matrices):
            a.imshow(m,aspect='auto',cmap=color_map,vmin=0,vmax=top)
            a.set_title(names[i]+f'   /   B{k}',loc='left',fontsize=12,weight='bold')
            a.set_yticks(range(6),['果皮','果肉','花色','叶色','叶序','花季'])
            a.set_xticks(range(7),['皮群','肉群','花色群','叶色群','叶序群','共同群','活跃群'])
            for y,x in np.ndindex(m.shape):
                a.text(x,y,f'{m[y,x]:.2f}',ha='center',va='center',fontsize=9,color='white' if m[y,x]>.71*top else ink)
    save(fig,'atlas','同模型上下共用色标。皮肉各 14 物，植物各 98 株。叶序与花季行看颜色分数受扰程度。花季未参与选群。')
def plot_transfer():
    fig,axes=setup('同一批向量换注入层   /   全部只传播五层',
                   '横轴为注入位置，纵轴为写入向量的来源层。各格给出同株花叶两问的写入投影份额。',2)
    for i,d in enumerate(data):
        for a,measure,title in zip(axes[:,i],['red','color'],['红减绿','十一色']):
            v=np.array([[d['effects'][f'b{k}d5']['plant_flower_leaf'][measure][f'from{src}_'][0]
                         for k in layers] for src in layers])
            a.imshow(v,aspect='auto',cmap=color_map,vmin=0,vmax=1)
            a.set_title(names[i]+'   /   '+title,loc='left',fontsize=12,weight='bold')
            a.set_xticks(range(3),['注入 B20','注入 B28','注入 B34'])
            a.set_yticks(range(3),['取自 B20','取自 B28','取自 B34'])
            for y,x in np.ndindex(v.shape):
                a.text(x,y,f'{v[y,x]:.1%}',ha='center',va='center',fontsize=12,color='white' if v[y,x]>.71 else ink)
    save(fig,'transfer','98 株，五组联合等幅。跨层搬运测试同一向量在不同位置的作用。不同层的参数和背景状态也会变化。')
if __name__=='__main__':
    check_write(B,1<<27)
    plot_depth()
    plot_atlas()
    plot_transfer()
