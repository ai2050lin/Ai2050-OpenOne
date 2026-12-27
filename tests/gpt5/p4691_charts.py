"""Offline scientific charts. Two prompts for an object share one bootstrap weight."""
from p4691_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4691_fonts'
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
names=['Qwen3-14B','GLM-4-9B']
def panel(title,subtitle,h=5):
    f,axs=plt.subplots(1,2,figsize=(12,h))
    f.subplots_adjust(top=.727,bottom=.215,left=.082,right=.973,wspace=.265)
    f.text(.032,.904,title,fontsize=16,weight='bold')
    f.text(.032,.817,subtitle)
    for a,n in zip(axs,names):a.set_title(n,pad=12)
    return f,axs
def save(f,key,note):
    f.text(.032,.051,note,fontsize=9)
    f.savefig(B/(key+'.png'),dpi=145)
    plt.close(f)

from p4691_predict import center,levels
def data(tag,key):
    return read(B/f'{tag}_{key}.json')
def bars(ax,labels,values,palette,fmt='.3f',ymax=None):
    sticks=ax.bar(np.arange(len(values)),values,width=.64,color=palette)
    ax.set_xticks(np.arange(len(values)),labels)
    ax.set_ylim(0,ymax or max(values)*1.21)
    ax.bar_label(sticks,labels=[format(v,fmt)for v in values],padding=3,fontsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.15)
f,axes=panel('类别关系怎样从物名传到问尾？','每个模型独立用原问的三组参照识别另一问的 96 个新物名。三组分数等权，横轴为经过的 Transformer 块数。',5.5)
for ax,m in zip(axes,models):
    g=data(m,'geometry')
    ax.plot([r['probe']['vote'][0] for r in g['curve']],color=gray,lw=1.4,label='末位')
    ax.axhline(.125,color=gray,ls=':',lw=1)
    for k,label,c in [('name','物名平均',blue),('suffix','末四位联合',green)]:
        ax.plot(levels,[g[k+str(i)]['probe']['vote'][0]for i in levels],'-o',color=c,label=label)
    ax.set(ylim=(0,1.05),xticks=[0,4,8,14,20,30,40])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False,loc='lower right')
save(f,'route','点线为八选一机会水平。类别标签只用于分组参照与评分。测试物名和任何其他物名均不共享名称词片。')
f,axes=panel('恢复相同颜色分布，哪种回补更有效？','hs[14] 问尾四位置。纵轴为相对自然输出的十一色均方误差，越低越好。跨问法回补均匹配各自被删分量的长度。',5.5)
for ax,m in zip(axes,models):
    r=data(m,'score')['14']['risk']
    cross=data(m,'cross')['open']
    v=[r[k]['value'][0]for k in ['noC','ownC','noD','wrongD','ownD']]+[cross['angleD']['risk']['value'][0]]
    bars(ax,['去共同','回补共同','去余项','同类错物\n余项','同物另问\n余项','等角错物\n余项'],v,[gray,green,gray,rust,green,blue])
save(f,'rescue','等角对照为补充诊断。错物方向与原余项的夹角也匹配同物回补，几何接近能解释部分优势。余项还可含词形。')
f,axes=panel('提前预测十一色，整体分数改善，前两名分差未改善','横轴为预测方法。分差误差按原模型首两名的固定顺序计算。只评估首问，两项误差分别比较，越低越好。',5.4)
for ax,m in zip(axes,models):
    d=data(m,'score')['prediction']
    for i,(k,label,c) in enumerate([('mse','十一色均方误差',blue),('gap','分差绝对误差',rust)]):
        sticks=ax.bar(np.arange(4)+.36*(i-.5),[d[w]['metrics'][k]for w in ['mean','8','direct','joint']],width=.35,color=c,label=label)
        ax.bar_label(sticks,fmt='%.2f',padding=3,fontsize=9)
    ax.set_xticks(np.arange(4),['总体均值','hs[8] 联合','hs[14] 直接','hs[14] 联合'])
    ax.set_ylim(0,ax.get_ylim()[1]*1.25)
    ax.legend(frameon=False,loc='upper right',ncol=2,fontsize=9)
save(f,'prediction','联合方法先估计类别权重，再估计物体偏移。每组参照各 24 个物体，在两模型进入 B14 前分别封存预测。')
f,axes=panel('樱桃这一题，两模型都选红，提前预测都选绿','首问  Consider the cherry.  What is its usual color? Answer:    ｜    纵轴为减去十一色平均值后的分数。',5.5)
for ax,m in zip(axes,models):
    v=data(m,'case')
    x=np.arange(11)
    ax.bar(x-.18,center(np.array(v['raw'][0])),width=.36,color=green,label='原模型')
    ax.bar(x+.18,v['prediction'][0],width=.36,color=rust,label='提前预测')
    ax.set_xticks(x,list('黑蓝棕灰绿橙粉紫红白黄'))
    ax.axhline(0,color=gray,lw=.7)
    ax.legend(frameon=False,loc='upper left')
save(f,'case','同类物体可以共用一部分计算，但水果的共同倾向不足以预测樱桃的具体颜色。这里只比较原模型的十一色选择。')
f,axes=panel('清除问尾信息后，后段还能从哪里读取物名？','补充实验。纵轴为仍选中原模型赢家的比例。关闭 V 只切断 B14–39 末四位直接读取物名内容的路径。',5.5)
for ax,m in zip(axes,models):
    d=data(m,'cross')
    v=[d[s][key]['matches']['value'][0]for s in ('open','off')for key in ('intact','neither')]
    bars(ax,['原样','只清问尾\n共同与余项','只关物名 V','两者同时'],v,[gray,green,blue,rust],'.1%',1.16)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
save(f,'reread','每个物体两种问法，三组参照等权。保留原物名 K 与其他位置的间接路径，变化幅度不能相加为各路径的贡献比例。')
from p4691_predict import unit
f,axes=plt.subplots(2,3,figsize=(13.6,7.4))
f.subplots_adjust(top=.84,left=.094,bottom=.152,right=.907,hspace=.32,wspace=.22)
f.text(.036,.937,'换一批物名，换一种问法，同类物体的状态何时开始相似？',fontsize=16,weight='bold')
f.text(.036,.883,'行是 96 个测试物体，列是 72 个参照物体。每格是一个跨问法物体对，按同一类别顺序展示。')
labels=['哺乳','鸟','无脊椎','树木','水果','蔬菜','材料','饮品']
cmap=LinearSegmentedColormap.from_list('rel',[rust,'#fffdfa',green])
for row,m in enumerate(models):
    for col,(k,slots,caption) in enumerate([(0,slice(0,1),'输入物名均值'),(8,slice(2,6),'hs[8] 末四位'),(14,slice(2,6),'hs[14] 末四位')]):
        a,b=[np.load(d/f'f{k}.npy').astype(float).reshape(n,2,6,-1)[:,:,slots].reshape(n,2,-1)for d,n in [(B/(m[0]+'t'),72),(B/m[0],96)]]
        parts=[]
        for bank in a.reshape(3,24,2,-1):
            u,v=bank.mean(0)
            parts.append(unit(b[:,1]-v)@unit(bank[:,0]-u).T)
        mat=np.hstack(parts)[np.arange(96).reshape(4,8,3).transpose(1,0,2).ravel()][:,np.arange(72).reshape(3,8,3).transpose(1,0,2).ravel()]
        ax=axes[row,col]
        im=ax.imshow(mat,cmap=cmap,vmin=-.8,vmax=.8,aspect='auto',interpolation='nearest')
        ax.set_title(names[row]+'   ·   '+caption,fontsize=10)
        ax.set_yticks(5.5+12*np.arange(8),labels if col==0 else ['']*8,fontsize=8)
        ax.set_xticks(4+9*np.arange(8),labels if row==1 else ['']*8,fontsize=8)
        ax.tick_params(length=0)
        for i in range(1,8):
            ax.axvline(9*i-.5,c='#384453',alpha=.25,lw=.45)
            ax.axhline(12*i-.5,c='#384453',alpha=.25,lw=.45)
f.colorbar(im,cax=f.add_axes([.929,.19,.013,.61]),ticks=[-.8,-.4,0,.4,.8],extend='both')
f.text(.036,.043,'颜色为按参照组和问法中心化后的余弦。各面板色标一致。对角方块代表同类不同物，顺序来自外部类别，计算相似度时不输入类别。',fontsize=9)
f.savefig(B/'map.png',dpi=145)
plt.close(f)
