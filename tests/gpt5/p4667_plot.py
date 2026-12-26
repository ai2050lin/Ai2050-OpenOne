from p4667_eval import *
import os
os.environ["MPLCONFIGDIR"]=str(ROOT/'tests/gpt5_temp/p4667_mpl')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patches as patches
ink='#152e46';teal='#087b7a';gold='#b75720'
mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':11,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.titlecolor':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#dbe3e9','axes.unicode_minus':False})
tags=['qwen','glm'];titles=['Qwen3-14B','GLM-4-9B']
stats=[read(B/(v+'t.json'))['frames']['B'] for v in tags]
def header(fig,title,subtitle):
    fig.text(.048,.946,title,fontsize=19,weight='bold')
    fig.text(.048,.895,subtitle,fontsize=11,color='#435e70')
def save(fig,name):
    fig.savefig(B/(name+'.png'),dpi=145,facecolor='white')
    plt.close(fig)
def primary():
    fig,axs=plt.subplots(2,2,figsize=(11.2,6.8))
    fig.subplots_adjust(left=.10,right=.965,top=.8,bottom=.15,hspace=.58,wspace=.23)
    header(fig,'固定物名写入，换问题后哪些群的作用更大？','按问题选 64 个单元，减去同域其他问题群的平均影响。横轴为十一色去均值分数变化的 RMS 差 × 1,000。')
    for j,d in enumerate(stats):
        for i,(measure,text,col)in enumerate([('save','天然写入量',teal),('unit','写入量配平',gold)]):
            ax=axs[i,j]
            ax.set_title(titles[j]+'   /   '+text,loc='left',weight='bold',fontsize=12)
            dat=np.array([d['all'][str(k)][measure]['contrasts'][0][:3]for k in layers])*1000
            ax.axvline(0,ls='--',c='#678094',lw=1)
            for k,(m,l,h)in enumerate(dat):
                ax.plot([l,h],[k,k],lw=2,c=col)
                ax.scatter(m,k,c=col,s=44,edgecolor='white',zorder=3)
                ax.text(h+(.13 if i==0 else .022),k,f'{m:+.3f}',va='center',fontsize=10,c=col)
            ax.set_yticks(range(3),['B20','B28','B34'])
            ax.set_ylim(2.5,-.5)
            ax.set_xlim((-.45,9.3)if i==0 else (-.24,1.24))
            ax.grid(axis='x',alpha=.19)
    fig.text(.05,.046,'62 个家族等权，重抽 5,000 次。横线为 99.167% 区间。上下排量程不同。影响幅度增大不保证答对。',fontsize=10)
    save(fig,'contrast')
    fig,axs=plt.subplots(2,2,figsize=(11.6,8.3))
    fig.subplots_adjust(left=.1,right=.973,top=.82,bottom=.14,hspace=.56,wspace=.23)
    header(fig,'B34 读取图谱   /   同一群也会影响别的问题','行是当前问题，列是开发集挑出的群。每格为干预影响的十一色 RMS × 1,000，按题平均。方框标出题群匹配。')
    cmap=LinearSegmentedColormap.from_list('light',['#eff8f8','#99d9ce','#086463'])
    labs=['果皮','果肉','花色','叶色','叶序']
    for j,d in enumerate(stats):
        for i,measure in enumerate(['save','unit']):
            ax=axs[i,j]
            a=np.array(d['all']['34'][measure]['heat'])*1000
            ax.imshow(a,cmap=cmap,aspect='auto',vmin=0)
            ax.set_xticks(range(7),labs+['共同','活跃'])
            ax.set_yticks(range(5),labs)
            ax.set_title(titles[j]+'   /   '+['天然写入量','写入量配平'][i],loc='left',fontsize=12,weight='bold')
            for y,x in np.ndindex(a.shape):
                ax.text(x,y,f'{a[y,x]:.2f}',ha='center',va='center',fontsize=10,c='white' if a[y,x]>.72*a.max()else ink)
                if x==y:ax.add_patch(patches.Rectangle((x-.48,y-.47),.96,.94,fill=False,ec='#da7528',lw=1.6))
    fig.text(.045,.045,'各图分别着色，跨图比较请看数字。叶序行记录问叶序时的颜色分数变化，不能用来判断叶序事实学得好坏。',fontsize=10)
    save(fig,'atlas')
def detail():
    fig,axs=plt.subplots(1,2,figsize=(11.5,5.6))
    fig.subplots_adjust(left=.08,right=.965,top=.75,bottom=.27,wspace=.21)
    fig.text(.045,.914,'换个问题，差异发生在写入还是后续读取？',fontsize=18,weight='bold')
    fig.text(.045,.838,'交叉搬运七组同物修正，分解“红减绿”分差。纵轴为写入变化的投影份额，其余为后续读取。虚线为等长换词。',fontsize=10)
    for j,tag in enumerate(tags):
        x=read(B/(tag+'_decomp.json'))
        ax=axs[j];ax.set_title(titles[j],loc='left',fontsize=12,weight='bold')
        ax.axhline(.5,ls=':',c='#9faab5')
        for key,col,name in zip(['skin_flesh','flower_leaf','leaf_order'],[gold,teal,'#68549b'],['果皮 / 果肉','花色 / 叶色','叶色 / 叶序']):
            for frame in ['C','B']:
                ys=np.array([x[frame][str(k)][key]['red'][0]for k in layers])
                main=frame=='B'
                ax.plot(range(3),ys,'o-'if main else '--',c=col,alpha=1 if main else .52,lw=2 if main else 1.4,label=name if main else None)
        ax.set_xticks(range(3),['B20','B28','B34']);ax.set_yticks([0,.25,.5,.75,1],['0','25%','50%','75%','100%'])
        ax.grid(axis='y',alpha=.18)
    low=min(ax.get_ylim()[0] for ax in axs)
    high=max(ax.get_ylim()[1] for ax in axs)
    for ax in axs:ax.set_ylim(low,high)
    fig.legend(*axs[0].get_legend_handles_labels(),ncol=3,loc='lower center',bbox_to_anchor=(.5,.088),frameon=False)
    fig.text(.05,.045,'实线为主模板。皮肉 14 物，其余各 98 株。两项平分交互，份额是有符号投影。横轴为三个独立干预层。',fontsize=10)
    save(fig,'exchange')
if __name__=='__main__':
    check_write(B,1<<27)
    primary()
    if (B/'glm_decomp.json').exists():detail()
