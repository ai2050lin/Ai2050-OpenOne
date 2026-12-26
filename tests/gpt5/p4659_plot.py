from p4659_metrics import *
import os
os.environ['MPLCONFIGDIR']=str(ROOT/'tests/gpt5_temp/p4659_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.unicode_minus':False,
 'text.color':'#1c3548','axes.labelcolor':'#1c3548','xtick.color':'#395362','ytick.color':'#395362',
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
colors58=['#007d76','#7560b1']
def panel(title,note,labels):
    fig,axes=plt.subplots(2,2,figsize=(14,8))
    fig.subplots_adjust(left=.067,right=.978,bottom=.11,top=.79,hspace=.55,wspace=.19)
    fig.text(.035,.923,title,weight='bold',fontsize=19)
    fig.text(.035,.875,note,fontsize=11)
    for i,label in enumerate(['Qwen3-14B','GLM-4-9B']):
        fig.text(.746+.128*i,.93,'● '+label,weight='bold',color=colors58[i],fontsize=11)
    for ax,txt in zip(axes.flat,labels):
        ax.set_title(txt,weight='bold',loc='left',pad=11,fontsize=12)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis='y',color='#e2e9ee')
        ax.axhline(0,color='#8fa4b3',lw=.8)
    return fig,axes.flat
def save(fig,name,note):
    fig.text(.035,.026,note,fontsize=10)
    fig.savefig(B/(name+'.png'),dpi=118)
    plt.close(fig)
def bars(ax,labels,ys):
    x=np.arange(len(labels))
    for j,vals in enumerate(ys):
        rect=ax.bar(x+(j-.5)*.395,vals,.37,color=colors58[j])
        labels58=[f'{y:.3f}' if abs(y)<.005 else f'{y:.2f}' for y in vals]
        ax.bar_label(rect,labels=labels58,color=colors58[j],padding=3,fontsize=9)
    ax.set_xticks(x,labels)
    ax.margins(y=.27,x=.04)
def dots(ax,labels,ys):
    for j,series in enumerate(ys):
        m,l,h=np.array(series).T
        ax.errorbar(np.arange(len(labels))+(j-.5)*.19,m,yerr=[m-l,h-m],color=colors58[j],capsize=4,fmt='o')
    ax.set_xticks(range(len(labels)),labels)
    ax.margins(y=.13,x=.10)

def main():
    check_write(B,128<<20)
    series=[read(B/(tag+'_new.json'))for tag in tags]
    extra=[read(B/(tag+'_transfer.json'))for tag in tags]
    def data(keys,point=False,sub='strict',ext=False):
        def value(i,j,k):
            metrics=extra[i][j]['decomposition'][sub] if ext else series[i][j][sub]
            return metrics[k][0] if point else metrics[k]
        return [[value(i,j,k)for k in keys for j in range(2)]for i in range(2)]
    names=['换名 · 英','换名 · 中','断读 · 英','断读 · 中']
    fig,(a,b,c,d)=panel('同一步扰动，换了读取对象还能复用吗？',
       '以米饭和馒头为例，先固定问尾状态，再替换物名或关闭后续直接读取。以下为 22 类 38 对。英、中表示受体物名。',
       ['① 来自另一名称的小步，转向后还剩多少相似度？','② 照搬原响应能减少多少误差？低于 0 表示不如预测零',
        '③ 两方向局部度量的复用得分，满分 1','④ 转向占响应传递误差的比例（其余为幅度变化）'])
    dots(a,names,data(['swap_Vcos','off_Vcos']))
    dots(b,names,data(['swap_Vreuse','off_Vreuse']))
    dots(c,names,data(['swap_Greuse','off_Greuse']))
    bars(d,names,data(['swap_V_angleShare','off_V_angleShare'],True,ext=True))
    save(fig,'geometry','点线为按细类重抽的逐项 95% 区间。复用得分按目标能量归一化。④ 为封存后的误差分解。断读会重新分配注意力。')
    fig,(a,b,c,d)=panel('从“米饭”到 steamed rice，补多少才有效？',
        '上排为单例和整体救援。下排为新物体的提前预测误差，越低越好。所有剂量策略都在原模型上实际运行。',
        ['① 英文物名米饭，沿中文差异补回的实测曲线','② 整体救援率 R，低于 0 表示比擦除损伤更大',
         '③ 方向匹配 A 的加权绝对误差','④ 调用成本 B 的加权绝对误差'])
    for i,tag in enumerate(tags):
        y=measured(tag,3)
        def loss(k):return energy(y['open_native'][0,0]-y['open_'+k][0,0])
        a.plot([-.25,0,.25,.5,1],[1-loss(k)/loss('erase')for k in ['negative','erase','quarter','half','full']],'-o',color=colors58[i])
        a.scatter(np.load(B/(tag+'_forecast.npy'))[4,0,0,2],1-loss('h8')/loss('erase'),marker='*',s=165,color=colors58[i],edgecolors='white',zorder=4)
    a.set_xticks([-.25,0,.25,.5,1])
    a.margins(y=.16)
    dots(b,['¼ 英','¼ 中','hs8 英','hs8 中','直接 英','直接 中'],data(['R_quarter','R_h8','R_direct']))
    labels=['均值','词形','嵌入','hs4','hs8']
    for ax,key in [(c,'A'),(d,'B')]:
        bars(ax,labels,np.array(data(['open_'+key+'err_'+k for k in methods[:5]],True)).reshape(2,5,2).mean(-1))
    save(fig,'dose','星号标出 hs8 的封存选量。R 衡量十一色分数恢复，非答对率。下排先按类别汇总，再将两种物名等权平均，分项见区间表。')
if __name__=='__main__':main()
