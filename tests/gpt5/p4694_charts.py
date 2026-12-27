"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4694_score import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4694_fonts'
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

def result(m,name):
    return read(B/f'{m}_{name}.json')
chinese=list('黑蓝棕灰绿橙粉紫红白黄')
from matplotlib.patches import Rectangle
palette=['#303c49','#417bb1','#88614d','#64748b','#157b64','#bd5a21','#ae4b78','#80529d','#b13d39','#fafafa','#ebc24b']
def setup(ax):
    ax.grid(axis='y',alpha=.15)
    ax.set_axisbelow(True)
def line(ax,x,y,col,label):
    a,b,c=np.array(y).T
    ax.fill_between(x,b,c,color=col,alpha=.12)
    ax.plot(x,a,'o-',color=col,label=label,markersize=3)
def bars(ax,vals,tags,cols,fmt='.1%',notes=None):
    setup(ax)
    ax.set_xticks(np.arange(len(vals)),tags)
    b=ax.bar(np.arange(len(vals)),vals,color=cols,width=.62)
    ax.bar_label(b,labels=notes or [format(v,fmt)for v in vals],padding=4,fontsize=10)
    if fmt.endswith('%'):ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(min(-.16 if min(vals)<0 else 0,min(vals)*1.45),max(vals)*1.32)
f,axs=panel('同一对供体，换接收者后棕色与蓝色的竞争如何改变？','首问第 77 组。格内上行为十一色赢家，下行为棕色减蓝色的分差。横向相减，再将两行作差。',6.4)
for ax,m in zip(axs,models):
    case=result(m,'mechanism')['case']
    grid=np.array(case['dynamic'])[[1,2,4,5]].reshape(2,2,11)
    ax.set_xlim(0,3)
    ax.set_ylim(2.5,0)
    ax.set_xticks([.5,1.5,2.5],['读沙漠','读湖泊','沙漠 − 湖泊'])
    ax.xaxis.tick_top()
    ax.set_yticks([.5,1.5],['泥浆','池塘'])
    ax.tick_params(length=0)
    for s in ax.spines.values():s.set_visible(False)
    g=grid[:,:,2]-grid[:,:,1]
    diff=g[:,0]-g[:,1]
    for a in range(2):
        for b in range(3):
            if b==2:
                label=f'{diff[a]:+.3f}'
                color='#e7eef5'
                fg='#19304b'
            else:
                n=grid[a,b].argmax()
                label=f'{chinese[n]}胜出\n{g[a,b]:+.3f}'
                color=palette[n]
                fg='#233448'if n in [9,10]else 'white'
            ax.add_patch(Rectangle((b+.013,a+.02),.974,.96,color=color))
            ax.text(b+.5,a+.51,label,ha='center',va='center',color=fg,fontsize=12,weight='bold')
    ax.text(1.5,2.3,f'四格交互  {diff[0]-diff[1]:+.3f}',ha='center',color=green,weight='bold',fontsize=12)
    ax.set_title(names[models.index(m)],pad=12)
save(f,'case','若只有接收者和供体各自的固定偏移，最右两格应相同。分差可正可负，其他九色也可能胜出。')
f,axs=panel('在哪一层停止替换，仍能保留最终的配对差异？','每次从 B14 开始，只替换至横轴标明的层。其后恢复读取原名，继续运行至输出。浅色区为按四物组重抽的 95% 区间。',6.2)
for ax,m in zip(axs,models):
    d=result(m,'mechanism')
    x=[19,25,31,35,39]
    for k,c,n in [('first',blue,'第一问'),('second',rust,'第二问'),('all',green,'两问合计')]:
        line(ax,x,[d[f'cut{j}'][k]['recovery']for j in x[:-1]]+[[1]*3],c,n)
    setup(ax)
    ax.set_xticks(x,[f'B{v}'for v in x])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(min(-.1,ax.get_ylim()[0]),1.17)
    ax.legend(frameon=False,ncol=3,loc='upper left',fontsize=9)
save(f,'cut','恢复率 = 1 − 四格差的剩余平方误差 / 完整四格差平方和。负值表示比零预测更差。B39 是完整干预自身。')
f,axs=panel('逐层读出的交互强度，何时接近最终值？','将各层末位通过同一最终读出器，计算四格差在最终四格差上的投影系数。虚线为最终值 1。',5.9)
for ax,m in zip(axs,models):
    d=result(m,'mechanism')['layers']
    xx=np.arange(14,40)
    line(ax,xx,[r['post']['projection']for r in d],green,'块后累计')
    for k,c,n in [('att',blue,'注意力后增量'),('mlp',rust,'MLP 后增量')]:
        ax.bar(xx+(-.17 if k=='att'else .17),[r[k][0]for r in d],width=.33,color=c,label=n)
    ax.axhline(1,ls='--',lw=1,color=gray)
    ax.set_xticks([14,19,25,31,35,39])
    ax.legend(frameon=False,fontsize=8,loc='upper left')
    setup(ax)
save(f,'layers','中间读出会受末端归一化及颜色词聚合影响，投影可以超过 1。此处只做定位，因果结果另见停止替换实验。')
f,axs=panel('把写入强度配平，差异跟着方向走，还是跟着接收者走？','首问 708 个四格。纵轴为各项在完整动态四格差上的投影。前两列之和等于自身方向等幅写入的投影。',5.8)
for ax,m in zip(axs,models):
    d=result(m,'mechanism')
    bars(ax,[d[k]['projection'][0]for k in ['sensitivity','direction','own','near','fixed']],['响应项','方向项','两项合计','邻位对照','未配平冻结'],[green,blue,purple,gray,rust],'.3f')
save(f,'factor','响应项采用两套方向在同一接收者上的平均结果，方向项采用互换前后的半差。投影可相互抵消，不能解释为参数比例。')
f,axs=panel('低领先时，预测对翻转两端和第三色有多难？','左两列为严格说对翻转前后的条数，右两列为联合预报对第三色事件的检出和误报。',5.7)
for ax,m in zip(axs,models):
    d=result(m,'score')['low']
    a=d['joint']
    bars(ax,[d['donor']['strict'],a['strict'],a['thirdTP'],a['thirdFP']],['套用供体','联合预报','第三色检出','第三色误报'],[gray,blue,green,rust],'.0f')
    ax.set_title(f"{names[models.index(m)]}    翻转 {a['changes']} 条，第三色 {a['third']} 条")
save(f,'weak','分组使用实测供体领先幅度 ≤ 1。第三色要求供受体原赢家不同且换后两者均未胜出。事件检出未要求三色身份全部正确。')
f,axs=panel('交互跨问法可重复，能否用浅层状态提前预测？','纵轴为十一色四格差向量的平均方向余弦。误差线为四物组重抽 95% 区间。',5.7)
for ax,m in zip(axs,models):
    d=result(m,'score')
    y,l,h=np.array([d[k]['cos']for k in ['old','new','four','kernel']]).T
    bars(ax,y,['旧组换问','新组换问','颜色交互式','双差核'],[gray,green,rust,blue],'.3f')
    ax.errorbar(np.arange(4),y,yerr=[y-l,h-y],fmt='none',color='#263c50',capsize=4)
    for a in ax.texts:
        a.set_position((0,15 if float(a.get_text())>=0 else -15))
    ax.set_ylim(min(-.13,l.min()-.1),h.max()+.13)
save(f,'prediction','前两列使用两次实测。后两列仅以新问的 hs[14] 及此前信息生成，均在 B14 前封存。')
