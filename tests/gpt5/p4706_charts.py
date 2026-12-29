"""Offline scientific charts. Experimental readouts for directed colour substitutions."""
from p4706_panel import *
import os
fontdir=ROOT/'tests/gpt5_temp/p4706_fonts'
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
names=['Qwen3-14B','GLM-4-9B','Llama-3.1-8B']
def draw(key,title,caption,labels,data,error=True,shades=None):
    fig,axs=plt.subplots(1,3,figsize=(13,4.4),sharex=True,sharey=True)
    fig.subplots_adjust(top=.76,left=.14,bottom=.24,wspace=.15,right=.985)
    fig.text(.035,.895,title,weight='bold',fontsize=15)
    fig.text(.035,.045,caption,fontsize=10)
    points=np.array(data)
    x=np.arange(len(labels))[::-1]
    a=min(0,points.min());b=max(0,points.max());span=max(b-a,1e-5)
    for ax,name,v in zip(axs,names,points):
        ax.set_title(name,pad=10)
        ax.set_yticks(x,labels)
        ax.tick_params(axis='y',length=0)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e2eaef')
        ax.axvline(0,color=gray,lw=.85)
        ax.set_xlim(a-.08*span,b+.36*span)
        ax.set_ylim(-.6,len(x)-.4)
        for idx,pos in enumerate(x):
            col=shades[idx] if shades else blue
            if error:
                mid,lo,hi=v[idx]
                ax.plot([lo,hi],[pos,pos],lw=2,color=col)
                ax.scatter([mid],[pos],s=34,color=col,zorder=3)
                val=f'{mid:+.1f}'
            else:
                mid=hi=v[idx];val=f'{mid:.0f}' if key in ('low','selection')else f'{mid:.2f}'
                ax.barh(pos,mid,height=.58,color=col)
            ax.text(hi+.03*span,pos,val,va='center',fontsize=10)
    fig.savefig(R/(key+'.png'),dpi=160)
    plt.close(fig)
def allplots():
    info=[read(R/f'{k}_stats.json')for k in MODELS]
    diag=[read(R/f'{k}_diag.json')for k in MODELS]
    sel=[read(R/f'{k}_transfer.json')for k in MODELS]
    def percent(data):return np.array(data)*100
    draw('selector','07   |   只看六处状态，能读出问题指向先提及还是后提及的物体吗？',
        '新物体的提及位置分类正确率（%），机会为 50%。成对给出反指问题；单题独立读出。跨标签两方向各 256 题，属于补充诊断。',
        ['成对 · hs[8]','单题 · hs[8]','左右→大小 · hs[8]','大小→左右 · hs[8]','左右→大小 · hs[14]','大小→左右 · hs[14]'],
        percent([[s[k][q]['new']for k,q in [('8','pairedNone'),('8','singleNone'),('8','single0'),('8','single1'),('14','single0'),('14','single1')]]for s in sel]),
        shades=[gray,blue,blue,rust,green,purple])
    draw('forward','01   |   从可见前缀预测换指方向和功能作用',
        '相对训练均值的误差改善（%）。带符号核使用了标签词元匹配。线段为按物体组重抽的 95% 区间，过门还需比较配对基线。',
        ['方向 u · 词嵌入','方向 u · hs[8]','方向 u · hs[14]','增益 a · hs[14]','剩余 r · hs[14]','重组 J · hs[14]'],
        percent([[s['pred'][k]['R'][layer]for k,layer in zip(['u','u','u','a','r','rebuild'],['h0','h8']+['h14']*4)]for s in info]),
        shades=[gray,blue,green,rust,purple,green])
    draw('share','02   |   同一对物体，两种问法的平均响应和差值能否提前生成？',
        'hs[14]，相对训练均值减误（%）。问法半差用零变化作基线，区间以 32 组物体重抽。J 是小剂量斜率，d 是完整转送的色差。',
        ['J · 两问平均','J · 问法半差','d · 两问平均','d · 问法半差'],
        percent([[s['pred'][k]['R']['h14']for k in ['J_shared','J_delta','d_shared','d_delta']]for s in info]),
        shades=[green,rust,green,rust])
    draw('cross','03   |   输入方向和接收状态分别贡献了多少跨问法差异？',
        '先扣除四格平均响应。以剩余平方和为 100%，前三项相加为 100%。最后一行显示接收减输入的百分点差及其 95% 区间。',
        ['接收状态','写入方向','两者交互','接收 − 写入'],
        percent([[s['cross']['varying'][k]for k in ['receiver','input','joint']]+[s['cross']['gap']]for s in info]),shades=[green,blue,purple,gray])
    draw('rule','04   |   研究者提供的指向匹配对预测有多大影响？',
        'hs[14] 预测 J 的误差改善（%）。去掉定向仅移除显式标签匹配，仍保留反指和槽位信息。此项为补充诊断。',
        ['完整预测','去掉定向','仅定向物名','仅其余成分','严格六位置'],
        percent([[s['compare']['14'][k]['J']for k in ['full','unoriented','names','rest','sixOnly']]for s in diag]),
        shades=[green,rust,blue,gray,purple])
    for k,label,title in [('behavior','单问颜色净命中（百分点）。只含三物单问首选颜色不全相同的组。','换词后，模型还会回答所指物体的颜色吗？'),
                         ('cosine','正逆 V 置换和正逆自然指向转送的整体余弦 × 100。','换词后，V 作用方向还与所指物体一致吗？')]:
        draw(k,('05'if k=='behavior'else '06')+'   |   '+title,
            label+'  原词、字母和无匹配各行为大小族对照，各族全部数据见报告。',
            ['大小 · 原词','大小 · 近义','温度 · 近义','情绪 · 近义','大小 · 字母','大小 · 无匹配'],
            percent([[s['tri'][f][m][k]for f,m in [(0,'literal'),(0,'near'),(1,'near'),(2,'near'),(0,'letter'),(0,'null')]]for s in info]),
            shades=[blue,green,green,green,purple,gray])
def sample():
    z=np.load(R/'q/test.npz')
    fig,axs=plt.subplots(1,2,figsize=(12,4.1))
    fig.subplots_adjust(left=.075,right=.96,bottom=.22,top=.73,wspace=.35)
    fig.text(.035,.88,'牛鼻和缎带   |   同一指向，改变提问方式',weight='bold',fontsize=15)
    ax=axs[0]
    def gap(k,i):return z[k][i,0]-z[k][i,8]
    for i,verb,col in [(0,'Think about',blue),(2,'Point to',green)]:
        y=[gap(k,i)for k in ('base','goal')]
        ax.plot([0,1],y,'o-',color=col,lw=2)
        for j,w in enumerate(y):
            ax.text(j+(0.05 if j else -.05),w,(verb+'  'if not j else '')+f'{w:+.2f}',ha='left' if j else 'right',va='center',color=col)
    ax.set_xlim(-.88,1.35);ax.set_ylim(-4,3.5)
    ax.axhline(0,color=gray,lw=.8);ax.set_xticks([0,1],['问缎带','转送牛鼻方向'])
    ax.set_title('黑色减红色分差');ax.set_ylabel('候选色分差')
    ax=axs[1]
    for j,(v,col) in enumerate([('Think about',blue),('Point to',green)]):
        h=[(gap(k+'p',i)-gap(k+'m',i))/.2 for k,i in [('AB'[j],0),('BA'[j],2)]]
        x=np.arange(2)+(j-.5)*.36
        bars=ax.bar(x,h,width=.34,color=col,label='写入来自 '+v)
        ax.bar_label(bars,fmt='%.3f',padding=3)
    ax.set_title('配平后的小步响应斜率');ax.set_ylim(0,.95)
    ax.legend(frameon=False,loc='upper right',fontsize=9)
    ax.set_xticks([0,1],['Think about 接收','Point to 接收'])
    fig.text(.035,.045,'Qwen3-14B，测试 0 和 2。左图是完整转送，右图是两问法逐层等幅的小剂量干预。两种处理的分母不同。',fontsize=10)
    fig.savefig(R/'case.png',dpi=160);plt.close(fig)
if __name__=='__main__':
    sample()
    if (R/'llama_stats.json').exists():allplots()
